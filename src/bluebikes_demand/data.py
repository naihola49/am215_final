"""Load Bluebikes monthly trip files and aggregate them to station-hour counts.

The raw files (one CSV per month, sometimes zipped) are downloaded from
https://bluebikes.com/system-data and placed in ``data/raw/``. Each trip row
has a ``started_at`` timestamp and a ``start_station_id``; we count trips per
(start station, start hour), filling hours with no trips with zero, to get the
response :math:`Y_{i,t}`.

The aggregated panel is stored as Parquet: it is columnar and typed (station
ids stay strings, timestamps stay timestamps), compressed roughly 20x against
the CSVs, and reads back in well under a second, versus re-parsing ~1.3 GB of
CSV on every run.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TRIP_COLUMNS = ["started_at", "start_station_id", "start_lat", "start_lng"]


def _read_one(path: Path) -> pd.DataFrame:
    """Read the columns we need from a single monthly CSV or zip archive.

    Parameters
    ----------
    path : Path
        A ``.csv`` file, or a ``.zip`` holding exactly one non-``__MACOSX`` CSV.

    Returns
    -------
    pandas.DataFrame
        Columns ``started_at`` (datetime64), ``start_station_id`` (str),
        ``start_lat`` and ``start_lng`` (float).
    """
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [
                n
                for n in zf.namelist()
                if n.endswith(".csv") and not n.startswith("__MACOSX")
            ]
            if len(names) != 1:
                raise ValueError(
                    f"{path} should contain exactly one CSV, found {names}"
                )
            with zf.open(names[0]) as fh:
                df = pd.read_csv(fh, usecols=TRIP_COLUMNS)
    else:
        df = pd.read_csv(path, usecols=TRIP_COLUMNS)
    df["start_station_id"] = df["start_station_id"].astype("string")
    df["started_at"] = pd.to_datetime(df["started_at"], format="ISO8601")
    return df


def find_trip_files(raw_dir: Path) -> list[Path]:
    """List monthly trip files in ``raw_dir``, one per month, sorted by month.

    If both ``YYYYMM-...csv`` and ``YYYYMM-...zip`` exist, the CSV is used.

    Parameters
    ----------
    raw_dir : Path
        Directory holding ``YYYYMM-bluebikes-tripdata.{csv,zip,csv.zip}``.

    Returns
    -------
    list of Path
    """
    by_month: dict[str, Path] = {}
    for p in sorted(raw_dir.iterdir()):
        if "bluebikes-tripdata" not in p.name:
            continue
        month = p.name[:6]
        if month not in by_month or p.suffix == ".csv":
            by_month[month] = p
    return [by_month[m] for m in sorted(by_month)]


def load_trips(paths: Iterable[Path]) -> pd.DataFrame:
    """Read and concatenate monthly trip files, dropping trips with no start station.

    Parameters
    ----------
    paths : iterable of Path
        Monthly files as returned by :func:`find_trip_files`.

    Returns
    -------
    pandas.DataFrame
        One row per trip with the columns in ``TRIP_COLUMNS``.
    """
    frames = [_read_one(Path(p)) for p in paths]
    trips = pd.concat(frames, ignore_index=True)
    return trips.dropna(subset=["start_station_id", "started_at"])


@dataclass(frozen=True)
class HourlyPanel:
    """Station-by-hour departure counts.

    Attributes
    ----------
    counts : numpy.ndarray
        Integer array of shape ``(n_hours, n_stations)``; ``counts[t, i]`` is
        :math:`Y_{i,t}`, the number of trips starting at station ``i`` in hour ``t``.
    hours : pandas.DatetimeIndex
        The ``n_hours`` consecutive hourly timestamps (hour start, local time).
    stations : pandas.Index
        The ``n_stations`` station ids.
    active : numpy.ndarray
        Boolean array, same shape as ``counts``; ``True`` between a station's
        first and last observed trip. Hours outside that span are structural
        zeros (station not installed or removed) and are excluded from fitting.
    lat, lng : numpy.ndarray
        Station coordinates in degrees, the median start coordinate over trips.
    """

    counts: np.ndarray
    hours: pd.DatetimeIndex
    stations: pd.Index
    active: np.ndarray
    lat: np.ndarray
    lng: np.ndarray

    def to_long(self) -> pd.DataFrame:
        """Return the active cells as a long table ``(hour, station_id, y)``."""
        t_idx, s_idx = np.nonzero(self.active)
        return pd.DataFrame(
            {
                "hour": self.hours[t_idx],
                "station_id": self.stations[s_idx],
                "y": self.counts[t_idx, s_idx],
            }
        )


def aggregate_hourly(trips: pd.DataFrame, min_trips: int = 1) -> HourlyPanel:
    """Aggregate trips to a dense station-by-hour panel of departure counts.

    Parameters
    ----------
    trips : pandas.DataFrame
        Output of :func:`load_trips`.
    min_trips : int, default 1
        Drop stations with fewer than this many trips in total.

    Returns
    -------
    HourlyPanel
    """
    hour = trips["started_at"].dt.floor("h")
    sid = trips["start_station_id"]
    totals = sid.value_counts()
    keep = totals.index[totals >= min_trips]
    mask = sid.isin(keep)
    hour, sid = hour[mask], sid[mask]

    stations = pd.Index(sorted(keep), name="station_id")
    hours = pd.date_range(hour.min(), hour.max(), freq="h", name="hour")
    t_idx = hours.get_indexer(hour)
    s_idx = stations.get_indexer(sid)
    counts = np.zeros((len(hours), len(stations)), dtype=np.int32)
    np.add.at(counts, (t_idx, s_idx), 1)

    # Active span: first to last hour with a trip at the station.
    any_trip = counts > 0
    first = any_trip.argmax(axis=0)
    last = len(hours) - 1 - any_trip[::-1].argmax(axis=0)
    t_grid = np.arange(len(hours))[:, None]
    active = (t_grid >= first[None, :]) & (t_grid <= last[None, :])

    coords = (
        trips.loc[mask, ["start_station_id", "start_lat", "start_lng"]]
        .groupby("start_station_id")
        .median()
        .reindex(stations)
    )
    return HourlyPanel(
        counts=counts,
        hours=hours,
        stations=stations,
        active=active,
        lat=coords["start_lat"].to_numpy(),
        lng=coords["start_lng"].to_numpy(),
    )


def save_panel(panel: HourlyPanel, path: Path) -> None:
    """Write a panel to Parquet (counts as a wide table plus a station table).

    Parameters
    ----------
    panel : HourlyPanel
    path : Path
        Output stem; writes ``<path>.counts.parquet`` and ``<path>.stations.parquet``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wide = pd.DataFrame(panel.counts, index=panel.hours, columns=panel.stations)
    wide.columns = wide.columns.astype(str)
    wide.to_parquet(f"{path}.counts.parquet")
    first = panel.active.argmax(axis=0)
    last = len(panel.hours) - 1 - panel.active[::-1].argmax(axis=0)
    pd.DataFrame(
        {"lat": panel.lat, "lng": panel.lng, "first": first, "last": last},
        index=panel.stations,
    ).to_parquet(f"{path}.stations.parquet")


def load_panel(path: Path) -> HourlyPanel:
    """Read a panel written by :func:`save_panel`.

    Parameters
    ----------
    path : Path
        The same stem passed to :func:`save_panel`.

    Returns
    -------
    HourlyPanel
    """
    wide = pd.read_parquet(f"{path}.counts.parquet")
    st = pd.read_parquet(f"{path}.stations.parquet")
    hours = pd.DatetimeIndex(wide.index, name="hour")
    t_grid = np.arange(len(hours))[:, None]
    active = (t_grid >= st["first"].to_numpy()[None, :]) & (
        t_grid <= st["last"].to_numpy()[None, :]
    )
    return HourlyPanel(
        counts=wide.to_numpy(dtype=np.int32),
        hours=hours,
        stations=pd.Index(st.index, name="station_id"),
        active=active,
        lat=st["lat"].to_numpy(),
        lng=st["lng"].to_numpy(),
    )
