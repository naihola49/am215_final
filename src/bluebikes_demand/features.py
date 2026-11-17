r"""Predictors for next-hour demand: calendar slot and nearby-station activity.

For a target cell (station ``i``, hour ``t+1``) the predictors are

* ``h`` -- hour of day of ``t+1`` (0..23),
* ``k`` -- day of week of ``t+1`` (0 = Monday .. 6 = Sunday),
* :math:`N_{i,t} = \sum_{j \ne i,\ d(i,j) \le r} Y_{j,t}`, departures in the
  current hour ``t`` from the other stations within great-circle distance ``r``,
* optionally :math:`Y_{i,t}`, the station's own departures in hour ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bluebikes_demand.data import HourlyPanel

EARTH_RADIUS_M = 6_371_008.8


def haversine_matrix(lat: np.ndarray, lng: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distances in metres.

    Parameters
    ----------
    lat, lng : numpy.ndarray
        Coordinates in degrees, shape ``(n,)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(n, n)``; entry ``[i, j]`` is the distance between ``i`` and ``j``.
    """
    phi = np.radians(lat)[:, None]
    lam = np.radians(lng)[:, None]
    dphi = phi - phi.T
    dlam = lam - lam.T
    a = np.sin(dphi / 2) ** 2 + np.cos(phi) * np.cos(phi.T) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def neighbor_matrix(lat: np.ndarray, lng: np.ndarray, radius_m: float) -> np.ndarray:
    """Adjacency of stations within ``radius_m`` of each other, excluding self.

    Parameters
    ----------
    lat, lng : numpy.ndarray
        Coordinates in degrees, shape ``(n,)``.
    radius_m : float
        Neighbourhood radius ``r`` in metres.

    Returns
    -------
    numpy.ndarray
        Float array ``A`` of shape ``(n, n)`` with ``A[j, i] = 1`` when
        ``j != i`` and ``d(i, j) <= radius_m``. Symmetric.
    """
    d = haversine_matrix(lat, lng)
    a = (d <= radius_m).astype(np.float64)
    np.fill_diagonal(a, 0.0)
    a[np.isnan(d)] = 0.0
    return a


@dataclass(frozen=True)
class Design:
    """Rows of the one-step-ahead prediction problem.

    Every array has length ``n``, one entry per (station, target hour) cell.

    Attributes
    ----------
    y : numpy.ndarray
        Target :math:`Y_{i,t+1}` (int).
    station : numpy.ndarray
        Station column index ``i`` into ``HourlyPanel.stations`` (int).
    hour : numpy.ndarray
        Hour of day ``h`` of ``t+1`` (int, 0..23).
    dow : numpy.ndarray
        Day of week ``k`` of ``t+1`` (int, 0 = Monday).
    time : pandas.DatetimeIndex
        Timestamp of ``t+1``.
    neighbors : numpy.ndarray
        :math:`N_{i,t}` (float).
    own_lag : numpy.ndarray
        :math:`Y_{i,t}` (float).
    """

    y: np.ndarray
    station: np.ndarray
    hour: np.ndarray
    dow: np.ndarray
    time: pd.DatetimeIndex
    neighbors: np.ndarray
    own_lag: np.ndarray

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> Design:
        """Return the rows selected by a boolean mask."""
        return Design(
            y=self.y[mask],
            station=self.station[mask],
            hour=self.hour[mask],
            dow=self.dow[mask],
            time=self.time[mask],
            neighbors=self.neighbors[mask],
            own_lag=self.own_lag[mask],
        )


def build_design(panel: HourlyPanel, radius_m: float = 500.0) -> Design:
    """Build one row per active (station, hour ``t+1``) with predictors from hour ``t``.

    A row is kept only when the station is active in both ``t`` and ``t+1``.

    Parameters
    ----------
    panel : HourlyPanel
    radius_m : float, default 500
        Neighbourhood radius ``r`` for :math:`N_{i,t}`.

    Returns
    -------
    Design
    """
    counts = panel.counts.astype(np.float64)
    adj = neighbor_matrix(panel.lat, panel.lng, radius_m)
    # neighbors_all[t, i] = sum_j counts[t, j] * adj[j, i]
    neighbors_all = counts @ adj

    keep = panel.active[1:] & panel.active[:-1]  # target t+1 in rows 1..T-1
    t_prev, s_idx = np.nonzero(keep)
    t_next = t_prev + 1
    times = panel.hours[t_next]
    return Design(
        y=panel.counts[t_next, s_idx].astype(np.int64),
        station=s_idx.astype(np.int64),
        hour=np.asarray(times.hour, dtype=np.int64),
        dow=np.asarray(times.day_of_week, dtype=np.int64),
        time=times,
        neighbors=neighbors_all[t_prev, s_idx],
        own_lag=counts[t_prev, s_idx],
    )
