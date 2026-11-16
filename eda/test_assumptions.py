"""Test the three modeling assumptions in the milestone writeup.

1. Time structure: within a station, how much hourly-departure variance
   lines up with calendar month and hour of week, and does that weekly
   profile stay put between the first and second half of the year.
2. Nearby stations: after removing that time pattern, do departures still
   move with stations within 500 m, and does the neighbor signal show up
   late rather than in the same hour.
3. Close stations can differ: among stations within 500 m, how often is
   one station's typical hourly rate several times the other's.

Reads trip files from ../data. Writes figures and a metric table into eda/figures.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = Path(__file__).resolve().parent / "figures"

FULL_MONTHS = pd.period_range("2025-10", "2026-10", freq="M")
NEIGHBOR_M = 500
MIN_RIDES = 500
MIN_SPAN_DAYS = 60
MIN_HALF_DAYS = 45
MIN_OVERLAP_HOURS = 24 * 14
DAYTIME_HOURS = range(7, 20)


def trip_paths() -> list[Path]:
    paths = sorted(DATA_DIR.glob("*-bluebikes-tripdata.csv"))
    if not paths:
        raise FileNotFoundError(f"No trip files in {DATA_DIR}")
    return paths


def load_departures() -> pd.DataFrame:
    frames = [
        pd.read_csv(
            path,
            usecols=[
                "ride_id",
                "started_at",
                "start_station_id",
                "start_lat",
                "start_lng",
            ],
            parse_dates=["started_at"],
        )
        for path in trip_paths()
    ]
    trips = pd.concat(frames, ignore_index=True)
    trips = trips.drop_duplicates(subset="ride_id", keep="first")
    trips = trips.dropna(subset=["start_station_id"])
    month = trips["started_at"].dt.to_period("M")
    trips = trips.loc[month.isin(FULL_MONTHS)].copy()
    trips["hour"] = trips["started_at"].dt.floor("h")
    return trips


def station_locations(trips: pd.DataFrame) -> pd.DataFrame:
    stations = trips.groupby("start_station_id", observed=True).agg(
        lat=("start_lat", "median"),
        lng=("start_lng", "median"),
        rides=("hour", "size"),
        first_hour=("hour", "min"),
        last_hour=("hour", "max"),
    )
    span = stations["last_hour"] - stations["first_hour"]
    stations["span_days"] = span / pd.Timedelta(days=1)
    return stations


def eligible_stations(stations: pd.DataFrame) -> pd.DataFrame:
    keep = (stations["rides"] >= MIN_RIDES) & (stations["span_days"] >= MIN_SPAN_DAYS)
    return stations.loc[keep].sort_index()


def build_panel(
    trips: pd.DataFrame, stations: pd.DataFrame
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    counts = trips.groupby(["start_station_id", "hour"], observed=True).size()
    origin = stations["first_hour"].min()
    end = stations["last_hour"].max()
    hours = pd.date_range(origin, end, freq="h")
    panel = np.full((len(stations), len(hours)), np.nan)
    sid_to_i = {sid: i for i, sid in enumerate(stations.index)}
    origin_np = np.datetime64(origin)
    for sid, first, last in stations[["first_hour", "last_hour"]].itertuples():
        start = int((np.datetime64(first) - origin_np) / np.timedelta64(1, "h"))
        stop = int((np.datetime64(last) - origin_np) / np.timedelta64(1, "h"))
        panel[sid_to_i[sid], start : stop + 1] = 0
    observed = counts.reset_index(name="rides")
    observed = observed.loc[observed["start_station_id"].isin(sid_to_i)]
    row = observed["start_station_id"].map(sid_to_i).to_numpy()
    col = (
        (observed["hour"].to_numpy(dtype="datetime64[h]") - origin_np)
        / np.timedelta64(1, "h")
    ).astype(int)
    panel[row, col] = observed["rides"].to_numpy()
    return panel, hours


def repeated_group_mean(values: np.ndarray, keys: np.ndarray) -> np.ndarray:
    _uniq, inverse = np.unique(keys, return_inverse=True)
    totals = np.bincount(inverse, weights=values.astype(float))
    counts = np.bincount(inverse)
    return (totals / counts)[inverse]


def r_squared(y: np.ndarray, fitted: np.ndarray) -> float:
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot == 0:
        return np.nan
    return float(1 - np.sum((y - fitted) ** 2) / ss_tot)


def safe_corr(
    left: np.ndarray, right: np.ndarray, min_points: int = MIN_OVERLAP_HOURS
) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < min_points:
        return np.nan
    a = left[mask]
    b = right[mask]
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def pairwise_meters(lat: np.ndarray, lng: np.ndarray) -> np.ndarray:
    lat_r = np.radians(lat)
    lng_r = np.radians(lng)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlng = lng_r[:, None] - lng_r[None, :]
    haversine = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat_r)[:, None] * np.cos(lat_r)[None, :] * np.sin(dlng / 2) ** 2
    )
    return 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


def how_profile(counts: np.ndarray, how: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    totals = np.bincount(how[idx], weights=counts[idx], minlength=168).astype(float)
    seen = np.bincount(how[idx], minlength=168)
    profile = np.zeros(168)
    ok = seen > 0
    profile[ok] = totals[ok] / seen[ok]
    return profile, ok


def time_metrics(
    panel: np.ndarray, hours: pd.DatetimeIndex
) -> tuple[pd.DataFrame, np.ndarray]:
    how = (hours.day_of_week * 24 + hours.hour).to_numpy()
    year_month = (hours.year * 12 + hours.month).to_numpy()
    daytime = np.isin(hours.hour.to_numpy(), list(DAYTIME_HOURS))
    residuals = np.full(panel.shape, np.nan)
    rows = []
    for i, counts in enumerate(panel):
        active = np.isfinite(counts)
        y = counts[active]
        month_mean = repeated_group_mean(y, year_month[active])
        how_mean = repeated_group_mean(y, how[active])
        how_after_month = repeated_group_mean(y - month_mean, how[active])
        fitted = month_mean + how_after_month
        residuals[i, active] = y - fitted

        day = active & daytime
        y_day = counts[day]
        how_day = repeated_group_mean(y_day, how[day])

        stability = np.nan
        idx = np.flatnonzero(active)
        if len(idx) >= 2 * MIN_HALF_DAYS * 24:
            mid = idx[len(idx) // 2]
            early = idx[idx < mid]
            late = idx[idx >= mid]
            if len(early) >= MIN_HALF_DAYS * 24 and len(late) >= MIN_HALF_DAYS * 24:
                early_profile, early_ok = how_profile(counts, how, early)
                late_profile, late_ok = how_profile(counts, how, late)
                both = early_ok & late_ok
                stability = safe_corr(
                    early_profile[both], late_profile[both], min_points=120
                )

        rows.append(
            {
                "r2_month": r_squared(y, month_mean),
                "r2_how": r_squared(y, how_mean),
                "r2_both": r_squared(y, fitted),
                "r2_how_daytime": r_squared(y_day, how_day),
                "profile_stability": stability,
            }
        )
    return pd.DataFrame(rows), residuals


def neighbor_metrics(
    panel: np.ndarray, residuals: np.ndarray, distance_m: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    neighbors = [
        np.flatnonzero((distance_m[i] > 0) & (distance_m[i] <= NEIGHBOR_M))
        for i in range(len(panel))
    ]
    station_rows = []
    for i, nearby in enumerate(neighbors):
        if len(nearby) == 0:
            station_rows.append(
                {
                    "n_neighbors": 0,
                    "corr_raw": np.nan,
                    "corr_resid": np.nan,
                    "corr_resid_lag": np.nan,
                }
            )
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            neighbor_counts = np.nanmean(panel[nearby], axis=0)
            neighbor_resid = np.nanmean(residuals[nearby], axis=0)
        lagged = np.full(neighbor_resid.shape, np.nan)
        lagged[1:] = neighbor_resid[:-1]
        station_rows.append(
            {
                "n_neighbors": len(nearby),
                "corr_raw": safe_corr(panel[i], neighbor_counts),
                "corr_resid": safe_corr(residuals[i], neighbor_resid),
                "corr_resid_lag": safe_corr(residuals[i], lagged),
            }
        )

    left, right = np.triu_indices(len(panel), k=1)
    close = distance_m[left, right] <= NEIGHBOR_M
    pair_rows = []
    for a, b, meters in zip(left[close], right[close], distance_m[left, right][close]):
        overlap = np.isfinite(panel[a]) & np.isfinite(panel[b])
        if int(overlap.sum()) < MIN_OVERLAP_HOURS:
            continue
        rate_a = float(np.nanmean(panel[a, overlap]))
        rate_b = float(np.nanmean(panel[b, overlap]))
        low = min(rate_a, rate_b)
        if low <= 0:
            continue
        pair_rows.append(
            {
                "distance_m": float(meters),
                "rate_ratio": max(rate_a, rate_b) / low,
                "resid_corr": safe_corr(residuals[a], residuals[b]),
            }
        )
    return pd.DataFrame(station_rows), pd.DataFrame(pair_rows)


def quantile_text(series: pd.Series) -> str:
    values = series.dropna()
    if values.empty:
        return "n=0"
    q10, q50, q90 = values.quantile([0.1, 0.5, 0.9])
    return f"n={len(values)} p10={q10:.3f} p50={q50:.3f} p90={q90:.3f}"


def plot_tests(
    station_metrics: pd.DataFrame, pairs: pd.DataFrame, path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    color = "#1f4e79"
    accent = "#c46b2e"

    r2 = station_metrics[["r2_month", "r2_how", "r2_how_daytime", "r2_both"]]
    axes[0, 0].boxplot(
        [r2[col].dropna() for col in r2.columns],
        tick_labels=["Month", "Hour of week", "Daytime\nhour of week", "Month +\nhour of week"],
        showfliers=False,
        medianprops={"color": accent, "linewidth": 2},
        boxprops={"color": color},
        whiskerprops={"color": color},
        capprops={"color": color},
    )
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_ylabel("Share of variance explained")
    axes[0, 0].set_title("Time structure within a station")

    stability = station_metrics["profile_stability"].dropna()
    axes[0, 1].hist(stability, bins=25, color=color, edgecolor="white")
    axes[0, 1].axvline(stability.median(), color=accent, linewidth=2)
    axes[0, 1].set_xlabel("Correlation of weekly profile, early vs late")
    axes[0, 1].set_ylabel("Stations")
    axes[0, 1].set_title("Does the weekly pattern hold up")

    axes[1, 0].hist(
        station_metrics["corr_resid"].dropna(),
        bins=25,
        color=color,
        alpha=0.85,
        edgecolor="white",
        label="Same hour",
    )
    axes[1, 0].hist(
        station_metrics["corr_resid_lag"].dropna(),
        bins=25,
        color=accent,
        alpha=0.55,
        edgecolor="white",
        label="Previous hour",
    )
    axes[1, 0].set_xlabel("Correlation of departures, time pattern removed")
    axes[1, 0].set_ylabel("Stations")
    axes[1, 0].set_title("Signal from stations within 500 m")
    axes[1, 0].legend(frameon=False)

    ratios = pairs["rate_ratio"].dropna()
    shown = ratios.clip(upper=8)
    axes[1, 1].hist(shown, bins=25, color=color, edgecolor="white")
    axes[1, 1].axvline(ratios.median(), color=accent, linewidth=2)
    axes[1, 1].set_xlabel("Larger typical rate / smaller typical rate")
    axes[1, 1].set_ylabel("Station pairs within 500 m")
    axes[1, 1].set_title("Rate gap for stations within 500 m")

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    trips = load_departures()
    stations = station_locations(trips)
    kept = eligible_stations(stations)
    print(f"stations_seen={len(stations)}")
    print(f"stations_tested={len(kept)}")
    print(
        "stations_below_min="
        f"{len(stations) - len(kept)} "
        f"(rides<{MIN_RIDES} or span<{MIN_SPAN_DAYS:.0f}d)"
    )

    panel, hours = build_panel(trips, kept)
    time_stats, residuals = time_metrics(panel, hours)
    distance_m = pairwise_meters(kept["lat"].to_numpy(), kept["lng"].to_numpy())
    neighbor_stats, pairs = neighbor_metrics(panel, residuals, distance_m)
    metrics = pd.concat(
        [
            kept.reset_index().rename(columns={"start_station_id": "station_id"}),
            time_stats,
            neighbor_stats,
        ],
        axis=1,
    )

    metrics_path = FIG_DIR / "assumption_station_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    plot_path = FIG_DIR / "assumption_tests.png"
    plot_tests(metrics, pairs, plot_path)

    with_neighbors = metrics.loc[metrics["n_neighbors"] > 0]
    print(f"time_r2_month {quantile_text(metrics['r2_month'])}")
    print(f"time_r2_how {quantile_text(metrics['r2_how'])}")
    print(f"time_r2_how_daytime {quantile_text(metrics['r2_how_daytime'])}")
    print(f"time_r2_both {quantile_text(metrics['r2_both'])}")
    print(f"profile_stability {quantile_text(metrics['profile_stability'])}")
    print(f"stations_with_neighbor={len(with_neighbors)} of {len(metrics)}")
    print(
        "median_neighbors="
        f"{metrics['n_neighbors'].median():.0f}"
    )
    print(f"corr_raw {quantile_text(with_neighbors['corr_raw'])}")
    print(f"corr_resid {quantile_text(with_neighbors['corr_resid'])}")
    print(f"corr_resid_lag {quantile_text(with_neighbors['corr_resid_lag'])}")
    print(f"close_pairs={len(pairs)}")
    print(f"rate_ratio {quantile_text(pairs['rate_ratio'])}")
    print(
        "pairs_rate_ratio_gt_2="
        f"{(pairs['rate_ratio'] > 2).mean():.3f}"
    )
    print(
        "pairs_rate_ratio_gt_5="
        f"{(pairs['rate_ratio'] > 5).mean():.3f}"
    )
    print(f"pair_resid_corr {quantile_text(pairs['resid_corr'])}")
    print(f"wrote={metrics_path}")
    print(f"wrote={plot_path}")


if __name__ == "__main__":
    main()
