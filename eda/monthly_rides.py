"""Monthly Bluebikes volume and start-location density.

Reads trip files from ../data. Writes figures into eda/figures.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = Path(__file__).resolve().parent / "figures"

USECOLS = ["started_at", "start_lat", "start_lng"]
# Trip files cover these months. A few dozen rides are timestamped just
# outside the window and are not a real month of service.
FULL_MONTHS = pd.period_range("2025-10", "2026-10", freq="M")
N_BINS = 100


def trip_paths() -> list[Path]:
    paths = sorted(DATA_DIR.glob("*-bluebikes-tripdata.csv"))
    if not paths:
        raise FileNotFoundError(f"No trip files in {DATA_DIR}")
    return paths


def load_starts() -> pd.DataFrame:
    frames = [
        pd.read_csv(path, usecols=USECOLS, parse_dates=["started_at"])
        for path in trip_paths()
    ]
    trips = pd.concat(frames, ignore_index=True)
    trips["month"] = trips["started_at"].dt.to_period("M")
    return trips


def plot_monthly_counts(counts: pd.Series, path: Path) -> None:
    labels = [period.strftime("%b %Y") for period in counts.index]
    values = counts.to_numpy()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(range(len(values)), values, marker="o", color="#1f4e79", linewidth=2)
    ax.fill_between(range(len(values)), values, color="#1f4e79", alpha=0.12)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Rides")
    ax.set_title("Bluebikes rides by month")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{int(value):,}"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_monthly_density(trips: pd.DataFrame, path: Path) -> dict:
    located = trips.dropna(subset=["start_lat", "start_lng"])
    lat = located["start_lat"].to_numpy()
    lng = located["start_lng"].to_numpy()
    # Frame the map on the service area that holds almost every ride.
    lat_lo, lat_hi = np.quantile(lat, [0.002, 0.998])
    lng_lo, lng_hi = np.quantile(lng, [0.002, 0.998])
    inside = (lat >= lat_lo) & (lat <= lat_hi) & (lng >= lng_lo) & (lng <= lng_hi)
    located = located.loc[inside]

    months = list(located["month"].sort_values().unique())
    lat_edges = np.linspace(lat_lo, lat_hi, N_BINS + 1)
    lng_edges = np.linspace(lng_lo, lng_hi, N_BINS + 1)
    grids = []
    for month in months:
        part = located.loc[located["month"] == month]
        hist, _, _ = np.histogram2d(
            part["start_lng"].to_numpy(),
            part["start_lat"].to_numpy(),
            bins=[lng_edges, lat_edges],
        )
        total = hist.sum()
        share = np.divide(
            hist.T,
            total,
            out=np.zeros_like(hist.T),
            where=total > 0,
        )
        grids.append(share)

    positive = np.concatenate([grid[grid > 0] for grid in grids])
    vmin = float(np.quantile(positive, 0.05))
    vmax = float(np.quantile(positive, 0.995))
    norm = LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10))

    ncols = 4
    nrows = int(np.ceil(len(months) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(12.5, 3.15 * nrows),
        sharex=True,
        sharey=True,
    )
    flat_axes = np.atleast_1d(axes).ravel()
    aspect = 1 / np.cos(np.deg2rad((lat_lo + lat_hi) / 2))
    image = None
    for ax, month, grid in zip(flat_axes, months, grids):
        image = ax.imshow(
            np.ma.masked_less_equal(grid, 0),
            origin="lower",
            extent=[lng_lo, lng_hi, lat_lo, lat_hi],
            aspect=aspect,
            cmap="magma",
            norm=norm,
            interpolation="nearest",
        )
        ax.set_title(month.strftime("%b %Y"), fontsize=10)
        ax.tick_params(labelsize=7)
    for ax in flat_axes[len(months) :]:
        ax.axis("off")
    fig.suptitle(
        "Where rides start, by month (share of that month's rides)",
        fontsize=13,
    )
    fig.supxlabel("Longitude")
    fig.supylabel("Latitude")
    fig.colorbar(
        image,
        ax=flat_axes.tolist(),
        shrink=0.85,
        label="Share of monthly rides (log scale)",
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {
        "mapped_rides": len(located),
        "outside_map": int((~inside).sum()) if len(trips) else 0,
        "missing_coords": int(
            trips[["start_lat", "start_lng"]].isna().any(axis=1).sum()
        ),
        "lat_range": (float(lat_lo), float(lat_hi)),
        "lng_range": (float(lng_lo), float(lng_hi)),
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    trips = load_starts()
    outside_window = ~trips["month"].isin(FULL_MONTHS)
    print(f"dropped_outside_oct_2025_oct_2026={int(outside_window.sum()):,}")
    trips = trips.loc[~outside_window]
    counts = trips.groupby("month", observed=True).size().rename("rides")
    counts_path = FIG_DIR / "monthly_ride_counts.csv"
    counts.rename_axis("month").reset_index().assign(
        month=lambda frame: frame["month"].astype(str)
    ).to_csv(counts_path, index=False)

    plot_monthly_counts(counts, FIG_DIR / "monthly_ride_counts.png")
    coverage = plot_monthly_density(trips, FIG_DIR / "monthly_start_density.png")

    peak = counts.idxmax()
    trough = counts.idxmin()
    print(f"rides={len(trips):,}")
    print(f"peak={peak} ({counts.loc[peak]:,})")
    print(f"trough={trough} ({counts.loc[trough]:,})")
    print(f"peak_over_trough={counts.loc[peak] / counts.loc[trough]:.2f}")
    print(f"missing_coords={coverage['missing_coords']:,}")
    print(f"outside_map={coverage['outside_map']:,}")
    print(f"wrote={counts_path}")
    print(f"wrote={FIG_DIR / 'monthly_ride_counts.png'}")
    print(f"wrote={FIG_DIR / 'monthly_start_density.png'}")


if __name__ == "__main__":
    main()
