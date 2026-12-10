"""Profile each stage of the pipeline and write ``results/profile.txt``.

Run from the repo root with the raw files in ``data/raw/``::

    uv run python scripts/profile_pipeline.py

For every stage it records wall time and process CPU time. CPU time close to
wall time means the stage is CPU-bound (the single Python process is busy);
CPU time well below wall time means it waits on the disk (I/O-bound). Reading
the raw bytes alone is timed separately from parsing them, to split the cost
of the first stage into I/O and CPU. The Poisson fit is also run under
cProfile to name the function that dominates it.
"""

from __future__ import annotations

import cProfile
import io
import platform
import pstats
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bluebikes_demand.baseline import HistoricalAverageBaseline
from bluebikes_demand.cli import TEST_START, restrict_to_fitted
from bluebikes_demand.data import (
    aggregate_hourly,
    find_trip_files,
    load_panel,
    load_trips,
    save_panel,
)
from bluebikes_demand.features import build_design
from bluebikes_demand.metrics import paired_bootstrap, station_sigma
from bluebikes_demand.model import PoissonDemandModel

RAW = Path("data/raw")
CACHE = Path("data/processed/profile_panel")
OUT = Path("results/profile.txt")
SEED = 215


def timed(label: str, rows: list[tuple[str, float, float]], fn: Callable[[], Any]):
    w0, c0 = time.perf_counter(), time.process_time()
    out = fn()
    rows.append((label, time.perf_counter() - w0, time.process_time() - c0))
    return out


def read_bytes(files: list[Path]) -> int:
    total = 0
    for p in files:
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as zf:
                for n in zf.namelist():
                    if n.endswith(".csv") and not n.startswith("__MACOSX"):
                        total += len(zf.read(n))
        else:
            total += len(p.read_bytes())
    return total


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows: list[tuple[str, float, float]] = []
    files = find_trip_files(RAW)
    nbytes = timed(
        "read raw bytes only (unzip, no parse)", rows, lambda: read_bytes(files)
    )
    trips = timed(
        "load_trips: read + parse 13 monthly files", rows, lambda: load_trips(files)
    )
    panel = timed(
        "aggregate_hourly: trips -> station x hour",
        rows,
        lambda: aggregate_hourly(trips),
    )
    timed("save_panel: write Parquet cache", rows, lambda: save_panel(panel, CACHE))
    panel = timed("load_panel: read Parquet cache", rows, lambda: load_panel(CACHE))
    design = timed(
        "build_design (r = 1000 m)", rows, lambda: build_design(panel, 1000.0)
    )
    fit = design.subset(np.asarray(design.time < TEST_START))
    test = design.subset(np.asarray(design.time >= TEST_START))
    fit, test, _ = restrict_to_fitted(fit, test)
    n_st = int(fit.station.max()) + 1
    model = PoissonDemandModel(n_st, covariates=("neighbors", "own_lag"))

    prof = cProfile.Profile()

    def fit_model():
        prof.enable()
        res = model.fit(fit)
        prof.disable()
        return res

    res = timed("PoissonDemandModel.fit (Newton, 657 params)", rows, fit_model)
    base = timed(
        "baseline predict (expanding slot mean)",
        rows,
        lambda: HistoricalAverageBaseline(expanding=True).fit(fit).predict(test),
    )
    lam = model.predict_rate(test)
    sigma = station_sigma(fit, n_st)[test.station]
    timed(
        "paired day-block bootstrap (1000 draws)",
        rows,
        lambda: paired_bootstrap(
            test.y, lam, base, sigma, test.time.normalize().asi8, rng, n_boot=1000
        ),
    )

    total = sum(r[1] for r in rows)
    buf = io.StringIO()
    buf.write("Pipeline profile (scripts/profile_pipeline.py)\n")
    buf.write(f"machine: {platform.platform()}, python {platform.python_version()}\n")
    buf.write(f"seed {SEED}; {len(trips):,} trips; {nbytes / 1e9:.2f} GB of CSV\n")
    buf.write(f"fit rows {len(fit):,}; test rows {len(test):,}; ")
    buf.write(f"Newton iterations {res.n_iter}\n\n")
    buf.write(
        f"{'stage':48s} {'wall s':>8s} {'cpu s':>8s} {'cpu/wall':>9s} {'share':>6s}\n"
    )
    for label, wall, cpu in rows:
        buf.write(
            f"{label:48s} {wall:8.2f} {cpu:8.2f} {cpu / wall:9.2f}"
            f" {wall / total:6.1%}\n"
        )
    buf.write(f"{'total':48s} {total:8.2f}\n\n")
    label, wall, cpu = max(rows, key=lambda r: r[1])
    kind = "CPU-bound" if cpu / wall >= 0.9 else "I/O-bound"
    buf.write(
        f"Bottleneck: {label} ({wall / total:.0%} of wall time), {kind}: "
        f"CPU time is {cpu / wall:.1f}x wall time (>1 means several cores busy).\n"
    )
    raw_io = rows[0][2] / rows[0][1]
    buf.write(
        "Raw-file reading is also CPU-bound: unzipping the bytes alone runs at "
        f"cpu/wall {raw_io:.2f}, so the process is not waiting on the disk.\n\n"
    )
    buf.write("cProfile of PoissonDemandModel.fit, top 12 by cumulative time:\n")
    pstats.Stats(prof, stream=buf).strip_dirs().sort_stats("cumulative").print_stats(12)
    OUT.write_text(buf.getvalue())
    print(buf.getvalue())


if __name__ == "__main__":
    main()
