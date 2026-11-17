"""End-to-end run: aggregate trips, choose the radius, fit, compare with baseline.

Usage::

    uv run bluebikes-fit --raw data/raw --out results --seed 215

Time split (no shuffling; every evaluation hour is after every fitting hour):

* train      : target hours before 2026-09-01
* validation : September 2026, used only to choose the radius ``r``
* test       : October 2026, never touched until the final comparison

After ``r`` is chosen, the model and baseline are refitted on train + validation
and scored on the test month.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from bluebikes_demand.baseline import HistoricalAverageBaseline
from bluebikes_demand.data import (
    HourlyPanel,
    aggregate_hourly,
    find_trip_files,
    load_panel,
    load_trips,
    save_panel,
)
from bluebikes_demand.features import Design, build_design
from bluebikes_demand.metrics import hit_rate, mae, paired_bootstrap, station_sigma
from bluebikes_demand.model import PoissonDemandModel

log = logging.getLogger("bluebikes_demand")

VAL_START = pd.Timestamp("2026-09-01")
TEST_START = pd.Timestamp("2026-10-01")
RADII_M = (250.0, 500.0, 750.0, 1000.0)


def get_panel(raw_dir: Path, cache: Path) -> HourlyPanel:
    """Load the cached panel or build it from the raw monthly files.

    Parameters
    ----------
    raw_dir : Path
    cache : Path
        Parquet stem passed to :func:`~bluebikes_demand.data.save_panel`.

    Returns
    -------
    HourlyPanel
    """
    if Path(f"{cache}.counts.parquet").exists():
        log.info("loading cached panel %s", cache)
        return load_panel(cache)
    files = find_trip_files(raw_dir)
    log.info("reading %d trip files from %s", len(files), raw_dir)
    trips = load_trips(files)
    log.info("%d trips", len(trips))
    panel = aggregate_hourly(trips)
    save_panel(panel, cache)
    return panel


def restrict_to_fitted(fit: Design, other: Design) -> tuple[Design, Design, np.ndarray]:
    """Keep stations with a positive count in ``fit`` and re-index them 0..S-1.

    Parameters
    ----------
    fit, other : Design

    Returns
    -------
    fit, other : Design
        Rows of the kept stations with compact station indices.
    kept : numpy.ndarray
        Original station indices that were kept.
    """
    tot = np.bincount(fit.station, weights=fit.y)
    kept = np.flatnonzero(tot > 0)
    remap = np.full(max(fit.station.max(), other.station.max()) + 1, -1)
    remap[kept] = np.arange(len(kept))

    def _apply(d: Design) -> Design:
        d = d.subset(remap[d.station] >= 0)
        return Design(
            y=d.y,
            station=remap[d.station],
            hour=d.hour,
            dow=d.dow,
            time=d.time,
            neighbors=d.neighbors,
            own_lag=d.own_lag,
        )

    return _apply(fit), _apply(other), kept


def evaluate(
    fit: Design, test: Design, covariates: tuple[str, ...]
) -> tuple[PoissonDemandModel, dict[str, np.ndarray], np.ndarray]:
    """Fit the model and baseline on ``fit``; predict ``test``.

    Parameters
    ----------
    fit, test : Design
        Already restricted with :func:`restrict_to_fitted`.
    covariates : tuple of str

    Returns
    -------
    model : PoissonDemandModel
    preds : dict
        ``"model"`` (rate), ``"model_median"``, ``"baseline"`` predictions.
    sigma : numpy.ndarray
        Per-row training standard deviation for ``test``.
    """
    n_st = int(fit.station.max()) + 1
    model = PoissonDemandModel(n_st, covariates=covariates)
    model.fit(fit)
    lam = model.predict_rate(test)
    base = HistoricalAverageBaseline(expanding=True).fit(fit).predict(test)
    sigma = station_sigma(fit, n_st)[test.station]
    preds = {"model": lam, "model_median": stats.poisson.median(lam), "baseline": base}
    return model, preds, sigma


def main(argv: list[str] | None = None) -> None:
    """Run the full pipeline and write ``results/*.json`` and ``*.csv``."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/panel"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=215)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log.info("seed=%d", args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    panel = get_panel(args.raw, args.cache)
    log.info("panel: %d hours x %d stations", *panel.counts.shape)

    # ---- choose r on the validation month (model fitted on train only)
    selection = []
    for r in RADII_M:
        d = build_design(panel, radius_m=r)
        tr = d.subset(np.asarray(d.time < VAL_START))
        va = d.subset(np.asarray((d.time >= VAL_START) & (d.time < TEST_START)))
        tr, va, _ = restrict_to_fitted(tr, va)
        t0 = time.perf_counter()
        _, preds, sigma = evaluate(tr, va, ("neighbors",))
        row = {
            "radius_m": r,
            "val_mae": mae(va.y, preds["model"]),
            "val_hit": hit_rate(va.y, preds["model"], sigma),
            "fit_seconds": time.perf_counter() - t0,
        }
        log.info("r=%.0f  %s", r, row)
        selection.append(row)
    sel = pd.DataFrame(selection)
    sel.to_csv(args.out / "radius_selection.csv", index=False)
    r_best = float(sel.loc[sel["val_mae"].idxmin(), "radius_m"])
    log.info("chosen r = %.0f m", r_best)

    # ---- final fit on train+validation, score on the test month
    d = build_design(panel, radius_m=r_best)
    fit = d.subset(np.asarray(d.time < TEST_START))
    test_all = d.subset(np.asarray(d.time >= TEST_START))
    fit, test, kept = restrict_to_fitted(fit, test_all)
    log.info(
        "fit rows %d, test rows %d (dropped %d)",
        len(fit),
        len(test),
        len(test_all) - len(test),
    )

    results: dict[str, object] = {"seed": args.seed, "radius_m": r_best, "variants": {}}
    for name, covs in {
        "time_only": (),
        "neighbors": ("neighbors",),
        "neighbors+own_lag": ("neighbors", "own_lag"),
    }.items():
        model, preds, sigma = evaluate(fit, test, covs)
        res = model.result
        assert res is not None
        boot = paired_bootstrap(
            test.y,
            preds["model"],
            preds["baseline"],
            sigma,
            test.time.normalize().asi8,
            rng,
            n_boot=args.n_boot,
        )

        def ci(v: np.ndarray) -> list[float]:
            return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]

        lam = preds["model"]
        lo, hi = stats.poisson.ppf(0.05, lam), stats.poisson.ppf(0.95, lam)
        nb_n = 1.0 / max(res.nb_alpha, 1e-9)
        nb_p = nb_n / (nb_n + lam)
        lo_nb, hi_nb = (
            stats.nbinom.ppf(0.05, nb_n, nb_p),
            stats.nbinom.ppf(0.95, nb_n, nb_p),
        )
        summ = model.summary(robust=True)
        summ.to_csv(args.out / f"coefficients_{name}.csv")
        results["variants"][name] = {  # type: ignore[index]
            "covariates": list(covs),
            "converged": res.converged,
            "n_iter": res.n_iter,
            "loglik": res.loglik,
            "dispersion": res.dispersion,
            "nb_alpha": res.nb_alpha,
            "delta": {c: summ.loc[f"delta[{c}]"].to_dict() for c in covs},
            "test": {
                "mae_model": mae(test.y, lam),
                "mae_model_median": mae(test.y, preds["model_median"]),
                "mae_baseline": mae(test.y, preds["baseline"]),
                "hit_model": hit_rate(test.y, lam, sigma),
                "hit_model_median": hit_rate(test.y, preds["model_median"], sigma),
                "hit_baseline": hit_rate(test.y, preds["baseline"], sigma),
                "mae_model_ci95": ci(boot["mae_a"]),
                "mae_baseline_ci95": ci(boot["mae_b"]),
                "mae_diff_ci95": ci(boot["mae_a"] - boot["mae_b"]),
                "hit_model_ci95": ci(boot["hit_a"]),
                "hit_baseline_ci95": ci(boot["hit_b"]),
                "hit_diff_ci95": ci(boot["hit_a"] - boot["hit_b"]),
                "coverage90_poisson": float(np.mean((test.y >= lo) & (test.y <= hi))),
                "coverage90_negbin": float(
                    np.mean((test.y >= lo_nb) & (test.y <= hi_nb))
                ),
            },
        }
        log.info(
            "%s: %s", name, json.dumps(results["variants"][name]["test"], indent=None)
        )  # type: ignore[index]

    results["n_fit_rows"] = len(fit)
    results["n_test_rows"] = len(test)
    results["n_stations"] = len(kept)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    log.info("wrote %s", args.out / "results.json")


if __name__ == "__main__":
    main()
