"""Fit the NB2 model on the October holdout and write comparison figures.

Uses the radius already chosen for the Poisson model (1000 m) and the same
split: fit on hours before October 2026, score October. The mean equation is
the milestone specification, station + hour + weekday + neighbor sum + own lag.

Run from the repo root::

    uv run python -m bluebikes_demand.negbin_run --out results_nb
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special, stats

from bluebikes_demand.baseline import HistoricalAverageBaseline
from bluebikes_demand.cli import TEST_START, get_panel, restrict_to_fitted
from bluebikes_demand.features import build_design
from bluebikes_demand.metrics import hit_rate, mae, paired_bootstrap, station_sigma
from bluebikes_demand.model import NegativeBinomialDemandModel, PoissonDemandModel

log = logging.getLogger("bluebikes_demand.negbin")

RADIUS_M = 1000.0
COVARIATES = ("neighbors", "own_lag")


def _coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def _ci(v: np.ndarray) -> list[float]:
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def _nb_interval(lam: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    n = 1.0 / alpha
    p = n / (n + lam)
    return stats.nbinom.ppf(0.05, n, p), stats.nbinom.ppf(0.95, n, p)


def _daily_gap(
    times: pd.DatetimeIndex,
    y: np.ndarray,
    baseline: np.ndarray,
    poisson: np.ndarray,
    negbin: np.ndarray,
    path: Path,
) -> None:
    """Daily extra absolute error of each model relative to the baseline."""
    frame = pd.DataFrame(
        {
            "day": times.floor("D"),
            "poisson": np.abs(y - poisson) - np.abs(y - baseline),
            "negbin": np.abs(y - negbin) - np.abs(y - baseline),
        }
    )
    daily = frame.groupby("day", observed=True)[["poisson", "negbin"]].mean()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(daily))
    ax.axhline(0, color="#666666", linewidth=1)
    ax.plot(x, daily["poisson"], marker="o", color="#c46b2e", label="Poisson mean")
    ax.plot(
        x,
        daily["negbin"],
        marker="o",
        color="#2f6f4e",
        label="Negative binomial mean",
    )
    step = max(len(daily) // 8, 1)
    ticks = x[::step]
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [daily.index[i].strftime("%b %d") for i in ticks], rotation=45, ha="right"
    )
    ax.set_ylabel("Extra absolute error versus the baseline")
    ax.set_title("October 2026 daily gap from the weekday-hour baseline")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _score_bars(metrics: pd.DataFrame, path: Path) -> None:
    """MAE and one-sigma hit rate for baseline, Poisson, and NB2."""
    order = ["baseline", "poisson", "negbin"]
    labels = ["Weekday-hour\naverage", "Poisson\nmean", "Negative\nbinomial mean"]
    frame = metrics.set_index("model").loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
    colors = ["#4c5a67", "#c46b2e", "#2f6f4e"]
    for ax, col, title, ylim in (
        (axes[0], "mae", "Mean absolute error", None),
        (axes[1], "hit", "Share within 1 station SD", (0.75, 0.9)),
    ):
        bars = ax.bar(labels, frame[col], color=colors, width=0.72)
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ylim is not None:
            ax.set_ylim(*ylim)
        for bar, val in zip(bars, frame[col], strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _variance_curve(alpha: float, path: Path) -> None:
    """Poisson variance λ against the fitted NB2 variance λ + a λ²."""
    lam = np.linspace(0.05, 8, 200)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(lam, lam, color="#c46b2e", label="Poisson  Var = λ")
    ax.plot(
        lam,
        lam + alpha * lam**2,
        color="#2f6f4e",
        label=f"NB2  Var = λ + {alpha:.3f} λ²",
    )
    ax.set_xlabel("Fitted mean λ")
    ax.set_ylabel("Variance")
    ax.set_title("Variance the two likelihoods assume")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Fit Poisson and NB2, score October, and write ``results_nb``."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("data/processed/panel"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("results_nb"))
    ap.add_argument("--seed", type=int, default=215)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--radius", type=float, default=RADIUS_M)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    panel = get_panel(args.raw, args.cache)
    design = build_design(panel, radius_m=args.radius)
    train = design.subset(np.asarray(design.time < TEST_START))
    test_all = design.subset(np.asarray(design.time >= TEST_START))
    train, test, kept = restrict_to_fitted(train, test_all)
    n_stations = int(train.station.max()) + 1
    log.info(
        "radius %.0f m, stations %d, train %d, test %d",
        args.radius,
        n_stations,
        len(train),
        len(test),
    )

    t0 = time.perf_counter()
    poisson = PoissonDemandModel(n_stations, covariates=COVARIATES)
    pois = poisson.fit(train)
    log.info("poisson fit %.1fs, iters %d", time.perf_counter() - t0, pois.n_iter)
    t1 = time.perf_counter()
    negbin = NegativeBinomialDemandModel(n_stations, covariates=COVARIATES)
    nb = negbin.fit(train, start_theta=pois.params, start_alpha=pois.nb_alpha)
    log.info(
        "nb2 fit %.1fs, iters %d, a %.4f, converged %s",
        time.perf_counter() - t1,
        nb.n_iter,
        nb.nb_alpha,
        nb.converged,
    )

    lam_p = poisson.predict_rate(test)
    lam_n = negbin.predict_rate(test)
    base = HistoricalAverageBaseline(expanding=True).fit(train).predict(test)
    sigma = station_sigma(train, n_stations)[test.station]
    med_p = stats.poisson.median(lam_p)
    n_param = 1.0 / nb.nb_alpha
    med_n = stats.nbinom.median(n_param, n_param / (n_param + lam_n))

    y = test.y
    lo_p, hi_p = stats.poisson.ppf(0.05, lam_p), stats.poisson.ppf(0.95, lam_p)
    lo_plug, hi_plug = _nb_interval(lam_p, max(pois.nb_alpha, 1e-9))
    lo_n, hi_n = _nb_interval(lam_n, nb.nb_alpha)

    cluster = test.time.normalize().asi8
    boot_p = paired_bootstrap(y, lam_p, base, sigma, cluster, rng, n_boot=args.n_boot)
    boot_n = paired_bootstrap(y, lam_n, base, sigma, cluster, rng, n_boot=args.n_boot)
    boot_np = paired_bootstrap(y, lam_n, lam_p, sigma, cluster, rng, n_boot=args.n_boot)

    rows = [
        {
            "model": "baseline",
            "mae": mae(y, base),
            "hit": hit_rate(y, base, sigma),
            "coverage90": np.nan,
        },
        {
            "model": "poisson",
            "mae": mae(y, lam_p),
            "hit": hit_rate(y, lam_p, sigma),
            "coverage90": _coverage(y, lo_p, hi_p),
        },
        {
            "model": "poisson_median",
            "mae": mae(y, med_p),
            "hit": hit_rate(y, med_p, sigma),
            "coverage90": np.nan,
        },
        {
            "model": "negbin",
            "mae": mae(y, lam_n),
            "hit": hit_rate(y, lam_n, sigma),
            "coverage90": _coverage(y, lo_n, hi_n),
        },
        {
            "model": "negbin_median",
            "mae": mae(y, med_n),
            "hit": hit_rate(y, med_n, sigma),
            "coverage90": np.nan,
        },
        {
            "model": "poisson_plugin_nb_interval",
            "mae": np.nan,
            "hit": np.nan,
            "coverage90": _coverage(y, lo_plug, hi_plug),
        },
    ]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out / "metrics.csv", index=False)

    pois_sum = poisson.summary(robust=True)
    nb_sum = negbin.summary(robust=True)
    pois_sum.to_csv(args.out / "coefficients_poisson.csv")
    nb_sum.to_csv(args.out / "coefficients_negbin.csv")
    coef = pd.DataFrame(
        {
            "term": list(COVARIATES),
            "poisson": [
                float(pois_sum.loc[f"delta[{c}]", "estimate"]) for c in COVARIATES
            ],
            "poisson_se": [
                float(pois_sum.loc[f"delta[{c}]", "se"]) for c in COVARIATES
            ],
            "negbin": [
                float(nb_sum.loc[f"delta[{c}]", "estimate"]) for c in COVARIATES
            ],
            "negbin_se": [float(nb_sum.loc[f"delta[{c}]", "se"]) for c in COVARIATES],
        }
    )
    coef.to_csv(args.out / "delta_comparison.csv", index=False)

    poisson_full = float(pois.loglik - np.sum(special.gammaln(train.y + 1.0)))
    results = {
        "seed": args.seed,
        "radius_m": args.radius,
        "covariates": list(COVARIATES),
        "n_stations": int(len(kept)),
        "n_train": len(train),
        "n_test": len(test),
        "poisson": {
            "converged": pois.converged,
            "n_iter": pois.n_iter,
            "loglik_kernel": pois.loglik,
            "loglik_full": poisson_full,
            "dispersion": pois.dispersion,
            "moment_alpha": pois.nb_alpha,
        },
        "negbin": {
            "converged": nb.converged,
            "n_iter": nb.n_iter,
            "loglik_full": nb.loglik,
            "dispersion": nb.dispersion,
            "alpha_mle": nb.nb_alpha,
            "grad_norm": nb.grad_norm,
        },
        "test": {
            "mae_baseline": rows[0]["mae"],
            "hit_baseline": rows[0]["hit"],
            "mae_poisson": rows[1]["mae"],
            "hit_poisson": rows[1]["hit"],
            "mae_negbin": rows[3]["mae"],
            "hit_negbin": rows[3]["hit"],
            "mae_poisson_minus_baseline_ci95": _ci(boot_p["mae_a"] - boot_p["mae_b"]),
            "mae_negbin_minus_baseline_ci95": _ci(boot_n["mae_a"] - boot_n["mae_b"]),
            "mae_negbin_minus_poisson_ci95": _ci(boot_np["mae_a"] - boot_np["mae_b"]),
            "hit_poisson_minus_baseline_ci95": _ci(boot_p["hit_a"] - boot_p["hit_b"]),
            "hit_negbin_minus_baseline_ci95": _ci(boot_n["hit_a"] - boot_n["hit_b"]),
            "coverage90_poisson": rows[1]["coverage90"],
            "coverage90_plugin_nb": rows[5]["coverage90"],
            "coverage90_negbin": rows[3]["coverage90"],
        },
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2))

    _score_bars(metrics, args.out / "mae_hit.png")
    _daily_gap(test.time, y, base, lam_p, lam_n, args.out / "daily_gap.png")
    _variance_curve(nb.nb_alpha, args.out / "variance.png")
    log.info("wrote %s", args.out)
    log.info("metrics\n%s", metrics.to_string(index=False))


if __name__ == "__main__":
    main()
