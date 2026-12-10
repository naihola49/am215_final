"""Numbers and figures for the final report that the main pipeline does not write.

Run from the repo root (uses the cached panel in data/processed/)::

    uv run python scripts/report_extras.py --seed 215

Fit on target hours before 2026-10-01 at r = 1000 m, score October 2026, and
add to the main results:

* a frozen baseline (slot mean as of 30 September) and a frozen slot median,
  so the model and the baseline see the same information;
* the Poisson median as a point prediction (MAE is minimised by a median);
* day-block bootstrap intervals for every score and for the dispersion;
* a cluster-robust interval for the NB2 dispersion ``a``;
* held-out log score of Poisson and NB2;
* coverage of 90% predictive intervals by predicted rate, next to the
  coverage the Poisson model itself implies (discreteness check);
* an extension that adds the log slot average as a covariate (station-specific
  daily shape), and the hour-of-day profile figure.

Writes ``results/report_extras.json`` and ``results/figures/*.png``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import special, stats

from bluebikes_demand.baseline import HistoricalAverageBaseline
from bluebikes_demand.cli import TEST_START, get_panel, restrict_to_fitted
from bluebikes_demand.features import Design, build_design
from bluebikes_demand.metrics import hit_rate, mae, paired_bootstrap, station_sigma
from bluebikes_demand.model import NegativeBinomialDemandModel, PoissonDemandModel

log = logging.getLogger("bluebikes_demand.extras")

RADIUS_M = 1000.0
COVARIATES = ("neighbors", "own_lag")
SLOT_OFFSET = 0.1  # c in log(B + c) for the slot-informed extension
UNITS = "departures per station-hour"


def ci(v: np.ndarray) -> list[float]:
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def slot_frame(d: Design) -> pd.DataFrame:
    return pd.DataFrame(
        {"station": d.station, "dow": d.dow, "hour": d.hour, "y": d.y.astype(float)}
    )


def frozen_slot(train: Design, test: Design, how: str) -> np.ndarray:
    """Slot mean or median from the training rows, looked up for the test rows."""
    keys = ["station", "dow", "hour"]
    tab = slot_frame(train).groupby(keys)["y"].agg(how)
    fb = slot_frame(train).groupby("station")["y"].agg(how)
    new = slot_frame(test)
    pred = tab.reindex(pd.MultiIndex.from_frame(new[keys])).to_numpy()
    fallback = new["station"].map(fb).fillna(0.0).to_numpy()
    return np.where(np.isnan(pred), fallback, pred)


def prior_slot_mean(d: Design) -> np.ndarray:
    """Mean of strictly earlier same-slot hours for every row (NaN if none)."""
    f = slot_frame(d)
    f["t"] = d.time
    f = f.sort_values("t", kind="stable")
    g = f.groupby(["station", "dow", "hour"])["y"]
    prior_n = g.cumcount()
    prior_sum = g.cumsum() - f["y"]
    out = pd.Series(
        (prior_sum / prior_n.where(prior_n > 0)).to_numpy(), index=f.index
    ).sort_index()
    return out.to_numpy()


class SlotPoissonModel(PoissonDemandModel):
    """Poisson model with one more column, ``log(B + c)`` of the slot average."""

    def __init__(self, n_stations: int, covariates: tuple[str, ...]) -> None:
        super().__init__(n_stations, covariates)
        self.slot_log: np.ndarray | None = None

    @property
    def n_params(self) -> int:
        return super().n_params + 1

    @property
    def names(self) -> list[str]:
        return super().names + ["delta[slot]"]

    def design_matrix(self, d: Design) -> sp.csr_matrix:
        assert self.slot_log is not None and len(self.slot_log) == len(d)
        base = super().design_matrix(d)[:, : self.n_params - 1]
        col = sp.csr_matrix(self.slot_log[:, None])
        return sp.hstack([base, col], format="csr")


def day_bootstrap_ratio(
    num: np.ndarray, den: np.ndarray, day: np.ndarray, rng: np.random.Generator, b: int
) -> np.ndarray:
    """Bootstrap sum(num)/sum(den) by resampling whole days."""
    _, cl = np.unique(day, return_inverse=True)
    g = cl.max() + 1
    sn = np.bincount(cl, weights=num, minlength=g)
    sd = np.bincount(cl, weights=den, minlength=g)
    draws = rng.integers(0, g, size=(b, g))
    w = np.stack([np.bincount(r, minlength=g) for r in draws]).astype(float)
    return (w @ sn) / (w @ sd)


def nb_alpha_interval(
    y: np.ndarray, mu: np.ndarray, alpha: float, day: np.ndarray
) -> dict[str, float]:
    """Model-based and day-clustered standard errors for the NB2 ``a``.

    Uses the per-row score in ``a`` (chain rule from the score in r = 1/a) and
    the total second derivative; ``a`` and the mean parameters are
    asymptotically orthogonal in NB2, so the ``a`` block is used alone.
    """
    r = 1.0 / alpha
    rp = r + mu
    s = special.digamma(y + r) - special.digamma(r) + np.log(r / rp) + (mu - y) / rp
    score_rows = -(r**2) * s
    _, _, hess = NegativeBinomialDemandModel._nb_parts(y, mu, alpha)
    se_model = float(np.sqrt(-1.0 / hess))
    _, cl = np.unique(day, return_inverse=True)
    gsum = np.bincount(cl, weights=score_rows)
    se_cluster = float(np.sqrt(np.sum(gsum**2)) / abs(hess))
    return {
        "estimate": alpha,
        "se_model": se_model,
        "se_cluster": se_cluster,
        "lo95": alpha - 1.959964 * se_cluster,
        "hi95": alpha + 1.959964 * se_cluster,
    }


def nb_params(lam: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    n = 1.0 / alpha
    return n, n / (n + lam)


def main(argv: list[str] | None = None) -> None:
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
    figdir = args.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    panel = get_panel(args.raw, args.cache)
    design = build_design(panel, radius_m=RADIUS_M)
    train = design.subset(np.asarray(design.time < TEST_START))
    test_all = design.subset(np.asarray(design.time >= TEST_START))
    train, test, kept = restrict_to_fitted(train, test_all)
    n_st = int(train.station.max()) + 1
    y = test.y.astype(float)
    day_test = test.time.normalize().asi8
    day_train = train.time.normalize().asi8
    sigma = station_sigma(train, n_st)[test.station]

    # ---- models
    pois = PoissonDemandModel(n_st, covariates=COVARIATES)
    pr = pois.fit(train)
    mu_tr = pois.predict_rate(train)
    lam_p = pois.predict_rate(test)
    nbm = NegativeBinomialDemandModel(n_st, covariates=COVARIATES)
    nr = nbm.fit(train, start_theta=pr.params, start_alpha=pr.nb_alpha)
    lam_n = nbm.predict_rate(test)
    alpha = nr.nb_alpha
    log.info("poisson and NB2 fitted; a = %.4f", alpha)

    # ---- baselines (no model): expanding mean, frozen mean, frozen median
    b_exp = HistoricalAverageBaseline(expanding=True).fit(train).predict(test)
    b_frz = HistoricalAverageBaseline(expanding=False).fit(train).predict(test)
    b_med = frozen_slot(train, test, "median")

    # ---- slot-informed extension
    slot = SlotPoissonModel(n_st, covariates=COVARIATES)
    # A slot with no earlier hours yet has no history: treat its average as 0.
    b_prior = np.nan_to_num(prior_slot_mean(train), nan=0.0)
    train_s = train
    slot.slot_log = np.log(b_prior + SLOT_OFFSET)
    sres = slot.fit(train_s)
    slot.slot_log = np.log(b_frz + SLOT_OFFSET)
    lam_s = slot.predict_rate(test)
    slot_coef = slot.summary(robust=True).loc["delta[slot]"].to_dict()
    log.info("slot model fitted on %d rows: %s", len(train_s), slot_coef)

    preds = {
        "baseline_expanding_mean": b_exp,
        "baseline_frozen_mean": b_frz,
        "baseline_frozen_median": b_med,
        "poisson_mean": lam_p,
        "poisson_median": stats.poisson.median(lam_p),
        "negbin_mean": lam_n,
        "negbin_median": stats.nbinom.median(*nb_params(lam_n, alpha)),
        "slot_poisson_mean": lam_s,
        "slot_poisson_median": stats.poisson.median(lam_s),
        "always_zero": np.zeros_like(y),
    }
    ref = b_frz
    scores: dict[str, dict[str, object]] = {}
    for name, p in preds.items():
        boot = paired_bootstrap(y, p, ref, sigma, day_test, rng, n_boot=args.n_boot)
        scores[name] = {
            "mae": mae(y, p),
            "hit": hit_rate(y, p, sigma),
            "mae_ci95": ci(boot["mae_a"]),
            "hit_ci95": ci(boot["hit_a"]),
            "mae_minus_frozen_baseline_ci95": ci(boot["mae_a"] - boot["mae_b"]),
            "hit_minus_frozen_baseline_ci95": ci(boot["hit_a"] - boot["hit_b"]),
        }
        log.info(
            "%-26s MAE %.4f  hit %.4f", name, scores[name]["mae"], scores[name]["hit"]
        )
    # Matched-rule comparisons: median vs median, mean vs mean.
    pair = paired_bootstrap(
        y, preds["poisson_median"], b_med, sigma, day_test, rng, n_boot=args.n_boot
    )
    pair_slot = paired_bootstrap(
        y, preds["slot_poisson_median"], b_med, sigma, day_test, rng, args.n_boot
    )
    matched = {
        "poisson_median_minus_frozen_median_mae_ci95": ci(
            pair["mae_a"] - pair["mae_b"]
        ),
        "slot_median_minus_frozen_median_mae_ci95": ci(
            pair_slot["mae_a"] - pair_slot["mae_b"]
        ),
    }

    # ---- uncertainty in the dispersion (train residuals, day blocks)
    y_tr = train.y.astype(float)
    r2 = (y_tr - mu_tr) ** 2
    phi_draws = day_bootstrap_ratio(
        r2 / mu_tr, np.ones_like(y_tr), day_train, rng, 1000
    )
    phi_draws *= len(y_tr) / (len(y_tr) - pois.n_params)
    a_draws = day_bootstrap_ratio(r2 - mu_tr, mu_tr**2, day_train, rng, 1000)
    disp = {
        "pearson_phi": pr.dispersion,
        "pearson_phi_ci95": ci(phi_draws),
        "moment_a": pr.nb_alpha,
        "moment_a_ci95": ci(a_draws),
        "nb_mle_a": nb_alpha_interval(y_tr, nbm.predict_rate(train), alpha, day_train),
    }

    # ---- held-out log score (mean log predictive probability per hour)
    lp_p = stats.poisson.logpmf(test.y, lam_p)
    lp_n = stats.nbinom.logpmf(test.y, *nb_params(lam_n, alpha))
    diff_draws = day_bootstrap_ratio(lp_n - lp_p, np.ones_like(y), day_test, rng, 1000)
    logscore = {
        "poisson": float(lp_p.mean()),
        "negbin": float(lp_n.mean()),
        "negbin_minus_poisson_ci95": ci(diff_draws),
    }

    # ---- 90% interval coverage by predicted rate, and model-implied mass
    lo_p, hi_p = stats.poisson.ppf(0.05, lam_p), stats.poisson.ppf(0.95, lam_p)
    n_nb, p_nb = nb_params(lam_n, alpha)
    lo_n, hi_n = stats.nbinom.ppf(0.05, n_nb, p_nb), stats.nbinom.ppf(0.95, n_nb, p_nb)
    in_p = (y >= lo_p) & (y <= hi_p)
    in_n = (y >= lo_n) & (y <= hi_n)
    mass_p = stats.poisson.cdf(hi_p, lam_p) - stats.poisson.cdf(lo_p - 1, lam_p)
    mass_n = stats.nbinom.cdf(hi_n, n_nb, p_nb) - stats.nbinom.cdf(lo_n - 1, n_nb, p_nb)
    edges = [0, 0.25, 0.5, 1, 2, 4, np.inf]
    lab = ["<0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", ">4"]
    bins = pd.cut(lam_p, edges, right=False, labels=lab)
    cov = (
        pd.DataFrame(
            {
                "bin": bins,
                "poisson": in_p,
                "negbin": in_n,
                "poisson_implied": mass_p,
                "negbin_implied": mass_n,
            }
        )
        .groupby("bin", observed=False)
        .agg(
            share=("poisson", "size"),
            poisson=("poisson", "mean"),
            negbin=("negbin", "mean"),
            poisson_implied=("poisson_implied", "mean"),
            negbin_implied=("negbin_implied", "mean"),
        )
    )
    cov["share"] = cov["share"] / len(y)
    coverage = {
        "poisson": float(in_p.mean()),
        "negbin": float(in_n.mean()),
        "poisson_implied": float(mass_p.mean()),
        "negbin_implied": float(mass_n.mean()),
        "by_rate": cov.reset_index().to_dict(orient="records"),
    }

    summ = pois.summary(robust=True)
    summ_model = pois.summary(robust=False)
    se_all = np.sqrt(np.diag(pr.cov_cluster))
    full = pd.DataFrame(
        {
            "estimate": pr.params,
            "se": se_all,
            "lo95": pr.params - 1.959964 * se_all,
            "hi95": pr.params + 1.959964 * se_all,
        },
        index=pois.names,
    )
    full.to_csv(args.out / "coefficients_poisson_full.csv")
    se_alpha = se_all[:n_st]
    out = {
        "seed": args.seed,
        "radius_m": RADIUS_M,
        "n_stations": int(len(kept)),
        "n_train": len(train),
        "n_test": len(test),
        "test_mean": float(y.mean()),
        "test_share_zero": float(np.mean(test.y == 0)),
        "test_sd": float(y.std()),
        "median_station_sigma": float(np.nanmedian(station_sigma(train, n_st))),
        "alpha_cluster_se_median": float(np.median(se_alpha)),
        "alpha_cluster_se_q90": float(np.quantile(se_alpha, 0.9)),
        "alpha_cluster_se_max": float(se_alpha.max()),
        "poisson_converged": pr.converged,
        "poisson_grad_norm": pr.grad_norm,
        "negbin_converged": nr.converged,
        "delta_cluster": summ.loc[[f"delta[{c}]" for c in COVARIATES]].to_dict(
            orient="index"
        ),
        "delta_model_se": summ_model.loc[
            [f"delta[{c}]" for c in COVARIATES], "se"
        ].to_dict(),
        "scores": scores,
        "matched_rule": matched,
        "dispersion": disp,
        "logscore": logscore,
        "coverage90": coverage,
        "slot_model": {
            "offset_c": SLOT_OFFSET,
            "n_train": len(train_s),
            "delta_slot": slot_coef,
            "delta": slot.summary(robust=True)
            .loc[[f"delta[{c}]" for c in COVARIATES]]
            .to_dict(orient="index"),
            "converged": sres.converged,
            "dispersion": sres.dispersion,
        },
    }
    (args.out / "report_extras.json").write_text(json.dumps(out, indent=2, default=str))
    log.info("wrote %s", args.out / "report_extras.json")

    # ---- figures
    beta = summ.loc[[f"beta[{h}]" for h in range(1, 24)]]
    hrs = np.arange(24)
    est = np.r_[1.0, np.exp(beta["estimate"].to_numpy())]
    lo = np.r_[1.0, np.exp(beta["lo95"].to_numpy())]
    hi = np.r_[1.0, np.exp(beta["hi95"].to_numpy())]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.fill_between(hrs, lo, hi, color="#c46b2e", alpha=0.25, label="95% interval")
    ax.plot(hrs, est, marker="o", color="#c46b2e", label=r"$e^{\hat\beta_h}$")
    ax.set_yscale("log")
    ax.set_yticks([0.4, 0.6, 1, 1.5, 2, 3, 4])
    ax.set_yticklabels(["0.4", "0.6", "1", "1.5", "2", "3", "4"])
    ax.minorticks_off()
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day h (local time, hour starting)")
    ax.set_ylabel("Rate multiplier vs. 00:00\n(dimensionless, log scale)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figdir / "hour_profile.png", dpi=200)
    plt.close(fig)

    order = [
        ("baseline_expanding_mean", "Slot mean, updating (M2 baseline)"),
        ("baseline_frozen_mean", "Slot mean, frozen 30 Sep (baseline)"),
        ("baseline_frozen_median", "Slot median, frozen 30 Sep (baseline)"),
        ("poisson_mean", "Poisson mean"),
        ("poisson_median", "Poisson median"),
        ("negbin_mean", "Negative binomial mean"),
        ("slot_poisson_median", "Slot-informed Poisson median"),
    ]
    vals = np.array([scores[k]["mae"] for k, _ in order])
    los = np.array([scores[k]["mae_ci95"][0] for k, _ in order])
    his = np.array([scores[k]["mae_ci95"][1] for k, _ in order])
    colors = ["#4c5a67"] * 3 + ["#c46b2e"] * 2 + ["#2f6f4e", "#6b4c9a"]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ypos = np.arange(len(order))[::-1]
    ax.barh(ypos, vals, color=colors, height=0.65)
    ax.errorbar(
        vals, ypos, xerr=[vals - los, his - vals], fmt="none", ecolor="k", capsize=3
    )
    for yp, v, h in zip(ypos, vals, his, strict=True):
        ax.text(h + 0.006, yp, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(ypos)
    ax.set_yticklabels([lbl for _, lbl in order], fontsize=8)
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel(f"Mean absolute error, October 2026 ({UNITS})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figdir / "mae_comparison.png", dpi=200)
    plt.close(fig)

    frame = pd.DataFrame(
        {
            "day": test.time.floor("D"),
            "frozen": np.abs(y - lam_p) - np.abs(y - b_frz),
            "expanding": np.abs(y - lam_p) - np.abs(y - b_exp),
        }
    )
    daily = frame.groupby("day")[["frozen", "expanding"]].mean()
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.axhline(0, color="#666666", linewidth=1)
    ax.plot(
        daily.index.day,
        daily["expanding"],
        marker="o",
        color="#c46b2e",
        label="vs. updating slot mean",
    )
    ax.plot(
        daily.index.day,
        daily["frozen"],
        marker="s",
        color="#2f6f4e",
        label="vs. slot mean frozen 30 Sep",
    )
    ax.set_xlabel("Day of October 2026")
    ax.set_ylabel(f"Poisson MAE $-$ baseline MAE\n({UNITS})", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figdir / "daily_gap.png", dpi=200)
    plt.close(fig)

    xs = np.arange(len(lab))
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.axhline(0.9, color="#666666", linewidth=1, linestyle="--", label="nominal 90%")
    ax.plot(xs, cov["poisson"], marker="o", color="#c46b2e", label="Poisson, observed")
    ax.plot(
        xs,
        cov["poisson_implied"],
        marker="o",
        linestyle=":",
        color="#c46b2e",
        label="Poisson, mass the model puts in its own interval",
    )
    ax.plot(xs, cov["negbin"], marker="s", color="#2f6f4e", label="NB2, observed")
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [f"{b}\n({s:.0%})" for b, s in zip(lab, cov["share"], strict=True)],
        fontsize=8,
    )
    ax.set_xlabel(
        r"Predicted Poisson rate $\hat\lambda$ (departures per hour); "
        "share of October hours in brackets"
    )
    ax.set_ylabel("Share of hours inside\nthe 90% interval")
    ax.set_ylim(0.75, 1.01)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figdir / "coverage.png", dpi=200)
    plt.close(fig)
    log.info("wrote figures to %s", figdir)


if __name__ == "__main__":
    main()
