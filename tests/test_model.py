"""Verification of the Poisson GLM against mathematics known to be true."""

import numpy as np
import pytest
from conftest import simulate_design

from bluebikes_demand.model import NegativeBinomialDemandModel, PoissonDemandModel


def test_recovers_known_parameters(rng):
    d, theta = simulate_design(rng, n_stations=8, n_days=56)
    model = PoissonDemandModel(8, covariates=("neighbors",))
    res = model.fit(d)
    assert res.converged
    z = (res.params - theta) / np.sqrt(np.diag(res.cov_model))
    # With ~40 parameters, all |z| < 4 holds with probability > 0.99.
    assert np.max(np.abs(z)) < 4
    assert abs(res.params[-1] - 0.3) < 0.05


def test_score_equations_hold(rng):
    """At the MLE X^T (y - mu) = 0, so fitted totals equal observed totals."""
    d, _ = simulate_design(rng)
    model = PoissonDemandModel(8, covariates=("neighbors",))
    model.fit(d)
    mu = model.predict_rate(d)
    np.testing.assert_allclose(
        np.bincount(d.station, weights=mu),
        np.bincount(d.station, weights=d.y),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.bincount(d.hour, weights=mu), np.bincount(d.hour, weights=d.y), rtol=1e-6
    )
    np.testing.assert_allclose(
        np.sum(mu * np.log1p(d.neighbors)),
        np.sum(d.y * np.log1p(d.neighbors)),
        rtol=1e-6,
    )


def test_main_effects_closed_form(rng):
    """Closed-form MLE of the mutual-independence log-linear model.

    On a complete, balanced station x hour x weekday grid the MLE is
    mu_ihk = n_i.. n_.h. n_..k / n^2 per cell (Agresti, Categorical Data
    Analysis, 3rd ed., sec. 9.2); each cell here is repeated W weeks.
    """
    d, _ = simulate_design(rng, n_stations=8, n_days=28)  # exactly 4 full weeks
    model = PoissonDemandModel(8, covariates=())
    model.fit(d)
    mu = model.predict_rate(d)
    n = d.y.sum()
    ni = np.bincount(d.station, weights=d.y)
    nh = np.bincount(d.hour, weights=d.y)
    nk = np.bincount(d.dow, weights=d.y)
    weeks = 4
    expected = ni[d.station] * nh[d.hour] * nk[d.dow] / n**2 / weeks
    np.testing.assert_allclose(mu, expected, rtol=1e-7)


def test_matches_statsmodels(rng):
    sm = pytest.importorskip("statsmodels.api")
    d, _ = simulate_design(rng, n_stations=5, n_days=14)
    model = PoissonDemandModel(5, covariates=("neighbors",))
    res = model.fit(d)
    x = model.design_matrix(d).toarray()
    ref = sm.GLM(d.y, x, family=sm.families.Poisson()).fit(tol=1e-12)
    np.testing.assert_allclose(res.params, ref.params, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.sqrt(np.diag(res.cov_model)), ref.bse, rtol=1e-5)


def test_dispersion_near_one_for_poisson_data(rng):
    d, _ = simulate_design(rng, n_days=56)
    res = PoissonDemandModel(8, covariates=("neighbors",)).fit(d)
    assert 0.9 < res.dispersion < 1.1
    assert res.nb_alpha < 0.05


def test_dispersion_detects_overdispersion(rng):
    d, _ = simulate_design(rng, n_days=56)
    model = PoissonDemandModel(8, covariates=("neighbors",))
    model.fit(d)
    lam = model.predict_rate(d)
    a = 0.5  # NB2: Var = lam + a lam^2
    y_nb = rng.negative_binomial(1 / a, 1 / (1 + a * lam))
    d2 = type(d)(y_nb, d.station, d.hour, d.dow, d.time, d.neighbors, d.own_lag)
    res = PoissonDemandModel(8, covariates=("neighbors",)).fit(d2)
    assert res.dispersion > 1.2
    assert abs(res.nb_alpha - a) < 0.15


def test_unknown_covariate_rejected():
    with pytest.raises(ValueError):
        PoissonDemandModel(3, covariates=("weather",))


def test_negbin_matches_statsmodels_and_known_alpha(rng):
    """NB2 MLE matches statsmodels, and recovers a known dispersion."""
    sm = pytest.importorskip("statsmodels.api")
    d, theta = simulate_design(rng, n_stations=4, n_days=21, delta=0.3)
    pois = PoissonDemandModel(4, covariates=("neighbors",))
    mu = np.exp(pois.design_matrix(d) @ theta)
    a = 0.35
    y = rng.negative_binomial(1 / a, 1 / (1 + a * mu))
    d2 = type(d)(y, d.station, d.hour, d.dow, d.time, d.neighbors, d.own_lag)
    model = NegativeBinomialDemandModel(4, covariates=("neighbors",))
    res = model.fit(d2)
    assert res.converged
    assert abs(res.nb_alpha - a) < 0.08
    x = model.design_matrix(d2).toarray()
    ref = sm.NegativeBinomial(d2.y, x).fit(disp=0, maxiter=100)
    np.testing.assert_allclose(res.params, ref.params[:-1], rtol=1e-3, atol=1e-4)


def test_negbin_dispersion_matches_statsmodels_on_either_scale(rng):
    """NB2 dispersion matches statsmodels alpha, or the log of that alpha.

    ``NegativeBinomial.fit`` optimizes the log of the dispersion and converts
    it back to alpha for most solvers. Comparing against both scales keeps the
    check valid either way.
    """
    sm = pytest.importorskip("statsmodels.api")
    d, theta = simulate_design(rng, n_stations=4, n_days=21, delta=0.3)
    pois = PoissonDemandModel(4, covariates=("neighbors",))
    mu = np.exp(pois.design_matrix(d) @ theta)
    a = 0.35
    y = rng.negative_binomial(1 / a, 1 / (1 + a * mu))
    d2 = type(d)(y, d.station, d.hour, d.dow, d.time, d.neighbors, d.own_lag)
    model = NegativeBinomialDemandModel(4, covariates=("neighbors",))
    res = model.fit(d2)
    assert res.converged
    ref = sm.NegativeBinomial(d2.y, model.design_matrix(d2).toarray()).fit(
        disp=0, maxiter=100
    )
    reported = float(ref.params[-1])
    assert np.isclose(res.nb_alpha, reported, rtol=1e-2, atol=1e-3) or np.isclose(
        res.nb_alpha, np.exp(reported), rtol=1e-2, atol=1e-3
    )
