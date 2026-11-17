import numpy as np
import pandas as pd
from conftest import make_design

from bluebikes_demand.metrics import hit_rate, mae, paired_bootstrap, station_sigma


def test_metrics_by_hand():
    y = np.array([0, 2, 5])
    yhat = np.array([1.0, 2.0, 1.0])
    assert mae(y, yhat) == (1 + 0 + 4) / 3
    assert hit_rate(y, yhat, np.array([1.0, 1.0, 1.0])) == 2 / 3


def test_station_sigma_matches_numpy():
    d = make_design(
        pd.date_range("2026-03-02", periods=6, freq="h"),
        [0, 1, 0, 1, 0, 1],
        [1, 5, 3, 5, 8, 2],
    )
    s = station_sigma(d, 2)
    np.testing.assert_allclose(
        s, [np.std([1, 3, 8], ddof=1), np.std([5, 5, 2], ddof=1)]
    )


def test_paired_bootstrap_identical_predictors_have_zero_difference(rng):
    y = rng.poisson(3, 200)
    p = y + rng.normal(0, 1, 200)
    out = paired_bootstrap(
        y, p, p, np.ones(200), np.repeat(np.arange(20), 10), rng, 200
    )
    np.testing.assert_allclose(out["mae_a"], out["mae_b"])
