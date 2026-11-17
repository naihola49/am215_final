r"""Evaluation metrics: mean absolute error and the one-sigma hit rate.

For predictions :math:`\hat Y_j` of counts :math:`Y_j`,

.. math::

    \mathrm{MAE} = \frac1N \sum_j |\hat Y_j - Y_j|, \qquad
    \mathrm{Hit} = \frac1N \sum_j \mathbf 1\big[|\hat Y_j - Y_j| \le \sigma_{i(j)}\big],

where :math:`\sigma_i` is the standard deviation of station ``i``'s hourly
departures over the training period.
"""

from __future__ import annotations

import numpy as np

from bluebikes_demand.features import Design


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean absolute error.

    Parameters
    ----------
    y, yhat : numpy.ndarray
        Observed and predicted counts.

    Returns
    -------
    float
    """
    return float(np.mean(np.abs(np.asarray(yhat, float) - np.asarray(y, float))))


def station_sigma(train: Design, n_stations: int) -> np.ndarray:
    """Per-station standard deviation of hourly departures in the training rows.

    Parameters
    ----------
    train : Design
    n_stations : int

    Returns
    -------
    numpy.ndarray
        Shape ``(n_stations,)``; NaN for stations with fewer than two rows.
    """
    y = train.y.astype(np.float64)
    n = np.bincount(train.station, minlength=n_stations).astype(np.float64)
    s1 = np.bincount(train.station, weights=y, minlength=n_stations)
    s2 = np.bincount(train.station, weights=y * y, minlength=n_stations)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1)
    var[n < 2] = np.nan
    return np.sqrt(np.maximum(var, 0.0))


def hit_rate(y: np.ndarray, yhat: np.ndarray, sigma: np.ndarray) -> float:
    r"""Share of predictions within one station standard deviation of the truth.

    Parameters
    ----------
    y, yhat : numpy.ndarray
        Observed and predicted counts.
    sigma : numpy.ndarray
        :math:`\sigma_{i(j)}` for each row.

    Returns
    -------
    float
    """
    return float(np.mean(np.abs(np.asarray(yhat, float) - y) <= sigma))


def paired_bootstrap(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    sigma: np.ndarray,
    cluster: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> dict[str, np.ndarray]:
    """Cluster bootstrap of MAE and hit rate for two predictors on the same rows.

    Whole clusters (calendar days) are resampled with replacement so that the
    interval respects the correlation of hours within a day.

    Parameters
    ----------
    y, pred_a, pred_b, sigma : numpy.ndarray
        Observations, two prediction vectors and per-row sigma.
    cluster : numpy.ndarray
        Cluster label per row.
    rng : numpy.random.Generator
        Source of randomness; pass ``np.random.default_rng(seed)``.
    n_boot : int, default 1000

    Returns
    -------
    dict of str to numpy.ndarray
        Bootstrap draws, each of shape ``(n_boot,)``, for ``mae_a``, ``mae_b``,
        ``hit_a``, ``hit_b``.
    """
    _, cl = np.unique(cluster, return_inverse=True)
    g = cl.max() + 1
    ea = np.abs(pred_a - y)
    eb = np.abs(pred_b - y)
    ha = (ea <= sigma).astype(float)
    hb = (eb <= sigma).astype(float)
    per = np.stack(
        [
            np.bincount(cl, weights=v, minlength=g)
            for v in (ea, eb, ha, hb, np.ones_like(ea))
        ]
    )  # 5 x G cluster sums
    draws = rng.integers(0, g, size=(n_boot, g))
    w = np.stack([np.bincount(row, minlength=g) for row in draws]).astype(
        float
    )  # B x G
    tot = w @ per.T  # B x 5
    out = tot[:, :4] / tot[:, [4]]
    return {
        "mae_a": out[:, 0],
        "mae_b": out[:, 1],
        "hit_a": out[:, 2],
        "hit_b": out[:, 3],
    }
