r"""Poisson log-linear model of next-hour departures.

.. math::

    Y_{i,t+1} \sim \mathrm{Poisson}(\lambda_{i,t+1}), \qquad
    \log \lambda_{i,t+1} = \alpha_i + \beta_{h} + \gamma_{k}
        + \sum_c \delta_c \log(1 + Z_{c,i,t}),

with :math:`\beta_0 = \gamma_0 = 0` for identifiability (hour 0, Monday are the
reference levels). The proposal's model has one covariate,
:math:`Z = N_{i,t}` (neighbour departures); the station's own lag
:math:`Y_{i,t}` can be added as a second.

Fitting is maximum likelihood by Newton's method (equivalently IRLS for the
canonical log link; McCullagh & Nelder, *Generalized Linear Models*, 2nd ed.,
1989, ch. 2 and 6). The design matrix has one column per station, so it is
held sparse; the Hessian :math:`X^\top \mathrm{diag}(\lambda) X` is only
``p x p`` with ``p`` about 650.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import linalg, special

from bluebikes_demand.features import Design

N_HOURS = 24
N_DOW = 7
COVARIATES = ("neighbors", "own_lag")


@dataclass
class FitResult:
    r"""Output of :meth:`PoissonDemandModel.fit`.

    Attributes
    ----------
    params : numpy.ndarray
        Coefficient vector ``theta`` ordered as :attr:`PoissonDemandModel.names`.
    cov_model : numpy.ndarray
        Inverse Fisher information :math:`(X^\top W X)^{-1}`, the covariance
        if the Poisson model were exactly right.
    cov_cluster : numpy.ndarray
        Cluster-robust (sandwich) covariance, clustering scores by calendar day
        so within-day correlation and over-dispersion are allowed for.
    dispersion : float
        Pearson statistic :math:`\hat\phi = \sum (y-\lambda)^2/\lambda / (n-p)`;
        1 under the Poisson model.
    nb_alpha : float
        Moment estimate of ``a`` in :math:`\mathrm{Var}\,Y = \lambda + a\lambda^2`
        (negative-binomial NB2 form); 0 under the Poisson model.
    loglik : float
        Maximised Poisson log-likelihood.
    n_iter : int
        Newton iterations used.
    converged : bool
    grad_norm : float
        Max absolute score at the solution.
    """

    params: np.ndarray
    cov_model: np.ndarray
    cov_cluster: np.ndarray
    dispersion: float
    nb_alpha: float
    loglik: float
    n_iter: int
    converged: bool
    grad_norm: float
    history: list[float] = field(default_factory=list)


class PoissonDemandModel:
    r"""Station + hour-of-day + day-of-week Poisson GLM with lagged covariates.

    Parameters
    ----------
    n_stations : int
        Number of stations (columns of ``HourlyPanel.counts``).
    covariates : tuple of str, default ("neighbors",)
        Which lagged counts enter as :math:`\log(1 + Z)`; any of
        ``"neighbors"`` (:math:`N_{i,t}`) and ``"own_lag"`` (:math:`Y_{i,t}`).
    """

    def __init__(
        self, n_stations: int, covariates: tuple[str, ...] = ("neighbors",)
    ) -> None:
        for c in covariates:
            if c not in COVARIATES:
                raise ValueError(f"unknown covariate {c!r}; choose from {COVARIATES}")
        self.n_stations = n_stations
        self.covariates = tuple(covariates)
        self.result: FitResult | None = None

    # ------------------------------------------------------------------ design
    @property
    def n_params(self) -> int:
        """Number of free parameters ``p``."""
        return self.n_stations + (N_HOURS - 1) + (N_DOW - 1) + len(self.covariates)

    @property
    def names(self) -> list[str]:
        """Parameter names in the order of ``params``."""
        return (
            [f"alpha[{i}]" for i in range(self.n_stations)]
            + [f"beta[{h}]" for h in range(1, N_HOURS)]
            + [f"gamma[{k}]" for k in range(1, N_DOW)]
            + [f"delta[{c}]" for c in self.covariates]
        )

    def design_matrix(self, d: Design) -> sp.csr_matrix:
        """Build the sparse ``n x p`` design matrix ``X``, ``log lambda = X theta``.

        Parameters
        ----------
        d : Design

        Returns
        -------
        scipy.sparse.csr_matrix
        """
        n = len(d)
        rows = np.arange(n)
        s0, h0, k0 = 0, self.n_stations, self.n_stations + N_HOURS - 1
        c0 = k0 + N_DOW - 1
        blocks_r = [rows]
        blocks_c = [s0 + d.station]
        blocks_v = [np.ones(n)]
        mh = d.hour > 0
        blocks_r.append(rows[mh])
        blocks_c.append(h0 + d.hour[mh] - 1)
        blocks_v.append(np.ones(int(mh.sum())))
        mk = d.dow > 0
        blocks_r.append(rows[mk])
        blocks_c.append(k0 + d.dow[mk] - 1)
        blocks_v.append(np.ones(int(mk.sum())))
        for j, c in enumerate(self.covariates):
            blocks_r.append(rows)
            blocks_c.append(np.full(n, c0 + j))
            blocks_v.append(np.log1p(getattr(d, c)))
        x = sp.csr_matrix(
            (
                np.concatenate(blocks_v),
                (np.concatenate(blocks_r), np.concatenate(blocks_c)),
            ),
            shape=(n, self.n_params),
        )
        return x

    # --------------------------------------------------------------------- fit
    @staticmethod
    def _loglik(y: np.ndarray, eta: np.ndarray) -> float:
        # Poisson log-likelihood without the log(y!) constant.
        return float(np.sum(y * eta - np.exp(eta)))

    def fit(
        self,
        d: Design,
        max_iter: int = 50,
        tol: float = 1e-8,
        cluster: np.ndarray | None = None,
    ) -> FitResult:
        r"""Maximum-likelihood fit by damped Newton iterations.

        Parameters
        ----------
        d : Design
            Training rows. Every station index in ``range(n_stations)`` that
            appears must have at least one positive count, or its
            :math:`\alpha_i` has no finite MLE.
        max_iter : int, default 50
        tol : float, default 1e-8
            Stop when the relative change in log-likelihood is below ``tol``
            and the max absolute score is below ``1e-6 * n``.
        cluster : numpy.ndarray, optional
            Integer cluster label per row for the robust covariance. Defaults
            to the calendar day of the target hour.

        Returns
        -------
        FitResult
        """
        y = d.y.astype(np.float64)
        x = self.design_matrix(d)
        n, p = x.shape

        # Start: alpha_i = log(station mean), everything else 0.
        theta = np.zeros(p)
        sums = np.bincount(d.station, weights=y, minlength=self.n_stations)
        cnts = np.bincount(d.station, minlength=self.n_stations)
        with np.errstate(divide="ignore", invalid="ignore"):
            theta[: self.n_stations] = np.log(
                np.maximum(sums / np.maximum(cnts, 1), 1e-3)
            )

        eta = x @ theta
        ll = self._loglik(y, eta)
        history = [ll]
        converged = False
        it = 0
        grad = np.zeros(p)
        for it in range(1, max_iter + 1):  # noqa: B007 (it is reported after the loop)
            mu = np.exp(eta)
            grad = x.T @ (y - mu)
            hess = (x.T @ x.multiply(mu[:, None])).toarray()
            step = linalg.solve(hess, grad, assume_a="pos")
            t = 1.0
            while True:
                cand = theta + t * step
                eta_c = x @ cand
                ll_c = self._loglik(y, eta_c)
                if ll_c >= ll - 1e-12 * abs(ll) or t < 1e-8:
                    break
                t /= 2
            theta, eta = cand, eta_c
            rel = abs(ll_c - ll) / max(abs(ll), 1.0)
            ll = ll_c
            history.append(ll)
            if rel < tol and np.max(np.abs(grad)) < 1e-6 * n:
                converged = True
                break

        mu = np.exp(eta)
        grad = x.T @ (y - mu)
        hess = (x.T @ x.multiply(mu[:, None])).toarray()
        cov_model = linalg.inv(hess)
        cov_model = (cov_model + cov_model.T) / 2

        if cluster is None:
            cluster = d.time.normalize().asi8
        _, cl = np.unique(cluster, return_inverse=True)
        c_mat = sp.csr_matrix((y - mu, (cl, np.arange(n))), shape=(cl.max() + 1, n))
        scores = (c_mat @ x).toarray()  # G x p, per-cluster score sums
        meat = scores.T @ scores
        cov_cluster = cov_model @ meat @ cov_model

        resid2 = (y - mu) ** 2
        dispersion = float(np.sum(resid2 / mu) / (n - p))
        nb_alpha = float(max(np.sum(resid2 - mu) / np.sum(mu**2), 0.0))

        self.result = FitResult(
            params=theta,
            cov_model=cov_model,
            cov_cluster=cov_cluster,
            dispersion=dispersion,
            nb_alpha=nb_alpha,
            loglik=ll,
            n_iter=it,
            converged=converged,
            grad_norm=float(np.max(np.abs(grad))),
            history=history,
        )
        return self.result

    # ----------------------------------------------------------------- predict
    def _require_fit(self) -> FitResult:
        if self.result is None:
            raise RuntimeError("call fit() first")
        return self.result

    def predict_rate(self, d: Design) -> np.ndarray:
        r"""Predicted mean :math:`\hat\lambda_{i,t+1}` for each row.

        Parameters
        ----------
        d : Design

        Returns
        -------
        numpy.ndarray
        """
        res = self._require_fit()
        return np.exp(self.design_matrix(d) @ res.params)

    def summary(self, robust: bool = True) -> pd.DataFrame:
        """Table of non-station coefficients with standard errors and 95% intervals.

        Parameters
        ----------
        robust : bool, default True
            Use the day-clustered covariance; otherwise the model-based one.

        Returns
        -------
        pandas.DataFrame
            Index = parameter names; columns ``estimate``, ``se``, ``lo95``, ``hi95``.
        """
        res = self._require_fit()
        cov = res.cov_cluster if robust else res.cov_model
        se = np.sqrt(np.diag(cov))
        df = pd.DataFrame(
            {
                "estimate": res.params,
                "se": se,
                "lo95": res.params - 1.959964 * se,
                "hi95": res.params + 1.959964 * se,
            },
            index=self.names,
        )
        return df.iloc[self.n_stations :]


class NegativeBinomialDemandModel(PoissonDemandModel):
    r"""NB2 log-linear model with the same mean as :class:`PoissonDemandModel`.

    The mean keeps the Poisson formula,

    .. math::

        \log\lambda = X\theta,

    and the variance is :math:`\lambda + a\lambda^2` with ``a`` estimated by
    maximum likelihood together with :math:`\theta`. ``a = 0`` is the Poisson
    model. Fitting alternates damped Newton steps for :math:`\theta` at fixed
    ``a`` with a one-dimensional Newton step for ``a``. The weight on a row is
    :math:`\lambda / (1 + a\lambda)`, so a large residual at a busy station
    pulls less hard than it does under the Poisson likelihood.
    """

    @staticmethod
    def _nb_parts(
        y: np.ndarray, mu: np.ndarray, alpha: float
    ) -> tuple[float, float, float]:
        """NB2 log-likelihood and its first two derivatives with respect to ``a``.

        ``r = 1/a``. The derivatives follow by the chain rule from the score
        in ``r`` (Lawless, *Canadian Journal of Statistics*, 1987).
        """
        r = 1.0 / alpha
        rp = r + mu
        s = (
            special.digamma(y + r)
            - special.digamma(r)
            + np.log(r / rp)
            + (mu - y) / rp
        )
        s2 = (
            special.polygamma(1, y + r)
            - special.polygamma(1, r)
            + 1.0 / r
            - 1.0 / rp
            - (mu - y) / rp**2
        )
        ll = float(
            np.sum(
                special.gammaln(y + r)
                - special.gammaln(r)
                - special.gammaln(y + 1.0)
                + r * np.log(r / rp)
                + y * np.log(mu / rp)
            )
        )
        score = float(np.sum(s) * (-(r**2)))
        hess = float((r**3) * (2.0 * np.sum(s) + r * np.sum(s2)))
        return ll, score, hess

    def fit(  # type: ignore[override]
        self,
        d: Design,
        max_iter: int = 25,
        tol: float = 1e-8,
        cluster: np.ndarray | None = None,
        start_theta: np.ndarray | None = None,
        start_alpha: float | None = None,
    ) -> FitResult:
        r"""Maximum-likelihood fit of the NB2 mean and dispersion.

        Parameters
        ----------
        d : Design
            Training rows. Every station that appears needs a positive count,
            as in :meth:`PoissonDemandModel.fit`.
        max_iter : int, default 25
            Outer alternations of a ``theta`` step and an ``a`` step.
        tol : float, default 1e-8
            Relative log-likelihood tolerance.
        cluster : numpy.ndarray, optional
            Cluster label per row. Defaults to the calendar day.
        start_theta, start_alpha : optional
            Warm start. Defaults to the Poisson MLE and its moment ``a``.

        Returns
        -------
        FitResult
            ``nb_alpha`` is the MLE of ``a``, and ``loglik`` is the NB2
            log-likelihood including :math:`-\log(y!)`.
        """
        y = d.y.astype(np.float64)
        x = self.design_matrix(d)
        n, p = x.shape
        if start_theta is None or start_alpha is None:
            warm = PoissonDemandModel(self.n_stations, self.covariates).fit(d)
            assert warm is not None
            if start_theta is None:
                start_theta = warm.params
            if start_alpha is None:
                start_alpha = warm.nb_alpha
        theta = np.asarray(start_theta, dtype=np.float64).copy()
        alpha = float(max(start_alpha if start_alpha is not None else 0.1, 1e-4))
        eta = np.asarray(x @ theta, dtype=np.float64)
        mu = np.exp(eta)
        ll, _, _ = self._nb_parts(y, mu, alpha)
        history = [ll]
        converged = False
        it = 0
        grad = np.zeros(p)

        def theta_step(eta_in: np.ndarray, alpha_in: float):
            mu_in = np.exp(eta_in)
            denom = 1.0 + alpha_in * mu_in
            w = mu_in / denom
            score_row = (y - mu_in) / denom
            grad_in = x.T @ score_row
            hess = (x.T @ x.multiply(w[:, None])).toarray()
            step = linalg.solve(hess, grad_in, assume_a="pos")
            return grad_in, step

        for it in range(1, max_iter + 1):  # noqa: B007
            grad, step = theta_step(eta, alpha)
            t = 1.0
            ll_c, eta_c, theta_c = ll, eta, theta
            while True:
                theta_c = theta + t * step
                eta_c = np.asarray(x @ theta_c, dtype=np.float64)
                ll_c, _, _ = self._nb_parts(y, np.exp(eta_c), alpha)
                if ll_c >= ll - 1e-12 * abs(ll) or t < 1e-8:
                    break
                t /= 2
            theta, eta, ll = theta_c, eta_c, ll_c

            mu = np.exp(eta)
            _, score_a, hess_a = self._nb_parts(y, mu, alpha)
            step_a = -score_a / hess_a if hess_a < 0 else 0.0
            t = 1.0
            alpha_c, ll_c = alpha, ll
            while True:
                alpha_c = float(np.clip(alpha + t * step_a, 1e-6, 50.0))
                ll_c, _, _ = self._nb_parts(y, mu, alpha_c)
                if ll_c >= ll - 1e-12 * abs(ll) or t < 1e-8:
                    break
                t /= 2
            alpha, ll = alpha_c, ll_c
            history.append(ll)
            rel = abs(history[-1] - history[-2]) / max(abs(history[-2]), 1.0)
            if rel < tol and np.max(np.abs(grad)) < 1e-6 * n and abs(score_a) < 1e-4 * n:
                # ``grad`` and ``score_a`` are from the start of the iteration.
                # Recompute them at the accepted point before accepting.
                mu = np.exp(eta)
                grad, _ = theta_step(eta, alpha)
                _, score_a, _ = self._nb_parts(y, mu, alpha)
                if np.max(np.abs(grad)) < 1e-6 * n and abs(score_a) < 1e-4 * n:
                    converged = True
                    break

        mu = np.exp(eta)
        denom = 1.0 + alpha * mu
        w = mu / denom
        score_row = (y - mu) / denom
        grad = x.T @ score_row
        hess = (x.T @ x.multiply(w[:, None])).toarray()
        cov_model = linalg.inv(hess)
        cov_model = (cov_model + cov_model.T) / 2

        if cluster is None:
            cluster = d.time.normalize().asi8
        _, cl = np.unique(cluster, return_inverse=True)
        c_mat = sp.csr_matrix(
            (score_row, (cl, np.arange(n))), shape=(cl.max() + 1, n)
        )
        scores = (c_mat @ x).toarray()
        meat = scores.T @ scores
        cov_cluster = cov_model @ meat @ cov_model

        resid2 = (y - mu) ** 2
        dispersion = float(np.sum(resid2 / mu) / (n - p))
        self.alpha = alpha
        self.result = FitResult(
            params=theta,
            cov_model=cov_model,
            cov_cluster=cov_cluster,
            dispersion=dispersion,
            nb_alpha=alpha,
            loglik=ll,
            n_iter=it,
            converged=converged,
            grad_norm=float(np.max(np.abs(grad))),
            history=history,
        )
        return self.result
