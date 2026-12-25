"""Gaussian-process model of the FGS star-selector (SSE) offsets in time.

The LTSTAB per-epoch offsets delta-rho_A / delta-kappa_A (spec/02 §6, spec/03
§4) are modelled per axis as

    y_i = f(t_i) + n_i,   f(t) = H(t) beta + g(t),
    g ~ GP(0, A^2 exp(-(t - t')^2 / 2 ell^2)),   n_i ~ N(0, w^2),
    beta (quadratic in t - t0) with a broad Gaussian prior (effectively flat),

with (A, ell, w) set by maximum marginal likelihood.  ``w`` is per-epoch
measurement noise of the LTSTAB solve and is NOT propagated to science
epochs; ``g`` is genuine SSE evolution between LTSTAB epochs and is.  The
science-epoch SSE model is the posterior mean of f, and its posterior
covariance is the SSE calibration uncertainty propagated into every product
(science.sse_np_cov).

Measured on the FGS1r model (27 epochs, 2000.98-2008.69):
rho A 0.15 mdeg, ell 0.9 yr, w 0.10; kappa A ~3.7 mdeg, ell 1.6 yr, w 0.66
(A, ell degenerate with the quadratic at long ell).  Leave-one-epoch-out
rms (interior epochs) rho/kappa 0.108/0.74 mdeg vs quadratic 0.146/0.99,
linear 0.234/1.25, LTSTAB interpolation 0.133/0.98, and the LOO z-scores
have std 1.00 on both axes (the posterior variance is calibrated).

Units: times in TDB Julian years, offsets in **mdeg** internally (the
FrozenModel stores deg; conversion at its interface).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

BETA_PRIOR_MDEG = 100.0  #: sigma of each quadratic-mean coefficient (effectively flat)
DEGREE = 2


def _basis(t: np.ndarray, t0: float) -> np.ndarray:
    return np.vander(np.asarray(t, float) - t0, DEGREE + 1)


def _k(a: np.ndarray, b: np.ndarray, amp: float, ell: float) -> np.ndarray:
    return amp**2 * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / ell**2)


def _prior_cov(ta, tb, t0, amp, ell):
    """Covariance of f under the prior (GP + marginalized quadratic mean)."""
    return _k(ta, tb, amp, ell) + BETA_PRIOR_MDEG**2 * _basis(ta, t0) @ _basis(tb, t0).T


def neg_log_marginal(hyp, t, y, t0):
    amp, ell, w = hyp
    c = _prior_cov(t, t, t0, amp, ell) + w**2 * np.eye(t.size)
    lc = np.linalg.cholesky(c)
    a = np.linalg.solve(lc, y)
    return 0.5 * a @ a + np.log(np.diag(lc)).sum() + 0.5 * t.size * np.log(2 * np.pi)


def fit_hyper(t: np.ndarray, y_mdeg: np.ndarray) -> np.ndarray:
    """ML (amp, ell, w) [mdeg, yr, mdeg] for one axis; deterministic multi-start."""
    t = np.asarray(t, float)
    y = np.asarray(y_mdeg, float)
    t0 = float(t.mean())
    s = float(np.std(y - np.polyval(np.polyfit(t - t0, y, DEGREE), t - t0)))
    best = None
    for fa in (0.25, 1.0, 4.0):
        for ell0 in (0.3, 1.0, 3.0):
            x0 = np.log([max(fa * s, 1e-3), ell0, max(0.5 * s, 1e-3)])
            r = minimize(lambda p: neg_log_marginal(np.exp(p), t, y, t0), x0,
                         method="Nelder-Mead",
                         options=dict(maxiter=4000, xatol=1e-7, fatol=1e-9))
            if best is None or r.fun < best.fun:
                best = r
    return np.exp(best.x)


def posterior(t: np.ndarray, y_mdeg: np.ndarray, hyp, tq) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean (nq,) and covariance (nq, nq) [mdeg, mdeg^2] of f at ``tq``."""
    t = np.asarray(t, float)
    tq = np.atleast_1d(np.asarray(tq, float))
    amp, ell, w = hyp
    t0 = float(t.mean())
    c = _prior_cov(t, t, t0, amp, ell) + w**2 * np.eye(t.size)
    ks = _prior_cov(tq, t, t0, amp, ell)
    lc = np.linalg.cholesky(c)
    a = np.linalg.solve(lc, ks.T)  # (n, nq)
    mean = a.T @ np.linalg.solve(lc, np.asarray(y_mdeg, float))
    cov = _prior_cov(tq, tq, t0, amp, ell) - a.T @ a
    return mean, 0.5 * (cov + cov.T)


#: correlation time [yr] that makes every orbit independent (an orbit is 1.8e-4 yr)
ORBIT_ELL = 1e-5


def fit_orbit_scatter(t: np.ndarray, y_mdeg: np.ndarray, noise_mdeg: float) -> np.ndarray:
    """(amp, :data:`ORBIT_ELL`, noise) for offsets that scatter from orbit to orbit about a
    quadratic without any memory between epochs.  ``noise_mdeg`` is the measurement error
    of one epoch, known from the calibration solve; the rest of the scatter is real and,
    as ``amp``, enters the covariance of every science orbit."""
    t, y = np.asarray(t, float), np.asarray(y_mdeg, float)
    r = minimize_scalar(lambda x: neg_log_marginal((np.exp(x), ORBIT_ELL, noise_mdeg), t, y, float(t.mean())),
                        bounds=(-6.0, 3.0), method="bounded")
    return np.array([np.exp(r.x), ORBIT_ELL, noise_mdeg])


#: length-scale grid for the hyperparameter-marginalized posterior [yr]
#: (log-uniform prior on this range; the kappa likelihood is flat over
#: ~0.7-2.5 yr, and the gap posterior sd changes by up to 1.7x across it)
ELL_GRID = np.geomspace(0.3, 5.0, 15)


def fit_grid(t: np.ndarray, y_mdeg: np.ndarray, ell_grid=ELL_GRID) -> np.ndarray:
    """(K, 4) rows [weight, amp, ell, w]: amp and w profiled (ML) at each ell,
    weight proportional to the profiled marginal likelihood (log-uniform ell
    prior over the grid).  Deterministic."""
    t = np.asarray(t, float)
    y = np.asarray(y_mdeg, float)
    t0 = float(t.mean())
    ml = fit_hyper(t, y)
    rows = []
    for ell in ell_grid:
        best = None
        for x0 in (np.log([ml[0], ml[2]]), np.log([ml[0] * 0.3, ml[2]]), np.log([ml[0] * 3, ml[2]])):
            r = minimize(lambda q: neg_log_marginal(np.array([np.exp(q[0]), ell, np.exp(q[1])]), t, y, t0),
                         x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-7, fatol=1e-9))
            if best is None or r.fun < best.fun:
                best = r
        rows.append([-best.fun, np.exp(best.x[0]), ell, np.exp(best.x[1])])
    g = np.array(rows)
    w = np.exp(g[:, 0] - g[:, 0].max())
    g[:, 0] = w / w.sum()
    return g


def posterior_mixture(t, y_mdeg, grid, tq) -> tuple[np.ndarray, np.ndarray]:
    """Hyperparameter-marginalized posterior moments of f at ``tq``: the
    weighted mixture over ``grid`` rows (mean = sum w mu_k; covariance =
    sum w (V_k + (mu_k - mu)(mu_k - mu)^T))."""
    mus, covs, ws = [], [], []
    for wk, amp, ell, wn in np.asarray(grid, float):
        if wk < 1e-6:
            continue
        mu, v = posterior(t, y_mdeg, (amp, ell, wn), tq)
        mus.append(mu)
        covs.append(v)
        ws.append(wk)
    ws = np.asarray(ws) / np.sum(ws)
    mean = np.einsum("k,kn->n", ws, np.asarray(mus))
    cov = sum(w * (v + np.outer(m - mean, m - mean)) for w, m, v in zip(ws, mus, covs))
    return mean, 0.5 * (cov + cov.T)

