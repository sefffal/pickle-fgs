"""Lock-state mixture: unit tests of the slab-marginal machinery."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from picklefgs import lockstate as lk  # noqa: E402


# --- slab-marginal unit tests -------------------------------------------------


def test_priors_load():
    pri = lk.load_lock_priors()
    assert 3.0 < pri.mu_x < 5.5 and 3.0 < pri.mu_y < 5.5  # ln mas: typical offsets of tens of mas
    assert abs(sum(pri.w_axis) - 1.0) < 1e-12
    assert 0.01 < pri.flip_rate_target < 0.05
    assert 0.01 < pri.flip_rate_ref < 0.05
    assert 1.0 < pri.state_width_mas < 2.5


#: fixed priors, so the machinery tests do not depend on the shipped measurement
PRI = lk.LockPriors(mu_x=4.1, sigma_x=1.05, mu_y=4.0, sigma_y=0.63, w_axis=(0.25, 0.53, 0.22),
                    flip_rate_target=0.024, flip_rate_ref=0.021, state_width_mas=1.5)


def test_flip_marginal_prefers_lock_sized_residuals():
    pri = PRI
    cov = np.diag([4.0, 4.0])
    at = {r: lk.flip_logmarg(np.array([r, 0.0]), cov, pri) for r in (3.0, 20.0, 60.0, 250.0)}
    # slab density peaks near the lognormal mode exp(mu - sigma^2) ~ 20 mas
    # and is small at few mas (no laundering channel) and in the far tail
    assert at[20.0] > at[3.0]
    assert at[60.0] > at[3.0]
    assert at[60.0] > at[250.0]
    # sign symmetry
    assert np.isclose(
        lk.flip_logmarg(np.array([45.0, -12.0]), cov, pri),
        lk.flip_logmarg(np.array([-45.0, 12.0]), cov, pri),
        atol=1e-9,
    )


def test_clean_marginal_is_gaussian():
    from scipy.stats import multivariate_normal

    cov = np.array([[9.0, 2.0], [2.0, 16.0]])
    r = np.array([3.0, -1.5])
    assert np.isclose(
        lk.clean_logmarg(r, cov), multivariate_normal(cov=cov).logpdf(r), atol=1e-9
    )


def test_flip_marginal_mc_consistency():
    """Quadrature L1 integrates to the same box mass as prior-noise MC draws
    (catches Jacobian / weight bugs in the log-trapezoid slab integral)."""
    pri = PRI
    cov = np.diag([9.0, 9.0])
    rng = np.random.default_rng(11)
    n = 200_000
    kind = rng.choice(3, size=n, p=pri.w_axis)
    lx = np.exp(rng.normal(pri.mu_x, pri.sigma_x, n)) * rng.choice([-1, 1], n)
    ly = np.exp(rng.normal(pri.mu_y, pri.sigma_y, n)) * rng.choice([-1, 1], n)
    dx = np.where(kind != 1, lx, 0.0)
    dy = np.where(kind != 0, ly, 0.0)
    r = np.stack([dx, dy], 1) + rng.multivariate_normal([0, 0], cov, n)
    # box around the x-slab ridge
    box = (r[:, 0] > 30) & (r[:, 0] < 90) & (np.abs(r[:, 1]) < 10)
    mc = box.mean()
    xs = np.linspace(31, 89, 15)
    ys = np.linspace(-9.5, 9.5, 9)
    dens = np.array([[np.exp(lk.flip_logmarg(np.array([x, y]), cov, pri)) for y in ys] for x in xs])
    quad = np.trapezoid(np.trapezoid(dens, ys, axis=1), xs)
    assert abs(quad - mc) < 0.25 * mc, (quad, mc)


def test_posterior_thresholds():
    """A lock-sized many-sigma residual flips; a few-mas residual cannot
    (the slab has no mass there -- no laundering channel)."""
    pri = PRI
    cov = np.diag([4.0, 4.0])
    lp = np.log(pri.flip_rate_target) - np.log1p(-pri.flip_rate_target)

    def post(r):
        lo = lp + lk.flip_logmarg(np.asarray(r, float), cov, pri) - lk.clean_logmarg(
            np.asarray(r, float), cov
        )
        return 1.0 / (1.0 + np.exp(-np.clip(lo, -700, 700)))

    assert post([-46.0, 0.0]) > 0.999
    assert post([0.0, 75.0]) > 0.999
    assert post([3.0, -2.0]) < 1e-3
