"""Acceptance tests for the detector-frame drift probe.

A synthetic check: an ideal-frame drift injected through the real forward chain is
      recovered at the injected value, and a *sky*-frame drift (= a proper-motion
      error) is NOT mistaken for one (the identifiability that the whole
      discriminator rests on).

See src/picklefgs/driftprobe.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from picklefgs import driftprobe as dp
from picklefgs import science as sc

REPO = Path(__file__).resolve().parents[1]
# --- (a) synthetic identifiability -------------------------------------------


def _fake_npts(m=40, baseline_yr=4.6, rolls=(120.0, 300.0)):
    """A minimal NormalPoints stand-in: two roll families ~180 deg apart,
    interleaved in time (the sampling that identifies an ideal-frame
    term against a family constant)."""
    t = np.linspace(0.0, baseline_yr * 365.25, m) + 55000.0
    roll = np.array([rolls[i % len(rolls)] for i in range(m)], float)
    sig = np.full((m, 2), 0.5e-3)  # arcsec
    return sc.NormalPoints(
        time_mjd_utc=t, xi=np.zeros((m, 2)), sig=sig,
        ra_v1=np.zeros(m), dec_v1=np.zeros(m), roll_v3=roll,
        fgs=np.ones(m, int), is_f5nd=np.ones(m, bool),
        orbit_id=np.array([f"o{i:03d}" for i in range(m)]),
        n_exp=np.full(m, 3), cov=None,
    )


def _rot(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, s], [-s, c]])


def test_ideal_and_sky_bases_are_distinguishable():
    """The roll flip identifies an ideal-frame term against a sky-frame one.

    With two roll families ~180 deg apart, an ideal-frame constant maps to
    opposite-sign sky vectors between families -- so the ideal and sky blocks
    are far from degenerate.  If this ever fails the discriminator is void.
    """
    npts = _fake_npts()
    J = np.array([_rot(r) for r in npts.roll_v3])
    whiten = dp.whitener(npts)
    A = np.stack([whiten(b) for b in dp.ideal_basis(npts, "drift")], axis=1)
    B = np.stack([whiten(b) for b in dp.sky_basis(npts, J, "drift")], axis=1)
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    cos = np.linalg.svd(qa.T @ qb, compute_uv=False)
    assert cos.max() < 0.75  # measured ~0.5 at 180 deg separation


def test_recovers_injected_ideal_drift_and_rejects_sky_drift():
    """Inject (a) an ideal-frame drift and (b) a sky-frame drift (= PM error);
    the probe must recover (a) and stay null on (b)."""
    npts = _fake_npts()
    J = np.array([_rot(r) for r in npts.roll_v3])
    whiten = dp.whitener(npts)
    tn = (npts.time_mjd_utc - npts.time_mjd_utc.mean()) / 365.25
    truth = np.array([0.70, 0.57])  # mas/yr

    # (a) ideal-frame drift injected in the ideal frame
    r_ideal = np.outer(tn, truth)
    blocks = dp.ideal_basis(npts, "const") + dp.ideal_basis(npts, "drift")
    _, beta, _ = dp.project(whiten, r_ideal, blocks)
    assert np.allclose(beta[2:4], truth, atol=1e-6)

    # (b) sky-frame drift of the same size, seen in the ideal frame: the
    # *ideal* drift block must not claim it
    r_sky = np.einsum("kij,kj->ki", J, np.outer(tn, truth))
    d2_ideal, beta_s, _ = dp.project(whiten, r_sky, blocks)
    d2_sky, _, _ = dp.project(whiten, r_sky, dp.ideal_basis(npts, "const")
                              + dp.sky_basis(npts, J, "drift"))
    assert d2_sky > 10 * d2_ideal          # the sky block explains it, ideal does not
    assert np.abs(beta_s[2:4]).max() < 0.1  # ideal drift stays ~0 (measured ~0.03)


def test_jacobian_is_a_rotation():
    npts = _fake_npts(m=6)
    J = np.array([_rot(r) for r in npts.roll_v3])
    for k in range(len(J)):
        assert abs(np.linalg.det(J[k]) - 1.0) < 1e-9
        assert np.allclose(J[k] @ J[k].T, np.eye(2), atol=1e-9)
