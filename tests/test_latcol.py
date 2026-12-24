"""Lateral color: synthetic ground truth + committed-product locks.

Synthetic tests exercise the color-regressor columns of the joint plate +
sky-offset solve (science._fit_plates_with_offsets(color_rows=...)) against
constructed truth -- injection recovery with simultaneous per-star catalog
error, prior carrying, and the target-side wedge-prior shift.  The
data-gated tests lock the committed lateral-color field measurement
(products/latcol.json, products/fgs1r_latcol.npz).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from picklefgs import science as sc
from picklefgs.latcol import LatColModel

from test_science import _synthetic_field

REPO = Path(__file__).resolve().parents[1]
JSON = REPO / "products/latcol.json"
NPZ = REPO / "products/fgs1r_latcol.npz"

needs_product = pytest.mark.skipif(
    not (JSON.is_file() and NPZ.is_file()),
    reason="committed lateral-color products not available",
)

#: synthetic per-reference colors about the pivot [mag] (5 refs)
C_PRIME = np.array([-0.6, 1.4, -0.3, 0.2, 0.05])


def _color_rows(field):
    """Per-row c' regressor for the synthetic field's reference rows."""
    ds = field.ds
    c = np.zeros(len(ds))
    ref = field.role == "ref"
    c[ref] = C_PRIME[ds.source_id[ref] - 100]
    return c


def _inject_color(field, l_mas):
    """Displace the reference measurements by L c' (ideal frame).

    measured = true + L c'  <=>  the catalog-anchored xi/eta sit L c' below
    the plate prediction of the measured position -- the color-column sign
    convention (science.StarOffsets docstring).
    """
    ds = field.ds
    ref = field.role == "ref"
    c = C_PRIME[ds.source_id[ref] - 100]
    ds.xi[ref] -= l_mas[0] * c * sc.MAS
    ds.eta[ref] -= l_mas[1] * c * sc.MAS


#: enough rolls that the joint system has healthy residual dof (the solver's
#: white-sigma iteration needs rows > params; 5 refs/orbit, ~3-4 params/axis)
ROLLS = [20.0, 80.0, 140.0, 200.0, 260.0, 320.0]


def _resolve(field, color_rows, color_prior=None, prior_mas=2.0):
    jac = sc._sky_offset_jacobian(
        field.ds, field.ds.use, field.ra_v1, field.dec_v1, field.roll_v3
    )
    return sc._fit_plates_with_offsets(
        field.ds, field.ds.use, 0, jac, prior_mas,
        color_rows=color_rows, color_prior=color_prior,
    )


def test_synthetic_color_injection_recovered():
    """L injected on the refs is recovered by the color columns, and the
    simultaneous per-star sky offsets stay clean -- with only 2 roll
    families, the flip is what identifies the pair."""
    field, _, _ = _synthetic_field(rolls=ROLLS, witness=False)
    inj = np.array([1.5, -0.8])
    _inject_color(field, inj)
    _, so = _resolve(field, _color_rows(field))
    assert np.all(np.abs(so.color_coef_mas - inj) < 3 * so.color_sigma_mas)
    assert np.all(np.abs(so.color_coef_mas - inj) < 0.15)
    # sky offsets did not absorb the color signal
    assert np.all(np.abs(so.delta_mas) < 0.3)


def test_synthetic_color_with_catalog_error():
    """Color term and genuine per-star sky offsets are separated jointly."""
    offs = np.array([[1.0, -2.0], [0.5, 1.5], [-1.2, 0.3], [0.0, 0.0], [2.0, 1.0]])
    field, _, _ = _synthetic_field(
        rolls=ROLLS, ref_sky_offsets_mas=offs, witness=False
    )
    inj = np.array([-1.0, 0.6])
    _inject_color(field, inj)
    _, so = _resolve(field, _color_rows(field), prior_mas=10.0)
    # the color coefficient is what must stay unbiased -- per-star catalog
    # error does not leak into it.  (The offsets themselves are recoverable
    # only up to the affine content the per-orbit plates absorb, so exact
    # per-star recovery is not asserted.)
    assert np.all(np.abs(so.color_coef_mas - inj) < 0.25)
    assert np.all(np.abs(so.delta_mas) < np.abs(offs).max() + 0.5)


def test_synthetic_color_prior_carried():
    """A tight coefficient prior pins L and the posterior sigma respects it
    (the science-application path: frozen calibration as color_prior)."""
    field, _, _ = _synthetic_field(rolls=ROLLS, witness=False)
    inj = np.array([1.5, -0.8])
    _inject_color(field, inj)
    prior = (inj, np.array([0.01, 0.01]))
    _, so = _resolve(field, _color_rows(field), color_prior=prior)
    assert np.all(np.abs(so.color_coef_mas - inj) < 0.05)
    assert np.all(so.color_sigma_mas <= 0.011)


def test_synthetic_multi_regressor_columns():
    """(n, 2) regressors -> two independent coefficient pairs recovered."""
    field, _, _ = _synthetic_field(rolls=ROLLS, witness=False)
    inj = np.array([1.2, -0.5])
    _inject_color(field, inj)
    reg2 = np.zeros(len(field.ds))  # uncorrelated second regressor: no signal
    ref = field.role == "ref"
    reg2[ref] = np.array([0.3, -0.2, -0.5, 0.4, 0.1])[field.ds.source_id[ref] - 100]
    _, so = _resolve(field, np.column_stack([_color_rows(field), reg2]))
    assert so.color_coef_mas.shape == (4,)
    assert np.all(np.abs(so.color_coef_mas[:2] - inj) < 0.3)
    assert np.all(np.abs(so.color_coef_mas[2:]) < 3 * so.color_sigma_mas[2:] + 0.3)


def test_latcol_model_at_and_roundtrip(tmp_path):
    mdl = LatColModel(
        coef_mas_per_mag=np.array([1.0, -0.2]),
        cov=np.array([[0.09, 0.01], [0.01, 0.04]]),
        pivot_mag=0.85,
        sigma_f5nd_mas_per_mag=0.6,
    )
    mu, sig = mdl.at(1.85)
    assert np.allclose(mu, [1.0, -0.2])
    assert np.allclose(sig, [0.3, 0.2])
    mu5, sig5 = mdl.at(1.85, f5nd=True)
    assert np.allclose(mu5, mu)
    assert np.allclose(sig5, np.hypot([0.3, 0.2], 0.6))
    # pivot: no displacement, no uncertainty
    mu0, sig0 = mdl.at(0.85, f5nd=True)
    assert np.allclose(mu0, 0) and np.allclose(sig0, 0)
    f = tmp_path / "lc.npz"
    mdl.save(f)
    back = LatColModel.load(f)
    assert np.allclose(back.coef_mas_per_mag, mdl.coef_mas_per_mag)
    assert np.allclose(back.cov, mdl.cov)
    assert back.pivot_mag == mdl.pivot_mag
    assert back.sigma_f5nd_mas_per_mag == mdl.sigma_f5nd_mas_per_mag


def test_target_side_wedge_prior_shift():
    """latcol_model + target_color shift the wedge prior; the fitted wedge
    follows under a tight prior, and misuse raises."""
    field, cat, wedge = _synthetic_field(rolls=[0.0, 60.0, 120.0, 200.0, 300.0])
    mdl = LatColModel(
        coef_mas_per_mag=np.array([1.0, 0.5]),
        cov=np.diag([1e-6, 1e-6]),
        pivot_mag=0.8,
        sigma_f5nd_mas_per_mag=0.0,
    )
    tight = (wedge.astype(float), np.array([0.05, 0.05]))
    af0 = sc.fit_target_astrometry(field, wedge="prior", wedge_prior=tight)
    af1 = sc.fit_target_astrometry(
        field, wedge="prior", wedge_prior=tight,
        latcol_model=mdl, target_color=1.8,
    )
    # prior mean moved by L * (c - pivot) = (1.0, 0.5); the posterior wedge
    # (params[5:7]) follows the tight prior
    assert np.allclose(af1.params[5:7] - af0.params[5:7], [1.0, 0.5], atol=0.15)
    with pytest.raises(ValueError, match="wedge"):
        sc.fit_target_astrometry(field, wedge="fit", latcol_model=mdl,
                                 target_color=1.8)
    with pytest.raises(ValueError, match="target_color"):
        sc.fit_target_astrometry(field, wedge="prior", wedge_prior=tight,
                                 latcol_model=mdl)


@needs_product
def test_committed_measurement_locks():
    res = json.loads(JSON.read_text())
    lx, ly = res["coef_mas_per_mag"]
    sx, sy = res["sigma_mas_per_mag"]
    # Lx +1.02 +- 0.36 (x fires; every variant within [+0.87, +1.25]);
    # Ly consistent with 0 (honest permutation significance p_x ~ 0.065)
    assert 0.4 < lx < 1.7 and sx < 0.6
    assert abs(ly) < 0.7
    assert res["n_rows_fitted"] >= 250
    assert res["perm_null"]["n"] >= 100
    mdl = LatColModel.load(NPZ)
    assert np.allclose(mdl.coef_mas_per_mag, [lx, ly], atol=1e-9)
    assert 0.5 < mdl.pivot_mag < 1.2
    assert mdl.sigma_f5nd_mas_per_mag < 1.5
    # a Delta(BP-RP) = 1 target correction stays ~mas-scale with honest sigma
    mu, sig = mdl.at(mdl.pivot_mag + 1.0, f5nd=True)
    assert abs(mu[0]) < 2.5 and sig[0] > 0.2
