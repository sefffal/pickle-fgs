"""FrozenModel support for the FGS3 frozen model.

Two things FGS3 needs that the FGS1r model does not (spec/03 §4.2, §5;
spec/02 §6):

* delta-rho_A/delta-kappa_A by **piecewise-linear interpolation between the
  two nearest LTSTAB epochs** (McA02 p.379), not a linear secular trend --
  FGS3's 1993-2000 evolution is not linear and its rho_A runs the opposite
  way from FGS1r's;
* **per-era OFAD coefficient blocks**, because FGS3's polynomial was
  recalibrated at Spring 1993 / Spring 1994 (post-SM1) / Fall 1995 (McA02
  coefficient sets 1/2/3).

Both are opt-in .npz keys; everything here also pins that a legacy nine-key
model (and the shipped products/fgs1r_model.npz) is untouched.
All offline: the synthetic models are written to tmp_path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time

import picklefgs.fitdata as fd
import picklefgs.science as sc

REPO = Path(__file__).resolve().parents[1]
FROZEN = REPO / "products/fgs1r_model.npz"

LEGACY_KEYS = (
    "coeffs", "rnorm", "sse_trend_t0_jyear", "sse_trend_const_deg",
    "sse_trend_rate_deg_per_yr", "sse_epoch_jyear", "floor_labels",
    "sigma_sys_arcsec", "sigma_star_arcsec",
)


def _legacy_payload(rng=None):
    rng = rng or np.random.default_rng(13)
    return dict(
        coeffs=rng.normal(scale=0.05, size=(2, 13)),
        rnorm=np.float64(1000.0),
        sse_trend_t0_jyear=np.float64(2003.0),
        sse_trend_const_deg=np.array([1e-3, -2e-3]),
        sse_trend_rate_deg_per_yr=np.array([4.5e-4, 2.0e-3]),
        sse_epoch_jyear=np.array([2001.0, 2002.5, 2005.0]),
        floor_labels=np.array(["synth"]),
        sigma_sys_arcsec=np.array([[2e-3, 2e-3]]),
        sigma_star_arcsec=np.array([[1e-3, 1e-3]]),
    )


def _write(tmp_path, name, **kw):
    p = tmp_path / name
    np.savez(p, **kw)
    return p


# --- legacy models are bit-identical -------------------------------------------


def test_legacy_nine_key_npz_loads_as_trend_mode(tmp_path):
    pay = _legacy_payload()
    m = sc.FrozenModel.load(_write(tmp_path, "legacy.npz", **pay))
    assert m.sse_mode == "trend"
    assert m.ofad_era_bounds_jyear is None and m.sse_offsets_deg is None
    assert m.sse_era_index is None and m.n_ofad_era == 1
    assert m.coeffs.shape == (2, 13)
    t = np.array([2001.5, 2003.0, 2004.75])
    want = pay["sse_trend_const_deg"] + (t - pay["sse_trend_t0_jyear"])[:, None] * pay[
        "sse_trend_rate_deg_per_yr"
    ]
    assert np.allclose(m.ss_at(t), want)
    # coeffs_at is a pure passthrough for a single-era model, NaN included
    assert np.array_equal(m.coeffs_at(2003.0), pay["coeffs"])
    assert np.array_equal(m.coeffs_at(np.nan), pay["coeffs"])
    assert m.coeffs_at(t).shape == (3, 2, 13)


def test_sse_offsets_alone_does_not_flip_the_shipped_fgs1r_model(tmp_path):
    """The FGS1r builder already writes sse_offsets_deg; only an explicit
    sse_mode key may select interpolation."""
    pay = _legacy_payload()
    pay["sse_offsets_deg"] = np.array([[0.0, 0.0], [5e-3, 5e-3], [1e-2, 1e-2]])
    m = sc.FrozenModel.load(_write(tmp_path, "with_offsets.npz", **pay))
    assert m.sse_mode == "trend"
    t = 2002.5  # an exact LTSTAB epoch: interp would return the table value
    want = pay["sse_trend_const_deg"] + (t - pay["sse_trend_t0_jyear"]) * pay[
        "sse_trend_rate_deg_per_yr"
    ]
    assert np.allclose(m.ss_at(t)[0], want)
    assert not np.allclose(m.ss_at(t)[0], pay["sse_offsets_deg"][1])


@pytest.mark.skipif(not FROZEN.exists(), reason="frozen FGS1r model not present")
def test_shipped_model_loads():
    """The shipped product must load and behave as a trend model by default."""
    m = sc.FrozenModel.load(FROZEN)
    with np.load(FROZEN) as f:
        assert set(LEGACY_KEYS) <= set(f.files)
        assert "sse_mode" not in f.files and "ofad_era_bounds_jyear" not in f.files
        coeffs, rnorm = f["coeffs"], float(f["rnorm"])
        t0 = float(f["sse_trend_t0_jyear"])
        const, rate = f["sse_trend_const_deg"], f["sse_trend_rate_deg_per_yr"]
        ep = f["sse_epoch_jyear"]
    assert m.sse_mode == "trend" and m.n_ofad_era == 1
    assert np.array_equal(m.coeffs, coeffs) and m.rnorm == rnorm
    assert np.array_equal(m.coeffs_at(2003.5), coeffs)
    assert m.sse_support_jyear == pytest.approx((2000.976, 2008.693), abs=0.01)
    assert m.sse_support_jyear == (float(np.min(ep)), float(np.max(ep)))
    # trend math straight from the .npz arrays, on a grid across the span
    t = np.linspace(*m.sse_valid_jyear, 25)
    assert np.allclose(m.ss_at(t), const + (t - t0)[:, None] * rate)


# --- interp mode ----------------------------------------------------------------


EP = np.array([1993.2, 1993.9, 1994.6, 1995.4, 1996.1])
OFF = np.array([[1.0, -2.0], [1.4, -2.6], [1.2, -3.0], [0.6, -3.4], [0.2, -4.0]]) * 1e-3


def _interp_payload(**extra):
    pay = _legacy_payload()
    del pay["sse_trend_t0_jyear"], pay["sse_trend_const_deg"]
    del pay["sse_trend_rate_deg_per_yr"]  # interp models need no trend
    pay["sse_epoch_jyear"] = EP
    pay["sse_offsets_deg"] = OFF
    pay["sse_mode"] = "interp"
    pay.update(extra)
    return pay


def test_interp_mode_loads_without_trend_keys(tmp_path):
    m = sc.FrozenModel.load(_write(tmp_path, "interp.npz", **_interp_payload()))
    assert m.sse_mode == "interp"
    assert np.isnan(m.sse_t0_jyear)
    assert np.isnan(m.sse_const_deg).all() and np.isnan(m.sse_rate_deg_yr).all()
    assert m.sse_support_jyear == (EP[0], EP[-1])


def test_interp_hits_the_table_at_ltstab_epochs_and_the_mean_midway(tmp_path):
    m = sc.FrozenModel.load(_write(tmp_path, "interp.npz", **_interp_payload()))
    assert np.allclose(m.ss_at(EP), OFF)  # exact at every LTSTAB epoch
    mid = 0.5 * (EP[1] + EP[2])
    assert np.allclose(m.ss_at(mid)[0], 0.5 * (OFF[1] + OFF[2]))
    # and a general point is the two-nearest-epoch linear blend (McA02 p.379)
    t = EP[3] + 0.25 * (EP[4] - EP[3])
    assert np.allclose(m.ss_at(t)[0], 0.75 * OFF[3] + 0.25 * OFF[4])
    assert m.ss_at(np.array([1994.0, 1995.0])).shape == (2, 2)


def test_interp_tolerates_nan_epochs(tmp_path):
    m = sc.FrozenModel.load(_write(tmp_path, "interp.npz", **_interp_payload()))
    assert np.isnan(m.ss_at(np.nan)).all()
    got = m.ss_at(np.array([EP[0], np.nan, EP[-1]]))
    assert np.isnan(got[1]).all()
    assert np.allclose(got[[0, 2]], OFF[[0, -1]])


def test_interp_refuses_outside_the_validity_range(tmp_path):
    """Same clamp, same message literals, in both modes."""
    m = sc.FrozenModel.load(_write(tmp_path, "interp.npz", **_interp_payload()))
    lo, hi = m.sse_valid_jyear
    assert (lo, hi) == pytest.approx(
        (EP[0] - sc.SS_EXTRAPOLATION_MARGIN_YEAR, EP[-1] + sc.SS_EXTRAPOLATION_MARGIN_YEAR)
    )
    with pytest.raises(ValueError, match="outside its validity range"):
        m.ss_at(2003.0)
    with pytest.raises(ValueError, match="FGS3 frozen model"):
        m.ss_at(np.array([1994.0, 1985.0]))
    m.ss_at(np.array([lo, hi]))  # the margin itself is allowed


def test_interp_extrapolation_holds_the_edge_value(tmp_path):
    """allow_extrapolation=True clamps to the nearest table edge -- never a
    linear extension of the last LTSTAB segment."""
    m = sc.FrozenModel.load(_write(tmp_path, "interp.npz", **_interp_payload()))
    assert np.allclose(m.ss_at(1985.0, allow_extrapolation=True)[0], OFF[0])
    assert np.allclose(m.ss_at(2005.0, allow_extrapolation=True)[0], OFF[-1])
    slope = (OFF[-1] - OFF[-2]) / (EP[-1] - EP[-2])
    assert not np.allclose(
        m.ss_at(2005.0, allow_extrapolation=True)[0], OFF[-1] + slope * (2005.0 - EP[-1])
    )


# --- era-aware interpolation ----------------------------------------------------

# eras: 0 = Spring 1993 set, 1 = Spring 1994 (post-SM1) set (spec/03 §5).
# The breakpoint sits between EP[1]=1993.9 and EP[2]=1994.6.
ERA_IDX = np.array([0, 0, 1, 1, 1])
ERA_BOUNDS = np.array([1993.0, 1994.32, 1997.0])


def _era_payload(**extra):
    return _interp_payload(
        sse_era_index=ERA_IDX, ofad_era_bounds_jyear=ERA_BOUNDS,
        coeffs=np.stack([_legacy_payload()["coeffs"], -_legacy_payload()["coeffs"]]),
        **extra,
    )


def test_era_aware_interp_never_straddles_a_breakpoint(tmp_path):
    """Offsets fitted against different OFAD blocks are not comparable, so a
    query in the gap gets its own era's edge value, not a blend across it."""
    m = sc.FrozenModel.load(_write(tmp_path, "era.npz", **_era_payload()))
    assert m.n_ofad_era == 2
    # inside era 0's tail: hold era 0's last value (EP[1])
    got0 = m.ss_at(1994.1)[0]
    assert np.allclose(got0, OFF[1])
    # inside era 1's head: hold era 1's first value (EP[2])
    got1 = m.ss_at(1994.5)[0]
    assert np.allclose(got1, OFF[2])
    # the straddling blend is what we are refusing to do
    blend = OFF[1] + (1994.5 - EP[1]) / (EP[2] - EP[1]) * (OFF[2] - OFF[1])
    assert not np.allclose(got1, blend)
    # within an era interpolation still works normally
    mid01 = 0.5 * (EP[0] + EP[1])
    assert np.allclose(m.ss_at(mid01)[0], 0.5 * (OFF[0] + OFF[1]))
    mid34 = 0.5 * (EP[3] + EP[4])
    assert np.allclose(m.ss_at(mid34)[0], 0.5 * (OFF[3] + OFF[4]))
    # vectorised, mixed eras and a NaN in one call
    got = m.ss_at(np.array([mid01, 1994.1, 1994.5, mid34, np.nan]))
    assert np.allclose(got[:4], np.stack([0.5 * (OFF[0] + OFF[1]), OFF[1], OFF[2],
                                          0.5 * (OFF[3] + OFF[4])]))
    assert np.isnan(got[4]).all()


def test_era_index_without_bounds_partitions_at_the_nearest_epoch(tmp_path):
    pay = _interp_payload(sse_era_index=ERA_IDX)
    m = sc.FrozenModel.load(_write(tmp_path, "era_nb.npz", **pay))
    assert m.ofad_era_bounds_jyear is None and m.n_ofad_era == 1
    assert np.allclose(m.ss_at(1994.0)[0], OFF[1])  # nearest epoch EP[1] -> era 0
    assert np.allclose(m.ss_at(1994.5)[0], OFF[2])  # nearest epoch EP[2] -> era 1


# --- coeffs_at ------------------------------------------------------------------


def test_coeffs_at_selects_the_era_block(tmp_path):
    pay = _era_payload()
    m = sc.FrozenModel.load(_write(tmp_path, "era.npz", **pay))
    c = pay["coeffs"]
    assert m.coeffs.shape == (2, 2, 13)
    assert np.array_equal(m.coeffs_at(1993.5), c[0])
    assert np.array_equal(m.coeffs_at(1996.0), c[1])
    # bins are left-closed: the boundary epoch itself belongs to the new era
    assert np.array_equal(m.coeffs_at(ERA_BOUNDS[1]), c[1])
    assert np.array_equal(m.coeffs_at(np.nextafter(ERA_BOUNDS[1], -np.inf)), c[0])
    # the outer edges are inclusive
    assert np.array_equal(m.coeffs_at(ERA_BOUNDS[0]), c[0])
    assert np.array_equal(m.coeffs_at(ERA_BOUNDS[-1]), c[1])
    # array form
    got = m.coeffs_at(np.array([1993.5, 1996.0, 1993.5]))
    assert got.shape == (3, 2, 13)
    assert np.array_equal(got, c[[0, 1, 0]])


def test_coeffs_at_refuses_epochs_with_no_calibrated_block(tmp_path):
    m = sc.FrozenModel.load(_write(tmp_path, "era.npz", **_era_payload()))
    for bad in (1992.0, 1999.0, np.nan):
        with pytest.raises(ValueError, match="OFAD era coverage"):
            m.coeffs_at(bad)
    with pytest.raises(ValueError, match="OFAD era coverage"):
        m.coeffs_at(np.array([1993.5, 1999.0]))


def test_malformed_multi_era_models_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="does not match"):
        sc.FrozenModel.load(_write(
            tmp_path, "bad1.npz", **_interp_payload(ofad_era_bounds_jyear=ERA_BOUNDS)
        ))  # (2, 13) coeffs but two eras declared
    with pytest.raises(ValueError, match="strictly increasing"):
        sc.FrozenModel.load(_write(tmp_path, "bad2.npz", **_interp_payload(
            sse_epoch_jyear=EP[::-1])))
    pay = _legacy_payload()
    pay["sse_mode"] = "interp"
    with pytest.raises(ValueError, match="requires sse_offsets_deg"):
        sc.FrozenModel.load(_write(tmp_path, "bad3.npz", **pay))


# --- frozen_field_terms across an OFAD breakpoint --------------------------------


def _dataset(jyears, x, y, fgs=3):
    n = len(jyears)
    mjd = Time(np.asarray(jyears), format="jyear", scale="tdb").utc.mjd
    z = np.zeros(n)
    return fd.FitDataset(
        rootname=np.array([f"r{i}" for i in range(n)]),
        target_id=np.array(["t"] * n), orbit_id=np.array(["o"] * n),
        orbit=np.zeros(n, int), source_id=np.arange(n, dtype=np.int64),
        star=np.arange(n), fgs=np.full(n, fgs), time_mjd_utc=mjd,
        x=np.asarray(x, float), y=np.asarray(y, float),
        sigma_x=np.full(n, 1e-4), sigma_y=np.full(n, 1e-4),
        n_finelock=np.full(n, 40), xi=z.copy(), eta=z.copy(),
        gmag=np.full(n, 10.0), ruwe=np.full(n, np.nan), use=np.ones(n, bool),
        dva_corrected=True,
    )


def test_frozen_field_terms_picks_the_block_per_row(tmp_path):
    """A 1993-1996 series spans, i.e. two OFAD eras: each row
    must get the block its epoch was calibrated under."""
    pay = _era_payload()
    m = sc.FrozenModel.load(_write(tmp_path, "era.npz", **pay))
    c = pay["coeffs"]
    jy = np.array([1993.5, 1993.8, 1994.5, 1996.0])  # 2 rows per era
    x = np.array([-300.0, 250.0, -180.0, 420.0])
    y = np.array([700.0, 660.0, 760.0, 640.0])
    ds = _dataset(jy, x, y)
    rows = np.ones(len(ds), bool)

    got = sc.frozen_field_terms(ds, m, rows)

    b = fd.ofad_basis(x, y, m.rnorm)
    era = np.array([0, 0, 1, 1])
    dss = m.ss_at(jy)
    jac = fd.ss_jacobian(ds, rows)
    want = np.stack([b[i] @ c[era[i]].T for i in range(4)])
    want = want + np.einsum("mij,mj->mi", jac, dss)
    assert np.allclose(got, want, atol=1e-9)
    # the two blocks are genuinely distinguishable here (c[1] == -c[0])
    wrong = b @ c[0].T + np.einsum("mij,mj->mi", jac, dss)
    assert np.allclose(got[:2], wrong[:2])
    assert not np.allclose(got[2:], wrong[2:], atol=1e-6)


def test_frozen_field_terms_legacy_path_is_unchanged(tmp_path):
    pay = _legacy_payload()
    m = sc.FrozenModel.load(_write(tmp_path, "legacy.npz", **pay))
    jy = np.array([2002.0, 2004.0])
    x, y = np.array([-300.0, 250.0]), np.array([700.0, 660.0])
    ds = _dataset(jy, x, y, fgs=1)
    rows = np.ones(len(ds), bool)
    got = sc.frozen_field_terms(ds, m, rows)
    want = fd.ofad_basis(x, y, m.rnorm) @ pay["coeffs"].T + np.einsum(
        "mij,mj->mi", fd.ss_jacobian(ds, rows), m.ss_at(jy)
    )
    assert np.allclose(got, want)
