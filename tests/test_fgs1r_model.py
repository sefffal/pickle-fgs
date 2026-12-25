"""FGS1r frozen model: its two eras, calibration span and star-selector evaluation."""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from picklefgs import fgs1r_select as fs
from picklefgs import jointplates as jp
from picklefgs import sse_gp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
T = fs.REALIGNMENT_JYEAR


@pytest.fixture(scope="module")
def model():
    return fs.load()


def early(m):
    """The era before the realignment as a single-era model."""
    k = np.asarray(m.sse_era_index) == 0
    return dataclasses.replace(
        m, coeffs=m.coeffs[0], ofad_era_bounds_jyear=None, sse_era_index=None, sse_epoch_jyear=m.sse_epoch_jyear[k],
        sse_offsets_deg=m.sse_offsets_deg[k], sse_gp_hyp=m.sse_gp_hyp[0], sse_gp_grid=m.sse_gp_grid[0])


def test_eras_and_support(model):
    assert model.sse_mode == "gp" and model.sse_propagate and model.n_ofad_era == 2
    assert model.ofad_era_bounds_jyear[1] == T  # one constant for model, plate shape, families, vetting
    ep, era = np.asarray(model.sse_epoch_jyear), np.asarray(model.sse_era_index)
    assert np.all(np.diff(ep) > 0) and np.array_equal(era, (ep > T).astype(int))
    assert ep[0] < 2000.7 and 2008.9 < ep[era == 0].max() < T and 2009.6 < ep[era == 1].min() and ep[-1] > 2017.6
    p = set(np.load(fs.MODEL)["proposals"].astype(str))
    assert {"8469", "8832", "9602", "11842", "11870"} < p and {"11871", "12098", "12383", "14354"} < p


def test_nothing_is_shared_across_the_realignment(model):
    """Each side is predicted from its own epochs, and their errors are independent."""
    t = np.array([2008.5, T - 0.001, T + 0.001, 2010.0])
    c = model.ss_cov(t)
    assert np.all(c[:, :2, 2:] == 0) and np.all(np.linalg.eigvalsh(c) > -1e-15)
    np.testing.assert_array_equal(model.ss_at(t[:2]), early(model).ss_at(t[:2]))
    np.testing.assert_array_equal(model.coeffs_at(t)[:2], model.coeffs[[0, 0]])
    np.testing.assert_array_equal(model.coeffs_at(t)[2:], model.coeffs[[1, 1]])


def test_uncertainty_grows_where_calibration_is_thin(model):
    sd = np.sqrt(np.diagonal(model.ss_cov([2004.5, 2009.1, 2011.0, 2018.68]), axis1=1, axis2=2)) * 1e3  # mdeg
    assert np.isfinite(model.ss_at([2018.68])).all()  # the last science epochs are not refused
    assert (sd[:, 1] > sd[:, 2]).all() and (sd[:, 3] > 1.5 * sd[:, 2]).all()
    assert (sd[:, 2] > 1.5 * sd[:, 0]).all() and sd[1].max() < 2.0


def test_orbit_scatter_is_separated_from_measurement_noise():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(2009.6, 2017.6, 400))
    y = 2.0 + 0.8 * (t - 2013) - 0.1 * (t - 2013) ** 2 + rng.normal(0, 0.8, t.size) + rng.normal(0, 0.6, t.size)
    amp, ell, w = sse_gp.fit_orbit_scatter(t, y, 0.6)
    assert amp == pytest.approx(0.8, abs=0.08) and w == 0.6
    _, c = sse_gp.posterior(t, y, (amp, ell, w), np.array([2011.0, 2011.0 + 2e-4]))  # two consecutive orbits
    assert c[0, 0] == pytest.approx(amp**2, rel=0.05) and abs(c[0, 1]) < 0.05 * c[0, 0]


def test_smooth_mode_is_single_era(model):
    """sse_mode='smooth': quadratic LSQ over the stored epochs, close to the GP."""
    one = early(model)
    s = dataclasses.replace(one, sse_mode="smooth", sse_propagate=False)
    ep = np.asarray(one.sse_epoch_jyear)
    res = np.asarray(one.sse_offsets_deg) - s.ss_at(ep)
    assert np.std(res[:, 0]) < 0.16e-3 and np.std(res[:, 1]) < 1.1e-3
    # linear extrapolation past the window continues the edge tangent
    sl = dataclasses.replace(s, sse_extrap="linear")
    hi = s.sse_valid_jyear[1]
    d = sl.ss_at([hi + 1.0])[0] - sl.ss_at([hi])[0]
    t0, coef = s._sse_poly
    assert np.allclose(d, [np.polyval(np.polyder(c), hi - t0) for c in coef])
    for mode in ("smooth", "trend"):
        with pytest.raises(ValueError, match="single OFAD era"):
            dataclasses.replace(model, sse_mode=mode, sse_propagate=False).ss_at([2005.0])


def test_calibration_exposures_are_chosen_by_their_headers():
    """13174, 14354 and 11871 also hold pupil, Transfer-mode and FGS3 exposures."""
    from types import SimpleNamespace as N

    import build_fgs1r_model as bm

    good = dict(fgs_no=1, mode="POSITION", filter="F583W ")
    assert bm.usable(N(**good))
    for bad in (dict(fgs_no=3), dict(mode="TRANSFER"), dict(filter="PUPIL")):
        assert not bm.usable(N(**{**good, **bad}))


def test_plate_shape_belongs_to_the_model(monkeypatch, tmp_path):
    """The linear terms are a gauge of the polynomial fit: never mix files."""
    ps = jp.PlateShape.load(fs.plate_shape_path())
    assert ps.until_jyear == T
    assert ps.sd.max() < 0.5 and 0.3 < ps.rate_per_yr[0] < 0.6  # the scale drift is physical
    other = tmp_path / "shape.json"
    other.write_text(json.dumps(dict(json.loads(fs.PLATE_SHAPE.read_text()), model_sha256="0")))
    monkeypatch.setattr(fs, "PLATE_SHAPE", other)
    with pytest.raises(ValueError, match="another model"):
        fs.plate_shape_path()


def test_held_out_stars():
    """The stated position errors are right to 20% on stars solved as if they were the target."""
    s = json.loads((REPO / "validation/held_out_stars.json").read_text())["summary"]
    assert s["before 2009"]["n"] >= 90 and 0.8 < s["before 2009"]["error_scale"] < 1.2


def test_star_terms_agree_on_both_sides_of_the_realignment():
    import json

    from picklefgs import fgs1r_select as fs
    from picklefgs.latcol import StarTerms

    d, t = json.loads(fs.STAR_TERMS.read_text()), StarTerms.load(fs.STAR_TERMS)
    color, sd = t.coef[0, 0], t.cov[0, 0, 0] ** 0.5
    assert color > 4 * sd and 0.4 < color < 1.3  # redder stars are measured at larger x
    assert t.coef[0, 1] < -3 * t.cov[0, 1, 1] ** 0.5  # fainter ones at smaller x
    a, b = (d["by_era"][k] for k in ("before 2009", "after 2009"))
    z = (np.array(a["coef"]) - b["coef"]) / np.hypot(a["sigma"], b["sigma"])
    assert np.abs(z).max() < 2.5
