"""FGS1r frozen model: calibration span and the star-selector evaluation modes."""

from pathlib import Path

import dataclasses

import numpy as np
import pytest

from picklefgs import science as sc

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "products/fgs1r_model.npz"


@pytest.mark.skipif(not MODEL.is_file(), reason="model not built")
def test_support_and_modes():
    m = sc.FrozenModel.load(MODEL)
    lo, hi = m.sse_support_jyear
    assert lo < 2001.0 and hi > 2008.6          # 8469 .. 11842
    assert m.sse_valid_jyear[1] > 2009.6
    assert np.all(np.diff(m.sse_epoch_jyear) > 0)
    t = np.array([2005.85, 2006.2, 2007.2, 2008.0])
    tr = m.ss_at(t)                                   # strict mode: must not raise
    it = dataclasses.replace(m, sse_mode="interp").ss_at(t)
    assert np.all(np.isfinite(tr)) and np.all(np.isfinite(it))
    # trend and LTSTAB interpolation agree to ~an epoch scatter (rho 0.25, kappa 1.2 mdeg)
    assert np.all(np.abs(tr - it)[:, 0] < 0.6e-3) and np.all(np.abs(tr - it)[:, 1] < 2.5e-3)
    assert set(np.asarray(np.load(MODEL)["proposals"]).astype(str)) == {
        "8469", "8832", "8897", "9602", "10010", "10386", "10756", "11018", "11842"}


@pytest.mark.skipif(not MODEL.is_file(), reason="model not built")
def test_smooth_mode():
    """sse_mode='smooth': quadratic LSQ over the stored epochs;
    beats the line on held-out rho epochs and stays close to the LTSTAB values."""
    m = sc.FrozenModel.load(MODEL)
    s = dataclasses.replace(m, sse_mode="smooth")
    ep, off = np.asarray(m.sse_epoch_jyear), np.asarray(m.sse_offsets_deg)
    res = off - s.ss_at(ep)
    assert np.std(res[:, 0]) < 0.16e-3 and np.std(res[:, 1]) < 1.1e-3
    lin = off - m.ss_at(ep)
    assert np.std(res[:, 0]) < 0.7 * np.std(lin[:, 0])
    # linear extrapolation past the window continues the edge tangent
    sl = dataclasses.replace(s, sse_extrap="linear")
    hi = s.sse_valid_jyear[1]
    d = sl.ss_at([hi + 1.0])[0] - sl.ss_at([hi])[0]
    t0, coef = s._sse_poly
    assert np.allclose(d, [np.polyval(np.polyder(c), hi - t0) for c in coef])
    with pytest.raises(ValueError):
        dataclasses.replace(m, sse_mode="smooth", sse_offsets_deg=None)


def test_plate_shape_belongs_to_the_model(monkeypatch, tmp_path):
    """The linear terms are a gauge of the polynomial fit: never mix files."""
    import json

    from picklefgs import fgs1r_select as fs
    from picklefgs import jointplates as jp

    ps = jp.PlateShape.load(fs.plate_shape_path())
    assert ps.sd.max() < 0.5 and 0.3 < ps.rate_per_yr[0] < 0.6  # the scale drift is physical
    other = tmp_path / "shape.json"
    other.write_text(json.dumps(dict(json.loads(fs.PLATE_SHAPE.read_text()), model_sha256="0")))
    monkeypatch.setattr(fs, "PLATE_SHAPE", other)
    with pytest.raises(ValueError, match="another model"):
        fs.plate_shape_path()
