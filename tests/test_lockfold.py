"""Gate-1 fold-back via the row-level lock-state mixture.

A synthetic row-level mixture unit test (no data required).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

from picklefgs import lockstate as lk  # noqa: E402


def test_ref_rows_mixture_synthetic_injection():
    """A single displaced reference exposure, seeded to the EM, stays
    row-level flagged with its full crossing value priced while its
    (star, family) siblings stay clean -- the straddled-group mode the
    group-level mixture cannot represent.  (Seeded because the 5-row
    synthetic visits let the 4-parameter plate absorb ~80% of a lone
    crossing; a measured field with ~7 rows/visit and repeated crossings
    converges blind.)"""
    from test_science import _synthetic_field

    field, cat, wedge = _synthetic_field(
        rolls=[0.0, 0.0, 0.0, 180.0, 180.0, 90.0, 270.0, 45.0],
        witness=False, star_offset_prior_mas=1.5,
    )
    ds = field.ds
    # displace ONE exposure of ref star 2 (measured wrong-lock signature):
    # star 2's other same-family rows must stay clean
    refs = np.flatnonzero((field.role == "ref") & (ds.star == 2))
    hit = refs[0]
    ds.xi[hit] -= 40.0e-3  # the catalog-anchored coordinate moves opposite
    import picklefgs.science as sc

    drift = field.fit.drift.shape[2] if field.fit.drift is not None else 0
    jac = sc._sky_offset_jacobian(ds, ds.use, field.ra_v1, field.dec_v1, field.roll_v3)
    field.fit, field.star_offsets = sc._fit_plates_with_offsets(
        ds, ds.use, drift, jac, 1.5, rnorm=field.fit.rnorm)

    init = np.full(len(ds), -1)
    init[hit] = 0
    rf = lk.mixture_ref_rows_fit(field, init_lock_rows=init)
    assert rf.converged
    assert int((rf.lock_rows >= 0).sum()) == 1
    assert rf.lock_rows[hit] >= 0
    assert rf.p_flip[hit] > 0.99
    g = rf.groups[0]
    assert g["n_rows"] == 1
    assert g["delta_mas"][0] == pytest.approx(40.0, abs=3.0)
    # siblings clean and the healed plates tight
    others = refs[1:]
    assert np.all(rf.p_flip[others][np.isfinite(rf.p_flip[others])] < 0.5)
    assert max(rf.field.fit.rms_mas) < 2.0
    # a clean-field control seeded the same way must UNFLAG the row (the
    # E-step, not the seed, owns the states)
    field2, *_ = _synthetic_field(
        rolls=[0.0, 0.0, 0.0, 180.0, 180.0, 90.0, 270.0, 45.0],
        witness=False, star_offset_prior_mas=1.5,
    )
    rf2 = lk.mixture_ref_rows_fit(field2, init_lock_rows=init)
    assert int((rf2.lock_rows >= 0).sum()) == 0
