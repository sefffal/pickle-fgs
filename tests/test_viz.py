"""Frame math behind the two-frame residual quiver figures (picklefgs.viz).

Synthetic ground truth: inject a per-star SKY-anchored offset (appears in the
detector frame rotated by roll, res_fgs = R(sign*roll) @ o_sky) or a
DETECTOR-fixed offset (constant in the detector frame), and check that the
coherence statistic separates them in the expected frame -- the sky-vs-detector
parity lever (viz module docstring).
"""

import numpy as np
import pytest

from picklefgs import viz


def _rot_apply(o, roll_rad, sign):
    th = sign * roll_rad
    c, s = np.cos(th), np.sin(th)
    return np.stack([c * o[:, 0] - s * o[:, 1], s * o[:, 0] + c * o[:, 1]], axis=1)


def _synth(kind, sign=+1, noise=0.05, seed=7):
    """n_star stars x rolls x repeats; returns (res_fgs, star, roll_rad, group)."""
    rng = np.random.default_rng(seed)
    n_star, repeats = 6, 3
    rolls_deg = np.array([42.0, 91.0, 150.0, 214.0, 269.0, 315.0])
    o = rng.normal(0, 1.0, size=(n_star, 2))  # per-star offset, ~1 (mas)
    star, roll = np.meshgrid(np.arange(n_star), np.repeat(rolls_deg, repeats))
    star, roll = star.ravel(), roll.ravel()
    roll_rad = np.radians(roll)
    if kind == "sky":
        res = _rot_apply(o[star], roll_rad, sign)
    elif kind == "detector":
        res = o[star].copy()
    else:
        raise ValueError(kind)
    res += rng.normal(0, noise, size=res.shape)
    return res, star, roll_rad, np.round(roll).astype(int)


def test_derotate_inverts_rotation():
    rng = np.random.default_rng(1)
    o = rng.normal(size=(50, 2))
    roll = rng.uniform(0, 2 * np.pi, 50)
    for sign in (+1, -1):
        res = _rot_apply(o, roll, sign)
        np.testing.assert_allclose(viz.derotate_to_sky(res, roll, sign), o, atol=1e-12)


def test_group_mean_vectors_counts():
    res, star, roll_rad, group = _synth("sky")
    si, gi, mv, n = viz.group_mean_vectors(res, star, group)
    assert (n == 3).all()  # 3 repeats per (star, roll) cell
    assert len(si) == 6 * 6  # every star x roll cell kept
    assert mv.shape == (36, 2)


@pytest.mark.parametrize("true_sign", [+1, -1])
def test_sky_anchored_offset_coheres_in_sky_frame(true_sign):
    res, star, roll_rad, group = _synth("sky", sign=true_sign)
    sign, *_ = viz.best_sky_sign(res, roll_rad, star)
    assert sign == true_sign
    sky = viz.derotate_to_sky(res, roll_rad, sign)
    si, _, mv_sky, _ = viz.group_mean_vectors(sky, star, group)
    _, coh_sky = viz.per_star_coherence(si, mv_sky)
    si2, _, mv_det, _ = viz.group_mean_vectors(res, star, group)
    _, coh_det = viz.per_star_coherence(si2, mv_det)
    assert np.median(coh_sky) > 0.95  # static in the de-rotated frame
    assert np.median(coh_det) < 0.5  # scrambles in the detector frame


def test_detector_fixed_offset_coheres_in_detector_frame():
    res, star, roll_rad, group = _synth("detector")
    si, _, mv_det, _ = viz.group_mean_vectors(res, star, group)
    _, coh_det = viz.per_star_coherence(si, mv_det)
    assert np.median(coh_det) > 0.95
    for sign in (+1, -1):  # neither parity makes it sky-static
        sky = viz.derotate_to_sky(res, roll_rad, sign)
        si2, _, mv_sky, _ = viz.group_mean_vectors(sky, star, group)
        _, coh_sky = viz.per_star_coherence(si2, mv_sky)
        assert np.median(coh_sky) < 0.5


def test_sky_jacobians_orthogonal_and_invert():
    # arbitrary attitudes; J of the real sky->ideal map is ~orthogonal at the
    # field center, and solve_sky_offsets inverts J @ o exactly
    ra_v1 = np.array([92.1, 92.1, 92.1])
    dec_v1 = np.array([24.3, 24.3, 24.3])
    roll = np.array([91.0, 271.0, 322.0])
    fgs = np.array([1, 1, 1])
    J = viz.sky_jacobians(92.4, 24.1, ra_v1, dec_v1, roll, fgs)
    assert J.shape == (3, 2, 2)
    for Ji in J:
        np.testing.assert_allclose(Ji @ Ji.T, np.eye(2), atol=1e-4)
    rng = np.random.default_rng(3)
    o = rng.normal(size=(3, 2))
    res = np.einsum("nij,nj->ni", J, o)
    np.testing.assert_allclose(viz.solve_sky_offsets(res, J), o, atol=1e-10)
    # 180-deg-apart rolls at the same pointing flip the sky response exactly
    np.testing.assert_allclose(J[0], -J[1], atol=1e-4)


def test_cluster_rolls_merges_near_identical_rolls():
    roll = np.array([268.9, 269.6, 271.7, 90.0, 91.2, 42.0, 340.0])
    lab = viz.cluster_rolls(roll, tol=3.0)
    assert lab[0] == lab[1] == lab[2]  # the 269 family
    assert lab[3] == lab[4]  # the 91 family
    assert len(np.unique(lab)) == 4
    assert lab[5] == 42 and lab[6] == 340  # labels are cluster-mean degrees


def test_vector_coherence_limits():
    v = np.tile([1.0, 2.0], (5, 1))
    assert viz.vector_coherence(v) == pytest.approx(1.0)
    v = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    assert viz.vector_coherence(v) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(viz.vector_coherence(np.array([[1.0, 0.0]])))
