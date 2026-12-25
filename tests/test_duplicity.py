"""Unresolved pairs from the approach-scan fringe (picklefgs.duplicity).

Synthetic tests need no data; the last ones read the committed vetting record.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from picklefgs import duplicity as du
from picklefgs.walkdown import BACKGROUND_DEFAULTS

REPO = Path(__file__).resolve().parents[1]
BG = np.array(BACKGROUND_DEFAULTS[1]).reshape(2, 2)


def _fringe(d, depth=0.5):
    """S-curve: antisymmetric, extremum 20 mas from the null, gone by ~100 mas."""
    return -depth * d / 20.0 * np.exp(0.5 * (1.0 - (d / 20.0) ** 2))


def _profile(q=0.0, sep=(0.0, 0.0), counts=4000.0, imbalance=(0.1, -0.2), extra_background=0.0, seed=None):
    """Binned scan of a star with a companion of flux ratio ``q`` displaced by ``sep`` [mas]."""
    n = np.full(du.MID.size, 50.0)
    out = np.zeros((2, 3, du.MID.size))
    for a in (0, 1):
        f = (_fringe(du.MID) + q * _fringe(du.MID - sep[a])) / (1.0 + q) + imbalance[a]
        for j, sign in enumerate((1.0, -1.0)):
            out[a, j] = n * (counts * (1.0 + sign * f) / 2.0 + BG[a, j] + extra_background / 4.0)
        out[a, 2] = n
    if seed is not None:
        out[:, :2] = np.random.default_rng(seed).poisson(out[:, :2])
    return out


def test_depth_ignores_tube_imbalance_and_brightness():
    ref, _ = du.depth(_profile())
    assert ref.min() > 0.4
    for kw in (dict(imbalance=(0.0, 0.0)), dict(counts=20.0)):
        np.testing.assert_allclose(du.depth(_profile(**kw))[0], ref, rtol=1e-9)


def test_a_companion_dilutes_the_fringe_by_its_share_of_the_light():
    ref, _ = du.depth(_profile())
    for q in (0.3, 1.0):
        d, _ = du.depth(_profile(q=q, sep=(-150.0, -150.0)))  # on the side that is not scanned
        np.testing.assert_allclose(d / ref, 1.0 / (1.0 + q), rtol=0.01)


def test_the_second_dip_shows_on_the_scanned_side_only():
    here, _ = du.curve(_profile(q=0.5, sep=(80.0, -80.0)))
    k = np.argmin(np.abs(du.MID - 100.0))
    assert here[0, k] < -0.1  # companion at +80: its own lobe near +100
    assert abs(here[1, k]) < 0.01


def test_faint_stars_look_shallow_if_the_sky_is_ignored():
    """Why the vetting measures each field's sky: at star 105's 21 counts (all four
    tubes, half of them per axis), 5 counts of sky fake a companion."""
    ref, _ = du.depth(_profile())
    p = _profile(counts=10.0, extra_background=5.0)
    np.testing.assert_allclose(du.depth(p)[0] / ref, 10.0 / 12.5, rtol=1e-9)
    np.testing.assert_allclose(du.depth(p, background=BG.ravel() + 5.0 / 4.0)[0], ref, rtol=1e-9)


def test_stated_depth_errors_match_the_scatter():
    d, e = zip(*(du.depth(_profile(counts=30.0, seed=s)) for s in range(200)))
    assert np.std(d, axis=0) == pytest.approx(np.mean(e, axis=0), rel=0.2)


def test_fringe_profile_reads_an_acquisition():
    from test_walkdown import synth_acquisition

    f, _, _ = synth_acquisition()
    p = du.fringe_profile(f)
    assert p.shape == (2, 3, du.MID.size) and p[:, 2].sum() > 200
    d, _ = du.depth(p)
    assert (d > 0.1).all()  # both slopes are negative: the fringe goes down on the + side


def test_relative_depths_compare_at_the_same_detector_position_and_skip_the_star_itself():
    """The fringe is weaker in one corner of the field; star 2 is a pair in the other."""
    star = np.repeat(np.arange(14), 2)
    left = star < 7
    xy = np.where(left[:, None], [0.0, 700.0], [300.0, 700.0]) + np.arange(28)[:, None] % 5
    prof = [_profile(q=0.5 * (s == 2), sep=(-150.0, -150.0)) if a else _profile(q=1.0, sep=(-150.0, -150.0))
            for s, a in zip(star, left)]
    bg = [BG.ravel()] * 28
    r, sample = du.relative_depths(prof, xy, star, bg)
    assert r[2][0] == pytest.approx(1.0 / 1.5, rel=0.01)
    for s in set(range(14)) - {2}:
        assert r[s][0] == pytest.approx(1.0, abs=1e-9)
    again, _ = du.relative_depths(prof[4:5], xy[4:5], star[4:5], bg[4:5], against=sample)
    assert again[2][0] == pytest.approx(r[2][0])
    assert du.relative_depths(prof[:6], xy[:6], star[:6], bg[:6])[0] == {}  # too few neighbours


def test_double_probability_recovers_the_population():
    rng = np.random.default_rng(2)
    pair = rng.random(3000) < 0.15
    truth = np.where(pair, rng.uniform(0.4, 1.0, 3000), rng.normal(1.0, 0.04, 3000))
    p, pop = du.double_probability(truth + rng.normal(0, 0.02, 3000), np.full(3000, 0.02))
    assert pop["fraction"] == pytest.approx(0.15, abs=0.03)
    assert pop["scatter"] == pytest.approx(0.04, abs=0.006)
    assert p[truth < 0.8].min() > 0.95
    for lo, hi in ((0.02, 0.2), (0.2, 0.8)):  # calibrated: a stated 30% is right 30% of the time
        k = (p > lo) & (p < hi)
        assert pair[k].mean() == pytest.approx(p[k].mean(), abs=0.08)


# ---- committed records ----


def _vetting():
    return json.loads((REPO / "products/reference_vetting.json").read_text())


def test_vetting_flags_the_pairs_gaia_resolves():
    s = _vetting()["stars"]
    close = {r["names"][0]: r["p_double"] for r in s if r["neighbour_arcsec"] < 1.0}
    found = np.mean([p > 0.5 for p in close.values()])
    # about half of the pairs Gaia resolves: the others have faint or distant companions
    others = np.mean([r["p_double"] > 0.5 for r in s if r["neighbour_arcsec"] >= 1.0])
    assert len(close) >= 30 and found > 0.4 and found > 5 * others
    flagged = [r["gaia_trouble"] for r in s if r["p_double"] > 0.9]
    rest = [r["gaia_trouble"] for r in s if r["p_double"] < 0.1]
    assert np.mean(flagged) > 0.5 > 0.2 > np.mean(rest)


def test_loose_priors_pick_the_pairs_of_a_field():
    v = dict(stars=[dict(source_id=5, neighbour_arcsec=20.0, p_double=0.99),
                    dict(source_id=6, neighbour_arcsec=20.0, p_double=0.3),
                    dict(source_id=7, neighbour_arcsec=0.4, p_double=0.1)],
             too_few_exposures=[dict(source_id=8, neighbour_arcsec=0.4), dict(source_id=9, neighbour_arcsec=9.0)])
    got, unvetted = du.loose_priors([5, 6, 7, 8, 9, 10], v)
    assert got == {5: du.FRINGE_PAIR_MAS, 7: du.GAIA_PAIR_MAS, 8: du.GAIA_PAIR_MAS}
    assert unvetted == [8, 9, 10]  # never trusted silently
