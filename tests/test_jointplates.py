"""Joint plate solve with the reference mis-lock search (picklefgs.jointplates).

Synthetic fields with known truth; tests/test_standard.py covers real ones."""

import copy
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from picklefgs import dva  # noqa: E402
from picklefgs import export as ex  # noqa: E402
from picklefgs import jointplates as jp  # noqa: E402
from picklefgs import science as sc  # noqa: E402

ROLLS = [0.0] * 7 + [180.0] * 7
LEVER = 0  # synthetic reference at x = -150", the far end of the field


def _synth(noise_mas=1.0, seed=11, rolls=ROLLS, **kw):
    """test_science's synthetic field with the references moved around the target.

    The shared helper leaves the target ~800" from its references, which is
    harmless at its 0.1 mas noise but an extreme extrapolation at 1 mas."""
    from test_science import _synthetic_field

    field, cat, wedge = _synthetic_field(rolls, seed=seed, noise_mas=noise_mas, witness=False,
                                         star_offset_prior_mas=1.0, **kw)
    ds = field.ds
    for o in np.unique(ds.orbit):
        t = (ds.orbit == o) & (field.role == "target")
        r = (ds.orbit == o) & (field.role == "ref")
        dx, dy = ds.x[t].mean() + 2.0, ds.y[t].mean() - 728.0
        ds.x[r] += dx
        ds.xi[r] += dx
        ds.y[r] += dy
        ds.eta[r] += dy
    return _resolve_plates(field), cat, wedge


def _resolve_plates(field):
    """Production plates re-solved after the data were edited."""
    ds = field.ds
    jac = sc._sky_offset_jacobian(ds, ds.use, field.ra_v1, field.dec_v1, field.roll_v3)
    field.fit, field.star_offsets = sc._fit_plates_with_offsets(
        ds, ds.use, field.fit.drift.shape[2], jac, 1.0, rnorm=field.fit.rnorm)
    return field


@pytest.fixture(scope="module")
def clean():
    field, cat, wedge = _synth()
    return (field, cat, wedge, *jp.solve_joint_plates(field, star_offset_prior_mas=1.0))


def test_roll_families_do_not_split_on_a_bin_edge():
    lab = jp.roll_families(np.array([275.8, 276.2, 160.1, 277.0, 160.0]))
    assert lab[0] == lab[1] == lab[3] != lab[2] == lab[4]
    wrap = jp.roll_families(np.array([359.5, 0.4, 180.0]))
    assert wrap[0] == wrap[1] != wrap[2]


def _errors_mas(field, cat, wedge, j):
    """Joint positions minus truth (+ the injected wedge), raveled [mas]."""
    from astropy.time import Time
    from picklefgs.crossmatch import natural_place

    ds, err = field.ds, []
    for o, xi in zip(j.orbit_index, j.xi):
        tru = []
        for i in np.flatnonzero((ds.orbit == o) & (field.role == "target")):
            ra, dec = natural_place(cat, Time(ds.time_mjd_utc[i], format="mjd", scale="utc"))
            x, y = dva.sky_to_xy(ra, dec, field.ra_v1[i], field.dec_v1[i], field.roll_v3[i], 1)
            tru.append([float(x[0]), float(y[0])])
        err.append((xi - np.mean(tru, axis=0)) / sc.MAS - np.asarray(wedge))
    return np.ravel(err)


def test_clean_field_recovers_truth_with_calibrated_errors():
    """Six fields with 1 mas noise and 1 mas catalogue errors: no false flags, and
    the stated covariance describes the actual errors."""
    chi2 = []
    for seed in range(6):
        off = np.random.default_rng(100 + seed).normal(0, 1.0, (5, 2))
        field, cat, wedge = _synth(seed=seed, ref_sky_offsets_mas=off)
        _, j = jp.solve_joint_plates(field, star_offset_prior_mas=1.0)
        assert j.bad_rows.size == 0 and not j.rejected_orbits
        e = _errors_mas(field, cat, wedge, j)
        assert np.sqrt(np.mean(e**2)) < 2.0
        chi2.append(e @ np.linalg.solve(j.cov / sc.MAS**2, e) / e.size)
    assert 0.4 < np.mean(chi2) < 1.3


def test_mislocked_lever_star_is_found_not_blamed_on_the_target(clean):
    """The commonest failure: one displaced exposure of the star at the end of
    the field.  Production absorbs it in the plate and moves the target."""
    field, _, _ = _synth()
    ds = field.ds
    hit = np.flatnonzero((field.role == "ref") & (ds.star == ds.star[
        np.flatnonzero(ds.source_id == 100 + LEVER)[0]]))[3]
    ds.x[hit] += 62e-3
    k = list(clean[4].orbit_index).index(ds.orbit[hit])
    before = sc.target_normal_points(clean[0]).xi[k]
    prod = sc.target_normal_points(_resolve_plates(copy.deepcopy(field))).xi[k]
    assert abs(prod[0] - before[0]) / sc.MAS > 8.0  # the target takes the blame

    f, j = jp.solve_joint_plates(field, star_offset_prior_mas=1.0)
    assert j.bad_rows.tolist() == [hit]
    assert j.bad_offset_mas[0] == pytest.approx([62.0, 0.0], abs=8.0)
    assert not f.ds.use[hit] and field.ds.use[hit]  # the input field is untouched
    assert np.abs(j.xi[k] - clean[4].xi[k]).max() / sc.MAS < 2.0


def test_solver_is_blind_to_where_the_target_is(clean):
    """A target displaced for a whole orbit is reported as displaced: the search
    must not remove references to bring it back into line."""
    field, _, _ = _synth()
    ds = field.ds
    orbit = clean[4].orbit_index[4]
    ds.x[(ds.orbit == orbit) & (field.role == "target")] -= 45e-3
    _, j = jp.solve_joint_plates(field, star_offset_prior_mas=1.0)
    d = (j.xi - clean[4].xi) / sc.MAS
    assert j.bad_rows.size == 0 and not j.rejected_orbits
    assert d[4] == pytest.approx([-45.0, 0.0], abs=0.1)
    assert np.abs(np.delete(d, 4, axis=0)).max() < 0.05
    assert j.hyper == pytest.approx(clean[4].hyper, rel=1e-2)


@pytest.mark.parametrize("skew", [25.0, 50.0])
def test_orbit_with_its_own_plate_is_rejected(skew):
    """One orbit of 14 with a skewed x scale.  It widens the shared scatter enough
    to hide itself (ln BF 4.8 at 25 mas/100", 2.0 at 50) unless the widths are
    fitted without it."""
    field, _, _ = _synth(noise_mas=0.5)
    ds = field.ds
    orbit = np.unique(ds.orbit)[2]
    r = (ds.orbit == orbit) & (field.role == "ref")
    ds.x[r] += skew * 1e-3 * (ds.x[r] - ds.x[r].mean()) / 100.0
    f, j = jp.solve_joint_plates(field, star_offset_prior_mas=1.0, max_bad=1)
    assert j.rejected_orbits == [str(ds.orbit_id[ds.orbit == orbit][0])]
    assert orbit not in j.orbit_index
    assert not ((f.role == "target") & (f.ds.orbit == orbit)).any()


def test_no_orbit_is_judged_against_less_than_the_calibration_scatter():
    """Orbits that agree by chance make an ordinary one look bad.  The same orbit is rejected if
    the calibration orbits scatter little, and kept if they scatter as much as it is off."""
    field, _, _ = _synth(noise_mas=0.5)
    ds = field.ds
    orbit = np.unique(ds.orbit)[2]
    r = (ds.orbit == orbit) & (field.role == "ref")
    ds.x[r] += 25e-3 * (ds.x[r] - ds.x[r].mean()) / 100.0
    name = str(ds.orbit_id[ds.orbit == orbit][0])
    for sd, rejected in ((0.5, [name]), (25.0, [])):
        shape = jp.PlateShape(np.zeros(3), np.full(3, sd))
        _, j = jp.solve_joint_plates(field, star_offset_prior_mas=1.0, max_bad=1, plate_shape=shape)
        assert j.rejected_orbits == rejected


def test_search_leaves_two_different_stars(clean):
    """One star fixes no plate, however often it was observed: the only exposure of a second
    star stays, though it is 70 mas off."""
    sy = jp._System(clean[0], 3.0)
    i = np.flatnonzero((sy.o == 0) & ~sy.is_t)
    sy.star[i[1:]] = sy.star[i[1]]
    hyper, everything = clean[4].hyper, np.ones(sy.n, bool)
    y = sy.y.copy()
    sy.y[i[0], 1] += 70.0
    good = sy.search(hyper, 1.0, sy.solve(hyper, 1.0, everything)["mg"], 0.04, 150.0, 2, True)[0]
    assert np.unique(sy.star[i[good[i]]]).size == 2
    sy.y[:] = y


def test_star_motion_option_recovers_an_injected_motion(clean):
    field, _, _ = _synth(noise_mas=0.5)
    ds = field.ds
    ref = field.role == "ref"
    star = ds.source_id == 102
    yr = (ds.time_mjd_utc - ds.time_mjd_utc[ref].mean()) / 365.25
    jac = sc._sky_offset_jacobian(ds, star, field.ra_v1, field.dec_v1, field.roll_v3)
    true = np.array([4.0, -3.0])  # mas/yr on the sky, missing from the catalogue
    shift = np.einsum("nij,j->ni", jac, true * sc.MAS) * yr[star, None]
    ds.xi[star] -= shift[:, 0]  # the catalogue place lags the star
    ds.eta[star] -= shift[:, 1]
    _, off = jp.solve_joint_plates(field, star_offset_prior_mas=1.0)
    _, on = jp.solve_joint_plates(field, star_offset_prior_mas=1.0, star_motion_mas_yr=2.0)
    k = list(on.offset_source_id).index(102)
    assert off.star_motion_mas_yr is None
    assert on.ln_like > off.ln_like + 5.0
    assert np.abs((on.star_motion_mas_yr[k] - true) / on.star_motion_sigma[k]).max() < 3.0
    assert np.abs(np.delete(on.star_motion_mas_yr, k, 0)).max() < 2.0


def test_double_reference_can_stay_with_a_loose_position():
    """A reference 12 mas from its catalogue place, as FGS sees an unresolved pair.
    Trusted, it widens every star's error and the target scatters; loose, its offset
    is measured and the target is as good as with five single stars."""
    off = np.zeros((5, 2))
    off[LEVER] = (12.0, -7.0)
    field, cat, wedge = _synth(ref_sky_offsets_mas=off)
    kw = dict(star_offset_prior_mas=1.0, plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.5)))

    def solve(f=field, **more):
        j = jp.solve_joint_plates(f, **kw, **more)[1]
        return j, np.sqrt(np.mean(_errors_mas(f, cat, wedge, j) ** 2)), np.sqrt(np.diag(j.cov).mean()) / sc.MAS

    _, rms_single, sd_single = solve(_synth()[0])
    _, rms_bad, sd_bad = solve()
    loose, rms, sd = solve(star_priors={100 + LEVER: 50.0})
    assert rms_bad > 2.5 * rms_single and sd_bad > 1.7 * sd_single
    assert rms < 1.1 * rms_single and sd < 1.1 * sd_single
    k = list(loose.offset_source_id).index(100 + LEVER)
    assert loose.offset_mas[k] == pytest.approx(off[LEVER], abs=3.0)
    # a predicted shift gives the same answer as measuring it
    told, _, _ = solve(star_priors={100 + LEVER: (12.0, -7.0, 1.0, 1.0)})
    assert told.offset_mas[k] == pytest.approx(off[LEVER], abs=2.0)
    assert np.abs(told.xi - loose.xi).max() / sc.MAS < 0.5
    with pytest.raises(ValueError, match="not a reference star"):
        jp.solve_joint_plates(field, star_priors={999: 50.0})


def test_plate_shape_trend_and_scatter_are_recovered():
    rng = np.random.default_rng(5)
    t = rng.uniform(2001, 2008, 300)
    v0, rate, sd = np.array([-114.0, 113.0, 200.0]), np.array([0.4, 0.0, 0.1]), np.array([0.3, 0.5, 0.3])
    v = v0 + (t[:, None] - 2004.0) * rate + rng.normal(0, 1, (300, 3)) * sd + rng.normal(0, 0.4, (300, 3))
    ps = jp.fit_plate_shape(t, v, np.full((300, 3), 0.4))
    np.testing.assert_allclose(ps.value, v0, atol=0.12)
    np.testing.assert_allclose(ps.rate_per_yr, rate, atol=0.05)
    np.testing.assert_allclose(ps.sd, sd, atol=0.1)
    np.testing.assert_allclose(ps.at([2004.0, 2006.0])[1] - ps.at(2004.0)[0], 2 * ps.rate_per_yr)


def test_plate_shape_prior_follows_its_own_epoch(clean):
    """A field whose plate really has the predicted shape: with the prior the target
    lands where it does for an undistorted field, although the shape drifts."""
    field, cat, wedge = _synth()
    ds = field.ds
    ps = jp.PlateShape(np.array([-30.0, 20.0, 40.0]), np.full(3, 0.3), np.array([5.0, 0.0, 0.0]), 2004.0)
    ref = field.role == "ref"
    for o in np.unique(ds.orbit):
        i = np.flatnonzero((ds.orbit == o) & ref)
        yr = 2000.0 + (ds.time_mjd_utc[ds.orbit == o].mean() - 51544.5) / 365.25
        scale, plus, cross = ps.at(yr)[0] / 1e5
        k = np.flatnonzero((ds.orbit == o) & (field.role == "target"))
        ux, uy = ds.x[i] - ds.x[k].mean(), ds.y[i] - ds.y[k].mean()
        ds.xi[i] += (scale + plus) * ux + cross * uy
        ds.eta[i] += cross * ux + (scale - plus) * uy
    _, j = jp.solve_joint_plates(field, star_offset_prior_mas=1.0, plate_shape=ps)
    _, flat = jp.solve_joint_plates(_synth()[0], star_offset_prior_mas=1.0,
                                    plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.3)))
    assert np.abs(j.xi - flat.xi).max() / sc.MAS < 0.3
    np.testing.assert_allclose(j.cov, flat.cov, rtol=0.1, atol=1e-8)


def _realigned(field, jyear):
    """The field's model with an era boundary at ``jyear`` and the same terms on both sides."""
    m = field.model
    return dataclasses.replace(field, model=dataclasses.replace(
        m, coeffs=np.stack([m.coeffs, m.coeffs]), ofad_era_bounds_jyear=np.array([1998.0, jyear, 2030.0])))


def _orbit_jyear(field):
    return jp._jyear([field.ds.time_mjd_utc[field.ds.orbit == o].mean() for o in np.unique(field.ds.orbit)])


def test_no_roll_family_spans_a_realignment():
    """The same roll before and after: two families, each with the plate shape of its era."""
    field, _, _ = _synth()
    t = np.sort(_orbit_jyear(field))
    cut = 0.5 * (t[t.size // 2 - 1] + t[t.size // 2])
    assert np.array_equal(jp.field_families(field), jp.roll_families(field.roll_v3))
    lab, late = jp.field_families(_realigned(field, cut)), jp._jyear(field.ds.time_mjd_utc) > cut
    assert not set(lab[late]) & set(lab[~late])
    for side in (late, ~late):
        assert len(set(lab[side])) == len(set(field.roll_v3[side]))

    ps = jp.PlateShape(np.zeros(3), np.full(3, 0.3), until_jyear=cut,
                       later=jp.PlateShape(np.array([300.0, -200.0, 100.0]), np.full(3, 1.3)))
    np.testing.assert_array_equal(ps.at([cut - 1, cut, cut + 1])[:, 0], [0.0, 300.0, 300.0])
    np.testing.assert_array_equal(ps.sd_at([cut - 1, cut + 1])[:, 1], [0.3, 1.3])
    # a field whose plate really jumps by that much solves as well as one that does not
    ds, moved = field.ds, _realigned(field, cut)
    for o in np.unique(ds.orbit[late]):
        i = np.flatnonzero((ds.orbit == o) & (field.role == "ref"))
        k = np.flatnonzero((ds.orbit == o) & (field.role == "target"))
        ux, uy = ds.x[i] - ds.x[k].mean(), ds.y[i] - ds.y[k].mean()
        ds.xi[i] += (100.0 * ux + 100.0 * uy) / 1e5
        ds.eta[i] += (100.0 * ux + 500.0 * uy) / 1e5
    _, j = jp.solve_joint_plates(moved, star_offset_prior_mas=1.0, plate_shape=ps)
    flat = jp.PlateShape(np.zeros(3), np.full(3, 0.3), until_jyear=cut, later=jp.PlateShape(np.zeros(3), np.full(3, 1.3)))
    _, ref = jp.solve_joint_plates(_realigned(_synth()[0], cut), star_offset_prior_mas=1.0, plate_shape=flat)
    assert np.abs(j.xi - ref.xi).max() / sc.MAS < 0.5
    assert not j.rejected_orbits and not j.bad_rows.size


def test_orbits_that_cannot_fix_a_plate_are_named():
    """Two stars, or none, cannot; one such orbit must not cost the whole field."""
    ds = _synth()[0].ds
    ids = np.unique(ds.orbit_id)
    assert sc._thin_orbits(ds, drift=1) == []
    ref = np.flatnonzero(ds.use & (ds.orbit_id == ids[2]))
    ds.use[ref[~np.isin(ds.source_id[ref], np.unique(ds.source_id[ref])[:2])]] = False
    ds.use[ds.orbit_id == ids[5]] = False
    assert sc._thin_orbits(ds, drift=1) == [str(ids[2]), str(ids[5])]


def test_late_filter_error_is_common_to_the_later_f5nd_orbits(clean, monkeypatch):
    from picklefgs import fgs1r_select

    solved, j = clean[3], clean[4]
    npts = sc.target_normal_points(solved)
    t = jp._jyear(npts.time_mjd_utc)
    monkeypatch.setattr(fgs1r_select, "REALIGNMENT_JYEAR", float(np.median(t)))
    late = (npts.is_f5nd & (t >= np.median(t))).astype(float)
    assert 0 < late.sum() < late.size
    out = jp.with_f5nd_error(solved, (0.0, 0.0), (0.4, 0.7))
    want = np.kron(np.outer(late, late), np.diag([0.16, 0.49]))
    np.testing.assert_allclose((out.joint.cov - j.cov) / sc.MAS**2, want, atol=1e-9)
    np.testing.assert_array_equal(jp.with_f5nd_error(solved, (0.0, 0.0), (0.0, 0.0)).joint.cov, solved.joint.cov)


def test_target_static_adds_one_offset_per_roll_family(clean):
    field, _, _ = _synth()
    a = jp.solve_joint_plates(field, star_offset_prior_mas=1.0)[1]
    b = jp.solve_joint_plates(field, star_offset_prior_mas=1.0, target_static=True)[1]
    d = (b.cov - a.cov) / (a.hyper["static"] * sc.MAS) ** 2
    roll = np.array([field.roll_v3[field.ds.orbit == o][0] for o in a.orbit_index])  # not in ROLLS order
    same = (roll[:, None] == roll[None]).astype(float)
    np.testing.assert_allclose(d, np.kron(same, np.eye(2)), atol=1e-6)
    np.testing.assert_array_equal(a.xi, b.xi)


def test_a_season_is_one_roll_angle_without_a_long_gap():
    t = np.array([2002.10, 2002.11, 2002.12, 2002.13, 2003.10, 2002.60])
    fam = np.array([0, 1, 0, 1, 0, 0])  # the first four orbits alternate between two roll angles
    lab = jp.seasons(t, fam)
    assert lab[0] == lab[2] and lab[1] == lab[3] and np.unique(lab).size == 4


WIDTHS = jp.NoiseWidths({"season": np.log(0.7), "season_shape": np.log(0.3)}, {"season": 0.7, "season_shape": 0.7})


def _labels(field, orbits=None):
    """(roll family, season) of each orbit."""
    ds, fam = field.ds, jp.field_families(field)
    orbits = np.unique(ds.orbit) if orbits is None else orbits
    of = np.array([fam[ds.orbit == o][0] for o in orbits])
    return of, jp.seasons(jp._jyear([ds.time_mjd_utc[ds.orbit == o].mean() for o in orbits]), of)


def _displaced(sd_mas, seed, per_season=6, n_seasons=3):
    """Two roll angles, each used in ``n_seasons`` seasons, and every reference displaced by its own
    amount in each of them."""
    n = per_season * n_seasons
    field, _, _ = _synth(rolls=[0.0] * n + [180.0] * n)
    ds, rng, orbits = field.ds, np.random.default_rng(seed), np.unique(field.ds.orbit)
    fam, start = _labels(field)[0], ds.time_mjd_utc.min()
    for q in np.unique(fam):
        for k, o in enumerate(orbits[fam == q]):
            i = ds.orbit == o
            ds.time_mjd_utc[i] += start + 100.0 * q + 250.0 * (k // per_season) + 3.0 * (k % per_season) - ds.time_mjd_utc[i].mean()
    lab = _labels(field)[1]
    assert lab.max() + 1 == 2 * n_seasons
    for k in np.unique(ds.source_id[field.role == "ref"]):
        d = rng.normal(0, sd_mas * sc.MAS, (lab.max() + 1, 2))[lab]
        for o, (dx, dy) in zip(orbits, d):
            i = (ds.orbit == o) & (ds.source_id == k)
            ds.x[i] += dx
            ds.y[i] += dy
    return field


def test_errors_common_to_a_season_do_not_average_down():
    """References displaced by 2 mas from season to season: the solve finds the width, and the season
    means of the target, about their mean per roll angle, get the error that they have.  With one or
    two orbits per season the visit-level term hides the difference; with six it cannot."""
    chi2 = {"without": 0.0, "with": 0.0}
    still = _displaced(0.0, 0)
    fam, lab = _labels(still)
    base = jp.solve_joint_plates(still, star_offset_prior_mas=1.0)[1].xi
    m = np.kron((lab[:, None] == np.unique(lab)) / np.bincount(lab), np.eye(2))  # season means ...
    of = np.array([fam[lab == k][0] for k in np.unique(lab)])
    m = m @ (np.eye(12) - np.kron((of[:, None] == of) / np.bincount(of)[of], np.eye(2)))  # ... minus their roll angle's
    for seed in range(4):
        moved = _displaced(2.0, seed)
        for k, w in (("without", None), ("with", WIDTHS)):
            # target_static off: its own share is not in these data
            _, j = jp.solve_joint_plates(moved, star_offset_prior_mas=1.0, widths=w)
            e = m.T @ ((j.xi - base) / sc.MAS).ravel()
            chi2[k] += float(e @ np.linalg.pinv(m.T @ (j.cov / sc.MAS**2) @ m, rcond=1e-8) @ e) / (4 * 8)
        assert 1.0 < j.hyper["season"] < 3.0
    # over eight such sets: 2.5 without, 1.3 with
    assert chi2["with"] < 0.65 * chi2["without"] and 0.4 < chi2["with"] < 1.6


def test_season_errors_cost_nothing_where_no_roll_angle_is_used_twice():
    """A season is then the same as a roll family: the two widths share what one had."""
    field = _displaced(2.0, 1, n_seasons=1)
    kw = dict(star_offset_prior_mas=1.0, target_static=True)
    off, on = (jp.solve_joint_plates(field, **kw, widths=w)[1] for w in (None, WIDTHS))
    np.testing.assert_allclose(on.xi, off.xi, atol=0.02 * sc.MAS)
    np.testing.assert_allclose(np.diag(on.cov), np.diag(off.cov), rtol=0.03)


def test_season_errors_of_the_target():
    """Common to its orbits of one season, and only added with its other detector-frame error."""
    field = _displaced(0.0, 0)
    kw = dict(star_offset_prior_mas=1.0, widths=WIDTHS)
    a, b = (jp.solve_joint_plates(field, **kw, target_static=t)[1] for t in (False, True))
    fam, lab = _labels(field, b.orbit_index)
    want = sum(h**2 * np.kron(q[:, None] == q, np.eye(2)) for h, q in ((b.hyper["static"], fam), (b.hyper["season"], lab)))
    np.testing.assert_allclose((b.cov - a.cov) / sc.MAS**2, want, atol=1e-6)
    np.testing.assert_array_equal(a.xi, b.xi)


def test_widths_keep_to_what_all_fields_show_unless_the_field_knows_better():
    """The prior decides a width that the field cannot measure, and hardly touches one that it can."""
    field = _synth()[0]
    names = [k for k in jp.HYPER if not k.startswith("tgt")]
    weak = jp.solve_joint_plates(field, star_offset_prior_mas=1.0)[1].hyper
    prior = jp.NoiseWidths({k: 0.0 for k in names}, {k: 0.5 for k in names})  # 1 each
    tied = jp.solve_joint_plates(field, star_offset_prior_mas=1.0, widths=prior)[1].hyper
    assert "season" not in tied  # not part of the model unless the prior has it
    # what one exposure scatters is measured well (one per star and orbit: only the sum of the two terms)
    for a in "xy":
        assert np.hypot(tied[f"ref_{a}"], tied[f"visit_{a}"]) == pytest.approx(np.hypot(weak[f"ref_{a}"], weak[f"visit_{a}"]), rel=0.15)
    # these data have no field distortion, but two roll angles do not prove that
    assert weak["static"] < 0.3 and 0.4 < tied["static"] < 1.0


def test_catalogue_width_comes_with_the_noise_widths():
    field = _synth()[0]
    w = jp.NoiseWidths({}, {}, catalogue_mas=0.5)
    a = jp.solve_joint_plates(field, widths=w)[1]
    b = jp.solve_joint_plates(field, star_offset_prior_mas=0.5)[1]
    c = jp.solve_joint_plates(field, star_offset_prior_mas=2.0)[1]
    np.testing.assert_allclose(a.cov, b.cov)
    assert np.trace(a.cov) < 0.9 * np.trace(c.cov)


def _vetted(field, **pairs):
    ids = np.unique(field.ds.source_id[field.role == "ref"])
    return dict(stars=[dict(source_id=int(s), p_double=pairs.get("fringe") == s and 0.99 or 0.01,
                            neighbour_arcsec=0.5 if pairs.get("gaia") == s else 30.0) for s in ids])


def test_standard_recipe_handles_pairs_steady_or_hopping():
    """FGS can lock on either star of a pair Gaia resolves (W Sgr's 9879_65)."""
    flat = dict(plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.3)), wedge="fit", star_terms=False)
    star = 100 + LEVER
    off = np.zeros((5, 2))
    off[LEVER] = (150.0, -90.0)
    steady, cat, wedge = _synth(ref_sky_offsets_mas=off)
    _, j, info = jp.solve_standard(steady, vetting=_vetted(steady, gaia=star), **flat)
    assert info["loose_refs"] == str(star) and j.bad_rows.size == 0
    assert j.offset_mas[list(j.offset_source_id).index(star)] == pytest.approx([150.0, -90.0], abs=5.0)
    assert np.sqrt(np.mean(_errors_mas(steady, cat, wedge, j) ** 2)) < 2.0

    hop, cat, wedge = _synth()
    ds = hop.ds
    moved = np.isin(ds.orbit, np.unique(ds.orbit)[::2]) & (ds.source_id == star) & (hop.role == "ref")
    ds.x[moved] += 0.15
    _, j, info = jp.solve_standard(hop, vetting=_vetted(hop, gaia=star), **flat)
    assert "suspect" not in info
    assert set(j.bad_rows) <= set(np.flatnonzero((ds.source_id == star))) and j.bad_rows.size >= moved.sum()
    assert np.sqrt(np.mean(_errors_mas(hop, cat, wedge, j) ** 2)) < 2.0


def test_implausible_widths_are_named(clean):
    j = clean[4]
    assert jp.implausible_widths(j) == ""
    bad = dataclasses.replace(j, hyper=dict(j.hyper, visit_y=17.1))
    assert jp.implausible_widths(bad) == "visit_y 17 mas"


def test_thorough_search_is_not_fooled_by_widths_the_mislocks_inflated():
    """Pleiades and CR Boo: one mis-lock in most orbits, on different stars.  Fitting the
    widths first calls that visit-level scatter."""
    field, _, _ = _synth()
    ds, hit = field.ds, []
    stars = np.unique(ds.source_id[field.role == "ref"])
    for k, o in enumerate(np.unique(ds.orbit)[::2]):
        i = np.flatnonzero((ds.orbit == o) & (ds.source_id == stars[k % 5]) & (field.role == "ref"))[0]
        ds.y[i] += 65e-3
        hit.append(i)
    kw = dict(star_offset_prior_mas=1.0, plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.3)))
    _, j = jp.solve_joint_plates(field, **kw, thorough=True)
    assert sorted(j.bad_rows.tolist()) == sorted(hit)
    assert not jp.implausible_widths(j) and j.hyper["visit_y"] < 2.0


def test_star_mislocked_for_a_whole_roll_family_is_found():
    """HP Lib's 9168_19: displaced in every orbit at one roll angle, so that no single
    orbit looks wrong once each star may have an offset per roll angle."""
    field, cat, wedge = _synth()
    ds = field.ds
    roll = np.round(field.roll_v3).astype(int)
    mine = (ds.source_id == 100 + LEVER) & (roll == roll[0]) & (field.role == "ref")
    ds.y[mine] += 65e-3
    kw = dict(star_offset_prior_mas=1.0, plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.3)))
    _, plain = jp.solve_joint_plates(field, **kw)
    _, j = jp.solve_joint_plates(field, **kw, thorough=True)
    assert set(j.bad_rows) == set(np.flatnonzero(mine))
    assert j.hyper["static"] < 2.0
    e, e0 = (np.sqrt(np.mean(_errors_mas(field, cat, wedge, q) ** 2)) for q in (j, plain))
    assert e < 1.0 and e0 > 4.0


def test_standard_recipe_warns_about_references_nobody_looked_at():
    field, _, _ = _synth()
    with pytest.warns(UserWarning, match="without a fringe check"):
        _, _, info = jp.solve_standard(field, vetting=dict(stars=[]), wedge="fit", star_terms=False,
                                       plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.3)))
    assert len(info["unvetted_refs"].split(",")) == 5


def test_export_factorization_and_round_trip(clean, tmp_path):
    from test_export import _stub_wedge_model

    _, cat, wedge, f, _ = clean
    rs = {k: float(cat[k][0]) for k in ("ra", "dec", "parallax", "pmra", "pmdec")}
    prod = ex.build_epoch_astrometry(f, _stub_wedge_model(*wedge),
                                     dict(rs, rv_kms=0.0, epoch_jyear=2016.0, source_id=1))
    ex.write_product(prod, tmp_path / "p.fits")
    back = ex.read_product(tmp_path / "p.fits")
    rebuilt = back.cov_cond + back.offset_design @ back.offset_cov @ back.offset_design.T
    np.testing.assert_allclose(rebuilt, back.cov_marg, rtol=1e-8, atol=1e-10)
    a, b = ex.refit_from_product(back), ex.refit_from_product(back, marginalize=False)
    assert a["parallax_mas"] == pytest.approx(b["parallax_mas"], abs=1e-8)
    assert a["parallax_mas"] == pytest.approx(rs["parallax"], abs=3 * a["sigma"][2])


def test_target_jitter_ignores_season_offsets():
    """The jitter measures scatter within a season, not offsets between seasons."""
    rng = np.random.default_rng(3)
    lab = np.repeat(np.arange(8), 40)
    res = rng.normal(0, 1.0, (lab.size, 2)) + rng.normal(0, 30.0, (8, 2))[lab]
    chi2, dof = jp.season_chi2(res, np.eye(2 * lab.size), lab)
    assert dof == 2 * lab.size - 16
    assert chi2 / dof == pytest.approx(1.0, abs=0.15)


@pytest.mark.parametrize("extra, added", [(0.0, False), (3.0, True)])
def test_target_jitter_only_where_it_shows(clean, extra, added):
    """Seven orbits at each of two roll angles.  Ordinary scatter adds nothing, whichever side of its
    expectation it falls on; scatter that the errors cannot explain is brought to its dof."""
    field, j = clean[3], clean[4]
    c, rng = j.cov / sc.MAS**2, np.random.default_rng(5)
    n = np.zeros(20)
    for k in range(20):
        res = (np.linalg.cholesky(c) @ rng.normal(size=len(c)) + extra * rng.normal(size=len(c))).reshape(-1, 2)
        out = jp.with_target_jitter(field, res).joint
        n[k] = out.target_jitter_mas
        np.testing.assert_allclose(out.cov, j.cov + np.eye(len(c)) * (n[k] * sc.MAS) ** 2)
    assert (n > 0).sum() >= 15 if added else (n > 0).sum() <= 4  # one expected
    if added:
        assert np.median(n) == pytest.approx(extra, rel=0.3)


def test_star_terms_are_removed_from_every_star_and_priced():
    """Displace each star by its colour and brightness: with the calibration the target lands
    where it did, and the calibration's uncertainty is common to all its positions."""
    from picklefgs.latcol import StarTerms

    kw = dict(star_offset_prior_mas=1.0, plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.3)))
    field, _, _ = _synth()
    ds = field.ds
    ids = np.unique(ds.source_id)
    phot = np.stack([np.linspace(-0.5, 2.5, ids.size), np.linspace(15.5, 9.0, ids.size)], 1)[np.searchsorted(ids, ds.source_id)]
    terms = StarTerms(np.array([[2.0, -0.4], [0.5, 0.2]]), np.zeros((2, 2, 2)))
    clean_xi = jp.solve_joint_plates(field, **kw)[1].xi
    shift = terms.values(*phot.T) @ terms.coef.T * sc.MAS
    ds.x += shift[:, 0]
    ds.y += shift[:, 1]
    field = dataclasses.replace(field, photometry=phot)
    off = jp.solve_joint_plates(field, **kw)[1]
    on = jp.solve_joint_plates(field, **kw, star_terms=terms)[1]
    assert np.abs(off.xi - clean_xi).max() / sc.MAS > 1.0
    assert np.abs(on.xi - clean_xi).max() / sc.MAS < 0.05

    unsure = dataclasses.replace(terms, cov=np.array([np.diag([0.25, 0.0]), np.zeros((2, 2))]))
    more = jp.solve_joint_plates(field, **kw, star_terms=unsure)[1].cov - on.cov
    vals, vecs = np.linalg.eigh(more / sc.MAS**2)
    assert vals[-1] > 0.01 and np.abs(vals[:-1]).max() < 1e-6 * vals[-1] + 1e-9  # one shared direction
    assert np.abs(vecs[1::2, -1]).max() < 0.3 * np.abs(vecs[0::2, -1]).max()  # along x


def test_a_star_without_photometry_counts_as_average():
    from picklefgs.latcol import StarTerms

    t = StarTerms(np.ones((2, 2)), np.zeros((2, 2, 2)))
    v = t.values([np.nan, 1.9], [np.nan, 14.0])
    np.testing.assert_allclose(v, [[0.0, 0.6], [1.0, 1.0]])


def test_standard_recipe_needs_photometry():
    field, _, _ = _synth()
    with pytest.raises(ValueError, match="photometry"):
        jp.solve_standard(field, vetting=_vetted(field), wedge="fit", plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.3)))


def test_wrong_locks_are_expected_on_one_side():
    gain = jp._fringe_gain(np.array([[0.0, 70.0], [0.0, -70.0], [64.0, 0.0], [90.0, 90.0]]), 150.0)
    assert gain[0] > 4.0 and gain[2] > 1.5
    np.testing.assert_allclose(gain[[1, 3]], np.log(0.5), atol=0.01)


def test_two_wrong_locks_of_the_target_in_one_orbit():
    """Two of four target exposures on the neighbouring fringe: the side tells which two."""
    field, _, _ = _synth()
    ds = field.ds
    kw = dict(star_offset_prior_mas=1.0, plate_shape=jp.PlateShape(np.zeros(3), np.full(3, 0.3)), thorough=True)
    clean_xi = jp.solve_joint_plates(field, **kw)[1].xi
    orbit = np.unique(ds.orbit)[2]
    mine = np.flatnonzero((ds.orbit == orbit) & (field.role == "target"))
    if mine.size < 4:
        pytest.skip("the synthetic field has fewer than four target exposures per orbit")
    ds.y[mine[[0, 2]]] += 70e-3
    _, j = jp.solve_joint_plates(field, **kw)
    assert set(j.bad_rows) == set(mine[[0, 2]])
    assert np.abs(j.xi - clean_xi).max() / sc.MAS < 2.0
