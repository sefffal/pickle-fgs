"""The standard recipe on real fields: committed results, and one full reduction if the raw data are there."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import compare_with_gaia as cg  # noqa: E402
import reduce_field as rf  # noqa: E402
from picklefgs import export, standard  # noqa: E402


def _results():
    return {p.stem: json.loads(p.read_text()) for p in (REPO / "validation/results").glob("*.json")}


def test_parallaxes_agree_with_gaia_without_exclusions():
    s = json.loads((REPO / "validation/summary.json").read_text())
    assert s["this_work"]["n"] >= 20
    # the size of the errors is asserted; the means and the coverage are reported: README.md
    assert all(s["criteria"][k]["ok"] for k in ("C2_std", "C5_fdr"))


def test_known_mislocks_are_found():
    """Each displaced by 45-80 mas along one axis; hidden in the plates by an orbit-by-orbit solve."""
    r = _results()
    for star, n in (("p3030", 4), ("cr_boo", 4), ("hp_lib", 7), ("ex_hya", 4)):
        d = np.abs([m["displacement_mas"] for m in r[star]["mislocks"]]).max(axis=1)
        assert d.size == n and (d > 45).all() and (d < 90).all()
    # V807 Tau: three epochs, three references
    assert {s for s, v in r.items() if v.get("implausible")} <= {"elias_12"}


@pytest.mark.skipif(not rf.raw_dir("ru_peg").is_dir(), reason="needs the raw RU Peg files")
def test_ru_peg_from_raw_files(tmp_path):
    red, row = rf.reduce_entry(rf.load_targets()["ru_peg"])
    export.write_product(red.product, tmp_path / "p.fits")
    fit = export.refit_from_product(export.read_product(tmp_path / "p.fits"))
    want = _results()["ru_peg"]
    assert red.product.meta["plx_check_mas"] == pytest.approx(want["pi_mas"], abs=0.02)
    assert fit["parallax_mas"] == pytest.approx(want["pi_mas"], abs=0.05)
    assert abs(want["pi_mas"] - float(row["parallax"])) < 2.5 * want["sigma_mas"]


def test_criteria_catch_errors_that_are_too_small():
    rng = np.random.default_rng(1)
    rows = [dict(name=str(i), z=z, wedge=bool(i % 2)) for i, z in enumerate(rng.normal(0, 1, 40))]
    assert all(c["ok"] for c in cg.criteria(rows).values())
    assert not cg.criteria([dict(r, z=3 * r["z"]) for r in rows])["C2_std"]["ok"]


def test_one_target_filter_per_orbit():
    from types import SimpleNamespace as N

    def exp(root, role, filt):
        return N(role=role, filter=filt, median=N(rootname=root))
    e = [exp("aaaa0101m", "target", "F5ND"), exp("aaaa0102m", "target", "F5ND"), exp("aaaa0103m", "target", "F583W"),
         exp("aaaa0104m", "ref", "F583W"), exp("aaaa0201m", "target", "F583W")]
    keep, dropped = standard.one_target_filter_per_orbit(e)
    assert dropped == 1 and e[2] not in keep and e[3] in keep and e[4] in keep


@pytest.mark.skipif(not rf.raw_dir("ru_peg").is_dir(), reason="needs the raw RU Peg files")
def test_settings_are_applied_and_recorded():
    entry = rf.load_targets()["ru_peg"]
    base = rf.reduce_entry(entry)[0]
    star = int(base.joint.offset_source_id[0])
    red = rf.reduce_entry(dict(entry, settings=dict(drop_refs=[star], target_jitter_mas=1.5, why="test")))[0]
    assert star not in red.joint.offset_source_id
    m = red.product.meta
    assert m["excluded_refs"] == str(star) and m["target_jitter_mas"] == 1.5 and m["target_jitter_from"] == "fixed"
    with pytest.raises(ValueError, match="none of"):
        rf.reduce_entry(dict(entry, settings=dict(drop_refs=[1])))


@pytest.mark.skipif(not rf.raw_dir("hp_lib").is_dir(), reason="needs the raw HP Lib files")
def test_a_companions_orbit_does_not_inflate_the_errors(monkeypatch):
    """The target moves by 30 mas between seasons: a parallax-only fit fails, the errors stay."""
    from picklefgs import science

    target = rf.load_targets()["hp_lib"]
    base = rf.reduce_entry(target)[0].product
    real = science._dataset_from_medians

    def moved(exposures, apply_dva):
        ds = real(exposures, apply_dva)
        ds.x += 0.03 * (np.abs(ds.time_mjd_utc - 52530.0) < 60.0)  # one of five seasons
        return ds
    monkeypatch.setattr(science, "_dataset_from_medians", moved)
    red = rf.reduce_entry(target)[0].product
    assert red.meta["chi2red_5p"] > 3 * max(1.0, base.meta["chi2red_5p"]) and red.meta["sigma_inflation"] == 1.0
    # motion within a season is jitter by definition, and that is all that is added
    more = red.meta["target_jitter_mas"] ** 2 - base.meta["target_jitter_mas"] ** 2
    np.testing.assert_allclose(np.diag(red.cov_marg) - np.diag(base.cov_marg), more, atol=0.05)


@pytest.mark.skipif(not rf.raw_dir("ru_peg").is_dir(), reason="needs the raw RU Peg files")
def test_two_epochs_give_positions_but_no_parallax():
    target = rf.load_targets()["ru_peg"]
    base = rf.reduce_entry(target)[0].product
    late = [str(o) for o in base.orbit_id[2:]]
    p = rf.reduce_entry(dict(target, settings=dict(drop_exposures=late)))[0].product
    assert len(p.orbit_id) == 2 and not p.meta["plx_measured"] and p.meta["plx_check_sigma"] == 1000.0
    assert np.isfinite(p.dxy_mas).all() and np.sqrt(np.diag(p.cov_marg)).max() < 10.0


@pytest.mark.skipif(not rf.raw_dir("ff_tau").is_dir(), reason="needs the raw FF Tau files")
def test_an_epoch_on_three_reference_exposures_is_kept():
    """FF Tau has two epochs, one of them on three exposures of three reference stars: too few for a
    plate with drift, but the target's own exposures measure the drift."""
    p = rf.reduce_entry(rf.load_targets()["ff_tau"])[0].product
    assert [str(o) for o in p.orbit_id] == ["f64z07", "f64z08"]
