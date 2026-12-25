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
    # C1 and C3 (mean z, all stars and per filter) are reported, not asserted: README.md
    assert all(s["criteria"][k]["ok"] for k in ("C2_std", "C4_coverage", "C5_fdr"))


def test_known_mislocks_are_found():
    """Each displaced by 45-80 mas along one axis; hidden in the plates by an orbit-by-orbit solve."""
    r = _results()
    for star, n in (("p3030", 4), ("cr_boo", 4), ("hp_lib", 7), ("ex_hya", 4)):
        d = np.abs([m["displacement_mas"] for m in r[star]["mislocks"]]).max(axis=1)
        assert d.size == n and (d > 45).all() and (d < 90).all()
    assert not any(v.get("implausible") for v in r.values())


@pytest.mark.skipif(not rf.raw_dir("ru_peg").is_dir(), reason="needs the raw RU Peg files")
def test_ru_peg_from_raw_files(tmp_path):
    cfg = rf.load_config()
    entry = next(e for e in cfg["entries"] if e["field"] == "ru_peg")
    red, row, _ = rf.reduce_entry(entry, cfg)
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
    cfg = rf.load_config()
    entry = next(e for e in cfg["entries"] if e["field"] == "ru_peg")
    base = rf.reduce_entry(entry, cfg)[0]
    star = int(base.joint.offset_source_id[0])
    red = rf.reduce_entry(dict(entry, settings=dict(drop_refs=[star], target_jitter_mas=1.5, why="test")), cfg)[0]
    assert star not in red.joint.offset_source_id
    m = red.product.meta
    assert m["excluded_refs"] == str(star) and m["target_jitter_mas"] == 1.5 and m["target_jitter_from"] == "fixed"
    with pytest.raises(ValueError, match="none of"):
        rf.reduce_entry(dict(entry, settings=dict(drop_refs=[1])), cfg)
