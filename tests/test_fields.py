"""The field registry (scripts/fields.py, fields/)."""

import collections
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import fields as fr  # noqa: E402


@pytest.fixture(scope="module")
def reg():
    return fr.load_registry()


def test_roll_families_join_across_zero():
    assert len(set(fr.roll_families([359.0, 1.0, 180.0, 181.5]))) == 2
    lab = fr.roll_families([10.0, 200.0, 12.0])
    assert lab[0] == lab[2] != lab[1]


def test_every_target_has_a_field_and_every_field_a_target(reg):
    fields = {f["slug"]: f for f in reg["fields"]}
    assert len(fields) == len(reg["fields"])
    assert len({t["slug"] for t in reg["targets"]}) == len(reg["targets"])
    for t in reg["targets"]:
        assert t["slug"] in fields[t["field"]]["targets"]
        assert t["targnames"] and not set(t["targnames"]) & set(t["other_targnames"])
        assert t["source_id"] > 0 and -90 <= t["dec_deg"] <= 90
    assert {s for f in fields.values() for s in f["targets"]} == {t["slug"] for t in reg["targets"]}


def test_targets_were_observed_under_their_names(reg):
    """Every target has position-mode FGS1r exposures, and they point at it."""
    c = fr.load_census()
    row = {o: i for i, o in enumerate(c["obs_id"])}
    for f in reg["fields"]:
        by_name = collections.defaultdict(list)
        for r in fr.position_exposures(f["slug"]):
            by_name[r["target_name"]].append(row[r["obs_id"]])
        for t in (t for t in reg["targets"] if t["field"] == f["slug"]):
            i = np.array(sum((by_name[n] for n in t["targnames"]), []))
            assert i.size, t["slug"]
            dt = c["jyear"][i] - t["epoch_jyear"]
            cosd = np.cos(np.radians(t["dec_deg"]))
            x, y = (c["ra"][i] - t["ra_deg"]) * cosd * 3600, (c["dec"][i] - t["dec_deg"]) * 3600
            moved = np.hypot(x - (t["pmra_mas_yr"] or 0) * dt / 1e3, y - (t["pmdec_mas_yr"] or 0) * dt / 1e3)
            # some programmes pointed at the J2000 place, without proper motion
            assert np.median(np.minimum(moved, np.hypot(x, y))) < 7.0, t["slug"]


def test_target_under_a_reference_name_is_not_a_reference(reg):
    """ELIAS-12-REF0 and others are the target itself; as references they would anchor the plate."""
    names = {t["slug"]: t["targnames"] for t in reg["targets"]}
    assert "ELIAS-12-REF0" in names["elias_12"]
    assert "HIP-56291-FIX" in names["hip56291"]
    assert "NSV-14656" in names["gamma_cep"]


def test_known_gaia_sources(reg):
    ours = {t["slug"]: t["source_id"] for t in reg["targets"]}
    assert ours["hd140283"] == 6268770373590148224  # moves 1.2 arcsec a year
    assert ours["zeta_gem"] == 3366754155291545344
    assert ours["p3179"] == 66471220274934272


def test_pointing_errors_recover_offset_scale_and_rotation():
    from types import SimpleNamespace as Rec

    rng = np.random.default_rng(1)
    rec = []
    for orbit, shift in (("f00001", (4.0, -2.0)), ("f00002", (-1.0, 3.0))):
        for x, y in rng.uniform(-400, 400, (12, 2)):
            dx, dy = shift[0] + 0.003 * x - 0.002 * y, shift[1] + 0.002 * x + 0.003 * y
            rec.append(Rec(median=Rec(rootname=orbit + "01m", x_arcsec=x, y_arcsec=y), dx_arcsec=dx, dy_arcsec=dy,
                           matched_sep=0.1))
    rec[3].dx_arcsec += 40.0  # one star matched to a neighbour
    d = np.array([[r.dx_arcsec, r.dy_arcsec] for r in rec])
    miss = np.hypot(*(fr.pointing_errors(rec) - d).T)
    assert np.delete(miss, 3).max() < 0.2 and miss[3] > 35
