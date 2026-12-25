#!/usr/bin/env python
"""Everything needed to judge one reduced field.

    python scripts/field_report.py ru_peg             # without the target's result
    python scripts/field_report.py ru_peg --compare   # only the target against Gaia DR4

Decisions about a field are taken from the first and written down before the second is
run (fields/README.md).  Prints, and writes to validation/reports/<star>.json:

orbits      date, roll, side of the 2009 realignment, exposures, references, residual
references  each star's Gaia quality, treatment, brightness check, mis-locks, fitted offset
held out    each reference solved as if it were the target, against its own Gaia place
left out    how far the target moves when each reference is removed

Brightness check: log counts against Gaia G over all vetted stars.  A star more than
0.5 mag off is probably not the star the exposure looked at.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import reduce_field as rf  # noqa: E402
from picklefgs import duplicity, fgs1r_select, jointplates, science  # noqa: E402
from picklefgs.crossmatch import catalog_epoch, load_gaia_catalog  # noqa: E402
from picklefgs.latcol import StarTerms  # noqa: E402

VETTING = json.loads(fgs1r_select.VETTING.read_text())
OUT = REPO / "validation/reports"
MAS = science.MAS


def brightness_offsets() -> dict:
    """{source_id: magnitudes fainter (+) than its Gaia G says}, robust line fit."""
    s = [r for r in VETTING["stars"] if r["counts"] > 5 and np.isfinite(r["g"])]
    g, c, m = (np.array([r[k] for r in s], float) for k in ("g", "bp_rp", "counts"))
    c = np.where(np.isfinite(c), c, np.nanmedian(c))
    a = np.stack([np.ones_like(g), c, c**2], 1)
    y = -2.5 * np.log10(m) - g
    keep = np.ones(y.size, bool)
    for _ in range(8):
        k = np.linalg.lstsq(a[keep], y[keep], rcond=None)[0]
        r = y - a @ k
        keep = np.abs(r - np.median(r[keep])) < 3 * 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 0.05
    return {int(q["source_id"]): float(v) for q, v in zip(s, r)}


def catalogue_cov(gaia, i, dt):
    """Gaia position and motion errors at the epochs, correlations ignored [mas^2]."""
    def err(name):
        v = float(gaia[name][i]) if name in gaia else np.nan
        return v if np.isfinite(v) else 0.05
    b = np.zeros((2 * dt.size, 4))
    b[0::2, 0], b[1::2, 1] = err("ra_error"), err("dec_error")
    b[0::2, 2], b[1::2, 3] = err("pmra_error") * dt, err("pmdec_error") * dt
    return b @ b.T


def constant_offset(r, c) -> dict:
    d = np.tile(np.eye(2), (r.size // 2, 1))
    ci = np.linalg.inv(c)
    f = np.linalg.inv(d.T @ ci @ d)
    mu = f @ d.T @ ci @ r
    return dict(offset_mas=np.round(mu, 2).tolist(), sigma_mas=np.round(np.sqrt(np.diag(f)), 2).tolist(),
                q=round(float(mu @ np.linalg.solve(f, mu)) / 2, 2))


def why_not_used(field: str, name: str) -> str:
    """Why the reduction left out a star of this field."""
    if f"{field}/{name}" in VETTING["no_gaia_source"]:
        return f"nearest Gaia source is {VETTING['no_gaia_source'][f'{field}/{name}']:.0f} arcsec away"
    for s in VETTING["stars"]:
        if s["field"] == field and name in s["names"]:
            if s["solution"] != "all_source_astrometry":
                return f"G {s['g']:.1f}, Gaia solution {s['solution']}"
            return f"G {s['g']:.1f}, RUWE {s['ruwe']:.2f}" + ("" if s["ruwe"] > 2.5 else ": passes the rule, so another reason")
    return "not in the vetting record"


def solve_kw(ids, settings) -> dict:
    loose, _ = duplicity.loose_priors(ids, VETTING)
    loose.update({int(s): v for s, v in settings.get("star_priors", {}).items() if int(s) in ids})
    return dict(star_priors={s: v for s, v in loose.items() if s in ids}, target_static=True, thorough=True, max_bad=2,
                star_terms=StarTerms.load(fgs1r_select.STAR_TERMS),
                plate_shape=jointplates.PlateShape.load(fgs1r_select.plate_shape_path()))


def held_out(a) -> dict:
    """Reference ``sid`` solved as the target.  Its own mis-locked exposures, found while it
    was a reference, are left out: the search does not look at the target's position."""
    field, sid, gaia, settings = a
    warnings.simplefilter("ignore")
    try:
        ds = field.ds
        star = (ds.source_id == sid) & (field.role == "ref") & ds.use
        role = field.role.astype("<U16").copy()
        role[np.isin(field.role, ("target", "target_rej"))] = "ignored"
        role[star] = "target"
        ids = np.setdiff1d(np.unique(ds.source_id[ds.use & (field.role == "ref")]), [sid])
        f, j = jointplates.solve_joint_plates(dataclasses.replace(
            field, ds=dataclasses.replace(ds, use=ds.use & ~star), role=role, joint=None), **solve_kw(ids, settings))
        truth = np.stack([ds.xi, ds.eta], 1) + science.frozen_field_terms(ds, field.model, np.ones(len(ds), bool))
        m = j.orbit_index.size
        r, t = np.empty((m, 2)), np.zeros((2 * m, 2 * m))
        for k, o in enumerate(j.orbit_index):
            i = np.flatnonzero((ds.orbit == o) & (f.role == "target"))
            r[k] = (j.xi[k] - truth[i].mean(0)) / MAS
            one = np.zeros(len(ds), bool)
            one[i[0]] = True
            t[2 * k:2 * k + 2, 2 * k:2 * k + 2] = np.linalg.inv(
                science._sky_offset_jacobian(ds, one, field.ra_v1, field.dec_v1, field.roll_v3)[0])
        year = np.array([2000.0 + (ds.time_mjd_utc[ds.orbit == o].mean() - 51544.5) / 365.25 for o in j.orbit_index])
        g = int(np.flatnonzero(gaia["source_id"] == sid)[0])
        c = t @ (j.cov / MAS**2) @ t.T + catalogue_cov(gaia, g, year - catalog_epoch(gaia))
        return dict(source_id=int(sid), n_orbits=int(m), **constant_offset(t @ r.ravel(), c))
    except Exception as exc:  # noqa: BLE001
        return dict(source_id=int(sid), error=f"{type(exc).__name__}: {exc}"[:150])


def left_out(a) -> dict:
    entry, sid = a
    warnings.simplefilter("ignore")
    try:
        red, _ = rf.reduce_entry(entry, extra_drop=[] if sid is None else [sid])
        p = red.product
        return dict(source_id=sid, pi=p.meta["plx_check_mas"], sigma=p.meta["plx_check_sigma"], mislocks=int(red.joint.bad_rows.size),
                    orbits=[str(o) for o in p.orbit_id], dxy=p.dxy_mas.tolist())
    except Exception as exc:  # noqa: BLE001
        return dict(source_id=sid, error=f"{type(exc).__name__}: {exc}"[:150])


def compare(red, row, summary) -> None:
    """The target against its Gaia DR4 solution: parallax, and place over time."""
    s, p = summary, red.product
    if s["parallax_measured"]:
        print(f"parallax {s['pi_mas']:.3f} +/- {s['sigma_mas']:.3f}, Gaia {s['gaia_plx']:.3f} +/- {s['gaia_sig']:.3f}, z {s['z_gaia']:+.2f}"
              + (f"; published FGS {s['pi_pub']} +/- {s['sig_pub']}" if s["pi_pub"] else ""))
    else:
        print("the series cannot measure a parallax")
    m = p.ideal_to_sky.reshape(-1, 2) * np.repeat(p.is_f5nd, 2)[:, None]
    dt = p.jyear_tdb - p.ref_solution["epoch_jyear"]
    c = p.cov_marg + (m * p.wedge_prior_sigma**2) @ m.T + catalogue_cov({k: [v] for k, v in row.items()}, 0, dt)
    o = constant_offset(p.dxy_mas.ravel() - m @ p.wedge_prior_mean, c)
    print(f"offset from the reference solution ({red.info.get('reference_solution', 'Gaia DR4')}) at the FGS epochs: "
          f"{o['offset_mas']} +/- {o['sigma_mas']} mas, q {o['q']}")
    print("epoch      d(RA*)   d(Dec)   +/-            [mas, from the reference solution]")
    e = np.sqrt(np.diag(p.cov_marg)).reshape(-1, 2)
    for t, d, x, i in zip(p.jyear_tdb, p.dxy_mas - (m @ p.wedge_prior_mean).reshape(-1, 2), e, p.orbit_id):
        print(f"{t:.3f} {i} {d[0]:+8.2f} {d[1]:+8.2f}   {x[0]:.2f} {x[1]:.2f}")


def main() -> None:
    slug = sys.argv[1]
    entry = rf.load_targets()[slug]
    settings, names = entry["settings"], entry["targnames"]
    warnings.simplefilter("ignore")
    red, row = rf.reduce_entry(entry)
    if "--compare" in sys.argv:
        return compare(red, row, rf.summarize(entry, red, row))
    f, j, prod, ds = red.field, red.joint, red.product, red.field.ds
    gaia = load_gaia_catalog(rf.gaia_path(entry["field"]))
    vet = {int(s["source_id"]): s for s in VETTING["stars"]}
    faint = brightness_offsets()

    exps = [e for e in rf.census(entry["field"]) if e.filter == "F583W"]
    name_of = {e.median.rootname.lower(): e.targname for e in exps}
    called = collections.defaultdict(set)
    for r in np.flatnonzero(f.role == "ref"):
        called[int(ds.source_id[r])].add(name_of[str(ds.rootname[r]).lower()])
    used = np.array(sorted(set(j.offset_source_id.tolist())))
    bad = collections.Counter(ds.source_id[j.bad_rows].tolist())
    loose = red.info["loose_refs"]

    with ProcessPoolExecutor(2) as pool:
        ho = list(pool.map(held_out, [(f, int(s), gaia, settings) for s in used])) if used.size > 3 else []
        lo = list(pool.map(left_out, [(entry, s) for s in [None, *map(int, used)]]))
    ho = {h["source_id"]: h for h in ho}
    base, lo = lo[0], {x["source_id"]: x for x in lo[1:]}

    refs = []
    for s in used.tolist():
        g = int(np.flatnonzero(gaia["source_id"] == s)[0])
        rows = (ds.source_id == s) & (f.role == "ref")
        k = list(j.offset_source_id).index(s)
        v = vet.get(s, {})
        x = lo[s]
        shift = None
        if "error" not in x:
            common = [o for o in base["orbits"] if o in x["orbits"]]
            d = np.array([np.subtract(x["dxy"][x["orbits"].index(o)], base["dxy"][base["orbits"].index(o)]) for o in common])
            shift = dict(parallax_mas=round(x["pi"] - base["pi"], 2), position_mas=np.round(d.mean(0), 2).tolist(),
                         sigma_after=round(x["sigma"], 2), mislocks=x["mislocks"], orbits_lost=len(base["orbits"]) - len(common))
        refs.append(dict(
            source_id=s, names=sorted(called[s]), g=round(float(gaia["phot_g_mean_mag"][g]), 2), ruwe=round(float(gaia["ruwe"][g]), 2),
            parallax=round(float(gaia["parallax"][g]), 2), solution=str(gaia["astrometry_origin"][g]).strip(),
            n_exposures=int(rows.sum()), n_orbits=int(np.unique(ds.orbit[rows]).size), mislocks=bad.get(s, 0),
            treatment="loose" if str(s) in loose else "wide" if str(s) in red.info.get("wide_refs", "") else "trusted",
            p_double=round(v["p_double"], 2) if v else None, depth=round(v["depth"], 2) if v else None,
            fainter_than_gaia_mag=round(faint[s], 2) if s in faint else None,
            neighbour_arcsec=round(v["neighbour_arcsec"], 2) if v else None,
            offset_mas=np.round(j.offset_mas[k], 2).tolist(),
            held_out={a: b for a, b in ho.get(s, {}).items() if a != "source_id"}, left_out=shift or x))
    year = 2000.0 + (prod.time_mjd_utc - 51544.5) / 365.25
    used_names = {n for s in used.tolist() for n in called[s]}
    not_used = {n: dict(n_exposures=c, why=why_not_used(entry["field"], n)) for n, c in collections.Counter(
        e.targname for e in exps if e.targname not in used_names and e.targname not in names).items()}
    orbits = [dict(orbit=str(o), jyear=round(float(t), 3), roll=round(float(r), 1), after_2009=bool(t > 2009.0592), n_target=int(n),
                   n_ref=int((ds.use & (f.role == "ref") & (ds.orbit_id == o)).sum()),
                   n_ref_stars=int(np.unique(ds.source_id[ds.use & (f.role == "ref") & (ds.orbit_id == o)]).size),
                   f5nd=bool(b)) for o, t, r, n, b in zip(prod.orbit_id, year, prod.roll_v3, prod.n_exp, prod.is_f5nd)]
    summary = rf.summarize(entry, red, row)
    hidden = ("pi_mas", "gaia_plx", "gaia_sig", "z_gaia", "pi_pub", "sig_pub")
    out = dict({k: v for k, v in summary.items() if k not in hidden}, orbits=orbits, references=refs, names_not_used=not_used, settings=settings)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{slug}.json").write_text(json.dumps(out, indent=1) + "\n")

    s = summary
    print(f"{s['name']}  ({', '.join(names)})  Gaia G {s['gaia_g']:.2f} RUWE {s['gaia_ruwe']:.2f} {s['gaia_solution']}")
    print(("parallax error {:.3f} mas; ".format(s["sigma_mas"]) if s["parallax_measured"] else "too few epochs for a parallax; ")
          + f"chi2red {s['chi2red']:.2f}; {s['n_epochs']} epochs, {s['n_roll_families']} roll families; jitter {j.target_jitter_mas:.2f} mas")
    print("widths [mas]: " + ", ".join(f"{k} {v}" for k, v in s["hyper"].items()) + (f"   IMPLAUSIBLE: {s['implausible']}" if s["implausible"] else ""))
    print("rejected orbits:", ", ".join(j.rejected_orbits) or "none", "| notes:", {k: v for k, v in red.info.items() if "sha" not in k and "file" not in k})
    print("star names observed but not used: " + ("; ".join(f"{n} ({v['n_exposures']} exp): {v['why']}" for n, v in not_used.items()) or "none"))
    print("\norbit     year      roll  exp(target) exp(ref) ref stars")
    for o in orbits:
        print(f"{o['orbit']}  {o['jyear']:.3f}  {o['roll']:5.1f}  {o['n_target']:6d} {o['n_ref']:9d} {o['n_ref_stars']:8d}"
              + ("  F5ND" if o["f5nd"] else "") + ("  after 2009" if o["after_2009"] else ""))
    print("\nreference            G    RUWE exp lock treatment P(pair) faint  held out: offset +- sigma [mas] (q)      left out: d(parallax) d(position)")
    for r in refs:
        h, x = r["held_out"], r["left_out"]
        held = (f"({h['offset_mas'][0]:+6.1f},{h['offset_mas'][1]:+6.1f}) +- ({h['sigma_mas'][0]:4.1f},{h['sigma_mas'][1]:4.1f}) q {h['q']:4.1f}"
                if "q" in h else h.get("error", "not tested")[:44])
        left = (f"{x['parallax_mas']:+6.2f}  ({x['position_mas'][0]:+5.1f},{x['position_mas'][1]:+5.1f})  sigma {x['sigma_after']:.2f}"
                if "parallax_mas" in x else x.get("error", "")[:44])
        print(f"{r['names'][0][:18]:<18s} {r['g']:5.2f} {r['ruwe']:5.2f} {r['n_exposures']:4d} {r['mislocks']:3d}  {r['treatment']:<8s} "
              f"{r['p_double'] if r['p_double'] is not None else '  - ':>5} {r['fainter_than_gaia_mag'] if r['fainter_than_gaia_mag'] is not None else '  - ':>6}  {held:<46s} {left}")
    if s["mislocks"]:
        print("\nmis-locks: " + "; ".join(f"{m['exposure']} {m['star']} ({m['displacement_mas'][0]:+.0f}, {m['displacement_mas'][1]:+.0f})" for m in s["mislocks"]))


if __name__ == "__main__":
    main()
