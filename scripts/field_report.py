#!/usr/bin/env python
"""Everything needed to judge one reduced field.

    python scripts/field_report.py ru_peg             # without the target's result
    python scripts/field_report.py ru_peg --compare   # only the target against Gaia DR4

Decisions about a field are taken from the first and written down before the second is
run (fields/README.md).  Prints, and writes to validation/reports/<star>.json:

orbits      date, roll, side of the 2009 realignment, exposures and references used
references  each star's Gaia quality, treatment, brightness check, and what became of its exposures
held out    each reference solved as if it were the target: its offset from its Gaia place,
            the chi2 of its epochs about that offset, and its drift
left out    how far the target moves when each reference is removed

Brightness check: log counts against Gaia G over all vetted stars.  A star more than
0.5 mag off is probably not the star the exposure looked at.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import reduce_field as rf  # noqa: E402
from picklefgs import duplicity, fgs1r_select, jointplates, science, standard  # noqa: E402
from picklefgs.crossmatch import catalog_epoch, load_gaia_catalog  # noqa: E402
from picklefgs.latcol import StarTerms  # noqa: E402

VETTING = json.loads(fgs1r_select.VETTING.read_text())
NOISE = jointplates.NoiseWidths.load(fgs1r_select.NOISE_WIDTHS)
OUT = REPO / "validation/reports"
MAS = science.MAS
WIDE_TARGET_MAS = 5.0  #: a fitted target noise above this usually means a bad exposure of the target
UNKNOWN_ERROR_MAS = 0.05  #: per year for motions; where Gaia states none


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


def catalogue_cov(errors: dict, dt: np.ndarray) -> np.ndarray:
    """Gaia position and motion errors at the epochs, correlations ignored [mas^2]."""
    e = {k: float(errors[k]) if np.isfinite(errors[k]) else UNKNOWN_ERROR_MAS
         for k in ("ra_error", "dec_error", "pmra_error", "pmdec_error")}
    b = np.zeros((2 * dt.size, 4))
    b[0::2, 0], b[1::2, 1] = e["ra_error"], e["dec_error"]
    b[0::2, 2], b[1::2, 3] = e["pmra_error"] * dt, e["pmdec_error"] * dt
    return b @ b.T


def weighted(design, r, c):
    """GLS solution, its covariance and chi2."""
    ci = np.linalg.inv(c)
    f = np.linalg.inv(design.T @ ci @ design)
    x = f @ design.T @ ci @ r
    e = r - design @ x
    return x, f, float(e @ ci @ e)


def constant_offset(r, c) -> dict:
    mu, f, chi2 = weighted(np.tile(np.eye(2), (r.size // 2, 1)), r, c)
    return dict(offset_mas=np.round(mu, 2).tolist(), sigma_mas=np.round(np.sqrt(np.diag(f)), 2).tolist(),
                q=round(float(mu @ np.linalg.solve(f, mu)) / 2, 2), chi2=round(chi2, 1), dof=r.size - 2)


def drift(r, c, year) -> dict:
    """Linear motion relative to Gaia [mas/yr]; needs a year of baseline."""
    if np.ptp(year) < 1.0:
        return {}
    one = np.tile(np.eye(2), (year.size, 1))
    x, f, _ = weighted(np.concatenate([one, one * np.repeat(year - year.mean(), 2)[:, None]], 1), r, c)
    return dict(drift_mas_yr=np.round(x[2:], 2).tolist(), drift_sigma=np.round(np.sqrt(np.diag(f))[2:], 2).tolist())


def solve_kw(ids, settings) -> dict:
    loose, _ = duplicity.loose_priors(ids, VETTING)
    loose.update({int(s): v for k in ("admit_refs", "star_priors") for s, v in settings.get(k, {}).items()})
    return dict(star_priors={s: v for s, v in loose.items() if s in ids}, target_static=True, thorough=True, max_bad=2,
                star_terms=StarTerms.load(fgs1r_select.STAR_TERMS),
                plate_shape=jointplates.PlateShape.load(fgs1r_select.plate_shape_path()),
                widths=NOISE)


def reason(exc: Exception) -> str:
    """Why a test without one star failed: mostly because nothing can be solved without it."""
    if any(k in str(exc) for k in ("broadcast", "Singular matrix", "rank-deficient", "no target exposure", "enough reference")):
        return "too few stars without it"
    return f"{type(exc).__name__}: {exc}"[:150]


def held_out(a) -> dict:
    """Reference ``sid`` solved as the target.  Its own mis-locked exposures, found while it
    was a reference, are left out: the search does not look at the target's position."""
    field, sid, errors, epoch, settings = a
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
        r = t @ r.ravel()
        own = NOISE.catalogue_mas**2 * np.kron(np.ones((year.size, year.size)), np.eye(2))  # its offset from Gaia
        c = t @ (j.cov / MAS**2) @ t.T + catalogue_cov(errors, year - epoch) + own
        wide = float(ds.wide_prior_mas[star][0])
        if np.isfinite(wide):  # a Gaia binary: its place is known to this only
            c = c + wide**2 * np.tile(np.eye(2), (m, m))
        return dict(source_id=int(sid), n_orbits=int(m), **constant_offset(r, c), **drift(r, c, year))
    except Exception as exc:  # noqa: BLE001
        return dict(source_id=int(sid), error=reason(exc))


def left_out(a) -> dict:
    """The field without reference ``sid`` (None: nothing removed)."""
    entry, sid = a
    warnings.simplefilter("ignore")
    try:
        entry = copy.deepcopy(entry)
        for k in ("star_priors", "admit_refs"):  # a prior for a star that is gone is an error
            entry["settings"].get(k, {}).pop(str(sid), None)
        already = {int(s) for s in entry["settings"].get("drop_refs", ())}
        red, _ = rf.reduce_entry(entry, extra_drop=[] if sid is None or sid in already else [sid])
        p, ds = red.product, red.field.ds
        stars = [int(np.unique(ds.source_id[ds.use & (red.field.role == "ref") & (ds.orbit == o)]).size)
                 for o in red.joint.orbit_index]
        return dict(source_id=sid, pi=p.meta["plx_check_mas"], sigma=p.meta["plx_check_sigma"],
                    mislocks=int(red.joint.bad_rows.size), orbits=[str(o) for o in p.orbit_id], stars=stars,
                    dxy=p.dxy_mas, cov=p.cov_marg)
    except Exception as exc:  # noqa: BLE001
        return dict(source_id=sid, error=reason(exc))


def shift_without(base: dict, x: dict) -> dict:
    """What removing a star does to the target, over the orbits that still have two stars:
    with one, the field may turn freely and its position means nothing."""
    if "error" in x or "error" in base:
        return dict(error=x.get("error") or base["error"])
    kept = [k for k, (o, n) in enumerate(zip(x["orbits"], x["stars"])) if n >= 2 and o in base["orbits"]]
    out = dict(parallax_mas=round(x["pi"] - base["pi"], 2), sigma_after=round(x["sigma"], 2), mislocks=x["mislocks"],
               orbits_lost=len(base["orbits"]) - len(kept))
    if kept:
        d = np.concatenate([x["dxy"][k] - base["dxy"][base["orbits"].index(x["orbits"][k])] for k in kept])
        i = np.ravel([(2 * k, 2 * k + 1) for k in kept])
        mu, _, _ = weighted(np.tile(np.eye(2), (len(kept), 1)), d, x["cov"][np.ix_(i, i)])
        out["position_mas"] = np.round(mu, 2).tolist()
    return out


def fate_of_exposures(entry: dict, red, exps: list, names: set) -> dict:
    """{TARGNAME: Counter} of what became of each F583W exposure of the reference stars."""
    f, ds = red.field, red.field.ds
    row = {str(r).lower(): i for i, r in enumerate(ds.rootname)}
    bad = {str(ds.rootname[i]).lower() for i in red.joint.bad_rows}
    rejected = set(red.joint.rejected_orbits)
    skip = tuple(p.lower() for p in entry["settings"].get("drop_exposures", ()))
    thin = tuple(o.lower() for o in f.thin_orbits)
    out = collections.defaultdict(collections.Counter)
    for e in exps:
        if e.targname in names:
            continue
        r = e.median.rootname.lower()
        i = row.get(r)
        if skip and r.startswith(skip):
            what = "dropped by hand"
        elif i is None:
            what = "orbit too thin" if thin and r.startswith(thin) else "star not used"
        elif r in bad:
            what = "mis-lock"
        elif max(ds.sigma_x[i], ds.sigma_y[i]) > standard.SIGMA_GATE_ARCSEC:
            what = "no lock"
        elif str(ds.orbit_id[i]) in rejected:
            what = "orbit rejected"
        elif not ds.use[i]:
            what = "refused"  # measured somewhere else than the star's predicted place
        else:
            what = "used"
        out[e.targname][what] += 1
    return out


def why_not_used(entry: dict, name: str, known: dict, filters: set, gaia: dict) -> str:
    """Why the reduction left out a star of this field."""
    if name in entry["other_targnames"]:
        return "a science target of the same field"
    if filters == {"F5ND"}:
        return "observed only through F5ND"
    rows = known.get(name, [])
    ids = [r["source_id"] for r in rows if r["source_id"]]
    if {int(s) for s in entry["settings"].get("drop_refs", ())} & set(ids):
        return "dropped by a setting"
    if not ids:
        return rows[0].get("problem", "not identified") if rows else "not in the registry"
    i = np.flatnonzero(gaia["source_id"] == ids[0])
    if not i.size:
        return "its Gaia source is not in the field catalogue"
    i = int(i[0])
    kind, ruwe = str(gaia["astrometry_origin"][i]).strip(), float(gaia["ruwe"][i])
    star = f"G {gaia['phot_g_mean_mag'][i]:.1f}"
    if kind != "all_source_astrometry":
        return f"{star}, Gaia solution {kind}" + ("" if np.isfinite(gaia["parallax"][i]) else " without parallax and motion")
    if not ruwe <= standard.RUWE_MAX:
        return f"{star}, RUWE {ruwe:.2f}"
    return f"{star}, no usable exposure in an orbit that could be solved"


def compare(red, row, summary) -> None:
    """The target against its Gaia DR4 solution: parallax, and place over time."""
    s, p = summary, red.product
    if s["parallax_measured"]:
        print(f"parallax {s['pi_mas']:.3f} +/- {s['sigma_mas']:.3f}, Gaia {s['gaia_plx']:.3f} +/- {s['gaia_sig']:.3f}, "
              f"z {(s['pi_mas'] - s['gaia_plx']) / np.hypot(s['sigma_mas'], s['gaia_sig']):+.2f}"
              + (f"; published FGS {s['pi_pub']} +/- {s['sig_pub']}" if s["pi_pub"] else ""))
    else:
        print("the series does not measure a parallax by itself")
    m = p.ideal_to_sky.reshape(-1, 2) * np.repeat(p.is_f5nd, 2)[:, None]
    dt = p.jyear_tdb - p.ref_solution["epoch_jyear"]
    c = p.cov_marg + (m * p.wedge_prior_sigma**2) @ m.T + catalogue_cov(row, dt)
    o = constant_offset(p.dxy_mas.ravel() - m @ p.wedge_prior_mean, c)
    print(f"offset from the reference solution ({red.info.get('reference_solution', 'Gaia DR4')}) at the FGS epochs: "
          f"{o['offset_mas']} +/- {o['sigma_mas']} mas, q {o['q']}"
          + ("" if np.isfinite(row["pmra_error"]) else "  (Gaia states no errors for this star)"))
    print("epoch      d(RA*)   d(Dec)   +/-            [mas, from the reference solution]")
    e = np.sqrt(np.diag(p.cov_marg)).reshape(-1, 2)
    for t, d, x, i in zip(p.jyear_tdb, p.dxy_mas - (m @ p.wedge_prior_mean).reshape(-1, 2), e, p.orbit_id):
        print(f"{t:.3f} {i} {d[0]:+8.2f} {d[1]:+8.2f}   {x[0]:.2f} {x[1]:.2f}")


def plain(v):
    """JSON has no NaN."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    return v.item() if isinstance(v, np.generic) else v


def treatment(s: int, info: dict, settings: dict) -> str:
    for k, what in (("admit_refs", "admitted"), ("star_priors", "set")):
        if (v := settings.get(k, {}).get(str(s))) is not None:
            return f"{what} {v if np.isscalar(v) else '*'}"
    for k, what in (("loose_refs", "loose"), ("wide_refs", "wide"), ("accelerating_refs", "wide")):
        if str(s) in info.get(k, ""):
            return what
    return "trusted"


def main() -> None:
    slug = sys.argv[1]
    entry = rf.load_targets()[slug]
    settings, names = entry["settings"], set(entry["targnames"])
    warnings.simplefilter("ignore")
    red, row = rf.reduce_entry(entry)
    if "--compare" in sys.argv:
        return compare(red, row, rf.summarize(entry, red, row))
    f, j, prod, ds = red.field, red.joint, red.product, red.field.ds
    gaia = load_gaia_catalog(rf.gaia_path(entry["field"]))
    vet = {int(s["source_id"]): s for s in VETTING["stars"]}
    faint = brightness_offsets()
    registry = json.loads(rf.REGISTRY.read_text())
    known = collections.defaultdict(list)
    for r in next(x for x in registry["fields"] if x["slug"] == entry["field"])["summary"]["references"]:
        known[r["name"]].append(r)

    every = rf.census(entry["field"])
    exps = [e for e in every if e.filter == "F583W"]
    name_of = {e.median.rootname.lower(): e.targname for e in exps}
    called = collections.defaultdict(set)
    for r in np.flatnonzero(f.role == "ref"):
        called[int(ds.source_id[r])].add(name_of[str(ds.rootname[r]).lower()])
    fate = fate_of_exposures(entry, red, exps, names)
    active = ds.use & (f.role == "ref")
    used = np.unique(ds.source_id[active])
    used = np.array([s for s in used if s in set(j.offset_source_id.tolist())])

    def errors(s):
        i = int(np.flatnonzero(gaia["source_id"] == s)[0])
        return {k: float(gaia[k][i]) for k in ("ra_error", "dec_error", "pmra_error", "pmdec_error")}

    for attempt in range(3):  # Apple's BLAS now and then kills a worker; no result is affected
        try:
            with ProcessPoolExecutor(2) as pool:
                ho = list(pool.map(held_out, [(f, int(s), errors(s), catalog_epoch(gaia), settings) for s in used])) if used.size > 2 else []
                lo = list(pool.map(left_out, [(entry, s) for s in [None, *map(int, used)]]))
            break
        except BrokenProcessPool:
            if attempt == 2:
                raise
    ho = {h["source_id"]: h for h in ho}
    base, lo = lo[0], {x["source_id"]: x for x in lo[1:]}

    refs = []
    for s in used.tolist():
        g = int(np.flatnonzero(gaia["source_id"] == s)[0])
        rows = (ds.source_id == s) & active
        k = list(j.offset_source_id).index(s)
        v = vet.get(s, {})
        what = sum((fate[n] for n in called[s]), collections.Counter())
        refs.append(dict(
            source_id=s, names=sorted(called[s]), g=round(float(gaia["phot_g_mean_mag"][g]), 2),
            bp_rp=round(float(gaia["bp_rp"][g]), 2), ruwe=round(float(gaia["ruwe"][g]), 2),
            parallax=round(float(gaia["parallax"][g]), 2), solution=str(gaia["astrometry_origin"][g]).strip(),
            n_used=int(rows.sum()), n_orbits=int(np.unique(ds.orbit[rows]).size),
            not_used={a: b for a, b in what.items() if a != "used"}, treatment=treatment(s, red.info, settings),
            p_double=round(v["p_double"], 2) if v else None, depth=round(v["depth"], 2) if v else None,
            fainter_than_gaia_mag=round(faint[s], 2) if s in faint else None,
            neighbour_arcsec=round(v["neighbour_arcsec"], 2) if v else None,
            offset_mas=np.round(j.offset_mas[k], 2).tolist(),
            held_out={a: b for a, b in ho.get(s, {}).items() if a != "source_id"}, left_out=shift_without(base, lo[s])))
    used_names = {n for s in used.tolist() for n in called[s]}
    filters = collections.defaultdict(set)
    for e in every:
        filters[e.targname].add(e.filter)
    count = collections.Counter(e.targname for e in every)
    not_used = {n: dict(n_exposures=count[n], why=why_not_used(entry, n, known, filters[n], gaia))
                for n in sorted(count) if n not in used_names | names}
    year = 2000.0 + (prod.time_mjd_utc - 51544.5) / 365.25
    orbits = [dict(orbit=str(o), jyear=round(float(t), 3), roll=round(float(r), 1), after_2009=bool(t > fgs1r_select.REALIGNMENT_JYEAR),
                   n_target=int(n), n_ref=int((active & (ds.orbit_id == o)).sum()),
                   n_ref_stars=int(np.unique(ds.source_id[active & (ds.orbit_id == o)]).size),
                   f5nd=bool(b)) for o, t, r, n, b in zip(prod.orbit_id, year, prod.roll_v3, prod.n_exp, prod.is_f5nd)]
    split = rf.split_orbits(red, ("target", "target_rej"))
    summary = rf.summarize(entry, red, row)
    hidden = ("pi_mas", "gaia_plx", "gaia_sig", "z_gaia", "pi_pub", "sig_pub")
    out = dict({k: v for k, v in summary.items() if k not in hidden}, orbits=orbits, references=refs, names_not_used=not_used,
               target_exposures_apart=split, settings=settings)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{slug}.json").write_text(json.dumps(plain(out), indent=1, allow_nan=False) + "\n")

    s = summary
    print(f"{s['name']}  ({', '.join(sorted(names))})  Gaia G {s['gaia_g']:.2f} RUWE {s['gaia_ruwe']:.2f} {s['gaia_solution']}"
          + (f"; companion: {entry['companion_reason']}" if entry.get("companion") else ""))
    print((f"parallax error {s['sigma_mas']:.3f} mas; " if s["parallax_measured"] else "the series does not measure a parallax by itself; ")
          + f"chi2red {s['chi2red']:.2f}; {s['n_epochs']} epochs, {s['n_roll_families']} roll families; jitter {j.target_jitter_mas:.2f} mas")
    h = s["hyper"]
    print(f"target noise per exposure [mas]: x {h['tgt_x']:.1f}, y {h['tgt_y']:.1f}"
          + ("   WARNING: look for a bad target exposure" if max(h["tgt_x"], h["tgt_y"]) > WIDE_TARGET_MAS else ""))
    print("other widths [mas]: " + ", ".join(f"{k} {v}" for k, v in h.items() if not k.startswith("tgt"))
          + (f"   IMPLAUSIBLE: {s['implausible']}" if s["implausible"] else ""))
    if split:
        print("WARNING: target exposures far apart within an orbit: " + "; ".join(split))
    print("rejected orbits:", ", ".join(j.rejected_orbits) or "none", "| notes:", {k: v for k, v in red.info.items() if "sha" not in k and "file" not in k})
    print("star names observed but not used: " + ("; ".join(f"{n} ({v['n_exposures']} exp): {v['why']}" for n, v in not_used.items()) or "none"))
    print("\norbit      year      roll  exp(target) exp(ref) ref stars")
    for o in orbits:
        print(f"{o['orbit']:<8s} {o['jyear']:.3f}  {o['roll']:5.1f}  {o['n_target']:6d} {o['n_ref']:9d} {o['n_ref_stars']:8d}"
              + ("  F5ND" if o["f5nd"] else "") + ("  after 2009" if o["after_2009"] else ""))
    print("\nreference            G   colour RUWE used treatment P(pair) faint  held out: offset +- sigma [mas] (q)      chi2/dof   drift +- sigma [mas/yr]"
          "             left out: d(parallax) d(position)")
    for r in refs:
        h, x = r["held_out"], r["left_out"]
        held = (f"({h['offset_mas'][0]:+6.1f},{h['offset_mas'][1]:+6.1f}) +- ({h['sigma_mas'][0]:4.1f},{h['sigma_mas'][1]:4.1f}) q {h['q']:4.1f}  "
                f"{h['chi2']:4.0f}/{h['dof']:<3d}" if "q" in h else h.get("error", "not tested")[:44])
        move = (f"({h['drift_mas_yr'][0]:+5.1f},{h['drift_mas_yr'][1]:+5.1f}) +- ({h['drift_sigma'][0]:3.1f},{h['drift_sigma'][1]:3.1f})"
                if "drift_mas_yr" in h else "")
        left = x.get("error", "")[:60]
        if "parallax_mas" in x:
            left = (f"{x['parallax_mas']:+6.2f}  " + (f"({x['position_mas'][0]:+5.1f},{x['position_mas'][1]:+5.1f})" if "position_mas" in x
                                                    else "no orbit left with two stars") + f"  sigma {x['sigma_after']:.2f}"
                    + (f", {x['orbits_lost']} orbits lost" if x["orbits_lost"] else ""))
        p, b = (f"{v:.2f}" if v is not None else "-" for v in (r["p_double"], r["fainter_than_gaia_mag"]))
        print(f"{r['names'][0][:18]:<18s} {r['g']:5.2f} {r['bp_rp']:5.2f} {r['ruwe']:5.2f} {r['n_used']:4d} {r['treatment']:<9s} {p:>6} {b:>6}  "
              f"{held:<56s} {move:<31s} {left}")
    if any(r["not_used"] for r in refs):
        print("\nexposures of these stars not used: " + "; ".join(
            f"{r['names'][0]} {', '.join(f'{n} {w}' for w, n in r['not_used'].items())}" for r in refs if r["not_used"]))
    if s["mislocks"]:
        print("\nmis-locks: " + "; ".join(f"{m['exposure']} {m['star']} ({m['displacement_mas'][0]:+.0f}, {m['displacement_mas'][1]:+.0f})" for m in s["mislocks"]))


if __name__ == "__main__":
    main()
