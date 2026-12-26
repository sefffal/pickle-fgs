"""Which FGS reference stars are unresolved pairs?  The fringe of every one on disk.

For each F583W star of every field under data/raw: the fringe depth in the approach scan
relative to other stars at the same detector position (picklefgs.duplicity), the
probability that it is a pair, the same depth from the two halves of its exposures, and
what Gaia DR4 says (RUWE, solution type, neighbour within 1").  Stars are identified by
Gaia source, so one star observed under two target names counts once.

Background: default dark counts plus the field's sky, from the quietest 5 s before any
acquisition in that field.  Matters below ~50 counts per 25 ms.

Exposures the reduction found mis-locked (validation/results, if present) are left out:
their fringe is displaced by 45-80 mas and would read as shallow.  So the order is
vet, reduce, vet again.

Writes products/reference_vetting.json.  Fringe profiles are cached per exposure in
products/cache/fringe_profiles.pkl; only new exposures are read.

    python scripts/vet_references.py [--jobs N]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from picklefgs import duplicity as du  # noqa: E402
from picklefgs import fgs1r_select, io  # noqa: E402
from picklefgs.walkdown import BACKGROUND_DEFAULTS, walkdown_mask  # noqa: E402
from reduce_field import REGISTRY, census, raw_dir  # noqa: E402

CACHE = REPO / "products/cache/fringe_profiles.pkl"
RESULTS = REPO / "validation/results"
DARK = np.array(BACKGROUND_DEFAULTS[1])
CELL = 40.0  # arcsec: exposures summed when this close on the detector
SKY_WINDOW = 200  # samples (5 s)
SKY_MAX = 5.0  # counts; more than this is never clear of a star
CATALOGUE_EPOCH = 2017.5


def read(a):
    f = io.read_observation(raw_dir(a[0]) / a[1]).astrometer
    if f.fgs_no != 1:
        return None
    lock = f.finelock_dv_mask() & f.valid_mask()
    on = sum(float(np.mean(p[lock])) for p in f.pmt) if lock.any() else np.nan
    first = np.flatnonzero(walkdown_mask(f) & f.valid_mask())
    quiet = np.nan
    if first.size:
        p = np.array([q[: first[0]].astype(float) for q in f.pmt])
        p = p[:, (p < 30000).all(0)]
        n = p.shape[1] // SKY_WINDOW
        if n:
            m = p[:, : n * SKY_WINDOW].reshape(4, n, SKY_WINDOW).mean(2)
            ok = (m > 0.3).all(0) & (m.sum(0) > 13.5)  # zeros: no data
            quiet = float(m.sum(0)[ok].min()) if ok.any() else np.nan
    return du.fringe_profile(f), on, quiet


def exposures(field):
    out = []
    for e in census(field):
        if e.filter == "F583W" and e.median.ra_targ_deg is not None:
            m = e.median
            out.append((field, m.rootname.lower(), e.targname, m.x_arcsec, m.y_arcsec,
                        m.ra_targ_deg, m.dec_targ_deg, m.time.jyear))
    return out


def identify(field, names, known):
    """Gaia row of each star: as identified in the registry (from where FGS measured it),
    otherwise the brightest source near its commanded position."""
    g = Table.read(REPO / f"products/gaia_dr4_{field}.fits")

    def col(k, fill=np.nan):
        return np.ma.filled(np.ma.asarray(g[k], float), fill)

    out = {}
    for name, (ra, dec, jyear) in names.items():
        dt = (jyear - CATALOGUE_EPOCH) / 1000.0
        x = (col("ra") - ra) * 3600.0 * np.cos(np.radians(dec)) + col("pmra", 0.0) * dt
        y = (col("dec") - dec) * 3600.0 + col("pmdec", 0.0) * dt
        h, mag = np.hypot(x, y), col("phot_g_mean_mag", 99.0)
        near = np.flatnonzero(h < max(3.0, h.min() + 1.0))
        i = int(near[np.argmin(mag[near])])
        if name in known:
            i = int(np.flatnonzero(np.asarray(g["source_id"]) == known[name])[0])
            h = np.zeros(h.size)
        sep = np.hypot(x - x[i], y - y[i])
        sep[i] = np.inf
        out[field, name] = dict(
            source_id=int(g["source_id"][i]), match_arcsec=float(h[i]), g=float(mag[i]), bp_rp=float(col("bp_rp")[i]),
            ruwe=float(col("ruwe")[i]), solution=str(g["astrometry_origin"][i]).strip(),
            neighbour_arcsec=float(sep.min()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=6)
    jobs = ap.parse_args().jobs
    fields = sorted(p.name for p in (REPO / "data/raw").iterdir()
                    if (REPO / f"products/gaia_dr4_{p.name}.fits").is_file() and raw_dir(p.name).is_dir())
    got = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    with ProcessPoolExecutor(jobs) as pool:
        exps = [e for v in pool.map(exposures, fields) for e in v]
        new = [e for e in exps if e[1] not in got]
        got.update(zip([e[1] for e in new], pool.map(read, new, chunksize=20)))
        CACHE.write_bytes(pickle.dumps(got))
        exps = [e for e in exps if got[e[1]] is not None and got[e[1]][0] is not None]
        reg = json.loads(REGISTRY.read_text())["fields"]
        known = {f["slug"]: {r["name"] + (f"@{r['programme']}" if r.get("programme") else ""): r["source_id"]
                             for r in f.get("summary", {}).get("references", []) if r["source_id"]} for f in reg}
        # a name may stand for another star in one programme
        exps = [(e[0], e[1], own if (own := f"{e[2]}@{e[1][:4]}") in known.get(e[0], {}) else e[2], *e[3:]) for e in exps]
        names = defaultdict(lambda: defaultdict(list))
        for e in exps:
            names[e[0]][e[2]].append(e[5:8])
        ident = {}
        for d in pool.map(identify, names, [{k: tuple(np.median(v, axis=0)) for k, v in n.items()} for n in names.values()],
                          [known.get(f, {}) for f in names]):
            ident.update(d)
    lost = {k: v["match_arcsec"] for k, v in ident.items() if v["match_arcsec"] > 5.0}
    ident = {k: v for k, v in ident.items() if k not in lost}
    locked = {m["exposure"].lower() for p in RESULTS.glob("*.json")
              for m in json.loads(p.read_text()).get("mislocks", []) if np.abs(m["displacement_mas"]).max() < 100.0}
    exps = [e for e in exps if e[1] not in locked and (e[0], e[2]) in ident]
    print(f"{len(fields)} fields, {len(exps)} exposures; left out: {len(locked)} mis-locked exposures, "
          f"{len(lost)} star names without a Gaia source within 5\"")

    quiet = defaultdict(list)
    for e in exps:
        quiet[e[0]].append(got[e[1]][2])
    sky = {f: float(np.clip(np.nanmin(v) - DARK.sum(), 0.0, SKY_MAX)) if np.isfinite(v).any() else 0.0
           for f, v in quiet.items()}
    sid = [ident[e[0], e[2]]["source_id"] for e in exps]
    late_era = [e[7] > fgs1r_select.REALIGNMENT_JYEAR for e in exps]
    rows = defaultdict(list)
    for i, s in enumerate(sid):
        rows[s].append(i)
    second_half = {}
    for v in rows.values():
        for a, i in enumerate(sorted(v, key=lambda i: exps[i][7])):
            second_half[i] = a >= len(v) / 2

    def cells(keep):
        c = defaultdict(list)
        for i, e in enumerate(exps):
            if keep(i):
                c[sid[i], e[0], round(e[3] / CELL), round(e[4] / CELL)].append(i)
        return ([sum(got[exps[i][1]][0] for i in v) for v in c.values()],
                [np.mean([exps[i][3:5] for i in v], axis=0) for v in c.values()],
                [k[0] for k in c], [DARK + sky[k[1]] / 4.0 for k in c])

    def depths(keep, refs):
        """Per era, then combined with inverse-variance weights."""
        num, den = defaultdict(float), defaultdict(float)
        for era in (False, True):
            c = cells(lambda i, era=era: keep(i) and late_era[i] == era)
            if not c[0]:
                continue
            d, ref = du.relative_depths(*c, against=refs.get(era))
            refs.setdefault(era, ref)
            for s, (v, e) in d.items():
                num[s] += v / e**2
                den[s] += 1.0 / e**2
        return {s: (num[s] / den[s], den[s] ** -0.5) for s in den}

    refs = {}
    full = depths(lambda i: True, refs)
    first, second = (depths(lambda i, h=h: second_half[i] == h, refs) for h in (False, True))
    ids = [s for s in full if len(rows[s]) >= 2]
    prob, pop = du.double_probability(*np.array([full[s] for s in ids]).T)
    nan, out = (np.nan, np.nan), []
    for s, p in sorted(zip(ids, prob), key=lambda z: full[z[0]][0]):
        e = [exps[i] for i in rows[s]]
        g = ident[e[0][0], e[0][2]]
        out.append(dict(
            field=e[0][0], names=sorted({x[2] for x in e}), **g, n_exposures=len(e),
            counts=float(np.nanmean([got[x[1]][1] for x in e]) - DARK.sum() - sky[e[0][0]]),
            depth=full[s][0], depth_sigma=full[s][1], p_double=float(p),
            depth_early=first.get(s, nan)[0], depth_late=second.get(s, nan)[0],
            gaia_trouble=bool(not g["ruwe"] <= 1.4 or g["neighbour_arcsec"] < 1.0)))
    unmeasured = sorted({s for s in rows} - set(ids))
    fgs1r_select.VETTING.write_text(json.dumps(dict(
        population=pop, sky_counts=sky, stars=out,
        too_few_exposures=[dict(ident[exps[rows[s][0]][0], exps[rows[s][0]][2]], field=exps[rows[s][0]][0]) for s in unmeasured],
        no_gaia_source={"/".join(k): v for k, v in lost.items()}), indent=1) + "\n")
    print(f"{len(out)} stars with 2+ exposures, {len(unmeasured)} that could not be measured; population {pop}")
    for lo, hi in ((0.9, 1.01), (0.5, 0.9), (0.1, 0.5), (0.0, 0.1)):
        k = [r for r in out if lo <= r["p_double"] < hi]
        print(f"  P(double) {lo:.1f}-{min(hi, 1):.1f}: {len(k):3d} stars, Gaia trouble in {sum(r['gaia_trouble'] for r in k)}")


if __name__ == "__main__":
    main()
