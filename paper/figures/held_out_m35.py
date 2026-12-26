#!/usr/bin/env python
"""Are the errors right for a field the calibration has never seen?  (Not a figure: numbers for the text.)

Five M35 programs are left out of the instrument model and of the plate shape, which are fitted again from
the other fourteen.  The five are then cut into sparse fields like those of the science targets: six random
reference stars and a seventh star solved as the target.  Its mean offset from Gaia DR4 is compared with the
stated error, as in scripts/held_out_stars.py.  Only the color and brightness terms and the widths of the season-level
errors are the released ones; they were measured on the science fields.

    python paper/figures/held_out_m35.py          # five minutes; needs the raw M35 data (data/README.md)

Writes paper/figures/data/held_out_m35.json.
"""

import dataclasses
import json
import tempfile
import warnings

from style import *

import build_fgs1r_model as bm
import held_out_stars as hs
import plate_shape
from astropy.table import Table
from picklefgs import duplicity, fgs1r_select, fitdata, jointplates, science
from picklefgs.crossmatch import load_gaia_catalog
from picklefgs.latcol import StarTerms

HELD = {"before 2009": ("9602", "11018"), "after 2009": ("11871", "12382", "12727")}
N_FIELDS = 100  #: random fields per program
OUT = HERE / "data/held_out_m35.json"


def rebuild(work: Path):
    """Instrument model and plate shape without the held-out programs."""
    left = {p: d for p, d in bm.PROPOSALS.items() if not any(p in h for h in HELD.values())}
    eras = ([], [])
    for p in left:
        ds = bm.prep_proposal(p, work)
        eras[int(bm.jyear(ds, slice(None)) > fgs1r_select.REALIGNMENT_JYEAR)].append(ds)
    e = [bm.solve_era(fitdata.concat_datasets(parts), smooth=k == 0, skip_cv=True) for k, parts in enumerate(eras)]
    join = {k: np.concatenate([x[v] for x in e]) for k, v in dict(
        sse_epoch_jyear="t", sse_offsets_deg="ss", floor_labels="labels", sigma_sys_arcsec="ssys", sigma_star_arcsec="sstar").items()}
    stack = {k: np.stack([x[v] for x in e]) for k, v in dict(
        coeffs="coeffs", sse_gp_hyp="hyp", sse_gp_grid="grid", fit_rms_mas="fit_rms_mas", cv_rms_mas="cv_rms_mas", cv_chi2red="cv_chi2red").items()}
    np.savez_compressed(
        work / "model.npz", sse_mode="gp", rnorm=np.float64(e[0]["rnorm"]), proposals=np.array(sorted(left)), gaia_release="DR4",
        ofad_era_bounds_jyear=np.array([bm.ERA_START_JYEAR, fgs1r_select.REALIGNMENT_JYEAR, bm.ERA_END_JYEAR]),
        sse_era_index=np.repeat([0, 1], [x["t"].size for x in e]), apply_dva="all True", built="held-out test",
        **{f"n_{k}": [x["n"][i] for x in e] for i, k in enumerate(("exposures", "orbits", "stars"))}, **join, **stack)
    model = dataclasses.replace(science.FrozenModel.load(work / "model.npz"), sse_mode="gp", sse_propagate=True)
    load, every = fgs1r_select.load, bm.PROPOSALS
    fgs1r_select.load, bm.PROPOSALS = (lambda **kw: model), left
    orbits = plate_shape.m35_orbits(work)
    fgs1r_select.load, bm.PROPOSALS = load, every
    t, v, s = (np.array([o[k] for o in orbits]) for k in ("jyear", "value", "sigma"))
    late = t > fgs1r_select.REALIGNMENT_JYEAR
    old, new = (jointplates.fit_plate_shape(t[k], v[k], s[k], y) for k, y in ((~late, 2004.0), (late, 2012.0)))
    return model, dataclasses.replace(old, until_jyear=fgs1r_select.REALIGNMENT_JYEAR, later=new)


def summarize(recs):
    """As held_out_stars.summary(); the sampling error comes from drawing the target stars again."""
    q, off, sig, star = (np.array([r[k] for r in recs]) for k in ("q", "offset_mas", "sigma_mas", "source_id"))
    rng, stars = np.random.default_rng(0), np.unique(star)
    draws = [np.sqrt(np.concatenate([q[star == s] for s in rng.choice(stars, stars.size)]).mean()) for _ in range(1000)]
    return dict(n=len(recs), n_stars=int(stars.size), error_scale=float(np.sqrt(q.mean())), error_scale_sampling=float(np.std(draws)),
                beyond_90=float((q > np.log(10.0)).mean()), rms_miss_mas=float(np.sqrt(np.mean(off**2))), expected_mas=float(np.sqrt(np.mean(sig**2))))


def main():
    warnings.simplefilter("ignore")
    with tempfile.TemporaryDirectory() as tmp:
        model, shape = rebuild(Path(tmp))
    widths = jointplates.NoiseWidths.load(fgs1r_select.NOISE_WIDTHS)
    terms, vetting = StarTerms.load(fgs1r_select.STAR_TERMS), json.loads(fgs1r_select.VETTING.read_text())
    gaia, table = load_gaia_catalog(bm.GAIA), Table.read(bm.GAIA)

    def solve(field, star_terms=None, widths=widths):
        loose, _ = duplicity.loose_priors(jointplates._System(field, 3.0).sid, vetting)
        return jointplates.solve_joint_plates(field, max_bad=3, star_priors=loose, plate_shape=shape, target_static=True, widths=widths,
                                              thorough=True, star_terms=terms)

    hs.solve = solve
    recipe = dict(drift=1, ruwe_max=1.4, clip_nsigma=None, star_offset_prior_mas=2.0, drop_thin_orbits=True)
    rng, out = np.random.default_rng(20261225), []
    for era, programs in HELD.items():
        for program in programs:
            exps = [e for e in science.census_field(REPO / bm.PROPOSALS[program], set()) if e.filter == "F583W" and e.median.fgs == 1]
            ds = science.reduce_field(exps, gaia, model, **recipe).ds  # identifies every star once
            star = {str(r): int(s) for r, s, u in zip(ds.rootname, ds.source_id, ds.use) if u}
            orbits = {}
            for r, s in star.items():
                orbits.setdefault(s, set()).add(r[:6].lower())
            most = max(map(len, orbits.values()))
            often = np.array(sorted(s for s, o in orbits.items() if len(o) >= 0.6 * most))
            for _ in range(N_FIELDS):
                pick = rng.choice(often, 7, replace=False)
                sub = [e for e in exps if star.get(str(e.median.rootname)) in pick]
                try:
                    field = science.reduce_field(sub, gaia, model, keep_pairs=True, **recipe)
                    r, c, j, _ = hs.held_out(field, int(pick[0]))
                    row = table[table["source_id"] == pick[0]][0]
                    dt = jointplates._jyear([field.ds.time_mjd_utc[field.ds.orbit == o].mean() for o in j.orbit_index]) - float(row["ref_epoch"])
                    ci = np.linalg.inv(c + hs.gaia_cov({k: float(row[k]) for k in ("ra_error", "dec_error", "pmra_error", "pmdec_error")}, dt, widths.catalogue_mas))
                    d = np.tile(np.eye(2), (dt.size, 1))
                    f = np.linalg.inv(d.T @ ci @ d)
                    mu = f @ d.T @ ci @ r
                    out.append(dict(era=era, program=program, source_id=str(pick[0]), offset_mas=mu.tolist(), sigma_mas=np.sqrt(np.diag(f)).tolist(),
                                    q=float(mu @ np.linalg.solve(f, mu)) / 2, n_orbits=int(dt.size), n_ref=int(j.offset_source_id.size)))
                except np.linalg.LinAlgError:
                    pass  # too few stars left in every orbit
    summary = {era: summarize([r for r in out if r["era"] == era]) for era in HELD}
    print(json.dumps(summary, indent=1))
    OUT.write_text(json.dumps(dict(summary=summary, fields=out), indent=1) + "\n")


if __name__ == "__main__":
    main()
