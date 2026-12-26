#!/usr/bin/env python
"""How large the errors of FGS1r are from field to field (spec/06 §5.2).

The joint solve describes every error by a width: the noise of an exposure, how far a star is displaced
throughout an orbit, a season or a roll family, how much the field's scale and shear change, and how far a
reference star is from its Gaia place.  One field measures most of these poorly.  This script
measures them on all fields together:

widths          a log-normal distribution over fields for each: its median and scatter.  The
                reduction uses it as the prior of a field's own width, separately for fields observed
                before and after the realignment of January 2009
catalogue_mas   the offset of a reference star from its Gaia place, one width for all fields

Only reference stars enter.  Science targets are left out: their parallaxes remain an independent test, and
no orbit can be taken for an error.  Probable pairs and Gaia binaries keep their loose positions.

Method: the widths of each field are sampled under the current distributions, which are then
set to the mean and scatter of the samples, until they no longer change (Monte Carlo expectation maximization).
The catalogue width maximizes the evidence of all fields, in which the widths are integrated out by Laplace's method.

Writes products/fgs1r_noise_widths.json, and reads it for the first guess of the mis-locked exposures.

    python scripts/noise_widths.py [--jobs N]      # about 25 minutes on 10 cores
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import held_out_stars as hs  # noqa: E402
import reduce_field as rf  # noqa: E402
from picklefgs import duplicity, fgs1r_select, science, standard  # noqa: E402
from picklefgs import jointplates as jp  # noqa: E402
from picklefgs.crossmatch import load_gaia_catalog  # noqa: E402
from picklefgs.latcol import StarTerms  # noqa: E402

KEYS = [k for k in (*jp.HYPER, *jp.SEASON_HYPER) if not k.startswith("tgt")]  #: a target's exposures have their own noise
CATALOGUE = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.4, 2.0])  #: widths tried [mas]
MIN_SD = 0.25  #: the scatter from field to field is not taken to be smaller than this, in ln
MIN_EXPOSURES = 12
LOW, HIGH = -4.5, 4.0  #: range of ln(width)
_FIELDS: list = []  # in each worker


def prepare(slug: str) -> list[dict]:
    """The linear systems of a field, one per side of the 2009 realignment, mis-locks removed."""
    warnings.simplefilter("ignore")
    gaia, out = load_gaia_catalog(rf.gaia_path(slug)), []
    known = next(t["identities"] for t in rf.load_targets().values() if t["field"] == slug)
    vetting, shape = json.loads(fgs1r_select.VETTING.read_text()), jp.PlateShape.load(fgs1r_select.plate_shape_path())
    widths = jp.NoiseWidths.load(fgs1r_select.NOISE_WIDTHS)
    for era, exps in hs.fields_of(slug):
        if len(exps) < MIN_EXPOSURES:
            continue
        try:
            f = science.reduce_field(exps, gaia, fgs1r_select.load(), drift=1, ruwe_max=standard.RUWE_MAX, clip_nsigma=None,
                                     star_offset_prior_mas=standard.OFFSET_PRIOR_MAS, keep_pairs=True, drop_thin_orbits=True,
                                     identities=known)
            joint = hs.solve(f)[1]
        except (ValueError, RuntimeError, np.linalg.LinAlgError, IndexError):
            continue
        sy = jp._System(f, 3.0, None, shape, StarTerms.load(fgs1r_select.STAR_TERMS), widths)
        loose = duplicity.loose_priors(sy.sid, vetting)[0]
        loose.update({int(s): float(w) for s, w in zip(f.ds.source_id, f.ds.wide_prior_mas)
                      if np.isfinite(w) and s in sy.sid and int(s) not in loose})
        prior = sy.star_priors(-1.0, loose)  # negative: the catalogue width goes here
        good = ~np.isin(sy.rows, joint.bad_rows) & ~np.isin(f.ds.orbit_id[sy.rows], joint.rejected_orbits)
        start = [np.log(np.clip(joint.hyper.get(k, jp.SEASON_HYPER.get(k)), 0.05, 20.0)) for k in KEYS]
        out.append(dict(field=slug, era=era, sy=sy, prior=prior, good=good, start=start))
    return out


def lnl(d: dict, x: np.ndarray, catalogue: float) -> float:
    h = {"tgt_x": 1.0, "tgt_y": 1.0, **dict(zip(KEYS, np.exp(x)))}
    return d["sy"].loglike(h, np.where(d["prior"] < 0, catalogue, d["prior"]), d["good"])


def laplace(args) -> tuple:
    """(best ln widths, their variances, ln evidence) of one field under given distributions."""
    i, mean, sd, catalogue, x0 = args
    d, n, e = _FIELDS[i], len(KEYS), 0.15

    def cost(x):
        return -lnl(d, x, catalogue) + 0.5 * np.sum(((x - mean) / sd) ** 2)

    r = minimize(cost, x0, method="L-BFGS-B", bounds=[(LOW, HIGH)] * n, options=dict(maxiter=40, ftol=1e-7))
    step, h = e * np.eye(n), np.empty((n, n))
    up, down = ([cost(r.x + s * v) for v in step] for s in (1, -1))
    for a in range(n):
        h[a, a] = (up[a] + down[a] - 2 * r.fun) / e**2
        for b in range(a):
            h[a, b] = h[b, a] = (cost(r.x + step[a] + step[b]) - up[a] - up[b] + r.fun) / e**2
    w, v = np.linalg.eigh(h)
    w = np.maximum(w, 0.5 / np.max(sd) ** 2)
    return r.x, np.diag((v / w) @ v.T), -r.fun - np.log(sd).sum() - 0.5 * np.log(w).sum()


def sample(args) -> tuple:
    """Metropolis steps for one field: (last ln widths, proposal covariance, mean, variance of the samples)."""
    i, mean, sd, catalogue, x, cov, n, seed = args
    d, rng, m = _FIELDS[i], np.random.default_rng([seed, i]), len(KEYS)

    def lnp(x):
        return lnl(d, x, catalogue) - 0.5 * np.sum(((x - mean) / sd) ** 2) if (np.abs(x) < 12).all() else -np.inf

    chol, p, out = np.linalg.cholesky(cov + 1e-6 * np.eye(m)) * 2.38 / np.sqrt(m), lnp(x), np.empty((n, m))
    for k, (z, u) in enumerate(zip(rng.standard_normal((n, m)), np.log(rng.random(n)))):
        new = x + chol @ z
        q = lnp(new)
        if q - p > u:
            x, p = new, q
        out[k] = x
    return x, 0.5 * cov + 0.5 * np.cov(out.T), out.mean(0), out.var(0)


def distribution(mean: np.ndarray, var: np.ndarray) -> tuple:
    m = mean.mean(0)
    return m, np.sqrt(np.maximum(((mean - m) ** 2 + var).mean(0), MIN_SD**2))


def evidence(pool, some: list, catalogue: float, dist: tuple, x: dict, rounds: int) -> tuple:
    """(ln evidence, distributions, best widths), the distributions refitted ``rounds`` times."""
    for _ in range(rounds):
        got = pool.map(laplace, [(i, *dist, catalogue, x[i]) for i in some])
        x, total = {i: g[0] for i, g in zip(some, got)}, sum(g[2] for g in got)
        dist = distribution(np.array([g[0] for g in got]), np.array([g[1] for g in got]))
    return total, dist, x


def population(pool, some: list, catalogue: float, dist: tuple, x: dict, rounds: int = 16, steps: int = 1500) -> tuple:
    """The distributions, and the mean ln widths of every field, from samples; average of the last half of the rounds."""
    cov, last = {i: np.diag(np.minimum(dist[1], 0.5) ** 2) for i in some}, []
    for r in range(rounds):
        got = pool.map(sample, [(i, *dist, catalogue, x[i], cov[i], steps, r) for i in some])
        x, cov = {i: g[0] for i, g in zip(some, got)}, {i: g[1] for i, g in zip(some, got)}
        dist = distribution(np.array([g[2] for g in got]), np.array([g[3] for g in got]))
        last.append((*dist, [g[2] for g in got]))
    return tuple(np.mean([v[k] for v in last[rounds // 2:]], 0) for k in range(3))


def _load(path):
    global _FIELDS
    with open(path, "rb") as fh:
        _FIELDS = pickle.load(fh)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=6)
    jobs = ap.parse_args().jobs
    slugs = sorted({t["field"] for t in rf.load_targets().values() if rf.raw_dir(t["field"]).is_dir() and rf.gaia_path(t["field"]).is_file()})
    with tempfile.TemporaryDirectory() as tmp:
        with rf.Workers(jobs) as pool:
            fields = [d for v in pool.map(prepare, slugs) for d in v]
        fields.sort(key=lambda d: -d["sy"].n * d["sy"].ng)  # the slow ones first
        path = Path(tmp) / "fields.pkl"
        path.write_bytes(pickle.dumps(fields))
        x, some = {i: np.array(d["start"]) for i, d in enumerate(fields)}, list(range(len(fields)))
        dist = np.mean(list(x.values()), 0), np.full(len(KEYS), 0.7)
        with rf.Workers(jobs, initializer=_load, initargs=(path,)) as pool:
            _, dist, x = evidence(pool, some, 0.8, dist, x, 5)
            profile = np.array([evidence(pool, some, c, dist, x, 3)[0] for c in CATALOGUE])
            k = int(np.clip(np.argmax(profile), 1, CATALOGUE.size - 2))
            a, b, _ = np.polyfit(np.log(CATALOGUE[k - 1:k + 2]), profile[k - 1:k + 2], 2)
            catalogue, error = float(np.exp(-b / (2 * a))), float(np.exp(-b / (2 * a)) / np.sqrt(-2 * a))
            print(f"{len(fields)} fields; offset from Gaia {catalogue:.2f} +- {error:.2f} mas; ln evidence relative to the best: "
                  + ", ".join(f"{c:g} mas {p - profile.max():+.1f}" for c, p in zip(CATALOGUE, profile)), flush=True)
            out = {}
            for era in ("before 2009", "after 2009", "all"):
                part = [i for i in some if era in ("all", fields[i]["era"])]
                mean, sd, each = population(pool, part, catalogue, dist, x)
                out[era] = dict(n_fields=len(part), widths={q: dict(ln_mean=round(m, 4), ln_sd=round(s, 4)) for q, m, s in zip(KEYS, mean, sd)})
                print(f"{era:12s} {len(part):3d} fields  " + "  ".join(f"{q} {np.exp(m):.2f} (x/ {np.exp(s):.2f})" for q, m, s in zip(KEYS, mean, sd)), flush=True)
    fgs1r_select.NOISE_WIDTHS.write_text(json.dumps(dict(
        widths=out["all"]["widths"], catalogue_mas=round(catalogue, 3), catalogue_sigma=round(error, 3),
        units=dict(scale="mas per 100 arcsec", plus="mas per 100 arcsec", cross="mas per 100 arcsec", season_shape="mas per 100 arcsec",
                   curve="mas per (10 min)^2", other="mas"),
        convention="log-normal over fields: mean and scatter of ln(width)", until_jyear=fgs1r_select.REALIGNMENT_JYEAR, by_era=out,
        catalogue_profile=dict(mas=CATALOGUE.tolist(), ln_evidence=(profile - profile.max()).round(1).tolist()),
        fields=[dict(field=d["field"], era=d["era"], n_orbits=d["sy"].no, n_seasons=int(d["sy"].season.max()) + 1, n_families=d["sy"].nf,
                     n_stars=d["sy"].ns, widths={q: round(float(np.exp(v)), 3) for q, v in zip(KEYS, e)}) for d, e in zip(fields, each)]), indent=1) + "\n")


if __name__ == "__main__":
    main()
