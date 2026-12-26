"""Export the frozen FGS1r instrument model from the M35 joint fits.

One joint solve on each side of the January 2009 realignment
(picklefgs.fgs1r_select.REALIGNMENT_JYEAR): shared OFAD + per-epoch
delta-rho_A/delta-kappa_A + per-orbit quadratic drift (tests/test_multiproposal.py).
Saves the pieces a *science-field* reduction consumes with the calibration held fixed
(spec/03 §7, spec/06 §4), each with a leading or indexed era:

* the 2x13 OFAD polynomial coefficients (+ rnorm);
* the per-epoch SSE offsets with their epochs, and the Gaussian-process
  hyperparameters used to evaluate them at an arbitrary science epoch;
* per-proposal white floors (sigma_sys_grouped) and held-out star-level terms
  (sigma_star) -- the error-model inputs;
* provenance (counts, held-out errors, date).

Run from the repo root with the M35 raw data in place (data/README.md):

    python scripts/build_fgs1r_model.py

Writes products/fgs1r_model.npz (small; committed).  Per-proposal clipped
FitDatasets are cached under --cache to make reruns cheap.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
from astropy.time import Time

from picklefgs import crossmatch as cm
from picklefgs import fitdata as fd
from picklefgs import fgs1r_select, refframe, sse_gp

REPO = Path(__file__).resolve().parents[1]
GAIA = REPO / "products/gaia_dr4_m35.fits"
_OFAD = "data/ofad_calibration/raw/proposal_{}/mastDownload/HST"
_MONITOR = "data/m35_ltstab/proposal_{}/mastDownload/HST"
#: distortion calibrations (many pointings within days) and long-term monitoring of M35
PROPOSALS = {p: d.format(p) for d, ps in (
    (_OFAD, ("8469", "8897", "10010", "10386", "10756", "11018", "11842")),
    (_MONITOR, ("8832", "9602", "11870",
                "11871", "12098", "12382", "12383", "12727", "13174", "13607", "14032", "14354")),
) for p in ps}
#: rootname prefixes of the distortion calibrations: one SSE epoch each, not one per orbit
#: (held-out stars prefer it; docs/calibration.md)
ONE_EPOCH = ("f6at", "fb8g", "fbec", "fbnu")  # 8469, 11870, 12098, 12383
ERA_START_JYEAR = 1998.78  # the previous mirror adjustment, 1998 October 12
ERA_END_JYEAR = 2030.0


def usable(f) -> bool:
    """Calibration exposures only: some of these proposals also observed with another
    FGS, through the pupil stop, or in Transfer mode."""
    return f.fgs_no == 1 and f.mode == "POSITION" and f.filter.strip() == "F583W"


def prep_proposal(name: str, cache: Path) -> fd.FitDataset:
    """Accepted per-proposal recipe (RUWE cut + 4-sigma clip under drift=2)."""
    f = cache / f"ds_{name}_v{cm.MEDIAN_VERSION}.npz"
    if f.is_file():
        return fd.FitDataset.load(f)
    gaia = cm.load_gaia_catalog(GAIA)
    raw = REPO / PROPOSALS[name]
    pass1 = cm.crossmatch_directory(raw, gaia, accept=usable)
    pass2 = cm.crossmatch_directory(raw, gaia, offset_xy=cm.alignment_offset(pass1), accept=usable)
    ds = fd.build_fit_dataset(pass2, gaia, apply_dva=True)
    ds.use &= fd.reference_ok(ds, 1.4)
    # same guard as science.reduce_field: a star missing from the catalogue is otherwise
    # matched to a neighbour (8832's M43, 8" off), and an outlier that large disables the
    # clip for its whole proposal
    ds.use &= np.array([x.matched_sep is None or x.matched_sep <= 5.0 for x in pass2])
    try:
        ds.use = fd.clip_outliers(ds, nsigma=4.0, drift=2).copy()
    except ValueError:  # one orbit on too few stars for its own polynomial (2014 on):
        pass  # nothing to clip against here; the joint fit leaves no residual above 7 mas
    cache.mkdir(parents=True, exist_ok=True)
    ds.save(f)
    return ds


def epoch_groups(joint: fd.FitDataset) -> np.ndarray:
    """SSE epoch of each orbit: a distortion calibration is one, any other orbit its own."""
    labels = [o[:4] if o.startswith(ONE_EPOCH) else o for o in np.unique(joint.orbit_id)]
    return np.unique(labels, return_inverse=True)[1]


def jyear(ds: fd.FitDataset, rows) -> float:
    return float(np.mean(refframe.jyear_tdb(Time(ds.time_mjd_utc[rows], format="mjd", scale="utc"))))


def star_terms(joint, groups, prop, labels, ssys):
    """Held-out star-level term per proposal [arcsec] (sigma_star, spec/06 §4), and the
    held-out rms [mas] and reduced chi2 per axis."""
    cvx, cvy, sgx, sgy = fd.cross_validate_by_star(
        joint, drift=2, ss_params=True, ss_groups=groups, errors=True, error_groups=prop)
    ok = np.isfinite(cvx)
    out = np.full((labels.size, 2), np.nan)
    for i, lab in enumerate(labels):
        sel = ok & (prop == lab)
        for axis, cv in enumerate((cvx, cvy)):
            stars = [sel & (joint.star == s) for s in np.unique(joint.star[sel])]
            stars = [m for m in stars if m.sum() >= 2]
            if stars:
                # star-mean variance minus the white-noise share of the mean
                v = np.var([cv[m].mean() for m in stars]) - ssys[i, axis] ** 2 * np.mean([1.0 / m.sum() for m in stars])
                out[i, axis] = np.sqrt(max(v, 0.0))
    rms = [1e3 * np.sqrt(np.mean(c[ok] ** 2)) for c in (cvx, cvy)]
    chi2 = [np.mean((c[ok] / s[ok]) ** 2) for c, s in ((cvx, sgx), (cvy, sgy))]
    return out, np.array(rms), np.array(chi2)


def epoch_noise(fit, n_groups: int) -> np.ndarray:
    """Formal error of one epoch's SSE offsets [mdeg], (2,).  Their common part is a
    gauge of the shared OFAD and is taken out."""
    c = fit.gram_inv[0][-2 * n_groups:, -2 * n_groups:] * float(np.mean(fit.sigma_fit**2)) * 1e6
    p = np.eye(n_groups) - 1.0 / n_groups
    return np.array([np.sqrt(np.median(np.diag(p @ c[a::2, a::2] @ p))) for a in (0, 1)])


def solve_era(joint: fd.FitDataset, smooth: bool, skip_cv: bool) -> dict:
    """The joint solve of one era.  ``smooth``: the SSE offsets drift smoothly between
    epochs (a Gaussian process with a fitted correlation time); otherwise they follow a
    quadratic with independent scatter from orbit to orbit."""
    groups = epoch_groups(joint)
    print(f"{int(joint.use.sum())} used / {len(joint)} exposures, {joint.n_orbits} orbits, {joint.n_stars} stars")
    fit = fd.fit_instrument(joint, mask=joint.use, drift=2, ss_params=True, ss_groups=groups)
    print(f"  fit rms {fit.rms_mas[0]:.2f}/{fit.rms_mas[1]:.2f} mas")
    orbs, n_grp = np.unique(joint.orbit_id), int(groups.max()) + 1
    t = np.array([jyear(joint, joint.use & np.isin(joint.orbit_id, orbs[groups == g])) for g in range(n_grp)])
    ss = np.array([fit.ss[np.flatnonzero(groups == g)[0]] for g in range(n_grp)])  # fit.ss is per orbit
    o = np.argsort(t)
    t, ss = t[o], ss[o]

    prop = np.array([r[:4] for r in joint.orbit_id])  # one rootname prefix per proposal
    labels, ssys, _ = fd.sigma_sys_grouped(fit, joint, prop)
    sstar, rms, chi2 = np.full((labels.size, 2), np.nan), np.full(2, np.nan), np.full(2, np.nan)
    if not skip_cv:
        sstar, rms, chi2 = star_terms(joint, groups, prop, labels, ssys)
        print(f"  held-out stars: {rms[0]:.2f}/{rms[1]:.2f} mas, chi2red {chi2[0]:.2f}/{chi2[1]:.2f}")
    for lab, a, b in zip(labels, ssys * 1e3, sstar * 1e3):
        print(f"  {lab}: floor {a[0]:.2f}/{a[1]:.2f}, star term {b[0]:.2f}/{b[1]:.2f} mas")

    noise = epoch_noise(fit, n_grp)
    if smooth:
        hyp = np.stack([sse_gp.fit_hyper(t, ss[:, j] * 1e3) for j in (0, 1)])
        grid = np.stack([sse_gp.fit_grid(t, ss[:, j] * 1e3) for j in (0, 1)])
    else:
        hyp = np.stack([sse_gp.fit_orbit_scatter(t, ss[:, j] * 1e3, noise[j]) for j in (0, 1)])
        grid = np.zeros((2, sse_gp.ELL_GRID.size, 4))  # one row of weight 1, the rest unused
        grid[:, 0] = np.column_stack([np.ones(2), hyp])
    for n, h in zip(("rho", "kappa"), hyp):
        print(f"  {n}: amplitude {h[0]:.2f} mdeg, correlation time {h[1]:.2g} yr, noise {h[2]:.2f} mdeg")
    return dict(coeffs=fit.coeffs, rnorm=fit.rnorm, t=t, ss=ss, labels=labels, ssys=ssys, sstar=sstar, hyp=hyp,
                grid=grid, fit_rms_mas=np.asarray(fit.rms_mas), cv_rms_mas=rms, cv_chi2red=chi2,
                n=(int(joint.use.sum()), joint.n_orbits, joint.n_stars))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "products/fgs1r_model.npz")
    ap.add_argument("--cache", type=Path, default=REPO / "products/cache")
    ap.add_argument("--without", nargs="*", default=[], help="proposals to leave out (for held-out checks)")
    ap.add_argument("--skip-cv", action="store_true", help="skip the (slow) held-out star-term computation")
    args = ap.parse_args()

    boundary, eras = fgs1r_select.REALIGNMENT_JYEAR, ([], [])
    for p in PROPOSALS:
        if p not in args.without:
            ds = prep_proposal(p, args.cache)
            eras[int(jyear(ds, slice(None)) > boundary)].append(ds)
    e = []
    for k, parts in enumerate(eras):
        print(f"{'after' if k else 'before'} {boundary}: ", end="")
        e.append(solve_era(fd.concat_datasets(parts), smooth=k == 0, skip_cv=args.skip_cv))

    def join(key):
        return np.concatenate([x[key] for x in e])

    def stack(key):
        return np.stack([x[key] for x in e])

    np.savez_compressed(
        args.out, sse_mode="gp",
        ofad_era_bounds_jyear=np.array([ERA_START_JYEAR, boundary, ERA_END_JYEAR]),
        coeffs=stack("coeffs"), rnorm=np.float64(e[0]["rnorm"]),
        sse_epoch_jyear=join("t"), sse_offsets_deg=join("ss"),
        sse_era_index=np.repeat([0, 1], [x["t"].size for x in e]),
        sse_gp_hyp=stack("hyp"), sse_gp_grid=stack("grid"),
        floor_labels=join("labels"), sigma_sys_arcsec=join("ssys"), sigma_star_arcsec=join("sstar"),
        fit_rms_mas=stack("fit_rms_mas"), cv_rms_mas=stack("cv_rms_mas"), cv_chi2red=stack("cv_chi2red"),
        n_exposures=[x["n"][0] for x in e], n_orbits=[x["n"][1] for x in e], n_stars=[x["n"][2] for x in e],
        proposals=np.array(sorted(set(PROPOSALS) - set(args.without))), gaia_release="DR4", apply_dva="all True",
        built=str(date.today()))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
