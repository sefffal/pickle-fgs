"""Export the frozen FGS1r instrument model from the M35 joint fit.

Runs the nine-proposal joint solve (shared OFAD + per-LTSTAB-epoch
delta-rho_A/delta-kappa_A + per-orbit quadratic drift; tests/test_multiproposal.py)
and saves the pieces a *science-field* reduction consumes with the calibration
held fixed (spec/03 §7, spec/06 §4):

* the 13x2 OFAD polynomial coefficients (+ rnorm);
* the per-epoch SSE offsets with their epochs, and the linear secular trend
  used to evaluate delta-rho_A/delta-kappa_A at an arbitrary science epoch;
* per-proposal white floors (sigma_sys_grouped) and held-out star-level terms
  (sigma_star) -- the error-model inputs for science-era (2003-2005) data;
* provenance (counts, CV, date).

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

from picklefgs import crossmatch as cm
from picklefgs import fitdata as fd
from picklefgs import sse_gp
from picklefgs import refframe

REPO = Path(__file__).resolve().parents[1]
GAIA = REPO / "products/gaia_dr4_m35.fits"
PROPOSALS = {
    "8469": dict(raw="data/ofad_calibration/raw/proposal_8469/mastDownload/HST", dva=True),
    "8897": dict(raw="data/ofad_calibration/raw/proposal_8897/mastDownload/HST", dva=True),
    "10010": dict(raw="data/ofad_calibration/raw/proposal_10010/mastDownload/HST", dva=True),
    "10386": dict(raw="data/ofad_calibration/raw/proposal_10386/mastDownload/HST", dva=True),
    # monitoring that closes the 2002.3-2003.86 gap
    "8832": dict(raw="data/m35_ltstab/proposal_8832/mastDownload/HST", dva=True),
    "9602": dict(raw="data/m35_ltstab/proposal_9602/mastDownload/HST", dva=True),
    # LTSTAB monitoring of the same field to 2008.7 (before the 2008 FGS1r AMA
    # adjustment), so later science epochs stay inside the fitted SSE support
    "10756": dict(raw="data/ofad_calibration/raw/proposal_10756/mastDownload/HST", dva=True),
    "11018": dict(raw="data/ofad_calibration/raw/proposal_11018/mastDownload/HST", dva=True),
    "11842": dict(raw="data/ofad_calibration/raw/proposal_11842/mastDownload/HST", dva=True),
}


def prep_proposal(name: str, cache: Path) -> fd.FitDataset:
    """Accepted per-proposal recipe (RUWE cut + 4-sigma clip under drift=2)."""
    info = PROPOSALS[name]
    f = cache / f"ds_{name}{'_dva' if info['dva'] else ''}.npz"
    if f.is_file():
        return fd.FitDataset.load(f)
    gaia = cm.load_gaia_catalog(GAIA)
    raw = REPO / info["raw"]
    pass1 = cm.crossmatch_directory(raw, gaia)
    pass2 = cm.crossmatch_directory(raw, gaia, offset_xy=cm.alignment_offset(pass1))
    ds = fd.build_fit_dataset(pass2, gaia, apply_dva=info["dva"])
    ds.use &= fd.reference_ok(ds, 1.4)
    # same guard as science.reduce_field: a star missing from the catalogue is otherwise
    # matched to a neighbour (8832's M43, 8" off), and an outlier that large disables the
    # clip for its whole proposal
    ds.use &= np.array([x.matched_sep is None or x.matched_sep <= 5.0 for x in pass2])
    ds.use = fd.clip_outliers(ds, nsigma=4.0, drift=2).copy()
    cache.mkdir(parents=True, exist_ok=True)
    ds.save(f)
    return ds


def epoch_groups(joint: fd.FitDataset) -> np.ndarray:
    """Per-LTSTAB-epoch SSE groups (test_multiproposal recipe): 8469's 12
    orbits are one 5-day epoch; every other orbit is its own epoch."""
    orbs = np.unique(joint.orbit_id)
    is8469 = np.array([o.startswith("f6at") for o in orbs])
    groups = np.empty(len(orbs), dtype=int)
    groups[is8469] = 0
    groups[~is8469] = np.arange(1, 1 + int((~is8469).sum()))
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "products/fgs1r_model.npz"))
    ap.add_argument("--cache", default=str(REPO / "products/cache"))
    ap.add_argument("--skip-cv", action="store_true", help="skip the (slow) held-out star-term computation")
    args = ap.parse_args()
    cache = Path(args.cache)

    parts = [prep_proposal(p, cache) for p in PROPOSALS]
    joint = fd.concat_datasets(parts)
    groups = epoch_groups(joint)
    print(f"joint: {int(joint.use.sum())} used / {len(joint)} exposures, "
          f"{joint.n_orbits} orbits, {joint.n_stars} stars")

    fit = fd.fit_instrument(joint, mask=joint.use, drift=2, ss_params=True, ss_groups=groups)
    print(f"fit rms {fit.rms_mas[0]:.2f}/{fit.rms_mas[1]:.2f} mas")

    # per-SSE-group epochs [TDB jyear] and offsets [deg]
    orbs = np.unique(joint.orbit_id)
    n_grp = int(groups.max()) + 1
    grp_jyear = np.empty(n_grp)
    grp_ss = np.empty((n_grp, 2))
    from astropy.time import Time

    for g in range(n_grp):
        sel = joint.use & np.isin(joint.orbit_id, orbs[groups == g])
        grp_jyear[g] = float(np.mean(refframe.jyear_tdb(Time(joint.time_mjd_utc[sel], format="mjd", scale="utc"))))
        # fit.ss is expanded per-orbit; take the group's (identical) first-orbit value
        grp_ss[g] = fit.ss[int(np.flatnonzero(groups == g)[0])]

    # store the SSE table in epoch order (FrozenModel's interp mode requires a
    # strictly increasing sse_epoch_jyear; the trend fit is order-independent)
    o = np.argsort(grp_jyear)
    grp_jyear, grp_ss = grp_jyear[o], grp_ss[o]

    # linear secular trend of the SSE offsets (deg/yr about the mean epoch)
    t0 = float(grp_jyear.mean())
    A = np.stack([np.ones_like(grp_jyear), grp_jyear - t0], axis=1)
    trend, *_ = np.linalg.lstsq(A, grp_ss, rcond=None)  # (2, 2): rows const/slope
    resid = grp_ss - A @ trend
    print(f"SSE trend: drho {trend[1,0]*1e3:+.3f} mdeg/yr, dkappa {trend[1,1]*1e3:+.3f} mdeg/yr, "
          f"epoch scatter {np.std(resid, axis=0)*1e3} mdeg (t0={t0:.2f})")

    # per-proposal white floors inside the joint model
    prop = np.array([r[:4] for r in joint.orbit_id])  # f6at/f6iy/f8tk/f9aa-style prefixes
    labels, ssys, sfit = fd.sigma_sys_grouped(fit, joint, prop)
    for lab, s in zip(labels, ssys):
        print(f"  floor {lab}: {s[0]*1e3:.2f}/{s[1]*1e3:.2f} mas")

    # held-out star-level term per proposal (sigma_star, spec/06 §4)
    sigma_star = np.full((labels.size, 2), np.nan)
    if not args.skip_cv:
        cvx, cvy, sgx, sgy = fd.cross_validate_by_star(
            joint, drift=2, ss_params=True, ss_groups=groups, errors=True, error_groups=prop
        )
        ok = np.isfinite(cvx)
        for i, lab in enumerate(labels):
            sel = ok & (prop == lab)
            for axis, cv in enumerate((cvx, cvy)):
                means, ns = [], []
                for s in np.unique(joint.star[sel]):
                    m = sel & (joint.star == s)
                    if m.sum() >= 2:
                        means.append(cv[m].mean())
                        ns.append(m.sum())
                if not means:
                    continue
                # star-mean variance minus the white-noise share of the mean
                white = ssys[i, axis] ** 2
                v = np.var(means) - white * np.mean(1.0 / np.asarray(ns))
                sigma_star[i, axis] = np.sqrt(max(v, 0.0))
        for lab, s in zip(labels, sigma_star):
            print(f"  sigma_star {lab}: {s[0]*1e3:.2f}/{s[1]*1e3:.2f} mas")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        coeffs=fit.coeffs,
        rnorm=np.float64(fit.rnorm),
        sse_epoch_jyear=grp_jyear,
        sse_offsets_deg=grp_ss,
        sse_trend_t0_jyear=np.float64(t0),
        sse_trend_const_deg=trend[0],
        sse_trend_rate_deg_per_yr=trend[1],
        floor_labels=labels,
        sigma_sys_arcsec=ssys,
        sigma_star_arcsec=sigma_star,
        n_exposures=np.int64(int(joint.use.sum())),
        n_orbits=np.int64(joint.n_orbits),
        n_stars=np.int64(joint.n_stars),
        fit_rms_mas=np.asarray(fit.rms_mas),
        built=str(date.today()),
        apply_dva="all True" if all(p["dva"] for p in PROPOSALS.values()) else "mixed",
        proposals=np.array(sorted(PROPOSALS)),
        gaia_release="DR4",
        # ML GP hyperparameters of the SSE time series (picklefgs.sse_gp)
        sse_gp_hyp=np.stack([sse_gp.fit_hyper(grp_jyear, grp_ss[:, j] * 1e3) for j in (0, 1)]),
        sse_gp_grid=np.stack([sse_gp.fit_grid(grp_jyear, grp_ss[:, j] * 1e3) for j in (0, 1)]),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
