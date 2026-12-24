"""Measure the FGS1r lateral-color term on the LATCOL calibration field.

The "Interferometric Response as a Function of Spectral Color" programs
(8834/8898/9603/10011/10387/10757) revisit one field -- LATCOL-A (BP-RP
2.24) / LATCOL-B (0.28) + REF1-11 spanning 0.21-2.24 -- at two ~170-deg-apart
roll families every December, 2001.0-2006.0, in F583W POSITION mode (~290
usable exposures).  A lateral-color displacement is fixed in the detector
frame and therefore flips ~sign on the sky between the two families, while
per-star catalog/photocentre errors are sky-anchored: the joint plate +
per-star-sky-offset + color solve (science.reduce_field(color="bp_rp"),
spec/05 (e)) separates the two, and the posterior covariance prices what the
data cannot separate.

Outputs:
  products/latcol.json               measured numbers (headline + battery)
  products/fgs1r_latcol.npz       frozen LatColModel (picklefgs.latcol)

Battery: per-epoch independent solutions (each epoch has >= 2 families ->
identifiable alone; time stability), epoch jackknife, drift 0/2, RUWE <= 1.4
reference cut, per-star-PM nuisance variant, quadratic-in-color channel,
G-magnitude control regressor, and a color-permutation null (empirical p).
Secondary channel: the F5ND-F583W *differential* chromatic slope from the
cross-filter wedge-sample provenance regressed on witness BP-RP (prices the
F5ND target-side application; picklefgs.latcol.LatColModel.sigma_f5nd_mas_per_mag).

Usage:
    python scripts/build_lateral_color.py [--no-freeze] [--perms N]

Census is cached in products/cache/latcol_census.pkl (delete to re-read
the raw tree, e.g. after fetching more epochs).
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.time import Time

import picklefgs.science as sc
from picklefgs import fgs1r_select, io
from picklefgs.crossmatch import MIN_FINELOCK, finelock_median, load_gaia_catalog
from picklefgs.latcol import LatColModel
from picklefgs.crossfilter import WedgeModel

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data/cross_filter/raw/mastDownload/HST"
CENSUS = REPO / "products/mast_fgs_census.fits.gz"
CACHE = REPO / "products/cache/latcol_census.pkl"
GAIA = REPO / "products/gaia_dr4_latcol.fits"
WEDGE = REPO / "products/fgs1r_crossfilter_wedge_v1.npz"
WITNESS = REPO / "products/f5nd_witness_candidates.fits"
OUT_JSON = REPO / "products/latcol.json"
OUT_NPZ = REPO / "products/fgs1r_latcol.npz"

PRIOR_MAS = 2.0  # production per-star sky-offset prior


def census_latcol() -> list:
    """LATCOL-field POSITION exposures on disk (cached)."""
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    tab = Table.read(CENSUS)
    targ = np.char.strip(tab["target_name"].astype(str))
    obs = np.char.strip(np.char.lower(tab["obs_id"].astype(str)))
    sel = {o for o, t in zip(obs, targ) if t.startswith("LATCOL")}
    exps = []
    for d in sorted(RAW.iterdir()):
        if d.name not in sel:
            continue
        o = io.read_observation(d)
        ast = o.astrometer
        if ast.mode != "POSITION":
            continue
        med = finelock_median(ast, MIN_FINELOCK)
        if med is None:
            continue
        exps.append(sc.FieldExposure(
            median=med,
            targname=str(ast.header.get("TARGNAME", "?")).strip(),
            filter=ast.filter.strip(),
            role="ref",
        ))
    pickle.dump(exps, open(CACHE, "wb"))
    return exps


_JAC_CACHE: dict = {}


def solve(field, color_rows, color_prior=None, mask=None, epoch_years=0.5):
    """Re-run the joint solve on a built field with given regressor column(s).

    Returns the StarOffsets -- the cheap path for the battery (no
    re-crossmatch; the mask's sky-offset jacobian is cached, so permutation
    sweeps only pay the SVD).  ``epoch_years`` mirrors the headline
    per-(star, epoch) nuisance binning; None = constant per-star offsets.
    """
    ds = field.ds
    m = ds.use if mask is None else (ds.use & mask)
    drift = field.fit.drift.shape[2] if field.fit.drift is not None else 0
    key = m.tobytes()
    if key not in _JAC_CACHE:
        _JAC_CACHE[key] = sc._sky_offset_jacobian(
            ds, m, field.ra_v1, field.dec_v1, field.roll_v3
        )
    _, so = sc._fit_plates_with_offsets(
        ds, m, drift, _JAC_CACHE[key], PRIOR_MAS, epoch_years=epoch_years,
        color_rows=color_rows, color_prior=color_prior,
    )
    return so


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-freeze", action="store_true")
    ap.add_argument("--perms", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(20260716)

    exps = census_latcol()
    gaia = load_gaia_catalog(GAIA)
    model = fgs1r_select.load()
    jy_all = np.array([Time(e.median.time.utc.mjd, format="mjd").decimalyear for e in exps])
    print(f"{len(exps)} POSITION exposures, epochs "
          f"{jy_all.min():.2f}-{jy_all.max():.2f}, "
          f"{len({e.targname for e in exps})} stars")

    # ---- headline joint solve --------------------------------------------------
    # Per-(star, epoch) sky offsets: each reference re-anchors every epoch, so
    # NOTHING star-anchored survives to mimic color -- the color term is
    # identified purely by the within-epoch roll flip between the two
    # pointings (a detector-frame displacement reverses on the sky under the
    # ~170 deg roll change; a per-(star, epoch) sky offset cannot follow it).
    # This is the weakest-assumption estimator: catalog error, binary motion,
    # photocentre drift, even per-star FGS centroid bias all die in the
    # per-epoch offsets as long as they are sky-stable within the ~2-day epoch.
    field = sc.reduce_field(
        exps, gaia, model, drift=1,
        star_offset_prior_mas=PRIOR_MAS, star_epoch_years=0.5, color="bp_rp",
    )
    so = field.star_offsets
    ds = field.ds
    res = {}
    res["n_rows_fitted"] = int(ds.use.sum())
    res["n_clip"] = int(field.n_clip)
    res["pivot_mag"] = field.color_pivot
    res["coef_mas_per_mag"] = list(map(float, so.color_coef_mas))
    res["sigma_mas_per_mag"] = list(map(float, so.color_sigma_mas))
    res["cov_mas2"] = so.color_cov_mas2.tolist()
    res["sigma_w_mas"] = [float(v / sc.MAS) for v in so.sigma_w]
    lx, ly = so.color_coef_mas
    sx, sy = so.color_sigma_mas
    print(f"\nHEADLINE (per-(star,epoch) offsets)  Lx = {lx:+.3f} +- {sx:.3f}  "
          f"Ly = {ly:+.3f} +- {sy:.3f} mas/mag(BP-RP)   "
          f"pivot {field.color_pivot:.3f}, "
          f"sigma_w = ({so.sigma_w[0]/sc.MAS:.2f}, {so.sigma_w[1]/sc.MAS:.2f}) mas, "
          f"{res['n_rows_fitted']} rows, {field.n_clip} clipped")

    # per-star mean sky offsets (residual star-level structure; the color
    # extremes should NOT stand out if the color term carries the signal)
    name_of_root = {e.median.rootname: e.targname for e in exps}
    starcol = {}
    for i in np.flatnonzero(ds.use):
        starcol.setdefault(
            int(ds.star[i]),
            (name_of_root.get(str(ds.rootname[i]), "?"),
             float(np.atleast_1d(so.color_row[i])[0])),
        )
    print("\nper-star mean sky offsets [mas] (over epoch groups):")
    star_table = {}
    for st in np.unique(so.stars):
        gsel = so.stars == st
        nm, c = starcol.get(int(st), ("?", np.nan))
        d = so.delta_mas[gsel].mean(axis=0)
        sp = so.delta_mas[gsel].std(axis=0)
        star_table[nm] = dict(source_id=int(so.source_id[gsel][0]),
                              c_prime=float(c), n_epochs=int(gsel.sum()),
                              mean_delta_mas=[float(d[0]), float(d[1])],
                              epoch_spread_mas=[float(sp[0]), float(sp[1])])
        print(f"  {nm:<14} c'={c:+.2f}  dx {d[0]:+6.2f} (rms {sp[0]:4.2f})  "
              f"dy {d[1]:+6.2f} (rms {sp[1]:4.2f})  [{gsel.sum()} epochs]")
    res["star_offsets"] = star_table

    # ---- battery ---------------------------------------------------------------
    creg = np.asarray(so.color_row, float).ravel().copy()
    star_of_row = ds.star
    fitted = ds.use

    # per-epoch independent solutions (2 families each -> identifiable alone).
    # Rebuilt via reduce_field: a row-mask would leave other epochs' plates
    # as empty (rank-deficient) columns in the shared design.
    jy_exp = jy_all
    per_epoch = {}
    for ep in sorted({int(round(j)) for j in jy_exp}):
        sub = [e for e, j in zip(exps, jy_exp) if int(round(j)) == ep]
        try:
            f2 = sc.reduce_field(sub, gaia, model, drift=1,
                                 star_offset_prior_mas=PRIOR_MAS,
                                 star_epoch_years=0.5, color="bp_rp",
                                 color_pivot=field.color_pivot)
            so2 = f2.star_offsets
            per_epoch[int(ep)] = list(map(float, so2.color_coef_mas)) + list(
                map(float, so2.color_sigma_mas))
            print(f"epoch {ep}: Lx {so2.color_coef_mas[0]:+.3f}+-"
                  f"{so2.color_sigma_mas[0]:.3f}  Ly {so2.color_coef_mas[1]:+.3f}+-"
                  f"{so2.color_sigma_mas[1]:.3f}")
        except Exception as e:  # thin epoch: report, don't die
            print(f"epoch {ep}: solve failed ({e})")
    res["per_epoch"] = per_epoch
    if len(per_epoch) >= 3:
        v = np.array(list(per_epoch.values()))
        for ax, nm in ((0, "x"), (1, "y")):
            w = 1.0 / v[:, 2 + ax] ** 2
            mu = np.sum(w * v[:, ax]) / np.sum(w)
            chi2 = float(np.sum(w * (v[:, ax] - mu) ** 2))
            res[f"epoch_chi2_{nm}"] = chi2
            print(f"  epoch-consistency {nm}: wmean {mu:+.3f}, "
                  f"chi2 {chi2:.1f} / {len(per_epoch)-1} dof")

    # epoch jackknife (rebuilt, same rank reason as per-epoch)
    jk = {}
    for ep in sorted({int(round(j)) for j in jy_exp}):
        sub = [e for e, j in zip(exps, jy_exp) if int(round(j)) != ep]
        f2 = sc.reduce_field(sub, gaia, model, drift=1,
                             star_offset_prior_mas=PRIOR_MAS,
                             star_epoch_years=0.5, color="bp_rp",
                             color_pivot=field.color_pivot)
        jk[int(ep)] = list(map(float, f2.star_offsets.color_coef_mas))
    res["jackknife_epoch"] = jk
    jkv = np.array(list(jk.values()))
    print(f"jackknife spread: Lx [{jkv[:,0].min():+.3f}, {jkv[:,0].max():+.3f}]  "
          f"Ly [{jkv[:,1].min():+.3f}, {jkv[:,1].max():+.3f}]")

    # variants: nuisance/drift/RUWE choices + star exclusions
    # (constoff: constant per-star offsets, the stronger-assumption model;
    # noext: REF10/REF11 sit at x ~ +-330..405 where OFAD error is largest
    # and roll-flips exactly like the color term; noAB: the extremes
    # themselves out -- the refs alone must still see the slope)
    variants = [
        ("constoff", dict(star_epoch_years=None), None),
        ("drift0", dict(drift=0), None),
        ("drift2", dict(drift=2), None),
        ("ruwe14", dict(ruwe_max=1.4), None),
        ("noext", {}, {"LATCOL-REF10", "LATCOL-REF11"}),
        ("noAB", {}, {"LATCOL-A", "LATCOL-B"}),
        ("noruwe_ext", {}, {"LATCOL-REF10", "LATCOL-REF11", "LATCOL-REF4",
                            "LATCOL-REF9"}),
    ]
    for tag, kw, drop in variants:
        sub = exps if drop is None else [e for e in exps if e.targname not in drop]
        f2 = sc.reduce_field(
            sub, gaia, model,
            drift=kw.pop("drift", 1),
            star_offset_prior_mas=PRIOR_MAS,
            star_epoch_years=kw.pop("star_epoch_years", 0.5),
            color="bp_rp",
            color_pivot=field.color_pivot, **kw,
        )
        so2 = f2.star_offsets
        res[f"variant_{tag}"] = list(map(float, so2.color_coef_mas)) + list(
            map(float, so2.color_sigma_mas))
        print(f"variant {tag:10s}: Lx {so2.color_coef_mas[0]:+.3f}+-"
              f"{so2.color_sigma_mas[0]:.3f}  Ly {so2.color_coef_mas[1]:+.3f}+-"
              f"{so2.color_sigma_mas[1]:.3f}")

    # G-magnitude regressor, JOINT with color (magnitude-correlated centroid
    # bias is detector-frame and roll-flips like color; the joint solve
    # splits them along the color-vs-G ordering of the 12 stars)
    gmag_of = {}
    for i in np.flatnonzero(fitted):
        gmag_of[int(star_of_row[i])] = float(ds.gmag[i])
    greg = np.array([gmag_of.get(int(s), np.nan) for s in star_of_row])
    greg = np.where(np.isfinite(greg), greg - np.nanmean(greg[fitted]), 0.0)
    cg = np.corrcoef(
        [gmag_of[int(s)] for s in np.unique(star_of_row[fitted])],
        [creg[np.flatnonzero(star_of_row == s)[0]] for s in
         np.unique(star_of_row[fitted])])[0, 1]
    so2 = solve(field, np.column_stack([creg, greg]))
    res["joint_color_gmag"] = dict(
        coef=list(map(float, so2.color_coef_mas)),
        sigma=list(map(float, so2.color_sigma_mas)),
        star_corr_color_gmag=float(cg))
    print(f"joint color+G (star corr {cg:+.2f}): "
          f"Lx {so2.color_coef_mas[0]:+.3f}+-{so2.color_sigma_mas[0]:.3f}  "
          f"Ly {so2.color_coef_mas[1]:+.3f}+-{so2.color_sigma_mas[1]:.3f} | "
          f"Gx {so2.color_coef_mas[2]:+.3f}+-{so2.color_sigma_mas[2]:.3f}  "
          f"Gy {so2.color_coef_mas[3]:+.3f}+-{so2.color_sigma_mas[3]:.3f}")

    # quadratic-in-color channel, JOINT with the linear term
    c2 = creg**2
    A = np.column_stack([np.ones(int(fitted.sum())), creg[fitted]])
    beta, *_ = np.linalg.lstsq(A, c2[fitted], rcond=None)
    q = c2 - beta[0] - beta[1] * creg
    so2 = solve(field, np.column_stack([creg, q]))
    res["quadratic_joint"] = dict(
        coef=list(map(float, so2.color_coef_mas)),
        sigma=list(map(float, so2.color_sigma_mas)))
    print(f"joint linear+quadratic: "
          f"Lx {so2.color_coef_mas[0]:+.3f}+-{so2.color_sigma_mas[0]:.3f}  "
          f"Ly {so2.color_coef_mas[1]:+.3f}+-{so2.color_sigma_mas[1]:.3f} | "
          f"Qx {so2.color_coef_mas[2]:+.3f}+-{so2.color_sigma_mas[2]:.3f}  "
          f"Qy {so2.color_coef_mas[3]:+.3f}+-{so2.color_sigma_mas[3]:.3f} mas/mag^2")

    # color-permutation null (per-axis and combined significance of the
    # observed slope against arbitrary star->color assignments under the
    # SAME estimator -- the honest star-count-limited p)
    stars = np.unique(star_of_row[fitted])
    cmap = {int(s): creg[np.flatnonzero(star_of_row == s)[0]] for s in stars}
    base_x, base_c = abs(lx / sx), np.hypot(lx / sx, ly / sy)
    hits_x = hits_c = 0
    for _ in range(args.perms):
        vals = rng.permutation([cmap[int(s)] for s in stars])
        pm = dict(zip((int(s) for s in stars), vals))
        pr = np.array([pm.get(int(s), 0.0) for s in star_of_row])
        pr[~fitted] = 0.0
        so2 = solve(field, pr)
        zx = abs(so2.color_coef_mas[0] / so2.color_sigma_mas[0])
        zc = np.hypot(zx, so2.color_coef_mas[1] / so2.color_sigma_mas[1])
        hits_x += zx >= base_x
        hits_c += zc >= base_c
    res["perm_null"] = {"n": args.perms, "hits_x": int(hits_x),
                        "hits_comb": int(hits_c),
                        "p_x": (hits_x + 1) / (args.perms + 1),
                        "p_comb": (hits_c + 1) / (args.perms + 1)}
    print(f"permutation null: x-axis {hits_x}/{args.perms} "
          f"(p ~ {(hits_x+1)/(args.perms+1):.3f}), combined {hits_c}/{args.perms} "
          f"(p ~ {(hits_c+1)/(args.perms+1):.3f})")

    # ---- secondary channel: F5ND-F583W differential chromatic slope -----------
    wm = WedgeModel.load(WEDGE)
    wt = Table.read(WITNESS)
    colors = {str(n): float(c) for n, c in zip(wt["target_name"], wt["gaia_bp_rp"])
              if np.isfinite(c)}
    prov = wm.provenance
    names = [str(n) for n in prov["targname"]]
    per_star = {}
    for k, nm in enumerate(names):
        if nm not in colors:
            continue
        per_star.setdefault(nm, []).append(k)
    pts = []
    for nm, ks in per_star.items():
        wxs = prov["wx_mas"][ks]
        wys = prov["wy_mas"][ks]
        sxs = prov["sx_mas"][ks]
        sys_ = prov["sy_mas"][ks]
        wx_ = np.hypot(sxs, wm.scatter_x_mas)
        wy_ = np.hypot(sys_, wm.scatter_y_mas)
        # field-model prediction removed so position dependence doesn't alias color
        mu = np.array([wm.at(prov["x_arcsec"][k], prov["y_arcsec"][k])[0] for k in ks])
        pts.append((colors[nm],
                    np.average(wxs - mu[:, 0], weights=1 / wx_**2),
                    np.average(wys - mu[:, 1], weights=1 / wy_**2),
                    1 / np.sqrt(np.sum(1 / wx_**2)),
                    1 / np.sqrt(np.sum(1 / wy_**2))))
    pts = np.array(pts)
    diff = {}
    for ax, nm in ((1, "x"), (2, "y")):
        c = pts[:, 0] - np.mean(pts[:, 0])
        A = np.column_stack([np.ones(len(pts)), c])
        Cinv = np.diag(1 / pts[:, 3 + ax - 1] ** 2)
        cov = np.linalg.inv(A.T @ Cinv @ A)
        sol = cov @ A.T @ Cinv @ pts[:, ax]
        diff[nm] = [float(sol[1]), float(np.sqrt(cov[1, 1]))]
        print(f"F5ND-F583W differential slope {nm}: {sol[1]:+.3f} +- "
              f"{np.sqrt(cov[1,1]):.3f} mas/mag ({len(pts)} stars, BP-RP "
              f"{pts[:,0].min():.2f}-{pts[:,0].max():.2f})")
    res["f5nd_differential_slope"] = diff
    # priced F5ND sigma: |slope| + 1 sigma per axis, folded isotropically
    sig_f5 = float(max(abs(d[0]) + d[1] for d in diff.values()))
    res["sigma_f5nd_mas_per_mag"] = sig_f5

    # ---- freeze ----------------------------------------------------------------
    # Honest covariance: the formal (row-level) sigma under-prices star-level
    # structure -- with 12 stars the permutation null is the calibrated
    # significance.  Inflate the coefficient covariance so the stated
    # x-significance equals the permutation one (no deflation if the perms
    # come out *more* significant).
    from scipy.stats import norm

    z_formal = abs(lx / sx)
    z_perm = float(norm.ppf(1.0 - res["perm_null"]["p_x"] / 2.0))
    infl = max(1.0, (z_formal / max(z_perm, 1e-3)) ** 2)
    res["cov_inflation_perm"] = infl
    res["sigma_mas_per_mag_calibrated"] = [
        float(v * np.sqrt(infl)) for v in so.color_sigma_mas
    ]
    print(f"permutation-calibrated sigma: x {sx*np.sqrt(infl):.3f}, "
          f"y {sy*np.sqrt(infl):.3f} (cov inflation {infl:.2f})")

    OUT_JSON.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {OUT_JSON}")
    if not args.no_freeze:
        mdl = LatColModel(
            coef_mas_per_mag=np.asarray(so.color_coef_mas, float),
            cov=np.asarray(so.color_cov_mas2, float) * infl,
            pivot_mag=float(field.color_pivot),
            color="bp_rp",
            sigma_f5nd_mas_per_mag=sig_f5,
            n_rows=res["n_rows_fitted"],
            span_jyear=(float(jy_all.min()), float(jy_all.max())),
            provenance={
                "star": np.array([starcol.get(int(s), ("?",))[0] for s in so.stars]),
                "source_id": so.source_id,
                "delta_mas": so.delta_mas,
            },
        )
        mdl.save(OUT_NPZ)
        print(f"frozen -> {OUT_NPZ}")


if __name__ == "__main__":
    main()
