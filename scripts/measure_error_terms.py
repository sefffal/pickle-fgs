#!/usr/bin/env python
"""Per-field error terms of validation/error_rules.md (rules i-iii).

For every validation field, on the same reduction as scripts/validate_field.py:

  (i)   D_fam, the share of the parallax information carried only by consistency
        between roll families, and the family-displacement scale tau measured
        without using the target's Gaia parallax (proper-motion and residual
        channels);
  (ii)  the chi2red of each fit, for the sigma inflation applied downstream;
  (iii) refits with the family covariance blocks and the widened wedge prior.

Every field gets every number; scripts/evaluate_validation.py applies the rules.
Run scripts/measure_crossfilter_offset.py first.
Writes validation/error_terms.json.

Usage:  python scripts/measure_error_terms.py [slug ...]
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import validate_field as vf  # noqa: E402
from picklefgs import science as sc  # noqa: E402
from picklefgs.latcol import LatColModel  # noqa: E402

OUT = REPO / "validation/error_terms.json"
WEDGE_OFFSETS = REPO / "validation/crossfilter_offset.json"
RESULTS = vf.RESULTS

TAU_PROBE_MAS = 30.0
#: pre-registered trigger (rules doc §1): exactly two roll families
#: (the two-phase-group class -- nothing averages a family-coherent
#: displacement down) AND family offsets carry >= 80% of the parallax
#: information -> the formal covariance is structurally blind to the
#: family-displacement mode and it must be priced.
D_FAM_TRIGGER = 0.80
#: PM-channel identifiability cap [mas]: displacement directions the PM
#: channel cannot measure to better than this (1 sigma) are dropped from
#: the pricing (unmeasurable = acknowledged floor; >= the wrong-lock floor
#: they are lock-shaped and belong to the lock-state mixture).
DELTA_CAP_MAS = 10.0
#: Gaia PM sigma used for the pinned fit [mas/yr] (the field catalogs carry
#: smaller formal errors; this floor covers PM-frame systematics)
PM_PIN_SIG = 0.05


def _plx(af):
    i = af.param_names.index("parallax_mas")
    return float(af.params[i]), float(np.sqrt(af.cov[i, i]))


def family_blocks(np_, tau_xy_mas) -> np.ndarray:
    """(2m, 2m) extra_np_cov [arcsec^2]: per-axis fully-correlated blocks
    within each roll family, independent across families ."""
    fams = np.round(np_.roll_v3 / vf.ROLL_FAMILY_DEG).astype(int)
    mm = np_.time_mjd_utc.size
    e = np.zeros((2 * mm, 2 * mm))
    for f in np.unique(fams):
        idx = np.flatnonzero(fams == f)
        for ax in (0, 1):
            ii = 2 * idx + ax
            e[np.ix_(ii, ii)] += (tau_xy_mas[ax] * 1e-3) ** 2
    return e


def family_tau_target(af_pin, np_) -> dict:
    """z-blind family-displacement scale from the PM-pinned fit residuals.

    Per axis: DerSimonian-Laird between-family scatter of the per-family
    median normal-point residuals, each carrying the white expectation for
    a median of n points at the stated normal-point sigmas ( inverse-variance weighting keeps degenerate high-sigma
    normal points from dominating).  Median-variance factor: 1 (n=1),
    1/2 (n=2, median=mean), pi/(2n) (n>=3, asymptotic).  Scales at/above
    DELTA_CAP_MAS are lock-shaped (lock-state domain), not this sub-slab mode:
    the channel reports 0 with a flag.
    """
    fams = np.round(np_.roll_v3 / vf.ROLL_FAMILY_DEG).astype(int)
    ufam = np.unique(fams)
    if ufam.size < 2:
        return dict(tau_mas=[0.0, 0.0], n_families=int(ufam.size))
    res = af_pin.res_mas  # (m, 2) mas
    sig = np_.sig * 1e3  # (m, 2) mas (marginal; dense cov diagonal if present)
    meds, whites = [], []
    for f in ufam:
        s = fams == f
        n = int(s.sum())
        fac = 1.0 if n == 1 else (0.5 if n == 2 else np.pi / (2 * n))
        meds.append(np.median(res[s], axis=0))
        whites.append(fac * np.mean(sig[s] ** 2, axis=0))
    meds = np.asarray(meds)
    whites = np.asarray(whites)
    tau = np.zeros(2)
    for ax in (0, 1):
        w = 1.0 / whites[:, ax]
        mu = (w * meds[:, ax]).sum() / w.sum()
        q = float((w * (meds[:, ax] - mu) ** 2).sum())
        denom = w.sum() - (w**2).sum() / w.sum()
        tau[ax] = np.sqrt(max(0.0, (q - (ufam.size - 1)) / denom))
    out = dict(
        tau_mas=[round(float(v), 2) for v in tau],
        family_medians_mas=[[round(float(v), 2) for v in m] for m in meds],
        family_white_mas=[[round(float(np.sqrt(v)), 2) for v in w] for w in whites],
        n_per_family=[int((fams == f).sum()) for f in ufam],
        n_families=int(ufam.size),
    )
    if tau.max() > DELTA_CAP_MAS:
        out["capped"] = f"tau {tau.round(1).tolist()} >= slab floor; lock-shaped"
        out["tau_mas"] = [0.0, 0.0]
    return out


def pm_channel_tau(fld, np_, rv, gaia_pm, af_base, base_kwargs) -> dict:
    """PM-channel displacement estimate (module docstring, rule ii).

    Injects a +INJECT_MAS per-family constant offset into the target rows
    (one family, one axis at a time), refits the production astrometry,
    and reads the exact linear PM response K [mas/yr per mas].  The
    observed PM discrepancy dpm = pm_fit - pm_gaia (at the fit epoch;
    perspective propagation to the Gaia epoch is negligible against the ~1 mas/yr
    discrepancies this prices) then implies delta = K^-1 dpm with
    cov = K^-1 diag(sig_pm_fit^2 + sig_pm_gaia^2) K^-T.  Defined for the
    two-family (two-phase-group) triggered class; more families fall back
    to the residual channel (recorded as such).
    """
    import copy as _copy

    fams_np = np.round(np_.roll_v3 / vf.ROLL_FAMILY_DEG).astype(int)
    ufam = np.unique(fams_np)
    if ufam.size != 2:
        return dict(tau_mas=[0.0, 0.0], skipped=f"n_families={ufam.size}")
    inject = 10.0  # mas; response is exactly linear, amplitude arbitrary
    p0 = dict(zip(af_base.param_names, af_base.params))
    j_ra = af_base.param_names.index("pmra_mas_yr")
    j_de = af_base.param_names.index("pmdec_mas_yr")
    pm0 = np.array([p0["pmra_mas_yr"], p0["pmdec_mas_yr"]])
    sig_pm = np.sqrt([af_base.cov[j_ra, j_ra], af_base.cov[j_de, j_de]])
    fam_rows = np.round(fld.roll_v3 / vf.ROLL_FAMILY_DEG).astype(int)
    pert_rows = (fld.role == "target") & (fam_rows == ufam[0])
    K = np.zeros((2, 2))  # d(pm_ra, pm_dec)/d(delta_x, delta_y)
    # the target observation enters the astrometric fit as the plate model
    # evaluated at the measured (ds.x, ds.y) [arcsec, object space]; the
    # plates are near-identity into the ideal frame and K measures the
    # actual end-to-end response, so injecting in object space is exact
    # for pricing purposes
    for ax, attr in ((0, "x"), (1, "y")):
        f2 = _copy.deepcopy(fld)
        v = getattr(f2.ds, attr)
        v[pert_rows] += inject * 1e-3  # arcsec
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            af_p = sc.fit_target_astrometry(f2, rv_kms=rv, **base_kwargs)
        p1 = dict(zip(af_p.param_names, af_p.params))
        K[:, ax] = (np.array([p1["pmra_mas_yr"], p1["pmdec_mas_yr"]]) - pm0) / inject
    dpm = pm0 - np.asarray(gaia_pm)
    sig2 = sig_pm**2 + PM_PIN_SIG**2
    # SVD-regularized inversion in the noise-whitened basis: displacement
    # directions the PM channel cannot measure to better than DELTA_CAP_MAS
    # (1 sigma) are dropped -- unmeasurable modes stay part of the
    # acknowledged floor rather than entering as noise ratios.  Displacements
    # at/above the cap are lock-shaped (>= the wrong-lock floor) and belong
    # to the lock-state mixture, not this pricing.
    w = 1.0 / np.sqrt(sig2)
    U, s, Vt = np.linalg.svd(w[:, None] * K)
    y = U.T @ (w * dpm)  # y_i = s_i (V^T delta)_i + N(0, 1)
    dirs = []
    dns2 = np.zeros(2)
    meas = np.zeros(2, bool)
    for i in range(2):
        sig_i = 1.0 / s[i] if s[i] > 0 else np.inf
        meas[i] = sig_i <= DELTA_CAP_MAS
        if meas[i]:
            dns2[i] = max(0.0, (y[i] / s[i]) ** 2 - sig_i**2)
        dirs.append(dict(
            direction_xy=[round(float(v), 3) for v in Vt[i]],
            delta_mas=round(float(y[i] / s[i]), 2) if np.isfinite(sig_i) else None,
            sigma_mas=round(float(sig_i), 2) if np.isfinite(sig_i) else None,
            measurable=bool(meas[i])))
    # isotropization (rules doc §1): the PM-invisible displacement direction
    # is on these designs exactly the pi-aliasing one; a family-coherent
    # displacement has no preferred detector axis, so the unmeasurable
    # projection is priced at the measured projections' mean scale --
    # the only z-blind access to that mode.
    isotropized = bool(meas.any() and not meas.all())
    if isotropized:
        dns2[~meas] = dns2[meas].mean()
    T = Vt.T @ np.diag(dns2) @ Vt
    tau = np.sqrt(np.diag(T) / 2.0)
    return dict(
        tau_mas=[round(float(v), 2) for v in tau],
        isotropized=isotropized,
        directions=dirs,
        dpm_mas_yr=[round(float(v), 2) for v in dpm],
        dpm_sig_mas_yr=[round(float(np.sqrt(v)), 2) for v in sig2],
        K_response=[[round(float(v), 4) for v in row] for row in K],
        cond_K=round(float(np.linalg.cond(K)), 1),
    )


def priced_wedge_prior(name: str):
    """The 'priced' wedge prior for an F5ND field: frozen wedge mean at
    the target spot, sigma ⊕ the Gaia-blind between-field tau (rule iii,
    primary variant).  From scripts/measure_crossfilter_offset.py."""
    if not WEDGE_OFFSETS.is_file():
        return None
    for r in json.loads(WEDGE_OFFSETS.read_text())["fields"]:
        if r["name"] == name:
            mean = np.asarray(r["wedge_prior_mas"], float)
            sig = np.asarray(
                [np.hypot(r["wedge_prior_sig_mas"][ax], r["loo_prior"]["tau"][ax])
                 for ax in (0, 1)])
            return mean, sig
    return None


def fit_kwargs(fld, name, wedge_mode, wm, priced_wedge: bool,
               lc=None, t_bprp=None):
    """Production-fit kwargs, optionally with the rule-(iii) priced prior.

    ``lc`` + ``t_bprp``: the frozen lateral-color term.  It rides the frozen-model wedge prior explicitly;
    the priced prior already carries the shift, so no term is
    applied twice."""
    if wedge_mode != "model":
        return dict(wedge="none")
    if priced_wedge:
        pri = priced_wedge_prior(name)
        if pri is not None:
            return dict(wedge="prior", wedge_prior=pri)
    kw = dict(wedge="model", wedge_model=wm)
    if lc is not None and t_bprp is not None and np.isfinite(t_bprp):
        kw.update(latcol_model=lc, target_color=float(t_bprp))
    return kw


def run_entry(entry: dict, cfg: dict) -> dict:
    committed = None
    f = RESULTS / f"{vf.result_slug(entry)}.json"
    if f.is_file():
        committed = json.loads(f.read_text())

    red = vf.reduce_entry(entry, cfg)
    field, gaia, rv = red["field"], red["gaia"], red["rv"]
    has_f5nd, t_bprp, gi = red["has_f5nd"], red["bp_rp"], red["gaia_index"]
    lc = LatColModel.load(vf.LATCOL)
    wedge_mode = "model" if has_f5nd else "none"
    wm = vf.WedgeModel.load(vf.WEDGE) if has_f5nd else None
    lc_t = lc if (has_f5nd and np.isfinite(t_bprp)) else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        af_base, dropped, fld = vf.fit_with_target_zclip(
            field, wedge_mode, wm, rv_kms=rv,
            latcol_model=lc_t, target_color=t_bprp if lc_t else None)
    np_ = sc.target_normal_points(fld)
    plx0, splx0 = _plx(af_base)
    gz = lambda p, s: float((p - entry["gaia_plx_mas"])  # noqa: E731
                            / np.hypot(s, entry["gaia_plx_err_mas"]))
    rec = dict(
        name=entry["name"], wedge=wedge_mode,
        gaia_ruwe=entry["gaia_ruwe"], gaia_g=entry["gaia_g"],
        gaia_plx=entry["gaia_plx_mas"], gaia_sig=entry["gaia_plx_err_mas"],
        n_normal_points=int(np_.time_mjd_utc.size),
        base=dict(pi_mas=plx0, sigma_mas=splx0,
                  chi2red=float(af_base.chi2red), z_gaia=gz(plx0, splx0)),
    )
    if committed is not None:
        rec["committed_pi_mas"] = committed["pi_mas"]
        if abs(plx0 - committed["pi_mas"]) > 1e-6:
            rec["replication_warning"] = (
                f"pi {plx0:.6f} != committed {committed['pi_mas']:.6f}")

    base_kwargs = fit_kwargs(fld, entry["name"], wedge_mode, wm,
                             priced_wedge=False, lc=lc_t, t_bprp=t_bprp)

    # (i) degeneracy metric: probe refit with free-scale family blocks
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        af_probe = sc.fit_target_astrometry(
            fld, rv_kms=rv,
            extra_np_cov=family_blocks(np_, (TAU_PROBE_MAS, TAU_PROBE_MAS)),
            **base_kwargs)
    _, splx_probe = _plx(af_probe)
    d_fam = float(1.0 - (splx0 / splx_probe) ** 2)
    n_fam = int(np.unique(np.round(np_.roll_v3 / vf.ROLL_FAMILY_DEG)).size)
    rec["sigma_probe_mas"] = splx_probe
    rec["d_fam"] = round(d_fam, 4)
    rec["n_families"] = n_fam
    rec["triggered"] = bool(n_fam == 2 and d_fam >= D_FAM_TRIGGER)

    # (ii) z-blind tau: PM channel (primary) + residual channel (secondary)
    gpm = (float(gaia["pmra"][gi]), float(gaia["pmdec"][gi]))
    if np.all(np.isfinite(gpm)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            af_pin = sc.fit_target_astrometry(
                fld, rv_kms=rv,
                pm_prior=(np.asarray(gpm), np.array([PM_PIN_SIG, PM_PIN_SIG])),
                **base_kwargs)
        rec["pm_pinned_chi2red"] = float(af_pin.chi2red)
        rec["family_tau_res"] = family_tau_target(af_pin, np_)
        rec["family_tau_pm"] = pm_channel_tau(fld, np_, rv, gpm, af_base,
                                              base_kwargs)
    else:
        rec["family_tau_res"] = dict(tau_mas=[0.0, 0.0], error="no Gaia PM")
        rec["family_tau_pm"] = dict(tau_mas=[0.0, 0.0], error="no Gaia PM")
    tau = [round(float(np.hypot(rec["family_tau_pm"]["tau_mas"][ax],
                                rec["family_tau_res"]["tau_mas"][ax])), 2)
           for ax in (0, 1)]
    rec["tau_mas"] = tau

    # (iii) family-priced refit (recorded for every field with tau > 0;
    # the RULE applies it only when triggered)
    if max(tau) > 0.0:
        for tag, priced_wedge in (("family_priced", False),
                                  ("family_priced_wpriced", has_f5nd)):
            if tag.endswith("wpriced") and not has_f5nd:
                continue
            kw = fit_kwargs(fld, entry["name"], wedge_mode, wm,
                            priced_wedge=priced_wedge, lc=lc_t, t_bprp=t_bprp)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                af_p = sc.fit_target_astrometry(
                    fld, rv_kms=rv, extra_np_cov=family_blocks(np_, tau), **kw)
            p, s = _plx(af_p)
            rec[tag] = dict(pi_mas=p, sigma_mas=s, chi2red=float(af_p.chi2red),
                            z_gaia=gz(p, s))
    # rule-(iii)-only refit on F5ND fields (cross-check of the
    # crossfilter_offset.json numbers)
    if has_f5nd and priced_wedge_prior(entry["name"]) is not None:
        kw = fit_kwargs(fld, entry["name"], wedge_mode, wm, priced_wedge=True,
                        lc=lc_t, t_bprp=t_bprp)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            af_w = sc.fit_target_astrometry(fld, rv_kms=rv, **kw)
        p, s = _plx(af_w)
        rec["wedge_priced"] = dict(pi_mas=p, sigma_mas=s,
                                   chi2red=float(af_w.chi2red), z_gaia=gz(p, s))
    return rec


def main() -> None:
    warnings.simplefilter("ignore")
    cfg = vf.load_config()
    sel = {a for a in sys.argv[1:] if not a.startswith("--")}
    entries = cfg["entries"]
    if sel:
        entries = [e for e in entries
                   if e["field"] in sel or e["name"].lower().replace(" ", "_") in sel]
    rows = list(json.loads(OUT.read_text())["fields"]) if (
        OUT.is_file() and sel and "--fresh" not in sys.argv) else []
    done = {r["name"] for r in rows}
    for e in entries:
        rd = vf.raw_dir(e)
        if not rd.is_dir() or not any(rd.iterdir()):
            print(f"{e['name']:<12s} SKIP (no raw data)")
            continue
        try:
            rec = run_entry(e, cfg)
        except Exception as exc:  # noqa: BLE001 -- survey sweep, record and go on
            print(f"{e['name']:<12s} FAILED: {type(exc).__name__}: {exc}")
            continue
        rows = [r for r in rows if r["name"] != rec["name"]]
        rows.append(rec)
        done.add(rec["name"])
        t = rec["tau_mas"]
        fp = rec.get("family_priced")
        print(f"{rec['name']:<12s} nfam {rec['n_families']} "
              f"D_fam {rec['d_fam']:5.3f} "
              f"{'TRIG' if rec['triggered'] else '    '}  "
              f"tau ({t[0]:4.1f},{t[1]:4.1f})  "
              f"z {rec['base']['z_gaia']:+5.2f}"
              + (f" -> priced {fp['z_gaia']:+5.2f} "
                 f"(sigma {rec['base']['sigma_mas']:.3f} -> {fp['sigma_mas']:.3f})"
                 if fp else "")
              + ("  REPL-WARN" if "replication_warning" in rec else ""))
    rows.sort(key=lambda r: -r["d_fam"])
    OUT.write_text(json.dumps(dict(
        tau_probe_mas=TAU_PROBE_MAS, d_fam_trigger=D_FAM_TRIGGER,
        pm_pin_sig_mas_yr=PM_PIN_SIG, fields=rows), indent=1))
    print(f"wrote {OUT} ({len(rows)} fields)")


if __name__ == "__main__":
    main()
