#!/usr/bin/env python
"""Cross-filter (F5ND) wedge offsets of the bright validation fields.

Bright targets are observed through the F5ND attenuator while their references
use F583W, so a wedge error at the science spot goes straight into parallax.
For every F5ND field, on the same reduction as scripts/validate_field.py, this
script measures

  1. a prior-free wedge (``fit_target_astrometry(wedge="fit")``) at the target
     spot and the parallax it implies;
  2. a leave-one-out recalibrated wedge prior per field from the *other* fields'
     free wedges (``loo_priors``), with the between-field scatter tau;
  3. the parallax under that prior (``recal``) and under the frozen prior widened
     by tau without a mean shift (``priced``).

No target's Gaia parallax enters any prior.  ``recal`` is rule (iii) of
validation/error_rules.md.  Writes validation/crossfilter_offset.json.

Usage:  python scripts/measure_crossfilter_offset.py [--analyze-only]
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import validate_field as vf  # noqa: E402
from picklefgs import science as sc  # noqa: E402
from picklefgs.crossfilter import WedgeModel  # noqa: E402
from picklefgs.latcol import LatColModel  # noqa: E402

OUT = REPO / "validation/crossfilter_offset.json"
RESULTS = vf.RESULTS

CEPHEIDS = {"beta Dor", "ell Car", "FF Aql", "RT Aur", "T Vul",
            "W Sgr", "X Sgr", "Y Sgr", "zeta Gem"}
#: wedge-calibration sample hull (products/fgs1r_crossfilter_wedge_v1.npz
#: provenance): x in [-396, 405], y in [613, 751] arcsec.
CAL_Y = (613.3, 751.2)
CAL_X = (-395.7, 404.6)


def f5nd_entries(cfg: dict) -> list[dict]:
    """Config entries whose committed survey result ran wedge='model'."""
    out = []
    for e in cfg["entries"]:
        f = RESULTS / f"{vf.result_slug(e)}.json"
        if f.is_file() and json.loads(f.read_text()).get("wedge") == "model":
            out.append((e, json.loads(f.read_text())))
    return out


def fit_params(af, gaia_plx, gaia_sig):
    p = dict(zip(af.param_names, af.params))
    s = dict(zip(af.param_names, np.sqrt(np.diag(af.cov))))
    out = dict(pi_mas=float(p["parallax_mas"]),
               sigma_mas=float(s["parallax_mas"]),
               chi2red=float(af.chi2red))
    out["z_gaia"] = float((out["pi_mas"] - gaia_plx)
                          / np.hypot(out["sigma_mas"], gaia_sig))
    if "wedge_x_mas" in p:
        out["wedge_mas"] = [float(p["wedge_x_mas"]), float(p["wedge_y_mas"])]
        out["wedge_sig_mas"] = [float(s["wedge_x_mas"]), float(s["wedge_y_mas"])]
        i = af.param_names.index("parallax_mas")
        jx = af.param_names.index("wedge_x_mas")
        jy = af.param_names.index("wedge_y_mas")
        # pi <-> wedge degeneracy diagnostic: |corr| -> 1 on phase-locked
        # two-family designs (the class the prior binds hardest)
        out["corr_pi_wedge"] = [
            float(af.cov[i, jx] / np.sqrt(af.cov[i, i] * af.cov[jx, jx])),
            float(af.cov[i, jy] / np.sqrt(af.cov[i, i] * af.cov[jy, jy]))]
    return out


def run_fields() -> tuple[list[dict], list]:
    cfg = vf.load_config()
    wm = WedgeModel.load(vf.WEDGE)
    lc = LatColModel.load(vf.LATCOL)
    rows, keep = [], []
    for entry, committed in f5nd_entries(cfg):
        name = entry["name"]
        print(f"-- {name}", flush=True)
        red = vf.reduce_entry(entry, cfg)
        field, exps, rv, t_bprp = red["field"], red["exps"], red["rv"], red["bp_rp"]
        lc_t = lc if np.isfinite(t_bprp) else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            af_model, dropped, fld = vf.fit_with_target_zclip(
                field, "model", wm, rv_kms=rv,
                latcol_model=lc_t, target_color=t_bprp if lc_t else None)
            af_free = sc.fit_target_astrometry(fld, wedge="fit", rv_kms=rv)
            af_none = sc.fit_target_astrometry(fld, wedge="none", rv_kms=rv)
        tr = fld.role == "target"
        spot = [float(np.mean(fld.ds.x[tr])), float(np.mean(fld.ds.y[tr]))]
        prior_m, prior_s = wm.at(*spot)
        # the target-side lateral-color displacement rides the wedge prior
        # (100% degenerate with it) -- bake the shift into the stored prior
        # so every downstream consumer (LOO deltas, priced/recal replays,
        # drag pulls, the rule-iii prior) is latcol-consistent and nothing
        # double-counts
        lc_shift = None
        if lc_t is not None:
            lc_mu, lc_sig = lc.at(t_bprp, f5nd=True)
            prior_m = np.asarray(prior_m, float) + lc_mu
            prior_s = np.hypot(np.asarray(prior_s, float), lc_sig)
            lc_shift = dict(target_bp_rp=round(t_bprp, 3),
                            shift_mas=[round(float(v), 3) for v in lc_mu],
                            shift_sig_mas=[round(float(v), 3) for v in lc_sig])
        # F5ND witness candidates: non-target F5ND exposures in the census
        wit = sorted({e.targname for e in exps
                      if e.role == "wedge" and e.filter == "F5ND"})
        # Gaia-anchored witness wedge where available (e.g. zeta Gem's ZG-8):
        # a target-independent, prior-free wedge measurement at the
        # science spot -- the sharpest mechanism discriminator
        witness = None
        if (fld.role == "wedge").any():
            try:
                w_m, w_s, w_per = sc.wedge_witness(fld)
                witness = dict(wedge_mas=[float(v) for v in w_m],
                               sigma_mas=[float(v) for v in w_s],
                               n_exposures=int(w_per.shape[0]))
            except Exception as exc:  # noqa: BLE001 -- diagnostic, record
                witness = dict(error=f"{type(exc).__name__}: {exc}")
        r = dict(
            name=name,
            cepheid=name in CEPHEIDS,
            gaia_g=entry["gaia_g"], gaia_ruwe=entry["gaia_ruwe"],
            gaia_plx=entry["gaia_plx_mas"], gaia_sig=entry["gaia_plx_err_mas"],
            spot_arcsec=spot,
            extrap_y_arcsec=float(max(0.0, CAL_Y[0] - spot[1],
                                      spot[1] - CAL_Y[1])),
            extrap_x_arcsec=float(max(0.0, CAL_X[0] - spot[0],
                                      spot[0] - CAL_X[1])),
            wedge_prior_mas=[float(v) for v in prior_m],
            wedge_prior_sig_mas=[float(v) for v in prior_s],
            latcol=lc_shift,
            gate2_dropped=dropped,
            model=fit_params(af_model, entry["gaia_plx_mas"],
                             entry["gaia_plx_err_mas"]),
            free=fit_params(af_free, entry["gaia_plx_mas"],
                            entry["gaia_plx_err_mas"]),
            none=fit_params(af_none, entry["gaia_plx_mas"],
                            entry["gaia_plx_err_mas"]),
            committed_z=committed["z_gaia"],
            f5nd_witness_targnames=wit,
            witness_wedge=witness,
        )
        # replication guard: same code path + caches as the survey
        if abs(r["model"]["pi_mas"] - committed["pi_mas"]) > 1e-6:
            r["replication_warning"] = (
                f"pi {r['model']['pi_mas']:.6f} != committed "
                f"{committed['pi_mas']:.6f}")
            print(f"   WARNING: {r['replication_warning']}")
        rows.append(r)
        keep.append((fld, rv))
        print(f"   spot ({spot[0]:+7.1f}, {spot[1]:6.1f})  "
              f"extrap_y {r['extrap_y_arcsec']:5.1f}\"  "
              f"z model {r['model']['z_gaia']:+5.2f}  "
              f"free {r['free']['z_gaia']:+5.2f}  "
              f"none {r['none']['z_gaia']:+5.2f}")
    return rows, keep


def wmean(vals, sigs):
    w = 1.0 / np.asarray(sigs, float) ** 2
    v = np.asarray(vals, float)
    return float((w * v).sum() / w.sum()), float(w.sum() ** -0.5)


def dl_tau(vals, sigs):
    """DerSimonian-Laird between-field scatter tau of measurements
    vals +/- sigs (random-effects heterogeneity)."""
    v, s = np.asarray(vals, float), np.asarray(sigs, float)
    w = 1.0 / s**2
    mu = (w * v).sum() / w.sum()
    q = float((w * (v - mu) ** 2).sum())
    denom = w.sum() - (w**2).sum() / w.sum()
    return float(np.sqrt(max(0.0, (q - (len(v) - 1)) / denom))), q


#: identifiability cut for "the free wedge measures the wedge here":
#: sigma(w_free) below this on the axis [mas], and the free fit itself
#: non-degenerate (T Vul's free solve is rank-deficient -> sigma_pi 2e16;
#: its small axis-marginals are numerical, not measurements)
IDENT_SIG_MAS = 2.0
IDENT_SIGPI_MAX = 100.0


def identified(r: dict, ax: int) -> bool:
    return (r["free"]["wedge_sig_mas"][ax] <= IDENT_SIG_MAS
            and r["free"]["sigma_mas"] < IDENT_SIGPI_MAX)


def loo_priors(rows: list[dict]) -> list[dict]:
    """Leave-one-out recalibrated wedge prior per field, z-blind.

    Per axis, in Delta = (w_free - frozen-prior-at-spot) space: the frozen
    wedge model is one pseudo-measurement (Delta = 0 +/- prior sigma, floors
    included), the *other* fields' identified free wedges are the rest;
    DL between-field scatter tau enters both the combination weights and
    the new field's own deviation.  Nothing here sees any target's Gaia
    parallax: the free-wedge fits are Gaia-blind on the target.
    """
    out = []
    for i, r in enumerate(rows):
        prior = dict(mean=[0.0, 0.0], sig=[0.0, 0.0], tau=[0.0, 0.0],
                     n_used=[0, 0])
        for ax in (0, 1):
            d = [0.0]
            s = [rows[i]["wedge_prior_sig_mas"][ax]]
            for j, rj in enumerate(rows):
                if j == i or not identified(rj, ax):
                    continue
                d.append(rj["free"]["wedge_mas"][ax] - rj["wedge_prior_mas"][ax])
                s.append(rj["free"]["wedge_sig_mas"][ax])
            tau, _ = dl_tau(d, s) if len(d) > 2 else (0.0, 0.0)
            se = np.hypot(np.asarray(s), tau)
            mu, sm = wmean(d, se)
            prior["mean"][ax] = r["wedge_prior_mas"][ax] + mu
            prior["sig"][ax] = float(np.hypot(sm, tau))
            prior["tau"][ax] = tau
            prior["n_used"][ax] = len(d) - 1
        out.append(prior)
    return out


def replay_scenarios(rows: list[dict], keep: list) -> None:
    """Fix-scenario replays on the retained post-gate fields (adds
    'recal' and 'priced' fit blocks to each row).

    recal : LOO recalibrated prior (mean shifted by the other fields'
            Gaia-blind free-wedge common mode; sigma carries tau).
    priced: pricing only -- frozen wedge mean, sigma inflated by the same
            tau (the conservative variant: no mean shift).
    """
    pri = loo_priors(rows)
    for r, (fld, rv), p in zip(rows, keep, pri):
        r["loo_prior"] = p
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tag, mean in (("recal", p["mean"]), ("priced", r["wedge_prior_mas"])):
                sig = [float(np.hypot(r["wedge_prior_sig_mas"][ax], p["tau"][ax]))
                       for ax in (0, 1)] if tag == "priced" else p["sig"]
                af = sc.fit_target_astrometry(
                    fld, wedge="prior",
                    wedge_prior=(np.asarray(mean), np.asarray(sig)),
                    rv_kms=rv)
                r[tag] = fit_params(af, r["gaia_plx"], r["gaia_sig"])


def analyze(rows: list[dict]) -> dict:
    stats: dict = {}

    def zs(key, sub=None):
        rr = [r for r in rows if sub is None or sub(r)]
        return np.array([r[key]["z_gaia"] for r in rr])

    def mstat(z):
        return dict(n=len(z), mean=float(z.mean()),
                    sem=float(z.std(ddof=1) / np.sqrt(len(z))),
                    std=float(z.std(ddof=1)))

    clean = lambda r: r["gaia_ruwe"] <= 1.4  # noqa: E731
    for key in ("model", "free", "none", "recal", "priced"):
        if key not in rows[0]:
            continue
        stats[f"z_{key}_all"] = mstat(zs(key))
        stats[f"z_{key}_clean"] = mstat(zs(key, clean))
    # discriminator 1: spatial trend vs detector y / extrapolation distance
    z = zs("model")
    yy = np.array([r["spot_arcsec"][1] for r in rows])
    ey = np.array([r["extrap_y_arcsec"] for r in rows])
    gg = np.array([r["gaia_g"] for r in rows])
    for label, x in (("spot_y", yy), ("extrap_y", ey), ("gaia_g", gg)):
        rho, p = spearmanr(x, z)
        stats[f"spearman_z_vs_{label}"] = dict(rho=float(rho), p=float(p))
    # discriminator 2: free-wedge minus model-prior, per axis (weighted)
    for ax, axname in ((0, "x"), (1, "y")):
        d = [r["free"]["wedge_mas"][ax] - r["wedge_prior_mas"][ax]
             for r in rows]
        s = [np.hypot(r["free"]["wedge_sig_mas"][ax],
                      r["wedge_prior_sig_mas"][ax]) for r in rows]
        m, sm = wmean(d, s)
        stats[f"dwedge_free_minus_prior_{axname}"] = dict(
            wmean_mas=m, sig_mas=sm, z=m / sm)
    # discriminator 3: posterior drag under the production prior
    for ax, axname in ((0, "x"), (1, "y")):
        pulls = np.array([
            (r["model"]["wedge_mas"][ax] - r["wedge_prior_mas"][ax])
            / r["wedge_prior_sig_mas"][ax] for r in rows])
        stats[f"drag_pull_{axname}"] = mstat(pulls)
    # discriminator 4: Cepheid vs non-Cepheid
    for key in ("model", "free"):
        stats[f"z_{key}_cepheid"] = mstat(zs(key, lambda r: r["cepheid"]))
        stats[f"z_{key}_noncep"] = mstat(zs(key, lambda r: not r["cepheid"]))
    # population consistency of the Gaia-blind free wedges vs the frozen
    # prior (identified fields only), and Delta-w vs G (bright-star /
    # count-rate mechanism test)
    for ax, axname in ((0, "x"), (1, "y")):
        ident = [r for r in rows if identified(r, ax)]
        d = [r["free"]["wedge_mas"][ax] - r["wedge_prior_mas"][ax]
             for r in ident]
        s = [r["free"]["wedge_sig_mas"][ax] for r in ident]
        sp = [np.hypot(r["free"]["wedge_sig_mas"][ax],
                       r["wedge_prior_sig_mas"][ax]) for r in ident]
        tau, q = dl_tau(d, s)
        pulls = np.asarray(d) / np.asarray(sp)
        stats[f"freewedge_pop_{axname}"] = dict(
            n=len(ident), fields=[r["name"] for r in ident],
            tau_mas=tau, q_vs_prior_sig=float((pulls**2).sum()),
            wmean_delta_mas=list(wmean(d, s)),
            chi2_about_wmean=q, dof=len(ident) - 1)
        g = [r["gaia_g"] for r in ident]
        if len(ident) >= 4:
            rho, p = spearmanr(g, d)
            # weighted straight line Delta = a + b*(G - 4.5), tau in weights
            A = np.vstack([np.ones(len(g)), np.asarray(g) - 4.5]).T
            W = np.diag(1.0 / (np.asarray(s) ** 2 + tau**2))
            cov = np.linalg.inv(A.T @ W @ A)
            ab = cov @ A.T @ W @ np.asarray(d)
            stats[f"dwedge_vs_g_{axname}"] = dict(
                spearman_rho=float(rho), spearman_p=float(p),
                slope_mas_per_mag=float(ab[1]),
                slope_sig=float(np.sqrt(cov[1, 1])),
                intercept_at_g45_mas=float(ab[0]),
                intercept_sig=float(np.sqrt(cov[0, 0])))
    return stats


def main() -> None:
    if "--analyze-only" in sys.argv and OUT.is_file():
        rows = json.loads(OUT.read_text())["fields"]
    else:
        rows, keep = run_fields()
        replay_scenarios(rows, keep)
    stats = analyze(rows)
    OUT.write_text(json.dumps(dict(fields=rows, stats=stats), indent=1))

    print("\n== cross-filter offsets ==")
    print(f"{'field':<12} {'ceph':<5} {'G':>5} {'spot y':>7} "
          f"{'z_mod':>6} {'z_free':>6} {'z_recal':>7} {'z_price':>7}  "
          f"{'w_free (x,y)':>22}  {'prior (x,y)':>14}  {'corr pi,w':>12}")
    for r in sorted(rows, key=lambda r: r["model"]["z_gaia"]):
        wf, wfs = r["free"]["wedge_mas"], r["free"]["wedge_sig_mas"]
        pm = r["wedge_prior_mas"]
        cw = r["free"].get("corr_pi_wedge", [np.nan, np.nan])
        zr = r.get("recal", {}).get("z_gaia", np.nan)
        zp = r.get("priced", {}).get("z_gaia", np.nan)
        print(f"{r['name']:<12} {str(r['cepheid']):<5} {r['gaia_g']:5.2f} "
              f"{r['spot_arcsec'][1]:7.1f} "
              f"{r['model']['z_gaia']:+6.2f} {r['free']['z_gaia']:+6.2f} "
              f"{zr:+7.2f} {zp:+7.2f}  "
              f"({wf[0]:+5.1f}±{wfs[0]:4.1f},{wf[1]:+5.1f}±{wfs[1]:4.1f})  "
              f"({pm[0]:+5.2f},{pm[1]:+5.2f})  "
              f"({cw[0]:+4.2f},{cw[1]:+4.2f})")
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
