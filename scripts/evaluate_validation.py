#!/usr/bin/env python
"""Parallax validation against Gaia DR4: apply validation/error_rules.md and report.

Reads validation/results/*.json (scripts/validate_field.py --all),
validation/crossfilter_offset.json and validation/error_terms.json; writes
validation/summary.json, validation/README_table.md and
docs/figures/parallax_validation.png.  Deterministic given its inputs.

Usage:  python scripts/evaluate_validation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2, norm

REPO = Path(__file__).resolve().parents[1]
VAL = REPO / "validation"

RUWE_MAX = 1.4
#: data-level exclusions: the published reduction of the same raw data misses
#: Gaia the same way, so the offset is not in this pipeline (error_rules.md)
EXCLUDED = {
    "HD 84937": "published FGS reduction of the same data is offset the same way",
    "HP Lib": "published FGS reduction of the same data is offset the same way; "
              "photocentre drift of the accretion disk",
}
#: targets whose photocentre is expected to move; priced at the measured
#: residual-channel scale when it is non-zero
PHOTOCENTRE = {
    "AM CVn": "helium cataclysmic variable", "CR Boo": "helium cataclysmic variable",
    "GP Com": "helium cataclysmic variable", "X Sgr": "spectroscopic binary, P = 507 d",
    "P3063": "photocentre motion detected in the FGS data",
}


def load(name: str) -> dict:
    return {r["name"]: r for r in json.loads((VAL / name).read_text())["fields"]}


def final_fit(d: dict, terms: dict, wedge: dict) -> tuple[dict, str]:
    """Pre-set choice of fit for one star: family pricing, then the recalibrated
    F5ND wedge prior, then the plain production fit."""
    t = terms.get(d["name"])
    if t is not None and max(t["tau_mas"]) > 0:
        fam = t.get("family_priced_wpriced") or t.get("family_priced")
        if t["triggered"]:
            return fam, "family offsets priced"
        if d["name"] in PHOTOCENTRE:
            return fam, "photocentre motion priced"
    if d["wedge"] == "model" and "recal" in wedge.get(d["name"], {}):
        return wedge[d["name"]]["recal"], "recalibrated cross-filter prior"
    return d, "production" if not d.get("accelerating_references") else "accelerating reference stars used"


def star_row(d: dict, terms: dict, wedge: dict) -> dict:
    fit, how = final_fit(d, terms, wedge)
    sig = fit["sigma_mas"] * max(1.0, fit["chi2red"]) ** 0.5
    return dict(
        name=d["name"], treatment=how, wedge=d["wedge"], gaia_ruwe=d["gaia_ruwe"],
        pi_mas=fit["pi_mas"], sigma_fit_mas=fit["sigma_mas"], sigma_mas=sig,
        chi2red=fit["chi2red"], gaia_mas=d["gaia_plx"], gaia_sigma_mas=d["gaia_sig"],
        published_mas=d["pi_pub"], published_sigma_mas=d["sig_pub"],
        z=(fit["pi_mas"] - d["gaia_plx"]) / np.hypot(sig, d["gaia_sig"]),
        z_published=(d["pi_pub"] - d["gaia_plx"]) / np.hypot(d["sig_pub"], d["gaia_sig"]))


def stats(rows: list[dict], z: str, pi: str) -> dict:
    zz = np.array([r[z] for r in rows])
    dd = np.array([r[pi] - r["gaia_mas"] for r in rows])
    return dict(n=len(rows), mean_z=float(zz.mean()), std_z=float(zz.std(ddof=1)),
                rms_diff_mas=float(np.sqrt(np.mean(dd**2))),
                median_abs_diff_mas=float(np.median(np.abs(dd))))


def criteria(rows: list[dict]) -> dict:
    """The five pre-set consistency criteria (error_rules.md)."""
    z = np.array([r["z"] for r in rows])
    n = z.size
    lo, hi = (float((chi2.ppf(q, n - 1) / (n - 1)) ** 0.5) for q in (0.02275, 0.97725))
    std = float(z.std(ddof=1))
    out = dict(C1_mean=dict(value=float(z.mean()), limit=0.25, ok=bool(abs(z.mean()) <= 0.25)),
               C2_std=dict(value=std, band=[lo, hi], ok=bool(lo <= std <= hi)))
    subs = {}
    for w in ("model", "none"):
        zz = np.array([r["z"] for r in rows if r["wedge"] == w])
        subs[w] = dict(n=zz.size, mean=float(zz.mean()), limit=2 / zz.size**0.5,
                       ok=bool(abs(zz.mean()) <= 2 / zz.size**0.5))
    out["C3_subsamples"] = dict(**subs, ok=all(s["ok"] for s in subs.values()))
    cov = []
    for k in (1, 2, 3):
        got = int((np.abs(z) < k).sum())
        p = float(binomtest(got, n, 1 - 2 * norm.sf(k)).pvalue)
        cov.append(dict(sigma=k, within=got, p=p, ok=p >= 0.0455))
    out["C4_coverage"] = dict(levels=cov, ok=all(c["ok"] for c in cov))
    p = 2 * norm.sf(np.abs(z))  # Benjamini-Hochberg at 5 %
    order = np.argsort(p)
    hit = np.flatnonzero(p[order] <= 0.05 * np.arange(1, n + 1) / n)
    rej = [rows[i]["name"] for i in order[: hit.max() + 1]] if hit.size else []
    out["C5_fdr"] = dict(rejected=rej, ok=not rej)
    return out


def main() -> None:
    cfg = json.loads((VAL / "fields.json").read_text())
    terms, wedge = load("error_terms.json"), load("crossfilter_offset.json")
    sample, excluded, unusable, failed = [], [], [], []
    for e in sorted(cfg["entries"], key=lambda e: e["name"].lower()):
        slug = e["field"] if e["field"] != "pleiades" else e["name"].lower()
        f = VAL / "results" / f"{slug}.json"
        if not f.is_file():
            failed.append(dict(name=e["name"], reason="too few usable reference stars for a plate solution"))
            continue
        d = json.loads(f.read_text())
        if d["gaia_plx"] is None or not np.isfinite(d["gaia_plx"]):
            failed.append(dict(name=d["name"], reason="no single-star parallax in Gaia DR4"))
            continue
        row = star_row(d, terms, wedge)
        if d["sigma_mas"] > d["gaia_plx"]:
            unusable.append(dict(row, reason="no usable result: error larger than the parallax"))
        elif not np.isfinite(d["gaia_ruwe"]):
            row["gaia_ruwe"] = None
            excluded.append(dict(row, reason="not a single-star solution in Gaia DR4"))
        elif d["gaia_ruwe"] > RUWE_MAX:
            excluded.append(dict(row, reason=f"Gaia DR4 RUWE {d['gaia_ruwe']:.2f} > {RUWE_MAX}"))
        elif d["name"] in EXCLUDED:
            excluded.append(dict(row, reason=EXCLUDED[d["name"]]))
        else:
            sample.append(row)
    crit = criteria(sample)
    out = dict(
        reference="Gaia DR4", sample=sample, excluded=excluded, unusable=unusable, failed=failed,
        this_work=stats(sample, "z", "pi_mas"),
        published=stats(sample, "z_published", "published_mas"),
        criteria=crit, all_criteria_met=all(c["ok"] for c in crit.values()))
    (VAL / "summary.json").write_text(json.dumps(out, indent=1) + "\n")

    L = ["| Star | This pipeline (mas) | Published FGS (mas) | Gaia DR4 (mas) | z, this pipeline | z, published |",
         "|---|---|---|---|---|---|"]
    fmt = lambda r: (f"| {r['name']} | {r['pi_mas']:.2f} ± {r['sigma_mas']:.2f} | "  # noqa: E731
                     f"{r['published_mas']:.2f} ± {r['published_sigma_mas']:.2f} | "
                     f"{r['gaia_mas']:.3f} ± {r['gaia_sigma_mas']:.3f} | {r['z']:+.2f} | {r['z_published']:+.2f} |")
    L += [fmt(r) for r in sample]
    L += ["", "Reduced but left out of the statistics:", "",
          "| Star | This pipeline (mas) | Published FGS (mas) | Gaia DR4 (mas) | z, this pipeline | z, published | Why |",
          "|---|---|---|---|---|---|---|"]
    L += [fmt(r) + f" {r['reason']} |" for r in excluded + unusable]
    L += ["", "No comparison possible:", ""] + [f"- **{r['name']}**: {r['reason']}" for r in failed]
    (VAL / "README_table.md").write_text("\n".join(L) + "\n")

    for k in ("this_work", "published"):
        print(k, out[k])
    for k, c in crit.items():
        print(k, "ok" if c["ok"] else "MISSED", {a: b for a, b in c.items() if a != "ok"})
    figure(out)


def figure(out: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = out["sample"][::-1]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.6), sharey=True)
    panels = (("Error in units of its own uncertainty (z)", "z", "z_published", None),
              ("Difference from Gaia DR4 (mas)", "pi_mas", "published_mas", "gaia_mas"))
    for ax, (label, a, b, ref) in zip(axes, panels):
        ax.axvline(0, color="0.35", lw=1)
        if ref is None:
            ax.axvspan(-1, 1, color="0.93", zorder=0)
        for key, sig, dy, color, mark, name in (
                (a, "sigma_mas", 0.13, "#1b6ca8", "o", "This pipeline"),
                (b, "published_sigma_mas", -0.13, "#c4622d", "s", "Published FGS")):
            v = np.array([r[key] - (r[ref] if ref else 0.0) for r in rows])
            err = np.array([r[sig] for r in rows]) if ref else None
            ax.errorbar(v, y + dy, xerr=err, fmt=mark, color=color, ms=5, lw=1.1, label=name)
        ax.set_xlabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, [r["name"] for r in rows])
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.02, 1.09), ncol=2, frameon=False)
    dest = REPO / "docs/figures"
    dest.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest / "parallax_validation.png", dpi=160)


if __name__ == "__main__":
    main()
