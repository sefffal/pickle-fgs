#!/usr/bin/env python
"""Compare the reduced parallaxes with Gaia DR4.

Reads validation/results/*.json (scripts/reduce_field.py); writes validation/summary.json,
validation/README_table.md and docs/figures/parallax_validation.png.

A star counts if it has no companion that moves it measurably (fields/registry.json), Gaia DR4
gives it a single-star solution with RUWE <= 1.4 and its FGS series measures a parallax to better than 10 mas.  Its FGS
error is used as it is: nothing is inflated, and no star is left out for its result.
The five criteria C1-C5 test whether the stated errors are right.

    python scripts/compare_with_gaia.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2, norm

REPO = Path(__file__).resolve().parents[1]
VAL = REPO / "validation"
RUWE_MAX = 1.4
MAX_SIGMA_MAS = 10.0


def star_row(d: dict) -> dict:
    pub = d["pi_pub"] is not None
    return dict(
        name=d["name"], wedge=d["wedge"], gaia_ruwe=d["gaia_ruwe"], pi_mas=d["pi_mas"], sigma_mas=d["sigma_mas"],
        chi2red=d["chi2red"], n_epochs=d["n_epochs"], n_ref_stars=d["n_ref_stars"], gaia_mas=d["gaia_plx"],
        gaia_sigma_mas=d["gaia_sig"], published_mas=d["pi_pub"], published_sigma_mas=d["sig_pub"], measured=d["parallax_measured"],
        z=d["z_gaia"] if d["parallax_measured"] else None,
        z_published=(d["pi_pub"] - d["gaia_plx"]) / np.hypot(d["sig_pub"], d["gaia_sig"]) if pub else None)


def stats(rows: list[dict], z: str, pi: str) -> dict:
    rows = [r for r in rows if r[z] is not None]
    zz = np.array([r[z] for r in rows])
    dd = np.array([r[pi] - r["gaia_mas"] for r in rows])
    return dict(n=len(rows), mean_z=float(zz.mean()), std_z=float(zz.std(ddof=1)),
                rms_diff_mas=float(np.sqrt(np.mean(dd**2))),
                median_abs_diff_mas=float(np.median(np.abs(dd))))


def criteria(rows: list[dict]) -> dict:
    """The five pre-set consistency criteria."""
    z = np.array([r["z"] for r in rows])
    n = z.size
    lo, hi = (float((chi2.ppf(q, n - 1) / (n - 1)) ** 0.5) for q in (0.02275, 0.97725))
    std = float(z.std(ddof=1))
    out = dict(C1_mean=dict(value=float(z.mean()), limit=0.25, ok=bool(abs(z.mean()) <= 0.25)),
               C2_std=dict(value=std, band=[lo, hi], ok=bool(lo <= std <= hi)))
    subs = {}
    for w in (True, False):
        zz = np.array([r["z"] for r in rows if r["wedge"] == w])
        subs["F5ND" if w else "F583W"] = dict(n=zz.size, mean=float(zz.mean()), limit=2 / zz.size**0.5,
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


def why_not(d: dict) -> str | None:
    """Reason a reduced star cannot be scored against Gaia, or None."""
    if d["companion"]:
        return f"moves on an orbit: {d['companion']}"
    if d["gaia_solution"] != "all_source_astrometry" or not np.isfinite(d["gaia_ruwe"]):
        return "not a single-star solution in Gaia DR4"
    if d["gaia_ruwe"] > RUWE_MAX:
        return f"Gaia DR4 RUWE {d['gaia_ruwe']:.2f} > {RUWE_MAX}"
    if not d["parallax_measured"] or d["sigma_mas"] > MAX_SIGMA_MAS:
        return "too few epochs for a useful parallax"
    return "a reference star does not repeat" if d["implausible"] else None


def table(rows: list[dict], last: str = "") -> list[str]:
    cols = ["Star", "This pipeline (mas)", "Published FGS (mas)", "Gaia DR4 (mas)", "z, this pipeline", "z, published"]
    out = ["| " + " | ".join(cols + ([last] if last else [])) + " |", "|---" * (len(cols) + bool(last)) + "|"]
    for r in rows:
        pub = r["published_mas"] is not None
        gaia = np.isfinite(r["gaia_mas"])
        out.append("| " + " | ".join(
            [r["name"], f"{r['pi_mas']:.2f} ± {r['sigma_mas']:.2f}" if r["measured"] else "not measured",
             f"{r['published_mas']:.2f} ± {r['published_sigma_mas']:.2f}" if pub else "",
             f"{r['gaia_mas']:.3f} ± {r['gaia_sigma_mas']:.3f}" if gaia else "none",
             f"{r['z']:+.2f}" if gaia and r["measured"] else "", f"{r['z_published']:+.2f}" if pub and gaia else ""]
            + ([r["reason"]] if last else [])) + " |")
    return out


def main() -> None:
    sample, excluded, failed = [], [], []
    for f in sorted((VAL / "results").glob("*.json")):
        d = json.loads(f.read_text())
        if "error" in d:
            failed.append(dict(name=d["name"], reason=d["error"]))
        elif why := why_not(d):
            excluded.append(dict(star_row(d), reason=why))
        else:
            sample.append(star_row(d))
    sample.sort(key=lambda r: r["name"].lower())
    crit = criteria(sample)
    out = dict(reference="Gaia DR4", this_work=stats(sample, "z", "pi_mas"),
               this_work_published_stars=stats([r for r in sample if r["published_mas"] is not None], "z", "pi_mas"),
               published=stats(sample, "z_published", "published_mas"), criteria=crit, sample=sample,
               excluded=excluded, failed=failed)
    (VAL / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = table(sample) + ["", "Reduced but not scored:", ""] + table(excluded, "Why")
    if failed:
        lines += ["", "Not reduced:", ""] + [f"- **{r['name']}**: {r['reason']}" for r in failed]
    (VAL / "README_table.md").write_text("\n".join(lines) + "\n")
    for k in ("this_work", "this_work_published_stars", "published"):
        print(k, out[k])
    for k, c in crit.items():
        print(k, "ok" if c["ok"] else "MISSED", {a: b for a, b in c.items() if a != "ok"})
    figure(out)


def figure(out: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in out["sample"] if r["published_mas"] is not None][::-1]
    y = np.arange(len(rows))
    height = 1.0 + 0.2 * len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, height), sharey=True, layout="constrained")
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
    axes[0].set_ylim(-0.7, len(rows) - 0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    dest = REPO / "docs/figures"
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / "parallax_validation.png", dpi=160)


if __name__ == "__main__":
    main()
