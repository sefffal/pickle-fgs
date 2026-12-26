"""Where the error of one epoch comes from, for all 114 released stars and for six of them in detail.

Reads data/solver_survey.json; if that is missing, solver_survey.py makes it (about 10 minutes)."""

import json

from solver_survey import OUT, survey
from style import *

ORBIT, SEASON, FAMILY, ALL, PART = "#b7d3f2", "#74aae6", "#2a78d6", "#123f78", "#b9b7ae"  # the shades of fig_model; gray: partly shared
ROWS = [
    ("places of the reference stars", ["catalogue offsets"], ALL),
    ("offset of the bright-star filter", ["filter, offset", "filter, color"], ALL),
    ("color and brightness terms", ["star terms"], ALL),
    ("distortion at the target", ["target, distortion"], FAMILY),
    ("distortion at the references, plate shape", ["references, distortion", "plate shape"], FAMILY),
    ("star-selector model", ["star selectors"], PART),
    ("target: shift of a season", ["target, per season"], SEASON),
    ("references, plate shape: shift of a season", ["references, per season", "plate shape, per season"], SEASON),
    ("target: scatter between orbits", ["target, per orbit", "target jitter"], ORBIT),
    ("target: scatter between exposures", ["target exposures"], ORBIT),
    ("references: scatter", ["reference exposures", "references, per orbit", "position, rotation, drift"], ORBIT),
]
STARS = [("ru_peg", "RU Peg"), ("rr_lyr", "RR Lyr"), ("ups_and", r"$\upsilon$ And"), ("eps_eri", r"$\epsilon$ Eri"),
         ("gamma_cep", r"$\gamma$ Cep"), ("va622", "vA 622")]


def swarm(v, step, width):
    """Vertical offsets that keep dots of nearly equal (log) size apart."""
    y, seen = np.zeros(v.size), {}
    for i in np.argsort(v):
        k = int(np.log10(v[i]) / step)
        n = seen[k] = seen.get(k, 0) + 1
        y[i] = (n // 2) * (1 if n % 2 else -1)
    return np.clip(y * width, -0.36, 0.36)


def main():
    d = json.loads(OUT.read_text()) if OUT.is_file() else survey()
    var = {name: np.array([np.mean(np.sum([s["var_mas2"][k] for k in keys], 0)) for s in d.values()]) for name, keys, _ in ROWS}
    total = np.sqrt(sum(var.values()))
    std = np.array([np.sqrt(np.mean(np.square(s["sample_std_mas"]))) for s in d.values()])
    se = np.array([np.sqrt(np.mean(np.square(s["sample_se_mas"]))) for s in d.values()])
    print(len(d), "stars; largest departure of the parts from the solver's covariance:", max(max(s["check"]) for s in d.values()))

    fig, ax = plt.subplots(1, 2, figsize=(WIDE, 3.75), width_ratios=[1.75, 1])
    a = ax[0]
    a.set_title("(a)  All 114 stars")
    lines = [(n, np.sqrt(var[n]), c) for n, _, c in ROWS] + [
        ("total error of an epoch", total, INK), ("scatter of the samples in one exposure", std, YELLOW), ("statistical error of their mean", se, YELLOW)]
    y, ticks = 0.0, []
    for j, (name, v, c) in enumerate(lines):
        y += {len(ROWS): 1.35, len(ROWS) + 1: 1.35}.get(j, 1.0)
        ok = v > 0
        med = np.median(v[ok])
        a.plot(v[ok], y + swarm(v[ok], 0.022, 0.085), "o", color=c, ms=2.3, mec="none", alpha=0.55 if c != ORBIT else 0.8, zorder=2)
        a.plot([med] * 2, [y - 0.4, y + 0.4], color=INK, lw=1.6, zorder=4)
        a.text(22, y, f"{med:.2f}" if med < 0.995 else f"{med:.1f}", ha="right", va="center", fontsize=7, color=INK)
        print(f"{name:45s} n {ok.sum():3d}  median {med:.3f}  10-90 % {np.percentile(v[ok], 10):.2f} {np.percentile(v[ok], 90):.2f}  "
              f"share of variance {np.median((v**2 / total**2)[ok]):.2f}" + (" (not a part)" if j > len(ROWS) else ""))
        ticks.append(y)
        if j in (len(ROWS) - 1, len(ROWS)):
            a.axhline(y + 0.68, color=AXIS, lw=0.6)
    a.set(xscale="log", xlim=(0.035, 24), ylim=(y + 0.6, 0.35), yticks=ticks, xlabel="size per axis [mas]",
          xticks=[0.1, 1, 10], xticklabels=["0.1", "1", "10"])
    a.set_yticklabels([n for n, _, _ in lines])
    a.get_yticklabels()[len(ROWS)].set_color(INK)
    a.tick_params(axis="y", length=0)
    a.grid(axis="y", visible=False)
    a.text(22, 0.42, "median", ha="right", va="bottom", fontsize=6.5, color=INK2)

    a = ax[1]
    a.set_title("(b)  Six stars")
    slugs = list(d)
    level = {c: [n for n, _, q in ROWS if q == c] for c in (ALL, FAMILY, SEASON, PART, ORBIT)}
    for j, (slug, name) in enumerate(STARS):
        i, x = slugs.index(slug), 0.0
        for c in (ALL, FAMILY, SEASON, PART, ORBIT):
            w = sum(var[n][i] for n in level[c]) / total[i]  # lengths in proportion to variance; they add up to the error
            a.barh(j, w, left=x, height=0.55, color=c, ec="white", lw=0.8, zorder=2)
            x += w
        a.plot(std[i], j, "D", color=YELLOW, mec="white", mew=0.6, ms=5.5, zorder=5)
        print(f"{name:14s} {total[i]:.2f} mas, samples {std[i]:.2f}", {k: round(float(sum(var[n][i] for n in level[c]) / total[i] ** 2), 2)
              for k, c in (("all", ALL), ("family", FAMILY), ("season", SEASON), ("part", PART), ("orbit", ORBIT))}, "references", d[slug]["n_ref_stars"])
    a.set(yticks=range(len(STARS)), ylim=(len(STARS) + 1.7, -0.6), xlim=(0, None), xlabel="error of one epoch, per axis [mas]")
    a.set_yticklabels([n for _, n in STARS], fontsize=7.5)
    a.tick_params(axis="y", length=0)
    a.grid(axis="y", visible=False)
    x1 = a.get_xlim()[1]
    a.axhspan(len(STARS) - 0.45, len(STARS) + 1.7, color="white", lw=0, zorder=1.5)
    for k, (c, t) in enumerate(((ALL, "shared by all orbits"), (FAMILY, "by a roll family"), (SEASON, "by a season"), (PART, "in part"), (ORBIT, "own to the orbit"))):
        px, py = x1 * (0.03 if k % 2 == 0 else 0.60), len(STARS) - 0.15 + 0.55 * (k // 2)
        a.barh(py, x1 * 0.035, left=px, height=0.32, color=c, zorder=3)
        a.text(px + x1 * 0.055, py, t, va="center", fontsize=6.8, color=INK2)
    a.plot(x1 * 0.0475, len(STARS) + 1.5, "D", color=YELLOW, mec="white", mew=0.6, ms=5)
    a.text(x1 * 0.085, len(STARS) + 1.5, "scatter of the samples in one exposure", va="center", fontsize=6.8, color=INK2)
    save(fig, "error_budget")


if __name__ == "__main__":
    main()
