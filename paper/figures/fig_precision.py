"""What sets the error of one epoch?

(a) Median error of one epoch per axis against magnitude, for the 114 stars, filled by the number of reference stars;
below, the part that comes from the noise of the target's own exposures.  (b) Shares of the variance of one epoch, averaged
over the stars.  The parts follow from the noise widths fitted to each field (validation/results/*.json) and from the
covariance in the released files (release/v1.0).
"""

import json

from astropy.io import fits

from style import *

PARTS = ("star: varies from orbit to orbit", "star: varies from season to season", "star: residual field distortion", "star: noise of its exposures",
         "frame: Gaia places of the references", "frame: orientation and scale", "star-selector calibration")
rows = []
for s in json.loads((REPO / "release/v1.0/index.json").read_text())["stars"]:
    fit = json.loads((REPO / f"validation/results/{s['file'][:-11]}.json").read_text())["hyper"]
    with fits.open(REPO / "release/v1.0" / s["file"]) as h:
        e, head = h["EPOCHS"].data, h[0].header
        total = 0.5 * (e["SIG_X_MAS"] ** 2 + e["SIG_Y_MAS"] ** 2)
        b = np.array(h["OFFSET_DESIGN"].data, float)
        offsets = np.diag(b @ h["OFFSET_COV"].data @ b.T).reshape(-1, 2).mean(1)
    exposure = 0.5 * (fit["tgt_x"] ** 2 + fit["tgt_y"] ** 2) / e["N_EXP"]
    visit = np.full(total.size, 0.5 * (fit["visit_x"] ** 2 + fit["visit_y"] ** 2) + head["TGTJIT"] ** 2)
    season = np.full(total.size, fit["season"] ** 2)
    field = np.full(total.size, fit["static"] ** 2)
    selector = np.full(total.size, 0.5 * (head["SSESIGX"] ** 2 + head["SSESIGY"] ** 2))
    parts = np.stack([visit, season, field, exposure, offsets, np.zeros(total.size), selector])
    parts[5] = np.maximum(total - parts.sum(0), 0)
    rows.append((s["gaia_g"], np.sqrt(np.median(total)), np.sqrt(np.median(exposure)), s["n_reference_stars"], (parts / parts.sum(0)).mean(1)))
g, err, noise, n_ref = (np.array([r[k] for r in rows]) for k in range(4))
share = np.mean([r[4] for r in rows], 0)

fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 4.45), height_ratios=(1.75, 1))
GROUPS = ((2, 3, "white"), (4, 5, "#bcd6f4"), (6, 7, "#2a78d6"), (8, 11, "#123f78"))
for lo, hi, fill in GROUPS:
    k = (n_ref >= lo) & (n_ref <= hi)
    a.plot(g[k], err[k], "o", mfc=fill, mec="#123f78", mew=0.5, ms=4.2, ls="none", zorder=3, label=f"{lo}-{hi}")
a.plot(g, noise, "o", color=MUTED, ms=2.6, mew=0, zorder=2)
a.legend(loc="upper left", ncol=4, title="Number of reference stars", title_fontsize=7, handletextpad=0, columnspacing=0.8,
         bbox_to_anchor=(0.0, 1.01), alignment="left", borderaxespad=0.2)
a.text(2.7, 0.2, "noise of the star's exposures alone", fontsize=7, color=INK2, va="center")
a.text(2.7, 5.6, "full error of one epoch", fontsize=7, va="center")
far = [(r[0], r[1]) for r in rows if r[1] > 4.8]
for (x, y), name, to in zip(sorted(far), ("vA 627", "vA 622", "AM CVn"), ((10.2, 10.2), (12.2, 7.4), (14.9, 5.6))):
    note(a, name, (x, y), to, fontsize=6.5)
a.set(yscale="log", ylim=(0.165, 27), xlim=(2.3, 17.5), xlabel="Gaia G magnitude", ylabel="Error per axis (mas)")
a.set_yticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
a.minorticks_off()
a.set_title("(a) Bright and faint stars are measured alike")

order = np.arange(len(PARTS))[::-1]
colours = [TARGET, TARGET, TARGET, MUTED, REF, REF, AXIS]
b.barh(order, 100 * share, 0.72, color=colours)
for y, name, v in zip(order, PARTS, share):
    b.text(100 * v + 0.8, y, f"{name}, {100 * v:.0f} %", fontsize=7, va="center")
b.set(xlim=(0, 62), xlabel="Share of the variance of one epoch (%)")
b.set_yticks([])
b.grid(False)
b.set_title("(b) What the error consists of")
save(fig, "precision")
print("median error %.2f, exposure noise %.2f; shares" % (np.median(err), np.median(noise)), dict(zip(PARTS, np.round(share, 3))))
for lo, hi, _ in GROUPS:
    k = (n_ref >= lo) & (n_ref <= hi)
    print(lo, hi, k.sum(), "stars, median error %.2f" % np.median(err[k]))
for lo, hi in ((0, 8), (8, 13.5), (13.5, 18)):
    k = (g >= lo) & (g < hi)
    print("G", lo, hi, k.sum(), "stars, median error %.2f, exposure noise %.2f" % (np.median(err[k]), np.median(noise[k])))
