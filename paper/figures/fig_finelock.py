"""Quiet inside an exposure, but that is not the error of the position.

Left: the 40 Hz x positions of one ordinary FineLock exposure of GK Per (G = 12.6) with
their median.  Right, same scale: the medians of all exposures of GK Per in its ten HST
orbits, after the whole reduction, relative to the path Gaia DR4 predicts."""

from instrument_tools import *

WHITE = dict(fc="white", ec="none", pad=0.6)
SHOW = ("f9rq22", 2)  # orbit, and which of its target exposures

red, _ = rf.reduce_entry(rf.load_targets()["gk_per"])
ds, joint, prod = red.field.ds, red.joint, red.product
mine = red.field.role == "target"
orbits = []
for k, o in enumerate(prod.orbit_id):
    i = np.flatnonzero(mine & (ds.orbit_id == o))
    i = i[np.argsort(ds.time_mjd_utc[i])]
    orbits.append((str(o), prod.dxy_mas[k, 0], i, prod.dxy_mas[k, 0] + joint.res_mas[i, 0]))

o, level, rows, values = next(v for v in orbits if v[0] == SHOW[0])
root, here = str(ds.rootname[rows[SHOW[1]]]), values[SHOW[1]]
f = io.read_fgs_fits(rf.raw_dir("gk_per") / root / f"{root}_a1f.fits")
m = f.finelock_dv_mask() & f.valid_mask()
x = geometry.ss_to_xy(f.ssenca[m], f.ssencb[m], 1)[0] * 1e3
x, t = x - np.median(x), np.arange(m.sum()) / 40.0
mad = 1.4826 * np.median(np.abs(x))
block = [np.median(v) for v in np.array_split(x, int(t[-1]))]  # one-second medians
within = np.concatenate([v - v.mean() for *_, v in orbits])
dof = within.size - len(orbits)
print(f"{root}: {m.sum()} samples, scatter {mad:.2f} mas, /sqrt(n) {mad / np.sqrt(m.sum()):.3f}, from 1 s medians "
      f"{np.std(block, ddof=1) / np.sqrt(len(block)):.3f} mas")
print(f"exposures within an orbit: rms {np.sqrt((within**2).sum() / dof):.2f} mas ({within.size} in {len(orbits)} orbits); "
      f"orbit means: rms {np.std([v[1] for v in orbits], ddof=1):.2f} mas")

arm = 3.6e6 * geometry.PMDB_MARCH_2000[1].theta_a_dev_deg / geometry.PMDB_MARCH_2000[1].magnification  # mas
turn = np.radians(np.median(f.ssenca[m]) * geometry.LSB_ARCSEC / 3600 + geometry.PMDB_MARCH_2000[1].theta_a_offset_deg)
step = arm * 2 * np.pi / geometry.ENCODER_COUNTS_PER_REV * np.sin(turn)
print(f"one encoder step moves x by {step:.2f} mas; rounding to it: {step / np.sqrt(12):.2f} mas rms")

fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 2.75), sharey=True, width_ratios=[1, 1.3])
a.axhline(here, color=BLUE, lw=1.3, zorder=1)
a.plot(t, x + here, ".", ms=2.0, mew=0, color=MUTED, zorder=2)
a.set(xlabel="time [s]", ylabel="x from Gaia's path [mas]", title="(a) One exposure", xlim=(0, t[-1]))
a.text(1, 9.4, "40 Hz samples:\nscatter 3.4 mas", fontsize=7, color=INK2, va="center", bbox=WHITE)
note(a, "median: formal\nerror 0.1 mas", (26, here), (1, -15.4), bbox=WHITE)
for k, (name, mean, i, v) in enumerate(orbits):
    at = k + np.linspace(-0.28, 0.28, v.size)
    b.plot([k - 0.4, k + 0.4], [mean, mean], color=INK, lw=1.2)
    b.plot(at, v, "o", ms=2.8, mew=0, color=BLUE)
    if name == SHOW[0]:
        b.plot(at[SHOW[1]], here, "o", ms=6.5, mfc="none", mec=INK, mew=0.9)
        note(b, "exposure (a)", (at[SHOW[1]] + 0.35, here - 0.3), (3.2, -7.5))
b.text(-0.4, 9.4, "same orbit: 0.6 mas rms\norbit to orbit: 1.6 mas rms", fontsize=7, color=INK2, va="center", bbox=WHITE)
b.set(xlabel="HST orbit", title="(b) Ten orbits", xticks=range(len(orbits)), xticklabels=range(1, len(orbits) + 1), ylim=(-17.5, 11.5))
save(fig, "finelock")
