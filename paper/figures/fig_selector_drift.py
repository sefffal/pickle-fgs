"""The two star-selector constants that change with time: every M35 epoch, the curve used for the science
fields with its error band, the realignment of January 2009, and the dates of the science orbits."""

from calibration_tools import *

npz, model = np.load(fgs1r_select.path()), fgs1r_select.load()
t, y, era = npz["sse_epoch_jyear"], npz["sse_offsets_deg"] * 1e3, npz["sse_era_index"]
noise = [bm.epoch_noise(f, int(bm.epoch_groups(d).max()) + 1) for d, f in eras()]

# epochs that are whole distortion calibrations (many pointings within days) and not single orbits
full = np.concatenate([[bm.jyear(d, d.use & np.char.startswith(d.orbit_id, o)) for o in bm.ONE_EPOCH
                        if np.char.startswith(d.orbit_id, o).any()] for d, _ in eras()])
full = np.abs(t[:, None] - full).min(1) < 1e-4

orbits = {}
files = sorted((REPO / "products/epoch_astrometry").glob("*_fgs1r.fits"))
for f in files:
    e = fits.getdata(f, "EPOCHS")
    orbits.update(zip(e["ORBIT_ID"], e["JYEAR_TDB"]))
science = np.array(sorted(orbits.values()))

fig, axes = plt.subplots(3, 1, figsize=(WIDE, 3.9), sharex=True, height_ratios=(1, 1, 0.16))
for a, (ax, name) in enumerate(zip(axes, (r"$\delta\rho_{\rm A}$  [mdeg]", r"$\delta\kappa_{\rm A}$  [mdeg]"))):
    for k, (lo, hi) in enumerate(((2000.45, SPLIT - 1e-4), (SPLIT + 1e-4, 2018.6))):
        q = np.linspace(lo, hi, 700)
        m, s = model.ss_at(q)[:, a] * 1e3, np.sqrt(np.diag(model.ss_cov(q)[a])) * 1e3
        ax.fill_between(q, m - s, m + s, color=LIGHT["target"], lw=0, zorder=1)
        ax.plot(q, m, color=BLUE, lw=1.3, zorder=2)
        for sel, mark, size in ((~full, "o", 3.3), (full, "D", 5.0)):
            i = (era == k) & sel
            ax.errorbar(t[i], y[i, a], noise[k][a], fmt=mark, ms=size, color=INK, mec="white", mew=0.5, ecolor=MUTED, elinewidth=0.8, zorder=3)
    ax.set_ylabel(name)
    ax.set_xlim(2000.2, 2018.8)
for ax in axes:
    ax.axvline(SPLIT, color=BAD, lw=1.2, zorder=4)
axes[0].set_title("(a) Deviation angle of selector A")
axes[1].set_title("(b) Zero point of its shaft angle")
axes[0].set_ylim(-5.1, -1.2)
axes[1].set_ylim(-19, 12.5)
axes[0].text(SPLIT + 0.12, -4.95, "realignment of 2009 January 22:\nnew distortion, new zero points", fontsize=7, color=INK2, va="bottom")
q = int(np.argmin(np.abs(t - 2002.3)))
note(axes[0], "one orbit on M35", (t[q], y[q, 0]), (2003.0, -4.55))
q = int(np.flatnonzero(full)[0])
note(axes[0], "distortion calibration\n(many pointings)", (t[q], y[q, 0]), (2000.45, -2.9))
note(axes[0], "curve and band: value and error\nused for the science fields", (2004.0, model.ss_at([2004.0])[0, 0] * 1e3), (2001.7, -1.75))
note(axes[0], "scatter forgotten within weeks:\nthe band is as wide as the scatter", (2014.1, model.ss_at([2014.1])[0, 0] * 1e3 - 0.2), (2014.5, -3.7))
r = axes[2]
r.vlines(science, 0, 1, color=TARGET, lw=0.45, alpha=0.8)
r.set(ylim=(0, 1), yticks=[], xlabel="year", xticks=range(2001, 2019, 2))
r.set_title("(c) Dates of the science orbits")
r.grid(False)
r.spines["left"].set_visible(False)
save(fig, "selector_drift")
gap = [np.diff(t[era == k]).max() for k in (0, 1)]
print("distortion calibrations:", t[full].round(2).tolist())
print(f"{(era == 0).sum()} + {(era == 1).sum()} epochs, longest gap {gap[0]:.2f} / {gap[1]:.2f} yr; {len(files)} files, {science.size} science orbits, "
      f"{(science < SPLIT).sum()} before; {science.min():.2f}-{science.max():.2f}; measurement error {np.round(noise, 2).tolist()} mdeg")
near = np.array([np.abs(t[era == int(s > SPLIT)] - s).min() for s in science])
print(f"distance of a science orbit to the nearest M35 epoch: median {np.median(near):.2f} yr, 90 % within {np.quantile(near, 0.9):.2f}")
