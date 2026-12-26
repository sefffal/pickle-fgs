"""How M35 calibrates the pickle: the twelve pointings of December 2000 (proposal 8469) on the sky, one star
followed across the detector, and every position that enters the calibration (2000-2017)."""

from calibration_tools import *

ds, att = proposals()["8469"], attitudes("8469")
gaia = crossmatch.load_gaia_catalog(REPO / "products/gaia_dr4_m35.fits")
used = np.isin(gaia["source_id"], np.concatenate([d.source_id[d.use] for d in proposals().values()]))
RA0, DEC0 = 92.245, 24.385
STAR = 3426270719703886848  #: G 8.2, near the middle of the field
SHOW = {"f6at10": YELLOW, "f6at07": MAGENTA, "f6at03": GREEN}  #: three pointings to follow


def sky(ra, dec):
    return (np.asarray(ra) - RA0) * np.cos(np.radians(DEC0)) * 60, (np.asarray(dec) - DEC0) * 60


fig = plt.figure(figsize=(WIDE, 2.95))
gs = fig.add_gridspec(2, 2, width_ratios=(1.28, 1))
ax, bx, cx = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

for o, (ra, dec, roll) in att.items():
    x, y = sky(*dva.xy_to_sky(*outline(), ra, dec, roll, 1))
    c = SHOW.get(o)
    ax.plot(x, y, color=c or AXIS, lw=1.7 if c else 0.6, zorder=3 if c else 1)
    if c:
        ax.fill(x, y, color=c, alpha=0.10, lw=0, zorder=0)
ax.plot(*sky(gaia["ra"][used], gaia["dec"][used]), "o", color=REF, ms=3, mec="white", mew=0.3, zorder=4)
g = np.flatnonzero(gaia["source_id"] == STAR)[0]
sx, sy = sky(gaia["ra"][g], gaia["dec"][g])
ax.plot(sx, sy, "*", color=INK, ms=12, mec="white", mew=0.8, zorder=6)
note(ax, "one star, followed\non the detector in (b)", (sx, sy), (15.5, -8.2), zorder=7)
ax.set(aspect="equal", xlabel="east of the center [arcmin]", ylabel="north of the center [arcmin]",
       title="(a) Twelve pointings on M35, December 2000", xlim=(17, -15.5), ylim=(-11, 8), yticks=(-10, -5, 0, 5))
ax.grid(False)

for a in (bx, cx):
    x, y = outline()
    a.fill(x, y, color="#f5f4f0", lw=0, zorder=0)
    a.plot(x, y, color=AXIS, lw=0.8)
    a.set(aspect="equal", xlim=(-600, 600), ylim=(435, 850), ylabel="y [arcsec]", yticks=(500, 600, 700, 800))
    a.grid(False)
seen = []
for o in att:
    i = ds.use & (ds.source_id == STAR) & (ds.orbit_id == o)
    if i.any():
        c = SHOW.get(o)
        seen.append(o)
        bx.plot(np.median(ds.x[i]), np.median(ds.y[i]), "*", color=c or MUTED, ms=13 if c else 6.5, mec=INK if c else "white",
                mew=0.6 if c else 0.4, zorder=3 if c else 4)
bx.set_title("(b) The same star on the detector")
bx.set_xticklabels([])
x, y = (np.concatenate([getattr(d, k)[d.use] for d, _ in eras()]) for k in "xy")
cx.plot(x, y, ".", color=REF, ms=2.6, mew=0, zorder=2)
cx.set(xlabel="x [arcsec]", title="(c) All positions used, 2000–2017")
save(fig, "m35")
print(f"star G {gaia['phot_g_mean_mag'][g]:.1f}, seen in {len(seen)} of {len(att)} pointings; rolls",
      {o: round(att[o][2]) for o in SHOW}, "; stars", used.sum(), "; exposures", x.size)
