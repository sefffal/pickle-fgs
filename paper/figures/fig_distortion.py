"""The distortion of FGS1r over the pickle, its change at the realignment of January 2009, and what is left of the
M35 measurements after the calibration: single exposures, and averages over small patches of the field."""

from calibration_tools import *

model = fgs1r_select.load()
grid = polar_grid(58)
dense, w = footprint(13, 41)
(ds, fit), _ = eras()


def nonlinear(f):
    """f on the drawing grid and its rms over the calibrated field, the best linear plate removed."""
    z = f(dense)
    left, _ = remove_linear(dense, z, w)
    return remove_linear(dense, z, w, grid, f(grid))[0], rms(left, w), np.hypot(*left.T).max()


distortion, r0, m0 = nonlinear(lambda p: fitdata.ofad_basis(*p.T, model.rnorm) @ model.coeffs[0].T * 1e3)
# the whole correction, not the polynomials alone: each era shares its mean selector offset with its polynomial
moved, r1, m1 = nonlinear(lambda p: correction(p, SPLIT + 1e-3, 1) - correction(p, SPLIT - 1e-3, 0))

u = ds.use
xy, res = np.stack([ds.x[u], ds.y[u]], 1), np.stack([fit.res_x[u], fit.res_y[u]], 1) * 1e3
one = np.char.startswith(ds.orbit_id[u], "f6at")
r, az = np.hypot(*xy.T), np.degrees(np.arctan2(*xy.T))
cell = np.floor((r - 610) / 45).astype(int) * 100 + np.floor((az + 42) / 6).astype(int)
cells = [np.flatnonzero(cell == c) for c in np.unique(cell)]
cells = [i for i in cells if i.size >= 10]
mid, mean = (np.array([q[i].mean(0) for i in cells]) for q in (xy, res))
noise = np.sqrt(np.mean([(res[i].var(0, ddof=1) / i.size).sum() for i in cells]))

fig, axes = plt.subplots(2, 2, figsize=(WIDE, 3.35), sharex=True, sharey=True)
panels = (
    ("(a) Distortion, 2000–2009", grid, distortion, 500, "0.5 arcsec"),
    ("(b) Its change on 2009 January 22", grid, moved, 15, "15 mas"),
    ("(c) What the calibration leaves: single exposures", xy[one], res[one], 5, "5 mas"),
    ("(d) What it leaves: averages over patches", mid, mean, 5, "5 mas"),
)
KEY = 85.0  # length of every scale arrow [arcsec on the detector]
for ax, (title, p, v, size, label) in zip(axes.flat, panels):
    x, y = outline()
    ax.fill(x, y, color="#f5f4f0", lw=0, zorder=0)
    ax.plot(x, y, color=AXIS, lw=0.8, zorder=1)
    q = dict(angles="xy", scale_units="xy", scale=1, units="inches", color=INK, headwidth=3.6, headlength=4, headaxislength=3.6, zorder=3)
    ax.quiver(*p.T, *(v * KEY / size).T, width=0.0085 if title[1] != "c" else 0.0065, minlength=0.5, **q)
    x0 = -130 if title[1] == "a" else -225
    ax.quiver(x0, 500, KEY, 0, width=0.0125, **q)
    ax.text(x0 + KEY + 20, 499, label if title[1] == "a" else f"{label}  (arrows ×{500 / size:.0f})", ha="left", va="center", fontsize=7.5)
    ax.set(aspect="equal", xlim=(-600, 600), ylim=(435, 870), title=title, yticks=(500, 600, 700, 800))
    ax.grid(False)
for ax in axes[:, 0]:
    ax.set_ylabel("y [arcsec]")
for ax in axes[1]:
    ax.set_xlabel("x [arcsec]")
save(fig, "distortion")
print(f"distortion {r0:.0f} mas rms, largest {m0:.0f}; change {r1:.1f} rms, largest {m1:.0f}")
print(f"(c) {one.sum()} exposures, rms {np.sqrt((res[one]**2).mean(0)).round(2)}")
print(f"(d) {len(cells)} patches of {min(map(len, cells))}-{max(map(len, cells))} exposures, rms length {rms(mean):.2f}, expected from the scatter {noise:.2f}, "
      f"largest {np.hypot(*mean.T).max():.1f} mas; patch size 45 arcsec x {6 * np.pi / 180 * 720:.0f} arcsec")
