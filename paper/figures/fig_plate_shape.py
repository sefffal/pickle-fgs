"""The linear terms of the plate (scale and shear) that each M35 orbit measures on its own, against time: they hold
to a fraction of a mas per 100 arcsec, so the orbits of a sparse field can share them."""

from calibration_tools import *

orb = plate_shape.m35_orbits(CACHE)
t, v, e = (np.array([o[k] for o in orb]) for k in ("jyear", "value", "sigma"))
shape = PlateShape.load(fgs1r_select.plate_shape_path())
late = t > SPLIT
names = ("Scale", "Shear along the axes", "Shear along the diagonals")

fig, axes = plt.subplots(3, 1, figsize=(COL, 3.9), sharex=True, sharey=True)
for k, (ax, name) in enumerate(zip(axes, names)):
    for sel, (lo, hi) in ((~late, (2000.45, SPLIT - 1e-4)), (late, (SPLIT + 1e-4, 2018.0))):
        q = np.array([lo, hi])
        ref = np.average(shape.at([lo, hi])[:, k])  # each era's own level; the two have different polynomials
        m, s = shape.at(q)[:, k] - ref, shape.sd_at(q)[:, k]
        ax.fill_between(q, m - s, m + s, color=LIGHT["target"], lw=0, zorder=1)
        ax.plot(q, m, color=BLUE, lw=1.2, zorder=2)
        ax.errorbar(t[sel], v[sel, k] - ref, e[sel, k], fmt="o", ms=2.6, color=INK, mec="white", mew=0.3, ecolor=MUTED, elinewidth=0.6, zorder=3)
        ax.text(np.mean(q), 4.1, f"scatter {s[0]:.1f}", ha="center", va="center", fontsize=7, color=INK2)
    ax.axvline(SPLIT, color=BAD, lw=1.0, zorder=4)
    ax.set_title(f"({'abc'[k]}) {name}")
axes[0].set(xlim=(2000, 2018.4), ylim=(-6, 6), yticks=(-5, 0, 5))
axes[1].set_ylabel("change  [mas per 100 arcsec]")
axes[2].set(xlabel="year", xticks=range(2001, 2019, 4))
save(fig, "plate_shape")
r = v - shape.at(t)
for sel, lab in ((~late, "before"), (late, "after")):
    print(lab, sel.sum(), "orbits, scatter", shape.sd_at(t[sel])[0].round(2), "median error", np.median(e[sel], 0).round(2),
          "rms about the line", np.sqrt((r[sel] ** 2).mean(0)).round(2), "exposures per orbit", int(np.median([o["n"] for o, s in zip(orb, sel) if s])),)
# NGC 5617, which took no part: its linear terms, orbit by orbit, against the lines
ds, model = ngc5617(), fgs1r_select.load()
use = ds.use & fitdata.reference_ok(ds, 2.5) & (ds.target_id != NGC_PAIR)
f = science.frozen_field_terms(ds, model, np.ones(len(ds), bool))
for o in np.unique(ds.orbit_id):
    i = np.flatnonzero(use & (ds.orbit_id == o))
    xy, dt = np.stack([ds.x[i], ds.y[i]], 1), (ds.time_mjd_utc[i] - ds.time_mjd_utc[i].mean()) * 144
    z, j = (np.stack([ds.xi[i], ds.eta[i]], 1) - f[i] - xy) * 1e3, 2000 + (ds.time_mjd_utc[i].mean() - 51544.5) / 365.25
    a, keep = np.column_stack([np.ones(i.size), (xy - xy.mean(0)) / 100, dt, dt**2]), np.ones(i.size, bool)
    for _ in range(5):
        c = np.linalg.lstsq(a[keep], z[keep], rcond=None)[0]
        keep = (np.abs(z - a @ c) < 15).all(1)
    (xx, yx), (xy_, yy) = c[1], c[2]
    print("NGC 5617", o, f"{j:.3f}", "minus the M35 line:", (np.array([(xx + yy) / 2, (xx - yy) / 2, (xy_ + yx) / 2]) - shape.at(j)[0]).round(1))
