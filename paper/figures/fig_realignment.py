"""NGC 5617 (proposal 11964), the same stars at the same pointing on both sides of the realignment of 2009 January 22:
an orbit against the next two as a control, the change across the realignment, and what a linear plate leaves of it,
compared with the difference between the two M35 calibrations.  No star catalog enters the arrows."""

from calibration_tools import *

before, after = star_places(NGC_BEFORE), star_places(NGC_AFTER)
b, a, err = change(before, after)
b0, a0, _ = change(star_places(NGC_BEFORE[:1]), star_places(NGC_BEFORE[1:]))
control = (a0 - rigid(b0, a0)) * 1e3
moved = (a - rigid(b, a)) * 1e3
left, lin = remove_linear(b, moved)
# where the two M35 models say the stars should have gone: they map both places onto one sky
sky_b, sky_a = b + correction(b, SPLIT - 1e-3, 0) / 1e3, a + correction(a, SPLIT + 2e-3, 1) / 1e3
expected = a - (sky_a - rigid(sky_b, sky_a))
model, _ = remove_linear(b, (expected - rigid(b, expected)) * 1e3)

fig, axes = plt.subplots(3, 1, figsize=(COL, 4.9), sharex=True)
KEY, SIZE = 80.0, 10.0
q = dict(angles="xy", scale_units="xy", scale=1, units="inches", color=INK, width=0.0125, headwidth=3.6, headlength=4, headaxislength=3.6)
panels = (("(a) Before, one orbit to the next two", b0, control, None),
          ("(b) Across the realignment", b, moved, None),
          ("(c) The same after a linear plate", b, left, model))
for ax, (title, p, v, m) in zip(axes, panels):
    x, y = outline()
    ax.fill(x, y, color="#f5f4f0", lw=0, zorder=0)
    ax.plot(x, y, color=AXIS, lw=0.8, zorder=1)
    wide = {**q, "color": YELLOW, "width": 0.028, "headwidth": 2.6, "headlength": 2.6, "headaxislength": 2.4}
    if m is not None:
        ax.quiver(*p.T, *(m * KEY / SIZE).T, zorder=2, **wide)
        ax.quiver(-215, 490, KEY, 0, **wide)
        ax.text(-115, 489, "expected from M35", ha="left", va="center", fontsize=7.5)
    ax.quiver(*p.T, *(v * KEY / SIZE).T, zorder=4, minlength=0.5, **q)
    ax.plot(*p.T, "o", color=REF, ms=3.6, mec="white", mew=0.4, zorder=3)
    ax.quiver(-215, 535, KEY, 0, **q)
    ax.text(-115, 534, f"{SIZE:.0f} mas" + (", measured" if m is not None else ""), ha="left", va="center", fontsize=7.5)
    ax.set(aspect="equal", xlim=(-650, 610), ylim=(435, 925), title=title, ylabel="y [arcsec]", yticks=(500, 600, 700, 800))
    ax.grid(False)
axes[2].set_xlabel("x [arcsec]")
save(fig, "realignment")

f = lambda z: np.sqrt((z**2).mean(0)).round(1)  # noqa: E731
n = len(b)
print(f"{n} stars; the field moved by {(a - b).mean(0).round(2)} arcsec; error of one arrow {np.median(err, 0).round(1)} mas")
print("control", f(control), "after a linear plate", f(remove_linear(b0, control)[0]))
print("across", f(moved), "linear terms [mas/100 arcsec]", lin[1:].round(1).tolist(), "after a linear plate", f(left), "per degree of freedom", np.sqrt((left**2).sum(0) / (n - 3)).round(1))
print("M35 expects", f(model), "measured minus expected", f(left - model), "correlation", [round(float(np.corrcoef(left[:, k], model[:, k])[0, 1]), 2) for k in (0, 1)])
