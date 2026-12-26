"""The two star selectors as linked arms, and what a wrong arm does to a position.

(a) Four real settings from one HST orbit on the calibration field M35 (visit f6at01,
2000), drawn to scale in the plane: arm A from the rotation axis, arm B from the tip of
arm A.  (b)-(e) Shift of the derived position over the pickle for an error of 1 mdeg in
rho_A (length of arm A) or kappa_A (zero point of its angle), whole and after the best
linear plate (offset plus 2x2 matrix, fitted over the pickle) is taken out.
Prints the numbers quoted in the text."""

from instrument_tools import *

from matplotlib.patches import Arc

from picklefgs import fgs1r_select
from picklefgs import geometry as g

RAW = REPO / "data/ofad_calibration/raw/proposal_8469/mastDownload/HST"
SHOW = {"f6at0104m": "OF76", "f6at0101m": "OF86", "f6at010vm": "OF94", "f6at010im": "OF63"}
HERO = "f6at0101m"

P = g.PMDB_MARCH_2000[1]
ARM_A, ARM_B = (v * 3600.0 / P.magnification for v in (P.theta_a_dev_deg, P.theta_b_dev_deg))


def setting(root):
    """Shaft angles [deg] and position [arcsec] of one exposure (medians in FineLock)."""
    f = io.read_fgs_fits(RAW / root / f"{root}_a1f.fits")
    m = f.finelock_dv_mask() & f.valid_mask()
    na, nb = (int(np.median(v[m])) for v in (f.ssenca, f.ssencb))
    x, y = g.ss_to_xy(na, nb, 1)
    return (na * g.LSB_ARCSEC / 3600 + P.theta_a_offset_deg, nb * g.LSB_ARCSEC / 3600 + P.theta_b_offset_deg, x, y)


def arrows():
    """Grid over the pickle [arcsec] and d(x, y)/d(rho_A, kappa_A) there [mas per mdeg]:
    whole, and what a linear plate leaves."""
    az, r = np.meshgrid(np.radians(np.linspace(-40, 40, 13)), np.linspace(625, 815, 4))
    x, y = r * np.sin(az), r * np.cos(az)
    j = g.ss_params_jacobian(x, y, 1)  # arcsec/deg = mas/mdeg
    G = np.stack([np.ones(x.size), x.ravel(), y.ravel()], 1)
    flat = j.reshape(x.size, 4)
    left = (flat - G @ np.linalg.lstsq(G, flat, rcond=None)[0]).reshape(j.shape)
    return x, y, j, left


fig = plt.figure(figsize=(WIDE, 3.05))
gs = fig.add_gridspec(2, 3, width_ratios=[1.5, 1, 1])

# (a) the arms
ax = fig.add_subplot(gs[:, 0])
ox, oy = outline()
ax.fill(ox, oy, color=LIGHT["target"], lw=0)
ax.plot(ox, oy, color=MUTED, lw=0.8)
for root in SHOW:
    ta, tb, x, y = setting(root)
    a, b = np.radians([ta, tb])
    ex, ey = ARM_A * np.cos(a), ARM_A * np.sin(a)
    bold = root == HERO
    ax.plot([0, ex], [0, ey], color=INK if bold else AXIS, lw=3 if bold else 1.1, solid_capstyle="round", zorder=4 if bold else 2)
    ax.plot([ex, x], [ey, y], color=GREEN if bold else AXIS, lw=3 if bold else 1.1, solid_capstyle="round", zorder=3 if bold else 2)
    ax.plot(ex, ey, "o", ms=6 if bold else 3, mfc="white", mec=INK if bold else AXIS, mew=1.2 if bold else 0.8, zorder=5)
    ax.plot(x, y, "*", ms=11 if bold else 8, color=BLUE, mec="white", mew=0.6, zorder=6)
    print(f"{root}: theta_A {ta:.2f}  theta_B {tb:.2f}  x {x:.1f}  y {y:.1f}   planar sum misses by "
          f"{np.hypot(ex + ARM_B * np.cos(b) - x, ey + ARM_B * np.sin(b) - y):.2f} arcsec")
    if bold:
        hero = ta, tb, ex, ey
ta, tb, ex, ey = hero
ax.add_patch(Arc((0, 0), 2 * ARM_A, 2 * ARM_A, theta1=3, theta2=122, color=MUTED, lw=0.7, ls=(0, (4, 3))))
ax.add_patch(Arc((ex, ey), 2 * ARM_B, 2 * ARM_B, theta1=88, theta2=151, color=GREEN, lw=0.7, ls=(0, (4, 3))))
for c, t, col in (((0, 0), ta, INK), ((ex, ey), tb, GREEN)):
    ax.plot([c[0], c[0] + 175], [c[1], c[1]], color=col, lw=0.7)
    ax.add_patch(Arc(c, 210, 210, theta1=0, theta2=t, color=col, lw=0.9))
ax.text(118, 40, r"$\theta_{\rm A}$", fontsize=9)
ax.text(ex + 82, ey + 78, r"$\theta_{\rm B}$", fontsize=9)
ax.plot(0, 0, "o", ms=5, color=INK, zorder=7)
ax.text(-22, -8, "rotation axis\n(optical axis of HST)", ha="right", va="center", fontsize=7, color=INK2)
ax.text(100, 190, "arm A", rotation=ta, rotation_mode="anchor", fontsize=8, fontweight="bold")
ax.text(ex - 178, ey + 185, "arm B", rotation=tb - 180, rotation_mode="anchor", fontsize=8, fontweight="bold")
ax.text(-300, 800, "pickle", fontsize=7.5, color=INK2, rotation=20, ha="center", va="bottom")
ax.set(xlim=(-600, 600), ylim=(-70, 880), xlabel="x [arcsec]", ylabel="y [arcsec]", title="(a) Two turning arms reach every point")
ax.set_aspect("equal")
ax.grid(False)

# (b)-(e) the arrows
x, y, whole, left = arrows()
az, r = np.meshgrid(np.radians(np.linspace(-41, 41, 83)), np.linspace(R1, R2, 25))
gx, gy = r * np.sin(az), r * np.cos(az)
ta, tb = (np.radians(g.LSB_ARCSEC / 3600 * n + o) for n, o in zip(g.xy_to_ss(gx, gy, 1), (P.theta_a_offset_deg, 0.0)))
miss = np.hypot(ARM_A * np.cos(ta) + ARM_B * np.cos(tb) - gx, ARM_A * np.sin(ta) + ARM_B * np.sin(tb) - gy)
print(f"planar sum of the arms misses by {miss.min():.1f}-{miss.max():.1f} arcsec over the pickle; "
      f"theta_A {np.degrees(ta).min():.0f} to {np.degrees(ta).max():.0f}, theta_B {np.degrees(tb).min():.0f} to {np.degrees(tb).max():.0f} deg")
names = (r"$\delta\rho_{\rm A}$ = 1 mdeg", r"$\delta\kappa_{\rm A}$ = 1 mdeg")
for row in (0, 1):
    for col, v in enumerate((whole, left)):
        a = fig.add_subplot(gs[row, 1 + col])
        a.plot(ox, oy, color=AXIS, lw=0.7)
        u, w = v[..., 0, row], v[..., 1, row]
        size = np.hypot(u, w)
        ref = ((60, 20), (8, 2))[row][col]  # length of the key arrow [mas]
        a.quiver(x, y, u, w, angles="xy", scale_units="xy", scale=ref / 130.0, color=INK, width=0.0065,
                 headwidth=3.6, headlength=4.2, headaxislength=3.8)
        a.quiver(-65, 455, ref, 0, angles="xy", scale_units="xy", scale=ref / 130.0, color=INK2, width=0.0065,
                 headwidth=3.6, headlength=4.2, headaxislength=3.8)
        a.text(-90, 455, f"{ref} mas", ha="right", va="center", fontsize=7, color=INK2)
        if col == 0:
            a.text(0, 385, ("everywhere along arm A", "everywhere square to arm A")[row], ha="center", va="top", fontsize=7, color=INK2)
        a.set(xlim=(-640, 640), ylim=(330, 930), aspect="equal")
        a.axis("off")
        a.set_title(f"({'bcde'[2 * row + col]}) " + (names[row] if col == 0 else ("left after a linear plate, $\\times$3", "left after a linear plate, $\\times$4")[row]))
        print(names[row], ("whole", "left")[col], f"rms length {np.sqrt((size**2).mean()):.2f}, max {size.max():.2f} mas")
print(f"arms {ARM_A:.2f} {ARM_B:.2f} arcsec; one encoder step moves the tip by {ARM_A * 2e3 * np.pi / g.ENCODER_COUNTS_PER_REV:.2f} mas")
model = fgs1r_select.load()
first, last = model.sse_offsets_deg[0], model.sse_offsets_deg[np.flatnonzero(model.sse_epoch_jyear < 2009.05)[-1]]
print("change of rho_A, kappa_A over 2000-2008 [mdeg]:", ((last - first) * 1e3).round(1))
save(fig, "star_selector")
