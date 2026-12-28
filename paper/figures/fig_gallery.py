"""What the epochs look like for six stars.

(a, b) The parallax ellipses of mu Ara and HIP 46120: epochs after removing the position and proper motion fitted to
them, over the ellipse that Gaia DR4 predicts.  (c, d) Two binaries relative to Gaia DR4's straight line: G 107-70 and
gamma Cep.  (e, f) ups And and eps Eri relative to the place Gaia DR4 predicts, with the place that
an orbit predicts for eps Eri.  East is left.
For stars seen through F5ND the filter offset of the file's prior is removed and its error included.  The line in (d) is
the path of a constant acceleration fitted here; it is no orbit.  Data: release/v1.0/*.fits and Gaia DR4 (products/).
"""

import astropy.units as u
from astropy.coordinates import get_body_barycentric
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from matplotlib.patches import Ellipse

from style import *

#: eps Eri's offset from Gaia's straight line and its error [mas; East, North], predicted by an orbit fitted to Gaia DR4,
#: Hipparcos and radial velocities, without the FGS epochs.  The fit is not in this repository.
ORBIT, ORBIT_SD = (8.9, 3.8), (0.7, 0.5)

STAR = dict(marker="*", ms=6, mew=0, ls="none", color=TARGET, zorder=4)


class Star:
    """Epochs relative to the file's reference solution [mas], and their covariance."""

    def __init__(self, slug):
        with fits.open(REPO / f"release/v1.0/{slug}_fgs1r.fits") as h:
            e, w = h["EPOCHS"].data, h["WEDGE"].header
            self.sol = {c: h["REFSOL"].data[0][c] for c in h["REFSOL"].columns.names}
            m = np.array([[e["M11"], e["M12"]], [e["M21"], e["M22"]]]).transpose(2, 0, 1) * e["IS_F5ND"][:, None, None]
            prior, sd = ([w.get(k + a, 0.0) for a in "XY"] for k in ("WPRI_", "WSIG_"))
            a = m.reshape(-1, 2)
            self.cov = np.array(h["COV_MARG"].data, float) + a @ np.diag(np.square(sd)) @ a.T
            self.t, self.factor = np.array(e["JYEAR_TDB"], float), np.stack([e["PLXFAC_X"], e["PLXFAC_Y"]], 1)
            self.y = np.stack([e["DX_MAS"], e["DY_MAS"]], 1) - (m @ np.array(prior))
        self.n = self.t.size

    def fit(self, design):
        """Generalized least squares: parameters, covariance, chi2."""
        ci = np.linalg.inv(self.cov)
        f = np.linalg.inv(design.T @ ci @ design)
        x = f @ design.T @ ci @ self.y.ravel()
        r = self.y.ravel() - design @ x
        return x, f, r @ ci @ r

    def columns(self, *time_terms):
        """One column per axis for each function of time."""
        return np.concatenate([np.kron(np.asarray(v, float)[:, None], np.eye(2)) for v in time_terms], 1)

    def epoch_cov(self, i):
        return self.cov[2 * i:2 * i + 2, 2 * i:2 * i + 2]


def ellipse(ax, xy, cov, **kw):
    w, v = np.linalg.eigh(cov)
    ax.add_patch(Ellipse(xy, 2 * w[1] ** 0.5, 2 * w[0] ** 0.5, angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])), **kw))


def parallax_factor(ra, dec, year):
    p = get_body_barycentric("earth", Time(year, format="jyear", scale="tdb")).xyz.to_value(u.au)
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([p[0] * np.sin(a) - p[1] * np.cos(a), (p[0] * np.cos(a) + p[1] * np.sin(a)) * np.sin(d) - p[2] * np.cos(d)], 1)


def frame(ax, x, y, half, title):
    ax.set(xlim=(x + half, x - half), ylim=(y - half, y + half))
    ax.set_aspect("equal")
    ax.locator_params(nbins=5)
    ax.set_title(title)


fig, axes = plt.subplots(2, 3, figsize=(WIDE, 5.0))
light = dict(fc=LIGHT["target"], ec="none", zorder=2)

# --- parallax ellipses
for ax, slug, half, title in ((axes[0, 0], "hd160691", 78, "(a) mu Ara, 15.6 pc"), (axes[0, 1], "hip46120", 21, "(b) HIP 46120, 68 pc")):
    s = Star(slug)
    plx = s.sol["PARALLAX_MAS"]
    d = np.concatenate([s.columns(np.ones(s.n), s.t - s.t.mean()), s.factor.reshape(-1, 1)], 1)
    x, f, chi2 = s.fit(d)
    pos = (s.y.ravel() - d[:, :4] @ x[:4]).reshape(-1, 2) + plx * s.factor
    year = np.linspace(2008, 2009, 366)
    ax.plot(*(plx * parallax_factor(s.sol["RA_DEG"], s.sol["DEC_DEG"], year)).T, color=GAIA, lw=1, zorder=3)
    for i in range(s.n):
        ellipse(ax, pos[i], s.epoch_cov(i), **light)
    ax.plot(*pos.T, **STAR)
    frame(ax, 0, 0, half, title)
    ax.grid(False)
    ax.text(0, 0, f"{s.n} epochs\nFGS {x[4] + plx:.1f} ± {f[4, 4] ** 0.5:.1f} mas\nGaia DR4 {plx:.1f} mas", fontsize=7, ha="center", va="center", linespacing=1.4)
    print(slug, "plx %.2f +- %.2f, Gaia %.2f, distance %.1f pc, epochs %d, %.1f-%.1f, chi2 %.0f/%d" % (
        x[4] + plx, f[4, 4] ** 0.5, plx, 1000 / plx, s.n, s.t.min(), s.t.max(), chi2, 2 * s.n - 5))

# --- binaries against Gaia's straight line
ax, s = axes[0, 2], Star("g107_70")
o = np.argsort(s.t)
ax.plot(*s.y[o].T, color=TARGET, lw=0.7, alpha=0.5, zorder=3)
ax.plot(*s.y.T, **STAR)
ax.plot(0, 0, "+", color=GAIA, ms=9, mew=1.2)
ax.text(60, -120, "Gaia DR4\n(2017.5)", fontsize=7, ha="center", va="top")
for i, dx, dy, ha in ((o[0], 0, -115, "center"), (o[-1], -70, 30, "left"), (o[8], 0, 80, "center")):
    ax.text(s.y[i, 0] + dx, s.y[i, 1] + dy, f"{s.t[i]:.1f}", fontsize=7, ha=ha, va="center", color=INK2)
frame(ax, -620, 330, 860, "(c) G 107-70, a white-dwarf pair")
print("g107_70", s.n, "epochs %.1f-%.1f, from Gaia's line %.0f to %.0f mas" % (s.t.min(), s.t.max(), *np.hypot(*s.y[o[[-1, 0]]].T)))

ax, s = axes[1, 0], Star("gamma_cep")
dt = s.t - s.sol["EPOCH_JYEAR"]
x, f, chi2 = s.fit(s.columns(0.5 * dt**2))
line, line_cov, _ = s.fit(s.columns(np.ones(s.n), s.t - s.t.mean()))
print("gamma_cep at %.1f: %.1f mas from Gaia's line, moving at %.1f +- %.1f mas/yr" % (
    s.t.mean(), np.hypot(*line[:2]), np.hypot(*line[2:]), np.sqrt(line[2:] @ line_cov[2:, 2:] @ line[2:]) / np.hypot(*line[2:])))
year = np.linspace(2006.5, 2017.5, 100)
curve = 0.5 * (year - 2017.5)[:, None] ** 2 * x
ax.plot(*curve.T, color=INK2, lw=0.9, ls=(0, (4, 2)), zorder=3)
for i in range(s.n):
    ellipse(ax, s.y[i], s.epoch_cov(i), alpha=0.6, **light)
ax.plot(*s.y.T, **STAR)
ax.plot(0, 0, "+", color=GAIA, ms=9, mew=1.2)
ax.text(3, 5, "Gaia DR4 (2017.5)", fontsize=7, ha="center", va="center")
ax.text(-51, -32, f"{s.t.min():.1f}", fontsize=7, color=INK2, ha="center")
ax.text(-13, -28, f"{s.t.max():.1f}", fontsize=7, color=INK2, ha="center")
note(ax, "constant\nacceleration", 0.5 * 5.6**2 * x, (-33, -8), ha="center", va="center")
frame(ax, -24, -24, 37, "(d) gamma Cep, a 67-year binary")
print("gamma_cep acceleration", np.round(x, 2), "+-", np.round(np.sqrt(np.diag(f)), 2), "mas/yr2, chi2 %.0f/%d" % (chi2, 2 * s.n - 2), "epochs", s.n)

# --- planet hosts against Gaia's place
for ax, slug, title, name in ((axes[1, 1], "ups_and", "(e) ups And, as Gaia predicts", "ups And"), (axes[1, 2], "eps_eri", "(f) eps Eri, as its orbit predicts", "eps Eri")):
    s = Star(slug)
    x, f, chi2 = s.fit(s.columns(np.ones(s.n)))
    ax.plot(*s.y.T, **dict(STAR, ms=4, alpha=0.45))
    ellipse(ax, x, f, fc="none", ec=TARGET, lw=1.6, zorder=5)
    with fits.open(REPO / f"products/gaia_dr4_{slug}.fits") as h:
        g = Table(h[1].data)
    g = g[g["source_id"] == s.sol["SOURCE_ID"]][0]
    dt = s.t.mean() - s.sol["EPOCH_JYEAR"]
    gaia = [np.hypot(g[a + "_error"], g["pm" + a + "_error"] * dt) for a in ("ra", "dec")]
    ax.plot(0, 0, "+", color=GAIA, ms=9, mew=1.2, zorder=6)
    ellipse(ax, (-6.6, -7.6), np.mean([s.epoch_cov(i) for i in range(s.n)], 0), fc=LIGHT["target"], ec="none")
    ax.text(-6.6, -7.6, "one epoch", fontsize=6.5, ha="center", va="center", color=INK2)
    frame(ax, 1.5, 0, 12.5, title)
    note(ax, "Gaia DR4\nprediction", (0, 0), (-4.2, 5.4), ha="center")
    note(ax, f"mean of\n{s.n} epochs", x + np.array([0.6 * f[0, 0] ** 0.5, 0.8 * f[1, 1] ** 0.5]), (4.5, 10.3), ha="center")
    if slug == "eps_eri":
        ellipse(ax, ORBIT, np.diag(np.square(ORBIT_SD)), fc=INK, ec="none", zorder=6)
        note(ax, "predicted by\nits orbit", (ORBIT[0] - 0.3, ORBIT[1] - ORBIT_SD[1]), (4.2, -4.6), ha="center")
    print(slug, "mean offset", np.round(x, 1), "+-", np.round(np.sqrt(np.diag(f)), 1), "Gaia +-", np.round(gaia, 1), "chi2 %.0f/%d" % (chi2, 2 * s.n - 2), "%.1f-%.1f" % (s.t.min(), s.t.max()))
for ax in axes[1]:
    ax.set_xlabel("East (mas)")
for ax in axes[:, 0]:
    ax.set_ylabel("North (mas)")
save(fig, "gallery")
