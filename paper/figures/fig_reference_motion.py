"""How far the stars of the AU Mic field move between the FGS epochs and Gaia's 2017.5.

Paths on the sky from the Gaia DR4 solutions (proper motion and parallax, as seen from the Earth), with the
epochs of the released FGS orbits marked.  (a) the target; (b) its reference stars, all drawn from a common origin.
"""

from style import *

import reduce_field as rf
from astropy.io import fits
from astropy.time import Time
from picklefgs import refframe
from picklefgs.crossmatch import load_gaia_catalog

SLUG = "au_mic"


def path(gaia, i, jyear):
    """(n, 2) offsets east and north [mas] from the star's barycentric Gaia place at 2017.5."""
    observer = refframe.observer_state(Time(jyear, format="jyear", scale="tdb"))
    p = refframe.propagate_astrometry(*(gaia[k][i] for k in ("ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity")), 2017.5, jyear)
    u = refframe.topocentric_direction(refframe.unit_vectors(p["ra_deg"], p["dec_deg"]), p["parallax_mas"], observer.pos_au)
    east, north = refframe.tangent_basis(gaia["ra"][i], gaia["dec"][i])
    return np.stack([u @ east, u @ north], -1) / refframe.MAS_TO_RAD


def main():
    target = rf.load_targets()[SLUG]
    gaia = load_gaia_catalog(rf.gaia_path(SLUG))
    row = {int(s): i for i, s in enumerate(gaia["source_id"])}
    with fits.open(REPO / f"products/epoch_astrometry/{SLUG}_fgs1r.fits") as h:
        epochs = np.asarray(h["EPOCHS"].data["JYEAR_TDB"], float)
        refs = [int(s) for s in h["REFSTARS"].data["SOURCE_ID"]]
    every = np.linspace(epochs.min() - 0.1, 2017.5, 2500)
    mean = epochs.mean()
    print(f"{len(epochs)} epochs {epochs.min():.2f}-{epochs.max():.2f}, {len(refs)} references")

    fig = plt.figure(figsize=(WIDE, 3.3))
    g = fig.add_gridspec(1, 2, width_ratios=[1, 1.25])
    a, b = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    i = row[target["source_id"]]
    a.plot(*(path(gaia, i, every) / 1000).T, color=TARGET, lw=0.8)
    a.plot(*(path(gaia, i, epochs) / 1000).T, "*", color=TARGET, ms=8, mec="white", mew=0.4)
    a.plot(0, 0, "o", color=GAIA, ms=4)
    print("target moved", np.hypot(*path(gaia, i, np.array([mean]))[0]).round(), "mas")
    b.plot(0, 0, "o", color=GAIA, ms=4, zorder=5)
    for s in refs:
        i = row[s]
        p = path(gaia, i, epochs)
        b.plot(*path(gaia, i, every).T, color=REF, lw=0.7)
        b.plot(*p.T, "o", color=REF, ms=3.6, mec="white", mew=0.3)
        print(s, f"G {gaia['phot_g_mean_mag'][i]:.1f} parallax {gaia['parallax'][i]:.2f}, motion {gaia['pmra'][i]:.1f} {gaia['pmdec'][i]:.1f}; "
              f"mean place of the FGS epochs {p.mean(0).round(0)} mas, farthest {np.hypot(*p.T).max():.0f}")
    a.set(xlabel="east [arcsec]", ylabel="north [arcsec]", title="(a) The target, AU Mic")
    b.set(xlabel="east [mas]", ylabel="north [mas]", title=f"(b) Its {len(refs)} reference stars, from a common origin")
    for ax in (a, b):
        ax.invert_xaxis()
        ax.set_aspect("equal", adjustable="datalim")
    note(a, "Gaia DR4,\n2017.5", (0, 0), (-0.9, 0.25))
    note(a, f"FGS, {epochs.min():.0f}\u2013{epochs.max():.0f}", (-2.1, 2.7), (-0.35, 3.1), ha="center")
    note(b, "a nearby star itself:\nparallax 29 mas", (46, -108), (-40, -150))
    save(fig, "reference_motion")


if __name__ == "__main__":
    main()
