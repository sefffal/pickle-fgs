"""Numbers quoted in Section 5 on differential aberration and light deflection; draws nothing.

    python paper/figures/check_alignment_point.py            # size of the terms, drift of repeated stars
    python paper/figures/check_alignment_point.py --reduce   # nine fields reduced with either reference point

The pipeline removes differential aberration relative to the telescope axis (v1_mode); HST holds the alignment point
of the header (FGSOFFV2, FGSOFFV3).  Both are compared here with the telemetry.
"""

from style import *

import collections
import warnings

import reduce_field as rf
from astropy.io import fits
from picklefgs import dva, refframe

FIELDS = ("ups_and", "dt_cyg", "hd132475", "hd140283", "cnc55", "ell_car", "dq_her", "gk_per", "hd160691", "au_mic")
REDUCED = ("ru_peg", "hd140283", "dt_cyg", "dq_her", "uv_oct", "su_dra", "hd160691", "gj1245", "au_mic")


def header_point(field, rootname):
    for p in sorted((rf.raw_dir(field) / rootname.lower()).glob("*")):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                h = fits.getheader(p, 0)
                return dva.alignment_point(1, float(h["FGSOFFV2"]), float(h["FGSOFFV3"]))
        except (OSError, KeyError, fits.VerifyError):
            continue
    return None


def state(m):
    return refframe.observer_state(m.time, m.hst_pos_km, m.hst_vel_km_s), dva.attitude_quaternion(m.ra_v1_deg, m.dec_v1_deg, m.roll_v3_deg, 1)


def corrected(m, point):
    o, q = state(m)
    if point is None:
        return dva.deaberrate_xy(m.x_arcsec, m.y_arcsec, o.vel_km_s, q, fgs=1, astfgs=1, v1_mode=True)
    return dva.deaberrate_xy(m.x_arcsec, m.y_arcsec, o.vel_km_s, q, point, fgs=1, astfgs=1)


def survey():
    r, p = np.meshgrid(np.linspace(600, 840, 9), np.radians(np.linspace(-41.6, 41.6, 15)))
    x, y = (r * np.sin(p)).ravel(), (r * np.cos(p)).ravel()
    affine = np.column_stack([np.ones(x.size), x / 500, (y - 725) / 500])
    size, drift = [], collections.defaultdict(list)
    for field in FIELDS:
        orbits = collections.defaultdict(list)
        for e in rf.census(field):
            if e.median.fgs == 1:
                orbits[e.median.rootname[:6]].append(e)
        for v in orbits.values():
            v = sorted(v, key=lambda e: e.median.time.mjd)
            point = header_point(field, v[0].median.rootname)
            if point is None or len(v) < 8:
                continue
            d = []
            for e in (v[0], v[-1]):
                o, q = state(e.median)
                a = np.stack(dva.deaberrate_xy(x, y, o.vel_km_s, q, point, fgs=1, astfgs=1), 1) - np.stack([x, y], 1)
                b = np.stack(dva.deaberrate_xy(x, y, o.vel_km_s, q, fgs=1, astfgs=1, v1_mode=True), 1) - np.stack([x, y], 1)
                ra, dec = dva.xy_to_sky(x, y, e.median.ra_v1_deg, e.median.dec_v1_deg, e.median.roll_v3_deg, 1)
                u = refframe.unit_vectors(ra, dec)
                bend = (refframe.deflect_sunlight(u, o) - u) / refframe.MAS_TO_RAD
                d.append((a * 1e3, b * 1e3, bend))
            (a0, b0, g0), (a1, b1, _) = d
            rest = lambda z: np.linalg.norm(z - affine @ np.linalg.lstsq(affine, z, rcond=None)[0], axis=1).max()  # noqa: E731
            size.append((np.linalg.norm(a0, axis=1).max(), np.linalg.norm(a1 - a0, axis=1).max(), rest(a0 - b0), np.linalg.norm(((a1 - b1) - (a0 - b0)).mean(0)),
                         np.linalg.norm(g0.mean(0)), np.linalg.norm(g0 - g0.mean(0), axis=1).max(), rest(g0)))
            # stars seen more than once: free place per star, drift linear and quadratic in time
            good = [e for e in v if max(e.median.mad_x_arcsec, e.median.mad_y_arcsec) * 1.4826 / np.sqrt(e.median.n_finelock) < 1e-3]
            n = collections.Counter(e.targname + e.filter for e in good)
            good = [e for e in good if n[e.targname + e.filter] > 1]
            names = sorted({e.targname + e.filter for e in good})
            if len(good) - len(names) < 6:
                continue
            t = np.array([e.median.time.mjd for e in good])
            t = (t - t.mean()) * 144.0
            m = np.column_stack([np.array([[e.targname + e.filter == k for k in names] for e in good], float), t, t**2])
            for name, q in (("axis", None), ("alignment point", point)):
                z = np.array([corrected(e.median, q) for e in good]) * 1e3
                z -= z.mean(0)
                c = np.linalg.lstsq(m, z, rcond=None)[0]
                scatter = np.sqrt(((z - m @ c) ** 2).sum(0) / (len(good) - np.linalg.matrix_rank(m)))
                drift[name].append(np.concatenate([np.abs(c[-2]), scatter]))
    size = np.array(size)
    print(f"{len(size)} orbits of {len(FIELDS)} fields; median and largest over the orbits [mas]")
    for name, c in zip(("differential aberration in the first exposure, largest in the pickle", "  its change until the last exposure",
                        "  axis minus alignment point after a plate fit", "  their common shift, change within the orbit",
                        "light deflection", "  its largest difference across the pickle", "  after a plate fit"), size.T):
        print(f"  {name:70s} {np.median(c):.5f} {c.max():.5f}")
    for name, v in drift.items():
        v = np.median(v, 0)
        print(f"  corrected about the {name}: {len(drift[name])} orbits, median drift x {v[0]:.2f} y {v[1]:.2f} mas per 10 min, scatter x {v[2]:.2f} y {v[3]:.2f} mas")


def reduce_both():
    warnings.simplefilter("ignore")
    original, points, targets = dva.deaberrate_xy, {}, rf.load_targets()

    def patched(x, y, vel, q, align_xy=None, *, fgs, astfgs, v1_mode=False):
        point = points.get((x, y)) if np.isscalar(x) else None
        if point is None:
            return original(x, y, vel, q, align_xy, fgs=fgs, astfgs=astfgs, v1_mode=v1_mode)
        return original(x, y, vel, q, point, fgs=fgs, astfgs=astfgs)

    for slug in REDUCED:
        dva.deaberrate_xy = original
        a = rf.reduce_entry(targets[slug])[0]
        points.clear()
        points.update({(e.median.x_arcsec, e.median.y_arcsec): header_point(targets[slug]["field"], e.median.rootname) for e in rf.census(targets[slug]["field"])})
        dva.deaberrate_xy = patched
        b = rf.reduce_entry(targets[slug])[0]
        f = lambda r: (r.product.meta["plx_check_mas"], r.product.meta["plx_check_sigma"], r.joint.hyper["ref_y"], r.joint.ln_like)  # noqa: E731
        print(f"  {slug:10s} parallax {f(a)[0]:.2f} -> {f(b)[0]:.2f}, error {f(a)[1]:.2f} -> {f(b)[1]:.2f}, reference noise in y {f(a)[2]:.2f} -> {f(b)[2]:.2f}, "
              f"ln L {f(b)[3] - f(a)[3]:+.1f}, without a header point {sum(p is None for p in points.values())}", flush=True)


if __name__ == "__main__":
    reduce_both() if "--reduce" in sys.argv else survey()
