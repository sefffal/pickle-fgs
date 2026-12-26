"""Shared by the figures of the calibration section: the M35 exposures as the calibration uses them, the fits
of the two eras, the pointings on the sky, and NGC 5617 on both sides of the realignment.

Run it to print the numbers quoted in the section that no figure script prints.  The first run reads the raw
telemetry (two minutes) and keeps the measured positions in products/cache, or in $PICKLEFGS_CACHE.
With --ablation: the table of held-out errors.  With --science: what a science orbit measures of the plate shape."""

from style import *

import functools

from astropy.io import fits

import build_fgs1r_model as bm
import plate_shape
from picklefgs import crossmatch, dva, fgs1r_select, fitdata, geometry, science, sse_gp
from picklefgs.jointplates import PlateShape

CACHE = Path(os.environ.get("PICKLEFGS_CACHE", REPO / "products/cache"))
SPLIT = fgs1r_select.REALIGNMENT_JYEAR
#: pickle outline (Instrument Handbook, section 2.6.1): radii [arcsec], half angles [deg]
R1, R2, AZ1, AZ2 = 600.0, 840.0, 83.3 / 2, 85.0 / 2
#: part of the pickle in which the M35 stars were measured
FOOT_R, FOOT_AZ = (630.0, 825.0), 37.0


def outline(r1=R1, r2=R2, n=80):
    a, b = np.radians(np.linspace(-AZ1, AZ1, n)), np.radians(np.linspace(AZ2, -AZ2, n))
    x, y = np.r_[r1 * np.sin(a), r2 * np.sin(b)], np.r_[r1 * np.cos(a), r2 * np.cos(b)]
    return np.r_[x, x[0]], np.r_[y, y[0]]


def footprint(nr, naz):
    """Grid of points (x, y) [arcsec] over the part of the pickle that M35 calibrates, and their area weights."""
    r, a = np.meshgrid(np.linspace(*FOOT_R, nr), np.radians(np.linspace(-FOOT_AZ, FOOT_AZ, naz)))
    return np.column_stack([(r * np.sin(a)).ravel(), (r * np.cos(a)).ravel()]), r.ravel()


def polar_grid(step=62.0):
    """Points spread evenly over the calibrated part, for drawing arrows."""
    out = []
    for r in np.linspace(FOOT_R[0] + 5, FOOT_R[1] - 5, 4):
        n = int(round(2 * np.radians(FOOT_AZ) * r / step)) + 1
        a = np.radians(np.linspace(-FOOT_AZ, FOOT_AZ, n))
        out.append(np.column_stack([r * np.sin(a), r * np.cos(a)]))
    return np.vstack(out)


def remove_linear(xy, z, w=None, at=None, z_at=None):
    """``z`` (n, 2) minus the best plate (shift and linear terms, 6 parameters); optionally the
    same plate removed at other places."""
    c0 = xy.mean(0)
    a = lambda p: np.column_stack([np.ones(len(p)), (p - c0) / 100])  # noqa: E731
    s = np.sqrt(np.ones(len(xy)) if w is None else w)[:, None]
    c = np.linalg.lstsq(a(xy) * s, z * s, rcond=None)[0]
    return (z if at is None else z_at) - a(xy if at is None else at) @ c, c


def rigid(p, q):
    """Points p shifted and turned to fit q best."""
    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
    return (p - pc) @ u @ np.diag([1, np.sign(np.linalg.det(u @ vt))]) @ vt + qc


def rms(z, w=None):
    """Length of the rms vector of z (n, 2)."""
    return float(np.sqrt(np.average((z**2).sum(1), weights=w)))


@functools.lru_cache
def proposals():
    return {p: bm.prep_proposal(p, CACHE) for p in bm.PROPOSALS}


@functools.lru_cache
def eras():
    """[(dataset, fit)] before and after the realignment: exactly the solves of the calibration model."""
    parts = ([], [])
    for ds in proposals().values():
        parts[int(bm.jyear(ds, slice(None)) > SPLIT)].append(ds)
    out = []
    for p in parts:
        ds = fitdata.concat_datasets(p)
        fit = fitdata.fit_instrument(ds, mask=ds.use, drift=2, ss_params=True, ss_groups=bm.epoch_groups(ds))
        out.append((ds, fit))
    model = np.load(fgs1r_select.path())
    assert all(np.allclose(f.coeffs, c) for (_, f), c in zip(out, model["coeffs"])), "not the released model"
    return out


def attitudes(proposal):
    """{orbit: (RA, Dec of the optical axis, roll of V3 [deg])} as commanded."""
    out = {}
    for f in sorted((REPO / bm.PROPOSALS[proposal]).glob("*/*_a1f.fits")):
        if f.name[:6] not in out:
            h = fits.getheader(f)
            out[f.name[:6]] = (h["PRAV1"], h["PDECV1"], h["PROLV3"])
    return out


def correction(xy, jyear, era):
    """What the calibration adds to a measured position [mas]: distortion, selector offsets, scale and shear."""
    m = fgs1r_select.load()
    j = geometry.ss_params_jacobian(xy[:, 0], xy[:, 1], 1)
    s, plus, cross = PlateShape.load(fgs1r_select.plate_shape_path()).at(jyear)[0]
    u = xy / 100
    linear = np.column_stack([(s + plus) * u[:, 0] + cross * u[:, 1], cross * u[:, 0] + (s - plus) * u[:, 1]])
    return (fitdata.ofad_basis(*xy.T, m.rnorm) @ m.coeffs[era].T + np.einsum("mij,j->mi", j, m.ss_at([jyear])[0])) * 1e3 + linear


#: NGC 5617, proposal 11964: three orbits at one commanded pointing on each side of 2009 January 22
NGC_BEFORE, NGC_AFTER = ("fb9p01", "fb9p02", "fb9p03"), ("fb9p05", "fb9p06", "fb9p07")
NGC_PAIR = "11964_13"  #: two stars 0.21 arcsec apart in Gaia DR4; FGS locks on either


@functools.lru_cache
def ngc5617():
    f = CACHE / f"ds_ngc5617_v{crossmatch.MEDIAN_VERSION}.npz"
    if f.is_file():
        return fitdata.FitDataset.load(f)
    gaia, raw = crossmatch.load_gaia_catalog(REPO / "products/gaia_dr4_ngc5617.fits"), REPO / "data/raw/ngc5617/mastDownload/HST"
    first = crossmatch.crossmatch_directory(raw, gaia)
    ds = fitdata.build_fit_dataset(crossmatch.crossmatch_directory(raw, gaia, crossmatch.MIN_FINELOCK,
                                                                   crossmatch.alignment_offset(first)), gaia, apply_dva=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    ds.save(f)
    return ds


def star_places(orbits):
    """{star: (place (2,), error (2,))} [arcsec] on the detector during the first of ``orbits``; no catalog is
    used.  The other orbits may be shifted, turned and stretched, and every orbit drifts as a quadratic in time."""
    ds = ngc5617()
    q = np.flatnonzero(np.isin(ds.orbit_id, orbits) & (ds.target_id != NGC_PAIR))
    while True:
        st, s = np.unique(ds.target_id[q], return_inverse=True)
        xy, t = np.stack([ds.x[q], ds.y[q]], 1), ds.time_mjd_utc[q] * 1440
        cols = [np.eye(st.size)[s]]
        for k, o in enumerate(orbits):
            on = ds.orbit_id[q] == o
            dt = np.where(on, t - t[on].mean(), 0.0) / 20
            cols += [dt[:, None], dt[:, None] ** 2]
            if k:
                cols.append(on[:, None] * np.column_stack([np.ones(q.size), (xy - [0, 700]) / 100]))
        a = np.hstack(cols)
        c = np.linalg.lstsq(a, xy, rcond=None)[0]
        res, dof = xy - a @ c, q.size - a.shape[1]
        sig = np.maximum(1.4826 * np.median(np.abs(res), 0) * np.sqrt(q.size / dof), 1e-3)
        worst = (np.abs(res) / sig).max(1)
        if worst.max() < 4:
            break
        q = np.delete(q, worst.argmax())
    var = np.outer(np.diag(np.linalg.inv(a.T @ a)), (res**2).sum(0) / dof)
    return {n: (c[i], np.sqrt(var[i])) for i, n in enumerate(st)}


def change(b, a):
    """Common stars of two :func:`star_places`: places in b and in a, and the error of the change [mas]."""
    st = sorted(set(a) & set(b))
    return (np.array([b[s][0] for s in st]), np.array([a[s][0] for s in st]),
            np.array([np.hypot(a[s][1], b[s][1]) for s in st]) * 1e3)


def self_calibration(proposal, prior=1.0):
    """What happens if the star positions are solved together with the distortion.

    One program, plates with shift, rotation and quadratic drift, one distortion (13 terms per axis and shear).
    Solved once with the stars at their Gaia DR4 places and once with two free shifts per star; the scale is then
    held, because a stretched catalog and a stretched detector give the same data.  ``prior``: width of the prior on
    the shifts [arcsec]; 1 fixes nothing but the shift and rotation of the whole catalog.  Returns a dictionary, mas."""
    ds, at = proposals()[proposal], attitudes(proposal)
    m, n = ds.use, int(ds.use.sum())
    x, y = ds.x[m], ds.y[m]
    o, s = np.unique(ds.orbit_id[m], return_inverse=True)[1], np.unique(ds.star[m], return_inverse=True)[1]
    e, st, no, ns = np.eye(o.max() + 1)[o], np.eye(s.max() + 1)[s], o.max() + 1, s.max() + 1
    j = science._sky_offset_jacobian(ds, m, *np.array([at[str(v)] for v in ds.orbit_id]).T)
    t = ds.time_mjd_utc[m] * 1440
    dt = (e * (t - (e.T @ t / e.sum(0))[o])[:, None]) / 20
    dt2 = dt**2

    def shared(x, y):
        b, u, v = fitdata.ofad_basis(x, y), x[:, None] / 1000, (y[:, None] - 720) / 1000
        z = np.zeros_like(b)
        return np.vstack([np.hstack([b, z, u, u, v]), np.hstack([z, b, v, -v, u])])  # ..., scale, plus, cross

    z, u, v = np.zeros((n, no)), x[:, None] / 1000, (y[:, None] - 720) / 1000
    plates = np.vstack([np.hstack([e, z, -e * v, dt, dt2, z, z]), np.hstack([z, e, e * u, z, z, dt, dt2])])
    a, data = np.hstack([plates, shared(x, y)]), np.concatenate([ds.xi[m] - x, ds.eta[m] - y])
    base = np.linalg.lstsq(a, data, rcond=None)[0]
    r0 = data - a @ base
    sig = np.sqrt((r0**2).sum() / (2 * n - a.shape[1]))
    stars = -np.vstack([np.hstack([st * j[:, i, 0:1], st * j[:, i, 1:2]]) for i in (0, 1)])
    fixed = np.delete(a, plates.shape[1] + 26, axis=1)
    f = np.vstack([np.hstack([fixed, stars]), np.hstack([np.zeros((2 * ns, fixed.shape[1])), np.eye(2 * ns) * sig / prior])])
    sol = np.linalg.lstsq(f, np.concatenate([r0, np.zeros(2 * ns)]), rcond=None)[0]
    r1 = r0 - f[:2 * n] @ sol
    p, w = footprint(9, 25)
    h = np.delete(shared(*p.T), 26, axis=1)

    def field(q):
        """Distortion function of parameters q (28, k), without shift, rotation and scale."""
        d, k = h @ q, len(p)
        c, one, zero = (p - p.mean(0)) / 100, np.ones(k), np.zeros(k)
        g = np.column_stack([np.r_[one, zero], np.r_[zero, one], np.r_[-c[:, 1], c[:, 0]], np.r_[c[:, 0], c[:, 1]]])
        return d - g @ np.linalg.lstsq(g, d, rcond=None)[0]

    def formal(design, i):
        nn = np.linalg.norm(design, axis=0)
        _, sv, vt = np.linalg.svd(design / nn, full_matrices=False)
        half = (vt.T / sv / nn[:, None])[i] * sig * 1e3
        return np.sqrt(np.average((field(half) ** 2).sum(1), weights=np.r_[w, w]) * 2)

    i = slice(plates.shape[1], plates.shape[1] + 28)
    d = field(sol[i][:, None])[:, 0].reshape(2, -1).T * 1e3
    return dict(exposures=n, orbits=int(no), stars=int(ns), rms_fixed=1e3 * np.sqrt((r0**2).mean()), rms_free=1e3 * np.sqrt((r1**2).mean()),
                change_rms=rms(d, w), change_max=float(np.hypot(*d.T).max()), formal_fixed=formal(fixed, i), formal_free=formal(f, i))


def selector_numbers():
    """Error of the selector model at held-out monitoring orbits, against straight interpolation [mdeg]."""
    f = np.load(fgs1r_select.path())
    t, y, e = f["sse_epoch_jyear"], f["sse_offsets_deg"] * 1e3, f["sse_era_index"]
    for k in (0, 1):
        tt = t[e == k]
        for a, name in enumerate(("rho", "kappa")):
            v, r = y[e == k, a], []
            for i in range(1, tt.size - 1):
                j = np.arange(tt.size) != i
                if k == 0:
                    grid = sse_gp.fit_grid(tt[j], v[j])
                    mu, c = sse_gp.posterior_mixture(tt[j], v[j], grid, tt[i:i + 1])
                    noise = grid[:, 0] @ grid[:, 3] ** 2
                else:
                    h = sse_gp.fit_orbit_scatter(tt[j], v[j], f["sse_gp_hyp"][k, a, 2])
                    mu, c = sse_gp.posterior(tt[j], v[j], h, tt[i:i + 1])
                    noise = h[2] ** 2
                r.append((v[i] - mu[0], (v[i] - mu[0]) / np.sqrt(c[0, 0] + noise), v[i] - np.interp(tt[i], tt[j], v[j])))
            r = np.sqrt((np.array(r) ** 2).mean(0))
            print(f"  {('before', 'after')[k]} {name}: held-out error {r[0]:.3f}, chi {r[1]:.2f}, interpolation {r[2]:.3f} mdeg ({len(tt) - 2} epochs)")


def late_memory():
    """Log likelihood of the offsets after 2009 against the correlation time of their scatter [yr]; the measurement
    error is that of the calibration solve and the amplitude is fitted."""
    from scipy.optimize import minimize_scalar

    f = np.load(fgs1r_select.path())
    i, ell = f["sse_era_index"] == 1, (1e-5, 0.03, 0.1, 0.3, 1.0)
    t = f["sse_epoch_jyear"][i]
    for a, name in enumerate(("rho", "kappa")):
        y, w = f["sse_offsets_deg"][i, a] * 1e3, f["sse_gp_hyp"][1, a, 2]
        fit = [minimize_scalar(lambda x: sse_gp.neg_log_marginal((np.exp(x), q, w), t, y, t.mean()), bounds=(-6, 3), method="bounded").fun
               for q in ell]
        print(f"  after {name}: ln L", dict(zip(ell, np.round(np.negative(fit), 1).tolist())))


def ablation():
    """Held-out error [mas] of the model, and with a part of it left out or something added: every star is left out
    in turn and predicted.  About ten minutes."""
    def score(label, ds, groups, **kw):
        q = dict(drift=2, ss_params=True, ss_groups=groups) | kw
        x, y = fitdata.cross_validate_by_star(ds, **q)
        late = np.array([bm.jyear(ds, ds.orbit_id == o) > SPLIT for o in np.unique(ds.orbit_id)])[ds.orbit]
        for sel, era in ((~late, "before"), (late, "after")):
            i = np.isfinite(x) & sel
            if i.any():
                print(f"  {era} {label}: {1e3 * np.sqrt(np.mean(x[i]**2)):.2f}/{1e3 * np.sqrt(np.mean(y[i]**2)):.2f}", flush=True)

    for ds, _ in eras():
        g = bm.epoch_groups(ds)
        for label, kw in (("full model", {}), ("no drift", dict(drift=0)), ("linear drift", dict(drift=1)),
                          ("one selector setting", dict(ss_params=False, ss_groups=None)),
                          ("with the Fourier series", dict(fourier=True)), ("with two breathing harmonics", dict(breathing=2))):
            score(label, ds, g, **kw)
    both = fitdata.concat_datasets([ds for ds, _ in eras()])
    score("one polynomial for both eras", both, bm.epoch_groups(both))


def sparse_orbits(noise=2.0):
    """How well each orbit of the released science fields could measure the scale from its own reference stars, with
    ``noise`` mas per exposure and nothing else wrong [mas per 100 arcsec].  Reduces every star: about 15 minutes."""
    import warnings

    import reduce_field as rf
    warnings.simplefilter("ignore")
    out = []
    for entry in rf.load_targets().values():
        field = rf.reduce_entry(entry)[0].field
        ds, ref = field.ds, field.ds.use & (field.role == "ref")
        for o in np.unique(ds.orbit[ref]):
            i = np.flatnonzero(ref & (ds.orbit == o))
            xy, t = np.stack([ds.x[i], ds.y[i]], 1), ds.time_mjd_utc[i]
            a = np.column_stack([np.ones(i.size), (xy - xy.mean(0)) / 100, (t - t.mean()) * 144])
            ok = np.linalg.matrix_rank(a) == 4
            out.append((np.unique(ds.star[i]).size, 0.5 * noise * np.sqrt(np.trace(np.linalg.inv(a.T @ a)[1:3, 1:3])) if ok else np.inf))
    n, e = np.array(out).T
    print(f"  {n.size} orbits, median {np.median(n):.0f} reference stars; scale to {np.median(e):.2f}, with 3 stars {np.median(e[n == 3]):.2f}, "
          f"4 {np.median(e[n == 4]):.2f}, 5 {np.median(e[n == 5]):.2f}, 8 {np.median(e[n == 8]):.2f}")


def main():
    if "--ablation" in sys.argv:
        return ablation()
    if "--science" in sys.argv:
        return sparse_orbits()
    model, npz = fgs1r_select.load(), np.load(fgs1r_select.path())
    p, w = footprint(13, 41)
    for k, (ds, fit) in enumerate(eras()):
        u = ds.use
        cen = np.hypot(ds.x[u], ds.y[u] - 720) < 150
        res = np.stack([fit.res_x[u], fit.res_y[u]], 1) * 1e3
        print(("before", "after")[k], f"{u.sum()} exposures used of {len(ds)}, {ds.n_orbits} orbits, {np.unique(ds.star[u]).size} stars, "
              f"rms {np.sqrt((res**2).mean(0)).round(2)}, within 150\" of the center {np.sqrt((res[cen]**2).mean(0)).round(2)}, "
              f"elsewhere {np.sqrt((res[~cen]**2).mean(0)).round(2)} mas; "
              f"noise of one epoch's selector offsets {bm.epoch_noise(fit, int(bm.epoch_groups(ds).max()) + 1).round(3)} mdeg")
    dist = [fitdata.ofad_basis(*p.T, model.rnorm) @ c.T * 1e3 for c in model.coeffs]
    d = [remove_linear(p, z, w)[0] for z in dist]
    print("distortion without its linear part, rms and largest [mas]:", [(round(rms(z, w)), round(np.hypot(*z.T).max())) for z in d])
    for name, z in (("1 mdeg rho", (1, 0)), ("1 mdeg kappa", (0, 1)), ("drift 2000.65-2008.96", (model.ss_at([2008.96]) - model.ss_at([2000.65]))[0] * 1e3)):
        q = geometry.ss_params_jacobian(*p.T, 1) @ np.array(z)  # arcsec/deg = mas/mdeg
        print(f"{name} {np.round(z, 2)} mdeg moves stars by {rms(q - np.average(q, axis=0, weights=w), w):.1f} mas rms after a shift, "
              f"{rms(remove_linear(p, q, w)[0], w):.1f} after a linear plate")
    for t in (2004.5, 2009.0, 2009.1, 2012.0, 2016.6):
        print(f"selector error at {t}:", (np.sqrt(model.ss_cov([t])[:, 0, 0]) * 1e3).round(3), "mdeg")
    print("scatter without memory after 2009 (amplitude, measurement error):", npz["sse_gp_hyp"][1][:, [0, 2]].round(2).tolist())
    selector_numbers()
    late_memory()
    for q in ("8469", "11870"):
        for prior in (1.0, 0.023):
            print(q, f"stars free within {prior} arcsec:", {k: round(float(v), 2) for k, v in self_calibration(q, prior).items()})


if __name__ == "__main__":
    main()
