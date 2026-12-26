"""Science-field reduction against a constructed truth (no data files needed)."""

from pathlib import Path

import numpy as np
from astropy.time import Time

from picklefgs import dva, refframe
from picklefgs import fitdata as fd
from picklefgs import science as sc
from picklefgs.crossmatch import natural_place

REPO = Path(__file__).resolve().parents[1]
# --- synthetic ground truth ----------------------------------------------------


def _synthetic_field(rolls, seed=7, wedge_mas=(6.0, -3.0), plx=5.0, pm=(3.0, -2.0),
                     rv_kms=0.0, noise_mas=0.1, witness=True, n_target=3,
                     ref_sky_offsets_mas=None, star_offset_prior_mas=None):
    """Construct a ScienceField with known truth through the real forward chain.

    One orbit per roll over ~2 yr; 5 reference stars (Gaia-anchored, exact),
    identity plates, a small synthetic OFAD, zero SSE trend; the target and
    (optionally) a witness star carry the detector-frame wedge.

    ``ref_sky_offsets_mas`` (5, 2): per-reference catalog error injection --
    the star is truly at catalog + Delta, so its catalog-anchored xi/eta is
    smaller than the measured chain by J_sky @ Delta.
    ``star_offset_prior_mas``: solve the plates with per-star nuisance
    offsets of this prior width (science.StarOffsets) instead of the plain
    decoupled plate fit.
    """
    rng = np.random.default_rng(seed)
    n_orb = len(rolls)
    ra0, dec0 = 150.0, 30.0
    t0 = 56000.0
    times = t0 + np.linspace(0, 730, n_orb)

    coeffs = np.zeros((2, 13))
    coeffs[0, :3] = (0.05, -0.03, 0.02)  # small quadratic OFAD [arcsec]
    coeffs[1, :3] = (-0.04, 0.02, 0.03)
    model = sc.FrozenModel(
        coeffs=coeffs, rnorm=1000.0, sse_t0_jyear=2012.0,
        sse_const_deg=np.zeros(2), sse_rate_deg_yr=np.zeros(2),
        # calibration support must bracket the synthetic observation span
        # (2012.2-2014.2): FrozenModel.ss_at refuses to extrapolate the SSE
        # trend more than SS_EXTRAPOLATION_MARGIN_YEAR beyond it.
        sse_epoch_jyear=np.array([2011.0, 2014.5]),
        floor_labels=np.array(["synth"]),
        sigma_sys_arcsec=np.array([[2e-3, 2e-3]]),
        sigma_star_arcsec=np.array([[1e-3, 1e-3]]),
    )

    # reference stars: fixed detector home positions, catalog built so that
    # xi(gaia natural place under each orbit's attitude) == plate+OFAD chain
    ref_xy = np.array([[-150.0, 700.0], [120.0, 760.0], [-40.0, 640.0],
                       [60.0, 690.0], [-100.0, 780.0]])
    wit_xy = np.array([30.0, 750.0])

    cat_true = dict(
        ra=np.array([ra0]), dec=np.array([dec0]), parallax=np.array([plx]),
        pmra=np.array([pm[0]]), pmdec=np.array([pm[1]]),
        radial_velocity=np.array([rv_kms]),
    )

    rows = dict(rootname=[], target_id=[], orbit_id=[], source_id=[], fgs=[],
                t=[], x=[], y=[], sx=[], sy=[], xi=[], eta=[], use=[],
                role=[], filt=[], rav=[], decv=[], roll=[])

    def add_row(oid, sid, tid, role, filt, x, y, xi, eta, att, tm):
        rows["rootname"].append(f"{oid}{len(rows['rootname']):02d}m")
        rows["target_id"].append(tid)
        rows["orbit_id"].append(oid)
        rows["source_id"].append(sid)
        rows["fgs"].append(1)
        rows["t"].append(tm)
        rows["x"].append(x)
        rows["y"].append(y)
        rows["sx"].append(1e-4)
        rows["sy"].append(1e-4)
        rows["xi"].append(xi)
        rows["eta"].append(eta)
        rows["use"].append(role == "ref")
        rows["role"].append(role)
        rows["filt"].append(filt)
        rows["rav"].append(att[0])
        rows["decv"].append(att[1])
        rows["roll"].append(att[2])

    w_as = np.asarray(wedge_mas) * 1e-3
    for o, (roll, tm) in enumerate(zip(rolls, times)):
        att = (ra0 + 0.02, dec0 - 0.03, roll)
        oid = f"synth{o}"
        # refs: pick xi = plate(x)+OFAD (identity plate, delta-ss = 0) + noise;
        # stagger times within the orbit so the drift column has support
        for s, (x, y) in enumerate(ref_xy):
            b = fd.ofad_basis(np.array([x]), np.array([y]), model.rnorm)
            ofad = (b @ model.coeffs.T)[0]
            xi = x + ofad[0] + rng.normal(0, noise_mas * 1e-3)
            eta = y + ofad[1] + rng.normal(0, noise_mas * 1e-3)
            add_row(oid, 100 + s, f"REF-{s}", "ref", "F583W", x, y, xi, eta, att,
                    tm + 0.004 * s)
        # target: true natural place -> true detector position via fixed point,
        # measured = true + detector wedge (+ noise); several visits per orbit
        # exercise the normal-point averaging
        for v in range(n_target):
            tv = Time(tm + 0.002 + 0.006 * v, format="mjd", scale="utc")
            ra_n, dec_n = natural_place(cat_true, tv)
            xt, yt = dva.sky_to_xy(ra_n, dec_n, *att, 1)
            xi_t = np.array([float(xt[0]), float(yt[0])])
            p = xi_t.copy()
            for _ in range(6):  # invert x + OFAD(x) = xi_t
                b = fd.ofad_basis(p[:1], p[1:], model.rnorm)
                p = xi_t - (b @ model.coeffs.T)[0]
            meas = p + w_as + rng.normal(0, noise_mas * 1e-3, 2)
            add_row(oid, -1, "TARGET", "target", "F5ND", meas[0], meas[1],
                    np.nan, np.nan, att, tm + 0.002 + 0.006 * v)
        if witness:
            # witness: Gaia-anchored star whose measured position carries the
            # same detector wedge; xi = chain(true position), like the refs
            x, y = wit_xy
            b = fd.ofad_basis(np.array([x]), np.array([y]), model.rnorm)
            ofad = (b @ model.coeffs.T)[0]
            xi = x + ofad[0] + rng.normal(0, noise_mas * 1e-3)
            eta = y + ofad[1] + rng.normal(0, noise_mas * 1e-3)
            add_row(oid, 200, "WIT", "wedge", "F5ND", x + w_as[0], y + w_as[1],
                    xi, eta, att, tm + 0.004)

    n = len(rows["rootname"])
    ds = fd.FitDataset(
        rootname=np.asarray(rows["rootname"]),
        target_id=np.asarray(rows["target_id"]),
        orbit_id=np.asarray(rows["orbit_id"]),
        orbit=np.unique(rows["orbit_id"], return_inverse=True)[1].astype(np.int32),
        source_id=np.asarray(rows["source_id"], dtype=np.int64),
        star=np.unique(rows["source_id"], return_inverse=True)[1].astype(np.int32),
        fgs=np.asarray(rows["fgs"], dtype=np.int16),
        time_mjd_utc=np.asarray(rows["t"]),
        x=np.asarray(rows["x"]),
        y=np.asarray(rows["y"]),
        sigma_x=np.asarray(rows["sx"]),
        sigma_y=np.asarray(rows["sy"]),
        n_finelock=np.full(n, 1000, dtype=np.int32),
        xi=np.asarray(rows["xi"]),
        eta=np.asarray(rows["eta"]),
        gmag=np.full(n, 12.0),
        ruwe=np.full(n, np.nan),
        use=np.asarray(rows["use"]),
        dva_corrected=True,
    )
    role = np.asarray(rows["role"])
    rav = np.asarray(rows["rav"])
    decv = np.asarray(rows["decv"])
    rol = np.asarray(rows["roll"])
    # frozen terms subtracted from fitted (ref) rows, as reduce_field does
    anchored = role == "ref"
    terms = sc.frozen_field_terms(ds, model, anchored)
    ds.xi[anchored] -= terms[:, 0]
    ds.eta[anchored] -= terms[:, 1]
    if ref_sky_offsets_mas is not None:
        offs = np.asarray(ref_sky_offsets_mas) * 1e-3  # arcsec, (5, 2)
        jac = sc._sky_offset_jacobian(ds, anchored, rav, decv, rol)
        d_row = offs[ds.source_id[anchored] - 100]
        ds.xi[anchored] -= np.einsum("mj,mj->m", jac[:, 0, :], d_row)
        ds.eta[anchored] -= np.einsum("mj,mj->m", jac[:, 1, :], d_row)
    so = None
    if star_offset_prior_mas is None:
        fit = fd.fit_instrument(ds, ofad=False, mask=ds.use, drift=1)
    else:
        jfit = sc._sky_offset_jacobian(ds, ds.use, rav, decv, rol)
        fit, so = sc._fit_plates_with_offsets(
            ds, ds.use, 1, jfit, star_offset_prior_mas
        )
    return sc.ScienceField(
        ds=ds, role=role, filter=np.asarray(rows["filt"]),
        ra_v1=rav, dec_v1=decv, roll_v3=rol, fit=fit, model=model,
        offset_xy=(0.0, 0.0), n_clip=0, star_offsets=so,
    ), cat_true, np.asarray(wedge_mas)


def test_synthetic_wedge_witness_and_astrometry():
    """End-to-end synthetic truth: plates recovered, witness measures the wedge,
    the GN fit recovers parallax/PM/wedge through the real forward chain."""
    # rolls interleaved against time: a monotone roll sequence correlates the
    # wedge's sky projection with the epoch and leaks it into PM
    field, cat, wedge = _synthetic_field(
        rolls=[0.0, 180.0, 90.0, 270.0, 0.0, 180.0, 90.0, 270.0]
    )
    # plates: residuals at the injected noise level
    assert field.fit.rms_mas[0] < 1.0 and field.fit.rms_mas[1] < 1.0

    w, sig, per = sc.wedge_witness(field)
    assert np.all(np.abs(w - wedge) < 1.0)  # 0.5 mas noise, 8 exposures
    assert per.shape == (8, 2)

    af = sc.fit_target_astrometry(field, wedge="fit")
    p = dict(zip(af.param_names, af.params))
    assert abs(p["parallax_mas"] - cat["parallax"][0]) < 0.8
    assert abs(p["pmra_mas_yr"] - cat["pmra"][0]) < 0.8
    assert abs(p["pmdec_mas_yr"] - cat["pmdec"][0]) < 0.8
    assert abs(p["wedge_x_mas"] - wedge[0]) < 1.2
    assert abs(p["wedge_y_mas"] - wedge[1]) < 1.2
    # position recovered: compare to the truth propagated to the fit epoch
    prop = refframe.propagate_astrometry(
        cat["ra"], cat["dec"], cat["parallax"], cat["pmra"], cat["pmdec"],
        None, epoch_from=refframe.GAIA_EPOCH, epoch_to=af.epoch_jyear,
    )
    dra = (p["ra_deg"] - prop["ra_deg"][0]) * 3600e3 * np.cos(np.radians(p["dec_deg"]))
    ddec = (p["dec_deg"] - prop["dec_deg"][0]) * 3600e3
    assert abs(dra) < 1.0 and abs(ddec) < 1.0
    assert af.chi2red < 3.0

    # wedge prior mode agrees with the free mode given the witness
    af2 = sc.fit_target_astrometry(field, wedge="prior", wedge_prior=(w, sig))
    p2 = dict(zip(af2.param_names, af2.params))
    assert abs(p2["parallax_mas"] - cat["parallax"][0]) < 0.8


def test_synthetic_normal_points_calibrated():
    """Normal-point sigmas are calibrated: whitened residuals of the truth
    model have variance ~1 (the white part averages down, plate leverage
    enters once)."""
    field, cat, wedge = _synthetic_field(
        rolls=[0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0], seed=3
    )
    npts = sc.target_normal_points(field)
    assert npts.time_mjd_utc.size == 8
    # remove the known wedge, compare against the true forward model
    t = Time(npts.time_mjd_utc, format="mjd", scale="utc")
    z = []
    for i in range(len(t)):
        ra_n, dec_n = natural_place(cat, t[i])
        x, y = dva.sky_to_xy(ra_n, dec_n, float(npts.ra_v1[i]), float(npts.dec_v1[i]),
                             float(npts.roll_v3[i]), int(npts.fgs[i]))
        mdl = np.array([float(x[0]), float(y[0])]) + wedge * 1e-3
        z.extend((npts.xi[i] - mdl) / npts.sig[i])
    z = np.asarray(z)
    assert 0.3 < float(np.mean(z**2)) < 3.0


def test_synthetic_perspective_acceleration():
    """rv_kms carries the perspective term through the epoch transfer.

    On an accelerating star (d(mu)/dt = 2 mu v_r / b ~ 0.8 mas/yr^2 here)
    the *local* PM at the mean data epoch is what the arc constrains -- both
    fits recover it -- but propagating the fitted parameters to the catalog
    epoch closes on the truth only when the RV is carried: with rv = 0 the
    PM at the catalog epoch is off by rate x (that epoch - data epoch) ~ 2.3 mas/yr.  This is the
    measured role of the term (science.fit_target_astrometry docstring):
    epoch-transfer correctness, not in-arc curvature -- realistic FGS
    targets accelerate far below this."""
    field, cat, wedge = _synthetic_field(
        rolls=[0.0, 180.0, 90.0, 270.0, 0.0, 180.0, 90.0, 270.0],
        plx=400.0, pm=(1500.0, -1300.0), rv_kms=500.0,
    )
    dpm = {}
    for rv in (500.0, 0.0):
        af = sc.fit_target_astrometry(field, wedge="fit", rv_kms=rv)
        p = af.params
        to16 = refframe.propagate_astrometry(
            p[0], p[1], p[2], p[3], p[4], rv,
            epoch_from=af.epoch_jyear, epoch_to=refframe.GAIA_EPOCH,
        )
        dpm[rv] = np.hypot(
            float(to16["pmra_mas_yr"]) - cat["pmra"][0],
            float(to16["pmdec_mas_yr"]) - cat["pmdec"][0],
        )
        assert abs(p[2] - cat["parallax"][0]) < 0.5  # parallax robust either way
    assert dpm[500.0] < 0.3  # measured 0.09: rv-aware chain closes on truth
    assert dpm[0.0] > 1.5  # measured 2.32 = rate x epoch offset


def test_synthetic_star_offsets_priced():
    """Per-star sky-frame nuisance offsets (spec/06 §4): injected catalog
    errors are absorbed and *priced* -- the GLS parallax errors are calibrated
    against truth across realizations, the posterior offset errors cover the
    injected offsets, and the dense normal-point covariance is present.

    5 refs / 4 plate params per orbit-axis leaves the offsets individually
    prior-dominated (the zeta Gem situation) -- exactly the case where honest
    marginalization must replace either cutting stars or trusting the plates.
    """
    rolls = [0.0, 120.0, 240.0, 0.0, 120.0, 240.0, 60.0, 180.0, 300.0]
    zs, zoff = [], []
    for seed in range(6):
        rng = np.random.default_rng(1000 + seed)
        offs = rng.normal(0, 1.5, (5, 2))
        field, cat, wedge = _synthetic_field(
            rolls=rolls, seed=seed, noise_mas=0.3, witness=False,
            ref_sky_offsets_mas=offs, star_offset_prior_mas=1.5,
        )
        so = field.star_offsets
        assert so is not None and so.stars.size == 5
        # injected structure absorbed: offset-corrected plate residuals near
        # the 0.3 mas noise floor (a plain fit leaves ~1 mas rms, measured)
        assert field.fit.rms_mas[0] < 0.6 and field.fit.rms_mas[1] < 0.6
        af = sc.fit_target_astrometry(field, wedge="fit")
        i = af.param_names.index("parallax_mas")
        zs.append((af.params[i] - cat["parallax"][0]) / np.sqrt(af.cov[i, i]))
        zoff.append(np.mean(((so.delta_mas - offs) / so.sigma_mas) ** 2))
    zs = np.asarray(zs)
    # measured (12 seeds): mean z^2 = 1.25; whitened offset z^2 0.45-2.04
    assert np.all(np.abs(zs) < 3.5)
    assert 0.25 < float(np.mean(zs**2)) < 3.0
    assert 0.2 < float(np.mean(zoff)) < 2.5

    # dense normal-point covariance: present, PD, calibrated against the
    # truth forward model (cross-orbit reference-frame correlations included)
    npts = sc.target_normal_points(field)
    assert npts.cov is not None and npts.cov.shape == (2 * 9, 2 * 9)
    chol = np.linalg.cholesky(npts.cov)
    t = Time(npts.time_mjd_utc, format="mjd", scale="utc")
    mdl = np.empty_like(npts.xi)
    for i in range(len(t)):
        ra_n, dec_n = natural_place(cat, t[i])
        x, y = dva.sky_to_xy(ra_n, dec_n, float(npts.ra_v1[i]), float(npts.dec_v1[i]),
                             float(npts.roll_v3[i]), int(npts.fgs[i]))
        mdl[i] = (float(x[0]), float(y[0]))
    mdl += wedge * 1e-3
    from scipy.linalg import solve_triangular

    z = solve_triangular(chol, (npts.xi - mdl).ravel(), lower=True)
    assert 0.3 < float(np.mean(z**2)) < 3.0

    # the priced fit is *both* honest and far tighter than inflating the
    # white floor: the plain fit on the same field dumps the per-star
    # structure into sigma_sys and its plate leverage explodes (measured
    # sigma_plx ~7.6 vs ~0.7 mas priced on this geometry)
    plain, _, _ = _synthetic_field(
        rolls=rolls, seed=5, noise_mas=0.3, witness=False,
        ref_sky_offsets_mas=np.random.default_rng(1005).normal(0, 1.5, (5, 2)),
    )
    af_plain = sc.fit_target_astrometry(plain, wedge="fit")
    af_priced = sc.fit_target_astrometry(field, wedge="fit")
    i = af_plain.param_names.index("parallax_mas")
    assert np.sqrt(af_priced.cov[i, i]) < 0.5 * np.sqrt(af_plain.cov[i, i])


def test_identity_by_programme_wins():
    from types import SimpleNamespace as N

    e = [N(targname="REF", median=N(rootname=r)) for r in ("f9ym0102m", "fb1z0102m")]
    known = {"REF": 1, "REF@f9ym": 2}
    assert [sc.identity_of(known, x) for x in e] == [2, 1]
    assert sc.identity_of(None, e[0]) is None


def test_a_visit_over_two_orbits_is_split():
    field = _synthetic_field([0.0] * 3, seed=1, noise_mas=0.1, witness=False)[0]
    ds = field.ds
    o = np.unique(ds.orbit_id)[1]
    i = np.flatnonzero(ds.orbit_id == o)
    late = i[np.argsort(ds.time_mjd_utc[i])][i.size // 2:]
    assert sc._split_visits(ds) is ds
    ds.time_mjd_utc[late] += 75.0 / 1440.0
    new = sc._split_visits(ds)
    assert new.n_orbits == ds.n_orbits + 1
    assert set(new.orbit_id[late]) == {f"{o}b"} and set(np.delete(new.orbit_id, late)) == set(ds.orbit_id)
