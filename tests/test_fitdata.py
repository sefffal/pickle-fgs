"""Fit-dataset assembly + linear plate/OFAD solve (picklefgs.fitdata).

Fast tests validate the polynomial basis against an independent transcription
of McA02 Eq. 1 and the solver on synthetic data with known ground truth.
The proposal-8469 acceptance test (data-gated) runs the first real
Gaia-anchored plate+OFAD solve and locks its measured residual levels.
"""

from pathlib import Path

import dataclasses

import numpy as np
import pytest

from conftest import needs_ofad

from picklefgs import crossmatch as cm
from picklefgs import fitdata as fd
from picklefgs import io

REPO = Path(__file__).resolve().parents[1]
MINI_FITS = REPO / "tests/data/mini_layout_a_f6at0101m_a1f.fits"
MINI_GAIA = REPO / "tests/data/gaia_m35_mini.npz"


# --- OFAD basis ---------------------------------------------------------------


def eq1_reference(x, y):
    """Literal transcription of McA02 Eq. 1 minus constant+linear (spec/03 §2).

    Kept deliberately independent of fitdata.ofad_basis (different algebraic
    grouping) as a transcription cross-check.
    """
    return np.stack(
        [
            x**2,
            y**2,
            x * y,
            x * (x**2 + y**2),
            x * (x**2 - y**2),
            y * (y**2 - x**2),
            y * (y**2 + x**2),
            x * (x**2 + y**2) ** 2,
            y * (y**2 + x**2) ** 2,
            x * (x**4 - y**4),
            y * (y**4 - x**4),
            x * (x**2 - y**2) ** 2,
            y * (y**2 - x**2) ** 2,
        ],
        axis=-1,
    )


def pickle_positions(rng, n):
    """Random object-space positions across an FGS1r-like pickle annulus box."""
    x = rng.uniform(-600.0, 600.0, n)
    y = rng.uniform(560.0, 840.0, n)
    return x, y


def test_ofad_basis_matches_eq1_transcription():
    rng = np.random.default_rng(1)
    x, y = pickle_positions(rng, 500)
    b = fd.ofad_basis(x, y)
    ref = eq1_reference(x / fd.RNORM, y / fd.RNORM)
    assert b.shape == (500, 13) and len(fd.OFAD_TERMS) == 13
    assert np.max(np.abs(b - ref)) < 1e-14


def test_ofad_basis_full_rank_on_pickle():
    rng = np.random.default_rng(2)
    b = fd.ofad_basis(*pickle_positions(rng, 400))
    assert np.linalg.matrix_rank(b, tol=1e-10) == 13


# --- synthetic ground-truth recovery ------------------------------------------


def synth_dataset(rng, n_orbits=6, n_stars=40, noise_mas=0.0, coeff_amp=0.3):
    """Synthetic FitDataset with known plates/coefficients (returned as truth)."""
    xs, ys = pickle_positions(rng, n_stars)
    plates = np.zeros((n_orbits, 2, 3))
    plates[:, 0, 0] = rng.uniform(-15.0, 15.0, n_orbits)
    plates[:, 1, 0] = rng.uniform(-15.0, 15.0, n_orbits)
    # linear part = rnorm * (identity + ~1% perturbation), acting on x/rnorm
    for a in (0, 1):
        for j in (1, 2):
            ident = fd.RNORM if j == a + 1 else 0.0
            plates[:, a, j] = ident + fd.RNORM * rng.uniform(-0.01, 0.01, n_orbits)
    coeffs = rng.uniform(-coeff_amp, coeff_amp, (2, 13))

    orbit = np.repeat(np.arange(n_orbits), n_stars)
    star = np.tile(np.arange(n_stars), n_orbits)
    x, y = xs[star], ys[star]
    n = x.size
    one = np.stack([np.ones(n), x / fd.RNORM, y / fd.RNORM], axis=-1)
    model = np.einsum("mai,mi->ma", plates[orbit], one) + fd.ofad_basis(x, y) @ coeffs.T
    noise = rng.normal(0.0, noise_mas / 1e3, (n, 2))
    ds = fd.FitDataset(
        rootname=np.array([f"e{i:04d}" for i in range(n)]),
        target_id=np.array([f"s{s}" for s in star]),
        orbit_id=np.array([f"orb{o:02d}" for o in orbit]),
        orbit=orbit.astype(np.int32),
        source_id=star.astype(np.int64) + 1000,
        star=star.astype(np.int32),
        fgs=np.full(n, 1, dtype=np.int16),
        time_mjd_utc=np.full(n, 51898.0),
        x=x,
        y=y,
        sigma_x=np.full(n, 1e-3),
        sigma_y=np.full(n, 1e-3),
        n_finelock=np.full(n, 1000, dtype=np.int32),
        xi=model[:, 0] + noise[:, 0],
        eta=model[:, 1] + noise[:, 1],
        gmag=np.full(n, 12.0),
        ruwe=np.full(n, 1.0),
        use=np.ones(n, dtype=bool),
        dva_corrected=False,
    )
    return ds, plates, coeffs


def test_synthetic_exact_recovery():
    """Zero noise: plates and OFAD coefficients recovered to numerical precision."""
    ds, plates, coeffs = synth_dataset(np.random.default_rng(3))
    fit = fd.fit_instrument(ds)
    # tolerance reflects the basis condition number on the annulus (~1e5),
    # not model error: residuals themselves close at machine precision
    assert np.max(np.abs(fit.coeffs - coeffs)) < 1e-7
    assert np.max(np.abs(fit.plates - plates)) < 1e-7
    rms = fit.rms_mas
    assert rms[0] < 1e-6 and rms[1] < 1e-6  # mas


def test_synthetic_noise_fit_and_cv():
    """Gaussian noise: fit rms ~ noise, CV rms ~ noise, model function recovered.

    Individual OFAD coefficients are *not* asserted: the 13-term basis is
    strongly collinear on the pickle annulus (condition ~1e5), so with noise
    the coefficient vector is poorly determined even though the distortion
    function it represents is tightly constrained -- compare functions, not
    coefficients (same property holds for the real solve).
    """
    noise = 2.0  # mas
    rng = np.random.default_rng(4)
    ds, plates, coeffs = synth_dataset(rng, noise_mas=noise)
    fit = fd.fit_instrument(ds)
    for r in fit.rms_mas:
        assert 0.7 * noise < r < 1.1 * noise  # slightly below noise: 49 dof / 240 eq

    cvx, cvy = fd.cross_validate_by_star(ds)
    ok = np.isfinite(cvx)
    assert ok.sum() == len(ds)
    for r in (np.sqrt(np.mean(cvx[ok] ** 2)), np.sqrt(np.mean(cvy[ok] ** 2))):
        assert 0.8 * noise < r * 1e3 < 1.5 * noise

    # recovered total model (plate + distortion) matches truth at fresh field
    # points to a few mas despite the coefficient-level degeneracy
    xf, yf = pickle_positions(rng, 300)
    bf = fd.ofad_basis(xf, yf)
    onef = np.stack([np.ones_like(xf), xf / fd.RNORM, yf / fd.RNORM], axis=-1)
    for o in range(ds.n_orbits):
        true = onef @ plates[o].T + bf @ coeffs.T
        got = onef @ fit.plates[o].T + bf @ fit.coeffs.T
        err_mas = np.abs(got - true) * 1e3
        assert np.sqrt(np.mean(err_mas**2)) < 2.0 * noise
        assert err_mas.max() < 6.0 * noise  # box-corner leverage points


def test_plate_only_leaves_distortion_signature():
    """Without the OFAD terms the polynomial distortion dominates residuals."""
    ds, _, _ = synth_dataset(np.random.default_rng(5), noise_mas=1.0)
    plate_only = fd.fit_instrument(ds, ofad=False)
    full = fd.fit_instrument(ds, ofad=True)
    assert plate_only.coeffs is None
    assert min(plate_only.rms_mas) > 10 * max(full.rms_mas)


def test_fit_respects_mask_and_reports_all_residuals():
    ds, _, _ = synth_dataset(np.random.default_rng(6), noise_mas=1.0)
    ds.use[:30] = False
    fit = fd.fit_instrument(ds)
    assert not np.any(fit.fitted[:30])
    assert np.all(np.isnan(fit.res_x[:30]))
    assert np.all(np.isfinite(fit.res_x[30:]))
    # excluded rows can still be predicted explicitly
    xi_m, _ = fd.predict(fit, ds, ~ds.use)
    assert np.all(np.isfinite(xi_m))


def test_dataset_save_load_roundtrip(tmp_path):
    ds, _, _ = synth_dataset(np.random.default_rng(7))
    p = tmp_path / "ds.npz"
    ds.save(p)
    back = fd.FitDataset.load(p)
    for k in ds.__dataclass_fields__:
        a, b = getattr(ds, k), getattr(back, k)
        if isinstance(a, np.ndarray):
            eq_nan = a.dtype.kind == "f"  # NaN-valued fields (phase, gmag, ruwe)
            assert np.array_equal(a, b, equal_nan=eq_nan), k
        else:
            assert a == b, k


# --- mini-exposure dataset assembly -------------------------------------------


def test_build_fit_dataset_mini():
    """Assembly from a real cross-match record (checked-in mini exposure)."""
    f = io.read_fgs_fits(MINI_FITS)
    med = cm.finelock_median(f)
    gaia = cm.load_gaia_catalog(MINI_GAIA)
    rec = cm.crossmatch_exposure(med, gaia)

    ds = fd.build_fit_dataset([rec], gaia, apply_dva=False)
    assert len(ds) == 1 and ds.n_orbits == 1 and ds.n_stars == 1
    assert ds.orbit_id[0] == "f6at01"
    assert ds.source_id[0] == rec.matched_source_id
    assert ds.use[0]  # matched == nn on the mini exposure
    # xi/eta reconstruct the predicted natural place: measured - (dx, dy)
    assert ds.xi[0] == pytest.approx(med.x_arcsec - rec.dx_arcsec, abs=1e-12)
    assert ds.eta[0] == pytest.approx(med.y_arcsec - rec.dy_arcsec, abs=1e-12)
    assert ds.sigma_x[0] < 0.5e-3  # quiet lock: sub-mas scatter-based SE

    # differential aberration: bounded by |beta| * field radius ~ 0.1", and small here because
    # this star is near the alignment point
    ds_dva = fd.build_fit_dataset([rec], gaia, apply_dva=True)
    assert ds_dva.dva_corrected and not ds.dva_corrected
    shift = np.hypot(ds_dva.x[0] - ds.x[0], ds_dva.y[0] - ds.y[0])
    assert 1e-6 < shift < 0.15  # arcsec
    assert np.hypot(med.x_arcsec - med.align_xy[0], med.y_arcsec - med.align_xy[1]) < 60.0


# --- proposal-8469 acceptance --------------------------------------------------


@needs_ofad
def test_8469_first_instrument_solve(match8469):
    """First Gaia-anchored plate+OFAD solve on the Winter-2000 OFAD proposal.

    Locks the measured residual ladder: global
    constant offset ~1.4" -> per-orbit plates 143/265 mas (x/y) -> plates +
    13-term OFAD 5.3/9.1 mas, leave-one-star-out CV 6.4/11.7 mas; with the
    Gaia RUWE < 1.4 quality cut, fit 3.6/6.0 and CV 4.2/8.1 mas.  Bounds sit
    ~30% above the measured values to catch regressions, not to flatter them.
    """
    gaia, pass2 = match8469
    ds = fd.build_fit_dataset(pass2, gaia)
    assert not ds.dva_corrected  # natural-frame default for pre-Sept-2001 data
    assert len(ds) == 417 and ds.n_orbits == 12 and ds.n_stars == 65
    assert int(ds.use.sum()) == pytest.approx(385, abs=3)  # close-pair mismatches and stars without proper motion excluded

    plate_only = fd.fit_instrument(ds, ofad=False)
    full = fd.fit_instrument(ds, ofad=True)

    # per-orbit plates absorb attitude+alignment; residual = raw OFAD distortion
    assert 100.0 < max(plate_only.rms_mas) < 350.0
    # the 13-term polynomial absorbs the bulk of it
    assert full.rms_mas[0] < 7.0 and full.rms_mas[1] < 12.0
    assert max(full.rms_mas) < 0.1 * max(plate_only.rms_mas)

    # honest generalization: leave-one-star-out CV close to the fit rms
    cvx, cvy = fd.cross_validate_by_star(ds)
    ok = np.isfinite(cvx)
    assert int(ok.sum()) == int(ds.use.sum())
    cv = (float(np.sqrt(np.mean(cvx[ok] ** 2))), float(np.sqrt(np.mean(cvy[ok] ** 2))))
    assert cv[0] * 1e3 < 8.5 and cv[1] * 1e3 < 15.0
    assert max(cv) * 1e3 < 1.5 * max(full.rms_mas)

    # Gaia-quality cut (RUWE < 1.4 drops 15 binary/bad-solution targets):
    # mean per-axis CV is already at the archived 6.4 mas benchmark
    good = ds.use & fd.reference_ok(ds, 1.4)
    fit_g = fd.fit_instrument(ds, ofad=True, mask=good)
    assert fit_g.rms_mas[0] < 5.0 and fit_g.rms_mas[1] < 8.0
    ds.use &= good
    cvx, cvy = fd.cross_validate_by_star(ds)
    ok = np.isfinite(cvx)
    cv_g = np.sqrt(np.mean(np.concatenate([cvx[ok], cvy[ok]]) ** 2)) * 1e3
    assert cv_g < 7.5  # measured 6.4 mas mean per-axis (4.17 x / 8.05 y)


@needs_ofad
def test_8469_aberration_is_compensated_at_the_header_point(match8469):
    """December 2000, a year in which calfgsA does not use FGSOFFV2/V3.  Corrected relative to the V1
    axis, y seems to get worse by 4 mas unless drift is fitted; relative to the header's point it does
    not, and x improves (spec/04 §2.1)."""
    gaia, pass2 = match8469
    raw = fd.fit_instrument(fd.build_fit_dataset(pass2, gaia, apply_dva=False)).rms_mas
    cor = fd.fit_instrument(fd.build_fit_dataset(pass2, gaia, apply_dva=True)).rms_mas
    about_v1 = [dataclasses.replace(r, median=dataclasses.replace(r.median, align_xy=None)) for r in pass2]
    v1 = fd.fit_instrument(fd.build_fit_dataset(about_v1, gaia, apply_dva=True)).rms_mas
    assert v1[1] > raw[1] + 2.0
    assert cor[1] < raw[1] + 0.3
    assert cor[0] < raw[0] - 0.5


# --- star-selector offsets + outlier clipping -----------------------


def annulus_positions(rng, n):
    """Positions inside the *reachable* two-arm annulus (hypot < ~854")."""
    x = rng.uniform(-600.0, 600.0, 3 * n)
    y = rng.uniform(560.0, 840.0, 3 * n)
    keep = np.hypot(x, y) < 840.0
    return x[keep][:n], y[keep][:n]


def synth_ss_dataset(rng, n_orbits=6, n_stars=40, ofad_amp=0.0):
    """Synthetic dataset whose targets embed known per-orbit SSE offsets.

    Measured (x, y) are 'reduced with PMDB constants'; targets are built by
    *exactly* re-deriving the positions under per-orbit (drho_A, dkappa_A)
    truth (geometry.apply_ss_param_offsets), then applying the plate (and
    optional OFAD polynomial).
    """
    from picklefgs import geometry

    xs, ys = annulus_positions(rng, n_stars)
    ds, plates, coeffs = synth_dataset(rng, n_orbits=n_orbits, n_stars=n_stars,
                                       coeff_amp=ofad_amp)
    ds.x[:], ds.y[:] = xs[ds.star], ys[ds.star]  # replace with reachable positions
    ss_true = np.column_stack([
        rng.uniform(-2e-3, 2e-3, n_orbits),
        rng.uniform(-2e-3, 2e-3, n_orbits),
    ])
    xt, yt = geometry.apply_ss_param_offsets(
        ds.x, ds.y, 1, ss_true[ds.orbit, 0], ss_true[ds.orbit, 1])
    one = np.stack([np.ones(len(ds)), xt / fd.RNORM, yt / fd.RNORM], axis=-1)
    model = np.einsum("mai,mi->ma", plates[ds.orbit], one)
    if ofad_amp:
        model = model + fd.ofad_basis(xt, yt) @ coeffs.T
    ds.xi[:], ds.eta[:] = model[:, 0], model[:, 1]
    return ds, ss_true


def test_synthetic_ss_offsets_recovered():
    """Per-orbit (drho_A, dkappa_A) recovered through the linearized joint solve.

    Tolerance reflects the two deliberate linearizations (fitdata module
    docstring): J is evaluated at the measured position and the SSE term is
    additive in the target frame (error ~ |plate-linear - I| ~ 1% of the
    ~0.1" offset effect).
    """
    rng = np.random.default_rng(30)
    ds, ss_true = synth_ss_dataset(rng)
    base = fd.fit_instrument(ds, ofad=False)
    fit = fd.fit_instrument(ds, ofad=False, ss_params=True)
    assert fit.ss.shape == (ds.n_orbits, 2)
    # without the SSE terms the offsets leave tens-of-mas residuals
    assert max(base.rms_mas) > 5.0
    assert max(fit.rms_mas) < 0.2  # mas
    assert np.max(np.abs(fit.ss - ss_true)) < 1e-4  # deg; truth amplitude 2e-3


def test_synthetic_ss_offsets_with_ofad_predicts():
    """With the shared OFAD on, the *model* stays tight even though individual
    delta values can trade against the polynomial (common-mode degeneracy,
    module docstring) -- assert predictions + CV, not coefficients."""
    rng = np.random.default_rng(31)
    ds, _ = synth_ss_dataset(rng, ofad_amp=0.3)
    fit = fd.fit_instrument(ds, ofad=True, ss_params=True)
    assert max(fit.rms_mas) < 0.5  # mas
    cvx, cvy = fd.cross_validate_by_star(ds, ss_params=True)
    ok = np.isfinite(cvx)
    assert ok.sum() == len(ds)
    assert np.sqrt(np.mean(cvx[ok] ** 2 + cvy[ok] ** 2)) * 1e3 < 1.0


def test_clip_outliers_removes_injected_events():
    """Isolated per-exposure events are identified exactly; ds.use untouched."""
    rng = np.random.default_rng(32)
    ds, _, _ = synth_dataset(rng, noise_mas=1.0)
    bad = rng.choice(len(ds), 6, replace=False)
    ds.eta[bad] -= 0.060  # -60 mas y events (the observed 8469 phenomenology)
    use_before = ds.use.copy()
    mask = fd.clip_outliers(ds, nsigma=4.0)
    assert np.array_equal(ds.use, use_before)
    assert not mask[bad].any()
    assert (~mask & ds.use).sum() <= 8  # the 6 events + at most stray noise
    fit = fd.fit_instrument(ds, mask=mask)
    assert max(fit.rms_mas) < 1.3  # back at the noise floor


# --- intra-orbit drift + Fourier PA term ----------------------------


def add_orbit_times(ds, rng, span_min=38.0):
    """Give the synthetic dataset distinct exposure times within each orbit."""
    dt = rng.uniform(-span_min / 2, span_min / 2, len(ds)) / (24.0 * 60.0)
    ds.time_mjd_utc[:] = 51898.0 + ds.orbit * 0.066 + dt


def test_synthetic_drift_recovered():
    """Per-orbit linear drift rates recovered; without the terms they inflate rms."""
    rng = np.random.default_rng(40)
    ds, _, _ = synth_dataset(rng, noise_mas=1.0)
    add_orbit_times(ds, rng)
    rates = rng.uniform(-0.3, 0.3, (ds.n_orbits, 2))  # mas/min, the 8469 scale
    t0 = np.array([ds.time_mjd_utc[ds.orbit == o].mean() for o in range(ds.n_orbits)])
    dt_min = (ds.time_mjd_utc - t0[ds.orbit]) * 24.0 * 60.0
    ds.xi += rates[ds.orbit, 0] * dt_min / 1e3
    ds.eta += rates[ds.orbit, 1] * dt_min / 1e3

    plain = fd.fit_instrument(ds)
    fit = fd.fit_instrument(ds, drift=1)
    assert fit.drift.shape == (ds.n_orbits, 2, 1) and fit.drift_t0.shape == (ds.n_orbits,)
    # up to +-0.3 mas/min over +-19 min leaves a multi-mas signature
    assert max(plain.rms_mas) > 1.5 * max(fit.rms_mas)
    assert max(fit.rms_mas) < 1.2  # back at the noise floor
    got = fit.drift[:, :, 0] / fd.DRIFT_TSCALE_MIN * 1e3  # -> mas/min
    assert np.max(np.abs(got - rates)) < 0.05  # mas/min

    # quadratic truth needs drift=2
    ds.xi += 0.004 * (dt_min / fd.DRIFT_TSCALE_MIN) ** 2  # 4 mas quadratic bow
    fit1 = fd.fit_instrument(ds, drift=1)
    fit2 = fd.fit_instrument(ds, drift=2)
    assert fit2.rms_mas[0] < 1.2 < fit1.rms_mas[0]
    assert abs(fit2.drift[:, 0, 1].mean() - 0.004) < 5e-4  # arcsec/unit^2


def test_synthetic_fourier_x_term_recovered():
    """x-only Fourier PA signature recovered on full-circle coverage; y untouched."""
    rng = np.random.default_rng(41)
    ds, _, _ = synth_dataset(rng, noise_mas=1.0)
    # full-circle annulus so the term is identifiable (unlike a single-orient
    # arc, where it degenerates against plates+OFAD -- fitdata docstring)
    th_s = rng.uniform(0.0, 2 * np.pi, ds.n_stars)
    r_s = rng.uniform(560.0, 840.0, ds.n_stars)
    ds.x[:] = r_s[ds.star] * np.cos(th_s[ds.star])
    ds.y[:] = r_s[ds.star] * np.sin(th_s[ds.star])
    # rebuild targets on the new positions: identity plates + noise (+ x signal)
    truth = np.array([3.0, -2.0, 4.0, 1.5, -2.5, 2.0, 1.0, -1.5]) / 1e3  # arcsec
    noise = rng.normal(0.0, 1e-3, (len(ds), 2))
    ds.xi[:] = ds.x + noise[:, 0] + fd.fourier_basis(ds.x, ds.y) @ truth
    ds.eta[:] = ds.y + noise[:, 1]

    plain = fd.fit_instrument(ds, ofad=False)
    fit = fd.fit_instrument(ds, ofad=False, fourier=True)
    assert fit.fourier.shape == (8,)
    assert plain.rms_mas[0] > 2.0 * fit.rms_mas[0]  # signature is several mas
    assert abs(plain.rms_mas[1] - fit.rms_mas[1]) < 0.05  # y axis untouched
    # recovered *function* matches truth at fresh field points to ~noise level
    thf = rng.uniform(0.0, 2 * np.pi, 300)
    ff = fd.fourier_basis(700 * np.cos(thf), 700 * np.sin(thf))
    assert np.sqrt(np.mean((ff @ (fit.fourier - truth)) ** 2)) * 1e3 < 1.0  # mas


@needs_ofad
def test_8469_drift_and_fourier(match8469):
    """Measured drift + Fourier determinations on the Winter-2000 OFAD proposal.

    (1) Intra-orbit drift is real and generalizes: plate+OFAD residuals show
    mean lag-1 autocorrelation +0.20 per orbit and slopes up to 0.3 mas/min;
    per-orbit polynomial drift terms improve leave-one-star-out CV on both
    axes.  With 4-sigma clipping run under the quadratic-drift model (13 of
    332 clipped): fit 2.88/1.74 mas, CV 3.94/2.39 mas, mean per-axis CV 3.26
    mas (baseline 3.54/2.39, 4.17/2.97, 3.62).

    (2) The x-only 4-frequency Fourier PA term (spec/03 §3) on top of drift
    buys a small x CV gain (3.98 -> 3.84 mas on the drift=2 mask) but the
    dataset spans only ~79 deg of position angle, where the basis is nearly
    degenerate with plates+OFAD: coefficients are huge and mutually
    cancelling (|c| up to ~28 arcsec for a sub-4-mas rms effect).  Not an
    identified PA signature -- stays off by default until multi-orientation
    data exist.  Bounds sit ~30% above measured values.
    """
    gaia, pass2 = match8469
    ds = fd.build_fit_dataset(pass2, gaia)
    ds.use &= fd.reference_ok(ds, 1.4)

    mask = fd.clip_outliers(ds, nsigma=4.0, drift=2)
    n_clip = int(ds.use.sum() - mask.sum())
    assert 8 <= n_clip <= 25  # measured: 13 of 332

    fit = fd.fit_instrument(ds, mask=mask, drift=2)
    assert fit.rms_mas[0] < 3.7 and fit.rms_mas[1] < 2.3  # measured 2.88/1.74
    rates = np.abs(fit.drift[:, :, 0]) / fd.DRIFT_TSCALE_MIN * 1e3  # mas/min
    assert rates.max() < 1.0  # measured max ~0.3 mas/min

    ds.use = mask
    cvx, cvy = fd.cross_validate_by_star(ds, drift=2)
    ok = np.isfinite(cvx)
    cv = (np.sqrt(np.nanmean(cvx[ok] ** 2)) * 1e3, np.sqrt(np.nanmean(cvy[ok] ** 2)) * 1e3)
    assert cv[0] < 5.1 and cv[1] < 3.1  # measured 3.94/2.39
    assert np.sqrt(np.mean(np.square(cv))) < 4.2  # mean per-axis, measured 3.26

    # (2) Fourier x-term: modest x CV gain, y bit-identical, wild coefficients
    fit_f = fd.fit_instrument(ds, mask=mask, drift=2, fourier=True)
    assert fit_f.rms_mas[0] < fit.rms_mas[0]
    cvx_f, cvy_f = fd.cross_validate_by_star(ds, drift=2, fourier=True)
    ok_f = np.isfinite(cvx_f)
    cv_fx = np.sqrt(np.nanmean(cvx_f[ok_f] ** 2)) * 1e3
    assert cv_fx < cv[0] + 0.2  # measured: slightly better (3.84 vs 3.94 on this mask)
    assert np.allclose(np.nanmax(np.abs(cvy_f - cvy)), 0.0, atol=1e-12)  # x-only term
    assert np.max(np.abs(fit_f.fourier)) > 1.0  # arcsec -- the degeneracy signature


# --- honest covariances + orbit jackknife ---------------------------


def test_synthetic_prediction_errors_calibrate():
    """spec/06 R5 on synthetic truth: sigma_sys recovers the injected noise
    floor and held-out z = residual/sigma has reduced chi^2 ~ 1.

    Injected noise is 2 mas total; the dataset's scatter-SE fields are 1 mas,
    so the implied white systematic floor is sqrt(2^2 - 1^2) = 1.73 mas.
    """
    noise = 2.0  # mas
    ds, _, _ = synth_dataset(np.random.default_rng(50), noise_mas=noise)
    fit = fd.fit_instrument(ds)
    assert fit.gram_inv is not None and fit.sigma_fit is not None
    ssys = fd.sigma_sys(fit, ds) * 1e3
    assert np.all(np.abs(ssys - np.sqrt(noise**2 - 1.0)) < 0.4)  # measured 1.58/1.74

    # prediction errors: floor + scatter + leverage, so slightly above noise
    sx, sy = fd.predict_errors(fit, ds)
    for s in (sx, sy):
        assert np.all(s * 1e3 > 0.85 * noise) and np.all(s * 1e3 < 1.3 * noise)

    cvx, cvy, sgx, sgy = fd.cross_validate_by_star(ds, errors=True)
    ok = np.isfinite(cvx)
    assert ok.sum() == len(ds) and np.all(np.isfinite(sgx[ok]) & np.isfinite(sgy[ok]))
    z2 = np.concatenate([cvx[ok] / sgx[ok], cvy[ok] / sgy[ok]]) ** 2
    assert 0.8 < np.mean(z2) < 1.2  # measured 0.975


def test_joint_path_covariance_calibrated():
    """The ss_params joint solve now carries covariance (joint Gram inverse,
    per-axis sigma_fit under an even dof split): synthetic held-out chi2 ~ 1."""
    rng = np.random.default_rng(53)
    noise = 2.0  # mas
    ds, _ = synth_ss_dataset(rng, ofad_amp=0.3)
    ds.xi += rng.normal(0.0, noise / 1e3, len(ds))
    ds.eta += rng.normal(0.0, noise / 1e3, len(ds))
    fit = fd.fit_instrument(ds, ss_params=True)
    assert fit.gram_inv is not None and fit.sigma_fit is not None
    ssys = fd.sigma_sys(fit, ds) * 1e3
    assert np.all(np.abs(ssys - np.sqrt(noise**2 - 1.0)) < 0.5)

    sx, sy = fd.predict_errors(fit, ds)
    for s in (sx, sy):
        assert np.all(s * 1e3 > 0.85 * noise) and np.all(s * 1e3 < 1.4 * noise)

    cvx, cvy, sgx, sgy = fd.cross_validate_by_star(ds, ss_params=True, errors=True)
    ok = np.isfinite(cvx)
    assert ok.sum() == len(ds) and np.all(np.isfinite(sgx[ok]) & np.isfinite(sgy[ok]))
    z2 = np.concatenate([cvx[ok] / sgx[ok], cvy[ok] / sgy[ok]]) ** 2
    assert 0.8 < np.mean(z2) < 1.2


def test_grouped_ss_offsets_recovered():
    """ss_groups: one (drho_A, dkappa_A) pair per orbit *group*, recovered from
    truth that is constant within groups, and expanded back to per-orbit shape."""
    from picklefgs import geometry

    rng = np.random.default_rng(54)
    ds, _ = synth_ss_dataset(rng, n_orbits=6)
    groups = np.array([0, 0, 0, 1, 1, 1])
    ss_true = np.array([[1.5e-3, -0.8e-3], [-1.2e-3, 0.6e-3]])[groups]
    # rebuild targets with group-constant truth (plates = the ones already in xi
    # via a fresh exact model): re-derive from scratch for clarity
    xt, yt = geometry.apply_ss_param_offsets(
        ds.x, ds.y, 1, ss_true[ds.orbit, 0], ss_true[ds.orbit, 1])
    plates = np.zeros((6, 2, 3))
    plates[:, 0, 0] = rng.uniform(-15.0, 15.0, 6)
    plates[:, 1, 0] = rng.uniform(-15.0, 15.0, 6)
    for a in (0, 1):
        for j in (1, 2):
            ident = fd.RNORM if j == a + 1 else 0.0
            plates[:, a, j] = ident + fd.RNORM * rng.uniform(-0.01, 0.01, 6)
    one = np.stack([np.ones(len(ds)), xt / fd.RNORM, yt / fd.RNORM], axis=-1)
    model = np.einsum("mai,mi->ma", plates[ds.orbit], one)
    ds.xi[:], ds.eta[:] = model[:, 0], model[:, 1]

    fit = fd.fit_instrument(ds, ofad=False, ss_params=True, ss_groups=groups)
    assert fit.ss.shape == (6, 2)
    assert np.array_equal(fit.ss_groups, groups)
    # expanded per-orbit values are constant within groups and match truth
    for g in (0, 1):
        vals = fit.ss[groups == g]
        assert np.ptp(vals, axis=0).max() == 0.0
    assert np.max(np.abs(fit.ss - ss_true)) < 1e-4  # linearization tolerance
    # grouped model predicts as well as it fits (sanity: residual rms tiny)
    assert max(fit.rms_mas) < 0.1


def test_subset_dataset_reindexes():
    ds, _, _ = synth_dataset(np.random.default_rng(52))
    rows = ds.orbit != 2
    sub = fd.subset_dataset(ds, rows)
    assert len(sub) == int(rows.sum()) and sub.n_orbits == ds.n_orbits - 1
    assert set(np.unique(sub.orbit)) == set(range(sub.n_orbits))
    assert np.array_equal(sub.x, ds.x[rows])
    assert np.array_equal(sub.source_id, ds.source_id[rows])
    # grouping preserved: same rows share an orbit before and after
    assert np.array_equal(
        sub.orbit_id[np.argsort(sub.orbit, kind="stable")],
        np.sort(sub.orbit_id, kind="stable"),
    )


def test_jackknife_orbits_synthetic():
    """Leave-one-orbit-out OFAD-function changes sit at the parameter-noise
    level, far below the injected 2 mas measurement noise."""
    ds, _, _ = synth_dataset(np.random.default_rng(51), noise_mas=2.0)
    jk = fd.jackknife_orbits(ds)
    assert jk.shape == (ds.n_orbits, 2) and np.all(np.isfinite(jk))
    assert np.max(jk) * 1e3 < 1.0  # measured max 0.29, median 0.21 mas


@needs_ofad
def test_8469_error_model_and_jackknife(match8469):
    """Error model + jackknife on the Winter-2000 OFAD proposal:
    honest covariances validate on held-out stars, and the solve is stable
    under orbit jackknife.

    Measured on the drift=2 clipped solve (319 exposures, 73 params/axis):

    * white systematic floor sigma_sys = 3.28/1.98 mas (x/y) vs mean
      scatter-SE 0.093/0.097 mas -- the spec/06 floor, now a fitted quantity;
    * leave-one-star-out reduced chi^2 with the full error model
      (floor + scatter + parameter-covariance leverage): 1.046/1.069 --
      uncertainties *validated*, not just small;
    * dropping the leverage term inflates chi^2_red to 1.44/1.45: the
      calibration-parameter covariance is a necessary term, and it fully
      explains the CV-vs-fit rms gap (3.94/2.39 vs 2.88/1.74 mas);
    * orbit jackknife: shared-OFAD-function change (affine removed) 0.07-0.94
      mas rms, median 0.21 -- every orbit's influence is well below the
      systematic floor.  Bounds sit ~30% above measured values.
    """
    gaia, pass2 = match8469
    ds = fd.build_fit_dataset(pass2, gaia)
    ds.use &= fd.reference_ok(ds, 1.4)
    mask = fd.clip_outliers(ds, nsigma=4.0, drift=2)
    fit = fd.fit_instrument(ds, mask=mask, drift=2)

    ssys = fd.sigma_sys(fit, ds) * 1e3
    assert 2.5 < ssys[0] < 4.3 and 1.5 < ssys[1] < 2.6  # measured 3.28/1.98
    assert np.mean(ds.sigma_x[mask]) * 1e3 < 0.2  # scatter SE ~0.09 mas

    ds.use = mask
    cvx, cvy, sgx, sgy = fd.cross_validate_by_star(ds, drift=2, errors=True)
    ok = np.isfinite(cvx)
    chi2_x = float(np.mean((cvx[ok] / sgx[ok]) ** 2))
    chi2_y = float(np.mean((cvy[ok] / sgy[ok]) ** 2))
    assert 0.8 < chi2_x < 1.35 and 0.8 < chi2_y < 1.35  # measured 1.046/1.069

    # the leverage term is necessary: floor+scatter alone under-predicts
    z0x = cvx[ok] / np.sqrt((ssys[0] / 1e3) ** 2 + ds.sigma_x[ok] ** 2)
    z0y = cvy[ok] / np.sqrt((ssys[1] / 1e3) ** 2 + ds.sigma_y[ok] ** 2)
    assert np.mean(z0x**2) > 1.25 and np.mean(z0y**2) > 1.25  # measured 1.44/1.45

    jk = fd.jackknife_orbits(ds, mask=mask, drift=2) * 1e3
    assert jk.shape == (12, 2) and np.all(np.isfinite(jk))
    assert np.max(jk) < 1.5  # measured 0.94 (worst orbit, x)
    assert np.median(jk) < 0.4  # measured 0.21
    assert np.max(jk) < np.min(ssys)  # stability well below the error floor


@needs_ofad
def test_8469_outlier_clip_and_ss_params(match8469):
    """Outlier-clip + star-selector-parameter determinations on the
    Winter-2000 OFAD proposal.

    (1) Outlier clipping: with the RUWE < 1.4 cut,
    4-sigma iterative clipping removes 10 of 332 exposures (the isolated
    -40..-80 mas y FineLock events) and *collapses the y axis*: fit 3.56/6.01
    -> 3.54/2.39 mas, leave-one-star-out CV 4.17/8.05 -> 4.17/2.97 mas; mean
    per-axis CV 6.41 -> 3.62 mas, well past the archived 6.4 mas benchmark.
    The y-worse-than-x anomaly was outlier-driven, not geometric; x is now
    the worse axis (candidate: the McA02 Fourier x-term, spec/03 §3).

    (2) Per-orbit star-selector offsets delta-rho_A/delta-kappa_A do *not*
    generalize on this single-epoch (5-day) dataset: in-sample fit improves
    (x 3.54 -> 3.19 mas) but CV is flat-to-worse (mean 3.62 -> 3.64; y 2.97
    -> 3.32).  Within one epoch the arm geometry is stable and the extra 2
    params/orbit fit noise -- consistent with McA02 fitting rho_A/kappa_A
    per *epoch* (LTSTAB cadence), not per orbit.  Bounds sit ~30% above the
    measured values.
    """
    gaia, pass2 = match8469
    ds = fd.build_fit_dataset(pass2, gaia)
    ds.use &= fd.reference_ok(ds, 1.4)

    mask = fd.clip_outliers(ds, nsigma=4.0)
    n_clip = int(ds.use.sum() - mask.sum())
    assert 4 <= n_clip <= 25  # measured: 10 of 332

    fit = fd.fit_instrument(ds, mask=mask)
    assert fit.rms_mas[0] < 4.5 and fit.rms_mas[1] < 3.2  # measured 3.54/2.39

    ds.use = mask
    cvx, cvy = fd.cross_validate_by_star(ds)
    ok = np.isfinite(cvx)
    cv = (np.sqrt(np.nanmean(cvx[ok] ** 2)) * 1e3, np.sqrt(np.nanmean(cvy[ok] ** 2)) * 1e3)
    assert cv[0] < 5.5 and cv[1] < 3.9  # measured 4.17/2.97
    assert np.sqrt(np.mean(np.square(cv))) < 4.7  # mean per-axis, measured 3.62

    # (2) the SSE-offset null: in-sample gain, no CV gain
    fit_ss = fd.fit_instrument(ds, mask=mask, ss_params=True)
    assert fit_ss.rms_mas[0] < fit.rms_mas[0]  # machinery works in-sample
    assert np.max(np.abs(fit_ss.ss)) < 0.05  # deg: offsets stay small/stable
    cvx_s, cvy_s = fd.cross_validate_by_star(ds, ss_params=True)
    ok_s = np.isfinite(cvx_s)
    cv_s = np.sqrt(np.nanmean(np.concatenate([cvx_s[ok_s], cvy_s[ok_s]]) ** 2)) * 1e3
    cv_b = np.sqrt(np.mean(np.square(cv)))
    assert abs(cv_s - cv_b) < 1.0  # no material CV change (measured 3.64 vs 3.62)


# --- per-dataset floors + breathing terms (2026-07-09) --------------------------


def test_grouped_sigma_sys_and_error_calibration():
    """Per-group systematic floors (spec/06 R4 refinement): two orbit groups
    with different injected white floors are recovered separately, held-out
    z-scores calibrate per group, and the pooled model demonstrably
    mis-covers both groups (the defect the grouping fixes)."""
    rng = np.random.default_rng(60)
    ds, _, _ = synth_dataset(rng, n_orbits=6, n_stars=60)
    grp = np.where(ds.orbit < 3, 0, 1)
    floors = np.array([3.5, 1.5]) / 1e3  # arcsec; scatter fields are 1 mas
    total = np.sqrt(floors[grp] ** 2 + 1e-3**2)
    ds.xi += rng.normal(0.0, total)
    ds.eta += rng.normal(0.0, total)

    fit = fd.fit_instrument(ds)
    labels, ssys, sfit = fd.sigma_sys_grouped(fit, ds, grp)
    assert np.array_equal(labels, [0, 1]) and ssys.shape == (2, 2)
    assert np.all(np.abs(ssys[0] * 1e3 - 3.5) < 0.5)
    assert np.all(np.abs(ssys[1] * 1e3 - 1.5) < 0.5)
    # leverage-sum dof apportioning: effective params add up to the total
    rows = fd._fit_design_rows(fit, ds, fit.fitted)
    h = np.einsum("ij,jk,ik->i", rows[0], fit.gram_inv[0], rows[0])
    assert abs(h.sum() - rows[0].shape[1]) < 1e-6

    cvx, cvy, sgx, sgy = fd.cross_validate_by_star(ds, errors=True, error_groups=grp)
    ok = np.isfinite(cvx)
    for g in (0, 1):
        sel = ok & (grp == g)
        z2 = np.concatenate([cvx[sel] / sgx[sel], cvy[sel] / sgy[sel]]) ** 2
        assert 0.8 < np.mean(z2) < 1.25
    # pooled floors mis-cover: hot group chi2 >> 1, quiet group << 1
    _, _, sgx_p, sgy_p = fd.cross_validate_by_star(ds, errors=True)
    z2_hot = np.concatenate(
        [cvx[ok & (grp == 0)] / sgx_p[ok & (grp == 0)], cvy[ok & (grp == 0)] / sgy_p[ok & (grp == 0)]]
    ) ** 2
    z2_cold = np.concatenate(
        [cvx[ok & (grp == 1)] / sgx_p[ok & (grp == 1)], cvy[ok & (grp == 1)] / sgy_p[ok & (grp == 1)]]
    ) ** 2
    assert np.mean(z2_hot) > 1.3 and np.mean(z2_cold) < 0.75


def test_breathing_terms_recovered():
    """Orbital-phase-locked breathing terms (spec/05 (c)): grouped harmonic
    coefficients injected on both axes are recovered exactly (zero noise)
    through the decoupled and the ss_params joint paths."""
    rng = np.random.default_rng(61)
    ds, _, _ = synth_dataset(rng, n_orbits=6, n_stars=40)
    ds.phase = rng.uniform(-np.pi, np.pi, len(ds))
    bgroups = np.array([0, 0, 0, 1, 1, 1])
    btruth = rng.uniform(-5e-3, 5e-3, (2, 2, 4))  # (axis, group, 2k), k=2
    bb = fd.breathing_basis(ds.phase, 2)
    g = bgroups[ds.orbit]
    ds.xi += np.einsum("mk,mk->m", btruth[0, g], bb)
    ds.eta += np.einsum("mk,mk->m", btruth[1, g], bb)

    fit = fd.fit_instrument(ds, breathing=2, breathing_groups=bgroups)
    assert fit.breathing.shape == (2, 2, 4)
    assert np.max(np.abs(fit.breathing - btruth)) < 1e-8
    assert max(fit.rms_mas) < 1e-6
    # prediction path carries the term (residuals at machine precision via predict)
    xi_m, eta_m = fd.predict(fit, ds)
    assert np.max(np.abs(ds.xi - xi_m)) < 1e-9

    # joint (ss_params) path: same recovery with the SSE machinery active
    fit_j = fd.fit_instrument(ds, ss_params=True, breathing=2, breathing_groups=bgroups)
    assert np.max(np.abs(fit_j.breathing - btruth)) < 1e-6
    assert max(fit_j.rms_mas) < 1e-3
    # covariance machinery stays consistent (leverage rows match the solve)
    sx, sy = fd.predict_errors(fit, ds)
    assert np.all(np.isfinite(sx)) and np.all(np.isfinite(sy))


def test_breathing_requires_finite_phase():
    ds, _, _ = synth_dataset(np.random.default_rng(62))
    assert np.isnan(ds.phase).all()  # synthetic default: unknown phase
    with pytest.raises(ValueError, match="finite ds.phase"):
        fd.fit_instrument(ds, breathing=1)
