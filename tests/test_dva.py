"""DVA acceptance tests: picklefgs.dva vs the compiled calfgsA velab.c oracle.

Reference data: ``tests/data/velab_reference.npz`` — 600 cases built by
``scripts/make_velab_reference.py`` from the original calfgsA C/Fortran chain
with the genuine DE405 binary, driven by the two checked-in **real exposure
headers** (2000-era FGS1r, 1993-era FGS3), covering astrometer alignment-point
mode, V1 (boresight) mode, and all six guider->astrometer frame permutations.

Acceptance criterion: DVA consistent with calfgsA's velab.c
output on the same exposure inputs — enforced here at < 1 µas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from picklefgs import dva

DATA = Path(__file__).parent / "data" / "velab_reference.npz"


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA)


def _velocity(ref, i):
    return dva.legacy_observer_velocity(
        ref["jd_utc"][i], ref["hst_vel"][i], ref["earth_vel_legacy"][i]
    )


def _quaternion(ref, i):
    # make_quaternion (doquat.c:12-15): fgs frame in V1 mode, else astrometer
    qfgs = int(ref["fgs"][i] if ref["v1"][i] else ref["astfgs"][i])
    return dva.attitude_quaternion(
        ref["ra_v1"][i], ref["dec_v1"][i], ref["roll_v3"][i], qfgs
    )


def _case_kwargs(ref, i):
    return dict(
        fgs=int(ref["fgs"][i]),
        astfgs=int(ref["astfgs"][i]),
        v1_mode=bool(ref["v1"][i]),
    )


def test_oracle_agreement(ref):
    """Package == compiled velab.c to < 1 µas on all 600 cases."""
    worst = 0.0
    for i in range(ref["x"].size):
        px, py = dva.deaberrate_xy(
            ref["x"][i], ref["y"][i], _velocity(ref, i), _quaternion(ref, i),
            (ref["align_x"][i], ref["align_y"][i]), **_case_kwargs(ref, i),
        )
        worst = max(
            worst,
            abs(px - ref["x_corrected"][i]),
            abs(py - ref["y_corrected"][i]),
        )
    assert worst < 1e-6, f"max |package - oracle| = {worst * 1e6:.3f} uas"


def test_roundtrip_closure(ref):
    """aberrate_xy is the exact inverse of deaberrate_xy (machine precision)."""
    idx = range(0, ref["x"].size, 7)
    for i in idx:
        vel, q = _velocity(ref, i), _quaternion(ref, i)
        al = (ref["align_x"][i], ref["align_y"][i])
        kw = _case_kwargs(ref, i)
        px, py = dva.deaberrate_xy(ref["x"][i], ref["y"][i], vel, q, al, **kw)
        rx, ry = dva.aberrate_xy(px, py, vel, q, al, **kw)
        assert abs(rx - ref["x"][i]) < 1e-9
        assert abs(ry - ref["y"][i]) < 1e-9


def test_alignment_point_is_fixed_point(ref):
    """The PCS-compensated alignment point receives exactly zero correction."""
    i = 0  # astrometer align-pt mode row
    assert not ref["v1"][i] and ref["fgs"][i] == ref["astfgs"][i]
    ax, ay = ref["align_x"][i], ref["align_y"][i]
    px, py = dva.deaberrate_xy(
        ax, ay, _velocity(ref, i), _quaternion(ref, i), (ax, ay),
        **_case_kwargs(ref, i),
    )
    assert abs(px - ax) < 1e-10 and abs(py - ay) < 1e-10


def test_alignment_point_formula():
    """get_pcs_alignment_pt.f post-2001 branch, hand-checked values."""
    # astfgs=1, FGSOFFV2=-48, FGSOFFV3=-35 (real f6at0101m header):
    # x = -(2.3 - 35) = 32.7 ; y = +(728.0 - 48) = 680.0
    assert dva.alignment_point(1, -48.0, -35.0) == pytest.approx((32.7, 680.0))
    # astfgs=3, zero offsets: x = +3.45 ; y = -(-727.190) = 727.190
    assert dva.alignment_point(3, 0.0, 0.0) == pytest.approx((3.45, 727.190))
    # astfgs=2: x = -(5.10 + v2off) ; y = -(-728.96 + v3off)
    assert dva.alignment_point(2, 1.0, 2.0) == pytest.approx((-6.10, 726.96))


def test_calfgs_utc_jd_matches_astropy():
    from astropy.time import Time

    cases = [
        (1993, 139, 14, 26, 17),
        (2000, 355, 14, 30, 30),
        (1996, 60, 0, 0, 0),  # Feb 29 of a leap year
        (2001, 1, 23, 59, 59),
    ]
    for year, doy, h, m, s in cases:
        jd = dva.calfgs_utc_jd(year, doy, h, m, s)
        t = Time(f"{year}:{doy:03d}:{h:02d}:{m:02d}:{s:02d}", format="yday", scale="utc")
        assert abs(jd - t.jd) < 1e-9, (year, doy)


def test_v1_axis_is_fgs_frame_z():
    """The FGS pickle frame z-axis is exactly the V1 boresight (all 3 FGS):
    object-space (x, y) are direction cosines about V1. Locks the doquat.c
    convention our attitude matrices inherit."""
    ra, dec, roll = 92.25505, 24.58277, 269.5941
    v1 = np.array(
        [
            np.cos(np.radians(dec)) * np.cos(np.radians(ra)),
            np.cos(np.radians(dec)) * np.sin(np.radians(ra)),
            np.sin(np.radians(dec)),
        ]
    )
    for fgs in (1, 2, 3):
        q = dva.attitude_quaternion(ra, dec, roll, fgs)
        assert abs(np.linalg.norm(q) - 1) < 1e-12
        m = dva._frame_matrix(q)
        assert np.allclose(m.T @ np.array([0.0, 0.0, 1.0]), v1, atol=1e-12)


def test_epv00_fallback_negligible(ref):
    """erfa epv00 instead of genuine DE405 changes the correction < 0.1 µas."""
    for i in (0, 70, 300):
        vel_de405 = _velocity(ref, i)
        vel_epv = dva.legacy_observer_velocity(ref["jd_utc"][i], ref["hst_vel"][i])
        q = _quaternion(ref, i)
        al = (ref["align_x"][i], ref["align_y"][i])
        kw = _case_kwargs(ref, i)
        a = dva.deaberrate_xy(ref["x"][i], ref["y"][i], vel_de405, q, al, **kw)
        b = dva.deaberrate_xy(ref["x"][i], ref["y"][i], vel_epv, q, al, **kw)
        assert abs(a[0] - b[0]) < 1e-7 and abs(a[1] - b[1]) < 1e-7


def test_refframe_consistency(ref):
    """Independent reconstruction via picklefgs.refframe (vector formula, no
    quaternions): de-aberrate star and axis in ICRS with refframe.deaberrate,
    then apply the Rodrigues rotation taking the aberrated axis back to the
    true axis. Must reproduce dva.deaberrate_xy to < 5 nanoarcsec — validates
    that refframe's aberration conventions match calfgsA's exactly
    (spec/04 §6 step 4). Measured residual: <=1.1 nas with
    ~0.5 nas mean, pure floating-point path difference (refframe.aberrate
    renormalizes; fullaber's closed form does not)."""
    from picklefgs import refframe

    def rodrigues(a, b):
        """Rotation matrix taking unit vector a onto unit vector b."""
        v = np.cross(a, b)
        c = float(a @ b)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + vx + vx @ vx / (1.0 + c)

    rng = np.random.default_rng(3)
    for i in rng.choice(ref["x"].size, 40, replace=False):
        if ref["fgs"][i] != ref["astfgs"][i]:
            continue  # permutations already locked by the oracle test
        vel, q = _velocity(ref, i), _quaternion(ref, i)
        kw = _case_kwargs(ref, i)
        al = (ref["align_x"][i], ref["align_y"][i])
        m = dva._frame_matrix(q)

        u_fgs = dva._unit_from_xy(ref["x"][i], ref["y"][i])
        ax_fgs = (
            np.array([0.0, 0.0, 1.0]) if kw["v1_mode"] else dva._unit_from_xy(*al)
        )
        # ICRS-side reconstruction with refframe's independent formula
        star_nat = refframe.deaberrate(m.T @ u_fgs, vel)
        axis_nat = refframe.deaberrate(m.T @ ax_fgs, vel)
        out_icrs = rodrigues(axis_nat, m.T @ ax_fgs) @ star_nat
        out_fgs = m @ out_icrs
        x_rf = out_fgs[0] * dva.ASEC_TO_RAD
        y_rf = out_fgs[1] * dva.ASEC_TO_RAD

        px, py = dva.deaberrate_xy(ref["x"][i], ref["y"][i], vel, q, al, **kw)
        assert abs(px - x_rf) < 5e-9 and abs(py - y_rf) < 5e-9


def test_defect12_magnitude(ref):
    """Lock the measured impact of calfgsA defect #12 (DE405 queried at
    JD+0.5): 0.1-1 mas on the corrected positions for these real exposures
    (docs/calfgs-findings.md #12). Guards the legacy-time replication."""
    i = 0
    v_leg = _velocity(ref, i)
    v_tdb = dva.legacy_observer_velocity(
        ref["jd_utc"][i], ref["hst_vel"][i], ref["earth_vel_tdb"][i]
    )
    q = _quaternion(ref, i)
    al = (ref["align_x"][i], ref["align_y"][i])
    kw = _case_kwargs(ref, i)
    rows = np.where(
        (ref["v1"] == 0)
        & (ref["fgs"] == ref["fgs"][i])
        & (ref["astfgs"] == ref["astfgs"][i])
        & (ref["jd_utc"] == ref["jd_utc"][i])
    )[0][:63]
    xa, ya = dva.deaberrate_xy(ref["x"][rows], ref["y"][rows], v_leg, q, al, **kw)
    xb, yb = dva.deaberrate_xy(ref["x"][rows], ref["y"][rows], v_tdb, q, al, **kw)
    d_mas = np.hypot(xa - xb, ya - yb) * 1e3
    assert 0.1 < d_mas.max() < 1.0
    assert np.median(d_mas) > 0.05
