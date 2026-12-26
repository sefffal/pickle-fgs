"""Where differential aberration is compensated (spec/04 §2.1)."""

import dataclasses

import numpy as np
import pytest
from astropy.io import fits

from picklefgs import crossmatch as cm
from picklefgs import dva, refframe


def header(v2, v3):
    """A header with the two offsets exactly as given, unquoted, like the archive's."""
    cards = [f"FGSOFFV2= {v2:<20s} / V2 offset", f"FGSOFFV3= {v3:<20s} / V3 offset"]
    return fits.Header.fromstring("".join(c.ljust(80) for c in cards))


@pytest.mark.parametrize("text, value", [
    ("30.00000000", 30.0), ("-1.9E+01", -19.0), ("1.31E+02", 131.0), ("9.999999999956799", 10.0), ("-2.0", -2.0),
    ("2.49999999999999E+01", 25.0),
    ("-7.500000000003411E+", -75.0),  # cut off: not a number
    ("9.800000000004729E+0", 98.0),  # cut off: reads as 9.8
])
def test_damaged_offsets(text, value):
    assert dva.header_offset_arcsec(header(text, "0.0"), "FGSOFFV2") == pytest.approx(value, abs=1e-8)


def test_point_of_an_exposure():
    h = header("-48.0", "-35.0")
    assert dva.pcs_alignment_point(h, 1, "f6at0101m") == pytest.approx((32.7, 680.0))
    # programme 11964 was held on the V1 axis, except visits 04 and 08
    assert dva.pcs_alignment_point(h, 1, "fb9p0101m") is None
    assert dva.pcs_alignment_point(h, 1, "FB9P0501M") is None
    assert dva.pcs_alignment_point(h, 1, "fb9p0401m") == pytest.approx((32.7, 680.0))
    assert dva.pcs_alignment_point(fits.Header(), 3, "f18y0101m") is None  # the 1990s


def test_state_vector_moves_along_the_orbit():
    r, v = np.array([1901.054, -5825.852, 3292.702]), np.array([7.11438, 2.55658, 0.40254])
    r1, v1 = refframe.move_state_vector(r, v, 600.0)
    back = refframe.move_state_vector(r1, v1, -600.0)
    assert np.allclose(back[0], r, atol=1e-5) and np.allclose(back[1], v, atol=1e-8)
    energy = [0.5 * w @ w - refframe.GM_EARTH_KM3_S2 / np.linalg.norm(x) for x, w in ((r, v), (r1, v1))]
    assert energy[0] == pytest.approx(energy[1], rel=1e-9)
    period = 2 * np.pi * np.sqrt((-refframe.GM_EARTH_KM3_S2 / (2 * energy[0])) ** 3 / refframe.GM_EARTH_KM3_S2)
    assert np.allclose(refframe.move_state_vector(r, v, period)[0], r, atol=1e-3)
    assert period / 60 == pytest.approx(96, abs=2)


def test_star_at_the_alignment_point_stays():
    """Whatever the velocity: that is what makes it the alignment point."""
    from astropy.time import Time

    m = cm.ExposureMedian(
        rootname="fsyn0101m", target_id="", fgs=1, x_arcsec=32.7, y_arcsec=680.0, mad_x_arcsec=1e-3, mad_y_arcsec=1e-3,
        n_finelock=100, time=Time(52000.0, format="mjd"), ra_v1_deg=92.0, dec_v1_deg=24.0, roll_v3_deg=80.0,
        ra_targ_deg=None, dec_targ_deg=None, hst_pos_km=np.array([1901.054, -5825.852, 3292.702]),
        hst_vel_km_s=np.array([7.11438, 2.55658, 0.40254]), align_xy=(32.7, 680.0))
    assert cm.deaberrated_xy(m) == pytest.approx((32.7, 680.0), abs=1e-7)
    about_v1 = cm.deaberrated_xy(dataclasses.replace(m, align_xy=None))
    assert abs(about_v1[1] - 680.0) > 1e-3
