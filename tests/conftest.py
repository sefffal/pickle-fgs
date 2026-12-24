"""Shared fixtures for the data-gated M35-proposal acceptance tests.

The two-pass Gaia cross-match of a full proposal is the expensive common
input of the plate-solve and dejitter acceptance tests (test_fitdata.py,
test_dejitter.py, test_8897.py); it is session-scoped here so the suite runs it once per
proposal.  Tests must not mutate the returned records/catalog (each builds
its own FitDataset).
"""

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
OFAD_RAW = REPO / "data/ofad_calibration/raw/proposal_8469/mastDownload/HST"
OFAD_RAW_8897 = REPO / "data/ofad_calibration/raw/proposal_8897/mastDownload/HST"
OFAD_RAW_10010 = REPO / "data/ofad_calibration/raw/proposal_10010/mastDownload/HST"
OFAD_RAW_10386 = REPO / "data/ofad_calibration/raw/proposal_10386/mastDownload/HST"
GAIA_FULL = REPO / "products/gaia_dr4_m35.fits"

needs_ofad = pytest.mark.skipif(
    not (OFAD_RAW.is_dir() and GAIA_FULL.is_file()),
    reason="M35 proposal-8469 data / Gaia catalog not available",
)

needs_8897 = pytest.mark.skipif(
    not (OFAD_RAW_8897.is_dir() and GAIA_FULL.is_file()),
    reason="M35 proposal-8897 data / Gaia catalog not available",
)

needs_10010 = pytest.mark.skipif(
    not (OFAD_RAW_10010.is_dir() and GAIA_FULL.is_file()),
    reason="M35 proposal-10010 data / Gaia catalog not available",
)

needs_10386 = pytest.mark.skipif(
    not (OFAD_RAW_10386.is_dir() and GAIA_FULL.is_file()),
    reason="M35 proposal-10386 data / Gaia catalog not available",
)

needs_all_m35 = pytest.mark.skipif(
    not (
        OFAD_RAW.is_dir()
        and OFAD_RAW_8897.is_dir()
        and OFAD_RAW_10010.is_dir()
        and OFAD_RAW_10386.is_dir()
        and GAIA_FULL.is_file()
    ),
    reason="not all four M35 proposals / Gaia catalog available",
)


def _two_pass(raw_dir):
    from picklefgs import crossmatch as cm

    gaia = cm.load_gaia_catalog(GAIA_FULL)
    pass1 = cm.crossmatch_directory(raw_dir, gaia)
    pass2 = cm.crossmatch_directory(raw_dir, gaia, offset_xy=cm.alignment_offset(pass1))
    return gaia, pass2


@pytest.fixture(scope="session")
def match8469():
    return _two_pass(OFAD_RAW)


@pytest.fixture(scope="session")
def match8897():
    return _two_pass(OFAD_RAW_8897)


@pytest.fixture(scope="session")
def match10010():
    return _two_pass(OFAD_RAW_10010)


@pytest.fixture(scope="session")
def match10386():
    return _two_pass(OFAD_RAW_10386)
