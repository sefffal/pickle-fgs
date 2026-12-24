"""Raw MAST FGS FITS product reader.

Reads ``<rootname>_a?f.fits`` HST Fine Guidance Sensor telemetry products into a
typed in-memory representation: telemetry channels mapped by ``GTYPE*`` header
keywords (never hardcoded indices), fill-sentinel masking, 6.67 Hz -> 40 Hz
status-flag expansion, FineLock/DataValid interval identification, and header
metadata accessors (pointing, HST state vector, filter, mode).

Both observed channel layouts are supported (see spec/01_data_formats.md §2):

* Layout A — 7 channels (M35 OFAD era): PMTXA..PMTYB, SSENCA, SSENCB, FLAGS
* Layout B — 17 channels (science era): adds FESAVGX/Y, SSAVGA/B, ABMAGX/Y,
  AGEWORD, DUMMY, SPCR1/2 before FLAGS

All physics/format claims here are cited in spec/01_data_formats.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

__all__ = [
    "FILL_SENTINEL",
    "END_OF_DATA_SENTINEL",
    "FINELOCK_DV_WORDS",
    "PRE_PCS_ERA",
    "POST_PCS_ERA",
    "PCS_ERA_START_MJD",
    "product_era_from_date",
    "finelock_dv_word",
    "SEC1985_EPOCH_MJD",
    "FgsFile",
    "FgsObservation",
    "RootnameParts",
    "contiguous_intervals",
    "parse_rootname",
    "read_fgs_fits",
    "read_observation",
]

# In-band sentinels present in every group (spec/01 §3; ss_to_xy_for.f:141-148).
FILL_SENTINEL = 99999998
END_OF_DATA_SENTINEL = 99999999

# The FLAGS channel is telemetered at 6.67 Hz and packed into the first 1/6 of
# the 40 Hz group; the rest is fill (spec/01 §3, DHB p.17-18).
FLAG_DECIMATION = 6

# Full 32-bit flag words observed during FineLock + DataValid tracking, keyed
# by **product era**, not by FGS unit (spec/01 §2 "Do not hardcode
# one value", §4 bit decode).  The only difference is bit 19, the PCS flag,
# which the ground system began writing into products ~Nov 2000 (DHB p.18) —
# it is not an FGS-unit property.  Era keying serves every
# unit in either era — FGS3 also flew as astrometer after 2000, and FGS1r
# products would carry the pre-PCS word had any been taken before it.
# picklefgs.dejitter uses the equivalent bit-level masks (TRACKING_BITS =
# FL|DV|SP, PCS deliberately excluded).
PRE_PCS_ERA = "pre_pcs"  # products before ~Nov 2000: FL|DV|SP
POST_PCS_ERA = "post_pcs"  # products after ~Nov 2000: FL|DV|SP|PCS

FINELOCK_DV_WORDS: dict[str, int] = {
    PRE_PCS_ERA: 0x30800000,  # e.g. the 1992/1993-era FGS3 products
    POST_PCS_ERA: 0x30880000,  # e.g. the Dec-2000+ FGS1r products
}

#: MJD (UTC) from which products carry the PCS bit.  1 Nov 2000 = MJD 51849;
#: the DHB says "added to products Nov 2000" without a day, so the exact day
#: is a guess.  Used only as a fallback — :meth:`FgsFile.product_era` prefers
#: the product's own evidence (below), which cannot be wrong by a few weeks.
PCS_ERA_START_MJD = 51849.0

#: Bit 19 = PCS (spec/01 §4 bit table); its presence *is* the era marker.
_PCS_BIT = 1 << 19


def product_era_from_date(mjd_utc: float) -> str:
    """Product era of an observation at ``mjd_utc`` [MJD, UTC], by calendar."""
    return POST_PCS_ERA if float(mjd_utc) >= PCS_ERA_START_MJD else PRE_PCS_ERA


def finelock_dv_word(era: str) -> int:
    """FineLock+DataValid flag word of product era ``era``."""
    try:
        return FINELOCK_DV_WORDS[era]
    except KeyError:
        raise ValueError(
            f"unknown product era {era!r}; expected {PRE_PCS_ERA!r} or {POST_PCS_ERA!r}"
        ) from None


# CRVAL1 counts UTC seconds from 1985-01-01T00:00:00 = MJD 46066 (validated
# against DATE-OBS in tests/test_io_acceptance.py; see spec/01 §3 timestamps).
SEC1985_EPOCH_MJD = 46066.0

_ROOTNAME_RE = re.compile(r"^f([0-9a-z]{3})([0-9a-z]{2})([0-9a-z]{2})([a-z])$")


@dataclass(frozen=True)
class RootnameParts:
    """IPPPSSOOT decomposition of an FGS rootname (spec/01 §3, DHB p.16-17)."""

    rootname: str
    program: str  # 'ppp' encoded program ID
    visit: str  # 'ss'
    exposure: str  # 'oo'
    source: str  # trailing char; 'm' = merged realtime+recorded

    @property
    def visit_id(self) -> str:
        """Program+visit key for orbit/visit grouping."""
        return f"f{self.program}{self.visit}"


def parse_rootname(rootname: str) -> RootnameParts:
    """Parse an FGS IPPPSSOOT rootname like ``f6at0101m``."""
    m = _ROOTNAME_RE.match(rootname.lower())
    if m is None:
        raise ValueError(f"not an FGS IPPPSSOOT rootname: {rootname!r}")
    return RootnameParts(rootname.lower(), *m.groups())


def contiguous_intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, stop) index pairs of contiguous True runs in a 1-D mask."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    edges = np.flatnonzero(np.diff(mask.astype(np.int8)))
    starts = list(edges[mask[edges + 1]] + 1)
    stops = list(edges[~mask[edges + 1]] + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        stops.append(mask.size)
    return list(zip(starts, stops))


@dataclass
class FgsFile:
    """One ``<rootname>_a?f.fits`` file: all telemetry for one FGS unit.

    Channel arrays are raw 32-bit telemetry including in-band fill sentinels;
    use :meth:`valid_mask` before physical interpretation. The time axis is
    ``time_sec[i] = CRVAL1 + i * CD1_1`` in seconds since 1985-01-01 UTC.
    """

    path: Path
    rootname: str
    fgs_no: int  # FGSNO — which FGS this file belongs to
    astrometer_fgs: int  # FGSID — which FGS is the astrometer
    mode: str  # PASTMODE (POSITION / TRANSFER)
    header: fits.Header
    channels: dict[str, np.ndarray]  # GTYPE name -> int32 array, 40 Hz
    time_sec: np.ndarray = field(repr=False)  # float64, seconds since 1985.0

    # --- basic shape -----------------------------------------------------

    @property
    def n_samples(self) -> int:
        return self.time_sec.size

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    # --- channel conveniences (GTYPE names, spec/01 §2) -------------------

    @property
    def pmt(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(PMTXA, PMTXB, PMTYA, PMTYB) photon counts."""
        c = self.channels
        return c["PMTXA"], c["PMTXB"], c["PMTYA"], c["PMTYB"]

    @property
    def ssenca(self) -> np.ndarray:
        return self.channels["SSENCA"]

    @property
    def ssencb(self) -> np.ndarray:
        return self.channels["SSENCB"]

    @property
    def flags_raw(self) -> np.ndarray:
        """FLAGS channel as stored: 6.67 Hz words in the first 1/6, then fill."""
        return self.channels["FLAGS"]

    def valid_mask(self, *names: str) -> np.ndarray:
        """True where none of the given channels contain fill/end sentinels.

        Defaults to the six core telemetry channels (PMTs + encoders). Other
        Layout B channels are legitimately fill-heavy (DUMMY is all fill) and
        the FLAGS row is fill beyond the first 1/6 by construction.
        """
        if not names:
            names = ("PMTXA", "PMTXB", "PMTYA", "PMTYB", "SSENCA", "SSENCB")
        ok = np.ones(self.n_samples, dtype=bool)
        for n in names:
            ch = self.channels[n]
            ok &= (ch != FILL_SENTINEL) & (ch != END_OF_DATA_SENTINEL)
        return ok

    # --- flags -------------------------------------------------------------

    def flags_40hz(self) -> np.ndarray:
        """Expand the 6.67 Hz FLAGS words to the 40 Hz sample grid.

        40 Hz sample *i* maps to flag word ``i // 6`` clipped to the last valid
        flag slot (spec/01 §3; audited reference behaviour). Returned as
        int64 so the 32-bit words are never sign-mangled.
        """
        n_flag = self.n_samples // FLAG_DECIMATION
        if n_flag == 0:
            return np.full(self.n_samples, -1, dtype=np.int64)
        words = self.flags_raw[:n_flag].astype(np.int64)
        idx = np.minimum(np.arange(self.n_samples) // FLAG_DECIMATION, n_flag - 1)
        return words[idx]

    @property
    def product_era(self) -> str:
        """Which flag-word layout this product uses (spec/01 §2, §4).

        Read off the product itself: any non-fill FLAGS word with bit 19 set
        means the ground system wrote PCS into this product, i.e.
        :data:`POST_PCS_ERA`.  Evidence beats the calendar here — the DHB
        gives only "Nov 2000" for the change, and a product that never
        asserts PCS tracks at the pre-PCS word whatever its date.  Verified
        on archive data: bit 19 appears in *no* 1992-1997 FGS3
        exposure and in *every* Dec-2000 FGS1r exposure sampled.  Falls back
        to :func:`product_era_from_date` when the file carries no usable flag
        words at all.
        """
        w = self.flags_40hz()
        ok = (w != FILL_SENTINEL) & (w != END_OF_DATA_SENTINEL) & (w >= 0)
        if not ok.any():
            return product_era_from_date(self.time_mjd_utc()[0])
        return POST_PCS_ERA if (w[ok] & _PCS_BIT).any() else PRE_PCS_ERA

    def finelock_dv_mask(self) -> np.ndarray:
        """True at 40 Hz samples tracking in FineLock with DataValid.

        Whole-word equality against the flag word of this product's *era*
        (:attr:`product_era`, :data:`FINELOCK_DV_WORDS`; spec/01 §4 — bit 19
        is the PCS flag, added to products ~Nov 2000, not an FGS-unit bit).
        Whole-word matching reproduces the audited previous extraction
        exactly, and works for any unit.
        """
        return self.flags_40hz() == finelock_dv_word(self.product_era)

    def finelock_intervals(self) -> list[tuple[int, int]]:
        """[start, stop) sample-index intervals of FineLock+DataValid tracking."""
        return contiguous_intervals(self.finelock_dv_mask())

    # --- derived signals -----------------------------------------------------

    def fes(self) -> tuple[np.ndarray, np.ndarray]:
        """Fine Error Signal (S-curve value) per axis: (A-B)/(A+B), 0 where A+B<=0.

        Computed from raw counts (no background subtraction); fill-sentinel
        samples produce garbage values — combine with :meth:`valid_mask`.
        """
        xa, xb, ya, yb = (p.astype(np.float64) for p in self.pmt)
        sum_x = xa + xb
        sum_y = ya + yb
        with np.errstate(divide="ignore", invalid="ignore"):
            fes_x = np.where(sum_x > 0, (xa - xb) / sum_x, 0.0)
            fes_y = np.where(sum_y > 0, (ya - yb) / sum_y, 0.0)
        return fes_x, fes_y

    # --- time and header metadata --------------------------------------------

    def time_mjd_utc(self) -> np.ndarray:
        """Sample times as MJD (UTC), from seconds-since-1985.0 (spec/01 §3).

        Note: no leap-second accounting inside the 1985->obs span has been
        applied by the ground system as far as we know; treat as UTC wall
        clock. Precision requirements for timing are set by DVA (~mas/min),
        so sub-second time-system subtleties are handled downstream (spec/04).
        """
        return SEC1985_EPOCH_MJD + self.time_sec / 86400.0

    def obs_start_time(self):
        """Observation start as an astropy ``Time`` (UTC).

        Parsed from ``AUTOS`` (actual start; falls back to ``PUTOS``,
        predicted) in ``yyyydddhhmmss[.sss]`` day-of-year form (spec/01 §5).
        Present in both product generations, unlike DATE-OBS which the
        1993-era 17-channel files lack. Telemetry (CRVAL1) typically starts
        tens of seconds before this.
        """
        from astropy.time import Time

        raw = str(self.header.get("AUTOS") or self.header["PUTOS"]).strip()
        year, doy = raw[:4], raw[4:7]
        hh, mm, ss = raw[7:9], raw[9:11], raw[11:]
        return Time(f"{year}:{doy}:{hh}:{mm}:{ss}", format="yday", scale="utc")

    def state_vector(self) -> tuple[np.ndarray, np.ndarray]:
        """HST geocentric state vector at PUTOS: (position km, velocity km/s).

        Units validated in tests: |r| ~ 6950 km (LEO), |v| ~ 7.5 km/s.
        """
        h = self.header
        pos = np.array([h["PX_POS"], h["PY_POS"], h["PZ_POS"]], dtype=np.float64)
        vel = np.array([h["PX_VEL"], h["PY_VEL"], h["PZ_VEL"]], dtype=np.float64)
        return pos, vel

    @property
    def epoch_jyear(self) -> float:
        """Observation epoch as a decimal Julian year (UTC), from telemetry.

        ``2000.0 + (MJD - 51544.5)/365.25`` on the first telemetry sample —
        no header-string parsing, so it works for both product generations.
        Accurate to the length of an exposure; intended for *era* decisions
        (star-selector parameter set, spec/02 §2 step 3; flag-word layout,
        spec/01 §4), never for astrometry — use :meth:`obs_start_time` and
        :mod:`picklefgs.refframe` for that.
        """
        return 2000.0 + (float(self.time_mjd_utc()[0]) - 51544.5) / 365.25

    @property
    def target_id(self) -> str:
        return str(self.header.get("TARGETID", "?"))

    @property
    def filter(self) -> str:
        """CAST_FLT — F5ND vs F583W drives the cross-filter correction."""
        return str(self.header.get("CAST_FLT", "?"))


def read_fgs_fits(path: str | Path) -> FgsFile:
    """Read one MAST ``<rootname>_a?f.fits`` FGS product.

    Channels are mapped via the ``GTYPE*`` header keywords, supporting both the
    7-channel and 17-channel layouts (spec/01 §2). Raises ValueError if the
    GTYPE count does not match the data shape or the core channels are missing.
    """
    path = Path(path)
    with fits.open(path) as hdul:
        header = hdul[0].header
        data = hdul[0].data
        if data is None or data.ndim != 2:
            raise ValueError(f"{path}: expected 2-D primary array, got {data!r}")
        n_chan, n_samp = data.shape

        gtypes = [header.get(f"GTYPE{i + 1}") for i in range(n_chan)]
        if any(g is None for g in gtypes):
            raise ValueError(
                f"{path}: {n_chan} channels but GTYPE1..GTYPE{n_chan} incomplete: {gtypes}"
            )
        channels = {str(g).strip(): np.ascontiguousarray(data[i]) for i, g in enumerate(gtypes)}

        missing = {"PMTXA", "PMTXB", "PMTYA", "PMTYB", "SSENCA", "SSENCB", "FLAGS"} - set(
            channels
        )
        if missing:
            raise ValueError(f"{path}: core channels missing from GTYPE map: {sorted(missing)}")

        t0 = float(header["CRVAL1"])
        dt = float(header["CD1_1"])
        time_sec = t0 + np.arange(n_samp, dtype=np.float64) * dt

        return FgsFile(
            path=path,
            rootname=str(header.get("ROOTNAME", path.stem.split("_")[0])).strip().lower(),
            fgs_no=int(header["FGSNO"]),
            astrometer_fgs=int(header["FGSID"]),
            mode=str(header.get("PASTMODE", "?")).strip(),
            header=header,
            channels=channels,
            time_sec=time_sec,
        )


@dataclass
class FgsObservation:
    """All FGS files sharing one rootname: astrometer + guiders (spec/01 §1).

    The two guiding FGSs' data over the same interval are what later enables
    dejitter/roll correction — always load all available units (spec/01 §6).
    """

    rootname: str
    files: dict[int, FgsFile]  # FGSNO -> file

    @property
    def astrometer(self) -> FgsFile:
        fgs_id = next(iter(self.files.values())).astrometer_fgs
        return self.files[fgs_id]

    @property
    def guiders(self) -> list[FgsFile]:
        fgs_id = self.astrometer.astrometer_fgs
        return [f for no, f in sorted(self.files.items()) if no != fgs_id]

    @property
    def parts(self) -> RootnameParts:
        return parse_rootname(self.rootname)


def read_observation(directory: str | Path, rootname: str | None = None) -> FgsObservation:
    """Read all ``_a?f.fits`` files for one observation rootname.

    ``directory`` is the folder holding the files (MAST layout: one folder per
    rootname). If ``rootname`` is omitted, the directory name is used.
    Missing units are tolerated (some downloads lack guider files) but at
    least one file must exist.
    """
    directory = Path(directory)
    rootname = (rootname or directory.name).lower()
    files: dict[int, FgsFile] = {}
    for unit in (1, 2, 3):
        p = directory / f"{rootname}_a{unit}f.fits"
        if p.exists():
            f = read_fgs_fits(p)
            files[f.fgs_no] = f
    if not files:
        raise FileNotFoundError(f"no {rootname}_a?f.fits files in {directory}")
    return FgsObservation(rootname=rootname, files=files)
