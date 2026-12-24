# Spec 01 — Raw FGS Data Formats

Sources: FGS Data Handbook v4 (Nelan & Makidon 2002; cited below as **DHB p.N** using the
*printed* page numbers; available from STScI) and the calfgsA source (cited **file:line**;
provided by STScI, not redistributed here).

---

## 1. What the telemetry is

FGS data ride the **engineering** stream (not the science stream), for all three FGSs
continuously (DHB p.15). Per FGS, the astrometry-relevant mnemonics are:

| Quantity | Rate | Notes |
|---|---|---|
| 4 × PMT photon counts (PMTXA, PMTXB, PMTYA, PMTYB) | 40 Hz (25 ms) | X/Y interferometer axes, A/B Koesters-prism output channels |
| 2 × star-selector servo encoder angles (SSENCA, SSENCB) | 40 Hz (25 ms) | 21-bit shaft encoders; positions the 5″×5″ IFOV within the pickle |
| 13 status/flag bits | 6.67 Hz (150 ms) | acquisition-state machine (see §4) |

(DHB p.15, Table 2.2 p.18.)

When any one FGS observes as the astrometer, post-observation processing extracts these
quantities **for all three FGSs** over the identical time interval — the two guiders' data
(guide-star tracking) are what later enables dejitter/roll correction (DHB p.16).

## 2. Product generations: AEDP (17-group) vs OMS/OPUS (7-group)

- **Before Nov 1997** products came from GSFC's AEDP: GEIS header/data pairs with
  **17 groups** per FGS (DHB p.16).
- **From early 1998**, STScI's OMS (later folded into OPUS) produced **one FITS file per
  FGS per observation with 7 groups** (the other 10 groups were dropped as not useful),
  containing a primary header, primary binary array, and an ASCII table extension with
  summary info (DHB p.16).

calfgsA handles both: for `GCOUNT=17` files it reads groups 1–6 as usual and takes the
flags from **group 17** instead of group 7 (`load_fits_data.f:94-98`;
`get_header_info.f` maps GCOUNT 7→"S", 17→"F" per the source explorer's report).

**There are two distinct FITS channel layouts** in the MAST holdings, which do NOT
correspond 1:1 to the 7/17-group GEIS generations described in the DHB:

### Layout A — 7-channel (e.g. M35 OFAD data, proposals 8469/8897/10010/10386, FGS1r era)

`data.shape = (7, N)` in the primary HDU:

| Ch | Content |
|---|---|
| 0–3 | PMTXA, PMTXB, PMTYA, PMTYB |
| 4 | SSENCA |
| 5 | SSENCB |
| 6 | FLAGS (6.67 Hz, packed into first 1/6 of the row; rest fill) |

### Layout B — 17-channel (e.g. 1990s FGS3 science data, `_a3f` files)

`data.shape = (17, N)`:

| Row | Content |
|---|---|
| 0–3 | PMTXA, PMTXB, PMTYA, PMTYB |
| 4–5 | SSENCA, SSENCB |
| 6–7 | FESAVGX, FESAVGY (on-board fine-error-signal averages) |
| 8–9 | SSAVGA, SSAVGB (star-selector averages) |
| 10–11 | ABMAGX, ABMAGY |
| 12 | AGEWORD |
| 13 | DUMMY (observed all-fill in `f0zk0l08m_a3f`) |
| 14–15 | SPCR1, SPCR2 |
| 16 | FLAGS |

Rows 10–15 are identified from the `GTYPE11`–`GTYPE16` keywords of
`f0zk0l08m_a3f.fits`. A reader must map channels by the `GTYPE*` header keywords
rather than hardcoding indices.

**FineLock+DataValid flag words differ per product era** (see §4): `0x30880000` in the
2000-era FGS1R products vs `0x30800000` in the 1993-era FGS3 products. The differing
bit 19 is the **PCS flag** (added to products ~Nov 2000, DHB p.18), not an FGS-unit bit —
a per-unit reading happens to work only because each unit's data came from a single era.
Do not hardcode one value.

## 3. Files, rootnames, and the GEIS layout calfgsA reads

Each observation ⇒ seven files (DHB Table 2.1, p.17):

```
fpppssoom.a1h / .a1d    FGS1 header / data
fpppssoom.a2h / .a2d    FGS2 header / data
fpppssoom.a3h / .a3d    FGS3 header / data
fpppssoom_cvt.dmh       support schedule (header only, no data file)
```

Rootname = IPPPSSOOT convention: leading `f` = FGS, `ppp` program ID, `ss` visit, `oo`
exposure number, trailing `m` = merged realtime+recorded telemetry (DHB p.16–17).
MAST today serves the FITS equivalents `<rootname>_a1f.fits` etc.; calfgsA reads only the
GEIS form and Nelan converted FITS→GEIS with a now-defunct IRAF task — a new pipeline
must read the FITS directly (the FITS headers and data are self-contained).

### GEIS binary layout (what a GEIS reader/writer must implement)

calfgsA's reader is definitive. `read_data.c:7-32` slurps the whole `.a?d` file;
`load_fits_data.f:66,100-107` de-interleaves:

```
words_per_group = NAXIS1 + PSIZE/4          # PSIZE in bits/8? — PSIZE/4 words of trailing group parameters
file_length     = 4 * GCOUNT * words_per_group   bytes           (load_fits_data.f:66)
group i (1-based) occupies words [(i-1)*words_per_group + 1 ... i*words_per_group]
  data      = first NAXIS1 words                                  (load_fits_data.f:100-101)
  group parameter block = trailing PSIZE/4 words (ignored by calfgsA)
```

All samples are **32-bit integers** (`BITPIX=32`, DHB p.20; `data_store` is `integer*4`,
`load_fits_data.f:10-11`).

- **Endianness:** GEIS data and heritage products are big-endian. calfgsA contains an
  explicit byte-reversal loop that is **commented out** (`load_fits_data.f:77-87`) — it
  was evidently run on big-endian input or pre-swapped files. On little-endian machines a
  swap is mandatory. (MAST `_a1f.fits` files are FITS, so astropy handles this
  automatically — this matters only if reading/writing raw GEIS, e.g. to feed calfgsA as a
  regression oracle.)
- **Fill/end sentinels:** `99999998` (fill) and `99999999` (end of data) appear in-band in
  every group; they must be masked before use (`ss_to_xy_for.f:141-148`).
- **Flags packing:** the 6.67 Hz flags group has valid samples only in the **first 1/6** of
  the group; the remaining 5/6 is fill (DHB p.17–18). Map 40 Hz sample *i* to flag sample
  `floor(i/6)`.
  **Use integer arithmetic for this index:** compute it as `i // 6`, not in floating point.
  Evaluating `int(((t0+i·dt)−t0)/(6·dt))` suffers cancellation at t0 ~ 5×10⁸ s and shifts some
  `i % 6 == 0` samples to the *previous* flag slot (~0.14% of samples, all single 25 ms samples
  at FineLock entry/exit — astrometrically negligible but wrong). Implemented with integer
  indexing in `picklefgs.io`, verified in
  `tests/test_io_acceptance.py::test_correct_flag_mapping_differs_only_at_boundaries`.
- calfgsA sizes: `data_store(250000,7,3)` caps group length at 250,000 samples
  (~104 min at 40 Hz) (`load_fits_data.f:10`).

### Timestamps in the MAST FITS products

`CRVAL1` = start time, `CD1_1` = sample period, time axis `t = CRVAL1 + i*CD1_1`.
**Caution:** these values are in *seconds*, not MJD — a SECONDS→MJD conversion is required
before use.

**Verified:**
- `CRVAL1` counts **UTC seconds since 1985-01-01T00:00 = MJD 46066**, validated against
  `AUTOS` on 43 proposal-8469 files and both mini samples (2000 *and* 1993 era)
  (`tests/test_io_acceptance.py::test_state_vectors_and_time_axis_all_ofad`). Telemetry
  starts 0–a few minutes *before* the `AUTOS` observation start, never after.
- `AUTOS` (actual) / `PUTOS` (predicted) obs start format: `yyyydddhhmmss[.sss]`
  (day-of-year). Present in both product generations; `DATE-OBS` is **absent from the
  1993-era 17-channel files** — use AUTOS/PUTOS for epoch metadata.
- `PX_POS…PZ_VEL` are **km and km/s** (geocentric; |r| ≈ 6960 km, |v| ≈ 7.5 km/s across
  all sampled files) — units verified.
- Float64 resolution at t ≈ 5×10⁸ s is ~60 ns; per-sample differencing of the raw time
  axis is quantized at that level (harmless, but don't assert exact 25 ms steps).

## 4. Status/flag bits and the acquisition sequence

Bit meanings when set (DHB p.19):

- **SSM** — FGS under control of the SSM (486) computer (slewing IFOV to star).
- **SR** — spiral search in progress (FGE autonomous control).
- **CT** — CoarseTrack mode.
- **FL** — FineLock mode; **FL=1 & DV=0 ⇒ WalkDown phase; FL=1 & DV=1 ⇒ tracking in FineLock**.
- **DV** — CoarseTrack or FineLock succeeded (DataValid).
- **SP** — star presence (LOCOUNT < ΣPMT < HICOUNT).
- **PCS** — HST guided by ≥1 FGS (added to products Nov 2000; 0 during gyro-only intervals,
  recentering, loss of lock).

Successful POS-mode acquisition sequence (DHB Table 2.3, p.18): slew (SSM) → spiral search
(SR) → star found (SR+SP) → CoarseTrack (CT+SP) → CT DataValid (CT+DV+SP) → FineLock
attempt (FL+SP) → **FineLock tracking (FL+DV+SP)**.

Astrometry uses three intervals (DHB p.19): the **slew** (background counts), the
**WalkDown** (PMT data locating the interferometric null — feeds the K1 centroid
correction), and **FineLock tracking** (the position measurement itself).

calfgsA's equivalent state machine walks group 7 for SEARCH → CT → CT/DV → FL → FL/DV →
STOP/SSM/LOS boundaries (`locate_flags.f:51-79`).

Full 32-bit flag words observed in the MAST FITS FLAGS channel during FineLock+DataValid:
`0x30880000` (FGS1R, 2000 era) / `0x30800000` (FGS3, 1993 era).

**Bit-level decode (empirical):** matching the
time-ordered word sequence of astrometer acquisitions against the Table 2.3 ladder on
proposal 8469 (`f6at0101m` FGS1R: `0x10480000` 20.6 s → `0x22080000` 0.6 s →
`0x21080000` 12.0 s → `0x39080000` 1.9 s → `0x20880000` 2.9 s → `0x30880000` 59.4 s →
`0x30480000` 1.6 s) and on the 1993-era `f0zk0l08m` (same pattern minus bit 19) gives:

| bit | mask | flag |
|---|---|---|
| 29 | `0x20000000` | SP star presence |
| 28 | `0x10000000` | DV DataValid (stays latched through the next slew) |
| 27 | `0x08000000` | unidentified; transiently set during the CT+DV phase |
| 25 | `0x02000000` | SR spiral search |
| 24 | `0x01000000` | CT CoarseTrack |
| 23 | `0x00800000` | FL FineLock (with DV=0: WalkDown) |
| 22 | `0x00400000` | SSM IFOV under SSM/486 control |
| 19 | `0x00080000` | PCS (≥1 FGS guiding; present in products after ~Nov 2000 only) |

The tracking word is therefore FL|DV|SP (+PCS in post-2000 products) — exactly the DHB
p.19 guider description — and both eras' astrometer words above decompose accordingly.
Cross-checks: SP is off during the background slew (first interval) as DHB requires;
during a 2000-era gyro-recentering event both guiders' words drop bit 19 while one keeps
FL and the other shows SSM (`picklefgs.dejitter` module docstring).

**Guider flag phenomenology (proposal 8469, measured):** guiders tracking in
FineLock show `0x30880000` (100% of astrometer FineLock windows in 9 of 12 orbits). In
orbits `f6at02/08/10` one FGS guides in FineLock while the other sits **parked** at
`0x30480000` = SSM|DV|SP|PCS with its servo frozen (position constant to ~1 mas, 20 Hz
encoder-LSB dither; *not* CoarseTrack — no nutation circle): single-FineLock-guider
mode, roll presumably on gyros. The 1993-era `f0zk0l08m` guider pair shows FGS1
tracking (`0x30800000`) and FGS2 idle at `0x20000000` (SP only). Guider masks must be
bit-level (`picklefgs.dejitter.tracking_mask`), not whole-word.

## 5. Header keywords that the pipeline consumes

From DHB p.20 (GEIS `.a?h`; same keywords appear in the FITS products):

| Keyword | Use |
|---|---|
| `NAXIS1` | samples per group |
| `GCOUNT` | 7 or 17 (see §2) |
| `BITPIX`/`DATATYPE` | 32-bit int |
| `FGSID` | which FGS is the astrometer |
| `FGSNO` | which FGS this file belongs to |
| `PASTMODE` | POSITION or TRANSFER (17-ch science files use `AASTMODE`) |
| `AUTOS`/`PUTOS` | actual / predicted obs start (UT) |
| `PRAV1`, `PDECV1`, `PROLLV3` | predicted V1 pointing + V3 roll (predicted roll can err by ≤0.4°; the OMS-computed actual roll in `*_jif.fits` is better for final science, DHB p.21) |
| `PRATGT`, `PDECTGT`, `TARGNAME`, `TARGETID` | target |
| `PX_POS…PZ_VEL` | HST state vector at PUTOS (DVA input) |
| `FGSREFV2/V3`, `FGS_PAV3` | aperture reference position / PA |
| `FGSOFFV2/V3` | DVA alignment point (valid for obs after Sept 2001; earlier obs need the SMS-derived alignment-point library — calfgsA's missing `grand.slew` file, `read_pcs_alignment_pt.f:39`) (DHB p.22) |
| `CAST_FLT` | filter (F5ND vs F583W ⇒ cross-filter correction; `PUPIL` also occurs — see below) |

The `_cvt.dmh` support file's only pipeline-critical keyword is **`DGESTAR`** — identifies
which guiding FGS held the *dominant* guide star (needed for dejitter) (DHB p.21).

**Header schema differs by era (1992-1997 FGS3 files carry
163 keywords, 2000-era products 189).** The 17-channel 1992/1993-era products carry
**no `TARGNAME`, `RA_TARG`/`DEC_TARG`, `PROPOSID`, `FGSOFFV2/V3` or `DATE-OBS`** — target
identity is `TARGETID` alone, formatted `"<proposal>_<n>"` (e.g. `2939_11`, `4031_11`), and
the pointing/time keywords are the predicted `PRATGT`/`PDECTGT`/`AUTOS`/`PUTOS` ones above.
Any code keying on 2000-era-only keywords silently misclassifies the whole 1990s FGS3
archive (`picklefgs.science.exposure_target_name` is the era-tolerant accessor). `CAST_FLT` values in *both* eras are `F583W`, `F5ND` and `PUPIL` — `F5ND` is
**not** renamed in the old products (archive census: 486 pre-2000 exposures carry it), and
`PUPIL` is the 2/3 pupil stop, not an attenuator (spec/05 (f)).

## 6. Practical reader requirements for pickle-fgs

1. Read MAST `_a?f.fits` natively (astropy); map channels via `GTYPE*` keywords, supporting
   both Layout A and Layout B.
2. Mask fill sentinels 99999998/99999999 everywhere.
3. Decode flags per product era (bit 19 = PCS, post-Nov-2000 products only; bit table
   in §4), expand 6.67 Hz → 40 Hz by `floor(i/6)`.
4. Segment each observation into slew/background, WalkDown, FineLock-tracking intervals.
5. Always load all three FGS files per rootname (guiders needed for dejitter).
6. Optional (for the calfgsA regression oracle): a FITS→GEIS writer implementing §3's
   layout, big-endian.
