"""Build the checked-in mini FITS samples under tests/data/.

Cuts a short window (containing a pre-FineLock -> FineLock transition) out of
one real Layout A file and one real Layout B file, repacking the 6.67 Hz FLAGS
channel so the result is a valid product per spec/01 §3 (flags occupy the
first 1/6 of the row; remainder is fill). Alongside each mini file it writes a
JSON of expected values computed *here, independently of picklefgs.io*, which
tests/test_io_mini.py compares against the reader.

Run from the repo root (reads through the data/ symlinks):

    python scripts/make_mini_samples.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

FILL = 99999998
N_KEEP = 1200  # 40 Hz samples (30 s); multiple of 6
PRE_FLAGS = 20  # flag samples (3 s) to keep before the FineLock transition

SOURCES = {
    # layout label -> (source file, FLAGS channel index, FineLock+DV word)
    "layout_a": (
        "data/ofad_calibration/raw/proposal_8469/mastDownload/HST/"
        "f6at0101m/f6at0101m_a1f.fits",
        6,
        0x30880000,  # FGS1R
    ),
    "layout_b": (
        "data/proxima_cen/raw/mastDownload/HST/f0zk0l08m/f0zk0l08m_a3f.fits",
        16,
        0x30800000,  # FGS3
    ),
    # 1992 FGS3 (proposal 2939) through the PUPIL stop: the
    # oldest header schema on disk (no TARGNAME/RA_TARG/PROPOSID, TARGETID
    # "<proposal>_<n>") and the only PUPIL exposure among the fixtures --
    # the census-classification fixture for the 1992 header schema.
    "1992_pupil": (
        "data/proxima_cen/raw/mastDownload/HST/f0v40101m/f0v40101m_a3f.fits",
        16,
        0x30800000,  # FGS3, pre-PCS era
    ),
}

OUT_DIR = Path("tests/data")


def cut_window(src: Path, flags_chan: int, fl_word: int, out: Path) -> dict:
    with fits.open(src) as hdul:
        hdr = hdul[0].header.copy()
        data = hdul[0].data.copy()

    n_chan, n_samp = data.shape
    n_flag = n_samp // 6
    flags = data[flags_chan, :n_flag].astype(np.int64)

    fl_slots = np.flatnonzero(flags == fl_word)
    if fl_slots.size == 0:
        raise RuntimeError(f"{src}: no FineLock+DV flag word {fl_word:#x} found")
    k0 = max(0, fl_slots[0] - PRE_FLAGS)  # first flag slot kept
    s0 = k0 * 6  # first 40 Hz sample kept
    n_keep = min(N_KEEP, (n_samp - s0) // 6 * 6)
    k_keep = n_keep // 6

    mini = np.empty((n_chan, n_keep), dtype=data.dtype)
    for c in range(n_chan):
        mini[c] = data[c, s0 : s0 + n_keep]
    # Repack FLAGS: kept 6.67 Hz words first, fill after (spec/01 §3).
    mini[flags_chan, :k_keep] = data[flags_chan, k0 : k0 + k_keep]
    mini[flags_chan, k_keep:] = FILL

    dt = float(hdr["CD1_1"])
    hdr["CRVAL1"] = float(hdr["CRVAL1"]) + s0 * dt
    hdr.add_history(f"pickle-fgs mini sample: samples [{s0}:{s0 + n_keep}] of {src.name}")
    hdr.add_history("FLAGS channel repacked to first 1/6 of the truncated row")
    fits.PrimaryHDU(data=mini, header=hdr).writeto(out, overwrite=True)

    # Expected values, computed here without importing picklefgs.
    flags_mini = mini[flags_chan, :k_keep].astype(np.int64)
    per_sample = flags_mini[np.minimum(np.arange(n_keep) // 6, k_keep - 1)]
    fl_mask = per_sample == fl_word
    enc_a = mini[_chan_index(hdr, "SSENCA")][fl_mask]
    enc_b = mini[_chan_index(hdr, "SSENCB")][fl_mask]
    xa = mini[_chan_index(hdr, "PMTXA")].astype(float)
    xb = mini[_chan_index(hdr, "PMTXB")].astype(float)
    sum_x = xa + xb
    fes_x = np.where(sum_x > 0, (xa - xb) / sum_x, 0.0)

    return {
        "source": str(src),
        "n_channels": int(n_chan),
        "n_samples": int(n_keep),
        "crval1": float(hdr["CRVAL1"]),
        "cd1_1": dt,
        "fgs_no": int(hdr["FGSNO"]),
        "finelock_word": fl_word,
        "n_finelock": int(fl_mask.sum()),
        "first_finelock_index": int(np.flatnonzero(fl_mask)[0]),
        "median_ssenca_finelock": float(np.median(enc_a)),
        "median_ssencb_finelock": float(np.median(enc_b)),
        "mean_fes_x_finelock": float(np.mean(fes_x[fl_mask])),
    }


def _chan_index(hdr: fits.Header, name: str) -> int:
    for i in range(int(hdr["NAXIS2"])):
        if str(hdr[f"GTYPE{i + 1}"]).strip() == name:
            return i
    raise KeyError(name)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label, (src, flags_chan, fl_word) in SOURCES.items():
        src = Path(src)
        out = OUT_DIR / f"mini_{label}_{src.name}"
        expected = cut_window(src, flags_chan, fl_word, out)
        (OUT_DIR / f"mini_{label}_expected.json").write_text(
            json.dumps(expected, indent=2) + "\n"
        )
        print(f"{out}  ({out.stat().st_size / 1024:.0f} KiB)")
        print(json.dumps(expected, indent=2))


if __name__ == "__main__":
    main()
