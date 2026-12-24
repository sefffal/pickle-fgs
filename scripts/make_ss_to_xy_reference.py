"""Build the ss_to_xy acceptance reference: oracle values from calfgsA itself.

Two independent oracles, cross-checked against each other before anything is
written:

1. **Compiled Fortran** — the original, unmodified ``ss_to_xy_for.f`` (via the
   ``calfgsa-original`` symlink) built with gfortran plus a tiny stdin/stdout
   driver written to a temp dir.  Nothing under ``calfgsa-original/`` is touched.
2. **Parsed-source Python** — a scalar transcription whose constants and both
   128-entry FGS3 error tables are *parsed out of the Fortran source text at
   runtime* (regex on the DATA statements), so a typo in any hand-copied table
   in ``picklefgs.geometry`` cannot silently agree with this oracle.

Output: ``tests/data/ss_to_xy_reference.npz`` with (ifgs, ss_a, ss_b, x, y)
for a grid spanning the full encoder range on all three FGS units, plus
targeted cases (all 128 FGS3 low-bit table entries, the DHB p.28 example,
encoder extremes, and near-degenerate arm separations exercising the clamps).

Usage:  python scripts/make_ss_to_xy_reference.py
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
FSRC = REPO / "calfgsa-original" / "fsrc" / "ss_to_xy_for.f"
OUT = REPO / "tests" / "data" / "ss_to_xy_reference.npz"

FULL_REV = 2**21 - 1  # calfgsA counts per revolution (ss_to_xy_for.f:172)

DRIVER = """\
      program driver
      implicit none
      integer * 4       ifgs, ssa, ssb, ios
      double precision  x, y
 10   continue
      read (*, *, iostat=ios) ifgs, ssa, ssb
      if (ios .ne. 0) stop
      call ss_to_xy_for (ifgs, ssa, ssb, x, y)
      write (*, '(ES26.17E3, 1X, ES26.17E3)') x, y
      goto 10
      end
"""


# ----------------------------------------------------------------------------
# Oracle 1: parse the Fortran source for constants/tables, transcribe the math
# ----------------------------------------------------------------------------

def _parse_fortran(src: str):
    """Extract the *active* (uncommented) DATA statements from ss_to_xy_for.f."""

    def data_values(name: str) -> list[float]:
        # An active DATA statement: 6+ leading spaces (no 'c' comment marker),
        # then the slash-delimited value list, possibly spanning continuation
        # lines starting with '*'.
        m = re.search(
            rf"^      data {name}\s*\n?[\s\S]*?/([^/]+)/",
            src,
            flags=re.MULTILINE,
        )
        if m is None:
            raise ValueError(f"active DATA statement for {name} not found")
        body = re.sub(r"^\s*\*", " ", m.group(1), flags=re.MULTILINE)
        return [float(tok) for tok in body.replace("\n", " ").split(",")]

    consts = {name: data_values(name) for name in
              ["theta_A_dev", "theta_B_dev", "theta_A_offset", "theta_B_offset", "mag"]}
    for name, vals in consts.items():
        assert len(vals) == 3, (name, vals)
    ssa_err = data_values("fgs3_SSA_ERR")
    ssb_err = data_values("fgs3_SSB_ERR")
    assert len(ssa_err) == 128 and len(ssb_err) == 128
    return consts, ssa_err, ssb_err


def python_oracle(src: str):
    consts, ssa_err, ssb_err = _parse_fortran(src)

    def one(ifgs: int, ss_a: int, ss_b: int):
        i = ifgs - 1
        ss_a_corr = ss_b_corr = 0.0
        if ifgs == 3:
            ss_a_corr = ssa_err[ss_a & 127]
            ss_b_corr = ssb_err[ss_b & 127]
        pi = 3.141592653589793
        d2r = pi / 180.0
        a = consts["theta_A_dev"][i] * d2r
        b = consts["theta_B_dev"][i] * d2r
        lsb = 1.296e6 / 2097151
        angle_a = ((ss_a * lsb + ss_a_corr) / 3600.0 + consts["theta_A_offset"][i]) * d2r
        angle_b = ((ss_b * lsb + ss_b_corr) / 3600.0 + consts["theta_B_offset"][i]) * d2r
        r = math.acos(math.cos(a) * math.cos(b)
                      - math.sin(a) * math.sin(b) * math.cos(angle_b - angle_a))
        arg = (math.cos(b) - math.cos(a) * math.cos(r)) / (math.sin(a) * math.sin(r))
        if arg >= 1.0:
            value = 0.0
        elif arg <= -1.0:
            value = pi
        else:
            value = math.acos(arg)
        phi = angle_a + value
        r = r / consts["mag"][i]
        return (math.sin(r) * math.cos(phi) / d2r * 3600.0,
                math.sin(r) * math.sin(phi) / d2r * 3600.0)

    return one


# ----------------------------------------------------------------------------
# Oracle 2: the original Fortran, compiled
# ----------------------------------------------------------------------------

def fortran_oracle(tmp: Path, promote_literals: bool):
    """Compile the unmodified ss_to_xy_for.f behind a stdin/stdout driver.

    ``promote_literals=False`` reproduces the as-built calfgsA: the DATA
    statements carry no d0 suffixes, so the PMDB constants are truncated to
    REAL*4 (~7 significant digits) before widening — a genuine calfgsA quirk
    worth tens of µas (see docs/calfgs-findings.md).  ``True`` promotes
    default-real literals to double (-fdefault-real-8 -fdefault-double-8),
    giving the full-precision constants pickle-fgs adopts.
    """
    flags = ["-fdefault-real-8", "-fdefault-double-8"] if promote_literals else []
    driver = tmp / "driver.f"
    driver.write_text(DRIVER)
    exe = tmp / f"ss_to_xy_driver_{int(promote_literals)}"
    subprocess.run(
        ["gfortran", "-O0", "-std=legacy", *flags, "-o", str(exe), str(driver), str(FSRC)],
        check=True, capture_output=True, text=True,
    )

    def run(rows: np.ndarray) -> np.ndarray:
        lines = "\n".join(f"{g} {a} {b}" for g, a, b in rows)
        out = subprocess.run([str(exe)], input=lines, capture_output=True,
                             text=True, check=True).stdout
        vals = np.array([[float(t) for t in ln.split()] for ln in out.splitlines()])
        assert vals.shape == (len(rows), 2)
        return vals

    return run


# ----------------------------------------------------------------------------
# Grid
# ----------------------------------------------------------------------------

def build_grid() -> np.ndarray:
    rows = []
    # 40x40 grid over the full encoder range, all three FGS units.
    axis = np.linspace(0, FULL_REV - 1, 40).astype(np.int64)
    for ifgs in (1, 2, 3):
        for sa in axis:
            for sb in axis:
                rows.append((ifgs, sa, sb))
    # All 128 low-bit table entries on both FGS3 encoders.
    for k in range(128):
        rows.append((3, 335827 - (335827 & 127) + k, 707821 - (707821 & 127) + (127 - k)))
    # DHB Ch.3 example counts (spec/02 §7) on every unit.
    for ifgs in (1, 2, 3):
        rows.append((ifgs, 335827, 707821))
    # Encoder extremes and equal/near-equal shaft angles (v-clamp region).
    for ifgs in (1, 2, 3):
        for sa, sb in [(0, 0), (FULL_REV - 1, FULL_REV - 1), (0, FULL_REV - 1),
                       (1000000, 1000000), (1000000, 1000001), (1000000, 999999),
                       (1000000, 1000000 + FULL_REV // 2)]:
            rows.append((ifgs, sa, sb))
    return np.array(rows, dtype=np.int64)


def main() -> int:
    src = FSRC.read_text()
    py = python_oracle(src)
    rows = build_grid()

    with tempfile.TemporaryDirectory() as tmp:
        f_xy = fortran_oracle(Path(tmp), promote_literals=True)(rows)
        asbuilt_xy = fortran_oracle(Path(tmp), promote_literals=False)(rows)

    py_xy = np.array([py(*r) for r in rows])
    diff = np.abs(f_xy - py_xy)
    asbuilt_diff = np.abs(f_xy - asbuilt_xy)
    print(f"{len(rows)} grid points; max |Fortran - parsed-Python| = {diff.max():.3e} arcsec")
    print(f"as-built REAL*4-constant quirk: max |promoted - as-built| = "
          f"{asbuilt_diff.max():.3e} arcsec (ledger evidence)")
    if diff.max() > 1e-9:
        print("FAIL: oracles disagree beyond 1 nanoarcsec — investigate before writing.")
        return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        ifgs=rows[:, 0].astype(np.int8),
        ss_a=rows[:, 1], ss_b=rows[:, 2],
        x=f_xy[:, 0], y=f_xy[:, 1],
    )
    print(f"wrote {OUT.relative_to(REPO)} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
