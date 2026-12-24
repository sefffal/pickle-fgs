"""Build the DVA acceptance reference: velab.c oracle values from calfgsA.

Compiles the original, unmodified* calfgsA differential-velocity-aberration
chain (``csrc/velab.c``, ``doquat.c``, ``trans.c``, ``vector.c``, ``matrix.c``,
``julian.c``, ``transform_time.c``, ``c_correct.c``, ``dstate.f``,
``jplsrc.f`` + the genuine DE405 binary ``JPLEPH.405`` shipped with the
delivery) behind a stdin driver in a temp dir, then runs it over grids of
FGS positions with **real exposure headers** (the two checked-in mini
samples: 2000-era FGS1r astrometer and 1993-era FGS3 astrometer), in all
modes: astrometer alignment-point, astrometer V1 (boresight), and every
guider->astrometer frame permutation (velab.c:89-124), including synthetic
FGS2-as-astrometer cases to lock those code paths.

*Three mechanical patches are applied to the *copies* (nothing under
``calfgsa-original/`` is touched):
  1. ``SPLIT`` -> ``SPLITJ`` in jplsrc.f (modern gfortran has a SPLIT
     intrinsic that shadows the F77 subroutine);
  2. ``NAMFIL`` re-pointed to a relative ``JPLEPH.405`` (the original
     hardcodes an absolute path that exceeds 72 columns);
  3. none to the C sources.

The DE405 read is validated in-process against erfa ``epv00`` (agreement
~5 km / 1e-9 AU/day = epv00's own fidelity vs DE405) before anything is
written — this also confirms ``dstate`` returns the **barycentric** Earth
state in the ICRS/J2000 equatorial frame (dpleph target 3, center 12).

Also measures and prints calfgsA defect #12 (spec/04 §3,
docs/calfgs-findings.md): ``split_time`` hands DE405 a JD 0.5 d late.

Output: ``tests/data/velab_reference.npz``.
Usage:  python scripts/make_velab_reference.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CSRC = REPO / "calfgsa-original" / "csrc"
JPLEPH = REPO / "calfgsa-original" / "JPLEPH.405"
OUT = REPO / "tests" / "data" / "velab_reference.npz"

sys.path.insert(0, str(REPO / "src"))
from picklefgs import dva, io  # noqa: E402

C_FILES = [
    "c_correct.c",
    "doquat.c",
    "julian.c",
    "matrix.c",
    "trans.c",
    "vector.c",
    "velab.c",
    "transform_time.c",
]
F_FILES = ["dstate.f", "jplsrc.f"]
HEADERS = ["filter.h", "prototypes.p", "correctdefs.h"]

DRIVER = r"""
#include <stdio.h>
#include <string.h>
#include "prototypes.p"
void dstate_(double*,double*,double*,double*,double*,double*,double*,double*);

int main(void)
{
    char line[1024];
    double X, Y, XC, YC, HX, HY, HZ, VX, VY, VZ, RA, DEC, ROLL, XV, YV;
    int fgs, astfgs, V1, yr, day, hr, min, sec, velab_fgs2;

    while (fgets(line, sizeof line, stdin)) {
        if (strncmp(line, "EPH", 3) == 0) {
            double jd1, jd2, xv_, yv_, zv_, xb, yb, zb;
            if (sscanf(line + 3, "%lf %lf", &jd1, &jd2) == 2) {
                dstate_(&jd1, &jd2, &xv_, &yv_, &zv_, &xb, &yb, &zb);
                printf("%.17e %.17e %.17e %.17e %.17e %.17e\n",
                       xb, yb, zb, xv_, yv_, zv_);
                fflush(stdout);
            }
            continue;
        }
        if (sscanf(line,
                   "%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf"
                   " %d %d %lf %lf %d %d %d %d %d %d",
                   &X, &Y, &HX, &HY, &HZ, &VX, &VY, &VZ, &RA, &DEC, &ROLL,
                   &fgs, &astfgs, &XV, &YV, &V1,
                   &yr, &day, &hr, &min, &sec) != 21)
            continue;
        velab_fgs2 = astfgs;
        c_correct_(&X, &Y, &XC, &YC, &HX, &HY, &HZ, &VX, &VY, &VZ,
                   &RA, &DEC, &ROLL, &fgs, &astfgs, &XV, &YV, &V1,
                   &velab_fgs2, &yr, &day, &hr, &min, &sec);
        printf("%.17e %.17e\n", XC, YC);
        fflush(stdout);
    }
    return 0;
}
"""


def build_oracle(workdir: Path) -> Path:
    for name in C_FILES + F_FILES + HEADERS:
        shutil.copy(CSRC / name, workdir / name)
    jpl = (workdir / "jplsrc.f").read_text()
    jpl = jpl.replace("SUBROUTINE SPLIT (", "SUBROUTINE SPLITJ (")
    jpl = re.sub(r"CALL SPLIT\s*\(", "CALL SPLITJ(", jpl)
    jpl = re.sub(r"NAMFIL= '[^']*'", "NAMFIL= 'JPLEPH.405'", jpl)
    (workdir / "jplsrc.f").write_text(jpl)
    (workdir / "JPLEPH.405").symlink_to(JPLEPH.resolve())
    (workdir / "driver.c").write_text(DRIVER)

    subprocess.run(
        ["cc", "-O2", "-c", *C_FILES, "driver.c"], cwd=workdir, check=True
    )
    subprocess.run(
        ["gfortran", "-O2", "-std=legacy", "-c", *F_FILES], cwd=workdir, check=True
    )
    objs = sorted(p.name for p in workdir.glob("*.o"))
    subprocess.run(["gfortran", "-o", "velab_oracle", *objs], cwd=workdir, check=True)
    return workdir / "velab_oracle"


def run_oracle(exe: Path, lines: list[str]) -> np.ndarray:
    res = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        cwd=exe.parent,
        check=True,
    )
    rows = [r.split() for r in res.stdout.strip().splitlines()]
    return np.array(rows, dtype=np.float64)


def validate_ephemeris(exe: Path) -> None:
    """DE405-vs-epv00 sanity: barycentric ICRS Earth state, correct byte order."""
    import erfa

    probes = [(2448988.5, 0.0), (2451545.0, 0.0), (2451899.0, 0.604513888)]
    out = run_oracle(exe, [f"EPH {a} {b}" for a, b in probes])
    for (jd1, jd2), row in zip(probes, out):
        _, pvb = erfa.epv00(jd1, jd2)
        dpos_km = np.linalg.norm(row[:3] - pvb[0]) * 1.495978707e8
        dvel = np.linalg.norm(row[3:] - pvb[1])
        assert dpos_km < 20.0, f"DE405 position mismatch at {jd1 + jd2}: {dpos_km} km"
        assert dvel < 5e-9, f"DE405 velocity mismatch at {jd1 + jd2}: {dvel} AU/day"
    print(f"DE405 read validated vs erfa epv00 on {len(probes)} epochs "
          "(barycentric ICRS confirmed)")


def grid_xy() -> tuple[np.ndarray, np.ndarray]:
    """7 radii x 9 position angles spanning the pickle annulus."""
    r = np.linspace(612.0, 840.0, 7)
    a = np.radians(np.linspace(-44.0, 44.0, 9))
    rr, aa = np.meshgrid(r, a)
    return (rr * np.sin(aa)).ravel(), (rr * np.cos(aa)).ravel()


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="velab_oracle_"))
    exe = build_oracle(tmp)
    validate_ephemeris(exe)

    # --- real exposure headers from the checked-in mini samples -------------
    exposures = []
    for fname in ("mini_layout_a_f6at0101m_a1f.fits", "mini_layout_b_f0zk0l08m_a3f.fits"):
        f = io.read_fgs_fits(REPO / "tests" / "data" / fname)
        h = f.header
        raw = str(h.get("AUTOS") or h["PUTOS"]).strip()
        cal = (int(raw[:4]), int(raw[4:7]), int(raw[7:9]), int(raw[9:11]),
               int(float(raw[11:])))  # calfgsA truncates seconds to int
        pos, vel = f.state_vector()
        exposures.append(
            dict(
                rootname=f.rootname,
                astfgs=f.astrometer_fgs,
                ra=float(h["PRAV1"]), dec=float(h["PDECV1"]), roll=float(h["PROLV3"]),
                pos=pos, vel=vel, cal=cal,
                offv2=float(h.get("FGSOFFV2", 0.0)), offv3=float(h.get("FGSOFFV3", 0.0)),
            )
        )

    xg, yg = grid_xy()
    cases: list[dict] = []
    for exp in exposures:
        ast = exp["astfgs"]
        align = dva.alignment_point(ast, exp["offv2"], exp["offv3"])
        modes = [(ast, align, 0), (ast, (0.0, 0.0), 1)]  # astrometer: align-pt, V1
        modes += [(g, align, 0) for g in (1, 2, 3) if g != ast]  # guider perms
        for fgs, al, v1 in modes:
            for x, y in zip(xg, yg):
                cases.append(dict(exp=exp, fgs=fgs, align=al, v1=v1, x=x, y=y))
        # synthetic FGS2-as-astrometer rows to lock the remaining permutations
        if ast != 2:
            al2 = dva.alignment_point(2, exp["offv2"], exp["offv3"])
            for fgs in (1, 2, 3):
                for x, y in zip(xg[::4], yg[::4]):
                    cases.append(
                        dict(exp=exp, fgs=fgs, align=al2, v1=0, x=x, y=y, ast_override=2)
                    )

    lines = []
    for c in cases:
        e = c["exp"]
        ast = c.get("ast_override", e["astfgs"])
        lines.append(
            f"{c['x']:.17g} {c['y']:.17g} "
            f"{e['pos'][0]:.17g} {e['pos'][1]:.17g} {e['pos'][2]:.17g} "
            f"{e['vel'][0]:.17g} {e['vel'][1]:.17g} {e['vel'][2]:.17g} "
            f"{e['ra']:.17g} {e['dec']:.17g} {e['roll']:.17g} "
            f"{c['fgs']} {ast} {c['align'][0]:.17g} {c['align'][1]:.17g} {c['v1']} "
            f"{e['cal'][0]} {e['cal'][1]} {e['cal'][2]} {e['cal'][3]} {e['cal'][4]}"
        )
    corrected = run_oracle(exe, lines)
    assert corrected.shape == (len(cases), 2)

    # --- DE405 Earth velocities at legacy and TDB-correct epochs ------------
    from astropy.time import Time

    eph_rows = []
    for e in exposures:
        jd_utc = dva.calfgs_utc_jd(*e["cal"])
        jd1_leg, jd2_leg = dva.legacy_ephemeris_jd(jd_utc)
        t = Time(jd_utc, format="jd", scale="utc")
        out = run_oracle(
            exe,
            [f"EPH {jd1_leg} {jd2_leg}", f"EPH {t.tdb.jd1} {t.tdb.jd2}"],
        )
        eph_rows.append(
            dict(jd_utc=jd_utc, earth_vel_legacy=out[0, 3:], earth_vel_tdb=out[1, 3:])
        )

    # --- defect #12 impact measurement (printed, recorded in the ledger) ----
    for e, eph in zip(exposures, eph_rows):
        ast = e["astfgs"]
        v_leg = dva.legacy_observer_velocity(eph["jd_utc"], e["vel"], eph["earth_vel_legacy"])
        v_tdb = dva.legacy_observer_velocity(eph["jd_utc"], e["vel"], eph["earth_vel_tdb"])
        q = dva.attitude_quaternion(e["ra"], e["dec"], e["roll"], ast)
        align = dva.alignment_point(ast, e["offv2"], e["offv3"])
        for label, al, v1 in (("align-pt", align, False), ("V1", None, True)):
            xa, ya = dva.deaberrate_xy(xg, yg, v_leg, q, al, fgs=ast, astfgs=ast, v1_mode=v1)
            xb, yb = dva.deaberrate_xy(xg, yg, v_tdb, q, al, fgs=ast, astfgs=ast, v1_mode=v1)
            d = np.hypot(xa - xb, ya - yb) * 1e3
            dd = np.hypot((xa - xb) - (xa - xb).mean(), (ya - yb) - (ya - yb).mean()) * 1e3
            print(
                f"defect#12 impact {e['rootname']} {label:8s}: "
                f"max {d.max():6.4f} mas, median {np.median(d):6.4f} mas; "
                f"field-differential (mean removed) max {dd.max():6.4f} mas"
            )

    # --- assemble NPZ --------------------------------------------------------
    n = len(cases)
    arr = dict(
        x=np.array([c["x"] for c in cases]),
        y=np.array([c["y"] for c in cases]),
        fgs=np.array([c["fgs"] for c in cases], dtype=np.int32),
        astfgs=np.array(
            [c.get("ast_override", c["exp"]["astfgs"]) for c in cases], dtype=np.int32
        ),
        v1=np.array([c["v1"] for c in cases], dtype=np.int32),
        align_x=np.array([c["align"][0] for c in cases]),
        align_y=np.array([c["align"][1] for c in cases]),
        ra_v1=np.array([c["exp"]["ra"] for c in cases]),
        dec_v1=np.array([c["exp"]["dec"] for c in cases]),
        roll_v3=np.array([c["exp"]["roll"] for c in cases]),
        hst_vel=np.array([c["exp"]["vel"] for c in cases]),
        jd_utc=np.array([dva.calfgs_utc_jd(*c["exp"]["cal"]) for c in cases]),
        earth_vel_legacy=np.array(
            [eph_rows[exposures.index(c["exp"])]["earth_vel_legacy"] for c in cases]
        ),
        earth_vel_tdb=np.array(
            [eph_rows[exposures.index(c["exp"])]["earth_vel_tdb"] for c in cases]
        ),
        x_corrected=corrected[:, 0],
        y_corrected=corrected[:, 1],
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **arr)
    print(f"wrote {OUT} ({n} cases, {len(exposures)} real exposure headers)")

    # quick self-check: package vs oracle right here
    from numpy import maximum

    worst = 0.0
    for i in range(n):
        vel = dva.legacy_observer_velocity(
            arr["jd_utc"][i], arr["hst_vel"][i], arr["earth_vel_legacy"][i]
        )
        qfgs = int(arr["fgs"][i] if arr["v1"][i] else arr["astfgs"][i])
        q = dva.attitude_quaternion(
            arr["ra_v1"][i], arr["dec_v1"][i], arr["roll_v3"][i], qfgs
        )
        px, py = dva.deaberrate_xy(
            arr["x"][i], arr["y"][i], vel, q,
            (arr["align_x"][i], arr["align_y"][i]),
            fgs=int(arr["fgs"][i]), astfgs=int(arr["astfgs"][i]),
            v1_mode=bool(arr["v1"][i]),
        )
        worst = maximum(
            worst,
            max(abs(px - arr["x_corrected"][i]), abs(py - arr["y_corrected"][i])),
        )
    print(f"self-check: max |package - oracle| = {worst * 1e6:.6f} uas")
    assert worst < 1e-6, "package disagrees with oracle beyond 1 uas"


if __name__ == "__main__":
    main()
