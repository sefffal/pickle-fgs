#!/usr/bin/env python
"""Where are the released stars relative to Gaia DR4, and what do the epochs add to it?  (Not a figure: numbers for the text.)

The epochs of each star are averaged after subtracting the path that Gaia DR4 predicts (position, proper motion and parallax),
with the full covariance matrix.  For stars seen through F5ND the filter offset of the file's prior is removed and its error
included.  The mean offset tests the absolute positions (expected: its error, Gaia's, and the offset that
reference stars have from Gaia, scripts/noise_widths.py); its error, divided by the years to 2017.5, is how well the mean
motion between the two missions is known.

    python paper/figures/check_positions.py
"""

import json

from astropy.io import fits

from style import *

from picklefgs import fgs1r_select
from picklefgs.jointplates import NoiseWidths

EPOCH = 2017.5
OWN = NoiseWidths.load(fgs1r_select.NOISE_WIDTHS).catalogue_mas  # by which stars are off their Gaia places anyway
fields = {t["name"]: t["field"] for t in json.loads((REPO / "fields/registry.json").read_text())["targets"]}
scored = {r["name"] for r in json.loads((REPO / "validation/summary.json").read_text())["sample"]}
rows = []
for s in json.loads((REPO / "release/v1.0/index.json").read_text())["stars"]:
    with fits.open(REPO / "release/v1.0" / s["file"]) as h:
        e, w = h["EPOCHS"].data, h["WEDGE"].header
        m = np.array([[e["M11"], e["M12"]], [e["M21"], e["M22"]]]).transpose(2, 0, 1) * e["IS_F5ND"][:, None, None]
        prior, sd = ([w.get(k + a, 0.0) for a in "XY"] for k in ("WPRI_", "WSIG_"))
        a = m.reshape(-1, 2)
        cov = np.array(h["COV_MARG"].data, float) + a @ np.diag(np.square(sd)) @ a.T
        y, t = np.stack([e["DX_MAS"], e["DY_MAS"]], 1) - m @ np.array(prior), np.array(e["JYEAR_TDB"], float)
    with fits.open(REPO / f"products/gaia_dr4_{fields[s['name']]}.fits") as h:
        g = h[1].data[h[1].data["source_id"] == int(s["gaia_dr4_source_id"])][0]
    one, ci = np.tile(np.eye(2), (t.size, 1)), np.linalg.inv(cov)
    f = np.linalg.inv(one.T @ ci @ one)
    mean = f @ one.T @ ci @ y.ravel()
    years = EPOCH - np.sum((one.T @ ci).sum(0).reshape(-1, 2).sum(1) * t) / ci.sum()
    gaia = np.array([[g[c + "_error"], g["pm" + c + "_error"]] for c in ("ra", "dec")], float)
    both = f + np.diag(gaia[:, 0] ** 2 + (gaia[:, 1] * years) ** 2 + OWN**2)
    rows.append(dict(name=s["name"], scored=s["name"] in scored, mean=mean, sigma=np.sqrt(np.diag(f)), years=years,
                     q=mean @ np.linalg.solve(both, mean) / 2, expected=np.sqrt(np.diag(both)), error=np.sqrt(np.trace(f) / 2),
                     motion=np.sqrt(np.trace(f) / 2 + np.mean(gaia[:, 0] ** 2)) / years, gaia_motion=np.sqrt(np.mean(gaia[:, 1] ** 2))))


def column(key, only=lambda r: True):
    return np.array([r[key] for r in rows if only(r)])


def is_scored(r):
    return r["scored"]


off, sig, q = (column(k, is_scored) for k in ("mean", "expected", "q"))
print(f"{len(off)} scored stars: rms offset {np.sqrt(np.mean(off**2)):.2f} mas where {np.sqrt(np.mean(sig**2)):.2f} is expected, "
      f"error scale {np.sqrt(q.mean()):.2f}, {(q > np.log(10)).sum()} beyond their 90% limit")
print("   mean offset", np.round(off.mean(0), 2), "+-", np.round(off.std(0, ddof=1) / len(off) ** 0.5, 2), "mas (RA*, Dec)")
print(f"{len(rows)} stars: position error {np.median(column('error')):.2f} mas per axis, {np.median(column('years')):.1f} years before {EPOCH}")
motion = column("motion")
print("   mean motion known to", np.round(np.nanpercentile(motion, [10, 50, 90]), 3), "mas/yr (10, 50, 90 %);",
      f"Gaia's own for the scored stars {np.median(column('gaia_motion', is_scored)):.4f}")
far = column("years") > 5
a = np.median((2 * column("error") / column("years") ** 2)[far])
print(f"   acceleration known to {a:.3f} mas/yr2 ({far.sum()} stars with more than 5 years):",
      f"{a * 1e-3 * 10 / (4 * np.pi**2) * 20**2 * 1047.6:.1f} Jupiter masses at 20 au, 10 pc")
for r in rows:
    if r["name"] in ("eps Eri", "14 Her", "ups And"):
        print("  ", r["name"], np.round(r["mean"], 1), "+-", np.round(r["sigma"], 1))
