# Calibration models and how well they do

All reference positions come from Gaia DR4.

## Which reference stars are used

| Gaia DR4 solution | Treatment | Why |
|---|---|---|
| Single star, RUWE ≤ 1.4 (calibration) or ≤ 2.5 (targets) | Used | |
| Binary orbit | Used on the system's average motion; position error 4 mas instead of 2 in target fields | FGS finds these stars 1–8 mas from that motion, mostly 1–4, about the same as single stars |
| Accelerating | Rejected, except where most visits would have fewer than three reference stars | Off by up to 40 mas at the FGS epochs. When used, the star follows its straight-line motion with an error that grows with its acceleration; extrapolating the curve does worse |
| Any star with another DR4 source within 1″ | Rejected | FGS may lock on either star of the pair, and RUWE does not flag them. On zeta Gem, FGS sat on the *other* star of a 0.35″ pair, 360 mas from where the catalog put the reference |
| Environment (crowded or disturbed) | Rejected | Some are fine and others are off by 160 mas or more, with nothing in the catalog to tell which |

This was measured on 43 affected stars in the calibration and validation fields. Down-weighting the
accelerating stars instead of rejecting them made parallax errors about 20 % smaller but brought the
parallaxes no closer to Gaia. The full orbits of the binaries have not been tried, only their average
motion.

The close-pair rule applies to the target fields, where it removes one reference each from zeta Gem,
W Sgr and FF Aql. Separations of 1.1–1.5″ did no measurable harm. The calibration models contain no
star with a neighbour within 1″, so they did not change. The catalogs stop near magnitude 17.5, so a
fainter companion would be missed.

## Held-out performance

"Held-out" errors come from leaving one star out of the fit at a time and predicting it. A reduced
χ² of 1 would mean the stated errors are exactly right.

| Model | Exposures used | Held-out error x / y (mas) | Held-out χ²red x / y |
|---|---|---|---|
| FGS1r, 2000.98–2008.69 | 990 of 1321 | 2.96 / 2.60 | 1.26 / 1.33 |
| FGS3, 1993.0–1995.9 | 932 | 3.96 / 3.60 | 1.37 / 1.50 |
| FGS3, 1995.9–2000.0 | 777 | 5.03 / 3.04 | 1.71 / 1.44 |

- **The stated errors are too small by about 10–30 %** (√χ²red) on held-out stars, mostly near the
  edge of the field of view.
- **Files:** `products/fgs1r_model.npz` and `products/fgs3_model.npz`; details of the FGS3 fit are in
  `fgs3_model.md`. Rebuild with `scripts/build_fgs1r_model.py` and `scripts/build_fgs3_model.py`.
- **Binary orbit stars** improve FGS1r on both axes. For FGS3 they help y but not x: after 1996 the two
  that carry most of the data miss by about 7 mas in x.
- **FGS3** has no cross-filter calibration, so it can only be used on series taken entirely in
  F583W. This repository has no FGS3 science target validated against Gaia.
- **The cross-filter model** (`products/fgs1r_crossfilter_wedge_v1.npz`) compares each star with
  itself and does not use Gaia.
- **The lateral-color term** (`products/fgs1r_latcol.npz`) is small and not significant on its own.
- **One inconsistency:** the FGS1r fit reduces proposal 8469 without the differential
  velocity-aberration correction, although later tests favour applying it (spec/04 §6).
