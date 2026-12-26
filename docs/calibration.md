# Calibration models and how well they do

All reference positions come from Gaia DR4.

## Which reference stars are used

| Gaia DR4 solution | Treatment | Why |
|---|---|---|
| Single star, RUWE ≤ 1.4 (calibration) or ≤ 2.5 (targets) | Used | |
| Binary orbit | Used on the system's average motion; position error 4 mas instead of 0.7 in target fields | FGS finds these stars 1–8 mas from that motion, mostly 1–4, about the same as single stars |
| Accelerating | Rejected, except where most visits would have fewer than three reference stars | Off by up to 40 mas at the FGS epochs. When used, the star follows its straight-line motion with an error that grows with its acceleration; extrapolating the curve does worse |
| Any star with another DR4 source within 1″ | Used, with its position unknown to 500 mas | FGS may lock on either star of the pair, and RUWE does not flag them. On zeta Gem, FGS sat on the *other* star of a 0.35″ pair, 360 mas from the catalog position. Such a star still shows how the plate changes from orbit to orbit |
| Probable unresolved pair (shallow fringe, `scripts/vet_references.py`) | Used, with its position unknown to 20 mas | FGS locks on the brighter star, Gaia reports the blended light |
| Environment (crowded or disturbed) | Rejected | Some are fine and others are off by 160 mas or more, with nothing in the catalog to tell which |

This was measured on 43 affected stars in the calibration and validation fields. Down-weighting the
accelerating stars instead of rejecting them made parallax errors about 20 % smaller but brought the
parallaxes no closer to Gaia. The full orbits of the binaries have not been tried, only their average
motion.

The calibration models contain no star with a neighbour within 1″. Separations of 1.1–1.5″ did no measurable harm. The
catalogs stop near magnitude 17.5, so a fainter companion would be missed.

A star is identified by where FGS measured it, not by the coordinates in the observing plan: some of those are wrong by
arcseconds or nearer to another star (`fields/registry.json`).

## Two eras of FGS1r

FGS1r's articulating mirror was adjusted on **2009 January 22**, between 02:39 and 14:40 UTC, to
restore its fringes (FGS Instrument Handbook v28, §2.5). It is the only adjustment since 1998. The
same 17 stars of NGC 5617 were observed on both sides of that gap. Orbits on one side repeat to
2 mas; across it they differ by 3.3 / 4.3 mas (x / y) after an affine fit, with a scale jump of about
4 mas per 100″. So the model has two eras, split at 2009.0592
(`picklefgs.fgs1r_select.REALIGNMENT_JYEAR`), that share nothing but the star catalog: each has its own
distortion polynomial, star-selector offsets and plate shape. A target observed on both sides is still
reduced in one solve, with its visits before and after treated as separate roll families.

One polynomial is enough for each era: a calibration program left out of the fit leaves 1.9–2.5 mas
under the polynomial of its own era, against 1.8–2.5 with one of its own and 2.4–3.4 under that of
the other era.

**The later era is less well known**, and its files say so:

| Date | Star-selector error (mdeg), ρ / κ | Its share of one epoch's position error on six reference stars (mas) |
|---|---|---|
| 2004.5 | 0.04 / 0.3 | 0.5 |
| 2009.0 | 0.09 / 0.6 | 1.1 |
| 2009.1 | 0.28 / 1.0 | 1.8 |
| 2009.6–2015 | 0.25 / 0.85 | 1.6 |
| 2016.6 | 0.28 / 1.0 | 1.9 |
| 2018.7 | 0.40 / 1.5 | 2.9 |

The total is 3–4 mas per epoch for such a field. After 2009 the offsets jump from orbit to orbit
without memory, so the model is a quadratic in time plus that scatter. No calibration orbit falls between the
adjustment and 2009.64, and only one per year after 2013. The linear plate terms also scatter more
from orbit to orbit: 1.3 mas per 100″ in scale and cross, against 0.4 before.

**Filters after 2009.** Six star-orbits (2009.3–2014.0) agree with the earlier F5ND cross-filter model
(χ² 2.6 / 6 in x, 5.3 / 6 in y), with a shift of −0.30 ± 0.36 and −0.68 ± 0.33 mas. The files keep the
model and add 0.4 / 0.7 mas of uncertainty. Two orbits cannot confirm the lateral-color term, so its
slope gets an extra error as large as itself.

## Held-out performance

"Held-out" errors come from leaving one star out of the fit at a time and predicting it. A reduced
χ² of 1 would mean the stated errors are exactly right.

| Model | Exposures used | Held-out error x / y (mas) | Held-out χ²red x / y |
|---|---|---|---|
| FGS1r, 2000.65–2009.06 | 1775 of 2373 | 2.49 / 2.55 | 1.22 / 1.28 |
| FGS1r, 2009.06–2017.62 | 806 of 1053 | 3.25 / 3.05 | 1.38 / 1.35 |
| FGS3, 1993.0–1995.9 | 932 | 3.96 / 3.60 | 1.37 / 1.50 |
| FGS3, 1995.9–2000.0 | 777 | 5.03 / 3.04 | 1.71 / 1.44 |

- **The stated errors are too small by about 10–30 %** (√χ²red) on held-out stars, mostly near the
  edge of the field of view.
- **Drift.** Before December 2026 aberration was corrected relative to the telescope axis, and the held-out error in y was 10–14 mas for
  a program fitted without drift terms. Relative to the point that the pointing system held still (spec/04 §2.1) it is 3–4 mas. Nearly all of what
  looked like drift within an orbit came from the correction.
- **Held-out programs.** Five M35 programs were left out of the calibration and cut into sparse
  fields of six random references and one target star (`paper/figures/held_out_m35.py`). The expected errors should then change by a factor
  0.79 ± 0.06 before 2009 (200 fields) and 0.85 ± 0.04 after (300 fields); 3 % and 5 % of the stars fall beyond their 90 % limit.
- **Held-out reference stars of the target fields** (`scripts/held_out_stars.py`), each solved as if it were
  the target. Before 2009, 394 stars in 85 fields: off by 1.65 mas rms where 1.79 is expected, 8 % beyond their
  90 % limit. After 2009, 137 stars in 31 fields: 2.05 mas where 2.15 is expected, 9 %. The errors are right within 2–4 %. (Expected: the stated
  error, Gaia's, and the 0.74 mas by which stars are off their Gaia places; spec/06 §5.2.)
- **Their parallaxes.** 425 of these solutions measure a parallax. They scatter about Gaia by 1.01 ± 0.03 of their errors.
- **Differences between epochs** of the same stars, which an orbit fit depends on. χ² per degree of freedom is 0.98
  between seasons at one roll angle and 1.05 within seasons. Within a season the stars scatter by 1.88 mas.
- **Bright stars** do about 10 % better than stated (spec/06 §5.4).
- **An independent field.** NGC 5617 was observed right before and right after the realignment (8 stars that can be
  scored). The two eras place each star at the same spot within their errors (χ² 11.2 for 16). Against Gaia the
  factor is 1.2 in both.
- **Files:** `products/fgs1r_model.npz` and `products/fgs3_model.npz`; details of the FGS3 fit are in
  `fgs3_model.md`. Rebuild with `scripts/build_fgs1r_model.py` and `scripts/build_fgs3_model.py`.
- **Binary orbit stars** improve FGS1r on both axes. For FGS3 they help y but not x: after 1996 the two
  that carry most of the data miss by about 7 mas in x.
- **The FGS3 model** uses HST's velocity at the start of each exposure, not at its middle as FGS1r does; both fit equally well. Rebuilding it
  that way flips a tie between two pairs of exposures in orbit f3fv02, so it was left as it is.
- **FGS3** has no cross-filter calibration, so it can only be used on series taken entirely in
  F583W. This repository has no FGS3 science target validated against Gaia.
- **The cross-filter model** (`products/fgs1r_crossfilter_wedge.npz`) compares each star with
  itself and does not use Gaia.
- **Colour and brightness** (`products/fgs1r_star_terms.json`): FGS1r measures red stars at larger x than blue ones,
  0.84 ± 0.17 mas per magnitude of BP−RP, and faint stars at slightly smaller x (−0.37 ± 0.06 mas at G 14). Both were measured on the reference
  stars of all science fields and are removed from every star. Leaving them out would bias the parallax of a target
  one magnitude redder than its references by about −0.8 mas, and that of a bright star seen through F5ND by about
  −0.6 mas (`spec/05`).
