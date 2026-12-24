# FGS3 instrument model

Built by `scripts/build_fgs3_model.py` from `data/fgs3_ltstab` (2629 usable exposures).

## Selection and gates

| stage | exposures |
|---|---|
| total | 2752 |
| kept | 2681 |
| cut_unreadable | 10 |
| cut_short | 2 |
| cut_transfer | 8 |
| cut_not_fgs3 | 44 |
| cut_not_m35 | 7 |
| n | 2629 |
| gate_no_motion | 221 |
| gate_id_disagree | 39 |
| gate_gaia_orphan | 0 |
| gate_ruwe | 513 |
| used | 1856 |

Gaia-orphan target ids dropped: []

## Per-era fit

| era | span (jyear) | rows | orbits | stars | SSE epochs | fit rms x/y (mas) | CV x/y (mas) | chi2red x/y |
|---|---|---|---|---|---|---|---|---|
| 0 | 1993.0000-1995.9130 | 932 | 46 | 64 | 23 | 2.57/2.25 | 3.96/3.60 | 1.37/1.50 |
| 1 | 1995.9130-2001.0000 | 777 | 39 | 53 | 25 | 2.87/1.83 | 5.03/3.04 | 1.71/1.44 |

## Error floors (per proposal, within its era's joint model)

| proposal | sigma_sys x/y (mas) | sigma_star x/y (mas) |
|---|---|---|
| 4765 | 3.03/2.56 | 2.96/1.81 |
| 5118 | 2.51/3.04 | 2.41/3.54 |
| 5583 | 3.01/2.42 | 2.58/3.22 |
| 5553 | 3.02/2.82 | 1.49/2.80 |
| 5752 | 3.37/3.07 | 4.28/3.41 |
| 6138 | 2.53/1.74 | 2.59/2.55 |
| 6325 | 2.04/1.73 | 2.37/1.63 |
| 6174 | 3.56/2.15 | 2.54/1.42 |
| 6326 | 3.55/1.76 | 4.80/2.40 |
| 6920 | 2.97/1.87 | 3.87/2.75 |
| 7024 | 3.50/2.59 | 2.56/1.71 |
| 7677 | 2.95/2.00 | 3.72/2.58 |
| 7906 | 2.89/2.29 | 0.00/0.00 |
| 8528 | 2.40/2.80 | 2.56/2.07 |
| 8526 | 3.32/1.43 | 0.00/0.00 |

## Consuming this model

* select the OFAD era with `ofad_era_bounds_jyear`, then evaluate
  `coeffs[era]` on `fitdata.ofad_basis(x, y, rnorm)`;
* evaluate the star-selector offsets by **interpolating `sse_offsets_deg` in
  `sse_epoch_jyear` within the same era** (`sse_era_index`) and adding them to
  `geometry.params_for_epoch(3, t)`; never extrapolate a trend (the series is
  desorption-shaped, not linear) and never interpolate across an era boundary;
* de-aberrate the measured positions (`apply_dva=True`) before use;
* per-exposure error model: `sigma_sys_arcsec` of the nearest-in-time
  proposal, plus the star-level correlated term `sigma_star_arcsec` for
  multi-epoch use.


## Star-selector offset series (delta relative to the era parameter set)

The deltas are offsets from `geometry.params_for_epoch(3, t)` and are only
comparable *within* an era (each era's OFAD absorbs a different mean); the
consumer must interpolate inside an era, never across an era boundary.
rho_A is plate-degenerate at the constant level (median adjacent step
1.8e-4 deg), so only its epoch-to-epoch structure is meaningful.

| epoch (jyear TDB) | era | d_rho_A (deg) | d_kappa_A (deg) | abs rho_A | abs kappa_A |
|---|---|---|---|---|---|
| 1993.0277 | 0 | -0.007919 | -0.005735 | 6.860789 | -0.675838 |
| 1993.2593 | 0 | -0.007736 | -0.004469 | 6.860973 | -0.674573 |
| 1993.2955 | 0 | -0.007715 | -0.003502 | 6.860993 | -0.673606 |
| 1993.6519 | 0 | -0.007547 | -0.000701 | 6.861161 | -0.670805 |
| 1993.7318 | 0 | -0.007599 | -0.002633 | 6.861109 | -0.672736 |
| 1993.8091 | 0 | -0.007547 | -0.003060 | 6.861161 | -0.673164 |
| 1993.8791 | 0 | -0.007416 | -0.001511 | 6.861293 | -0.671614 |
| 1994.0721 | 0 | -0.006871 | -0.001961 | 6.861837 | -0.672065 |
| 1994.1514 | 0 | -0.006704 | +0.001224 | 6.862004 | -0.668880 |
| 1994.2302 | 0 | -0.006623 | +0.000839 | 6.862085 | -0.669265 |
| 1994.3177 | 0 | -0.006371 | +0.001865 | 6.862338 | -0.668238 |
| 1994.6573 | 0 | -0.006432 | +0.003621 | 6.862276 | -0.666482 |
| 1994.7411 | 0 | -0.006495 | +0.004981 | 6.862214 | -0.665123 |
| 1994.8180 | 0 | -0.006407 | +0.005377 | 6.862301 | -0.664727 |
| 1994.9032 | 0 | -0.006465 | +0.005963 | 6.862243 | -0.664141 |
| 1994.9806 | 0 | -0.006402 | +0.006446 | 6.862307 | -0.663657 |
| 1995.0856 | 0 | -0.006385 | +0.007998 | 6.862323 | -0.662105 |
| 1995.1682 | 0 | -0.006276 | +0.006448 | 6.862432 | -0.663656 |
| 1995.2544 | 0 | -0.006118 | +0.008683 | 6.862590 | -0.661421 |
| 1995.3267 | 0 | -0.006446 | +0.009900 | 6.862262 | -0.660204 |
| 1995.7442 | 0 | -0.006131 | +0.014730 | 6.862577 | -0.655373 |
| 1995.8210 | 0 | -0.006170 | +0.016189 | 6.862538 | -0.653915 |
| 1995.8860 | 0 | -0.006083 | +0.024193 | 6.862625 | -0.645911 |
| 1995.9156 | 1 | +0.000409 | +0.016682 | 6.869117 | -0.653422 |
| 1996.0770 | 1 | +0.000873 | +0.015805 | 6.869582 | -0.654299 |
| 1996.1365 | 1 | +0.000138 | +0.020272 | 6.868846 | -0.649832 |
| 1996.2049 | 1 | +0.000567 | +0.019831 | 6.869276 | -0.650273 |
| 1996.2484 | 1 | +0.000652 | +0.021584 | 6.869360 | -0.648520 |
| 1996.3170 | 1 | +0.000703 | +0.021983 | 6.869412 | -0.648120 |
| 1996.6504 | 1 | +0.000673 | +0.022107 | 6.869381 | -0.647997 |
| 1996.7386 | 1 | +0.000342 | +0.019176 | 6.869051 | -0.650928 |
| 1996.8034 | 1 | +0.000881 | +0.023314 | 6.869589 | -0.646789 |
| 1996.9100 | 1 | +0.000444 | +0.022505 | 6.869153 | -0.647599 |
| 1997.0843 | 1 | -0.000928 | -0.063633 | 6.901316 | -0.645041 |
| 1997.1904 | 1 | -0.000937 | -0.063667 | 6.901307 | -0.645076 |
| 1997.3050 | 1 | -0.001062 | -0.062237 | 6.901182 | -0.643646 |
| 1997.8049 | 1 | -0.000755 | -0.061925 | 6.901489 | -0.643333 |
| 1997.9144 | 1 | -0.000499 | -0.058515 | 6.901745 | -0.639924 |
| 1998.0208 | 1 | -0.000841 | -0.057333 | 6.901403 | -0.638742 |
| 1998.0916 | 1 | -0.000687 | -0.058859 | 6.901557 | -0.640268 |
| 1998.3016 | 1 | -0.000362 | -0.056297 | 6.901882 | -0.637706 |
| 1998.6567 | 1 | -0.000856 | -0.058834 | 6.901388 | -0.640243 |
| 1998.8181 | 1 | -0.001054 | -0.057494 | 6.901190 | -0.638903 |
| 1999.0269 | 1 | -0.000730 | -0.055775 | 6.901514 | -0.637183 |
| 1999.3309 | 1 | -0.000067 | -0.051732 | 6.902177 | -0.633141 |
| 1999.6482 | 1 | -0.000096 | -0.050540 | 6.902148 | -0.631949 |
| 1999.7517 | 1 | -0.000462 | -0.054011 | 6.901782 | -0.635420 |
| 2000.0280 | 1 | +0.000370 | -0.045797 | 6.902614 | -0.627206 |

### The provisional 1997.0 parameter-set switch

* absolute kappa_A across the switch: -0.64760 -> -0.64504 deg, step +0.00256 -- **continuous**, versus the +0.08869 deg constant jump it absorbs and a median within-era adjacent step of 0.00149 deg.  The fitted offsets swallow the switch essentially exactly, i.e. the physical kappa_A does *not* step at 1997.0.
* absolute rho_A steps +0.03216 deg there -- but rho_A is plate-degenerate (median within-era adjacent step 0.00017 deg, much smaller), so the fit has no leverage on its constant and the step is the parameter-set difference passing straight through, not a measurement.
* ranges vs McA02 (Figs 3-6): absolute kappa_A -0.67584..-0.62721 deg (McA02 -0.60..-0.68); absolute rho_A 6.90118..6.90261 deg after the switch (McA02 6.903-6.909), 6.86079..6.86959 before it (offset by the constant, per the degeneracy above).
* the series is **not linear** (the desorption-like shape McA02 reports), hence `sse_mode='interp'`.

