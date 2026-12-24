# 08 — Open Questions and External Dependencies

**Purpose.** The honest list of what we do *not* yet know or have, so work can be planned
around it and no one mistakes a gap for settled ground. Update as items resolve; move
resolved items to the relevant spec doc with a citation.

---

## 1. Open research questions (require new work, not just lookup)

### Q1. Cross-filter (F5ND ↔ F583W) offset at other detector positions
The frozen model (spec/05 (f)) is linear in x and covers only 613–751″ in y. Coverage elsewhere in
the pickle, and for FGS3, does not exist.

### Q2. Lateral color model
Measured on one field and not significant on its own (spec/05 (e)). No published coefficients
exist to compare with.

### Q3. Breathing / intra-orbit thermal model
Up to ~20 mas, typically ~5 mas; the original approach relied on
re-measured stars within the visit sequence. Handbooks describe no explicit model — only
scattered mentions (DHB terminator-crossing jitter p.106; gaussfit "breathing" scale
constraint in DHB Ch.4). Question: what parametric/stochastic form (per-visit scale +
low-order time terms? orbital-phase regressors?) is identifiable from the actual re-visit
cadences in our datasets, and what does it do to the error budget when marginalized?

### Q4. Full 3D attitude chain vs 2D plate model
A promising direction: replace per-visit affine plates with FGS→HST
alignment + quaternion attitude + gnomonic projection, absorbing per-epoch shear physically.
Estimated payoff ~7 → 2–3 mas. Design question for pickle-fgs's forward model from day one.

### Q5. Uncertainty validation methodology
How exactly to demonstrate honest errors (χ² coverage on held-out Gaia stars, repeat-visit
scatter, realized-vs-reported parallax error)? Spec in `06_uncertainties_and_error_budget.md`
R5; needs concrete acceptance thresholds per validation stage.

### Q6. Encoder LSB error tables for FGS1/FGS2
calfgsA carries a 128-entry per-LSB correction table **for FGS3 only**
(`ss_to_xy_for.f:101-137`); FGS1/FGS2 get none. Raw effect ~1 mas, residual 0.1 mas (IHB
p.89). If FGS1r tables do not exist: is the effect absorbable by the Gaia refit,
or fittable from dense-field data?

**Measured constraint (proposal 8469 FGS1r):** binning the plate+OFAD fit and
leave-one-star-out CV residuals by `SS_A mod 128` and `SS_B mod 128` (float counts recovered
via `geometry.xy_to_ss`) shows **no significant structure**: binned means ≤ ~1 mas with
χ²/bin ≈ 0.9–1.3 on x (y vs SS_B reaches 2.7 on fit residuals but only marginal on CV).
Any FGS1r per-LSB error is ≲ 0.5–1 mas in whole-exposure medians of this dataset —
consistent with the IHB fine-bit scale, and *not* the source of the x-axis excess.
A per-sample (not per-median) stack over many exposures is the
sharper test if this resurfaces near the 1–2 mas budget.

### Q7. ρ_A units / value ambiguity across sources — **Resolved**
McA02 Figs. 3–6 plot the star-selector-A deviation angle **in degrees** — the same parameter as
`theta_A_dev` in `ss_to_xy_for.f` / `geometry.StarSelectorParams` — and κ_A is `theta_A_offset`
(degrees): the PMDB constants sit numerically inside/adjacent to the figure ranges for both FGS 3
and FGS 1r. The commonly quoted ρ ≈ 426″ is the *derived object-space arm radius* ρ_A·3600/M
(≈ 427–433″ ≈ 7.1–7.2′ from PMDB values), which also matches the DHB nominal 7.1′ — no 3%
anomaly remains. Evidence and sensitivity scales in `03_ofad_and_instrument_model.md` §4.1.
Still relevant: calfgsA divides encoder counts by 2²¹−1 while
some earlier attempts used 2²¹ (~0.5 ppm; absorbed by ρ refit but the convention must be pinned in code),
and the active PMDB set lists FGS1 and FGS3 magnifications as the same number at different
precision (57.399025811 vs 57.39902581) — treat all PMDB constants as initial guesses, not truth
(`02_star_selector_geometry.md`).

## 2. Known-missing numerical inputs (lookup/request, not research)

| Item | Status | Mitigation |
|---|---|---|
| OFAD polynomial coefficients (a_ij, b_ij) per epoch | STScI reference files, not public | **Moot if the Gaia refit succeeds** (we fit our own); wanted for cross-validation of the original pipeline. |
| LTSTAB ρ_A/κ_A time-series tables | Same | Same; McArthur Table 1 lists the 124 orbits but not values. |
| `grand.slew` alignment-point file | Referenced by `read_pcs_alignment_pt.f:39`, absent from `ref/` | Only the DVA fallback path when `FGSOFFV2/V3` missing from header (post-2001 headers have it). |
| `k1s_fgs2.post_sm` | **Empty file (0 bytes)** in `ref/` | Only matters if FGS2 is the astrometer in some dataset. |
| Example calfgsA `.tab` output | Not in hand | Generate our own oracle (§4). |
| calfgsB package | Not in hand | Not on critical path (we refit); valuable for cross-validation of OFAD/dejitter/breathing. |
| Leap-second handling | calfgsA stubs TAI=UTC (`transform_time.c:29-48`) | Do it correctly (erfa/astropy); ~tens of seconds, negligible for DVA but formally wrong — do not copy. |

## 3. Literature to fetch (ADS)

- **Jefferys, W. et al. 1994** — the complete OFAD calibration description McArthur (2002)
  defers to; likely resolves ρ_A offset-from-nominal conventions.
- **Bradley, A. et al. 1991, PASP 103, 317** — star-selector geometry / instrument
  astrometric performance.
- Benedict/McArthur published parallax papers (e.g., δ Cep, ζ Gem series) — validation
  values + insight into their program-level error treatment.
- **Dente & Abramowicz-Reed 1984 (Perkin-Elmer ST-SE-3336)** — original transform +
  polynomial derivation. Internal report, likely unobtainable; **superseded in practice by
  having `ss_to_xy_for.f`** (the equations as flown).

## 4. calfgsA as a regression reference

`tests/data/ss_to_xy_reference.npz` and `velab_reference.npz` hold outputs of the original
star-selector transform and aberration code, so those layers are tested against it from a clean
checkout. The original source is not distributed here; `scripts/make_ss_to_xy_reference.py` and
`scripts/make_velab_reference.py` rebuild the files for anyone who has it.

## 5. Data / infrastructure notes

- Audit provenance (proposal IDs, filters, astrometer unit) per target before trusting older
  science-target sets, which predate proposal-level curation.
- The date at which the FGS3 star-selector constants changed (taken as 1997.0, spec/02) and a
  measured per-PMT deadtime for FGS3 are unknown.
