# How the parallax validation treats errors

`scripts/evaluate_validation.py` applies these rules. They were set on earlier reductions of the
same stars, before the Gaia DR4 comparison was run, and were not changed for it. None of them uses
a target's Gaia parallax.

## Final error for each star

1. **Family offsets.** HST's roll follows the season, so some stars are only ever seen at two
   rolls that line up with the two parallax phases. A detector-fixed offset between the rolls then
   looks like parallax. Where a star has exactly two roll families and at least 80 % of its
   parallax information depends on them agreeing, an offset term is added to the covariance. Its
   size comes from the star's own proper motion and residuals.
2. **χ² inflation.** The fitted error is multiplied by √max(1, χ²red).
3. **Cross-filter prior.** Stars observed through F5ND use a cross-filter prior recalibrated from
   the *other* F5ND stars, widened by the scatter between them.

Stars whose light centre is expected to move (helium cataclysmic variables, X Sgr, P3063) also get
the offset term of rule 1 where their own residuals call for it.

## Which stars count

A star enters the statistics if Gaia DR4 gives it a single-star solution with RUWE ≤ 1.4, except:

- **HD 84937** and **HP Lib**: the published reduction of the same raw data misses Gaia in the same
  direction, so the offset is not specific to this pipeline.
- Stars whose fitted error exceeds the parallax itself. This rule was added for DR4, which rejects
  more reference stars and leaves some fields with too few. No star triggers it at present: zeta Gem
  and W Sgr did until references in close pairs were rejected (`docs/calibration.md`).

**AM CVn** has too few reference stars without one that Gaia finds to be accelerating, so that star is
used with a wide position error (`docs/calibration.md`).

Stars that host known planets are not part of this validation.

## Consistency criteria

| | Criterion | Result |
|---|---|---|
| C1 | mean z within ±0.25 | **missed** (-0.28) |
| C2 | standard deviation of z within [0.67, 1.33] | met (0.95) |
| C3 | F5ND and F583W stars separately consistent with zero | met |
| C4 | 1σ, 2σ and 3σ coverage consistent with a normal distribution | met |
| C5 | no star rejected at a 5 % false-discovery rate | met |

Numbers for every star are in `summary.json`.
