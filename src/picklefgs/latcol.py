"""Lateral-color calibration model (spec/05 (e)).

Refractive elements in the FGS train (corrector group, polarizing beam
splitter, filter, Koesters prisms) impose a color-dependent wavefront tilt,
i.e. a detector-frame position displacement proportional to the star's color
(DHB SS5.2.5 p.110: ~1 mas per Delta(B-V) = 1, "size and sign ... not well
understood"; IHB Table 5.1).  The historical reductions corrected it at the
gaussfit level from the target's B-V with unpublished coefficients; here the
term is *measured* on the purpose-built LATCOL calibration field (proposals
8834/8898/9603/10011/10387/10757: 12 Gaia stars spanning BP-RP 0.21-2.24,
two ~170-deg-apart roll families per epoch, 6 annual epochs 2001.0-2006.0)
as a global ideal-frame displacement pair in the joint plate + per-star
sky-offset solve (science.reduce_field(color=...); the roll flip separates
the detector-frame color term from sky-anchored per-star catalog error).

Convention: measured = true + L * (c - pivot), L = (Lx, Ly) [mas per mag of
Gaia BP-RP], displacement in the ideal/detector frame (the lock-offset sign
convention of science.StarOffsets).  The frozen product carries the full
coefficient covariance; consumers propagate it either as the ``color_prior``
of a science reduction (reference side) or through :meth:`LatColModel.at`
(target side, folded into the F5ND wedge prior with which a constant
target-side displacement is 100% degenerate).

Filter scope: the coefficients are measured on F583W references.  For F5ND
targets the differential (F5ND - F583W) chromatic term rides separately --
bounded by the color regression of the differential-pair wedge samples
-- and is priced through ``sigma_f5nd_mas_per_mag`` in :meth:`at`.

Units: colors mag (Gaia BP-RP); displacements/coefficients mas, mas/mag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


#: extra slope error after the 2009 realignment [mas/mag], per axis.  Two orbits of 2009.97
#: give -0.1 +/- 0.5 in x, where the slope was 1.05 +/- 0.67: it may have vanished.
LATE_SLOPE_SD_MAS_PER_MAG = 1.05


@dataclass
class LatColModel:
    """Frozen FGS1r lateral-color term, linear in Gaia BP-RP.

    ``coef_mas_per_mag`` is the fitted (Lx, Ly) with full covariance
    ``cov`` from the joint calibration solve; ``pivot_mag`` the color the
    calibration is anchored at (displacement := 0 there -- any constant is
    degenerate with the plates/wedge and carries no meaning).
    ``sigma_f5nd_mas_per_mag`` prices the *additional* F5ND-vs-F583W
    chromatic slope for F5ND consumers (the differential bound; 0 for
    F583W rows).
    """

    coef_mas_per_mag: np.ndarray  # (2,) = (Lx, Ly)
    cov: np.ndarray  # (2, 2) [mas^2/mag^2]
    pivot_mag: float  # BP-RP the term vanishes at
    color: str = "bp_rp"
    sigma_f5nd_mas_per_mag: float = 0.0
    n_rows: int = 0
    span_jyear: tuple = (np.nan, np.nan)
    provenance: dict = field(repr=False, default_factory=dict)

    def at(self, color_mag: float, f5nd: bool = False):
        """Displacement prior at a star's color: (mean_mas[2], sigma_mas[2]).

        mean = L (c - pivot); sigma propagates the coefficient covariance,
        plus ``sigma_f5nd_mas_per_mag * |c - pivot|`` per axis in quadrature
        when ``f5nd`` (the unmeasured differential-filter slope).
        """
        dc = float(color_mag) - self.pivot_mag
        mean = self.coef_mas_per_mag * dc
        sig = np.sqrt(np.diag(self.cov)) * abs(dc)
        if f5nd:
            sig = np.hypot(sig, self.sigma_f5nd_mas_per_mag * abs(dc))
        return mean, sig

    def color_prior(self):
        """(mean_mas[2], sigma_mas[2]) coefficient prior for reduce_field(color=...)."""
        return self.coef_mas_per_mag.copy(), np.sqrt(np.diag(self.cov))

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            coef_mas_per_mag=self.coef_mas_per_mag,
            cov=self.cov,
            pivot_mag=self.pivot_mag,
            color=np.array(self.color),
            sigma_f5nd_mas_per_mag=self.sigma_f5nd_mas_per_mag,
            n_rows=self.n_rows,
            span_jyear=np.asarray(self.span_jyear),
            **{f"prov_{k}": np.asarray(v) for k, v in self.provenance.items()},
        )

    @classmethod
    def load(cls, path: str | Path) -> "LatColModel":
        with np.load(path) as f:
            prov = {k[5:]: f[k] for k in f.files if k.startswith("prov_")}
            return cls(
                coef_mas_per_mag=f["coef_mas_per_mag"],
                cov=f["cov"],
                pivot_mag=float(f["pivot_mag"]),
                color=str(f["color"]),
                sigma_f5nd_mas_per_mag=float(f["sigma_f5nd_mas_per_mag"]),
                n_rows=int(f["n_rows"]),
                span_jyear=tuple(float(v) for v in f["span_jyear"]),
                provenance=prov,
            )
