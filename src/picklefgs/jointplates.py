"""Joint plate solve for sparse reference fields, with a reference mis-lock search.

The production plate (:func:`picklefgs.science._fit_plates_with_offsets`) gives
every orbit its own free affine + linear drift, solved from the references
alone.  With ~5 references and ~7 reference exposures that is 4 parameters per
axis from 7 rows, and a mis-locked reference can disappear into the plate: the
reference residuals look normal and the *target* appears displaced.  Orbits that
look like wrong locks of the target are often reference mis-locks of this kind.

Five changes to the model:

1. **The target constrains the drift.**  Target exposures enter the solve with
   one free position per orbit, so they carry no information about where the
   target is, only about how the field moved during the orbit.
2. **The linear part of the plate is shared.**  Each roll family has a free mean
   linear part; per-orbit scale and shear deviate from it under Gaussian priors
   whose widths are fitted.  Rotation stays free per orbit (guide-star roll
   errors are real).
3. **Reference errors anchored to the detector.**  Per-(star, roll family)
   offsets, prior width fitted, price residual field distortion at the detector
   spot each star visits (52 orbits of one field: ln L +42, against +7 for sky-anchored offsets).
4. **Visit-level star offsets.**  Every star, the target included, is displaced
   by a random amount common to its exposures within one orbit.  Repeated
   exposures of the same reference measure the width; the target inherits it, so
   more exposures per orbit do not shrink its error below this floor.
5. **Season-level errors.**  The plate's linear terms, and every star's place on the
   detector, are displaced by amounts common to the orbits of one season (the visits at
   one roll angle within a few weeks).  Without them the errors of a season's orbits
   average down as if they were independent, and the difference between two seasons,
   which is where an orbit shows, looks 2x better than it is (spec/06 §5).

Everything is linear-Gaussian given the noise widths, which are set by marginal
likelihood.  Mis-locks are found by enumerating exposure subsets orbit by orbit,
each removed exposure paying a prior cost; an orbit whose *references* reject the
shared linear part is excluded (:attr:`JointPlates.plate_lnbf`).  Neither step
sees the target's position.

Units: mas for data, 100 arcsec for the linear terms, 10 min for drift.  Frames
and signs follow :mod:`picklefgs.science` (ideal frame, natural places).
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2 as chi2_distribution

MAS = 1.0 / 1000.0  # arcsec per mas
_U = 100.0  # arcsec per unit of the linear terms
_TS = 10.0  # minutes per unit of drift
_NLOC = 12  # cx cy | dx dy | rot scale plus cross | Tx Ty | qx qy ; then 2 per star slot
_FREE = 1e5  # conditioning width of the unconstrained parameters
#: star-level widths above this [mas] mean that a star does not repeat: fields without
#: such a star give 0.2-3.  Which width takes it depends on the pattern of the hops.
PLAUSIBLE_MAS = 10.0
#: a target gets scatter of its own only if chance would make its epochs scatter as much with less
#: probability.  Nine of 88 series have p < 0.02, and the next has 0.08.
JITTER_P = 0.05
MIN_JITTER_DOF = 4  #: with fewer degrees of freedom a series can hardly show it
#: hyperparameters and their starting values
HYPER = {"ref_x": 3.0, "ref_y": 3.0, "tgt_x": 1.7, "tgt_y": 1.7,  # exposure noise [mas]
         "scale": 3.0, "plus": 3.0, "cross": 2.0,  # orbit-to-orbit linear terms [mas/100"]
         "curve": 0.5,  # quadratic drift [mas/(10 min)^2]
         "static": 1.0,  # per-(star, roll family) offset [mas]
         "visit_x": 1.0, "visit_y": 1.0}  # per-(star, orbit) offset [mas], target included
#: widths of the season-level errors and their starting values; solved only if NoiseWidths has them
SEASON_HYPER = {"season": 0.7,  # per-(star, season) offset [mas], target included
                "season_shape": 0.3}  # scale, plus and cross terms common to a season [mas/100"]


def roll_families(roll_deg: np.ndarray, gap_deg: float = 3.0) -> np.ndarray:
    """Integer roll-family label per entry: sorted rolls split at gaps > ``gap_deg``.

    Gap clustering instead of fixed bins, so a family cannot straddle a bin edge
    (as visits at 276-277 deg do with 8-degree bins).  0/360 wraps."""
    r = np.mod(np.asarray(roll_deg, float), 360.0)
    order = np.argsort(r, kind="stable")
    lab = np.empty(r.size, int)
    lab[order] = np.concatenate([[0], np.cumsum(np.diff(r[order]) > gap_deg)])
    if lab.max() > 0 and r[order[0]] + 360.0 - r[order[-1]] <= gap_deg:
        lab[lab == lab.max()] = 0
    return lab


def field_families(field, gap_deg: float = 3.0) -> np.ndarray:
    """Roll-family label of every row.  Orbits on two sides of a realignment (an era
    boundary of the frozen model) are never one family: the linear terms and the residual
    distortion that a family shares do not survive it."""
    lab = roll_families(field.roll_v3, gap_deg)
    bounds = getattr(field.model, "ofad_era_bounds_jyear", None)
    if bounds is None:
        return lab
    era = np.searchsorted(bounds[1:-1], _jyear(field.ds.time_mjd_utc), side="right")
    return np.unique(era * (lab.max() + 1) + lab, return_inverse=True)[1]


def _jyear(mjd):
    return 2000.0 + (np.asarray(mjd, float) - 51544.5) / 365.25


@dataclass(frozen=True)
class PlateShape:
    """Scale, plus and cross terms known from elsewhere [mas/100"]: linear in time."""

    value: np.ndarray  # (3,) at ``epoch_jyear``
    sd: np.ndarray  # (3,) prior width of each roll family's mean
    rate_per_yr: np.ndarray | None = None  # (3,)
    epoch_jyear: float = 2004.0
    orbit_sd: np.ndarray | None = None  # (3,) orbit-to-orbit width; None: fitted
    until_jyear: float = np.inf  #: the instrument was realigned then ...
    later: PlateShape | None = None  #: ... and these are the terms since

    @classmethod
    def load(cls, path) -> PlateShape:
        """From ``products/fgs1r_plate_shape.json`` (scripts/plate_shape.py).  The
        terms are a gauge of the frozen model: never use them with another model."""
        with open(path) as fh:
            d = json.load(fh)
        shape = None
        for e in reversed(d["eras"]):
            shape = cls(np.array(e["value"]), np.array(e["sd"]), np.array(e["rate_per_yr"]), e["epoch_jyear"],
                        until_jyear=e["until_jyear"] or np.inf, later=shape)
        return shape

    def at(self, jyear) -> np.ndarray:
        t = np.atleast_1d(np.asarray(jyear, float))
        rate = np.zeros(3) if self.rate_per_yr is None else np.asarray(self.rate_per_yr, float)
        out, new = np.asarray(self.value, float) + (t[:, None] - self.epoch_jyear) * rate, t >= self.until_jyear
        if new.any():
            out[new] = self.later.at(t[new])
        return out

    def sd_at(self, jyear) -> np.ndarray:
        t = np.atleast_1d(np.asarray(jyear, float))
        out, new = np.tile(np.asarray(self.sd, float), (t.size, 1)), t >= self.until_jyear
        if new.any():
            out[new] = self.later.sd_at(t[new])
        return out


@dataclass(frozen=True)
class NoiseWidths:
    """What is known beforehand about the noise widths, from all fields together (scripts/noise_widths.py).

    Log-normal distribution over fields of each width in :data:`HYPER` and :data:`SEASON_HYPER`.  A single
    field measures most of them poorly.  Left to itself it settles on a value that is too large as often as
    too small, and that error goes straight into the stated errors of its target."""

    ln_mean: dict  # {name: mean of ln(width)}; names left out have a weak prior around 2
    ln_sd: dict  # {name: scatter of ln(width) from field to field}
    catalogue_mas: float = 2.0  #: prior sd of a reference star's offset from its Gaia place, per axis
    until_jyear: float | None = None  #: the instrument was realigned then ...
    before: NoiseWidths | None = None  #: ... and a field observed on one side only has its own
    after: NoiseWidths | None = None

    @classmethod
    def load(cls, path) -> NoiseWidths:
        """From ``products/fgs1r_noise_widths.json``."""
        with open(path) as fh:
            d = json.load(fh)

        def one(w, **kw):
            return cls({k: float(v["ln_mean"]) for k, v in w.items()}, {k: float(v["ln_sd"]) for k, v in w.items()},
                       float(d["catalogue_mas"]), **kw)
        if "by_era" not in d:
            return one(d["widths"])
        return one(d["widths"], until_jyear=float(d["until_jyear"]), before=one(d["by_era"]["before 2009"]["widths"]),
                   after=one(d["by_era"]["after 2009"]["widths"]))

    def during(self, jyear) -> NoiseWidths:
        """Those of a field observed at these times."""
        if self.until_jyear is None:
            return self
        late = np.asarray(jyear, float) >= self.until_jyear
        return self if late.any() and not late.all() else self.after if late.all() else self.before

    @property
    def seasons(self) -> bool:
        """Whether the season-level errors are part of the model."""
        return "season" in self.ln_mean

    def without_seasons(self) -> NoiseWidths:
        a, b = ({k: v for k, v in d.items() if k not in SEASON_HYPER} for d in (self.ln_mean, self.ln_sd))
        return dataclasses.replace(self, ln_mean=a, ln_sd=b, before=self.before and self.before.without_seasons(),
                                   after=self.after and self.after.without_seasons())


@dataclass
class JointPlates:
    """Result of :func:`solve_joint_plates` (module docstring).

    Normal-point arrays run over ``orbit_index`` (values of ``ds.orbit``) and
    exclude rejected orbits.  ``cov`` = ``design @ offset_cov @ design.T`` + the
    part independent of the sky-frame star offsets, exactly."""

    orbit_index: np.ndarray  # (m,) ds.orbit of each normal point
    xi: np.ndarray  # (m, 2) ideal-frame natural place [arcsec]
    cov: np.ndarray  # (2m, 2m) [arcsec^2], xi.ravel() order, SSE part included
    cov_sse: np.ndarray | None  # (2m, 2m) [arcsec^2]
    design: np.ndarray  # (2m, 2 n_star) regression of the target on the star offsets
    offset_source_id: np.ndarray  # (n_star,)
    offset_mas: np.ndarray  # (n_star, 2) posterior mean
    offset_cov: np.ndarray  # (2 n_star, 2 n_star) [arcsec^2]
    hyper: dict  # fitted noise widths (HYPER keys)
    bad_rows: np.ndarray  # dataset rows removed as mis-locked
    bad_offset_mas: np.ndarray  # (n_bad, 2) measured - true position, ideal frame
    subset_prob: dict  # orbit_id -> probability of the adopted subset
    plate_lnbf: dict  # orbit_id -> ln Bayes factor, own linear part vs shared
    rejected_orbits: list  # orbit ids excluded by ``plate_lnbf``
    target_jitter_mas: float  # per-orbit target scatter added by with_target_jitter
    family: np.ndarray  # (n_row,) roll family per dataset row
    ln_like: float
    star_motion_mas_yr: np.ndarray | None  # (n_star, 2) sky motion relative to Gaia, if solved
    star_motion_sigma: np.ndarray | None
    res_mas: np.ndarray  # (n_row, 2) exposure residuals (NaN outside the solve)


#: where wrong locks put a star [mas]: (x, y), their scatter, and the share of each.  FGS1r
#: approaches from one side and can only stop on the fringe before the right one: of 128 wrong
#: locks along one axis, 121 were at +70 in y, six at +64 in x, one on the other side.
FRINGES = (((0.0, 70.0), (6.0, 10.0), 0.45), ((64.0, 0.0), (14.0, 6.0), 0.05))


def _fringe_gain(d_mas: np.ndarray, box_mas: float) -> np.ndarray:
    """ln of the displacement's probability density over that of a uniform box; (..., 2) -> (...)."""
    p = 1.0 - sum(f[2] for f in FRINGES)
    for (cx, cy), (sx, sy), share in FRINGES:
        z = ((d_mas[..., 0] - cx) / sx) ** 2 + ((d_mas[..., 1] - cy) / sy) ** 2
        p = p + share * (2.0 * box_mas) ** 2 / (2.0 * np.pi * sx * sy) * np.exp(-0.5 * np.minimum(z, 1400.0))
    return np.log(p)


class _System:
    """Linear system of the solve: per-orbit blocks bordered by global columns."""

    def __init__(self, field, family_gap_deg: float, motion_sd: float | None = None,
                 plate_shape=None, star_terms=None, widths: NoiseWidths | None = None):
        from . import science as sc
        from .fitdata import ss_jacobian

        ds = field.ds
        ref = ds.use & (field.role == "ref")
        tgt = field.role == "target"
        rows = np.flatnonzero(ref | tgt)
        self.orbits = np.array([o for o in np.unique(ds.orbit[rows]) if ref[ds.orbit == o].sum() >= 3
                                and np.unique(ds.source_id[ref & (ds.orbit == o)]).size >= 2])
        rows = rows[np.isin(ds.orbit[rows], self.orbits)]
        self.rows, self.n = rows, rows.size
        self.o = np.searchsorted(self.orbits, ds.orbit[rows])
        self.no = self.orbits.size
        self.is_t = tgt[rows]
        self.has_target = np.bincount(self.o, self.is_t, self.no) > 0
        self.sid = np.unique(ds.source_id[rows[~self.is_t]])
        self.star = np.where(self.is_t, 0, np.searchsorted(self.sid, ds.source_id[rows]))
        self.fam_row = field_families(field, family_gap_deg)
        fam = np.array([self.fam_row[rows[self.o == k][0]] for k in range(self.no)])
        used = np.unique(fam)
        self.fam = np.searchsorted(used, fam)
        self.nf, self.ns = used.size, self.sid.size

        z = np.stack([ds.xi[rows], ds.eta[rows]], 1) / MAS
        mask_t = np.zeros(len(ds), bool)
        mask_t[rows[self.is_t]] = True
        z[self.is_t] = -sc.frozen_field_terms(ds, field.model, mask_t) / MAS
        xy = np.stack([ds.x[rows], ds.y[rows]], 1)
        cen = np.array([xy[(self.o == k) & ~self.is_t].mean(0) for k in range(self.no)])
        self.u = (xy - cen[self.o]) / _U
        t0 = np.array([ds.time_mjd_utc[rows[(self.o == k) & ~self.is_t]].mean() for k in range(self.no)])
        self.t = (ds.time_mjd_utc[rows] - t0[self.o]) * 1440.0 / _TS
        t2 = self.t**2 - np.array([(self.t[self.o == k] ** 2).mean() for k in range(self.no)])[self.o]

        # numerical origin only (the solution does not depend on it): identity
        # plate + the orbit's median reference offset, target where that puts it
        ident = self.u * _U / MAS
        self.origin = np.zeros((self.no, 2))
        for k in range(self.no):
            r, tt = (self.o == k) & ~self.is_t, (self.o == k) & self.is_t
            c = np.median(z[r] - ident[r], axis=0)
            z[r] -= ident[r] + c
            if tt.any():
                self.origin[k] = (ident[tt] + c - z[tt]).mean(0)
                z[tt] += self.origin[k] - ident[tt] - c

        # padded (orbit, 2*slot + axis) layout
        self.pos = np.empty(self.n, int)
        for k in range(self.no):
            i = np.flatnonzero(self.o == k)
            self.pos[i] = np.arange(i.size)
        self.nr = int(self.pos.max()) + 1
        # global columns: star offsets, family shape, (star, family) offsets | season shape,
        # (star, season) offsets | star motions
        t_orb = np.array([ds.time_mjd_utc[rows[self.o == k]].mean() for k in range(self.no)])
        self.season = seasons(_jyear(t_orb), self.fam)
        self.prior_widths = widths if widths is None else widths.during(_jyear(t_orb))
        self.with_seasons = widths is not None and widths.seasons
        self.n_static = 2 * self.ns + 3 * self.nf + 2 * self.ns * self.nf
        self.n_shape = self.n_star_season = 0
        if self.with_seasons:
            here = np.unique(np.stack([self.star, self.season[self.o]], 1)[~self.is_t], axis=0)  # the pairs observed
            self.n_shape, self.n_star_season = 3 * (int(self.season.max()) + 1), 2 * len(here)
        self.motion_sd = motion_sd  # [mas/yr] per-star motion columns, last 2*ns
        self.nm = 2 * self.ns if motion_sd is not None else 0
        self.ng = self.n_static + self.n_shape + self.n_star_season + self.nm
        self.nl = _NLOC + 2 * (self.ns + 1)  # star slots 0..ns-1, target = ns
        al = np.zeros((self.n, 2, self.nl))
        ag = np.zeros((self.n, 2, self.ng))
        r = np.arange(self.n)
        ux, uy = self.u.T
        lin_cols = ((-uy, ux), (ux, uy), (ux, -uy), (uy, ux))  # rot, scale, plus, cross
        for a in (0, 1):
            al[r, a, a] = 1.0
            al[r, a, 2 + a] = self.t
            al[r, a, 10 + a] = t2
            for j, cols in enumerate(lin_cols):
                al[r, a, 4 + j] = cols[a]
                if j:  # rotation is free per orbit, so it needs no family mean
                    ag[r, a, 2 * self.ns + 3 * self.fam[self.o] + j - 1] = cols[a]
                    if self.n_shape:
                        ag[r, a, self.n_static + 3 * self.season[self.o] + j - 1] = cols[a]
            al[r[self.is_t], a, 8 + a] = -1.0
            al[r, a, _NLOC + 2 * np.where(self.is_t, self.ns, self.star) + a] = -1.0
        mask_r = np.zeros(len(ds), bool)
        mask_r[rows[~self.is_t]] = True
        jac = sc._sky_offset_jacobian(ds, mask_r, field.ra_v1, field.dec_v1, field.roll_v3)
        q = r[~self.is_t]  # rows are ascending, so jac is aligned with q
        s0 = 2 * self.ns + 3 * self.nf + 2 * (self.nf * self.star[q] + self.fam[self.o[q]])
        for a in (0, 1):
            for b in (0, 1):
                ag[q, a, 2 * self.star[q] + b] = -jac[:, a, b]
            ag[q, a, s0 + a] = -1.0
        if self.n_star_season:
            pair = {(int(k), int(v)): i for i, (k, v) in enumerate(here)}
            s1 = self.n_static + self.n_shape + 2 * np.array([pair[k, v] for k, v in zip(self.star[q], self.season[self.o[q]])])
            for a in (0, 1):
                ag[q, a, s1 + a] = -1.0
        if self.nm:
            yr = ds.time_mjd_utc[rows] / 365.25
            dt = (yr - yr[q].mean())[q, None]
            for a in (0, 1):
                ag[q, a, self.ng - self.nm:] = ag[q, a, : 2 * self.ns] * dt
        # response of the data to per-orbit star-selector errors [mas/deg]
        both = mask_r | mask_t
        self.sse_rows = -ss_jacobian(ds, both) / MAS  # refs and targets both carry -terms
        self.al = self._pad(al)
        self.ag = self._pad(ag)
        self.y = self._pad(z)
        # colour and brightness: measured = true + coef @ values for every star, so the data
        # (true - measured) are raised by it.  ``term_rows``: response to each coefficient,
        # x terms first.
        self.term_rows = None
        if star_terms is not None:
            v = star_terms.values(*field.photometry[rows].T)
            self.term_rows = np.zeros((self.n, 2, 2 * v.shape[1]))
            self.term_rows[:, 0, : v.shape[1]] = self.term_rows[:, 1, v.shape[1]:] = v
            self.y = self.y + self._pad(self.term_rows @ np.ravel(star_terms.coef))
        # known plate shape: the linear terms are solved relative to it
        self.shape = plate_shape
        if plate_shape is not None:
            jyear = _jyear([ds.time_mjd_utc[rows[self.o == k]].mean() for k in range(self.no)])
            mean = plate_shape.at(jyear)
            self.shape_sd = plate_shape.sd_at([jyear[self.fam == k][0] for k in range(self.nf)]).ravel()
            b = slice(2 * self.ns, 2 * self.ns + 3 * self.nf)
            # an orbit only has its own family's columns, so tiling is harmless
            self.y = self.y - np.einsum("oij,oj->oi", self.ag[:, :, b], np.tile(mean, self.nf))

    def star_priors(self, default_mas: float, stars=None) -> np.ndarray:
        """(2 ns,) prior sd of the star offsets.  A prior *mean* moves the data
        origin instead, and is kept in ``self.offset_mean``: call once."""
        sd = np.full((self.ns, 2), float(default_mas))
        self.offset_mean = np.zeros((self.ns, 2))
        for source_id, v in (stars or {}).items():
            k = np.flatnonzero(self.sid == int(source_id))
            if not k.size:
                raise ValueError(f"star_priors: {source_id} is not a reference star of this field")
            v = np.atleast_1d(np.asarray(v, float))
            if v.size not in (1, 4):
                raise ValueError("star_priors values: sd, or (mean RA, mean Dec, sd RA, sd Dec) [mas]")
            sd[k[0]] = v if v.size == 1 else v[2:]
            if v.size == 4:
                self.offset_mean[k[0]] = v[:2]
        self.y = self.y - self.ag[:, :, : 2 * self.ns] @ self.offset_mean.ravel()
        return sd.ravel()

    def _pad(self, v):
        out = np.zeros((self.no, 2 * self.nr) + v.shape[2:])
        for a in (0, 1):
            out[self.o, 2 * self.pos + a] = v[:, a]
        return out

    def _unpad(self, v):
        return np.stack([v[self.o, 2 * self.pos], v[self.o, 2 * self.pos + 1]], 1)

    def widths(self, h, star_prior):
        """(row sigma [mas], local prior precision, global prior sd)."""
        sig = np.where(self.is_t[:, None], [h["tgt_x"], h["tgt_y"]], [h["ref_x"], h["ref_y"]])
        loc = np.full((self.no, self.nl), 1.0 / _FREE**2)
        loc[:, 2:4] = 1e-6
        orbit_sd = np.array([h["scale"], h["plus"], h["cross"]])
        if self.shape is not None and self.shape.orbit_sd is not None:
            orbit_sd = np.asarray(self.shape.orbit_sd, float)
        loc[:, 5:8] = 1.0 / orbit_sd**2
        loc[:, 10:12] = 1.0 / h["curve"] ** 2
        loc[:, 12::2] = 1.0 / h["visit_x"] ** 2
        loc[:, 13::2] = 1.0 / h["visit_y"] ** 2
        g = np.full(self.ng, _FREE)
        g[: 2 * self.ns] = star_prior
        if self.shape is not None:
            g[2 * self.ns: 2 * self.ns + 3 * self.nf] = self.shape_sd
        g[2 * self.ns + 3 * self.nf: self.n_static] = h["static"]
        if self.n_shape:
            g[self.n_static: self.n_static + self.n_shape] = h["season_shape"]
            g[self.n_static + self.n_shape: self.ng - self.nm] = h["season"]
        if self.nm:
            g[self.ng - self.nm:] = self.motion_sd
        return sig, loc, g

    def factor(self, sig, loc, gsd, good):
        w = self._pad(good[:, None] / sig**2)
        wl = self.al * w[..., None]
        wlt = wl.transpose(0, 2, 1)
        li = np.linalg.inv(wlt @ self.al + loc[:, :, None] * np.eye(self.nl))
        lg = wlt @ self.ag
        k = li @ lg
        wag = (np.sqrt(w)[..., None] * self.ag).reshape(-1, self.ng)
        s = wag.T @ wag + np.diag(1.0 / gsd**2) - lg.reshape(-1, self.ng).T @ k.reshape(-1, self.ng)
        return w, wl, li, k, 0.5 * (s + s.T)

    def loglike(self, h, star_prior, good, loc_override=None, g_override=None):
        sig, loc, gsd = self.widths(h, star_prior)
        if g_override is not None:
            gsd = g_override(gsd)
        if loc_override is not None:
            loc = loc_override(loc)
        w, wl, li, k, s = self.factor(sig, loc, gsd, good)
        ml, mg = self._means(self.y, w, wl, li, k, np.linalg.inv(s))
        res = self.y - np.einsum("oij,oj->oi", self.al, ml) - self.ag @ mg
        ok = w > 0
        return -0.5 * (
            -np.log(w[ok]).sum() - np.linalg.slogdet(li)[1].sum() + np.linalg.slogdet(s)[1]
            + 2 * np.log(gsd).sum() - np.log(loc).sum() + ok.sum() * np.log(2 * np.pi)
            + (w * res**2).sum() + (ml**2 * loc).sum() + ((mg / gsd) ** 2).sum())

    def _means(self, y, w, wl, li, k, si):
        bl = np.einsum("oij,oi->oj", wl, y)
        bg = np.einsum("oij,oi->j", self.ag, w * y) - np.einsum("oji,oj->i", k, bl)
        mg = si @ bg
        return np.einsum("ojk,ok->oj", li, bl) - k @ mg, mg

    def solve(self, h, star_prior, good):
        w, wl, li, k, s = self.factor(*self.widths(h, star_prior), good)
        si = np.linalg.inv(s)
        ml, mg = self._means(self.y, w, wl, li, k, si)
        res = self._unpad(self.y - np.einsum("oij,oj->oi", self.al, ml) - self.ag @ mg)
        kt = k[:, 8:10].reshape(2 * self.no, self.ng)
        ct = kt @ si @ kt.T
        for j in range(self.no):
            ct[2 * j:2 * j + 2, 2 * j:2 * j + 2] += li[j, 8:10, 8:10]
        dt = None
        if self.term_rows is not None:
            dt = np.stack([self._means(self._pad(v), w, wl, li, k, si)[0][:, 8:10].ravel()
                           for v in np.moveaxis(self.term_rows, 2, 0)], 1)
        # response of every target position to a star-selector error in each orbit
        d = np.zeros((2 * self.no, 2 * self.no))
        for a in (0, 1):
            for j in range(self.no):
                dz = np.where((self.o == j)[:, None], self.sse_rows[:, :, a], 0.0)
                dl, _ = self._means(self._pad(dz), w, wl, li, k, si)
                d[:, 2 * j + a] = dl[:, 8:10].ravel()
        return dict(ml=ml, mg=mg, res=res, cov_t=ct, cov_tg=-kt @ si, cov_g=si, sse=d, terms=dt)

    @property
    def start(self) -> dict:
        """The noise widths before any is fitted."""
        return {**HYPER, **SEASON_HYPER} if self.with_seasons else HYPER

    def fit(self, star_prior, good, start=None):
        """Noise widths by marginal likelihood, times their prior (:class:`NoiseWidths`; weak without it)."""
        keys = list(self.start)
        x0 = np.log([(start or self.start)[k] for k in keys])
        mean, sd = np.full(len(keys), np.log(2.0)), np.full(len(keys), 3.0)
        for i, k in enumerate(keys):
            if self.prior_widths is not None and k in self.prior_widths.ln_mean:
                mean[i], sd[i] = self.prior_widths.ln_mean[k], self.prior_widths.ln_sd[k]

        def cost(x):
            h = dict(zip(keys, np.exp(x)))
            return -self.loglike(h, star_prior, good) + 0.5 * np.sum(((x - mean) / sd) ** 2)

        r = minimize(cost, x0, method="L-BFGS-B", bounds=[(-3.5, 5.0)] * len(keys),
                     options=dict(maxiter=60, ftol=1e-9))
        return dict(zip(keys, np.exp(r.x)))

    def captured(self, h, star_prior, good, lnbf=5.0, sd_mas=60.0, min_mas=20.0):
        """A star mis-locked in every orbit of a roll family, or None.

        The per-(star, roll family) offsets then share the error among the family's
        stars and no single orbit looks wrong.  Compares the ordinary offset with one of
        width ``sd_mas``; the displacement must also be the size of a mis-lock.  Returns
        the row mask of the most significant case."""
        base, best = self.loglike(h, star_prior, good), None
        fam = self.fam[self.o]
        for q in range(self.nf):
            here = good & ~self.is_t & (fam == q)
            for k in np.unique(self.star[here]):
                mine = here & (self.star == k)
                left = [np.unique(self.star[here & ~mine & (self.o == j)]).size for j in np.unique(self.o[mine])]
                if min(left) < 2:
                    continue
                c = 2 * self.ns + 3 * self.nf + 2 * (self.nf * k + q)

                def wide(gsd):
                    gsd = gsd.copy()
                    gsd[c:c + 2] = sd_mas
                    return gsd
                gain = self.loglike(h, star_prior, good, g_override=wide) - base
                if gain > max(lnbf, best[0] if best else -np.inf):
                    w, wl, li, kk, sm = self.factor(*self._wide(h, star_prior, wide), good)
                    mg = self._means(self.y, w, wl, li, kk, np.linalg.inv(sm))[1]
                    if np.abs(mg[c:c + 2]).max() > min_mas:
                        best = (gain, mine)
        return best[1] if best else None

    def _wide(self, h, star_prior, override):
        sig, loc, gsd = self.widths(h, star_prior)
        return sig, loc, override(gsd)

    def search(self, h, star_prior, mg, rate, box_mas, max_bad, whole_stars=False, fringes=True, orbit_sd=None,
               only=None):
        """Best mis-lock subset per orbit, global parameters held at ``mg``.

        Each removed exposure is modelled by its own displacement, uniform over
        +/- ``box_mas`` per axis or on the neighbouring fringe (:func:`_fringe_gain`), and
        pays ln(rate/(1-rate)).  At least two exposures of references must survive, of two
        different stars, and one target exposure if there was any.  ``fringes`` False: no preference for the neighbouring
        fringe.  The first pass needs that: a star locked wrongly throughout one roll family
        must first be seen whole, before its exposures are picked off one by one.
        ``orbit_sd`` (no, 3): widths of each orbit's scale, plus and cross terms instead of the
        fitted ones.  ``only``: orbits to search.  Returns (kept rows, probability of each
        orbit's subset, its log evidence)."""
        sig, loc, _ = self.widths(h, star_prior)
        if orbit_sd is not None:
            loc[:, 5:8] = 1.0 / orbit_sd**2
        good = np.ones(self.n, bool)
        prob, evidence = np.ones(self.no), np.zeros(self.no)
        price = np.log(rate / (1.0 - rate)) - 2.0 * np.log(2.0 * box_mas)
        ygl = self.y - self.ag @ mg
        for j in range(self.no) if only is None else only:
            i = np.flatnonzero(self.o == j)
            m = i.size
            refs = [a for a in range(m) if not self.is_t[i[a]]]
            tgts = [a for a in range(m) if self.is_t[i[a]]]
            top = min(max_bad, len(refs) - 2)
            subs = [s for r in range(top + 1) for s in combinations(refs, r)]
            subs += [s + t for k in (1, 2) if len(tgts) > k for t in combinations(tgts, k)
                     for r in range(min(top, 3 - k) + 1) for s in combinations(refs, r)]
            if whole_stars:
                have = set(subs)
                for k in {self.star[i[a]] for a in refs}:
                    mine = tuple(a for a in refs if self.star[i[a]] == k)
                    rest = [a for a in refs if a not in mine]
                    for r in range(min(top, 2) + 1):
                        for s in combinations(rest, r):
                            s = tuple(sorted(mine + s))
                            if len(refs) - len(s) >= 2 and s not in have:
                                have.add(s)
                                subs.append(s)
            # one star, however often observed, leaves the field free to turn
            subs = [s for s in subs if not s or len({self.star[i[a]] for a in refs if a not in s}) >= 2]
            keep = np.ones((len(subs), m))
            for a, s in enumerate(subs):
                keep[a, list(s)] = 0.0
            a2 = self.al[j].reshape(self.nr, 2, self.nl)[:m]
            y2 = ygl[j].reshape(self.nr, 2)[:m]
            w0 = 1.0 / sig[i] ** 2
            score = np.empty(len(subs))
            for lo in range(0, len(subs), 512):
                w = keep[lo:lo + 512, :, None] * w0
                lam = np.einsum("smi,mia,mib->sab", w, a2, a2) + np.diag(loc[j])
                b = np.einsum("smi,mia,mi->sa", w, a2, y2)
                x = np.linalg.solve(lam, b[..., None])[..., 0]
                r2 = y2 - np.einsum("mia,sa->smi", a2, x)
                # the removed exposures' displacements, measured minus true
                gain = np.where(keep[lo:lo + 512] > 0, 0.0, _fringe_gain(-r2, box_mas) if fringes else 0.0)
                score[lo:lo + 512] = gain.sum(1) - 0.5 * ((w * r2**2).sum((1, 2)) + (x**2 * loc[j]).sum(1)
                                                          + np.linalg.slogdet(lam)[1] - np.log(loc[j]).sum())
            score += keep @ (0.5 * np.log(w0 / (2 * np.pi))).sum(1) + (m - keep.sum(1)) * price
            best = int(np.argmax(score))
            prob[j], evidence[j] = 1.0 / np.exp(score - score[best]).sum(), score[best]
            good[i[list(subs[best])]] = False
        return good, prob, evidence


def solve_joint_plates(field, *, star_offset_prior_mas: float | None = None, family_gap_deg: float = 3.0,
                       mislock_rate: float = 0.04, mislock_box_mas: float = 150.0, max_bad: int = 4,
                       reject_lnbf: float = 5.0, max_iter: int = 10,
                       star_motion_mas_yr: float | None = None, star_priors=None,
                       plate_shape: PlateShape | None = None, target_static: bool = False,
                       thorough: bool = False, star_terms=None, widths: NoiseWidths | None = None):
    """Solve ``field`` jointly and return ``(field', JointPlates)``.

    ``field``: a reduced :class:`picklefgs.science.ScienceField` in which no
    reference exposure has been removed as a wrong lock; this replaces those gates.
    ``star_offset_prior_mas``: prior sd of a reference star's offset from its Gaia place; default
    from ``widths``, or 2 without them.
    ``star_motion_mas_yr``: also solve a sky motion of every reference relative to
    Gaia, with this prior width.  Off by default: Gaia's motions are ~100x better
    than FGS could measure, and freeing them has not improved a target (spec/06 §5).
    ``star_priors``: {Gaia source_id: prior} for references that must not anchor the
    frame at ``star_offset_prior_mas``, above all unresolved pairs: FGS locks on the
    brighter star, Gaia reports the blended light (:mod:`picklefgs.duplicity`).  The
    prior is a width [mas] or (mean RA*, mean Dec, sd RA*, sd Dec), true minus
    catalogue.  A loose star still measures the orbit-to-orbit plate changes: in a
    five-reference field the target's motion is as good as before, and about 2x better
    than without the star (spec/06 §5).
    ``plate_shape``: :class:`PlateShape`, the scale, plus and cross terms known from the
    M35 calibration orbits.  Default: each roll family measures its own.
    ``star_terms``: :class:`picklefgs.latcol.StarTerms`, removed from every star
    (``field.photometry``); its uncertainty is common to all positions of the target.
    ``widths``: :class:`NoiseWidths`, the prior of the noise widths; adds the season-level errors (module docstring).
    ``target_static``: give the target the per-roll-family detector offset (width
    ``static``) that every reference has, and with season-level errors the per-season one.  Without it the target's error is too small
    once ``plate_shape`` has removed most of the frame error (spec/06 §5).
    ``thorough``: two additions to the mis-lock search.  It starts at the widths of
    :data:`HYPER`, before any width is fitted; otherwise a few mis-locks can inflate
    the visit-level width to ~15 mas, at which they no longer stand out (Pleiades,
    CR Boo).  And it looks for stars mis-locked for a whole orbit or in every orbit of a
    roll family (HP Lib's 9168_19: 60 mas in both orbits at roll 74).
    ``field'`` is a copy carrying the result in ``field'.joint``: removed
    exposures have ``ds.use`` False (references) or role ``target_rej``, rejected
    orbits have role ``target_rej``, and
    :func:`picklefgs.science.target_normal_points` returns the joint solution."""
    from . import refframe

    cov_ss = field.model.ss_cov if getattr(field.model, "sse_propagate", False) else None
    sy = _System(field, family_gap_deg, star_motion_mas_yr, plate_shape, star_terms, widths)
    if star_offset_prior_mas is None:
        star_offset_prior_mas = widths.catalogue_mas if widths is not None else 2.0
    star_offset_prior_mas = sy.star_priors(star_offset_prior_mas, star_priors)
    ds = field.ds
    good = np.ones(sy.n, bool)
    lost = np.zeros(sy.n, bool)  # rows of stars mis-locked for a whole roll family
    for _ in range(8 if thorough else 0):
        sol = sy.solve(sy.start, star_offset_prior_mas, good)
        new, _, _ = sy.search(sy.start, star_offset_prior_mas, sol["mg"], mislock_rate, mislock_box_mas, max_bad, True,
                           fringes=False)
        new &= ~lost
        if (new == good).all():
            hit = sy.captured(sy.start, star_offset_prior_mas, good)
            if hit is None:
                break
            lost |= hit
            new = good & ~lost
        good = new
    ids = np.array([str(ds.orbit_id[ds.orbit == o][0]) for o in sy.orbits])
    usual = np.zeros((sy.no, 3))  # orbit-to-orbit scatter of the M35 calibration orbits
    if plate_shape is not None:
        usual = plate_shape.sd_at([_jyear(ds.time_mjd_utc[sy.rows[sy.o == j]].mean()) for j in range(sy.no)])

    def search(good, hyper, out):
        """Widths and wrong locks in turn until neither changes; orbits ``out`` do not
        contribute to the widths and the shared terms, but are searched like the others."""
        seen = set()
        for _ in range(max_iter):
            use = good & ~out[sy.o]
            hyper = sy.fit(star_offset_prior_mas, use, hyper)
            sol = sy.solve(hyper, star_offset_prior_mas, use)
            args = hyper, star_offset_prior_mas, sol["mg"], mislock_rate, mislock_box_mas, max_bad, thorough
            sd = np.tile([hyper["scale"], hyper["plus"], hyper["cross"]], (sy.no, 1))
            sd[out] = np.maximum(sd[out], usual[out])
            new, prob, evidence = sy.search(*args, orbit_sd=sd)
            if out.any():  # a plate of its own remains the better explanation: leave the orbit as it was
                sd[out] = 10.0
                own = sy.search(*args, orbit_sd=sd, only=np.flatnonzero(out))[2]
                stay = (out & (own - evidence > reject_lnbf))[sy.o]
                new[stay] = good[stay]
            new &= ~lost
            if (new == good).all():
                return good, hyper, prob
            if new.tobytes() in seen:
                raise RuntimeError("mis-lock search is cycling between assignments")
            seen.add(new.tobytes())
            good = new
        raise RuntimeError(f"mis-lock search did not converge in {max_iter} iterations")

    # reference-only plate test: does this orbit want its own linear part?  A bad
    # orbit widens the shared scatter that should expose it, so the leading
    # suspect is judged against widths fitted without it, one orbit at a time.  A few
    # orbits can agree by chance to 0.1 mas/100": no orbit is judged against widths
    # smaller than the scatter of the M35 calibration orbits.

    def plate_lnbf(j, h, g):
        def orbit_sd(sd):
            def change(loc):
                loc = loc.copy()
                loc[j, 5:8] = 1.0 / np.asarray(sd) ** 2
                return loc
            return change
        shared = np.maximum([h["scale"], h["plus"], h["cross"]], usual[j])
        return (sy.loglike(h, star_offset_prior_mas, g, orbit_sd(np.full(3, 10.0)))
                - sy.loglike(h, star_offset_prior_mas, g, orbit_sd(shared)))

    def judge(good, hyper):
        """(orbits to leave out, widths without them, ln Bayes factors)"""
        reject = np.array([np.unique(sy.star[good & ~sy.is_t & (sy.o == j)]).size < 2 for j in range(sy.no)])
        lnbf = np.full(sy.no, np.nan)
        hyper = sy.fit(star_offset_prior_mas, good & ~reject[sy.o], hyper)
        while (left := np.flatnonzero(~reject)).size > 3:
            g = good & ~reject[sy.o]
            lnbf[left] = [plate_lnbf(j, hyper, g) for j in left]
            j = left[np.argmax(lnbf[left])]
            without = sy.fit(star_offset_prior_mas, g & (sy.o != j), hyper)
            lnbf[j] = plate_lnbf(j, without, g)
            if lnbf[j] <= reject_lnbf:
                break
            reject[j], hyper = True, without
        return reject, hyper, lnbf

    # one bad exposure can hide behind the widths that its own orbit inflates, and take
    # the orbit with it: search again without the rejected orbits' influence.  If wrong
    # locks explain the orbit nearly as well as a plate of its own, it gets another hearing
    good, hyper, prob = search(good, None, np.zeros(sy.no, bool))
    tried = {good.tobytes()}
    while True:
        reject, hyper, lnbf = judge(good, hyper)
        if not reject.any():
            break
        new, _, prob = search(good, hyper, reject)
        if new.tobytes() in tried:
            break
        tried.add(new.tobytes())
        good = new
    good = good & ~reject[sy.o]
    base = sy.loglike(hyper, star_offset_prior_mas, good)
    sol = sy.solve(hyper, star_offset_prior_mas, good)

    keep = np.flatnonzero(sy.has_target & ~reject)
    ii = np.ravel(np.column_stack([2 * keep, 2 * keep + 1]))
    cov = sol["cov_t"][np.ix_(ii, ii)] * MAS**2
    cov_sse = None
    if cov_ss is not None:
        from astropy.time import Time

        t_orb = np.array([ds.time_mjd_utc[sy.rows[sy.o == j]].mean() for j in range(sy.no)])
        cs = cov_ss(refframe.jyear_tdb(Time(t_orb, format="mjd", scale="utc")))
        sel = np.zeros((2 * sy.no, 2 * sy.no))
        sel[0::2, 0::2], sel[1::2, 1::2] = cs[0], cs[1]
        d = sol["sse"][ii]
        cov_sse = d @ sel @ d.T * MAS**2
        cov = cov + cov_sse
    if star_terms is not None:
        dt, nt = sol["terms"][ii] * MAS, star_terms.coef.shape[1]
        for a in (0, 1):
            cov = cov + dt[:, a * nt:(a + 1) * nt] @ star_terms.cov[a] @ dt[:, a * nt:(a + 1) * nt].T
    if target_static:
        for label, width in ((sy.fam, hyper["static"]), (sy.season, hyper.get("season", 0.0))):
            same = (label[keep][:, None] == label[keep][None]).astype(float)
            cov = cov + np.kron(same, np.eye(2)) * (width * MAS) ** 2
    nd = 2 * sy.ns
    sdd = sol["cov_g"][:nd, :nd]
    design = np.linalg.solve(sdd, sol["cov_tg"][ii][:, :nd].T).T

    bad = np.flatnonzero(~good & ~reject[sy.o])
    use, role = ds.use.copy(), field.role.astype("<U16")
    gone = sy.rows[~good]
    use[gone[field.role[gone] == "ref"]] = False
    role[gone[field.role[gone] == "target"]] = "target_rej"
    out = np.isin(ds.orbit, sy.orbits[keep], invert=True) & (field.role == "target")
    role[out] = "target_rej"
    res = np.full((len(ds), 2), np.nan)
    res[sy.rows] = sol["res"]
    jp = JointPlates(
        orbit_index=sy.orbits[keep],
        xi=(sy.origin + sol["ml"][:, 8:10])[keep] * MAS,
        cov=0.5 * (cov + cov.T), cov_sse=cov_sse,
        design=design, offset_source_id=sy.sid.astype(np.int64),
        offset_mas=sol["mg"][:nd].reshape(-1, 2) + sy.offset_mean, offset_cov=sdd * MAS**2,
        hyper={k: float(v) for k, v in hyper.items()},
        bad_rows=sy.rows[bad], bad_offset_mas=-sol["res"][bad],
        subset_prob=dict(zip(ids.tolist(), prob.tolist())),
        plate_lnbf=dict(zip(ids.tolist(), lnbf.tolist())),
        rejected_orbits=ids[reject].tolist(), target_jitter_mas=0.0,
        family=sy.fam_row, ln_like=float(base), star_motion_mas_yr=None, star_motion_sigma=None,
        res_mas=res)
    if sy.nm:
        jp.star_motion_mas_yr = sol["mg"][-sy.nm:].reshape(-1, 2)
        jp.star_motion_sigma = np.sqrt(np.diag(sol["cov_g"])[-sy.nm:]).reshape(-1, 2)
    new_ds = dataclasses.replace(ds, use=use)
    return dataclasses.replace(field, ds=new_ds, role=role, joint=jp), jp


def implausible_widths(jp: JointPlates) -> str:
    """Star-level widths beyond :data:`PLAUSIBLE_MAS`, as text; empty if none."""
    return ", ".join(f"{k} {jp.hyper[k]:.0f} mas" for k in ("ref_x", "ref_y", "static", "visit_x", "visit_y", "season")
                     if jp.hyper.get(k, 0.0) > PLAUSIBLE_MAS)


def solve_standard(field, *, wedge: str = "model", wedge_model=None, rv_kms: float = 0.0,
                   max_bad: int = 4, vetting=None, plate_shape: PlateShape | None = None,
                   star_priors: dict | None = None, target_jitter_mas: float | None = None,
                   f5nd_sd_mas=(0.0, 0.0), late_f5nd_sd_mas=(0.0, 0.0), star_terms=None,
                   widths: NoiseWidths | None = None):
    """The default FGS1r reduction: ``(field', JointPlates, info)``.

    :func:`solve_joint_plates` with the M35 plate shape as prior, probable pairs among
    the references loose (:mod:`picklefgs.duplicity`), references that Gaia solves as
    binaries on their wider prior (:func:`picklefgs.crossmatch.wide_priors`), the
    target's own detector-frame error, then :func:`with_target_jitter`.  ``field``:
    reduced *without* wrong-lock gates or clipping, close pairs kept
    (:func:`picklefgs.science.reduce_field`).  ``wedge``, ``wedge_model``, ``rv_kms``:
    for the 5-parameter fit that measures the jitter.  ``star_priors``: overrides for
    single references, as in :func:`solve_joint_plates`.  ``target_jitter_mas``: use this
    value instead of measuring it, for a binary whose own motion within a season would
    be taken for jitter.  ``f5nd_sd_mas``,
    ``late_f5nd_sd_mas``: see :func:`with_f5nd_error`.  ``star_terms``: default from
    products/fgs1r_star_terms.json; False switches them off.  ``widths``: default from
    products/fgs1r_noise_widths.json.
    ``info``: provenance for product headers."""
    from . import duplicity, fgs1r_select
    from .science import fit_target_astrometry

    info = dict(recipe="standard")
    if plate_shape is None:
        path = fgs1r_select.plate_shape_path()
        plate_shape = PlateShape.load(path)
        info.update(plate_shape_file=path.name, plate_shape_sha256=fgs1r_select.sha256(path))
    if star_terms is None:
        from .latcol import StarTerms

        if field.photometry is None:
            raise ValueError("the colour and brightness terms need field.photometry (or star_terms=False)")
        path = fgs1r_select.STAR_TERMS
        star_terms = StarTerms.load(path)
        info.update(star_terms_file=path.name, star_terms_sha256=fgs1r_select.sha256(path))
    star_terms = star_terms or None
    if widths is None:
        path = fgs1r_select.NOISE_WIDTHS
        widths = NoiseWidths.load(path)
        info.update(noise_widths_file=path.name, noise_widths_sha256=fgs1r_select.sha256(path))
    info["star_offset_prior_mas"] = widths.catalogue_mas
    if vetting is None:
        vetting = json.loads(fgs1r_select.VETTING.read_text())
    ids = _System(field, 3.0).sid
    loose, unvetted = duplicity.loose_priors(ids, vetting)
    ds = field.ds
    wide = {int(s): float(w) for s, w in zip(ds.source_id, ds.wide_prior_mas)
            if np.isfinite(w) and s in ids and int(s) not in loose}
    if unvetted:
        warnings.warn(f"references without a fringe check (scripts/vet_references.py): {unvetted}", stacklevel=2)
    out, jp = solve_joint_plates(field, max_bad=max_bad, star_priors={**wide, **loose, **(star_priors or {})}, plate_shape=plate_shape,
                                 target_static=True, thorough=True, star_terms=star_terms, widths=widths)
    if widths.seasons:
        info["season_sigma_mas"] = jp.hyper["season"]
    if implausible_widths(jp):
        info["suspect"] = implausible_widths(jp)
        warnings.warn(f"a reference star does not repeat ({info['suspect']}): do not use this solve before "
                      "finding out which", stacklevel=2)
    out = with_f5nd_error(out, f5nd_sd_mas, late_f5nd_sd_mas)
    if target_jitter_mas is None:
        out = with_target_jitter(out, fit_target_astrometry(
            out, wedge=wedge, wedge_model=wedge_model, rv_kms=rv_kms).res_mas)
        dof = 2 * (out.joint.orbit_index.size - np.unique(_target_seasons(out)).size)
        info["target_jitter_from"] = ("measured" if out.joint.target_jitter_mas else
                                      "not needed" if dof >= MIN_JITTER_DOF else "none added: too few epochs to tell")
    else:
        info["target_jitter_from"] = "fixed"
        cov = out.joint.cov + (target_jitter_mas * MAS) ** 2 * np.eye(len(out.joint.cov))
        out = dataclasses.replace(out, joint=dataclasses.replace(out.joint, cov=cov, target_jitter_mas=target_jitter_mas))
    info.update(target_jitter_mas=out.joint.target_jitter_mas, loose_refs=",".join(map(str, loose)) or "none")
    if star_priors:
        info["set_refs"] = ",".join(map(str, star_priors))
    if wide:
        info["wide_refs"] = ",".join(f"{s}:{w:.1f}" for s, w in wide.items())
    if unvetted:
        info["unvetted_refs"] = ",".join(map(str, unvetted))
    if jp.bad_rows.size:
        info["dropped_refs"] = f"joint-solve mis-locks: {jp.bad_rows.size} exposures"
    if jp.rejected_orbits:
        info["target_orbits_rejected"] = ",".join(jp.rejected_orbits)
    return out, out.joint, info


def family_plate_shape(field, joint: JointPlates, family_gap_deg: float = 3.0,
                       star_offset_prior_mas: float = 2.0) -> list[dict]:
    """Scale, plus and cross terms of each roll family of a solved field [mas/100"]."""
    sy = _System(field, family_gap_deg)
    out = np.array([str(field.ds.orbit_id[field.ds.orbit == o][0]) in joint.rejected_orbits
                    for o in sy.orbits])
    good = ~np.isin(sy.rows, joint.bad_rows) & ~out[sy.o]
    sol = sy.solve(joint.hyper, star_offset_prior_mas, good)
    b = slice(2 * sy.ns, 2 * sy.ns + 3 * sy.nf)
    v, e = sol["mg"][b].reshape(-1, 3), np.sqrt(np.diag(sol["cov_g"]))[b].reshape(-1, 3)
    return [dict(n_orbits=int(((sy.fam == k) & ~out).sum()), value=v[k].tolist(), sigma=e[k].tolist(),
                 jyear=float(2000.0 + (field.ds.time_mjd_utc[sy.rows[sy.fam[sy.o] == k]].mean() - 51544.5) / 365.25),
                 roll_v3=float(np.median(field.roll_v3[sy.rows[sy.fam[sy.o] == k]]))) for k in range(sy.nf)]


def fit_plate_shape(jyear, value, sigma, epoch_jyear: float = 2004.0) -> PlateShape:
    """:class:`PlateShape` from per-orbit scale, plus and cross terms (n, 3).

    Each term is a line in time plus Gaussian scatter from orbit to orbit, whose width
    is maximum likelihood.  That width is also the prior width of a roll family's mean:
    orbits close in time may share their deviation, so it is not averaged down."""
    t = np.asarray(jyear, float) - epoch_jyear
    v, e = np.asarray(value, float), np.asarray(sigma, float)
    a = np.stack([np.ones_like(t), t], 1)
    out = np.zeros((3, 3))  # value, rate, scatter per term
    for k in range(3):
        def profile(log_sd):
            w = 1.0 / (e[:, k] ** 2 + np.exp(2 * log_sd))
            c = np.linalg.solve(a.T @ (w[:, None] * a), a.T @ (w * v[:, k]))
            return 0.5 * np.sum(w * (v[:, k] - a @ c) ** 2 - np.log(w)), c
        # one-dimensional on purpose: a simplex started at log sd = 0 does not move
        x = minimize_scalar(lambda q: profile(q)[0], bounds=(-4.0, 3.0), method="bounded").x
        out[k] = *profile(x)[1], np.exp(x)
    return PlateShape(out[:, 0], out[:, 2], out[:, 1], epoch_jyear)


def seasons(jyear: np.ndarray, family: np.ndarray, gap_yr: float = 0.2) -> np.ndarray:
    """Integer season label: the orbits of one roll family without a time gap > ``gap_yr``,
    whether or not visits at another roll lie between them."""
    t, f = np.asarray(jyear, float), np.asarray(family)
    order = np.lexsort((t, f))
    lab = np.empty(t.size, int)
    lab[order] = np.concatenate([[0], np.cumsum((np.diff(t[order]) > gap_yr) | (np.diff(f[order]) != 0))])
    return lab


def season_chi2(res_mas: np.ndarray, cov_mas2: np.ndarray, season: np.ndarray):
    """(chi2, dof) of the residuals about a free mean per season and axis (GLS)."""
    m = season.size
    x = np.zeros((2 * m, 2 * (season.max() + 1)))
    for a in (0, 1):
        x[2 * np.arange(m) + a, 2 * season + a] = 1.0
    ci = np.linalg.inv(cov_mas2)
    y = np.asarray(res_mas).ravel()
    r = y - x @ np.linalg.solve(x.T @ ci @ x, x.T @ ci @ y)
    return float(r @ ci @ r), 2 * m - x.shape[1]


def with_f5nd_error(field, sd_mas, late_sd_mas):
    """Add the uncertainty of the F5ND filter terms beyond the cross-filter wedge's own.

    ``sd_mas``: the filter's unmeasured colour term, common to all F5ND orbits.
    ``late_sd_mas``: the wedge was calibrated before the 2009 realignment; its possible
    change is common to all later ones.  Both are detector-frame displacements per axis."""
    from .fgs1r_select import REALIGNMENT_JYEAR
    from .science import target_normal_points

    jp, npts = field.joint, target_normal_points(field)
    f5nd = npts.is_f5nd.astype(float)
    late = f5nd * (_jyear(npts.time_mjd_utc) >= REALIGNMENT_JYEAR)
    cov = jp.cov
    for who, sd in ((f5nd, sd_mas), (late, late_sd_mas)):
        cov = cov + np.kron(np.outer(who, who), np.diag((np.asarray(sd, float) * MAS) ** 2))
    return dataclasses.replace(field, joint=dataclasses.replace(jp, cov=cov))


def _target_seasons(field, gap_yr: float = 0.2) -> np.ndarray:
    """Season label of every normal point."""
    from astropy.time import Time

    from . import refframe
    from .science import target_normal_points

    jy = refframe.jyear_tdb(Time(target_normal_points(field).time_mjd_utc, format="mjd", scale="utc"))
    return seasons(jy, np.array([field.joint.family[field.ds.orbit == o][0] for o in field.joint.orbit_index]), gap_yr)


def with_target_jitter(field, res_mas: np.ndarray, gap_yr: float = 0.2):
    """Add per-orbit scatter to a target that demonstrably scatters more than its errors say.

    ``res_mas``: ideal-frame residuals of the normal points from a 5-parameter fit
    (``fit_target_astrometry(field').res_mas``).  A free mean per season and axis is
    removed, so slow signals (a planet, a frame offset) do not enter.  If the remaining chi2 is
    improbable (:data:`JITTER_P`), the jitter is the white per-axis width that brings it to its dof;
    otherwise it is zero.

    Targets as a whole do not need it, and neither do reference stars solved as targets
    (spec/06 §5.3).  Adding whatever brings each chi2 down to its dof, as was done before, makes the
    errors too large: half of all series exceed their dof by chance, and those below it were left alone."""
    jp, lab = field.joint, _target_seasons(field, gap_yr)
    c0, eye = jp.cov / MAS**2, np.eye(2 * lab.size)
    x, dof = season_chi2(res_mas, c0, lab)
    lo, hi = 0.0, 20.0
    if dof > 0 and chi2_distribution.sf(x, dof) < JITTER_P:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if season_chi2(res_mas, c0 + mid**2 * eye, lab)[0] > dof else (lo, mid)
    new = dataclasses.replace(jp, cov=jp.cov + (lo * MAS) ** 2 * eye, target_jitter_mas=float(lo))
    return dataclasses.replace(field, joint=new)
