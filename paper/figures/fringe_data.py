"""Approach scans of every star on disk, shared by the figures of the fringe section.

    from fringe_data import scans, stack, mislocks

:func:`scans` returns one record per F583W Position-mode exposure of FGS1r whose star was vetted
(products/reference_vetting.json): the star, where and when it was seen, and the binned scan
(picklefgs.duplicity.fringe_profile).  The scans come from products/cache/fringe_profiles.pkl if
scripts/vet_references.py has left it there, otherwise from the raw files (slow)."""

import json
import pickle
from types import SimpleNamespace

from style import *  # noqa: F403

import vet_references as vr  # noqa: E402
from picklefgs import duplicity as du  # noqa: E402
from picklefgs import fgs1r_select, geometry, io  # noqa: E402
from picklefgs.walkdown import BACKGROUND_DEFAULTS, walkdown_mask  # noqa: E402

DARK = np.array(BACKGROUND_DEFAULTS[1])
SPLIT = fgs1r_select.REALIGNMENT_JYEAR
VETTING = json.loads(fgs1r_select.VETTING.read_text())


def mislocks() -> dict:
    """{exposure: (slug, star, dx, dy)} of every exposure the 114 released reductions set aside as
    displaced.  An exposure shared by two targets of one field counts once."""
    out = {}
    for p in sorted((REPO / "validation/results").glob("*.json")):
        r = json.loads(p.read_text())
        for m in r.get("mislocks", []):
            out.setdefault(m["exposure"].lower(), (r["slug"], m["star"], *m["displacement_mas"]))
    return out


def kind(dx: float, dy: float) -> str:
    """What a displacement looks like: a wrong lock along one axis, another star, or neither."""
    if max(abs(dx), abs(dy)) >= 100.0:
        return "far"
    if abs(dx) < 20.0 and abs(dy) > 40.0:
        return "y"
    if abs(dy) < 20.0 and abs(dx) > 40.0:
        return "x"
    return "small"


def scans() -> list:
    stars = {(s["field"], n): s for s in VETTING["stars"] for n in s["names"]}
    got = pickle.loads(vr.CACHE.read_bytes()) if vr.CACHE.exists() else {}
    bad, out = mislocks(), []
    for field in sorted({s["field"] for s in VETTING["stars"]}):
        sky = VETTING["sky_counts"].get(field, 0.0)
        for f, root, name, x, y, _, _, t in vr.exposures(field):
            s = stars.get((f, f"{name}@{root[:4]}")) or stars.get((f, name))
            if s is None:
                continue
            p = got[root] if root in got else vr.read((f, root))
            if p is None or p[0] is None:
                continue
            out.append(SimpleNamespace(field=f, root=root, name=name, star=s, x=x, y=y, t=t, profile=p[0],
                                       background=DARK + sky / 4.0, bad=bad.get(root)))
    return out


def is_single(s: dict) -> bool:
    return s["p_double"] < 0.1 and s["ruwe"] < 1.4 and s["neighbour_arcsec"] > 3.0


def stack(sel) -> tuple:
    """(A-B)/(A+B), far level removed, of summed scans: (value, sigma), each (2 axes, bins)."""
    return du.curve(sum(e.profile for e in sel), background=np.mean([e.background for e in sel], axis=0))


def telemetry(field: str, root: str) -> SimpleNamespace:
    """One raw exposure at 40 Hz: time [s], object-space x and y [mas], S on both axes, phase masks."""
    f = io.read_observation(vr.raw_dir(field) / root).astrometer
    x, y = geometry.ss_to_xy(f.ssenca, f.ssencb, f.fgs_no)
    ok = f.valid_mask() & np.isfinite(x) & np.isfinite(y)
    a = np.array([p.astype(float) for p in f.pmt]) - DARK[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.stack([(a[0] - a[1]) / (a[0] + a[1]), (a[2] - a[3]) / (a[2] + a[3])])
    lock = f.finelock_dv_mask() & ok
    walk = walkdown_mask(f) & ok
    approach = np.zeros(f.n_samples, bool)
    if walk.any():
        first = np.flatnonzero(walk)[0]
        after = np.flatnonzero(lock & (np.arange(f.n_samples) > first))
        approach[first:after[0] if after.size else f.n_samples] = True
    return SimpleNamespace(file=f, t=np.arange(f.n_samples) / 40.0, x=x * 1e3, y=y * 1e3, s=s, counts=a, ok=ok,
                           lock=lock, approach=approach & ok)


def crossing(position, value, lo, hi):
    """Where a curve falls through zero between ``lo`` and ``hi`` (every such place)."""
    k = np.flatnonzero((position[:-1] >= lo) & (position[1:] <= hi) & (value[:-1] > 0) & (value[1:] <= 0))
    return [float(position[i] + (position[i + 1] - position[i]) * value[i] / (value[i] - value[i + 1])) for i in k]


def transfer_curve(field: str, root: str, step: float = 4.0) -> tuple:
    """Two-sided fringe of a star scanned back and forth in Transfer mode: (positions, S), S (2 axes, bins).

    Each sweep is shifted so that its null lies at zero, then all are averaged; the level beyond
    +150 mas is removed, as in the Position-mode scans."""
    d = telemetry(field, root)
    slewing = np.abs(d.x - np.median(d.x[d.ok][-4000:])) > 1500.0  # search and CoarseTrack
    use = d.ok & (np.arange(d.ok.size) > np.flatnonzero(d.ok & slewing)[-1] + 20)
    edges = np.arange(-300.0, 300.0 + step, step)
    mid, out = 0.5 * (edges[1:] + edges[:-1]), []
    for p, s in ((d.x[use], d.s[0][use]), (d.y[use], d.s[1][use])):
        way = np.sign(np.gradient(np.convolve(p, np.ones(41) / 41, "same")))
        turns = [0, *np.flatnonzero(np.diff(way) != 0), p.size]
        sweeps = []
        for i, j in zip(turns[:-1], turns[1:]):
            if j - i < 200:
                continue
            o = np.argsort(p[i:j])
            q, v = p[i:j][o], s[i:j][o]
            smooth = np.convolve(v - np.median(v), np.ones(5) / 5, "same")
            top, bottom = np.argmax(smooth), np.argmin(smooth)
            if smooth[top] < 0.2 or smooth[bottom] > -0.2:  # the way to the first scan, off the fringe
                continue
            k = top + np.flatnonzero((smooth[top:bottom] > 0) & (smooth[top + 1:bottom + 1] <= 0))
            if not k.size:
                continue
            n = np.histogram(q - q[k[0]], edges)[0]
            h = np.histogram(q - q[k[0]], edges, weights=v)[0]
            sweeps.append(np.where(n > 0, h / np.maximum(n, 1), np.nan))
        c = np.nanmean(sweeps, axis=0)
        out.append(c - np.nanmean(c[mid > 150.0]))
    return mid, np.array(out)
