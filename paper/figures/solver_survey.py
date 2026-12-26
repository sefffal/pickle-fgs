"""What each source of noise contributes to an epoch, and what each wrong lock did, for every released star.

    python paper/figures/solver_survey.py                 # about 8 minutes; writes paper/figures/data/solver_survey.json
    python paper/figures/solver_survey.py --first-pass    # what the search at a-priori widths changes (10 minutes)

The joint solve is linear and Gaussian, so the error of the target's position in one orbit is a known linear
function of independent random quantities: the noise of every exposure and the prior scatter of every parameter.
Pushing each of them through the solve separately splits the covariance exactly into parts that add up.  The
script checks the sum against the covariance of the solver and of the released file.

Wrong locks: the response of a free plate (offset, four linear terms and a linear drift; four numbers per axis)
to each removed reference exposure, had it been left in and the orbit been solved alone."""

import dataclasses
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

from solver_tools import *
from picklefgs import export, fgs1r_select
from picklefgs.crossfilter import LATE_WEDGE_SD_MAS, WedgeModel
from picklefgs.latcol import StarTerms
from picklefgs.standard import WEDGE

OUT = HERE / "data" / "solver_survey.json"
NLOC = jp._NLOC


def target_response(sy, h, good):
    """G with (estimated target position) = G @ data: shape (2 no, no, 2 nr)."""
    w, wl, li, k, s = sy.factor(*sy.widths(h, sy.prior), good)
    si = np.linalg.inv(s)
    gvec = w[..., None] * sy.ag - np.einsum("oij,ojk->oik", wl, k)
    g = -np.einsum("oag,gh,pih->oapi", k[:, 8:10], si, gvec)
    own = np.einsum("oaj,oij->oai", li[:, 8:10], wl)
    g[np.arange(sy.no), :, np.arange(sy.no)] += own
    return g.reshape(2 * sy.no, sy.no, 2 * sy.nr)


def parts_of(red, sy):
    """{source: (2m, 2m) covariance part [mas^2]} over the released epochs, detector frame."""
    j, h = red.joint, red.joint.hyper
    good = sy.good & ~sy.rejected[sy.o]
    g = target_response(sy, h, good)
    keep = np.flatnonzero(np.isin(sy.orbits, j.orbit_index))
    ii = np.ravel(np.column_stack([2 * keep, 2 * keep + 1]))
    g = g[ii]
    sig, loc, gsd = sy.widths(h, sy.prior)
    s2 = sy._pad(np.where(good[:, None], sig**2, 0.0))
    is_t = sy._pad(np.repeat(sy.is_t[:, None], 2, 1).astype(float)) > 0
    noise = lambda mask: np.einsum("aoi,oi,boi->ab", g, s2 * mask, g)  # noqa: E731
    al = np.einsum("aoi,oij->aoj", g, sy.al)  # response to the per-orbit parameters
    al[np.arange(ii.size), ii // 2, 8 + ii % 2] -= 1.0
    ag = np.einsum("aoi,oij->aj", g, sy.ag)
    local = lambda cols: np.einsum("aoj,oj,boj->ab", al[:, :, cols], 1.0 / loc[:, cols], al[:, :, cols])  # noqa: E731
    glob = lambda a, b: (ag[:, a:b] * gsd[a:b] ** 2) @ ag[:, a:b].T  # noqa: E731
    ns, nf = sy.ns, sy.nf
    refs = [NLOC + c for c in range(2 * ns)]
    n0, n1 = sy.n_static, sy.n_static + sy.n_shape
    p = {
        "target exposures": noise(is_t),
        "target, per orbit": local([NLOC + 2 * ns, NLOC + 2 * ns + 1]),
        "reference exposures": noise(~is_t),
        "references, per orbit": local(refs),
        "references, distortion": glob(2 * ns + 3 * nf, 2 * ns + 3 * nf + 2 * ns * nf),
        "references, per season": glob(n1, n1 + sy.n_star_season),
        "plate shape, per season": glob(n0, n1),
        "catalogue offsets": glob(0, 2 * ns),
        "plate shape": glob(2 * ns, 2 * ns + 3 * nf) + local([5, 6, 7]),
        "position, rotation, drift": local([0, 1, 2, 3, 4, 8, 9, 10, 11]),
    }
    want = sy.solve(h, sy.prior, good)["cov_t"][np.ix_(ii, ii)]
    err = np.abs(sum(p.values()) - want).max() / want.max()
    # the solver adds the rest to its own covariance, one after the other
    m = keep.size
    same = (sy.fam[keep][:, None] == sy.fam[keep][None]).astype(float)
    p["target, distortion"] = np.kron(same, np.eye(2)) * h["static"] ** 2
    p["target, per season"] = np.kron((sy.season[keep][:, None] == sy.season[keep][None]).astype(float), np.eye(2)) * h["season"] ** 2
    p["star selectors"] = j.cov_sse * 1e6
    terms = StarTerms.load(fgs1r_select.STAR_TERMS)
    dt = sy.solve(h, sy.prior, good)["terms"][ii]
    nt = terms.coef.shape[1]
    p["star terms"] = sum(dt[:, a * nt:(a + 1) * nt] @ terms.cov[a] @ dt[:, a * nt:(a + 1) * nt].T for a in (0, 1))
    prod = red.product
    nd = prod.is_f5nd.astype(float)
    late = nd * (prod.jyear_tdb >= fgs1r_select.REALIGNMENT_JYEAR)
    phot = red.field.photometry[red.field.role == "target"][0, 0]
    excess = float(terms.values(phot, 10.0)[0, 0])
    p["filter, color"] = (np.kron(np.outer(nd, nd), np.eye(2)) * (terms.sd_f5nd * excess) ** 2
                          + np.kron(np.outer(late, late), np.diag(np.broadcast_to(LATE_WEDGE_SD_MAS, 2).astype(float) ** 2)))
    p["target jitter"] = np.eye(2 * m) * j.target_jitter_mas**2
    total = j.cov * 1e6
    err2 = np.abs(sum(p.values()) - total).max() / total.max()
    # the cross-filter offset itself is not in the covariance of the file: it is a parameter with this prior
    sig_w = np.zeros(2)
    if nd.any():
        tg = red.field.role == "target"
        sig_w = np.asarray(WedgeModel.load(WEDGE).at(red.field.ds.x[tg].mean(), red.field.ds.y[tg].mean())[1], float)
    p["filter, offset"] = np.kron(np.outer(nd, nd), np.diag(sig_w**2))
    return p, float(err), float(err2)


def wrong_locks(red, sy):
    """Per removed reference exposure: displacement, and what a free plate would have made of it."""
    ds, out = red.field.ds, []
    xy = np.stack([ds.x[sy.rows], ds.y[sy.rows]], 1) / 100.0
    off = dict(zip(red.joint.bad_rows.tolist(), red.joint.bad_offset_mas))
    names = rootnames(red, sy)
    for i in np.flatnonzero(~sy.good):
        r = np.flatnonzero((sy.o == sy.o[i]) & ~sy.is_t)
        t = np.flatnonzero((sy.o == sy.o[i]) & sy.is_t)
        d = off[int(sy.rows[i])]
        rec = dict(exposure=names[i], star=sy.names[i], target=bool(sy.is_t[i]), n_ref=int(r.size),
                   n_stars=int(np.unique(sy.star[r]).size), n_bad=int((~sy.good[r]).sum()),
                   displacement_mas=[float(v) for v in d])
        a = lambda q: np.column_stack([np.ones(len(q)), xy[q] - xy[r].mean(0), sy.t[q]])  # noqa: E731
        if not sy.is_t[i] and np.linalg.matrix_rank(a(r)) == 4 and r.size > 4:
            k = np.linalg.solve(a(r).T @ a(r), a(np.array([i])).T)[:, 0]
            rec.update(leverage=float((a(np.array([i])) @ k)[0]), on_target=float((a(t) @ k).mean()) if t.size else None,
                       on_others=float(np.abs(a(r[r != i]) @ k).max()))
        out.append(rec)
    return out


def parallax_errors(prod, scatter2):
    """Parallax error [mas] of a five-parameter fit with the full covariance, with the same errors but none of
    them shared by two orbits, and with the scatter within the exposures alone."""
    m, out = len(prod.orbit_id), {}
    if not prod.meta["plx_measured"]:
        return None
    full, block = prod.cov_marg, np.kron(np.eye(m), np.ones((2, 2)))
    for name, c in (("full", full), ("independent", full * block), ("scatter", np.diag(scatter2.ravel()))):
        out[name] = float(export.refit_from_product(dataclasses.replace(prod, cov_marg=c, cov_cond=None))["sigma"][2])
    return out


def against_file(prod, slug):
    """Largest difference between this run and the released file: positions [mas] and covariance (relative)."""
    f = export.read_product(REPO / f"products/epoch_astrometry/{slug}_fgs1r.fits")
    return [float(np.abs(f.dxy_mas - prod.dxy_mas).max()), float(np.abs(f.cov_marg - prod.cov_marg).max() / f.cov_marg.max())]


def one(slug):
    try:
        red, sy = reduce_star(slug)
        prod = red.product
        p, err, err2 = parts_of(red, sy)
        ds, tg = red.field.ds, red.field.role == "target"
        scatter = np.stack([ds.sigma_x[tg], ds.sigma_y[tg]], 1) * 1e3
        std2 = scatter**2 * ds.n_finelock[tg][:, None]
        per_epoch = np.array([std2[ds.orbit[tg] == o].mean(0) / (ds.orbit[tg] == o).sum() for o in red.joint.orbit_index])
        # widths fitted while every exposure is still in, as if there were no wrong locks
        naive = sy.fit(sy.prior, np.ones(sy.n, bool)) if red.joint.bad_rows.size else None
        n_ref = [int(((sy.o == k) & ~sy.is_t).sum()) for k in range(sy.no)]
        return slug, dict(
            n_epochs=len(red.joint.orbit_index), n_ref_stars=int(sy.ns), n_orbits=int(sy.no), n_families=int(sy.nf), n_seasons=int(sy.season.max()) + 1,
            n_rejected=int(sy.rejected.sum()), g_mag=float(red.field.photometry[tg][0, 1]), f5nd=bool(red.product.is_f5nd.any()),
            n_ref_exposures=n_ref, hyper=red.joint.hyper, target_jitter_mas=red.joint.target_jitter_mas,
            jitter_from=red.info["target_jitter_from"],
            var_mas2={k: [float(np.diag(v)[a::2].mean()) for a in (0, 1)] for k, v in p.items()},
            total_file_mas2=[float(np.diag(red.joint.cov)[a::2].mean() * 1e6) for a in (0, 1)],
            sample_std_mas=[float(v) for v in np.sqrt(np.mean((scatter * np.sqrt(ds.n_finelock[tg])[:, None]) ** 2, 0))],
            sample_se_mas=[float(v) for v in np.sqrt(np.mean(scatter**2, 0))],
            check=[err, err2], against_file=against_file(prod, slug), parallax_sigma=parallax_errors(prod, per_epoch), hyper_naive=naive, wrong_locks=wrong_locks(red, sy))
    except Exception as exc:  # noqa: BLE001 -- a survey: name it and go on
        return slug, dict(error=f"{type(exc).__name__}: {exc}")


def survey(slugs=None, jobs=2):
    slugs = slugs or sorted(p.name[:-len("_fgs1r.fits")] for p in (REPO / "products/epoch_astrometry").glob("*_fgs1r.fits"))
    with ProcessPoolExecutor(jobs) as pool:
        return dict(pool.map(one, slugs))


def first_pass():
    """Which fields come out differently without the search at a-priori widths and the sets of whole stars?"""
    solve = jp.solve_joint_plates
    for slug, v in json.loads(OUT.read_text()).items():
        got = []

        def both(field, **kw):
            got.extend((solve(field, **kw), solve(field, **{**kw, "thorough": False})))
            return got[0]

        if not v.get("wrong_locks"):
            continue
        jp.solve_joint_plates = both
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rf.reduce_entry(rf.load_targets()[slug])
        jp.solve_joint_plates = solve
        a, b = got[0][1], got[1][1]
        if set(a.bad_rows) != set(b.bad_rows) or a.rejected_orbits != b.rejected_orbits:
            both_have = np.intersect1d(a.orbit_index, b.orbit_index)
            d = a.xi[np.isin(a.orbit_index, both_have)] - b.xi[np.isin(b.orbit_index, both_have)]
            print(slug, "removed", len(a.bad_rows), "without the first pass", len(b.bad_rows), "target moves by up to",
                  np.abs(d * 1e3).max(0).round(1), "mas", flush=True)


if __name__ == "__main__":
    if "--first-pass" in sys.argv:
        sys.exit(first_pass())
    got = survey(sys.argv[1:] or None)
    if sys.argv[1:]:
        print(json.dumps(got, indent=1))
    else:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(got) + "\n")
