"""Sensor layout: curve sampling, intersections, and the two ILP stages."""
from __future__ import annotations

import numpy as np

import field as Fd


# ----------------------------------------------------------------------------
# curve families
# ----------------------------------------------------------------------------
def trace_from_field(mesh, fld, face, point, direction, stop_faces, max_steps=8000):
    return Fd.trace(mesh, fld, face, point, direction, stop_faces=stop_faces,
                    max_steps=max_steps)


def contour_seeds(mesh, vals, level, n, field, dist, phase=0.0):
    """Evenly spaced seeds on the iso-contour `vals == level`, directed away from the base."""
    loops = isocontour(mesh, vals, level)
    if not loops:
        return []
    pts = loops[0]["pts"]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    G = Fd.distance_gradient(mesh, dist)
    seeds = []
    for i in range(n):
        s = (i + 0.5 + phase) * total / n
        k = int(np.searchsorted(cum, s) - 1)
        k = max(0, min(k, len(pts) - 2))
        t = (s - cum[k]) / (seg[k] + 1e-12)
        p = pts[k] * (1 - t) + pts[k + 1] * t
        f, _ = mesh.locate_face(p)
        d = field.get(f)
        if d is None:
            continue
        d = np.asarray(d, float)
        out = G[mesh.F[f]].mean(axis=0)
        if np.dot(d, out) < 0:
            d = -d
        seeds.append((f, p, d))
    return seeds


def make_family(mesh, fld, field, rim, dist, n_curves, base_faces, offset_mm=3.0,
                phase=0.0, min_len_mm=60.0, pole=None, pole_radius=8.0, extra_stop=None,
                seeds=None, vector_field=None):
    """Sample n_curves integral curves of `field` starting along the base rim."""
    if seeds is None:
        seeds = Fd.rim_seeds(mesh, rim, n_curves, dist, offset_mm=offset_mm)
    if phase:
        seeds = seeds[int(round(phase * n_curves)):] + seeds[:int(round(phase * n_curves))]
    out = []
    for f, p, gdir in seeds:
        d = field.get(f)
        if d is None:
            continue
        d = np.asarray(d, float)
        if np.dot(d, gdir) < 0:
            d = -d
        stop = set(base_faces.tolist())
        if extra_stop is not None:
            stop |= set(int(x) for x in np.where(extra_stop)[0])
        r = Fd.trace(mesh, fld, f, p, d, stop_faces=stop,
                     stop_near=(pole, pole_radius) if pole is not None else None,
                     vector_field=vector_field)
        if r["length"] >= min_len_mm and len(r["points"]) > 3:
            r["seed_face"] = f
            r["seed_point"] = p
            out.append(r)
    return out


# ----------------------------------------------------------------------------
# intersections
# ----------------------------------------------------------------------------
def _seg_intersect(p1, p2, q1, q2, eps=1e-12):
    r = p2 - p1
    s = q2 - q1
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < eps:
        return None
    t = ((q1[0] - p1[0]) * s[1] - (q1[1] - p1[1]) * s[0]) / den
    u = ((q1[0] - p1[0]) * r[1] - (q1[1] - p1[1]) * r[0]) / den
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return t, u
    return None


def curve_face_index(curve):
    idx = {}
    faces = curve["faces"]
    for i in range(len(faces) - 1):
        idx.setdefault(int(faces[i]), []).append(i)
    return idx


def _point_seg_dist(p, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    t = 0.0 if L2 < 1e-12 else float(np.clip((p - a) @ ab / L2, 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def _seg_grid(pts, cell=8.0):
    grid = {}
    for j in range(len(pts) - 1):
        lo = np.floor(np.minimum(pts[j], pts[j + 1]) / cell).astype(int)
        hi = np.floor(np.maximum(pts[j], pts[j + 1]) / cell).astype(int)
        for cx in range(lo[0], hi[0] + 1):
            for cy in range(lo[1], hi[1] + 1):
                for cz in range(lo[2], hi[2] + 1):
                    grid.setdefault((cx, cy, cz), []).append(j)
    return grid


def curve_intersections(mesh, ca, cb, tol=0.8, merge_mm=2.0):
    """Crossings between two surface curves, found in 3D (robust to face splits)."""
    pa = np.asarray(ca["points"], float)
    pb = np.asarray(cb["points"], float)
    if len(pa) < 2 or len(pb) < 2:
        return []
    cell = 8.0
    grid = _seg_grid(pb, cell)
    raw = []
    for i in range(len(pa)):
        p = pa[i]
        key = tuple(np.floor(p / cell).astype(int))
        seen = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if j in seen:
                            continue
                        seen.add(j)
                        d = _point_seg_dist(p, pb[j], pb[j + 1])
                        if d <= tol:
                            raw.append((d, p, j))
    raw.sort(key=lambda x: x[0])
    out = []
    for d, p, j in raw:
        if all(np.linalg.norm(p - q["p3"]) > merge_mm for q in out):
            f, _ = mesh.locate_face(p)
            out.append({"face": f, "p3": p, "ia": 0, "ib": j})
    return out


def build_intersections(mesh, A, B, valid_mask=None):
    """Sparse pair list: for each (i,j) with crossings, the list of hits."""
    pairs = {}
    for i, ca in enumerate(A):
        for j, cb in enumerate(B):
            h = curve_intersections(mesh, ca, cb)
            if valid_mask is not None and h:
                h = [x for x in h if not valid_mask[x["face"]]]
            if h:
                pairs[(i, j)] = h
    return pairs


def trim_masked(curve, mask, min_len_mm=40.0):
    """Keep the longest run of a curve that does not enter an excluded face."""
    faces = np.asarray(curve["faces"], int)
    if len(faces) == 0 or not mask[faces].any():
        return curve
    bad = mask[faces]
    runs, start = [], None
    for i, b in enumerate(bad):
        if not b and start is None:
            start = i
        elif b and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(bad)))
    if not runs:
        return None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    pts = np.asarray(curve["points"])[a:b + 1]
    fcs = faces[a:b]
    bary = np.asarray(curve["bary"])[a:b + 1]
    if len(pts) < 3:
        return None
    L = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if L < min_len_mm:
        return None
    out = dict(curve)
    out.update(points=pts, faces=fcs, bary=bary, length=L)
    return out


# ----------------------------------------------------------------------------
# surface sampling / geodesic distances
# ----------------------------------------------------------------------------
def sample_surface(mesh, n, rng=None, valid_mask=None):
    rng = rng or np.random.default_rng(0)
    w = mesh.face_areas.copy()
    if valid_mask is not None:
        w[valid_mask] = 0.0
    p = w / w.sum()
    faces = rng.choice(mesh.nf, size=n, p=p)
    u = rng.random((n, 2))
    flip = u.sum(axis=1) > 1
    u[flip] = 1 - u[flip]
    pts = []
    for f, (a, b) in zip(faces, u):
        v0, v1, v2 = mesh.V[mesh.F[f]]
        pts.append(v0 + a * (v1 - v0) + b * (v2 - v0))
    return np.array(pts), np.asarray(faces, int)


def distances_to_points(mesh, samples, sample_faces, points, point_faces):
    """Geodesic distance matrix (n_samples, n_points) via vertex Dijkstra."""
    nearest = [int(np.argmin(np.linalg.norm(mesh.V - p, axis=1))) for p in samples]
    D = mesh.geodesic(np.array(nearest))  # (K, nv)
    out = np.zeros((len(samples), len(points)))
    for k, f in enumerate(point_faces):
        out[:, k] = np.min(D[:, mesh.F[f]], axis=1)
    return out


# ----------------------------------------------------------------------------
# ring family: level sets of the geodesic distance to the base
# ----------------------------------------------------------------------------
def isocontour(mesh, vals, level):
    """Extract the iso-contour of a per-vertex scalar field; returns polylines."""
    segs = []
    for f in range(mesh.nf):
        vs = mesh.F[f]
        pts, edges = [], []
        for k in range(3):
            a, b = int(vs[k]), int(vs[(k + 1) % 3])
            va, vb = vals[a] - level, vals[b] - level
            if va * vb < 0:
                t = va / (va - vb)
                pts.append(mesh.V[a] + t * (mesh.V[b] - mesh.V[a]))
                edges.append((a, b))
        if len(pts) == 2:
            segs.append((f, pts[0], pts[1]))

    # chain segments into loops
    key = lambda p: (round(p[0], 5), round(p[1], 5), round(p[2], 5))
    adj = {}
    for i, (f, p, q) in enumerate(segs):
        adj.setdefault(key(p), []).append(i)
        adj.setdefault(key(q), []).append(i)
    used = [False] * len(segs)
    loops = []
    for i in range(len(segs)):
        if used[i]:
            continue
        chain = [i]
        used[i] = True
        f, p, q = segs[i]
        start, end = key(p), key(q)
        cur = end
        while True:
            nxt = [j for j in adj.get(cur, []) if not used[j]]
            if not nxt:
                break
            j = nxt[0]
            used[j] = True
            chain.append(j)
            fj, pj, qj = segs[j]
            cur = key(qj) if key(pj) == cur else key(pj)
            if cur == start:
                break
        pts = [segs[chain[0]][1]]
        for j in chain:
            fj, pj, qj = segs[j]
            pts.append(qj if key(pj) == key(pts[-1]) else pj)
        if len(pts) >= 8:
            loops.append({"pts": np.array(pts),
                          "faces": np.array([segs[j][0] for j in chain], dtype=int)})
    loops.sort(key=lambda L: len(L["pts"]), reverse=True)
    return loops


def _ring_curve(mesh, loop):
    """Wrap an iso-contour loop as a curve (points[i] -> points[i+1] in faces[i])."""
    pts = np.asarray(loop["pts"], float)      # n+1 points, closed
    faces = np.asarray(loop["faces"], int)    # n segments
    n = min(len(faces), len(pts) - 1)
    pts, faces = pts[:n + 1], faces[:n]
    bary = np.array([mesh.barycentric(int(f), p) for p, f in zip(pts, faces)] +
                    [mesh.barycentric(int(faces[-1]), pts[-1])])
    return {"points": pts, "faces": faces, "bary": bary,
            "length": float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))}


def ring_levels_by_geodesic(mesh, curves, u, dist, n_rings, d_lo, d_hi):
    """Pick iso-values of u so that consecutive rings are evenly spaced in mm.

    The harmonic field is used only to guarantee closed cross-sections; its
    spacing is not uniform, so we re-parameterise by the geodesic distance
    sampled along the meridian family.
    """
    us, ds = [], []
    for c in curves:
        for k in range(len(c["points"])):
            f = int(c["faces"][k])
            b = np.asarray(c["bary"][k])
            us.append(float(np.mean(u[mesh.F[f]])))
            ds.append(float(b @ dist[mesh.F[f]]))
    us, ds = np.array(us), np.array(ds)
    order = np.argsort(ds)
    us, ds = us[order], ds[order]
    targets = np.linspace(d_lo, d_hi, n_rings + 2)[1:-1]
    levels = []
    for t in targets:
        i = int(np.searchsorted(ds, t))
        i = min(max(i, 1), len(ds) - 1)
        levels.append(float(np.interp(t, ds[i - 1:i + 1], us[i - 1:i + 1])))
    return sorted(set(levels))


def ring_family(mesh, dist, n_rings=None, d_lo=0.0, d_hi=1.0, min_len_mm=40.0, levels=None):
    """Level sets of `dist` (either n_rings evenly in value, or explicit levels)."""
    out = []
    if levels is None:
        levels = np.linspace(d_lo, d_hi, n_rings + 2)[1:-1]
    for level in levels:
        loops = isocontour(mesh, dist, float(level))
        if not loops:
            continue
        c = _ring_curve(mesh, loops[0])
        if c["length"] >= min_len_mm:
            c["level"] = float(level)
            out.append(c)
    return out


# ----------------------------------------------------------------------------
# ILP stage 1: curve selection
# ----------------------------------------------------------------------------
def select_curves(mesh, A, B, pairs, samples, sample_faces, max_a=14, max_b=14,
                  time_limit=20.0, verbose=False, exact_channels=False,
                  grid=(8, 10, 12, 14, 16, 18, 21, 25, 30, 36, 44, 55, 70, 90)):
    """Choose curve subsets that minimise the worst-case coverage distance.

    Only single-crossing curve pairs are usable as sensing locations.  For a
    radius tau every surface sample should lie within tau of an active pair;
    a slack variable per sample keeps the model feasible when a region simply
    cannot be covered, and the search picks the smallest tau without slack.
    """
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix

    pair_keys = [k for k in pairs if len(pairs[k]) == 1]
    multi_keys = [k for k in pairs if len(pairs[k]) > 1]
    P = len(pair_keys)
    K = len(samples)
    na, nb = len(A), len(B)
    if P == 0:
        raise RuntimeError("no single-crossing curve pairs; check the curve families")

    hit_pts = np.array([pairs[k][0]["p3"] for k in pair_keys])
    hit_faces = np.array([pairs[k][0]["face"] for k in pair_keys])
    D = distances_to_points(mesh, samples, sample_faces, hit_pts, hit_faces)  # K x P

    off_x, off_y, off_z, off_s = 0, na, na + nb, na + nb + P
    nvar = na + nb + P + K

    def build(tau):
        rows, cols, vals, lo, hi = [], [], [], [], []
        r = 0

        def add(coefs, lb, ub):
            nonlocal r
            for c, v in coefs:
                rows.append(r); cols.append(c); vals.append(v)
            lo.append(lb); hi.append(ub)
            r += 1

        for k in range(K):
            near = np.where(D[k] <= tau)[0]
            add([(off_z + p, 1.0) for p in near] + [(off_s + k, 1.0)], 1, np.inf)
        for p, (i, j) in enumerate(pair_keys):
            add([(off_z + p, 1.0), (off_x + i, -1.0)], -np.inf, 0)
            add([(off_z + p, 1.0), (off_y + j, -1.0)], -np.inf, 0)
            add([(off_z + p, -1.0), (off_x + i, 1.0), (off_y + j, 1.0)], -np.inf, 1)
        for (i, j) in multi_keys:
            add([(off_x + i, 1.0), (off_y + j, 1.0)], -np.inf, 1)
        used_a = {i for (i, _) in pair_keys}
        used_b = {j for (_, j) in pair_keys}
        for i in range(na):
            if i not in used_a:
                add([(off_x + i, 1.0)], -np.inf, 0)
        for j in range(nb):
            if j not in used_b:
                add([(off_y + j, 1.0)], -np.inf, 0)
        if exact_channels:
            add([(off_x + i, 1.0) for i in range(na)], max_a, max_a)
            add([(off_y + j, 1.0) for j in range(nb)], max_b, max_b)
        else:
            add([(off_x + i, 1.0) for i in range(na)], -np.inf, max_a)
            add([(off_y + j, 1.0) for j in range(nb)], -np.inf, max_b)

        Amat = lil_matrix((r, nvar))
        for rr, cc, vv in zip(rows, cols, vals):
            Amat[rr, cc] += vv
        cost = np.zeros(nvar)
        cost[off_s:off_s + K] = 1e3
        cost[off_x:off_y] = 0.01
        cost[off_y:off_z] = 0.01
        cost[off_z:off_z + P] = -1e-4
        res = milp(cost, constraints=[LinearConstraint(Amat.tocsr(), np.array(lo), np.array(hi))],
                   integrality=np.ones(nvar), bounds=Bounds(np.zeros(nvar), np.ones(nvar)),
                   options={"time_limit": time_limit, "disp": False})
        if res.x is None:
            return None
        return res

    best = None
    for tau in grid:
        res = build(float(tau))
        if res is None:
            continue
        slack = int(round(res.x[off_s:].sum()))
        if best is None or (slack, tau) < (best[0], best[1]):
            best = (slack, float(tau), res)
        if slack == 0:
            break
    if best is None:
        raise RuntimeError("ILP found no solution; increase n_candidates")

    slack, tau, res = best
    x = np.round(res.x[off_x:off_y]).astype(bool)
    y = np.round(res.x[off_y:off_z]).astype(bool)
    z = np.round(res.x[off_z:off_z + P]).astype(bool)
    active = [pair_keys[p] for p in range(P) if z[p]]
    return {"sel_a": np.where(x)[0], "sel_b": np.where(y)[0],
            "active_pairs": active, "t_max": tau, "uncovered": slack,
            "status": str(res.message), "objective": float(res.fun)}


def select_even(curves, n):
    """Evenly subsample an ordered curve family (seeds are already in order)."""
    if len(curves) <= n:
        return list(range(len(curves)))
    return sorted(set(np.linspace(0, len(curves) - 1, n).round().astype(int).tolist()))


def even_layout(A, B, pairs, n_a, n_b):
    """Pick n_a meridians and n_b rings evenly; keep only single-crossing pairs."""
    ia = select_even(A, n_a)
    ib = select_even(B, n_b)
    active = [(i, j) for (i, j), h in pairs.items() if i in ia and j in ib and len(h) == 1]
    return {"sel_a": np.array(ia), "sel_b": np.array(ib), "active_pairs": active,
            "t_max": float("nan"), "uncovered": 0, "status": "even subsampling"}


# ----------------------------------------------------------------------------
# ILP stage 2: electrode pad placement
# ----------------------------------------------------------------------------
def select_pads(mesh, pairs, active_pairs, d_min, time_limit=60.0, fair=False,
                curves_a=None, curves_b=None, pad_offset=0.0, avoid_pts=None):
    """Place electrode pads: max independent set with a fair per-curve quota.

    With fair=True the solver first maximises the smallest number of pads any
    selected curve receives, then the total number of pads.  This keeps the
    channels balanced instead of starving the curves in dense regions.
    """
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix

    def dir_at(curve, p):
        P = np.asarray(curve["points"], float)
        i = int(np.argmin(np.linalg.norm(P - p, axis=1)))
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        return d / (np.linalg.norm(d) + 1e-12)

    cross_pts, pad_pts, faces, keys = [], [], [], []
    for k in active_pairs:
        i, j = k
        for h in pairs[k]:
            p = np.array(h["p3"], float)
            q = p
            if pad_offset > 0 and curves_a is not None:
                # the pad sits beside the crossing: space the pads, not the crossings
                da = dir_at(curves_a[i], p)
                db = dir_at(curves_b[j], p)
                q = p + 0.5 * (da + db) * pad_offset
            cross_pts.append(p); pad_pts.append(q)
            faces.append(h["face"]); keys.append(k)
    pts = np.array(pad_pts)
    cross_pts = np.array(cross_pts)
    if len(pts) == 0:
        return []

    nearest = [int(np.argmin(np.linalg.norm(mesh.V - p, axis=1))) for p in pts]
    D = mesh.geodesic(np.array(nearest))
    n = len(pts)
    dist = np.zeros((n, n))
    for k in range(n):
        dist[k] = np.min(D[k][mesh.F[faces]], axis=1)

    rows, cols, vals, ub = [], [], [], []
    r = 0
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] < d_min:
                rows += [r, r]; cols += [i, j]; vals += [1.0, 1.0]; ub.append(1.0); r += 1
    # keep clear of the solder pads at the trace ends
    if avoid_pts is not None and len(avoid_pts):
        Avo = np.asarray(avoid_pts, float)
        near_v = [int(np.argmin(np.linalg.norm(mesh.V - p, axis=1))) for p in Avo]
        DA = mesh.geodesic(np.array(near_v))
        for k in range(n):
            dmin = np.min(DA[:, mesh.F[faces[k]]], axis=1)
            for a in range(len(Avo)):
                if dmin[a] < d_min:
                    rows.append(r); cols.append(k); vals.append(1.0); ub.append(0.0); r += 1

    owners = {}
    for idx, (i, j) in enumerate(keys):
        owners.setdefault(("A", i), []).append(idx)
        owners.setdefault(("B", j), []).append(idx)

    nvar = n + 1 if fair else n
    off_m = n
    if fair:
        for _, idxs in owners.items():
            for p in idxs:
                rows.append(r); cols.append(p); vals.append(1.0)
            rows.append(r); cols.append(off_m); vals.append(-1.0)
            ub.append(np.inf); r += 1

    Amat = lil_matrix((r, nvar))
    for rr, cc, vv in zip(rows, cols, vals):
        Amat[rr, cc] += vv
    cons = LinearConstraint(Amat.tocsr(), -np.inf * np.ones(r), np.array(ub)) if r else None

    cost = np.zeros(nvar)
    cost[:n] = -1.0
    if fair:
        cost[off_m] = -1000.0
    lb = np.zeros(nvar); ubx = np.ones(nvar)
    if fair:
        ubx[off_m] = np.inf
    res = milp(cost, constraints=[cons] if cons is not None else [],
               integrality=np.ones(nvar) if not fair else np.r_[np.ones(n), 0.0],
               bounds=Bounds(lb, ubx), options={"time_limit": time_limit})
    if res.x is None:
        return []
    sel = np.round(res.x[:n]).astype(bool)
    return [{"point": cross_pts[i], "pos": pts[i], "face": faces[i], "pair": keys[i]}
            for i in range(n) if sel[i]]


def tube_family(mesh, tm, angles, h_lo, h_hi, n=90, wrap_turns=0.0, mask=None,
                min_len_mm=40.0):
    """Curves at constant (or slowly rotating) angle around the tube axis.

    Unlike field tracing this keeps the angular spacing exactly even at every
    height, which is what makes the crossings look uniform.
    """
    hh = np.linspace(h_lo, h_hi, n)
    out = []
    for th0 in angles:
        pts = []
        for h in hh:
            k = int(np.clip(np.searchsorted(tm.h, h), 0, len(tm.h) - 1))
            th = th0 + wrap_turns * 2 * np.pi * (h - h_lo) / max(h_hi - h_lo, 1e-9)
            p = tm.C[k] + tm.R[k] * (np.cos(th) * tm.N[k] + np.sin(th) * tm.B[k])
            f, b = mesh.locate_face(p)
            pts.append(b[0] * mesh.V[mesh.F[f, 0]] + b[1] * mesh.V[mesh.F[f, 1]]
                       + b[2] * mesh.V[mesh.F[f, 2]])
        pts = np.array(pts)
        fcs, bary = [], []
        for q in pts:
            f, b = mesh.locate_face(q)
            fcs.append(f); bary.append(b)
        cur = {"points": pts, "faces": np.array(fcs, int), "bary": np.array(bary),
               "length": float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))}
        if mask is not None:
            cur = trim_masked(cur, mask, min_len_mm=min_len_mm)
        if cur is not None:
            out.append(cur)
    return out


def seeds_at_angles(mesh, tm, pts, u_level, angles, field, dist):
    """Seeds on a contour, placed at prescribed angles around the tube axis."""
    th, _, _ = tm.project(pts, np.full(len(pts), float(u_level)))
    th = np.mod(th, 2 * np.pi)
    G = Fd.distance_gradient(mesh, dist)
    out = []
    for a in angles:
        a = float(a) % (2 * np.pi)
        d = np.abs(((th - a + np.pi) % (2 * np.pi)) - np.pi)
        i = int(np.argmin(d))
        p = pts[i]
        f, _ = mesh.locate_face(p)
        dd = field.get(f)
        if dd is None:
            continue
        dd = np.asarray(dd, float)
        outv = G[mesh.F[f]].mean(axis=0)
        if np.dot(dd, outv) < 0:
            dd = -dd
        out.append((f, p, dd))
    return out


def free_arc(mesh, tm, mask, u, u_lo=0.45, u_hi=0.60, bins=72):
    """Largest angular range around the tube that contains no excluded faces."""
    f = np.where(mask & (u[mesh.F].mean(axis=1) > u_lo) & (u[mesh.F].mean(axis=1) < u_hi))[0]
    if len(f) == 0:
        return 0.0, 2 * np.pi
    cen = mesh.V[mesh.F[f]].mean(axis=1)
    th, _, _ = tm.project(cen, u[mesh.F[f]].mean(axis=1))
    occ = np.zeros(bins, bool)
    for t in np.mod(th, 2 * np.pi):
        occ[int(t / (2 * np.pi) * bins) % bins] = True
    if occ.all():
        return 0.0, 2 * np.pi
    # largest run of free bins (circular)
    best_len, best_start = 0, 0
    for st in range(bins):
        if occ[st]:
            continue
        ln = 0
        while ln < bins and not occ[(st + ln) % bins]:
            ln += 1
        if ln > best_len:
            best_len, best_start = ln, st
    a0 = best_start / bins * 2 * np.pi
    a1 = a0 + best_len / bins * 2 * np.pi
    return a0, a1


def split_angles(n, theta_dir, front_share=0.7):
    """Seed angles biased towards the front arc (theta_dir +- 90 deg)."""
    k = int(round(n * front_share))
    k = max(1, min(n - 1, k))
    front = theta_dir - np.pi / 2 + np.pi * np.arange(k) / k
    back = theta_dir + np.pi / 2 + np.pi * np.arange(n - k) / max(n - k, 1)
    return np.concatenate([front, back])


def theta_of_dir(tm, dv, k=None):
    """Angle of a world direction in the tube frame at a given cross-section."""
    if k is None:
        k = len(tm.C) // 2
    d = np.asarray(dv, float)
    return float(np.arctan2(np.dot(d, tm.B[k]), np.dot(d, tm.N[k])))


def select_biased(mesh, curves, tm, u, n, theta_dir, front_share=0.7, window_deg=None):
    """Pick n curves, biased towards the front arc, keeping angular order."""
    th = []
    for c in curves:
        # use the mean angle over the whole curve, not just its start, so curves
        # that drift sideways are not counted as if they stayed put
        p = np.asarray(c["points"], float)[::3]
        vi = [int(np.argmin(np.linalg.norm(mesh.V - q, axis=1))) for q in p]
        t, _, _ = tm.project(p, np.array([u[k] for k in vi]))
        th.append(float(np.mod(np.median(t) - theta_dir + np.pi, 2 * np.pi) - np.pi))
    th = np.array(th)
    if window_deg is not None:
        # keep only the curves inside +-window_deg of the front direction
        keep = [i for i in range(len(th)) if abs(th[i]) <= np.radians(window_deg)]
        if len(keep) >= n:
            idx = np.linspace(0, len(keep) - 1, n).round().astype(int)
            return sorted({keep[i] for i in idx})
    order = np.argsort(th)
    front = [i for i in order if abs(th[i]) <= np.pi / 2]
    back = [i for i in order if abs(th[i]) > np.pi / 2]
    k = max(1, min(n - 1, int(round(n * front_share))))
    def pick(pool, m):
        if len(pool) <= m:
            return pool
        idx = np.linspace(0, len(pool) - 1, m).round().astype(int)
        return [pool[i] for i in sorted(set(idx))]
    return sorted(pick(front, k) + pick(back, n - k))


def bend_axis(tm, smooth=21):
    """Smoothed centreline curvature direction (points to the concave side)."""
    from scipy.ndimage import uniform_filter1d
    T, C = tm.T, tm.C
    kap = np.zeros_like(C)
    kap[1:-1] = T[2:] - T[:-2]
    kap -= np.sum(kap * T, axis=1, keepdims=True) * T
    kap = uniform_filter1d(kap, size=smooth, axis=0)
    n = np.linalg.norm(kap, axis=1)
    ok = n > 1e-6
    kap[ok] /= n[ok, None]
    return kap


def curve_side(mesh, curve, tm, u, kap):
    """Median signed distance of a curve from the bend centre (negative = outer)."""
    pts = np.asarray(curve["points"], float)[::3]
    vi = np.array([int(np.argmin(np.linalg.norm(mesh.V - p, axis=1))) for p in pts])
    k = np.clip(np.searchsorted(tm.levels, u[vi]) - 1, 0, len(tm.levels) - 2)
    d = pts - tm.C[k]
    return float(np.median(np.sum(d * kap[k], axis=1)))


def select_outer(mesh, curves, tm, u, n, kap):
    """Pick n curves lying on the outer (convex) side of the bend, evenly in angle."""
    sides = np.array([curve_side(mesh, c, tm, u, kap) for c in curves])
    keep = [i for i in range(len(sides)) if sides[i] < 0]
    if len(keep) < n:
        keep = list(np.argsort(sides)[:n])
    th = []
    for i in keep:
        p = np.asarray(curves[i]["points"], float)[0]
        vi = int(np.argmin(np.linalg.norm(mesh.V - p, axis=1)))
        t, _, _ = tm.project(p[None, :], np.array([u[vi]]))
        th.append(float(t[0] % (2 * np.pi)))
    order = [keep[j] for j in np.argsort(th)]
    if len(order) > n:
        idx = np.linspace(0, len(order) - 1, n).round().astype(int)
        order = [order[i] for i in sorted(set(idx))]
    return sorted(order)


def symmetric_angles(n, centre, step_deg):
    """n angles arranged symmetrically about `centre`."""
    step = np.radians(step_deg)
    k = n // 2
    out = []
    for i in range(k):
        out += [centre - (i + 0.5) * step, centre + (i + 0.5) * step]
    if n % 2:
        out.append(centre)
    return np.array(sorted(out))


def ring_with_tail(mesh, tm, dist, kap, u, level_h, theta_tail, h_lo, n=70):
    """One horizontal ring on the outer side plus a tail down to the base."""
    loops = isocontour(mesh, dist, float(level_h))
    if not loops:
        return None
    pts = loops[0]["pts"]
    vi = np.array([int(np.argmin(np.linalg.norm(mesh.V - p, axis=1))) for p in pts])
    kk = np.clip(np.searchsorted(tm.levels, u[vi]) - 1, 0, len(tm.levels) - 2)
    side = np.sum((pts - tm.C[kk]) * kap[kk], axis=1)
    outer = pts[side < 0]
    if len(outer) < 20:
        return None
    th, _, _ = tm.project(outer, u[vi][side < 0])
    th = np.mod(th, 2 * np.pi)
    # walk the arc from the point nearest the corridor angle
    d = np.abs(((th - theta_tail + np.pi) % (2 * np.pi)) - np.pi)
    i0 = int(np.argmin(d))
    order = np.argsort(((th - th[i0] + np.pi) % (2 * np.pi)))
    arc = outer[order]
    # tail: straight up the corridor at theta_tail
    tail = []
    for h in np.linspace(h_lo, level_h, 30):
        k = int(np.clip(np.searchsorted(tm.h, h), 0, len(tm.h) - 1))
        p = tm.C[k] + tm.R[k] * (np.cos(theta_tail) * tm.N[k] + np.sin(theta_tail) * tm.B[k])
        tail.append(p)
    tail = np.array(tail)
    # the arc starts at the contour point nearest the corridor: drop it so the
    # junction is a single point instead of a jump between two faces
    if len(arc) > 1 and np.linalg.norm(arc[0] - tail[-1]) < 12.0:
        arc = arc[1:]
    pts_all = np.vstack([tail, arc])
    # smooth the ring so it reads as a clean arc instead of a jagged contour
    if len(pts_all) > 12:
        for _ in range(4):
            sm = pts_all.copy()
            sm[1:-1] = 0.5 * pts_all[1:-1] + 0.25 * (pts_all[:-2] + pts_all[2:])
            for i in range(len(sm)):
                f, b = mesh.locate_face(sm[i])
                sm[i] = b[0] * mesh.V[mesh.F[f, 0]] + b[1] * mesh.V[mesh.F[f, 1]] \
                    + b[2] * mesh.V[mesh.F[f, 2]]
            pts_all = sm
    fcs, bary = [], []
    for q in pts_all:
        f, b = mesh.locate_face(q)
        fcs.append(f); bary.append(b)
    L = float(np.sum(np.linalg.norm(np.diff(pts_all, axis=0), axis=1)))
    return {"points": pts_all, "faces": np.array(fcs, int), "bary": np.array(bary), "length": L}


def ring_family(mesh, tm, dist, kap, u, n, h_lo, h_hi, theta_corridor, gap_mm=3.0, mask=None):
    """n rings evenly spaced along the length, each with a tail to the base."""
    out = []
    for i, h in enumerate(np.linspace(h_lo, h_hi, n)):
        # spread the tails over three corridors instead of one bundle
        th_t = theta_corridor + (i % 3) * np.radians(9.0) + (i // 3) * (gap_mm / max(tm.R.mean(), 1e-6))
        c = ring_with_tail(mesh, tm, dist, kap, u, float(h), float(th_t), h_lo)
        if c is None:
            continue
        if mask is not None:
            c = trim_masked(c, mask, min_len_mm=40.0)
        if c is not None:
            out.append(c)
    return out
