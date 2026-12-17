"""Discrete trivial connections (Crane et al. 2010) and intrinsic curve tracing."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


# ----------------------------------------------------------------------------
# small 3D helpers
# ----------------------------------------------------------------------------
def rotate_about(v, axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / (np.linalg.norm(axis) + 1e-20)
    c, s = np.cos(ang), np.sin(ang)
    return (v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1 - c))


def tangent_basis(n):
    n = n / (np.linalg.norm(n) + 1e-20)
    a = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(a, n)) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1) + 1e-20
    t2 = np.cross(n, t1)
    return t1, t2


# ----------------------------------------------------------------------------
# trivial connection
# ----------------------------------------------------------------------------
class ConnectionField:
    """A discrete trivial connection with prescribed singularity indices.

    theta[e] is the connection angle on the dual edge crossing mesh edge e,
    oriented from the lower-indexed adjacent face to the higher one.
    """

    def __init__(self, mesh, singularities, eps=1e-8):
        self.mesh = mesh
        self.k = dict(singularities)
        self.eps = eps
        self._angle_defect()
        self._build_incidence()
        self._solve()
        self._calibrate()

    # -- geometry ------------------------------------------------------------
    def _angle_defect(self):
        m = self.mesh
        V, F = m.V, m.F
        ang = np.zeros(m.nv)
        for k in range(3):
            v = F[:, k]
            a = V[F[:, (k + 1) % 3]] - V[v]
            b = V[F[:, (k + 2) % 3]] - V[v]
            a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-20
            b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-20
            np.add.at(ang, v, np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1)))
        self.angle_sum = ang
        self.defect = 2 * np.pi - ang

    def _fan_order(self, v):
        """Incident faces of v ordered counter-clockwise in the tangent plane."""
        cache = self.__dict__.setdefault("_fan_cache", {})
        if v in cache:
            return cache[v]
        order = self._fan_order_uncached(v)
        cache[v] = order
        return order

    def _fan_order_uncached(self, v):
        m = self.mesh
        faces = m.vertex_faces[v]
        if len(faces) < 3:
            return faces
        n = m.vertex_normals[v]
        t1, t2 = tangent_basis(n)
        p = m.V[v]
        keys = []
        for f in faces:
            c = m.V[m.F[f]].mean(axis=0) - p
            c = c - n * np.dot(c, n)
            keys.append(np.arctan2(np.dot(c, t2), np.dot(c, t1)))
        order = np.argsort(keys)
        return [faces[i] for i in order]

    def _build_incidence(self):
        m = self.mesh
        ne = len(m.E)
        self.ref_face = np.full(ne, -1, dtype=int)
        rows, cols, vals = [], [], []
        for e in range(ne):
            fs = m.edge_faces[e]
            if len(fs) != 2:
                continue
            f0, f1 = min(fs), max(fs)
            self.ref_face[e] = f0
            # is f0 -> f1 counter-clockwise around each endpoint?
            for v in m.E[e]:
                fan = self._fan_order(v)
                if f0 not in fan or f1 not in fan:
                    continue
                i0, i1 = fan.index(f0), fan.index(f1)
                s = 1.0 if (i1 - i0) % len(fan) == 1 else -1.0
                rows.append(v)
                cols.append(e)
                vals.append(s)
        self.A = coo_matrix((vals, (rows, cols)), shape=(m.nv, ne)).tocsr()

    def _solve(self):
        m = self.mesh
        b = np.zeros(m.nv)
        for v, kv in self.k.items():
            b[v] += 2 * np.pi * kv
        b -= self.defect
        # closed mesh: sum(b) must vanish (Gauss-Bonnet); report otherwise
        self.gauss_bonnet_residual = float(b.sum())
        L = (self.A @ self.A.T).tocsr()
        # pin one vertex to fix the constant nullspace
        n = m.nv
        keep = np.arange(1, n)
        from scipy.sparse import eye as speye
        Lp = L[keep][:, keep] + self.eps * speye(n - 1, format="csr")
        x = np.zeros(n)
        x[1:] = spsolve(Lp.tocsc(), b[1:])
        self.potential = x
        self.theta = np.asarray(self.A.T @ x).ravel()

    # -- transport -----------------------------------------------------------
    def _geo_rotation(self, f, g, e):
        """Signed rotation about the shared edge that unfolds g into f's plane."""
        m = self.mesh
        a, b = m.E[e]
        fv = m.F[f]
        # orient the axis as the half-edge of f
        if (fv[0] == a and fv[1] == b) or (fv[1] == a and fv[2] == b) or (fv[2] == a and fv[0] == b):
            axis = m.V[b] - m.V[a]
        else:
            axis = m.V[a] - m.V[b]
        axis = axis / (np.linalg.norm(axis) + 1e-20)
        nf, ng = m.face_normals[f], m.face_normals[g]
        ang = np.arctan2(np.dot(np.cross(nf, ng), axis), np.clip(np.dot(nf, ng), -1, 1))
        return axis, ang

    def transport(self, d, f, g, e):
        """Parallel-transport tangent direction d from face f to face g."""
        m = self.mesh
        axis, ang = self._geo_rotation(f, g, e)
        d1 = rotate_about(d, axis, self.geo_sign * ang)
        ng = m.face_normals[g]
        d1 = d1 - ng * np.dot(d1, ng)
        d1 /= np.linalg.norm(d1) + 1e-20
        s = 1.0 if f == self.ref_face[e] else -1.0
        d2 = rotate_about(d1, ng, self.theta_sign * s * self.theta[e])
        d2 = d2 - ng * np.dot(d2, ng)
        return d2 / (np.linalg.norm(d2) + 1e-20)

    def holonomy(self, v, d0=None, with_theta=True):
        """Signed rotation of a tangent vector transported once around vertex v."""
        m = self.mesh
        fan = self._fan_order(v)
        n = len(fan)
        n0 = m.face_normals[fan[0]]
        t1, t2 = tangent_basis(n0)
        if d0 is None:
            d0 = t1
        d0 = np.asarray(d0, float)
        d0 = d0 - n0 * np.dot(d0, n0)
        d0 /= np.linalg.norm(d0) + 1e-20
        d = d0.copy()
        for i in range(n):
            f, g = fan[i], fan[(i + 1) % n]
            e = None
            for k in range(3):
                ee = m.face_edge[f, k]
                if g in m.edge_faces[ee]:
                    e = ee
                    break
            if e is None:
                continue
            if not with_theta:
                axis, ang = self._geo_rotation(f, g, e)
                d = rotate_about(d, axis, self.geo_sign * ang)
                d = d - m.face_normals[g] * np.dot(d, m.face_normals[g])
                d /= np.linalg.norm(d) + 1e-20
            else:
                d = self.transport(d, f, g, e)
        d = d - n0 * np.dot(d, n0)
        return float(np.arctan2(np.dot(d, t2), np.dot(d, t1)) -
                     np.arctan2(np.dot(d0, t2), np.dot(d0, t1)))

    def _calibrate(self):
        """Fix the two sign conventions by checking discrete Gauss-Bonnet."""
        m = self.mesh
        self.geo_sign, self.theta_sign = 1.0, 1.0
        cand = [v for v in range(m.nv) if len(m.vertex_faces[v]) >= 3][:400]
        if not cand:
            return
        # 1) with theta switched off, holonomy must equal the angle defect
        def wrap(a):
            return float(np.angle(np.exp(1j * a)))

        err = []
        for s in (1.0, -1.0):
            self.geo_sign = s
            e = np.mean([abs(wrap(self.holonomy(v, with_theta=False) - self.defect[v]))
                         for v in cand])
            err.append(e)
        self.geo_sign = 1.0 if err[0] <= err[1] else -1.0
        # 2) full holonomy must equal 2*pi*k
        err = []
        for s in (1.0, -1.0):
            self.theta_sign = s
            e = []
            for v in cand:
                target = 2 * np.pi * self.k.get(v, 0)
                e.append(abs(wrap(self.holonomy(v) - target)))
            err.append(np.mean(e))
        self.theta_sign = 1.0 if err[0] <= err[1] else -1.0
        self.holonomy_error = float(min(err))


# ----------------------------------------------------------------------------
# global direction field
# ----------------------------------------------------------------------------
def global_field(fld, ref_face=0, ref_dir=None):
    """Propagate one tangent direction over the whole mesh with the connection.

    The result is a single-valued vector field: any two integral curves of it
    are disjoint, which is what the sensor layout needs.
    """
    mesh = fld.mesh
    if ref_dir is None:
        n = mesh.face_normals[ref_face]
        ref_dir, _ = tangent_basis(n)
    ref_dir = ref_dir - mesh.face_normals[ref_face] * np.dot(ref_dir, mesh.face_normals[ref_face])
    ref_dir /= np.linalg.norm(ref_dir) + 1e-20
    field = {ref_face: ref_dir}
    stack = [ref_face]
    while stack:
        f = stack.pop()
        for k in range(3):
            e = mesh.face_edge[f, k]
            for g in mesh.edge_faces[e]:
                if g == f or g in field:
                    continue
                field[g] = fld.transport(field[f], f, g, e)
                stack.append(g)
    return field


def rotate_field(mesh, field, angle_rad):
    """Rotate every face direction by a constant angle inside its tangent plane."""
    out = {}
    for f, d in field.items():
        n = mesh.face_normals[f]
        out[f] = rotate_about(d, n, angle_rad)
    return out


# ----------------------------------------------------------------------------
# curve tracing
# ----------------------------------------------------------------------------
def _exit_edge(mesh, f, p2, d2, eps=1e-9):
    """First edge of face f hit by the ray p2 + t*d2 (t>0)."""
    tri = mesh.to2d(f, mesh.V[mesh.F[f]])
    best = None
    for k in range(3):
        a, b = tri[k], tri[(k + 1) % 3]
        seg = b - a
        den = d2[0] * (-seg[1]) - d2[1] * (-seg[0])
        if abs(den) < 1e-14:
            continue
        rhs = a - p2
        t = (rhs[0] * (-seg[1]) - rhs[1] * (-seg[0])) / den
        s = (d2[0] * rhs[1] - d2[1] * rhs[0]) / den
        if t > eps and -1e-9 <= s <= 1 + 1e-9:
            if best is None or t < best[0]:
                best = (t, k, s)
    return best


def trace(mesh, field, face, point, direction, stop_vertices=None, stop_faces=None,
          max_steps=6000, max_length=None, stop_near=None, vector_field=None):
    """Trace an integral curve of the connection field.

    Returns dict with 'points' (N,3), 'faces' (N,), 'bary' (N,3), 'length'.
    """
    p = np.asarray(point, float)
    d = np.asarray(direction, float)
    d = d - mesh.face_normals[face] * np.dot(d, mesh.face_normals[face])
    d /= np.linalg.norm(d) + 1e-20

    pts, fcs, bary = [p], [face], [mesh.barycentric(face, p)]
    length = 0.0
    f = face
    stop_vertices = set() if stop_vertices is None else set(stop_vertices)
    stop_faces = set() if stop_faces is None else set(stop_faces)

    for _ in range(max_steps):
        p2 = mesh.to2d(f, p)[0]
        v0, e1, e2, n = mesh.face_frame(f)
        d2 = np.array([np.dot(d, e1), np.dot(d, e2)])
        d2 /= np.linalg.norm(d2) + 1e-20
        hit = _exit_edge(mesh, f, p2, d2)
        if hit is None:
            break
        t, k, s = hit
        q2 = p2 + t * d2
        q = mesh.to3d(f, q2)[0]
        e = mesh.face_edge[f, k]

        # terminate when we run into a vertex (singularity / corner)
        if s < 1e-6 or s > 1 - 1e-6:
            vhit = mesh.F[f, (k + 1) % 3] if s > 0.5 else mesh.F[f, k]
            pts.append(q); fcs.append(f); bary.append(mesh.barycentric(f, q))
            if vhit in stop_vertices:
                break
            # otherwise stop anyway: crossing exactly through a vertex is ill-defined
            break

        if stop_near is not None:
            vstop, rstop = stop_near
            if np.linalg.norm(q - mesh.V[vstop]) < rstop:
                pts.append(q); fcs.append(f); bary.append(mesh.barycentric(f, q))
                break
        nf = [x for x in mesh.edge_faces[e] if x != f]
        if not nf:
            pts.append(q); fcs.append(f); bary.append(mesh.barycentric(f, q))
            break
        g = nf[0]
        length += float(np.linalg.norm(q - p))
        pts.append(q); fcs.append(f); bary.append(mesh.barycentric(f, q))
        if g in stop_faces:
            break
        if max_length is not None and length > max_length:
            break
        if vector_field is not None:
            nd = vector_field.get(g)
            if nd is None:
                break
            nd = np.asarray(nd, float)
            nd = nd - mesh.face_normals[g] * np.dot(nd, mesh.face_normals[g])
            if np.dot(nd, d) < 0:
                nd = -nd
            d = nd / (np.linalg.norm(nd) + 1e-20)
        else:
            d = field.transport(d, f, g, e)
        p, f = q, g

    return {
        "points": np.array(pts),
        "faces": np.array(fcs, dtype=int),
        "bary": np.array(bary),
        "length": length,
    }


# ----------------------------------------------------------------------------
# base region / seeds
# ----------------------------------------------------------------------------
def detect_base(mesh, up=(0, 0, 1), normal_tol_deg=40.0, max_dist_mm=None, seed_face=None):
    """Grow the non-sensing base region from the lowest downward-facing face."""
    up = np.asarray(up, float)
    up /= np.linalg.norm(up)
    if seed_face is None:
        down = mesh.face_normals @ up
        cent = mesh.V[mesh.F].mean(axis=1) @ up
        cand = np.where(down < -0.75)[0]
        if len(cand) == 0:
            cand = np.arange(mesh.nf)
        seed_face = int(cand[np.argmin(cent[cand])])
    n0 = mesh.face_normals[seed_face]
    tol = np.cos(np.radians(normal_tol_deg))
    faces = {seed_face}
    stack = [seed_face]
    while stack:
        f = stack.pop()
        for k in range(3):
            e = mesh.face_edge[f, k]
            for g in mesh.edge_faces[e]:
                if g != f and g not in faces and np.dot(mesh.face_normals[g], n0) > tol:
                    faces.add(g)
                    stack.append(g)
    faces = sorted(faces)
    if max_dist_mm is not None:
        D = mesh.geodesic(list({int(v) for f in faces for v in mesh.F[f]}))
        Dm = D.min(axis=0)
        faces = [f for f in faces if Dm[mesh.F[f]].mean() <= max_dist_mm]
    return np.array(faces, dtype=int)


def region_boundary(mesh, faces):
    """Ordered vertex loop bounding a face region (largest loop if several)."""
    fset = set(int(f) for f in faces)
    bverts = {}
    for f in fset:
        for k in range(3):
            e = mesh.face_edge[f, k]
            others = [g for g in mesh.edge_faces[e] if g not in fset]
            if others:
                a, b = int(mesh.F[f, k]), int(mesh.F[f, (k + 1) % 3])
                bverts[(a, b)] = True
    # chain directed boundary edges
    nxt = {}
    for (a, b) in bverts:
        if (b, a) in bverts:
            continue
        nxt.setdefault(a, []).append(b)
    loops = []
    used = set()
    for a0 in list(nxt):
        for b0 in nxt[a0]:
            if (a0, b0) in used:
                continue
            loop = [a0]
            a, b = a0, b0
            while True:
                used.add((a, b))
                loop.append(b)
                if b == a0:
                    break
                cand = [x for x in nxt.get(b, []) if (b, x) not in used]
                if not cand:
                    loop = None
                    break
                a, b = b, cand[0]
            if loop and len(loop) > 3:
                loops.append(loop[:-1])
    if not loops:
        return np.array([], dtype=int)
    loops.sort(key=len, reverse=True)
    return np.array(loops[0], dtype=int)


def distance_gradient(mesh, dist):
    """Tangent-plane direction of increasing distance at each vertex."""
    G = np.zeros_like(mesh.V)
    cnt = np.zeros(mesh.nv)
    for e in range(len(mesh.E)):
        a, b = mesh.E[e]
        G[a] += (dist[b] - dist[a]) * (mesh.V[b] - mesh.V[a]) / (mesh.E_len[e] ** 2 + 1e-20)
        G[b] += (dist[a] - dist[b]) * (mesh.V[a] - mesh.V[b]) / (mesh.E_len[e] ** 2 + 1e-20)
        cnt[a] += 1
        cnt[b] += 1
    cnt[cnt == 0] = 1
    G /= cnt[:, None]
    return G


def rim_seeds(mesh, loop, n_seeds, dist, offset_mm=2.0):
    """n_seeds points evenly spaced along a boundary loop, pushed slightly inward.

    Returns list of (face, point3d, outward_direction).
    """
    P = mesh.V[loop]
    seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    G = distance_gradient(mesh, dist)
    seeds = []
    for i in range(n_seeds):
        s = (i + 0.5) * total / n_seeds
        j = int(np.searchsorted(cum, s) - 1)
        j = max(0, min(j, len(loop) - 1))
        t = (s - cum[j]) / (seg[j] + 1e-12)
        a, b = loop[j], loop[(j + 1) % len(loop)]
        p = mesh.V[a] * (1 - t) + mesh.V[b] * t
        # inward normal of the region boundary (towards the sensing surface)
        n = mesh.vertex_normals[a] * (1 - t) + mesh.vertex_normals[b] * t
        n /= np.linalg.norm(n) + 1e-20
        # push the seed a little into the sensing region
        gdir = G[a] * (1 - t) + G[b] * t
        gdir = gdir - n * np.dot(gdir, n)
        gdir /= np.linalg.norm(gdir) + 1e-20
        p2 = p + gdir * offset_mm
        f, _ = mesh.locate_face(p2)
        seeds.append((f, p2, gdir))
    return seeds


# ----------------------------------------------------------------------------
# exclusion regions (mounting faces, wiring margin)
# ----------------------------------------------------------------------------
def flat_patches(mesh, angle_tol_deg=3.0, max_radius_mm=80.0, min_area_mm2=1200.0,
                 max_planarity_mm=1.5):
    """Find large flat patches (mounting flanges) and return their face lists."""
    tol = np.cos(np.radians(angle_tol_deg))
    visited = np.zeros(mesh.nf, bool)
    patches = []
    for seed in range(mesh.nf):
        if visited[seed]:
            continue
        n0 = mesh.face_normals[seed]
        faces = [seed]
        visited[seed] = True
        stack = [seed]
        while stack:
            f = stack.pop()
            for k in range(3):
                for g in mesh.edge_faces[mesh.face_edge[f, k]]:
                    if not visited[g] and np.dot(mesh.face_normals[g], n0) > tol:
                        # limit the growth radius so a cylinder cannot creep
                        c = mesh.V[mesh.F[g]].mean(axis=0) - mesh.V[mesh.F[seed]].mean(axis=0)
                        if np.linalg.norm(c) <= max_radius_mm:
                            visited[g] = True
                            faces.append(g)
                            stack.append(g)
        faces = np.array(faces, int)
        area = mesh.face_areas[faces].sum()
        if area < min_area_mm2:
            continue
        pts = mesh.V[mesh.F[faces]].reshape(-1, 3)
        c = pts.mean(axis=0)
        n = n0 / (np.linalg.norm(n0) + 1e-12)
        planarity = np.abs((pts - c) @ n).max()
        if planarity <= max_planarity_mm:
            patches.append({"faces": faces, "area": float(area),
                            "normal": n, "centre": c, "planarity": float(planarity)})
    patches.sort(key=lambda p: -p["area"])
    return patches


def exclusion_mask(mesh, base_faces, dist, margin_mm=5.0, exclude_mounting=True,
                   angle_tol_deg=3.0, expand_mm=0.0):
    """Faces where no trace or pad may go.

    = base region + a `margin_mm` geodesic band above it (wiring corridor)
      + large flat patches that are not the base itself (mounting flanges).
    """
    mask = np.zeros(mesh.nf, bool)
    mask[base_faces] = True
    if margin_mm > 0:
        dv = np.min(dist[mesh.F], axis=1)
        mask |= dv < margin_mm
    patches = []
    if exclude_mounting:
        base_set = set(int(f) for f in base_faces)
        for p in flat_patches(mesh, angle_tol_deg=angle_tol_deg):
            if len(base_set & set(int(f) for f in p["faces"])) > 0.5 * len(p["faces"]):
                continue  # this is the base itself
            mask[p["faces"]] = True
            if expand_mm > 0:
                # grow the exclusion over the whole boss the flange sits on
                src = np.unique(mesh.F[p["faces"]].ravel())
                D = mesh.geodesic(src).min(axis=0)
                mask |= D[mesh.F].min(axis=1) < expand_mm
            patches.append(p)
    return mask, patches


# ----------------------------------------------------------------------------
# harmonic field (level sets encircle the part)
# ----------------------------------------------------------------------------
def cotan_laplacian(mesh):
    """Sparse cotangent Laplacian (positive semi-definite)."""
    from scipy.sparse import coo_matrix
    V, F = mesh.V, mesh.F
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        # angle at the opposite vertex o
        a = V[i] - V[o]
        b = V[j] - V[o]
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        dot = np.sum(a * b, axis=1)
        cot = dot / np.maximum(cross, 1e-12)
        w = 0.5 * cot
        rows += [i, j, i, j]
        cols += [j, i, i, j]
        vals += [-w, -w, w, w]
    L = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(mesh.nv, mesh.nv)).tocsr()
    return L


def harmonic_field(mesh, fixed):
    """Solve Laplace's equation with Dirichlet constraints (dict vertex -> value)."""
    from scipy.sparse.linalg import spsolve
    from scipy.sparse import eye as _eye
    L = cotan_laplacian(mesh)
    n = mesh.nv
    idx = np.array(sorted(fixed))
    val = np.array([fixed[v] for v in idx], float)
    free = np.setdiff1d(np.arange(n), idx)
    A = L[free][:, free].tocsc()
    rhs = -(L[free][:, idx] @ val)
    u = np.zeros(n)
    u[idx] = val
    u[free] = spsolve(A + 1e-9 * _eye(len(free), format="csc"), rhs)
    return u


# ----------------------------------------------------------------------------
# helical field: gradient of the harmonic field + a rotation around the part
# ----------------------------------------------------------------------------
def face_gradient(mesh, u):
    """Per-face gradient of a vertex scalar field, projected into the face plane."""
    V, F = mesh.V, mesh.F
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    u0, u1, u2 = u[F[:, 0]], u[F[:, 1]], u[F[:, 2]]
    a11 = np.sum(e1 * e1, axis=1)
    a12 = np.sum(e1 * e2, axis=1)
    a22 = np.sum(e2 * e2, axis=1)
    b1, b2 = u1 - u0, u2 - u0
    det = a11 * a22 - a12 * a12
    det[np.abs(det) < 1e-18] = 1e-18
    ca = (b1 * a22 - b2 * a12) / det
    cb = (b2 * a11 - b1 * a12) / det
    g = ca[:, None] * e1 + cb[:, None] * e2
    n = mesh.face_normals
    g = g - n * np.sum(g * n, axis=1, keepdims=True)
    return g


def helical_field(mesh, u, angle_deg=55.0):
    """Tangent direction that spirals around the part while advancing along u."""
    g = face_gradient(mesh, u)
    gn = np.linalg.norm(g, axis=1)
    ok = gn > 1e-12
    g[ok] /= gn[ok, None]
    around = np.cross(mesh.face_normals, g)
    an = np.linalg.norm(around, axis=1)
    ok2 = an > 1e-12
    around[ok2] /= an[ok2, None]
    a = np.radians(angle_deg)
    d = np.cos(a) * g + np.sin(a) * around
    dn = np.linalg.norm(d, axis=1)
    dn[dn < 1e-12] = 1.0
    d /= dn[:, None]
    return {f: d[f] for f in range(mesh.nf)}


def largest_component(mesh, face_mask):
    """Keep only the biggest connected patch of a face mask (removes speckles)."""
    mask = np.asarray(face_mask, bool).copy()
    seen = np.zeros(mesh.nf, bool)
    best = None
    for f in range(mesh.nf):
        if not mask[f] or seen[f]:
            continue
        comp, stack = [], [f]
        seen[f] = True
        while stack:
            g = stack.pop()
            comp.append(g)
            for k in range(3):
                for h in mesh.edge_faces[mesh.face_edge[g, k]]:
                    if mask[h] and not seen[h]:
                        seen[h] = True
                        stack.append(h)
        if best is None or len(comp) > len(best):
            best = comp
    out = np.zeros(mesh.nf, bool)
    if best:
        out[best] = True
    return out

def radial_ref(mesh, pole):
    """A face touching the pole plus a direction pointing away from it."""
    f0 = mesh.vertex_faces[pole][0]
    c = mesh.V[mesh.F[f0]].mean(axis=0)
    n = mesh.face_normals[f0]
    d = c - mesh.V[pole]
    d = d - n * np.dot(d, n)
    return f0, d / (np.linalg.norm(d) + 1e-12)
