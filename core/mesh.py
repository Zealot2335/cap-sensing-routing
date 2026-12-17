"""Mesh loading, cleaning and intrinsic geometry utilities.

All lengths are in millimetres internally.
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# basic mesh container
# ----------------------------------------------------------------------------
class Mesh:
    """Triangle mesh with the adjacency / frame data the routing pipeline needs."""

    def __init__(self, V, F):
        self.V = np.asarray(V, dtype=float)
        self.F = np.asarray(F, dtype=np.int32)
        self._build()

    # -- construction --------------------------------------------------------
    def _build(self):
        V, F = self.V, self.F
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=1) / 2.0
        area[area < 1e-12] = 1e-12
        self.face_areas = area
        self.face_normals = n / (2.0 * area[:, None])

        # unique undirected edges + face->edge map
        E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        key = np.sort(E, axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        self.E = uniq
        self.E_len = np.linalg.norm(V[uniq[:, 0]] - V[uniq[:, 1]], axis=1)
        self.face_edge = inv.reshape(3, -1).T  # (F,3) -> edge id

        # edge -> adjacent faces (up to 2)
        ne = len(uniq)
        self.edge_faces = [[] for _ in range(ne)]
        for fi in range(len(F)):
            for k in range(3):
                self.edge_faces[self.face_edge[fi, k]].append(fi)
        self.is_boundary_edge = np.array([len(x) < 2 for x in self.edge_faces])

        # vertex -> incident faces
        self.vertex_faces = [[] for _ in range(len(V))]
        for fi in range(len(F)):
            for v in F[fi]:
                self.vertex_faces[v].append(fi)

        # vertex normals
        vn = np.zeros_like(V)
        for k in range(3):
            np.add.at(vn, F[:, k], self.face_normals * self.face_areas[:, None])
        ln = np.linalg.norm(vn, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1.0
        self.vertex_normals = vn / ln

    # -- convenience ---------------------------------------------------------
    @property
    def nv(self):
        return len(self.V)

    @property
    def nf(self):
        return len(self.F)

    def face_frame(self, f):
        """Orthonormal 2D frame (e1, e2, n) of face f."""
        V, F = self.V, self.F
        v0, v1, v2 = V[F[f]]
        e1 = v1 - v0
        e1 /= np.linalg.norm(e1) + 1e-20
        n = self.face_normals[f]
        e2 = np.cross(n, e1)
        e2 /= np.linalg.norm(e2) + 1e-20
        return v0, e1, e2, n

    def to2d(self, f, pts):
        """Project 3D points (assumed near face f) into face f's 2D frame."""
        v0, e1, e2, _ = self.face_frame(f)
        d = np.atleast_2d(pts) - v0
        return np.stack([d @ e1, d @ e2], axis=1)

    def to3d(self, f, pts2d):
        v0, e1, e2, _ = self.face_frame(f)
        p = np.atleast_2d(pts2d)
        return v0 + p[:, :1] * e1 + p[:, 1:2] * e2

    def barycentric(self, f, p):
        v0, v1, v2 = self.V[self.F[f]]
        T = np.array([[v1[0] - v0[0], v2[0] - v0[0]],
                      [v1[1] - v0[1], v2[1] - v0[1]],
                      [v1[2] - v0[2], v2[2] - v0[2]]])
        rhs = np.asarray(p) - v0
        u, *_ = np.linalg.lstsq(T, rhs, rcond=None)
        return np.array([1.0 - u[0] - u[1], u[0], u[1]])

    def locate_face(self, p, candidates=None):
        """Face whose triangle contains p (closest by barycentric tolerance)."""
        idx = self.vertex_faces if candidates is None else None
        if candidates is None:
            d = np.linalg.norm(self.V - np.asarray(p), axis=1)
            v = int(np.argmin(d))
            candidates = self.vertex_faces[v]
        best, best_b = None, None
        for f in candidates:
            b = self.barycentric(f, p)
            if b.min() > -1e-9:
                return f, b
            score = -b.min()
            if best_b is None or score < best_b:
                best, best_b = f, score
        return best, self.barycentric(best, p)

    # -- geodesics -----------------------------------------------------------
    def geodesic(self, sources, target_vertices=None):
        """Exact graph geodesic distance (Dijkstra over mesh edges).

        Returns (len(sources), nv) array of distances.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        ne = len(self.E)
        rows = np.concatenate([self.E[:, 0], self.E[:, 1]])
        cols = np.concatenate([self.E[:, 1], self.E[:, 0]])
        vals = np.concatenate([self.E_len, self.E_len])
        W = coo_matrix((vals, (rows, cols)), shape=(self.nv, self.nv)).tocsr()
        D = dijkstra(W, directed=False, indices=np.atleast_1d(sources))
        return D

    def point_geodesic(self, src_vertex, points, faces):
        """Approximate geodesic distance from one vertex to points inside faces."""
        D = self.geodesic([src_vertex])[0]
        out = []
        for p, f in zip(points, faces):
            b = self.barycentric(f, p)
            out.append(np.dot(b, D[self.F[f]]))
        return np.array(out)

    def dist_to_set(self, vertex_set, points, faces):
        """Geodesic distance from a vertex set to arbitrary surface points."""
        D = self.geodesic(list(vertex_set))
        Dm = D.min(axis=0)
        out = []
        for p, f in zip(points, faces):
            b = self.barycentric(f, p)
            out.append(np.dot(b, Dm[self.F[f]]))
        return np.array(out)


# ----------------------------------------------------------------------------
# cleaning helpers
# ----------------------------------------------------------------------------
def _boundary_loops(V, F):
    he = set()
    for tri in F:
        for k in range(3):
            he.add((int(tri[k]), int(tri[(k + 1) % 3])))
    bnd = [(u, v) for (u, v) in he if (v, u) not in he]
    nxt = {}
    for u, v in bnd:
        nxt.setdefault(u, []).append(v)
    loops, used = [], set()
    for u0, v0 in bnd:
        if (u0, v0) in used:
            continue
        loop = [u0]
        u, v = u0, v0
        ok = True
        while True:
            used.add((u, v))
            loop.append(v)
            if v == u0:
                break
            cand = [w for w in nxt.get(v, []) if (v, w) not in used]
            if not cand:
                ok = False
                break
            u, v = v, cand[0]
        if ok and len(loop) >= 4:
            loops.append(loop[:-1])
    return loops


def fill_holes(V, F):
    """Close every boundary loop with a centroid fan (orientation preserved)."""
    V = np.asarray(V, float).copy()
    F = np.asarray(F, np.int32).copy()
    loops = _boundary_loops(V, F)
    if not loops:
        return V, F
    new_v, new_f = [V], [F]
    offset = len(V)
    for loop in loops:
        c = V[loop].mean(axis=0)
        ci = offset + len(new_v) - 1
        tris = []
        n = len(loop)
        for i in range(n):
            u, v = loop[i], loop[(i + 1) % n]
            tris.append([v, u, ci])  # reverse winding: hole sits outside the face
        new_v.append(c[None, :])
        new_f.append(np.array(tris, np.int32))
    return np.vstack(new_v), np.vstack(new_f)


def clean(V, F, verbose=True):
    """Merge duplicates, drop degenerate faces, keep the largest component."""
    import trimesh

    m = trimesh.Trimesh(vertices=V, faces=F, process=True)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        parts.sort(key=lambda x: len(x.faces), reverse=True)
        if verbose:
            print(f"  [clean] {len(parts)} components, keeping {len(parts[0].faces)} faces")
        m = parts[0]
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int32)


def boundary_edge_count(V, F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return int((cnt == 1).sum())


def euler_number(V, F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ne = len(np.unique(e, axis=0))
    return int(len(V) - ne + len(F))
