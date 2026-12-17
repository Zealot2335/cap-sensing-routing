"""Unroll the sensing surface into a 1:1 planar reference map.

The map uses a tube parameterisation: the centreline comes from the centroids
of the harmonic-field level sets, and every surface point is expressed as
(angle around the centreline, arc length along it).  The result is a rectangle
that can be printed and wrapped around the part as an assembly guide.
"""
from __future__ import annotations

import numpy as np

import layout as L


def centreline(mesh, u, dist, n_levels=90, u_lo=0.02, u_hi=0.99):
    """Centroids, radii and mean geodesic height of a stack of cross-sections."""
    from scipy.spatial import cKDTree
    tree = cKDTree(mesh.V)
    levels = np.linspace(u_lo, u_hi, n_levels)
    C, R, H, keep = [], [], [], []
    for lv in levels:
        loops = L.isocontour(mesh, u, float(lv))
        if not loops:
            continue
        pts = loops[0]["pts"]
        c = pts.mean(axis=0)
        C.append(c)
        R.append(float(np.mean(np.linalg.norm(pts - c, axis=1))))
        _, idx = tree.query(pts)
        H.append(float(dist[idx].mean()))
        keep.append(float(lv))
    return np.array(keep), np.array(C), np.array(R), np.array(H)


def frames(C):
    T = np.zeros_like(C)
    T[1:-1] = C[2:] - C[:-2]
    T[0] = C[1] - C[0]
    T[-1] = C[-1] - C[-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    N = np.zeros_like(C)
    a = np.array([1.0, 0, 0]) if abs(T[0][0]) < 0.9 else np.array([0, 1.0, 0])
    N[0] = a - T[0] * np.dot(a, T[0])
    N[0] /= np.linalg.norm(N[0]) + 1e-12
    for k in range(1, len(C)):
        n = N[k - 1] - T[k] * np.dot(N[k - 1], T[k])
        ln = np.linalg.norm(n)
        N[k] = n / ln if ln > 1e-9 else N[k - 1]
    return T, N, np.cross(T, N)


class TubeMap:
    def __init__(self, mesh, u, dist, n_levels=90):
        self.levels, self.C, self.R, self.h = centreline(mesh, u, dist, n_levels)
        self.s = self.h
        self.T, self.N, self.B = frames(self.C)

    def set_reference(self, mesh, u, curve):
        """Use one meridian as the theta=0 line so it stays vertical on the map."""
        pu = curve_u(mesh, u, curve)
        pts = np.asarray(curve["points"], float)
        ref = np.zeros_like(self.C)
        for k, lv in enumerate(self.levels):
            i = int(np.argmin(np.abs(pu - lv)))
            d = pts[i] - self.C[k]
            d = d - self.T[k] * np.dot(d, self.T[k])
            ref[k] = d / (np.linalg.norm(d) + 1e-12)
        self.ref = ref

    def project(self, pts, u_vals):
        """Return (theta [rad], s [mm], R [mm]) for surface points.

        The frame is interpolated between the two bracketing levels so the map
        stays smooth instead of snapping to the nearest cross-section.
        """
        pts = np.atleast_2d(np.asarray(pts, float))
        u_vals = np.atleast_1d(np.asarray(u_vals, float))
        k = np.clip(np.searchsorted(self.levels, u_vals) - 1, 0, len(self.levels) - 2)
        t = np.clip((u_vals - self.levels[k]) /
                    np.maximum(self.levels[k + 1] - self.levels[k], 1e-12), 0, 1)[:, None]
        C = self.C[k] * (1 - t) + self.C[k + 1] * t
        N = self.N[k] * (1 - t) + self.N[k + 1] * t
        B = self.B[k] * (1 - t) + self.B[k + 1] * t
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-12
        R = self.R[k] * (1 - t[:, 0]) + self.R[k + 1] * t[:, 0]
        d = pts - C
        d = d - np.sum(d * (self.T[k] * (1 - t) + self.T[k + 1] * t), axis=1, keepdims=True) * \
            (self.T[k] * (1 - t) + self.T[k + 1] * t)
        if getattr(self, "ref", None) is not None:
            r = self.ref[k] * (1 - t) + self.ref[k + 1] * t
            r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-12
            T = self.T[k] * (1 - t) + self.T[k + 1] * t
            th = np.arctan2(np.sum(np.cross(r, d) * T, axis=1), np.sum(r * d, axis=1))
        else:
            th = np.arctan2(np.sum(d * B, axis=1), np.sum(d * N, axis=1))
        h = self.h[k] * (1 - t[:, 0]) + self.h[k + 1] * t[:, 0]
        return th, h, R

    def to_xy(self, th, s, R, seam=0.0):
        return ((th - seam) % (2 * np.pi)) * R, s


def curve_u(mesh, u, curve):
    """Harmonic value sampled at each point of a curve."""
    return u[mesh.F[np.asarray(curve["faces"], int)]].mean(axis=1)


def datum_angle(tm, mesh, u, mask):
    """Angle of the mounting-face direction in the tube frame (a visible datum)."""
    f = np.where(mask & (u[mesh.F].mean(axis=1) > 0.6))[0]
    if len(f) == 0:
        f = np.where(mask)[0]
    if len(f) == 0:
        return None
    c = mesh.V[mesh.F[f]].reshape(-1, 3).mean(axis=0)
    k = int(np.clip(np.searchsorted(tm.levels, float(u[mesh.F[f]].mean())), 0, len(tm.levels) - 1))
    d = c - tm.C[k]
    return float(np.arctan2(np.dot(d, tm.B[k]), np.dot(d, tm.N[k])))


def choose_seam(tm, mesh, curves, u, n_try=240):
    """Seam angle that cuts the fewest trace segments."""
    thetas = []
    for c in curves:
        th, _, _ = tm.project(c["points"], curve_u(mesh, u, c))
        thetas.append(th)
    best, best_n = 0.0, None
    for t in np.linspace(-np.pi, np.pi, n_try, endpoint=False):
        n = 0
        for th in thetas:
            a = (th + t + np.pi) % (2 * np.pi) - np.pi
            n += int((np.abs(np.diff(a)) > np.pi).sum())
        if best_n is None or n < best_n:
            best, best_n = t, n
    return best
