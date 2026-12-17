"""Sensing region = convex (outer) side of the bend, minus the no-go zones."""
import numpy as np

import field as Fd
import layout as L
import unwrap as U


def sensing_region(mesh, mask, smooth=6):
    """Boolean face mask of the routable area."""
    base = getattr(mesh, "_base_cache", None)
    bv = None
    if base is None:
        base = Fd.detect_base(mesh)
    bv = np.array(sorted({int(v) for f in base for v in mesh.F[f]}))
    dist = mesh.geodesic(bv).min(axis=0)
    pole = int(np.argmax(dist))
    u = Fd.harmonic_field(mesh, {**{int(v): 0.0 for v in bv}, pole: 1.0})
    tm = U.TubeMap(mesh, u, dist, 90)
    kap = L.bend_axis(tm)
    cen = mesh.V[mesh.F].mean(axis=1)
    um = u[mesh.F].mean(axis=1)
    kk = np.clip(np.searchsorted(tm.levels, um) - 1, 0, len(tm.levels) - 2)
    side = np.sum((cen - tm.C[kk]) * kap[kk], axis=1)
    for _ in range(smooth):
        acc = side.copy(); cnt = np.ones(len(side))
        for f in range(mesh.nf):
            nb = []
            for k2 in range(3):
                nb += [g for g in mesh.edge_faces[mesh.face_edge[f, k2]] if g != f]
            if nb:
                acc[f] = side[f] + sum(side[g] for g in nb)
                cnt[f] = 1 + len(nb)
        side = acc / cnt
    return Fd.largest_component(mesh, (side < 0) & ~mask)
