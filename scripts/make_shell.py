"""Build a perforated shell that wraps the routing region.

The shell is an offset copy of the sensing surface; every electrode pad becomes
a through-hole, so the printed shell can be laid over the real part and used as
a drilling / placement mask.
"""
import os
import sys

import numpy as np
import trimesh

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "core"))
import mesh as M
import field as Fd
import layout as L
from config import CFG
from region import sensing_region
import unwrap as U

HERE = _ROOT
OUT = os.path.join(HERE, "outputs")


def main(offset_mm=None, hole_margin=None, pad_r=None):
    offset_mm = CFG['shell_offset'] if offset_mm is None else offset_mm
    hole_margin = CFG['shell_hole_margin'] if hole_margin is None else hole_margin
    pad_r = CFG['pad_r'] if pad_r is None else pad_r
    d = np.load(os.path.join(HERE, "data", "fr3_link5.npz"))
    mesh = M.Mesh(d["V"], d["F"])
    c = np.load(os.path.join(OUT, "cache_curves.npz"), allow_pickle=True)
    lay = np.load(os.path.join(OUT, "cache_layout.npz"), allow_pickle=True)
    mask = c["mask"]

    region = sensing_region(mesh, mask)
    fi = np.where(region)[0]
    F2 = mesh.F[fi]
    uniq, inv = np.unique(F2, return_inverse=True)
    V2 = mesh.V[uniq]
    F2 = inv.reshape(-1, 3)
    N2 = mesh.vertex_normals[uniq]

    # a closed, printable shell: outer skin at +offset, inner skin 1 mm below
    thick = CFG['shell_thick']
    Vo = V2 + N2 * offset_mm
    Vi = V2 + N2 * (offset_mm - thick)
    E = np.vstack([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]])
    key = np.sort(E, axis=1)
    uE, invE, cntE = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = uE[cntE == 1]
    n = len(V2)
    tris = []
    for a, b in bnd:
        tris.append([a, b, b + n])
        tris.append([a, b + n, a + n])
    tris = np.array(tris, int)
    V = np.vstack([Vo, Vi])
    F = np.vstack([F2, F2[:, ::-1] + n, tris])
    sub = trimesh.Trimesh(V, F, process=False)
    sub.merge_vertices()
    trimesh.repair.fix_normals(sub)
    print("shell solid:", len(sub.faces), "faces, watertight", sub.is_watertight)

    pads = np.asarray(lay["pad_pts"], float)
    # cut true round holes along the surface normal with a boolean difference
    from scipy.spatial import cKDTree
    tree = cKDTree(mesh.V)
    cyls = []
    for p in pads:
        _, vi = tree.query(p)
        n = mesh.vertex_normals[vi]
        c = trimesh.creation.cylinder(radius=pad_r + hole_margin, height=14.0, sections=48)
        T = trimesh.geometry.align_vectors([0, 0, 1], n)
        c.apply_transform(T)
        c.apply_translation(p)
        cyls.append(c)
    cutter = trimesh.util.concatenate(cyls)
    shell = trimesh.boolean.difference([sub, cutter], engine="manifold")
    shell.merge_vertices()

    path = os.path.join(OUT, "shell.stl")
    shell.export(path)
    print(f"shell: {len(shell.faces)} faces, {len(pads)} holes, offset {offset_mm} mm -> {path}")
    print(f"bounds {np.round(shell.bounds, 1).tolist()}")

    import viewer3d as V3
    V3.render(shell, os.path.join(OUT, "shell_preview.png"), size=(900, 900),
              azim=35, elev=10, base_color=(0.75, 0.78, 0.84),
              points=pads, point_radius=2,
              title=f"shell ({offset_mm} mm offset) with {len(pads)} round holes")


if __name__ == "__main__":
    main()
