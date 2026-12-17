"""Turn an arbitrary CAD / scan mesh into a clean genus-0 surface for routing.

    python core/prepare_mesh.py input.obj -o data/my_part.npz --smooth 60 --faces 20000

The pipeline needs a single closed, orientable, manifold surface with roughly
uniform triangles.  If the input is already closed it is repaired in place;
otherwise we fall back to voxel remeshing (slow).
"""
import argparse
import os
import sys

import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh as M


def load_any(path):
    obj = trimesh.load(path)
    if isinstance(obj, trimesh.Scene):
        obj = obj.to_geometry()
    return obj


def prepare(path, pitch_mm=3.0, smooth_iter=60, taubin_iter=15, target_faces=20000,
            unit=1.0, force_voxel=False):
    m = load_any(path)
    m.apply_scale(unit)  # bring the file into millimetres
    print(f"input: {len(m.vertices)} vertices, {len(m.faces)} faces, "
          f"watertight={m.is_watertight}, euler={m.euler_number}")

    # 1. direct repair first (fast, keeps the real surface)
    V, F = M.clean(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))
    V, F = M.fill_holes(V, F)
    V, F = M.clean(V, F)
    mm = trimesh.Trimesh(V, F)
    mm.fix_normals()
    print(f"after repair: {len(mm.faces)} faces, watertight={mm.is_watertight}, "
          f"euler={mm.euler_number}")

    # 2. only fall back to voxel remeshing if the mesh is still not a closed surface
    if force_voxel or not mm.is_watertight or mm.euler_number != 2:
        print("voxel remeshing (slow for dense meshes)...")
        vg = m.voxelized(pitch=pitch_mm / 1000.0).fill()
        mat = vg.matrix
        for _ in range(2):
            mat = ndimage.binary_closing(mat, structure=np.ones((3, 3, 3)))
            mat = ndimage.binary_fill_holes(mat)
        v, f, _, _ = measure.marching_cubes(mat.astype(np.float32), level=0.5,
                                            spacing=(pitch_mm / 1000.0,) * 3)
        v = (v + vg.transform[:3, 3]) * 1000.0
        mm = trimesh.Trimesh(v, f, process=True)

    if taubin_iter:
        trimesh.smoothing.filter_taubin(mm, lamb=0.5, nu=0.53, iterations=taubin_iter)
    if smooth_iter:
        trimesh.smoothing.filter_laplacian(mm, lamb=0.5, iterations=smooth_iter)

    if len(mm.faces) > target_faces:
        from fast_simplification import simplify
        v2, f2 = simplify(np.asarray(mm.vertices), np.asarray(mm.faces),
                          target_count=int(target_faces))
        mm = trimesh.Trimesh(v2, f2, process=False)

    V, F = M.clean(np.asarray(mm.vertices, float), np.asarray(mm.faces, np.int32))
    V, F = M.fill_holes(V, F)
    V, F = M.clean(V, F)
    out = trimesh.Trimesh(V, F)
    out.fix_normals()
    print(f"output: {len(out.vertices)} vertices, {len(out.faces)} faces, "
          f"watertight={out.is_watertight}, euler={out.euler_number}, "
          f"extents={np.round(out.extents, 1)} mm")
    if out.euler_number != 2:
        print("WARNING: the surface is not genus 0 - the routing pipeline assumes genus 0.")
    return np.asarray(out.vertices), np.asarray(out.faces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default="data/part.npz")
    ap.add_argument("--pitch", type=float, default=3.0, help="voxel size in mm")
    ap.add_argument("--smooth", type=int, default=60, help="Laplacian iterations")
    ap.add_argument("--taubin", type=int, default=15)
    ap.add_argument("--faces", type=int, default=20000)
    ap.add_argument("--force-voxel", action="store_true",
                    help="always voxel-remesh, even if the input is already closed")
    ap.add_argument("--unit", type=float, default=1.0,
                    help="scale factor applied to the file (e.g. 1000 for metres, 0.001 for microns)")
    a = ap.parse_args()
    V, F = prepare(a.input, a.pitch, a.smooth, a.taubin, a.faces, a.unit, a.force_voxel)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    np.savez(a.output, V=V, F=F)
    print("saved", a.output)


if __name__ == "__main__":
    main()
