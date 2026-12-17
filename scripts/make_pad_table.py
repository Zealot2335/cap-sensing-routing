"""Write pad_positions.csv: polar coordinates of every electrode pad.

height_mm = geodesic distance above the wiring band
angle_deg / arc_mm = position around the part, measured from the first Tx trace
"""
import csv
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "core"))

import mesh as M
import field as Fd
import layout as L
import unwrap as U
from config import CFG

HERE = _ROOT
OUT = os.path.join(HERE, "outputs")


def main():
    d = np.load(os.path.join(HERE, "data", "fr3_link5.npz"))
    mesh = M.Mesh(d["V"], d["F"])
    c = np.load(os.path.join(OUT, "cache_curves.npz"), allow_pickle=True)
    lay = np.load(os.path.join(OUT, "cache_layout.npz"), allow_pickle=True)
    A, B, mask = list(c["A"]), list(c["B"]), c["mask"]
    sa = [int(i) for i in lay["sel_a"]]
    sb = [int(j) for j in lay["sel_b"]]

    base = c["base"]
    bv = np.array(sorted({int(v) for f in base for v in mesh.F[f]}))
    dist = mesh.geodesic(bv).min(axis=0)
    pole = int(np.argmax(dist))
    u = Fd.harmonic_field(mesh, {**{int(v): 0.0 for v in bv}, pole: 1.0})
    tm = U.TubeMap(mesh, u, dist, 90)
    tm.set_reference(mesh, u, A[sa[0]])

    pairs = L.build_intersections(mesh, A, B, valid_mask=mask)
    pads = np.asarray(lay["pad_pts"], float)
    active = [tuple(k) for k in lay["active"]]

    rows = []
    for n, p in enumerate(pads, 1):
        best = min(((float(np.linalg.norm(h["p3"] - p)), k) for k in active for h in pairs[k]))
        i, j = best[1]
        vi = int(np.argmin(np.linalg.norm(mesh.V - p, axis=1)))
        th, _, R = tm.project(p[None, :], np.array([u[vi]]))
        rows.append(dict(pad=f"P{n:03d}", tx=f"Tx{sa.index(i)+1:02d}", rx=f"Rx{sb.index(j)+1:02d}",
                         height_mm=round(float(dist[vi] - CFG["wiring_margin"]), 1),
                         angle_deg=round(float(np.degrees(th[0]) % 360), 1),
                         arc_mm=round(float(th[0] % (2 * np.pi)) * float(R[0]), 1)))
    rows.sort(key=lambda r: (r["height_mm"], r["angle_deg"]))
    path = os.path.join(OUT, "pad_positions.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["pad", "tx", "rx", "height_mm", "angle_deg", "arc_mm"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path}: {len(rows)} pads")


if __name__ == "__main__":
    main()
