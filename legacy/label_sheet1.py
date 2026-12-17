"""Rebuild sheet 1 and render it with large piece numbers for identification."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Circle
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh as M
import layout as L
import pipeline as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")


def main():
    d = np.load(os.path.join(HERE, "data", "fr3_link5.npz"))
    mesh = M.Mesh(d["V"], d["F"])
    c = np.load(os.path.join(OUT, "cache_curves.npz"), allow_pickle=True)
    lay = np.load(os.path.join(OUT, "cache_layout.npz"), allow_pickle=True)
    A, B, mask = list(c["A"]), list(c["B"]), c["mask"]
    sa = [int(i) for i in lay["sel_a"]]
    sb = [int(j) for j in lay["sel_b"]]

    pairs = L.build_intersections(mesh, A, B, valid_mask=mask)
    pads = np.asarray(lay["pad_pts"], float)

    shapes, names, label_pts, leads = [], [], [], []

    def add(curve, pts_, marks, base_name, lead):
        pieces = P.Fab.build_stencils(mesh, curve, pad_pts=pts_, landmark_pts=marks,
                                      width_mm=2.5, pad_r=3.0, landmark_r=1.0,
                                      end_pad_r=3.0, max_size=200.0, lead_mm=lead,
                                      pad_offset_mm=6.0)
        for k, (shp, lp, is_lead) in enumerate(pieces):
            suffix = "" if len(pieces) == 1 else chr(ord("a") + k)
            shapes.append(shp); names.append(base_name + suffix)
            label_pts.append(lp); leads.append(is_lead)

    for n, j in enumerate(sb, 1):
        cross = [h["p3"] for (ii, jj), hs in pairs.items() if jj == j for h in hs]
        padp = [p for p in cross if len(pads) and np.min(np.linalg.norm(pads - p, axis=1)) < 0.5]
        add(B[j], padp, cross, f"Rx{n:02d}", 45.0)
    for n, i in enumerate(sa, 1):
        cross = [h["p3"] for (ii, jj), hs in pairs.items() if ii == i for h in hs]
        padp = [p for p in cross if len(pads) and np.min(np.linalg.norm(pads - p, axis=1)) < 0.5]
        add(A[i], padp, cross, f"Tx{n:02d}", 30.0)

    # lay the pieces out in rows (no packer) so every number is legible
    order = sorted(range(len(shapes)), key=lambda i: names[i])
    rows, cur, cur_w = [], [], 0.0
    MAXW = 900.0
    for i in order:
        b = shapes[i].bounds
        w = b[2] - b[0]; h = b[3] - b[1]
        if cur and cur_w + w > MAXW:
            rows.append(cur); cur, cur_w = [], 0.0
        cur.append(i); cur_w += w + 15
    if cur:
        rows.append(cur)

    placed, y = [], 20.0
    for row in rows:
        x = 20.0; hmax = 0
        for i in row:
            b = shapes[i].bounds
            placed.append((i, np.array([x - b[0], y - b[1]])))
            x += (b[2] - b[0]) + 15
            hmax = max(hmax, b[3] - b[1])
        y += hmax + 25
    W = MAXW + 40; H = y + 10

    fig, ax = plt.subplots(figsize=(W / 25.4 * 1.6, H / 25.4 * 1.6), dpi=150)
    for i, off in placed:
        shp = shapes[i]
        geoms = [shp] if shp.geom_type == "Polygon" else list(shp.geoms)
        for poly in geoms:
            v = np.asarray(poly.exterior.coords) + off
            ax.add_patch(PathPatch(Path(v, [Path.MOVETO] + [Path.LINETO] * (len(v) - 2) + [Path.CLOSEPOLY]),
                                   facecolor=(0.85, 0.65, 0.30), edgecolor="k", lw=0.4))
        lp = np.asarray(label_pts[i], float) + off
        col = "#8a1a10" if names[i].startswith("Tx") else "#123f8a"
        ax.text(lp[0], lp[1], names[i], fontsize=11, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        if leads[i]:
            ax.add_patch(Circle(lp, 6.0, fill=False, ec="#d62728", lw=1.1))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"all {len(shapes)} pieces — red ring = solder end", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "sheet1_labeled.png"), dpi=150, bbox_inches="tight")
    print("wrote sheet1_labeled.png", len(shapes))
