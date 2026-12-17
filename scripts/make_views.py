"""Render labelled 3D views so each cut piece can be matched to its place."""
import os
import sys

import numpy as np
import trimesh

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "core"))
import mesh as M
import viewer3d as V3

HERE = _ROOT
OUT = os.path.join(HERE, "outputs")


def point_at(curve, frac):
    pts = np.asarray(curve["points"], float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = frac * cum[-1]
    i = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(pts) - 2))
    t = (s - cum[i]) / (seg[i] + 1e-9)
    return pts[i] + t * (pts[i + 1] - pts[i])


def spread_labels(curves, min_sep=26.0):
    """Pick a point on each curve that stays away from the labels already placed."""
    chosen = []
    for cur in curves:
        best, best_d = None, -1
        for frac in np.linspace(0.18, 0.82, 17):
            p = point_at(cur, frac)
            d = min([np.linalg.norm(p - q) for q in chosen], default=1e9)
            if d > best_d:
                best_d, best = d, p
        chosen.append(best)
    return chosen


def main():
    d = np.load(os.path.join(HERE, "data", "fr3_link5.npz"))
    mesh = M.Mesh(d["V"], d["F"])
    tm = trimesh.Trimesh(mesh.V, mesh.F)
    c = np.load(os.path.join(OUT, "cache_curves.npz"), allow_pickle=True)
    lay = np.load(os.path.join(OUT, "cache_layout.npz"), allow_pickle=True)
    A, B, mask = list(c["A"]), list(c["B"]), c["mask"]
    sa = [int(i) for i in lay["sel_a"]]
    sb = [int(j) for j in lay["sel_b"]]
    pads = lay["pad_pts"]

    curves = [B[j] for j in sb] + [A[i] for i in sa]
    spots = spread_labels(curves)
    lines, colors, labels = [], [], []
    for n, j in enumerate(sb, 1):
        lines.append(B[j]["points"]); colors.append((0.12, 0.42, 0.85))
    for n, i in enumerate(sa, 1):
        lines.append(A[i]["points"]); colors.append((0.86, 0.20, 0.14))
    for n in range(len(sb)):
        labels.append((f"Rx{n+1:02d}", spots[n], (0.05, 0.20, 0.60)))
    for n in range(len(sa)):
        labels.append((f"Tx{n+1:02d}", spots[len(sb) + n], (0.55, 0.10, 0.05)))

    views = [(35, 10, "front"), (125, 10, "right"), (215, 10, "back"), (305, 10, "left")]
    for az, el, name in views:
        V3.render(tm, os.path.join(OUT, f"label_{name}.png"), size=(1000, 1000),
                  azim=az, elev=el, lines=lines, line_colors=colors, line_width=3.2,
                  points=pads, point_radius=3, highlight=mask,
                  highlight_color=(0.95, 0.55, 0.15), labels=labels,
                  title=f"{name}: {len(sa)} Tx (red) + {len(sb)} Rx (blue)")
        print("wrote", f"label_{name}.png")


if __name__ == "__main__":
    main()
