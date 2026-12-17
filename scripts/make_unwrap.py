"""Draw the 1:1 unrolled reference map of the routed surface.

    python make_unwrap.py            # needs outputs/cache_*.npz from run_demo
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "core"))
import mesh as M
import field as Fd
import layout as L
import unwrap as U


HERE = _ROOT
OUT = os.path.join(HERE, "outputs")


def main():
    d = np.load(os.path.join(HERE, "data", "fr3_link5.npz"))
    mesh = M.Mesh(d["V"], d["F"])
    c = np.load(os.path.join(OUT, "cache_curves.npz"), allow_pickle=True)
    lay = np.load(os.path.join(OUT, "cache_layout.npz"), allow_pickle=True)
    A, B, mask = list(c["A"]), list(c["B"]), c["mask"]
    base = c["base"]
    bv = np.array(sorted({int(v) for f in base for v in mesh.F[f]}))
    dist = mesh.geodesic(bv).min(axis=0)
    pole = int(np.argmax(dist))
    u = Fd.harmonic_field(mesh, {**{int(v): 0.0 for v in bv}, pole: 1.0})

    sa = [int(i) for i in lay["sel_a"]]
    sb = [int(j) for j in lay["sel_b"]]
    curves = [A[i] for i in sa] + [B[j] for j in sb]
    pads = lay["pad_pts"]

    tm = U.TubeMap(mesh, u, dist, 90)
    tm.set_reference(mesh, u, A[sa[0]])   # Tx00 becomes the theta = 0 meridian
    seam = 0.0
    if seam is None:
        seam = U.choose_seam(tm, mesh, curves, u)

    fig_w = 2 * np.pi * float(np.percentile(tm.R, 98)) + 20
    h0 = 70.0
    fig_h = float(tm.h.max() - h0) + 20
    fig, ax = plt.subplots(figsize=(fig_w / 25.4, fig_h / 25.4), dpi=150)

    # excluded areas
    mf = np.where(mask)[0][::2]
    if len(mf):
        cen = mesh.V[mesh.F[mf]].mean(axis=1)
        um = u[mesh.F[mf]].mean(axis=1)
        th, s, R = tm.project(cen, um)
        X, Y = tm.to_xy(th, s, R, seam)
        Y = Y - h0
        ax.scatter(X, Y, s=6, c=(0.95, 0.62, 0.25), alpha=0.5, linewidths=0)

    # traces, split exactly where they cross the seam
    for k, cur in enumerate(curves):
        th, s, R = tm.project(cur["points"], U.curve_u(mesh, u, cur))
        a = (th - seam) % (2 * np.pi)
        X, Y = a * R, s - h0
        col = (0.86, 0.20, 0.14) if k < len(sa) else (0.12, 0.42, 0.85)
        brk = np.where(np.abs(np.diff(a)) > np.pi)[0]
        start = 0
        for b in list(brk) + [len(X) - 1]:
            if b > start:
                ax.plot(X[start:b + 1], Y[start:b + 1], color=col, lw=1.0,
                        solid_capstyle="round")
            start = b + 1
        if len(X) > 3:
            name = f"Tx{sa[k]:02d}" if k < len(sa) else f"Rx{sb[k-len(sa)]:02d}"
            ax.annotate(name, (X[0], Y[0]), fontsize=4, color=col,
                        xytext=(2, -2), textcoords="offset points")

    if len(pads):
        uu = []
        for p in pads:
            v = int(np.argmin(np.linalg.norm(mesh.V - p, axis=1)))
            uu.append(u[v])
        thp, sp, Rp = tm.project(pads, np.array(uu))
        Xp, Yp = tm.to_xy(thp, sp, Rp, seam)
        for x, y in zip(Xp, Yp):
            ax.add_patch(Circle((x, y), 2.0, facecolor="white", edgecolor=(0.15, 0.15, 0.15),
                                lw=0.6, zorder=5))

    ax.set_xlim(0, fig_w - 20)
    ax.set_ylim(0, fig_h - 20)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, fig_w, 50))
    ax.set_yticks(np.arange(0, fig_h, 50))
    ax.grid(color=(0.85, 0.85, 0.85), lw=0.4, zorder=0)
    ax.axvline(0.5, color=(0.1, 0.5, 0.1), lw=0.8, ls="--")
    ax.axvline(fig_w - 20.5, color=(0.1, 0.5, 0.1), lw=0.8, ls="--")
    ax.set_xlabel("circumference [mm]   (both edges = the datum meridian, pointing at the mounting face)")
    ax.set_ylabel("height above the wiring edge [mm]")
    ax.set_title(f"unrolled routing map  |  {len(sa)} Tx (red) + {len(sb)} Rx (blue), "
                 f"{len(pads)} pads  |  print at 100% and wrap around the part", fontsize=7)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "unwrap_map.svg"))
    fig.savefig(os.path.join(OUT, "unwrap_map.png"), dpi=150)
    print(f"map {fig_w:.0f} x {fig_h:.0f} mm, seam at {np.degrees(seam):.0f} deg")
    print("wrote outputs/unwrap_map.svg / .png")


if __name__ == "__main__":
    main()
