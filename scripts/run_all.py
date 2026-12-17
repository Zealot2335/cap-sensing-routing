"""Run the routing pipeline on the FR3 lower-arm demo mesh.

The pipeline is split into three resumable stages because the ILP can take a
minute or two:

    python run_demo.py build      # sample curves + trivial connection
    python run_demo.py optimise   # intersections + the two ILP stages
    python run_demo.py export     # stencils, SVG, renders, metrics
    python run_demo.py all        # everything (may take several minutes)
"""
import os
import sys
import json
import time

import numpy as np
import trimesh

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "core"))
import mesh as M
import field as Fd
import layout as L
import fabricate as Fab
import unwrap as U
import viewer3d as V3


HERE = _ROOT
OUT = os.path.join(HERE, "outputs")
CACHE_CURVES = os.path.join(OUT, "cache_curves.npz")
CACHE_LAYOUT = os.path.join(OUT, "cache_layout.npz")

from config import CFG


def load_mesh():
    d = np.load(os.path.join(HERE, "data", "fr3_link5.npz"))
    return M.Mesh(d["V"], d["F"])


def build():
    os.makedirs(OUT, exist_ok=True)
    mesh = load_mesh()
    t0 = time.time()
    base = Fd.detect_base(mesh)
    rim = Fd.region_boundary(mesh, base)
    bverts = np.array(sorted({int(v) for f in base for v in mesh.F[f]}))
    dist = mesh.geodesic(bverts).min(axis=0)
    pole = int(np.argmax(dist))
    centre = int(bverts[np.argmin(dist[bverts])])
    fld = Fd.ConnectionField(mesh, {centre: 1, pole: 1})
    mask, patches = Fd.exclusion_mask(mesh, base, dist, margin_mm=CFG["wiring_margin"],
                                      exclude_mounting=CFG["exclude_mounting"],
                                      expand_mm=CFG["mounting_expand"])
    if CFG.get("bottom_exclude"):
        low = dist[mesh.F].mean(axis=1) < CFG["bottom_exclude"]
        mask |= low
        print(f"bottom bulb excluded below {CFG['bottom_exclude']:.0f} mm")
    if CFG.get("one_sided"):
        dv = np.array(CFG["sense_dir"], float); dv /= np.linalg.norm(dv)
        cen = mesh.V[mesh.F].mean(axis=1)
        proj = cen @ dv
        cut = np.median(proj[~mask]) if (~mask).any() else np.median(proj)
        mask |= proj < cut
        print(f"one-sided routing: keeping the half facing {np.round(dv,2)}")
    print(f"excluded {int(mask.sum())} faces ({100*mask.mean():.0f}% of surface): "
          f"base + {CFG['wiring_margin']:.0f} mm wiring band, {len(patches)} flat mounting faces")
    for p in patches:
        print(f"   mounting face: area {p['area']:.0f} mm2, normal {np.round(p['normal'],2)}")
    u = Fd.harmonic_field(mesh, {**{int(v): 0.0 for v in bverts}, int(pole): 1.0})
    # seed on a harmonic contour (it goes all the way round, so no seed falls
    # into the no-go band and gets dropped)
    tm0 = U.TubeMap(mesh, u, dist, 90)
    lvl = float(tm0.levels[int(np.argmin(np.abs(tm0.h - (max(CFG["wiring_margin"], CFG.get("bottom_exclude", 0)) + 25.0))))])
    f0, ref = Fd.radial_ref(mesh, pole)
    fA = Fd.global_field(fld, ref_face=f0, ref_dir=ref)
    seeds = L.contour_seeds(mesh, u, lvl, CFG["n_candidates"], fA, dist)
    A = L.make_family(mesh, fld, fA, rim, dist, CFG["n_candidates"], base,
                      offset_mm=CFG["wiring_margin"] + 6.0, pole=pole, extra_stop=mask,
                      seeds=seeds)
    hfield = Fd.helical_field(mesh, u, CFG["helix_deg"])
    if CFG.get("method") == "rings":
        kap0 = L.bend_axis(tm0)
        th_outer = L.theta_of_dir(tm0, kap0[len(kap0) // 2]) + np.pi
        B = L.ring_family(mesh, tm0, dist, kap0, u, CFG["max_sense"],
                          max(CFG["wiring_margin"], CFG["bottom_exclude"]) + 15.0,
                          float(dist.max()) * 0.95, th_outer - np.pi / 2,
                          gap_mm=3.0, mask=mask)
    else:
        seedsB = L.contour_seeds(mesh, u, lvl, CFG["n_candidates"], hfield, dist, phase=0.5)
        B = L.make_family(mesh, fld, hfield, rim, dist, CFG["n_candidates"], base,
                          offset_mm=CFG["wiring_margin"] + 6.0, pole=pole, extra_stop=mask,
                          seeds=seedsB, vector_field=hfield)
    print(f"mesh {mesh.nv} v / {mesh.nf} f; base {len(base)} faces; pole {pole}")
    print(f"holonomy residual {fld.holonomy_error:.2e} rad")
    print(f"candidates: {len(A)} drive, {len(B)} sense  ({time.time()-t0:.0f}s)")
    np.savez(CACHE_CURVES, A=np.array(A, dtype=object), B=np.array(B, dtype=object),
             base=base, rim=rim, dist=dist, pole=pole, centre=centre, mask=mask)


def optimise():
    mesh = load_mesh()
    c = np.load(CACHE_CURVES, allow_pickle=True)
    A, B = list(c["A"]), list(c["B"])
    t0 = time.time()
    mask = c["mask"]
    bv_o = np.array(sorted({int(v) for f in c["base"] for v in mesh.F[f]}))
    dist = mesh.geodesic(bv_o).min(axis=0)
    u = Fd.harmonic_field(mesh, {**{int(v): 0.0 for v in bv_o}, int(c["pole"]): 1.0})
    pairs = L.build_intersections(mesh, A, B, valid_mask=mask)
    print(f"intersections: {len(pairs)} pairs, "
          f"{sum(len(v) for v in pairs.values())} crossings ({time.time()-t0:.0f}s)")
    samples, sf = L.sample_surface(mesh, CFG["coverage_samples"], valid_mask=mask)
    print(f"coverage samples in sensing region: {len(samples)}")
    if CFG.get("method") == "rings":
        tm_b = U.TubeMap(mesh, u, dist, 90)
        kap = L.bend_axis(tm_b)
        sa = L.select_outer(mesh, A, tm_b, u, CFG["max_drive"], kap)
        sel = {"sel_a": np.array(sa), "sel_b": np.arange(len(B)),
               "t_max": float("nan"), "uncovered": 0, "status": "rings"}
        sel["active_pairs"] = [(int(i), int(j)) for (i, j), h in pairs.items()
                               if int(i) in sel["sel_a"] and int(j) in sel["sel_b"] and len(h) == 1]
    elif CFG.get("method") == "outer":
        tm_b = U.TubeMap(mesh, u, dist, 90)
        kap = L.bend_axis(tm_b)
        sel = {"sel_a": np.array(L.select_outer(mesh, A, tm_b, u, CFG["max_drive"], kap)),
               "sel_b": np.array(L.select_outer(mesh, B, tm_b, u, CFG["max_sense"], kap)),
               "t_max": float("nan"), "uncovered": 0, "status": "outer"}
        sel["active_pairs"] = [(int(i), int(j)) for (i, j), h in pairs.items()
                               if int(i) in sel["sel_a"] and int(j) in sel["sel_b"] and len(h) == 1]
    elif CFG.get("method") == "biased":
        dv = np.array(CFG["sense_dir"], float); dv /= np.linalg.norm(dv)
        tm_b = U.TubeMap(mesh, u, dist, 90)
        th_dir = L.theta_of_dir(tm_b, dv)
        sel = {"sel_a": np.array(L.select_biased(mesh, A, tm_b, u, CFG["max_drive"],
                                                 th_dir, CFG["front_share"], CFG["window_deg"])),
               "sel_b": np.array(L.select_biased(mesh, B, tm_b, u, CFG["max_sense"],
                                                 th_dir, CFG["front_share"], CFG["window_deg"])),
               "t_max": float("nan"), "uncovered": 0, "status": "biased"}
        sel["active_pairs"] = [(int(i), int(j)) for (i, j), h in pairs.items()
                               if int(i) in sel["sel_a"] and int(j) in sel["sel_b"] and len(h) == 1]
    elif CFG.get("method") == "manual":
        sel = L.even_layout(A, B, pairs, CFG["max_drive"], CFG["max_sense"])
        sel["sel_a"] = np.array(CFG["manual_tx"])
        sel["sel_b"] = np.array(CFG["manual_rx"])
        sel["active_pairs"] = [(int(i), int(j)) for (i, j), h in pairs.items()
                               if int(i) in CFG["manual_tx"] and int(j) in CFG["manual_rx"]
                               and len(h) == 1]
    elif CFG.get("method", "even") == "ilp":
        sel = L.select_curves(mesh, A, B, pairs, samples, sf, max_a=CFG["max_drive"],
                              max_b=CFG["max_sense"], time_limit=CFG["ilp_time"],
                              verbose=False, exact_channels=True)
    else:
        sel = L.even_layout(A, B, pairs, CFG["max_drive"], CFG["max_sense"])
    print(f"stage 1: {len(sel['sel_a'])} + {len(sel['sel_b'])} curves, "
          f"{len(sel['active_pairs'])} crossings ({time.time()-t0:.0f}s) [{sel['status']}]")
    tips = []
    for tag, S, idx, lead in (("Tx", A, [int(i) for i in sel["sel_a"]], CFG["lead_mm_tx"]),
                              ("Rx", B, [int(j) for j in sel["sel_b"]], CFG["lead_mm_rx"])):
        for i in idx:
            P = np.asarray(S[i]["points"], float)
            d0 = P[0] - P[min(4, len(P) - 1)]
            d0 /= np.linalg.norm(d0) + 1e-12
            # the whole lead must stay clear, not just its tip
            for t in np.linspace(0.0, 1.0, 7):
                tips.append(P[0] + d0 * lead * t)
            # keep pads away from the free end of the trace as well
            tips.append(P[-1])
            tips.append(P[-1] + (P[-1] - P[-min(4, len(P) - 1)]) * 0.5)
    pads = L.select_pads(mesh, pairs, sel["active_pairs"], CFG["pad_d_min"], time_limit=40.0,
                         curves_a=A, curves_b=B, pad_offset=CFG["pad_offset"], avoid_pts=tips)
    print(f"stage 2: {len(pads)} pads")
    np.savez(CACHE_LAYOUT, sel_a=sel["sel_a"], sel_b=sel["sel_b"],
             active=np.array(sel["active_pairs"], dtype=object),
             pad_pts=np.array([p["point"] for p in pads]) if pads else np.zeros((0, 3)),
             samples=samples, sample_faces=sf, t_max=sel["t_max"], status=sel["status"])


def export():
    mesh = load_mesh()
    c = np.load(CACHE_CURVES, allow_pickle=True)
    lay = np.load(CACHE_LAYOUT, allow_pickle=True)
    A, B = list(c["A"]), list(c["B"])
    sel_a = [int(i) for i in lay["sel_a"]]
    sel_b = [int(j) for j in lay["sel_b"]]
    active = [tuple(k) for k in lay["active"]]
    pad_pts = lay["pad_pts"]

    mask = c["mask"]
    bv_o = np.array(sorted({int(v) for f in c["base"] for v in mesh.F[f]}))
    dist = mesh.geodesic(bv_o).min(axis=0)
    u = Fd.harmonic_field(mesh, {**{int(v): 0.0 for v in bv_o}, int(c["pole"]): 1.0})
    pairs = L.build_intersections(mesh, A, B, valid_mask=mask)
    crossA = {i: [] for i in sel_a}; crossB = {j: [] for j in sel_b}
    padA = {i: [] for i in sel_a}; padB = {j: [] for j in sel_b}
    for (i, j) in active:
        for h in pairs[(i, j)]:
            crossA[i].append(h["p3"]); crossB[j].append(h["p3"])
            if len(pad_pts) and np.min(np.linalg.norm(pad_pts - h["p3"], axis=1)) < 0.5:
                padA[i].append(h["p3"]); padB[j].append(h["p3"])

    tm = trimesh.Trimesh(mesh.V, mesh.F)
    lines = [A[i]["points"] for i in sel_a] + [B[j]["points"] for j in sel_b]
    colors = [(0.86, 0.20, 0.14)] * len(sel_a) + [(0.12, 0.42, 0.85)] * len(sel_b)
    for k, (az, el) in enumerate([(35, 8), (120, 8), (215, 8)]):
        V3.render(tm, os.path.join(OUT, f"layout_view{k}.png"), size=(820, 820),
                  azim=az, elev=el, lines=lines, line_colors=colors, line_width=3.5,
                  points=pad_pts if len(pad_pts) else None, point_radius=4,
                  highlight=mask, highlight_color=(0.95, 0.55, 0.15),
                  title=f"{len(sel_a)} Tx + {len(sel_b)} Rx, {len(pad_pts)} pads")

    # Rx (blue) first, then Tx (red): the order in the sheet is the order to attach
    shapes, names, label_pts, lead_flags = [], [], [], []
    def add(curve, pads_, marks, base_name, lead):
        pieces = Fab.build_stencils(mesh, curve, pad_pts=pads_, landmark_pts=marks,
                                      width_mm=CFG["trace_w"], pad_r=CFG["pad_r"], landmark_r=CFG["landmark_r"],
                                      end_pad_r=CFG["end_pad_r"], max_size=CFG["max_piece"], lead_mm=lead, pad_offset_mm=CFG["pad_offset"])
        for k, (shp, lp, is_lead) in enumerate(pieces):
            suffix = "" if len(pieces) == 1 else (chr(ord("a") + k) if k < 26 else str(k + 1))
            shapes.append(shp); names.append(base_name + suffix); label_pts.append(lp)
            lead_flags.append(is_lead)
    for n, j in enumerate(sel_b, 1):
        add(B[j], padB[j], crossB[j], f"Rx{n:02d}", CFG["lead_mm_rx"])
    for n, i in enumerate(sel_a, 1):
        add(A[i], padA[i], crossA[i], f"Tx{n:02d}", CFG["lead_mm_tx"])
    sheets = Fab.nest_sheets(shapes, sheet_w=CFG["sheet_w"], sheet_h=CFG["sheet_h"], cell=CFG["nest_cell"], gap_mm=CFG["sheet_gap"])
    for k, sh in enumerate(sheets, 1):
        idxs = sh["indices"]
        placed = [(sh["placed"][i][0], sh["placed"][i][1]) for i in idxs]
        svg = os.path.join(OUT, f"stencils_{k}.svg")
        nm = [names[i] for i in idxs]
        lp = [label_pts[i] for i in idxs]
        Fab.write_svg(placed, svg, sheet=sh["size"])          # no text: cut only
        Fab.render_sheet_preview(placed, nm, lp, sh["size"],
                                   os.path.join(OUT, f"stencils_{k}_preview.png"),
                                   leads=[lead_flags[i] for i in idxs])
        print(f"sheet {k}: {len(idxs)} pieces, {sh['size'][0]:.0f} x {sh['size'][1]:.0f} mm")

    # metrics
    act_pts = np.array([np.mean([h["p3"] for h in pairs[k]], axis=0) for k in active])
    act_faces = np.array([pairs[k][0]["face"] for k in active])
    D = L.distances_to_points(mesh, lay["samples"], lay["sample_faces"], act_pts, act_faces)
    near = D.min(axis=1)
    metrics = {
        "drive_curves": len(sel_a), "sense_curves": len(sel_b),
        "crossings": int(len(act_pts)), "pads": int(len(pad_pts)),
        "coverage_median_mm": round(float(np.median(near)), 1),
        "coverage_p90_mm": round(float(np.percentile(near, 90)), 1),
        "coverage_max_mm": round(float(near.max()), 1),
        "within_20mm_frac": round(float((near < 20).mean()), 3),
        "ilp_t_max_mm": round(float(lay["t_max"]), 1),
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("build", "all"):
        build()
    if stage in ("optimise", "all"):
        optimise()
    if stage in ("export", "all"):
        export()
