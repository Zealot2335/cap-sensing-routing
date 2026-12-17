"""End-to-end sensor routing pipeline."""
from __future__ import annotations

import os
import time
import numpy as np

import mesh as M
import field as Fd
import layout as L
import fabricate as Fab


DEFAULTS = dict(
    max_drive=14,          # Tx channels on the digitizer
    max_sense=14,          # Rx channels
    n_candidates=36,       # curves sampled per family before optimisation
    rotate_deg=50.0,       # tilt of the second family w.r.t. the first
    coverage_samples=180,  # surface samples used by the ILP
    pad_d_min=None,        # minimum pad spacing; default 2 x pad diameter
    pad_r=2.0,
    landmark_r=0.8,
    trace_w=1.0,
    end_pad_r=2.5,
    ilp_time=90.0,
    seed=0,
)


def _radial_ref(mesh, pole):
    f0 = mesh.vertex_faces[pole][0]
    c = mesh.V[mesh.F[f0]].mean(axis=0)
    n = mesh.face_normals[f0]
    d = c - mesh.V[pole]
    d = d - n * np.dot(d, n)
    return f0, d / (np.linalg.norm(d) + 1e-12)


def run(mesh, cfg=None, log=print):
    cfg = {**DEFAULTS, **(cfg or {})}
    t0 = time.time()
    out = {"cfg": cfg}

    # ---- base region, poles -------------------------------------------------
    base = Fd.detect_base(mesh)
    rim = Fd.region_boundary(mesh, base)
    bverts = np.array(sorted({int(v) for f in base for v in mesh.F[f]}))
    dist = mesh.geodesic(bverts).min(axis=0)
    pole = int(np.argmax(dist))
    centre = int(bverts[np.argmin(dist[bverts])])
    out.update(base=base, rim=rim, pole=pole, centre=centre, dist=dist)
    log(f"mesh: {mesh.nv} vertices / {mesh.nf} faces | base {len(base)} faces, rim {len(rim)} vertices")
    log(f"pole (max geodesic distance): vertex {pole}, {dist[pole]:.0f} mm from base")

    # ---- trivial connection + fields ---------------------------------------
    fld = Fd.ConnectionField(mesh, {centre: 1, pole: 1})
    out["holonomy_error"] = fld.holonomy_error
    log(f"trivial connection: holonomy residual {fld.holonomy_error:.2e} rad")

    f0, ref = _radial_ref(mesh, pole)
    fA = Fd.global_field(fld, ref_face=f0, ref_dir=ref)
    fB = Fd.rotate_field(mesh, fA, np.radians(cfg["rotate_deg"]))

    # ---- curve families -----------------------------------------------------
    A = L.make_family(mesh, fld, fA, rim, dist, cfg["n_candidates"], base, offset_mm=4.0)
    B = L.make_family(mesh, fld, fB, rim, dist, cfg["n_candidates"], base, offset_mm=4.0,
                      phase=0.5)
    out.update(A=A, B=B)
    log(f"candidate curves: {len(A)} drive + {len(B)} sense ({time.time()-t0:.0f}s)")
    if len(A) < cfg["max_drive"] or len(B) < cfg["max_sense"]:
        raise RuntimeError("not enough candidate curves; increase n_candidates")

    # ---- intersections ------------------------------------------------------
    pairs = L.build_intersections(mesh, A, B)
    hits = sum(len(v) for v in pairs.values())
    multi = sum(1 for v in pairs.values() if len(v) > 1)
    out.update(pairs=pairs, n_hits=hits, n_multi=multi)
    log(f"intersections: {len(pairs)} curve pairs, {hits} crossings, {multi} multi-crossing pairs")

    # ---- ILP stage 1 --------------------------------------------------------
    samples, sfaces = L.sample_surface(mesh, cfg["coverage_samples"], np.random.default_rng(cfg["seed"]))
    try:
        sel = L.select_curves(mesh, A, B, pairs, samples, sfaces,
                              max_a=cfg["max_drive"], max_b=cfg["max_sense"],
                              time_limit=cfg["ilp_time"], verbose=False, exact_channels=True)
    except RuntimeError:
        sel = L.select_curves(mesh, A, B, pairs, samples, sfaces,
                              max_a=cfg["max_drive"], max_b=cfg["max_sense"],
                              time_limit=cfg["ilp_time"], verbose=False, exact_channels=False)
    out["selection"] = sel
    log(f"stage 1: {len(sel['sel_a'])} drive + {len(sel['sel_b'])} sense curves, "
        f"{len(sel['active_pairs'])} active crossings ({time.time()-t0:.0f}s)")

    # ---- ILP stage 2 --------------------------------------------------------
    d_min = cfg["pad_d_min"] or 2 * 2 * cfg["pad_r"]
    pads = L.select_pads(mesh, pairs, sel["active_pairs"], d_min,
                         time_limit=min(60.0, cfg["ilp_time"]))
    out["pads"] = pads
    log(f"stage 2: {len(pads)} electrode pads (min spacing {d_min:.1f} mm)")

    # ---- attach crossings to curves ----------------------------------------
    selA = [int(i) for i in sel["sel_a"]]
    selB = [int(j) for j in sel["sel_b"]]
    crossA = {i: [] for i in selA}
    crossB = {j: [] for j in selB}
    padA = {i: [] for i in selA}
    padB = {j: [] for j in selB}
    pad_pts = [np.asarray(p["point"]) for p in pads]
    for (i, j), hl in pairs.items():
        if i not in crossA or j not in crossB:
            continue
        for h in hl:
            crossA[i].append(h["p3"])
            crossB[j].append(h["p3"])
            if any(np.linalg.norm(h["p3"] - q) < 0.5 for q in pad_pts):
                padA[i].append(h["p3"])
                padB[j].append(h["p3"])
    out.update(crossA=crossA, crossB=crossB, padA=padA, padB=padB)

    # ---- metrics ------------------------------------------------------------
    act_pts = np.array([np.mean([h["p3"] for h in pairs[k]], axis=0) for k in sel["active_pairs"]])
    act_faces = np.array([pairs[k][0]["face"] for k in sel["active_pairs"]])
    D = L.distances_to_points(mesh, samples, sfaces, act_pts, act_faces)
    near = D.min(axis=1)
    nn = _nn_distances(mesh, act_pts, act_faces)
    metrics = {
        "crossings": int(len(act_pts)),
        "coverage_median_mm": float(np.median(near)),
        "coverage_p90_mm": float(np.percentile(near, 90)),
        "coverage_max_mm": float(near.max()),
        "within_20mm_frac": float((near < 20).mean()),
        "nn_spacing_mean_mm": float(nn.mean()),
        "nn_spacing_cv": float(nn.std() / (nn.mean() + 1e-9)),
        "runtime_s": float(time.time() - t0),
    }
    out["metrics"] = metrics
    log("coverage: median {:.1f} mm, p90 {:.1f} mm, max {:.1f} mm, {:.0%} within 20 mm".format(
        metrics["coverage_median_mm"], metrics["coverage_p90_mm"],
        metrics["coverage_max_mm"], metrics["within_20mm_frac"]))
    return out


def _nn_distances(mesh, pts, faces):
    if len(pts) < 2:
        return np.zeros(1)
    nearest = [int(np.argmin(np.linalg.norm(mesh.V - p, axis=1))) for p in pts]
    D = mesh.geodesic(np.array(nearest))
    out = []
    for k in range(len(pts)):
        d = np.min(D[k][mesh.F[faces]], axis=1)
        d[k] = np.inf
        out.append(d.min())
    return np.array(out)


# ----------------------------------------------------------------------------
# stencils
# ----------------------------------------------------------------------------
def export_stencils(mesh, res, outdir, cfg=None, log=print):
    cfg = {**DEFAULTS, **(cfg or {})}
    os.makedirs(outdir, exist_ok=True)
    A, B = res["A"], res["B"]
    shapes = []
    names = []
    for i in res["selection"]["sel_a"]:
        s, _ = Fab.build_stencil(mesh, A[i], pad_pts=res["padA"][i], landmark_pts=res["crossA"][i],
                                 width_mm=cfg["trace_w"], pad_r=cfg["pad_r"],
                                 landmark_r=cfg["landmark_r"], end_pad_r=cfg["end_pad_r"])
        if s is not None:
            shapes.append(s); names.append(f"Tx{i:02d}")
    for j in res["selection"]["sel_b"]:
        s, _ = Fab.build_stencil(mesh, B[j], pad_pts=res["padB"][j], landmark_pts=res["crossB"][j],
                                 width_mm=cfg["trace_w"], pad_r=cfg["pad_r"],
                                 landmark_r=cfg["landmark_r"], end_pad_r=cfg["end_pad_r"])
        if s is not None:
            shapes.append(s); names.append(f"Rx{j:02d}")
    placed = Fab.pack_stencils(shapes)
    svg = os.path.join(outdir, "stencils.svg")
    Fab.write_svg(placed, svg)
    log(f"stencils: {len(shapes)} traces -> {svg}")
    return svg, placed, names
