"""Unfold surface curves to the plane and export vinyl-cutter stencils."""
from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.affinity import translate, rotate


# ----------------------------------------------------------------------------
# unfolding
# ----------------------------------------------------------------------------
def _place_third(Pa, Pb, da, db, dab, side_point):
    """Place point C in 2D with |C-A|=da, |C-B|=db, on the side away from side_point."""
    u = (Pb - Pa) / (np.linalg.norm(Pb - Pa) + 1e-12)
    x = (da ** 2 - db ** 2 + dab ** 2) / (2 * dab + 1e-12)
    h2 = max(da ** 2 - x ** 2, 0.0)
    h = np.sqrt(h2)
    n = np.array([-u[1], u[0]])
    C1 = Pa + x * u + h * n
    C2 = Pa + x * u - h * n
    # choose the candidate farther from the existing third vertex
    return C1 if np.linalg.norm(C1 - side_point) > np.linalg.norm(C2 - side_point) else C2


def unfold_curve(mesh, curve):
    """Develop a surface curve into 2D by arc length + turning angle.

    Lengths are exact; the turning angle is measured in the local tangent plane,
    so the result does not depend on face adjacency (robust for curves that jump
    between faces).
    """
    P = np.asarray(curve["points"], float)
    faces = np.asarray(curve["faces"], int)
    nrm = mesh.face_normals[np.clip(faces, 0, mesh.nf - 1)]
    out = [np.zeros(2)]
    ang = 0.0
    prev_d = None
    for i in range(len(P) - 1):
        d = P[i + 1] - P[i]
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            out.append(out[-1])
            continue
        d = d / L
        if prev_d is not None:
            nn = nrm[i] + nrm[min(i + 1, len(nrm) - 1)]
            nn = nn / (np.linalg.norm(nn) + 1e-12)
            ang += float(np.arctan2(np.dot(np.cross(prev_d, d), nn),
                                    np.dot(prev_d, d)))
        out.append(out[-1] + L * np.array([np.cos(ang), np.sin(ang)]))
        prev_d = d
    return np.array(out)


def _shared_edge(mesh, f, g):
    for k in range(3):
        e = mesh.face_edge[f, k]
        if g in mesh.edge_faces[e]:
            return e, int(mesh.F[f, k]), int(mesh.F[f, (k + 1) % 3])
    return None, None, None


def _face_path(mesh, src, dst, limit=200):
    """BFS face path (used only if consecutive curve faces are not adjacent)."""
    from collections import deque
    prev = {src: None}
    q = deque([src])
    while q:
        f = q.popleft()
        if f == dst:
            break
        for k in range(3):
            for g in mesh.edge_faces[mesh.face_edge[f, k]]:
                if g not in prev:
                    prev[g] = f
                    q.append(g)
        if len(prev) > limit * 12:
            break
    path = [dst]
    while path[-1] != src and prev.get(path[-1]) is not None:
        path.append(prev[path[-1]])
    return path[::-1]


def _unfold_into(mesh, coords, f, g):
    if g in coords:
        return
    e, a, b = _shared_edge(mesh, f, g)
    if e is None:
        return
    V = mesh.V
    Pa, Pb = coords[f][a], coords[f][b]
    third_f = [v for v in mesh.F[f] if v not in (a, b)][0]
    third_g = [v for v in mesh.F[g] if v not in (a, b)][0]
    da = np.linalg.norm(V[third_g] - V[a])
    db = np.linalg.norm(V[third_g] - V[b])
    dab = np.linalg.norm(V[a] - V[b])
    Pc = _place_third(Pa, Pb, da, db, dab, coords[f][third_f])
    coords[g] = {a: Pa, b: Pb, int(third_g): Pc}


# ----------------------------------------------------------------------------
# outline + packing
# ----------------------------------------------------------------------------
def project_to_polyline(p, pts):
    """Nearest location of p on a 3D polyline -> (index, t)."""
    best = (0, 0.0, np.inf)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 < 1e-12 else float(np.clip((p - a) @ ab / L2, 0, 1))
        q = a + t * ab
        d = float(np.linalg.norm(p - q))
        if d < best[2]:
            best = (i, t, d)
    return best[0], best[1]


def _split_index(pts2, max_size, depth=0, avoid=()):
    """Choose where to cut a polyline so both halves fit in max_size."""
    if max(np.ptp(pts2[:, 0]), np.ptp(pts2[:, 1])) <= max_size or len(pts2) < 12 or depth > 3:
        return None
    n = len(pts2)
    best = None
    for i in range(6, n - 6, max(1, n // 60)):
        if any(abs(i - k) < 12 for k in avoid):
            continue   # never cut through a pad
        a, b = pts2[:i + 1], pts2[i:]
        sa = max(np.ptp(a[:, 0]), np.ptp(a[:, 1]))
        sb = max(np.ptp(b[:, 0]), np.ptp(b[:, 1]))
        sc = max(sa, sb)
        if best is None or sc < best[0]:
            best = (sc, i)
    return None if best is None else best[1]


def build_stencils(mesh, curve, pad_pts=(), landmark_pts=(), width_mm=1.0,
                   pad_r=2.0, landmark_r=0.8, end_pad_r=2.5, max_size=None,
                   lead_mm=0.0, pad_offset_mm=0.0):
    """Return [(polygon, label_point), ...]; long traces are cut into pieces."""
    pts3 = curve["points"]
    pts2 = unfold_curve(mesh, curve)
    if len(pts2) < 2:
        return []

    def to_index(p3):
        return project_to_polyline(np.asarray(p3, float), pts3)

    pad_i = [to_index(p) for p in pad_pts]
    lm_i = [to_index(p) for p in landmark_pts]

    pieces = [(0, len(pts2) - 1)]
    if max_size is not None:
        stack = [(0, len(pts2) - 1)]
        pieces = []
        while stack:
            a, b = stack.pop()
            seg = pts2[a:b + 1]
            avoid = [q - a for q, _t in (pad_i + lm_i) if a < q <= b]
            cut = _split_index(seg, max_size, avoid=avoid)
            if cut is None:
                pieces.append((a, b))
            else:
                stack.append((a + cut, b))
                stack.append((a, a + cut))
        pieces.sort()

    out = []
    for k, (a, b) in enumerate(pieces):
        seg = pts2[a:b + 1]
        shape = LineString(seg).buffer(width_mm / 2.0, cap_style=1, join_style=1, resolution=6)
        for (i, t), p in zip(pad_i, pad_pts):
            if a <= i <= b:
                cross = pts2[i] + t * (pts2[i + 1] - pts2[i])
                if pad_offset_mm > 0:
                    # put the pad beside the crossing (paper: offset into the routing
                    # direction) and keep it connected with a short neck
                    j0, j1 = max(i - 1, 0), min(i + 1, len(pts2) - 1)
                    d = pts2[j1] - pts2[j0]
                    nd = np.linalg.norm(d)
                    if nd > 1e-9:
                        centre = cross + (d / nd) * pad_offset_mm
                        shape = shape.union(LineString([cross, centre]).buffer(
                            width_mm / 2.0, cap_style=1, join_style=1, resolution=6))
                        shape = shape.union(Point(centre).buffer(pad_r, resolution=16))
                        continue
                shape = shape.union(Point(cross).buffer(pad_r, resolution=14))
        for (i, t), p in zip(lm_i, landmark_pts):
            if a <= i <= b:
                shape = shape.union(Point(pts2[i] + t * (pts2[i + 1] - pts2[i])).buffer(landmark_r, resolution=8))
        # base end: a straight lead-out so there is bare trace to solder, then a pad
        if k == 0:
            if lead_mm > 0 and len(pts2) > 2:
                d = pts2[0] - pts2[min(4, len(pts2) - 1)]
                nd = np.linalg.norm(d)
                if nd > 1e-9:
                    tip = pts2[0] + (d / nd) * lead_mm
                    shape = shape.union(LineString([seg[0], tip]).buffer(
                        width_mm / 2.0, cap_style=1, join_style=1, resolution=6))
                    shape = shape.union(Point(tip).buffer(end_pad_r, resolution=14))
                    out.append((shape, tip, True))
                    continue
            shape = shape.union(Point(seg[0]).buffer(end_pad_r, resolution=14))
        elif k == len(pieces) - 1:
            shape = shape.union(Point(seg[-1]).buffer(end_pad_r, resolution=14))
        else:
            shape = shape.union(Point(seg[-1]).buffer(pad_r, resolution=14))
        out.append((shape, seg[0], k == 0))
    return out


def landmark_points(curve, pad_points, min_sep=4.0):
    """Intersection landmarks: every crossing not already carrying a pad."""
    out = []
    for p in curve.get("crossings", []):
        if all(np.linalg.norm(p - q) > min_sep for q in pad_points):
            out.append(p)
    return out


def pack_stencils(shapes, sheet_width=610.0, gap=3.0, sort=True):
    """Shelf packing into a sheet of fixed width; height grows as needed.

    Returns (placed, (width, height)) where placed is a list of (shape, offset).
    """
    if not shapes:
        return [], (sheet_width, 10.0)
    from shapely.affinity import rotate as _rot
    shapes = [_rot(s, 90, origin="centroid") if (s.bounds[3] - s.bounds[1]) > (s.bounds[2] - s.bounds[0]) else s
              for s in shapes]
    if sort:
        shapes = sorted(shapes, key=lambda s: -(s.bounds[3] - s.bounds[1]))
    widest = max(s.bounds[2] - s.bounds[0] for s in shapes)
    W = max(sheet_width, widest + 2 * gap)
    placed = []
    x, y, shelf_h = gap, gap, 0.0
    for s in shapes:
        minx, miny, maxx, maxy = s.bounds
        w, h = maxx - minx, maxy - miny
        if x + w + gap > W:
            x = gap
            y += shelf_h + gap
            shelf_h = 0.0
        placed.append((s, np.array([x - minx, y - miny])))
        x += w + gap
        shelf_h = max(shelf_h, h)
    return placed, (W, y + shelf_h + gap)


def write_svg(placed, path, sheet=(330.0, 610.0), stroke=0.1, names=None, label_pts=None):
    from shapely.affinity import translate, rotate
    body = []
    for s, off in placed:
        g = translate(s, xoff=off[0], yoff=off[1])
        geoms = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for poly in geoms:
            body.append(_poly_path(poly.exterior))
            for hole in poly.interiors:
                body.append(_poly_path(hole))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet[0]}mm" height="{sheet[1]}mm" '
           f'viewBox="0 0 {sheet[0]} {sheet[1]}">',
           f'<g fill="none" stroke="black" stroke-width="{stroke}">']
    svg += body
    svg.append("</g>")
    if names:
        svg.append('<g fill="black" font-family="Helvetica, Arial, sans-serif" font-size="3.2">')
        for idx, (shp, off) in enumerate(placed):
            if label_pts is not None and idx < len(label_pts):
                x0 = off[0] + float(label_pts[idx][0])
                y0 = off[1] + float(label_pts[idx][1])
            else:
                x0 = off[0] + shp.bounds[0]
                y0 = off[1] + shp.bounds[1]
            svg.append(f'<text x="{x0 + 1.2:.2f}" y="{y0 - 1.2:.2f}">{names[idx]}</text>')
        svg.append("</g>")
    svg.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(svg))
    return path


def _poly_path(ring, step=1):
    pts = np.array(ring.coords)
    if len(pts) > 3 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    # decimate collinear points a little
    keep = [pts[0]]
    for i in range(1, len(pts) - 1):
        if np.linalg.norm(pts[i] - keep[-1]) > 0.15:
            keep.append(pts[i])
    keep.append(pts[-1])
    d = "M " + " L ".join(f"{p[0]:.3f},{p[1]:.3f}" for p in keep) + " Z"
    return f'<path d="{d}"/>'


def nest_stencils(shapes, sheet_width=610.0, step=10.0, gap_mm=1.2, max_height=6000.0,
                  label_pts=None):
    """Greedy polygon nesting: interlock the thin traces instead of using bboxes.

    Shapes keep their input order, which is the assembly order.
    """
    from shapely.affinity import translate, rotate, rotate

    placed, polys, out_labels = [], [], []
    for k, s in enumerate(shapes):
        lp = None if label_pts is None else np.array(label_pts[k], float)
        if (s.bounds[3] - s.bounds[1]) > (s.bounds[2] - s.bounds[0]):
            s = rotate(s, 90, origin="centroid")
            if lp is not None:
                c = np.array([(s.bounds[0] + s.bounds[2]) / 2, (s.bounds[1] + s.bounds[3]) / 2])
                # rotate the label point about the shape centroid by the same +90 deg
                cx, cy = c
                lp = np.array([cx - (lp[1] - cy), cy + (lp[0] - cx)])
        minx, miny, maxx, maxy = s.bounds
        w, h = maxx - minx, maxy - miny
        found = None
        y = 0.0
        while found is None and y < max_height:
            x = 0.0
            while x + w <= sheet_width + 1e-9:
                cand = translate(s, xoff=x - minx, yoff=y - miny)
                padded = cand.buffer(gap_mm / 2.0, join_style=2)
                if all(not padded.intersects(p) for p in polys):
                    found = (x, y, cand)
                    break
                x += step
            y += step
        if found is None:
            raise RuntimeError("nesting failed; increase sheet width")
        placed.append((s, np.array([found[0] - minx, found[1] - miny])))
        polys.append(found[2])
        out_labels.append(lp)
    height = max(p.bounds[3] for p in polys) + gap_mm
    return placed, (sheet_width, height), out_labels


def nest_raster(shapes, sheet_w=290.0, cell=1.5, gap_mm=1.2, max_h=4000.0):
    """Raster-based nesting: real footprints, so thin curved traces interlock."""
    from matplotlib.path import Path as MPath
    from scipy.ndimage import binary_dilation
    from scipy.signal import fftconvolve

    W = int(np.ceil(sheet_w / cell))
    H = int(np.ceil(max_h / cell))
    occ = np.zeros((H, W), bool)
    gap_cells = max(1, int(round(gap_mm / cell)))
    order = sorted(range(len(shapes)), key=lambda i: -shapes[i].area)

    placed = [None] * len(shapes)
    polys = [None] * len(shapes)
    for i in order:
        s = shapes[i]
        minx, miny, maxx, maxy = s.bounds
        w = int(np.ceil((maxx - minx) / cell)) + 2 * gap_cells + 2
        h = int(np.ceil((maxy - miny) / cell)) + 2 * gap_cells + 2
        xs = minx - gap_cells * cell + (np.arange(w) + 0.5) * cell
        ys = miny - gap_cells * cell + (np.arange(h) + 0.5) * cell
        XX, YY = np.meshgrid(xs, ys)
        pts = np.column_stack([XX.ravel(), YY.ravel()])
        mask = MPath(np.asarray(s.exterior.coords)).contains_points(pts).reshape(h, w)
        mask = binary_dilation(mask, iterations=gap_cells)
        corr = fftconvolve(occ.astype(np.float32), mask[::-1, ::-1].astype(np.float32), mode="valid")
        free = corr < 0.5
        if not free.any():
            raise RuntimeError("sheet too small for raster nesting")
        yy, xx = np.argwhere(free)[np.lexsort((np.argwhere(free)[:, 1], np.argwhere(free)[:, 0]))[0]]
        occ[yy:yy + h, xx:xx + w] |= mask
        ox = (xx * cell) - (minx - gap_cells * cell)
        oy = (yy * cell) - (miny - gap_cells * cell)
        placed[i] = (s, np.array([ox, oy]))
        polys[i] = translate(s, xoff=ox, yoff=oy)
    height = max(p.bounds[3] for p in polys) + gap_mm
    return placed, (sheet_w, height), polys


def _raster(s, cell, gap_cells):
    from matplotlib.path import Path as MPath
    from scipy.ndimage import binary_dilation
    minx, miny, maxx, maxy = s.bounds
    w = int(np.ceil((maxx - minx) / cell)) + 2 * gap_cells + 2
    h = int(np.ceil((maxy - miny) / cell)) + 2 * gap_cells + 2
    xs = minx - gap_cells * cell + (np.arange(w) + 0.5) * cell
    ys = miny - gap_cells * cell + (np.arange(h) + 0.5) * cell
    XX, YY = np.meshgrid(xs, ys)
    m = MPath(np.asarray(s.exterior.coords)).contains_points(
        np.column_stack([XX.ravel(), YY.ravel()])).reshape(h, w)
    return binary_dilation(m, iterations=gap_cells), (minx - gap_cells * cell, miny - gap_cells * cell)


def nest_sheets(shapes, sheet_w=290.0, sheet_h=290.0, cell=0.8, gap_mm=1.2, max_sheets=None):
    """Best-fit bin packing across mats; every variant is rasterised separately."""
    from scipy.signal import fftconvolve

    W = int(np.floor(sheet_w / cell))
    H = int(np.floor(sheet_h / cell))
    gap_cells = max(1, int(round(gap_mm / cell)))

    variants = []
    for s in shapes:
        cx = (s.bounds[0] + s.bounds[2]) / 2
        cy = (s.bounds[1] + s.bounds[3]) / 2
        s180 = rotate(s, 180, origin=(cx, cy))
        v = []
        for shp in (s, s180):
            m, off = _raster(shp, cell, gap_cells)
            if m.shape[0] > H or m.shape[1] > W:
                raise RuntimeError(f"piece is {shp.bounds[2]-shp.bounds[0]:.0f}x"
                                   f"{shp.bounds[3]-shp.bounds[1]:.0f} mm, larger than the mat")
            v.append((shp, m, off))
        variants.append(v)

    occs, items = [], []

    def find(occ, m):
        h, w = m.shape
        corr = fftconvolve(occ.astype(np.float32), m[::-1, ::-1].astype(np.float32), mode="valid")
        free = corr < 0.5
        if not free.any():
            return None
        idx = np.argwhere(free)
        return tuple(idx[np.lexsort((idx[:, 1], idx[:, 0]))[0]])

    for i in sorted(range(len(shapes)), key=lambda k: -shapes[k].area):
        best = None
        for si, occ in enumerate(occs):
            for vi, (shp, m, off) in enumerate(variants[i]):
                pos = find(occ, m)
                if pos is None:
                    continue
                key = (pos[0] + m.shape[0], si)
                if best is None or key < best[0]:
                    best = (key, si, pos, vi)
        if best is None:
            if max_sheets is not None and len(occs) >= max_sheets:
                raise RuntimeError(f"needs more than {max_sheets} mats")
            occs.append(np.zeros((H, W), bool))
            best = ((variants[i][0][1].shape[0], len(occs) - 1), len(occs) - 1, (0, 0), 0)
        _, si, (yy, xx), vi = best
        shp, m, off = variants[i][vi]
        h, w = m.shape
        occs[si][yy:yy + h, xx:xx + w] |= m
        items.append((si, i, shp, np.array([xx * cell - off[0], yy * cell - off[1]])))

    out = []
    for si in range(len(occs)):
        sel = [it for it in items if it[0] == si]
        placed = {it[1]: (it[2], it[3]) for it in sel}
        polys = [translate(it[2], xoff=it[3][0], yoff=it[3][1]) for it in sel]
        # hard guarantee: no two pieces may touch
        for a in range(len(polys)):
            for b in range(a + 1, len(polys)):
                if polys[a].intersects(polys[b]):
                    raise RuntimeError(
                        f"overlap on sheet {si+1}: pieces {a} and {b} "
                        f"(area {polys[a].intersection(polys[b]).area:.1f} mm2)")
        out.append({"indices": [it[1] for it in sel], "placed": placed,
                    "size": (sheet_w, max(p.bounds[3] for p in polys) + gap_mm)})
    return out


def render_sheet_preview(placed, names, label_pts, sheet, path, dpi=150, leads=None):
    """Colour-coded PNG of one sheet with the piece numbers (for reference only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    W, H = sheet
    fig, ax = plt.subplots(figsize=(W / 25.4 * 2.0, H / 25.4 * 2.0), dpi=dpi)
    for (shp, off), nm in zip(placed, names):
        col = (0.15, 0.40, 0.80) if nm.startswith("Rx") else (0.80, 0.20, 0.15)
        geoms = [shp] if shp.geom_type == "Polygon" else list(shp.geoms)
        for g in geoms:
            v = np.asarray(g.exterior.coords) + off
            ax.add_patch(PathPatch(MPath(v), facecolor=col, edgecolor="k", lw=0.2))
    for k2, ((shp, off), lp, nm) in enumerate(zip(placed, label_pts, names)):
        if leads is not None and k2 < len(leads) and leads[k2]:
            from matplotlib.patches import Circle as _C
            ax.add_patch(_C((lp[0] + off[0], lp[1] + off[1]), 7.5, fill=False,
                            edgecolor="#d62728", lw=1.2))
        ax.text(lp[0] + off[0], lp[1] + off[1], nm, fontsize=12, fontweight="bold",
                color="navy" if nm.startswith("Rx") else "darkred",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{len(placed)} pieces, {W:.0f} x {H:.0f} mm", fontsize=9)
    plt.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
