"""Minimal software rasterizer for mesh + curve previews (no GPU / no display needed)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _look_at(eye, center, up=(0, 0, 1)):
    eye = np.asarray(eye, float)
    center = np.asarray(center, float)
    f = center - eye
    f /= np.linalg.norm(f)
    up = np.asarray(up, float)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-9:
        up = np.array([0, 1, 0.0])
        s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3] = s
    M[1, :3] = u
    M[2, :3] = -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def _project(P, M, fov_deg, W, H):
    """P: (N,3) world points -> screen x,y and view depth."""
    Ph = np.hstack([P, np.ones((len(P), 1))])
    V = (M @ Ph.T).T[:, :3]
    depth = -V[:, 2]
    depth = np.maximum(depth, 1e-6)
    f = 1.0 / np.tan(np.radians(fov_deg) / 2.0)
    x = f * V[:, 0] / depth
    y = f * V[:, 1] / depth
    # fit to frame
    sx = (x * 0.5 + 0.5) * W
    sy = (0.5 - y * 0.5) * H
    return sx, sy, depth


def _tri_normals(V, F):
    a = V[F[:, 0]]
    b = V[F[:, 1]]
    c = V[F[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln < 1e-12] = 1
    return n / ln


def render(mesh, path, size=(900, 900), azim=35, elev=20, fov=32, pad=1.06,
           base_color=(0.72, 0.74, 0.78), lines=None, line_colors=None,
           line_width=2.4, points=None, point_colors=None, point_radius=5,
           bg=(1.0, 1.0, 1.0), title=None, alpha_lines=1.0,
           show_edges=False, edge_color=(0.25, 0.27, 0.30),
           highlight=None, highlight_color=(0.95, 0.55, 0.15), labels=None,
           label_size=17):
    """Render a triangle mesh with optional 3D polylines and points."""
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces, int)
    W, H = size
    center = (V.min(0) + V.max(0)) / 2
    radius = np.linalg.norm(V.max(0) - V.min(0)) / 2

    az, el = np.radians(azim), np.radians(elev)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    eye = center + d * radius * 3.2
    M = _look_at(eye, center)

    sx, sy, depth = _project(V, M, fov, W, H)
    # rescale to fit with padding
    xs, ys = sx, sy
    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    scale = (min(W, H) / pad) / max(span, 1e-9)
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    xs = (xs - cx) * scale + W / 2
    ys = (ys - cy) * scale + H / 2

    zbuf = np.full((H, W), np.inf)
    img = np.ones((H, W, 3)) * np.array(bg)

    n = _tri_normals(V, F)
    light = d * 0.75 + np.array([0, 0, 1.0]) * 0.45
    light /= np.linalg.norm(light)
    shade = 0.22 + 0.78 * np.clip(n @ light, 0, 1) ** 0.85
    base = np.array(base_color)

    for i in range(len(F)):
        idx = F[i]
        x0, x1, x2 = xs[idx]
        y0, y1, y2 = ys[idx]
        z0, z1, z2 = depth[idx]
        minx, maxx = int(max(0, np.floor(min(x0, x1, x2)))), int(min(W - 1, np.ceil(max(x0, x1, x2))))
        miny, maxy = int(max(0, np.floor(min(y0, y1, y2)))), int(min(H - 1, np.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            continue
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        px = np.arange(minx, maxx + 1) + 0.5
        py = np.arange(miny, maxy + 1) + 0.5
        PX, PY = np.meshgrid(px, py)
        w0 = ((x1 - PX) * (y2 - PY) - (x2 - PX) * (y1 - PY)) / area
        w1 = ((x2 - PX) * (y0 - PY) - (x0 - PX) * (y2 - PY)) / area
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not m.any():
            continue
        z = w0 * z0 + w1 * z1 + w2 * z2
        sub = zbuf[miny:maxy + 1, minx:maxx + 1]
        upd = m & (z < sub)
        if not upd.any():
            continue
        col = base * shade[i]
        if highlight is not None and highlight[i]:
            col = np.array(highlight_color) * (0.55 + 0.45 * shade[i])
        tile = img[miny:maxy + 1, minx:maxx + 1]
        tile[upd] = col
        sub[upd] = z[upd]

    if show_edges:
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        for i in range(len(F)):
            idx = F[i]
            dr.line([(xs[idx[0]], ys[idx[0]]), (xs[idx[1]], ys[idx[1]]),
                     (xs[idx[2]], ys[idx[2]]), (xs[idx[0]], ys[idx[0]])],
                    fill=tuple(int(c * 255) for c in edge_color), width=1)
        img = np.asarray(im).astype(float) / 255.0

    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)

    if lines is not None:
        if line_colors is None:
            line_colors = [(0.85, 0.2, 0.15)] * len(lines)
        tol = 0.02 * radius
        for li, L in enumerate(lines):
            if L is None or len(L) < 2:
                continue
            L = np.asarray(L, float)
            lx, ly, ld = _project(L, M, fov, W, H)
            lx = (lx - cx) * scale + W / 2
            ly = (ly - cy) * scale + H / 2
            c = line_colors[li % len(line_colors)]
            c = tuple(int(255 * (1 - alpha_lines + alpha_lines * v)) for v in c)
            # split into short segments and depth-test each sample
            for i in range(len(L) - 1):
                nsub = max(2, int(np.hypot(lx[i + 1] - lx[i], ly[i + 1] - ly[i]) / 2.0) + 1)
                ts = np.linspace(0, 1, nsub)
                xs = lx[i] + ts * (lx[i + 1] - lx[i])
                ys = ly[i] + ts * (ly[i + 1] - ly[i])
                zs = ld[i] + ts * (ld[i + 1] - ld[i])
                xi = np.clip(xs.astype(int), 0, W - 1)
                yi = np.clip(ys.astype(int), 0, H - 1)
                vis = zs <= zbuf[yi, xi] + tol
                run_start = None
                for k in range(nsub):
                    if vis[k] and run_start is None:
                        run_start = k
                    elif not vis[k] and run_start is not None:
                        if k - run_start >= 1:
                            dr.line([(int(round(xs[run_start])), int(round(ys[run_start]))),
                                     (int(round(xs[k - 1])), int(round(ys[k - 1])))],
                                    fill=c, width=int(line_width))
                        run_start = None
                if run_start is not None and nsub - run_start >= 1:
                    dr.line([(int(round(xs[run_start])), int(round(ys[run_start]))),
                             (int(round(xs[-1])), int(round(ys[-1])))],
                            fill=c, width=int(line_width))

    if points is not None and len(points) > 0:
        px, py, pd = _project(np.asarray(points, float), M, fov, W, H)
        px = (px - cx) * scale + W / 2
        py = (py - cy) * scale + H / 2
        if point_colors is None:
            point_colors = [(0.1, 0.35, 0.9)] * len(points)
        tol = 0.02 * radius
        for k in range(len(px)):
            xi = int(np.clip(px[k], 0, W - 1)); yi = int(np.clip(py[k], 0, H - 1))
            if pd[k] > zbuf[yi, xi] + tol:
                continue  # hidden behind the surface
            c = tuple(int(255 * v) for v in point_colors[k % len(point_colors)])
            r = point_radius
            dr.ellipse([float(px[k] - r), float(py[k] - r), float(px[k] + r), float(py[k] + r)],
                       fill=c, outline=(255, 255, 255), width=2)

    if labels:
        try:
            font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", label_size)
        except Exception:
            font = ImageFont.load_default()
        tol = 0.02 * radius
        for text, p3, col in labels:
            px_, py_, pd_ = _project(np.asarray(p3, float)[None, :], M, fov, W, H)
            x_ = (px_[0] - cx) * scale + W / 2
            y_ = (py_[0] - cy) * scale + H / 2
            xi = int(np.clip(x_, 0, W - 1)); yi = int(np.clip(y_, 0, H - 1))
            if pd_[0] > zbuf[yi, xi] + tol:
                continue
            tw = dr.textlength(text, font=font)
            dr.rectangle([x_ - 1, y_ - 1, x_ + tw + 3, y_ + label_size + 1],
                         fill=(255, 255, 255))
            fill = tuple(int(255 * c) for c in col) if max(col) <= 1.0 else tuple(int(c) for c in col)
            dr.text((x_ + 1, y_), text, fill=fill, font=font)

    if title:
        try:
            font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 26)
        except Exception:
            font = ImageFont.load_default()
        dr.text((18, 12), title, fill=(20, 20, 20), font=font)

    im.save(path)
    return im
