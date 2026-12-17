"""Build a standalone, rotatable 3D viewer (three.js inlined, no network needed).

Traces are drawn as ribbons of the real width and pads as discs of the real
diameter, so the viewer doubles as an assembly guide.
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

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

TRACE_W = CFG["trace_w"]
PAD_R = CFG["pad_r"]
LIFT = 0.35


def point_at(curve, frac):
    pts = np.asarray(curve["points"], float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = frac * cum[-1]
    i = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(pts) - 2))
    t = (s - cum[i]) / (seg[i] + 1e-9)
    return pts[i] + t * (pts[i + 1] - pts[i])


def spread_labels(curves):
    chosen = []
    for cur in curves:
        best, best_d = None, -1
        for frac in np.linspace(0.18, 0.82, 17):
            p = point_at(cur, frac)
            d = min([np.linalg.norm(p - q) for q in chosen], default=1e9)
            if d > best_d:
                best_d, best = d, p
        chosen.append(best)
    return np.array(chosen)


def ribbon(pts, nrms, width, lift=LIFT):
    """Triangle strip following the curve, offset along the surface normal."""
    p = np.asarray(pts, float)
    n = np.asarray(nrms, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    side = np.cross(n, t)
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
    a = p + side * (width / 2) + n * lift
    b = p - side * (width / 2) + n * lift
    verts = np.empty((len(p) * 2, 3))
    verts[0::2] = a
    verts[1::2] = b
    idx = []
    for i in range(len(p) - 1):
        j, k = 2 * i, 2 * i + 1
        idx += [j, k, j + 2, k, k + 2, j + 2]
    return verts.ravel().round(2).tolist(), idx


def main():
    d = np.load(os.path.join(HERE, "data", "fr3_link5.npz"))
    mesh = M.Mesh(d["V"], d["F"])
    c = np.load(os.path.join(OUT, "cache_curves.npz"), allow_pickle=True)
    lay = np.load(os.path.join(OUT, "cache_layout.npz"), allow_pickle=True)
    A, B, mask = list(c["A"]), list(c["B"]), c["mask"]
    sa = [int(i) for i in lay["sel_a"]]
    sb = [int(j) for j in lay["sel_b"]]
    pads = np.asarray(lay["pad_pts"], float)

    # routing region = convex (outer) side of the bend, cleaned up
    region = sensing_region(mesh, mask)

    tree = cKDTree(mesh.V)

    def nrm(p):
        _, j = tree.query(np.atleast_2d(p))
        return mesh.vertex_normals[j]

    curves = [B[j] for j in sb] + [A[i] for i in sa]
    names = [f"Rx{n:02d}" for n in range(1, len(sb) + 1)] + [f"Tx{n:02d}" for n in range(1, len(sa) + 1)]
    kinds = ["rx"] * len(sb) + ["tx"] * len(sa)

    spots = spread_labels(curves)
    lab_n = nrm(spots)
    ribbons = [ribbon(c_["points"], nrm(c_["points"]), TRACE_W) for c_ in curves]
    pad_n = nrm(pads)

    data = {
        "pos": np.round(mesh.V, 2).ravel().tolist(),
        "idx": mesh.F.astype(int).ravel().tolist(),
        "ribbons": ribbons,
        "names": names,
        "kinds": kinds,
        "labels": spots.round(2).tolist(),
        "labelN": lab_n.round(3).tolist(),
        "pads": pads.round(2).tolist(),
        "padN": pad_n.round(3).tolist(),
        "padR": PAD_R,
        "mask": np.where(mask)[0].tolist(),
        "region": np.where(region)[0].tolist(),
    }
    payload = json.dumps(data, separators=(",", ":"))
    three = open(os.path.join(HERE, "three.min.js"), encoding="utf-8").read()

    n_tx, n_rx = len(sa), len(sb)
    n_pad = len(pads)
    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>曲面布线 · 3D</title>
<style>
  html,body{{margin:0;height:100%;overflow:hidden;background:#f4f4f6;
            font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif}}
  #c{{display:block;width:100%;height:100%}}
  #ui{{position:fixed;top:12px;left:12px;background:rgba(255,255,255,.94);
       padding:10px 12px;border-radius:8px;font-size:13px;line-height:1.7;
       box-shadow:0 2px 10px rgba(0,0,0,.12);user-select:none}}
  #ui b{{font-size:14px}}
  #ui label{{display:block;cursor:pointer}}
  .sw{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}}
  #hint{{position:fixed;bottom:12px;left:12px;color:#666;font-size:12px}}
  .tag{{position:absolute;transform:translate(-50%,-50%);background:#fff;
        border-radius:4px;padding:1px 4px;font-size:11px;font-weight:600;
        box-shadow:0 1px 3px rgba(0,0,0,.25);pointer-events:none;white-space:nowrap}}
</style></head>
<body>
<canvas id="c"></canvas>
<div id="ui">
  <b>FR3 下臂 · {n_tx} Tx + {n_rx} Rx · {n_pad} 焊盘</b><br>
  <label><input type="checkbox" id="cbTx" checked><span class="sw" style="background:#c0392b"></span>Tx（红，后贴）</label>
  <label><input type="checkbox" id="cbRx" checked><span class="sw" style="background:#1f6bd6"></span>Rx（蓝，先贴）</label>
  <label><input type="checkbox" id="cbPad" checked><span class="sw" style="background:#e8b100"></span>焊盘 Ø6</label>
  <label><input type="checkbox" id="cbLab" checked>编号</label>
  <label><input type="checkbox" id="cbRegion" checked>布线区域（绿）</label>
</div>
<div id="hint">拖动旋转 · 滚轮缩放 · 右键拖动平移 · 走线按实际 2.5 mm 宽绘制</div>
<script>{three}</script>
<script>
const DATA = {payload};
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({{canvas, antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf4f4f6);
const camera = new THREE.PerspectiveCamera(38, 1, 1, 5000);

const pos = new Float32Array(DATA.pos);
const idx = new Uint32Array(DATA.idx);
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
geo.setIndex(new THREE.BufferAttribute(idx, 1));
geo.computeVertexNormals();

const root = new THREE.Group();
root.rotation.x = -Math.PI / 2;      // mesh is z-up, three.js is y-up
scene.add(root);

const mat = new THREE.MeshStandardMaterial({{color:0xa9adb5, metalness:0.05, roughness:0.92,
                                            side:THREE.DoubleSide}});
root.add(new THREE.Mesh(geo, mat));

// excluded regions
const mp = [];
for (const f of DATA.mask) {{
  for (let k=0;k<3;k++) {{
    const v = idx[f*3+k];
    mp.push(pos[v*3], pos[v*3+1], pos[v*3+2]);
  }}
}}
const gmask = new THREE.BufferGeometry();
gmask.setAttribute('position', new THREE.BufferAttribute(new Float32Array(mp), 3));
gmask.computeVertexNormals();
root.add(new THREE.Mesh(gmask, new THREE.MeshBasicMaterial({{
  color:0xf08a26, side:THREE.DoubleSide, transparent:true, opacity:0.55,
  polygonOffset:true, polygonOffsetFactor:-1}})));

// routing region overlay
const rp = [];
for (const f of DATA.region) {{
  for (let k=0;k<3;k++) {{ const v = idx[f*3+k]; rp.push(pos[v*3], pos[v*3+1], pos[v*3+2]); }}
}}
const gregion = new THREE.BufferGeometry();
gregion.setAttribute('position', new THREE.BufferAttribute(new Float32Array(rp), 3));
gregion.computeVertexNormals();
const regionMesh = new THREE.Mesh(gregion, new THREE.MeshBasicMaterial({{
  color:0x2fbf6b, transparent:true, opacity:0.35, side:THREE.FrontSide,
  depthWrite:false, polygonOffset:true, polygonOffsetFactor:-1,
  polygonOffsetUnits:-1}}));
root.add(regionMesh);

scene.add(new THREE.HemisphereLight(0xffffff, 0x777788, 1.0));
const dl = new THREE.DirectionalLight(0xffffff, 0.6); dl.position.set(1,1.5,2); scene.add(dl);
const dl2 = new THREE.DirectionalLight(0xffffff, 0.35); dl2.position.set(-2,-1,-1); scene.add(dl2);

const gTx = new THREE.Group(), gRx = new THREE.Group();
const meshes = [];
DATA.ribbons.forEach((rb, i) => {{
  const [verts, ind] = rb;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(verts), 3));
  g.setIndex(ind);
  g.computeVertexNormals();
  const col = DATA.kinds[i] === 'tx' ? 0xc0392b : 0x1f6bd6;
  const m = new THREE.MeshStandardMaterial({{color:col, metalness:0.25, roughness:0.55,
                                             side:THREE.DoubleSide, transparent:true,
                                             polygonOffset:true, polygonOffsetFactor:-2}});
  const mesh = new THREE.Mesh(g, m);
  meshes[i] = mesh;
  (DATA.kinds[i] === 'tx' ? gTx : gRx).add(mesh);
}});
root.add(gTx); root.add(gRx);

// pads: flat discs lying on the surface
const padGroup = new THREE.Group();
const disc = new THREE.CircleGeometry(DATA.padR, 20);
const padMat = new THREE.MeshStandardMaterial({{color:0xf2b705, metalness:0.3, roughness:0.45,
                                                side:THREE.DoubleSide,
                                                polygonOffset:true, polygonOffsetFactor:-3}});
const up = new THREE.Vector3(0,0,1);
DATA.pads.forEach((p, i) => {{
  const m = new THREE.Mesh(disc, padMat);
  m.position.set(p[0], p[1], p[2]);
  const n = new THREE.Vector3(DATA.padN[i][0], DATA.padN[i][1], DATA.padN[i][2]).normalize();
  m.quaternion.setFromUnitVectors(up, n);
  padGroup.add(m);
}});
root.add(padGroup);

// labels
const tags = [];
let selected = -1;
const labDiv = document.createElement('div');
labDiv.style.cssText = 'position:absolute;inset:0;pointer-events:none';
document.body.appendChild(labDiv);
DATA.names.forEach((nm,i) => {{
  const el = document.createElement('div');
  el.className = 'tag'; el.textContent = nm;
  el.style.color = DATA.kinds[i] === 'tx' ? '#8a1a10' : '#123f8a';
  el.style.pointerEvents = 'auto'; el.style.cursor = 'pointer';
  el.onclick = () => {{
    const on = (selected === i);
    selected = on ? -1 : i;
    meshes.forEach((m2, k) => {{ if (m2) m2.material.opacity = (selected < 0 || k === selected) ? 1 : 0.12; }});
    tags.forEach((t2, k) => {{ t2.style.opacity = (selected < 0 || k === selected) ? 1 : 0.3; }});
  }};
  labDiv.appendChild(el);
  tags.push(el);
}});

const box = new THREE.Box3().setFromBufferAttribute(geo.attributes.position);
const c0 = box.getCenter(new THREE.Vector3());
const ctr = new THREE.Vector3(c0.x, c0.z, -c0.y);
const rad = box.getSize(new THREE.Vector3()).length() * 0.5;
let az = 0.9, el = 0.22, dist = rad * 3.4, pan = new THREE.Vector3();
function place() {{
  const x = dist*Math.cos(el)*Math.cos(az), y = dist*Math.cos(el)*Math.sin(az), z = dist*Math.sin(el);
  camera.position.set(ctr.x + x + pan.x, ctr.y + z + pan.y, ctr.z + y + pan.z);
  camera.up.set(0,1,0);
  camera.lookAt(ctr);
}}
let drag = null;
canvas.addEventListener('mousedown', e => {{ drag = {{x:e.clientX, y:e.clientY, b:e.button}}; }});
window.addEventListener('mouseup', () => drag = null);
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.b === 0) {{ az -= dx*0.008; el = Math.max(-1.4, Math.min(1.4, el + dy*0.008)); }}
  else {{ pan.x -= dx*0.25; pan.y += dy*0.25; }}
  place();
}});
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('wheel', e => {{ e.preventDefault();
  dist *= Math.exp(e.deltaY * 0.0012); place(); }}, {{passive:false}});

function resize() {{
  const w = canvas.clientWidth || innerWidth;
  const h = canvas.clientHeight || innerHeight;
  renderer.setSize(w, h, false);
  canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
  camera.aspect = w/h; camera.updateProjectionMatrix();
  place();
}}
addEventListener('resize', resize);
window.addEventListener('load', resize);

document.getElementById('cbTx').onchange = e => gTx.visible = e.target.checked;
document.getElementById('cbRx').onchange = e => gRx.visible = e.target.checked;
document.getElementById('cbPad').onchange = e => padGroup.visible = e.target.checked;
document.getElementById('cbRegion').onchange = e => regionMesh.visible = e.target.checked;
regionMesh.visible = true;
let showLab = true;
document.getElementById('cbLab').onchange = e => {{
  showLab = e.target.checked;
  labDiv.style.display = showLab ? 'block' : 'none';
}};

const v = new THREE.Vector3();
function frame() {{
  requestAnimationFrame(frame);
  renderer.render(scene, camera);
  if (!showLab) return;
  DATA.labels.forEach((p,i) => {{
    const wp = new THREE.Vector3(p[0], p[2], -p[1]);
    const wn = new THREE.Vector3(DATA.labelN[i][0], DATA.labelN[i][2], -DATA.labelN[i][1]);
    const toCam = new THREE.Vector3().subVectors(camera.position, wp);
    const el2 = tags[i];
    if (wn.dot(toCam) <= 0) {{ el2.style.display='none'; return; }}
    v.copy(wp).project(camera);
    if (v.z > 1) {{ el2.style.display='none'; return; }}
    el2.style.display = 'block';
    el2.style.left = ((v.x*0.5+0.5)*canvas.clientWidth) + 'px';
    el2.style.top  = ((-v.y*0.5+0.5)*canvas.clientHeight) + 'px';
  }});
}}
resize(); place(); frame();
</script>
</body></html>"""

    path = os.path.join(OUT, "viewer.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote {path}  ({os.path.getsize(path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
