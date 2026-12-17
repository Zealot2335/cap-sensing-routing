"""Interactive picker: choose the Tx/Rx curves by hand, see crossings live."""
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "core"))
import mesh as M
import field as Fd
import layout as L
from region import sensing_region
import unwrap as U

HERE = _ROOT
OUT = os.path.join(HERE, "outputs")
TRACE_W = 2.5
PAD_R = 3.0
LIFT = 0.35


def ribbon(pts, nrms, width, lift=LIFT):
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

    region = sensing_region(mesh, mask)

    from scipy.spatial import cKDTree
    tree = cKDTree(mesh.V)

    def nrm(p):
        _, j = tree.query(np.atleast_2d(p))
        return mesh.vertex_normals[j]

    curves = A + B
    names = [f"Tx{i+1:02d}" for i in range(len(A))] + [f"Rx{j+1:02d}" for j in range(len(B))]
    kinds = ["tx"] * len(A) + ["rx"] * len(B)
    ribbons = [ribbon(c_["points"], nrm(c_["points"]), TRACE_W) for c_ in curves]

    pairs = L.build_intersections(mesh, A, B, valid_mask=mask)
    hits = []
    for (i, j), h in pairs.items():
        if len(h) == 1:
            hits.append([i, len(A) + j, [round(float(x), 2) for x in h[0]["p3"]]])

    data = {
        "pos": np.round(mesh.V, 2).ravel().tolist(),
        "idx": mesh.F.astype(int).ravel().tolist(),
        "region": np.where(region)[0].tolist(),
        "mask": np.where(mask)[0].tolist(),
        "ribbons": ribbons,
        "names": names,
        "kinds": kinds,
        "hits": hits,
        "padR": PAD_R,
        "selTx": [],
        "selRx": [],
    }
    payload = json.dumps(data, separators=(",", ":"))
    three = open(os.path.join(HERE, "three.min.js"), encoding="utf-8").read()

    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>手动布线</title>
<style>
 html,body{{margin:0;height:100%;overflow:hidden;background:#f4f4f6;
           font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif}}
 #c{{position:absolute;left:300px;top:0;right:0;bottom:0}}
 #side{{position:absolute;left:0;top:0;bottom:0;width:300px;background:#fff;
        border-right:1px solid #ddd;overflow-y:auto;padding:10px;box-sizing:border-box;font-size:12px}}
 #side h3{{margin:8px 0 4px;font-size:13px}}
 .row{{display:flex;align-items:center;gap:6px;padding:2px 0;cursor:pointer}}
 .row:hover{{background:#eef4ff}}
 .sw{{width:10px;height:10px;border-radius:2px;flex:none}}
 .nm{{font-weight:600;width:44px}}
 .ct{{color:#888;margin-left:auto}}
 #stat{{position:sticky;top:0;background:#fff;padding:6px 0;border-bottom:1px solid #eee;margin-bottom:6px}}
 #out{{width:100%;height:52px;font-family:monospace;font-size:11px;margin-top:6px}}
</style></head><body>
<div id="side">
  <div id="stat"><b>已选</b> <span id="cnt"></span><br>
    <button id="allTx">全选 Tx</button>
    <button id="allRx">全选 Rx</button>
    <button id="none">清空</button>
    <button id="copy">复制索引</button>
    <textarea id="out" readonly></textarea>
  </div>
  <div id="list"></div>
</div>
<canvas id="c"></canvas>
<script>{three}</script>
<script>
const DATA = {payload};
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({{canvas, antialias:true}});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xf4f4f6);
const camera = new THREE.PerspectiveCamera(38,1,1,5000);
const pos = new Float32Array(DATA.pos), idx = new Uint32Array(DATA.idx);
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(pos,3));
geo.setIndex(new THREE.BufferAttribute(idx,1)); geo.computeVertexNormals();
const root = new THREE.Group(); root.rotation.x = -Math.PI/2; scene.add(root);
root.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({{color:0xa9adb5, roughness:0.92,
  metalness:0.05, side:THREE.DoubleSide}})));
const rp=[]; for (const f of DATA.region) {{ for (let k=0;k<3;k++){{const v=idx[f*3+k];rp.push(pos[v*3],pos[v*3+1],pos[v*3+2]);}} }}
const gr=new THREE.BufferGeometry(); gr.setAttribute('position',new THREE.BufferAttribute(new Float32Array(rp),3));
gr.computeVertexNormals();
root.add(new THREE.Mesh(gr,new THREE.MeshBasicMaterial({{color:0x2fbf6b,transparent:true,opacity:0.18,
  side:THREE.DoubleSide,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1}})));
const mp=[]; for (const f of DATA.mask) {{ for (let k=0;k<3;k++){{const v=idx[f*3+k];mp.push(pos[v*3],pos[v*3+1],pos[v*3+2]);}} }}
const gm=new THREE.BufferGeometry(); gm.setAttribute('position',new THREE.BufferAttribute(new Float32Array(mp),3));
gm.computeVertexNormals();
root.add(new THREE.Mesh(gm,new THREE.MeshBasicMaterial({{color:0xf08a26,transparent:true,opacity:0.45,
  side:THREE.DoubleSide,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1}})));
scene.add(new THREE.HemisphereLight(0xffffff,0x777788,1.1));
const dl=new THREE.DirectionalLight(0xffffff,0.7); dl.position.set(1,1.5,2); scene.add(dl);
const dl2=new THREE.DirectionalLight(0xffffff,0.3); dl2.position.set(-2,-1,-1); scene.add(dl2);

const meshes = DATA.ribbons.map((rb,i)=>{{
  const [v,ind]=rb; const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(v),3)); g.setIndex(ind);
  g.computeVertexNormals();
  const m=new THREE.MeshStandardMaterial({{color:0x999999,transparent:true,opacity:0.35,
    side:THREE.DoubleSide,polygonOffset:true,polygonOffsetFactor:-2}});
  const mesh=new THREE.Mesh(g,m); root.add(mesh); return mesh;
}});
const padGeo = new THREE.CircleGeometry(DATA.padR,16);
const padMat = new THREE.MeshStandardMaterial({{color:0xf2b705,side:THREE.DoubleSide,
  polygonOffset:true,polygonOffsetFactor:-3}});
let padGroup = new THREE.Group(); root.add(padGroup);

const sel = new Set([...DATA.selTx, ...DATA.selRx]);
function refresh(){{
  meshes.forEach((m,i)=>{{
    const on = sel.has(i);
    const tx = DATA.kinds[i]==='tx';
    m.material.color.set(on ? (tx?0xc0392b:0x1f6bd6) : 0xaaaaaa);
    m.material.opacity = on ? 1.0 : 0.28;
    m.material.depthWrite = on;
  }});
  root.remove(padGroup);
  padGroup = new THREE.Group();
  let n=0;
  for (const [i,j,p] of DATA.hits){{
    if (sel.has(i) && sel.has(j)){{
      const m = new THREE.Mesh(padGeo, padMat);
      m.position.set(p[0],p[1],p[2]);
      const nv = new THREE.Vector3(0,0,1);
      padGroup.add(m); n++;
    }}
  }}
  root.add(padGroup);
  const nt=[...sel].filter(i=>DATA.kinds[i]==='tx').length;
  const nr=[...sel].filter(i=>DATA.kinds[i]==='rx').length;
  document.getElementById('cnt').textContent =
    `Tx ${{nt}} · Rx ${{nr}} · 交点 ${{n}}`;
  document.getElementById('out').value =
    'tx=' + [...sel].filter(i=>DATA.kinds[i]==='tx').sort((a,b)=>a-b).join(',') +
    '\\nrx=' + [...sel].filter(i=>DATA.kinds[i]==='rx').map(i=>i-DATA.nTx).sort((a,b)=>a-b).join(',');
}}
DATA.nTx = DATA.names.filter(n=>n.startsWith('Tx')).length;

const list = document.getElementById('list');
DATA.names.forEach((nm,i)=>{{
  const row=document.createElement('label'); row.className='row';
  const cb=document.createElement('input'); cb.type='checkbox'; cb.checked=sel.has(i);
  cb.onchange=()=>{{ cb.checked?sel.add(i):sel.delete(i); refresh(); }};
  const sw=document.createElement('span'); sw.className='sw';
  sw.style.background = DATA.kinds[i]==='tx' ? '#c0392b' : '#1f6bd6';
  const t=document.createElement('span'); t.className='nm'; t.textContent=nm;
  const ct=document.createElement('span'); ct.className='ct';
  ct.textContent = DATA.hits.filter(h=>h[0]===i||h[1]===i).length + '×';
  row.append(cb,sw,t,ct); list.appendChild(row);
}});
document.getElementById('allTx').onclick=()=>{{ DATA.names.forEach((n,i)=>{{ if(n.startsWith('Tx')) sel.add(i); }}); syncBoxes(); refresh(); }};
document.getElementById('allRx').onclick=()=>{{ DATA.names.forEach((n,i)=>{{ if(n.startsWith('Rx')) sel.add(i); }}); syncBoxes(); refresh(); }};
document.getElementById('none').onclick=()=>{{ sel.clear(); syncBoxes(); refresh(); }};
function syncBoxes(){{ document.querySelectorAll('#list input').forEach((cb,i)=>{{ cb.checked = sel.has(i); }}); }}
document.getElementById('copy').onclick=()=>{{
  const ta=document.getElementById('out'); ta.select(); document.execCommand('copy');
}};

const box=new THREE.Box3().setFromBufferAttribute(geo.attributes.position);
const c0=box.getCenter(new THREE.Vector3());
const ctr=new THREE.Vector3(c0.x,c0.z,-c0.y);
const rad=box.getSize(new THREE.Vector3()).length()*0.5;
let az=0.9, el=0.22, dist=rad*3.2, pan=new THREE.Vector3();
function place(){{
  const x=dist*Math.cos(el)*Math.cos(az), y=dist*Math.cos(el)*Math.sin(az), z=dist*Math.sin(el);
  camera.position.set(ctr.x+x+pan.x, ctr.y+z+pan.y, ctr.z+y+pan.z);
  camera.up.set(0,1,0); camera.lookAt(ctr);
}}
let drag=null;
canvas.addEventListener('mousedown',e=>drag={{x:e.clientX,y:e.clientY,b:e.button}});
window.addEventListener('mouseup',()=>drag=null);
window.addEventListener('mousemove',e=>{{
  if(!drag) return; const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
  drag.x=e.clientX; drag.y=e.clientY;
  if(drag.b===0){{az-=dx*0.008; el=Math.max(-1.4,Math.min(1.4,el+dy*0.008));}}
  else {{pan.x-=dx*0.25; pan.y+=dy*0.25;}}
  place();
}});
canvas.addEventListener('contextmenu',e=>e.preventDefault());
canvas.addEventListener('wheel',e=>{{e.preventDefault(); dist*=Math.exp(e.deltaY*0.0012); place();}},{{passive:false}});
function resize(){{
  const w = Math.max(420, window.innerWidth - 300);
  const h = Math.max(420, window.innerHeight);
  canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
  renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix(); place();
}}
addEventListener('resize',resize); window.addEventListener('load',resize);
let lastW=0, lastH=0;
function frame(){{
  requestAnimationFrame(frame);
  if (window.innerWidth !== lastW || window.innerHeight !== lastH) {{
    lastW = window.innerWidth; lastH = window.innerHeight; resize();
  }}
  renderer.render(scene,camera);
}}
refresh(); resize(); setTimeout(resize, 300); frame();
</script></body></html>"""

    path = os.path.join(OUT, "picker.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote {path} ({os.path.getsize(path)/1e6:.1f} MB), "
          f"{len(A)} Tx + {len(B)} Rx candidates, {len(hits)} single crossings")


if __name__ == "__main__":
    main()
