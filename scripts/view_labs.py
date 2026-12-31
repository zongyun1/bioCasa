"""Walk through the generated labs in a browser: python scripts/view_labs.py  ->  http://localhost:8090"""
import os, sys, io, json, time, threading, warnings
os.environ.setdefault("MUJOCO_GL", "egl"); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); warnings.filterwarnings("ignore")
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import mujoco, numpy as np
from PIL import Image
from envs.lab.build import build_lab, reset_robot, show_lids
from envs.lab.layouts import LAYOUTS, STYLES

LOCK = threading.Condition()
S = dict(frame=None, n=0, load=("island", "maple_black", 0), go=None, view="room", drag=[0., 0., 0., 0., 0.], info=dict(status="loading"))


def path(info, a, b, cell=.05):
    F = info["free"]; ij = lambda p: min(((i, j) for i, j in zip(*np.nonzero(F))), key=lambda q: (q[0] * cell + .025 - p[0]) ** 2 + (q[1] * cell + .025 - p[1]) ** 2)
    s, g = ij(a), ij(b); prev, Q = {s: None}, deque([s])
    while Q and g not in prev:
        i, j = Q.popleft()
        for u, v in ((i+1, j), (i-1, j), (i, j+1), (i, j-1), (i+1, j+1), (i-1, j-1), (i+1, j-1), (i-1, j+1)):
            if 0 <= u < F.shape[0] and 0 <= v < F.shape[1] and F[u, v] and F[u, j] and F[i, v] and (u, v) not in prev:
                prev[u, v] = (i, j); Q.append((u, v))
    out = [] if g in prev else None
    while out is not None and g is not None:
        out.append(np.array(g) * cell + .025); g = prev[g]
    return out and out[::-1] + [np.array(b[:2])]


class Lab:
    def __init__(self, layout, style, seed):
        s, self.info = build_lab(layout, style, seed)
        self.m = s.compile(); show_lids(self.m); self.d = mujoco.MjData(self.m); reset_robot(self.m, self.d); self.m.vis.global_.fovy = 60
        self.r = mujoco.Renderer(self.m, 720, 1280, max_geom=40000); self.o = mujoco.MjvOption()
        self.home = np.array(self.info["stations"][0][:3]); self.t = self.home.copy(); self.way, self.goal = [], None
        self.cam = mujoco.MjvCamera(); self.base = self.m.body("base").id

    def pose(self):
        return self.home + [self.d.joint(n).qpos[0] for n in ("base_x", "base_y", "base_yaw")]

    def go(self, tag):
        self.goal = next(np.array(s[:3]) for s in self.info["stations"] if s[3] == tag); self.way = path(self.info, self.pose(), self.goal) or []

    def tick(self, dt=.04):
        left = .7 * dt
        while self.way and left > 0:
            v = self.way[0] - self.t[:2]; n = np.linalg.norm(v)
            self.t[:2] += v * min(1, left / max(n, 1e-9))
            if n <= left:
                self.way.pop(0)
            left -= n
        if self.goal is not None:
            e = (self.goal[2] - self.t[2] + np.pi) % (2 * np.pi) - np.pi; self.t[2] += np.clip(e, -1.4 * dt, 1.4 * dt)
        for n, x in zip(("base_x", "base_y", "base_yaw"), self.t - self.home):
            self.d.actuator(n).ctrl[0] = x
        mujoco.mj_step(self.m, self.d, nstep=round(dt / self.m.opt.timestep))

    def set_view(self, v):
        X, Y, Z = self.info["room"]; c = self.cam; self.view = v
        if v == "top":
            c.lookat[:], c.distance, c.azimuth, c.elevation = (X / 2, Y / 2, .5), 1.15 * max(X / 1.6, Y) + 2, 90, -62
        elif v == "robot":
            c.distance, c.azimuth, c.elevation = 2.4, np.degrees(self.goal[2] if self.goal is not None else self.pose()[2]) - 28, -18
        elif v == "room":
            c.lookat[:], c.distance, c.azimuth, c.elevation = (X * .56, Y * .54, 1.0), .47 * np.hypot(X, Y), 33, -9
        else:
            b = next(q for q in self.info["modules"] if q["tag"] == v); p = (b["lo"] + b["hi"]) / 2
            c.lookat[:], c.distance, c.azimuth, c.elevation = (*p, 1.15), 1.9, np.degrees(b["yaw"]) + 105, -14

    def frame(self):
        c = self.cam
        with LOCK:
            da, de, z, px, py = S["drag"]; S["drag"] = [0.] * 5
        c.azimuth -= da * .3; c.elevation = float(np.clip(c.elevation - de * .3, -89, 60)); c.distance = float(np.clip(c.distance * 1.0012 ** z, .3, 25))
        if self.view == "robot":
            c.lookat[:] = self.d.xpos[self.base] + [0, 0, 1.0]
        a = np.radians(c.azimuth); k = c.distance * .0016
        if self.view != "robot":
            c.lookat[:2] += k * (-px * np.array([np.sin(a), -np.cos(a)]) + py * np.array([np.cos(a), np.sin(a)]))
        X, Y, Z = self.info["room"]; e = np.radians(c.elevation)
        u = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]); dist = c.distance
        if self.view != "top" and c.elevation > -50:                                    # keep the camera inside the walls
            for k, (lo, hi) in enumerate(((.15, X - .15), (.15, Y - .15))):
                if abs(u[k]) > 1e-6:
                    dist = min(dist, max(.3, ((hi if u[k] > 0 else lo) - c.lookat[k]) / u[k]))
        eye, keep = c.lookat + dist * u, c.distance
        self.o.geomgroup[4] = eye[2] < Z                                                # hide the ceiling when looking in from above
        c.distance = dist; self.r.update_scene(self.d, c, self.o); c.distance = keep; f = io.BytesIO(); Image.fromarray(self.r.render()).save(f, "JPEG", quality=86); return f.getvalue()


def sim():
    lab = None
    while True:
        t0 = time.time()
        with LOCK:
            load, S["load"] = S["load"], None; go, S["go"] = S["go"], None; view, S["view"] = S["view"], None
        try:
            if load:
                S["info"] = dict(status="building")
                if lab:
                    lab.r.close()
                lab = Lab(*load); lab.set_view("room")
                sta = {s[3] for s in lab.info["stations"]}
                S["info"] = dict(status="ready", layout=load[0], style=load[1], seed=load[2], room=lab.info["room"], modules=[dict(tag=b["tag"], type=b["type"], items=b["items"], go=b["tag"] in sta) for b in lab.info["modules"]])
            if lab:
                if go:
                    lab.go(go)
                if view:
                    lab.set_view(view)
                lab.tick(); f = lab.frame()
                with LOCK:
                    S["frame"] = f; S["n"] += 1; LOCK.notify_all()
        except Exception as e:
            S["info"] = dict(status="error: " + str(e))
        time.sleep(max(.002, .04 - (time.time() - t0)))


VIDEOS = """<!doctype html><html lang=zh><meta charset=utf-8><title>BioCasa 实验室视频</title><style>
body{margin:0;font:16px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;background:#f3f5f4;color:#1c2422}main{max-width:1240px;margin:0 auto;padding:22px}header{display:flex;justify-content:space-between;align-items:baseline;gap:16px;flex-wrap:wrap}h1{font-size:24px;margin:0 0 12px}a{color:#0b6650}
video{width:100%;aspect-ratio:16/9;background:#dde2e0;border-radius:6px;display:block}#k{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 24px}button{font:inherit;font-size:14px;padding:5px 10px;border:1px solid #b9c3be;border-radius:5px;background:#fff;cursor:pointer}button:hover{background:#e8f1ed}
#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}#g button{padding:0;overflow:hidden;text-align:left}#g button.on{outline:3px solid #0b6650}#g video{border-radius:0;pointer-events:none}#g span{display:block;padding:8px 10px}#g small{color:#55625d}</style>
<main><header><h1 id=h></h1><a href=/live>自己拖动视角、开机器人</a></header><video id=v controls autoplay muted loop playsinline></video><div id=k></div><div id=g></div></main><script>
const $=i=>document.getElementById(i),L={one_wall:'单墙式',galley:'走廊式',l_shape:'L 形',u_shape:'U 形',island:'中央岛台',peninsula:'半岛式',open_plan:'大开间'},N={bench:'实验台',knee_bench:'坐姿台',sink:'水槽',biosafety_cabinet:'生物安全柜',equipment:'落地设备'};
fetch('/videos.json').then(r=>r.json()).then(V=>{if(!V.length){$('h').textContent='还没有视频，请先运行 scripts/record_lab_tour.py';return}
const play=i=>{const x=V[i];$('h').textContent=`${L[x.layout]||x.layout}，${x.room[0]} × ${x.room[1]} m`;$('v').src=`/video/${x.layout}.mp4`;document.querySelectorAll('#g button').forEach((b,j)=>b.classList.toggle('on',i===j));
$('k').innerHTML=x.marks.map(m=>`<button data-t=${m.t}>${N[m.type]||m.type}${m.items.length?'：'+m.items.slice(0,2).join('、'):''}</button>`).join('');document.querySelectorAll('#k button').forEach(b=>b.onclick=()=>{$('v').currentTime=+b.dataset.t;$('v').play()})};
$('g').innerHTML=V.map(x=>`<button><video src="/video/${x.layout}.mp4#t=5" preload=metadata muted></video><span>${L[x.layout]||x.layout}<br><small>${x.style}，${Math.round(x.seconds)} 秒</small></span></button>`).join('');
document.querySelectorAll('#g button').forEach((b,i)=>b.onclick=()=>{play(i);scrollTo({top:0,behavior:'smooth'})});play(Math.max(0,V.findIndex(x=>x.layout==='island')))})</script></html>"""

PAGE = """<!doctype html><html lang=zh><meta charset=utf-8><title>BioCasa 实验室</title><style>
body{margin:0;font:15px/1.45 system-ui,"Noto Sans CJK SC",sans-serif;background:#f3f5f4;color:#1c2422;display:grid;grid-template-columns:300px 1fr;height:100vh}
aside{background:#fff;border-right:1px solid #d6dcd9;padding:16px;overflow:auto}h1{font-size:19px;margin:0 0 12px}label{display:block;margin:0 0 10px;font-size:13px;color:#55625d}
select,input{display:block;width:100%;box-sizing:border-box;font:inherit;color:#1c2422;padding:6px;margin-top:3px;border:1px solid #b9c3be;border-radius:5px;background:#fff}
h2{font-size:14px;margin:18px 0 6px}.v{display:flex;gap:6px;flex-wrap:wrap}button{font:inherit;padding:6px 10px;border:1px solid #b9c3be;border-radius:5px;background:#fff;cursor:pointer}button:hover{background:#e8f1ed}
.m{display:grid;grid-template-columns:1fr auto;gap:4px;margin-bottom:4px}.m button{text-align:left;font-size:13px;line-height:1.3}
main{display:flex;flex-direction:column;min-width:0;padding:16px}img{width:100%;max-height:calc(100vh - 70px);object-fit:contain;border-radius:6px;cursor:grab;user-select:none;touch-action:none}p{margin:10px 2px;color:#55625d;font-size:14px}</style>
<aside><h1>BioCasa 实验室</h1><p><a href=/>看视频</a></p><label>布局<select id=l></select></label><label>风格<select id=s></select></label><label>随机种子（柜门、试剂瓶、摆放）<input id=d type=number min=0 value=0></label>
<h2>视角</h2><div class=v><button data-v=room>室内</button><button data-v=top>俯视</button><button data-v=robot>跟随机器人</button></div><h2>工位</h2><div id=m></div></aside>
<main><img id=v src=/stream draggable=false alt="实验室画面"><p id=t></p></main><script>
const $=i=>document.getElementById(i),N={bench:'实验台',knee_bench:'坐姿台',sink:'水槽',biosafety_cabinet:'生物安全柜',equipment:'落地设备',rack:'货架',gas:'气瓶',coats:'白大褂',bins:'垃圾桶',door:'门'};let key='';
fetch('/options').then(r=>r.json()).then(o=>{$('l').innerHTML=o.layouts.map(x=>`<option>${x}`).join('');$('s').innerHTML=o.styles.map(x=>`<option>${x}`).join('');$('l').value='island'});
const load=()=>fetch(`/load?layout=${$('l').value}&style=${$('s').value}&seed=${$('d').value||0}`);['l','s','d'].forEach(i=>$(i).onchange=load);
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>fetch('/view?v='+b.dataset.v));
setInterval(()=>fetch('/info').then(r=>r.json()).then(i=>{const k=JSON.stringify(i);if(k===key)return;key=k;if(!i.modules){$('t').textContent=i.status;return}
$('t').textContent=`${i.room[0]} × ${i.room[1]} m，${i.modules.length} 个工位。拖动转视角，Shift+拖动平移，滚轮缩放。`;
$('m').innerHTML=i.modules.map(m=>`<div class=m><button data-w=${m.tag}>${N[m.type]||m.type}${m.items.length?'：'+m.items.join('、'):''}</button>${m.go?`<button data-g=${m.tag}>开过去</button>`:''}</div>`).join('');
document.querySelectorAll('[data-w]').forEach(b=>b.onclick=()=>fetch('/view?v='+b.dataset.w));document.querySelectorAll('[data-g]').forEach(b=>b.onclick=()=>{fetch('/go?m='+b.dataset.g);fetch('/view?v=robot')})}),400);
let D=[0,0,0,0,0],p=null;const v=$('v');v.onpointerdown=e=>{p=[e.clientX,e.clientY];v.setPointerCapture(e.pointerId)};v.onpointerup=()=>p=null;
v.onpointermove=e=>{if(!p)return;const x=e.clientX-p[0],y=e.clientY-p[1];p=[e.clientX,e.clientY];if(e.shiftKey){D[3]+=x;D[4]+=y}else{D[0]+=x;D[1]+=y}};v.onwheel=e=>{e.preventDefault();D[2]+=e.deltaY};
setInterval(()=>{if(D.some(x=>x)){fetch('/drag?d='+D.join(','));D=[0,0,0,0,0]}},50)</script></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def out(self, b, t="application/json"):
        self.send_response(200); self.send_header("Content-Type", t + "; charset=utf-8"); self.end_headers(); self.wfile.write(b)

    def video(self, f):
        """Serve with byte ranges, which browsers need for seeking."""
        if not os.path.exists(f):
            return self.send_error(404)
        n = os.path.getsize(f); r = self.headers.get("Range", ""); a, b = 0, n - 1
        if r.startswith("bytes=") and "," not in r:
            x, _, y = r[6:].partition("-"); a, b = (int(x), min(int(y), n - 1) if y else n - 1) if x else (max(0, n - int(y)), n - 1)
        if a >= n:
            return self.send_error(416)
        self.send_response(206 if r else 200); self.send_header("Content-Type", "video/mp4"); self.send_header("Accept-Ranges", "bytes"); self.send_header("Content-Length", str(b - a + 1))
        if r:
            self.send_header("Content-Range", f"bytes {a}-{b}/{n}")
        self.end_headers()
        with open(f, "rb") as h:
            h.seek(a); left = b - a + 1
            while left > 0:
                q = h.read(min(left, 1 << 18)); left -= len(q); self.wfile.write(q)

    def do_GET(self):
        u = urlparse(self.path); q = {a: b[0] for a, b in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.out(VIDEOS.encode(), "text/html")
            if u.path == "/live":
                return self.out(PAGE.encode(), "text/html")
            if u.path == "/videos.json":
                return self.out(json.dumps([json.load(open(f"data/lab_tours/{l}.json")) for l in LAYOUTS if os.path.exists(f"data/lab_tours/{l}.mp4") and os.path.exists(f"data/lab_tours/{l}.json")]).encode())
            if u.path.startswith("/video/") and u.path[7:-4] in LAYOUTS:
                return self.video(f"data/lab_tours/{u.path[7:-4]}.mp4")
            if u.path == "/options":
                return self.out(json.dumps(dict(layouts=list(LAYOUTS), styles=list(STYLES))).encode())
            if u.path == "/info":
                return self.out(json.dumps(S["info"]).encode())
            if u.path == "/frame":
                return self.out(S["frame"] or b"", "image/jpeg")
            if u.path == "/stream":
                self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers(); n = -1
                while True:
                    with LOCK:
                        LOCK.wait_for(lambda: S["n"] != n and S["frame"], timeout=1); n, f = S["n"], S["frame"]
                    if f:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n")
            with LOCK:
                if u.path == "/load" and q.get("layout") in LAYOUTS and q.get("style") in STYLES:
                    S["load"] = (q["layout"], q["style"], int(q.get("seed", 0)))
                elif u.path == "/go":
                    S["go"] = q["m"]
                elif u.path == "/view":
                    S["view"] = q["v"]
                elif u.path == "/drag":
                    S["drag"] = [a + float(b) for a, b in zip(S["drag"], q["d"].split(","))]
                else:
                    return self.send_error(404)
            self.out(b"{}")
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    threading.Thread(target=sim, daemon=True).start()
    print("http://localhost:8090", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8090), H).serve_forever()
