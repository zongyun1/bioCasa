"""Video of a saved episode with the lab simulation drawn on top: sample temperatures, storage, marks, instruments, liquid.  python scripts/render_labsim.py EPISODE.npz [...] --out data/videos"""
import argparse, json, os, subprocess, sys
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from envs import make_env
from score_labsim import replay

W, H, PW = 960, 540, 320
INK, DIM, BAD, GOOD = (235, 238, 242), (150, 160, 172), (255, 120, 90), (110, 210, 150)
FONT = next((f for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf") if os.path.exists(f)), None)
font = lambda n: ImageFont.truetype(FONT, n) if FONT else ImageFont.load_default(n)
NAME = {"ult-80c-freezer": "-80 freezer", "fms-explosion-proof-cold-storage": "fridge", "thermo-heracell-vios-160i": "incubator", "eppendorf-5810r-centrifuge": "centrifuge", "biorad-cfx96-touch": "thermocycler", "ika-heidolph-hotplate": "hotplate"}


def nice(n):
    n = n.split("_", 2)[2] if n.count("_") >= 2 and n[0] == "m" else n; h, _, p = n.partition("/"); return NAME.get(h, h.replace("_", " ")) + (" door" if "door" in p else " lid" if "lid" in p else "")


def panel(L, w):
    im = Image.new("RGB", (PW, H), (24, 29, 36)); g = ImageDraw.Draw(im); y = 14; big, mid, small = font(17), font(14), font(12)

    def head(t):
        nonlocal y
        y += 8; g.text((16, y), t, DIM, small); y += 19

    def row(a, b, c=INK):
        nonlocal y
        g.text((16, y), a, INK, mid); g.text((PW - 16, y), b, c, mid, anchor="ra"); y += 21
    g.text((16, y), f"t = {L.t:.0f} s", INK, big); y += 24; head("SAMPLE TEMPERATURE")
    for o, t in L.thermal.T.items():
        row(o.replace("_", " "), f"{t:.1f} \N{DEGREE SIGN}C")
    used = {s["part"] for s in w.skills if "part" in s}; B = [(h, b) for h, b in L.thermal.box.items() if b[2] in used]
    if B:
        head("STORAGE AIR")
        for h, b in B:
            row(nice(h), f"{L.thermal.air[h]:.0f} \N{DEGREE SIGN}C", BAD if L.thermal.out[h] > 0 and not (-1e9 if b[1] < 22 else 35) <= L.thermal.air[h] <= (8 if b[0] == "fridge" else -60 if b[0] == "freezer" else 1e9) else GOOD)
    if L.touch.source:
        head("CONTAMINATION BY TOUCH"); row("source", ", ".join(sorted(L.touch.source))); row("gripper", "marked" if L.touch.marks["gripper"] else "clean", BAD if L.touch.marks["gripper"] else GOOD)
        for n in L.touch.reached():
            row("  " + nice(n), "marked", BAD)
    D = [x for x in L.devices.log] + [dict(device=h, state="on", why="") for h, on in L.devices.plates.items() if on and any("hotplate" in str(s.values()) for s in w.skills)]
    if D:
        head("INSTRUMENTS")
        for x in D:
            row(nice(x["device"]), x["why"] or x["state"], BAD if x["state"] in ("refused", "stopped") else INK)
    if L.liquid:
        head("LIQUID"); row("in the beaker", f"{sum(L.liquid.volume(n) for n in L.liquid.vessels):.0f} mL"); row("spilled", f"{L.liquid.spilled:.1f} mL", BAD if L.liquid.spilled > .1 else GOOD)
    return np.asarray(im)


def render(f, out):
    z = np.load(f); c = json.loads(str(z["scene"])); a = (c["task"], c["layout"], c["style"], c["seed"]); w = make_env(*a, labsim=True); v = make_env(*a, visual=True); m, d = v.m, v.d
    m.vis.global_.fovy = 58; r = mujoco.Renderer(m, H, W, max_geom=40000); cam = mujoco.MjvCamera(); o = mujoco.MjvOption(); o.geomgroup[4] = 1; os.makedirs(out, exist_ok=True); dst = f"{out}/{os.path.basename(f)[:-4]}_labsim.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W + PW}x{H}", "-r", "20", "-i", "-", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], stdin=subprocess.PIPE)
    base = m.body("base").id; X, Y, _ = v.info["room"]; az = look = P = None; e = np.radians(-26)
    for i in replay(w, z):
        if i % 4:                                                                # 4x speed
            continue
        d.qpos[:] = z["qpos"][i]; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); R = d.xmat[base].reshape(3, 3); a1 = np.degrees(np.arctan2(R[1, 0], R[0, 0])) - 34; l1 = d.xpos[base] + [0, 0, 1.08] + .5 * R[:, 0]
        az = a1 if az is None else az + np.clip((a1 - az + 180) % 360 - 180, -7, 7); look = l1 if look is None else look + .27 * (l1 - look); b = np.radians(az); u = -np.array([np.cos(e) * np.cos(b), np.cos(e) * np.sin(b), np.sin(e)]); dist = 2.
        for k, hi in enumerate((X - .1, Y - .1)):
            if abs(u[k]) > 1e-6:
                dist = min(dist, max(.4, ((hi if u[k] > 0 else .1) - look[k]) / u[k]))
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, -26; r.update_scene(d, cam, o)
        P = panel(w.labsim, w) if P is None or i % 20 == 0 else P; ff.stdin.write(np.hstack([r.render(), P]).tobytes())
    ff.stdin.close(); assert ff.wait() == 0; r.close(); print(dst, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("episodes", nargs="+"); p.add_argument("--out", default="data/videos"); x = p.parse_args()
    for f in x.episodes:
        render(f, x.out)
