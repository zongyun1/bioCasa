"""Render saved episodes to videos: python scripts/render_episode.py EPISODE.npz [...] --out data/videos  (follow camera, 2x speed, h264)."""
import argparse, json, os, subprocess, sys
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mujoco
import numpy as np
from envs import make_env


def render(f, out, W=960, H=540, skip=2):
    z = np.load(f); sc = json.loads(str(z["scene"])); q, st = z["qpos"], z["stage"]
    w = make_env(sc["task"], sc["layout"], sc["style"], sc["seed"], visual=True); m, d = w.m, w.d
    m.vis.global_.fovy = 58; r = mujoco.Renderer(m, H, W, max_geom=40000); c = mujoco.MjvCamera(); o = mujoco.MjvOption(); o.geomgroup[4] = 1
    name = os.path.splitext(os.path.basename(f))[0]; dst = f"{out}/{name}.mp4"; os.makedirs(out, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "20", "-i", "-", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst + ".part.mp4"], stdin=subprocess.PIPE)
    base = m.body("base").id; X, Y, _ = w.info["room"]; az = look = None; e = np.radians(-26)
    for i in range(0, len(q), skip):
        d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); R = d.xmat[base].reshape(3, 3)
        a1 = np.degrees(np.arctan2(R[1, 0], R[0, 0])) - 34; l1 = d.xpos[base] + [0, 0, 1.08] + .5 * R[:, 0]
        az = a1 if az is None else az + np.clip((a1 - az + 180) % 360 - 180, -4, 4); look = l1 if look is None else look + .15 * (l1 - look)
        a = np.radians(az); u = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]); dist = 2.0
        for k, hi in enumerate((X - .1, Y - .1)):                                          # stay inside the room
            if abs(u[k]) > 1e-6:
                dist = min(dist, max(.4, ((hi if u[k] > 0 else .1) - look[k]) / u[k]))
        c.lookat[:], c.distance, c.azimuth, c.elevation = look, dist, az, -26
        r.update_scene(d, c, o); ff.stdin.write(r.render().tobytes())
    ff.stdin.close(); ff.wait(); r.close(); os.replace(dst + ".part.mp4", dst)
    marks = [round(float(np.argmax(st >= k)) / skip / 20, 2) for k in range(1, len(w.skills) + 1) if (st >= k).any()]
    json.dump(dict(task=sc["task"], zh=w.zh, text=w.instruction, layout=sc["layout"], style=sc["style"], seed=sc["seed"], seconds=len(q) / skip / 20, marks=marks, steps=w.spec()["skills"]), open(f"{out}/{name}.json", "w"), ensure_ascii=False)
    print(dst, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("episodes", nargs="+"); p.add_argument("--out", default="data/videos"); x = p.parse_args()
    for f in x.episodes:
        render(f, x.out)
