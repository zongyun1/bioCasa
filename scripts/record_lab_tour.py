"""Record a guided tour of labs into data/lab_tours. python scripts/record_lab_tour.py LAYOUT STYLE SEED"""
import os, sys, json, subprocess, warnings
os.environ.setdefault("MUJOCO_GL", "egl"); warnings.filterwarnings("ignore")
import mujoco, numpy as np
from view_labs import Lab

FPS, W, H = 25, 1280, 720
layout, style, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs("data/lab_tours", exist_ok=True)
lab = Lab(layout, style, seed); X, Y, Z = lab.info["room"]; c = lab.cam
out = f"data/lab_tours/{layout}.mp4"
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out + ".part.mp4"], stdin=subprocess.PIPE)
n, marks = 0, []


def shot(look, dist, az, el, clamp=True):
    global n
    a, e = np.radians(az), np.radians(el); u = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    if clamp:
        for k, hi in enumerate((X - .15, Y - .15)):
            if abs(u[k]) > 1e-6:
                dist = min(dist, max(.3, ((hi if u[k] > 0 else .15) - look[k]) / u[k]))
    c.lookat[:], c.distance, c.azimuth, c.elevation = look, dist, az, el
    lab.o.geomgroup[4] = look[2] + dist * u[2] < Z
    lab.r.update_scene(lab.d, c, lab.o); ff.stdin.write(lab.r.render().tobytes()); n += 1


mark = lambda t: marks.append((round(n / FPS, 1), t))
mark("俯视")
for i in range(4 * FPS):
    lab.tick(1 / FPS); shot((X / 2, Y / 2, .5), 1.05 * max(X / 1.6, Y) + 1.8, 70 + i * .4, -58 + i * .1, False)
mark("室内环视")
for i in range(9 * FPS):                                                   # stand in the largest open spot and look around
    if i == 0:
        F = lab.info["free"]; gi, gj = np.nonzero(F); B = lab.info["modules"]; P = np.c_[gi, gj] * .05 + .025
        D = np.min([np.hypot(*np.maximum(0, np.maximum(b["lo"] - P, P - b["hi"])).T) for b in B], 0); D = np.minimum(D, np.minimum(np.minimum(P[:, 0], X - P[:, 0]), np.minimum(P[:, 1], Y - P[:, 1])))
        eye = np.array([*P[D.argmax()], 1.65])
    lab.tick(1 / FPS); az = 30 + i * 360 / (9 * FPS); a = np.radians(az); shot(eye + [.5 * np.cos(a), .5 * np.sin(a), -.08], .5, az, -9)
seen, az, look = set(), None, None
for x, y, yaw, tag in lab.info["stations"]:
    b = next(q for q in lab.info["modules"] if q["tag"] == tag); key = (b["type"], tuple(b["items"]))
    if key in seen or len(seen) >= 6:
        continue
    seen.add(key); lab.go(tag); mark(tag); hold = 0
    for _ in range(14 * FPS):
        lab.tick(1 / FPS); p = lab.pose(); want = np.degrees(p[2]) - 30; tgt = np.array([p[0], p[1], 1.05]) + .35 * np.array([np.cos(p[2]), np.sin(p[2]), 0])
        az = want if az is None else az + np.clip((want - az + 180) % 360 - 180, -2.2, 2.2); look = tgt if look is None else look + .15 * (tgt - look)
        shot(look, 2.3, az, -20)
        hold += not lab.way and np.hypot(*(p[:2] - [x, y])) < .03
        if hold > 1.4 * FPS:
            break
    else:
        print("did not arrive:", layout, tag)
ff.stdin.close(); assert ff.wait() == 0
os.replace(out + ".part.mp4", out)
B = {b["tag"]: b for b in lab.info["modules"]}
json.dump(dict(layout=layout, style=style, seed=seed, room=[X, Y, Z], seconds=round(n / FPS, 1), stations=len(lab.info["stations"]), marks=[dict(t=t, type=B[k]["type"] if k in B else k, items=B[k]["items"] if k in B else []) for t, k in marks]), open(f"data/lab_tours/{layout}.json", "w"), ensure_ascii=False)
print(layout, round(n / FPS, 1), "s", round(os.path.getsize(out) / 1e6, 1), "MB")
