"""Render stills of a lab. python scripts/render_lab.py LAYOUT STYLE SEED OUT.png [view...]"""
import os, sys, time, warnings
os.environ.setdefault("MUJOCO_GL", "egl"); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); warnings.filterwarnings("ignore")
import mujoco, numpy as np
from PIL import Image
from envs.lab.build import build_lab, reset_robot, show_lids


def camera(info, view):
    X, Y, Z = info["room"]; c = mujoco.MjvCamera()
    if view == "top":
        c.lookat[:], c.distance, c.azimuth, c.elevation = (X / 2, Y / 2, .5), 1.15 * max(X / 1.6, Y) + 2, 90, -62
    elif view.startswith("m"):
        b = next(q for q in info["modules"] if q["tag"] == view); p = (b["lo"] + b["hi"]) / 2
        c.lookat[:], c.distance, c.azimuth, c.elevation = (*p, 1.15), 2.0, np.degrees(b["yaw"]) + 90 + 18, -14
    else:
        a = float(view); e = np.array([X / 2 - .44 * X * np.cos(np.radians(a)), Y / 2 - .42 * Y * np.sin(np.radians(a)), 1.75]); t = np.array([X / 2 + .2 * X * np.cos(np.radians(a)), Y / 2 + .2 * Y * np.sin(np.radians(a)), 1.0]); v = t - e
        c.lookat[:], c.distance, c.azimuth, c.elevation = t, np.linalg.norm(v), np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / np.linalg.norm(v)))
    return c


if __name__ == "__main__":
    t = time.time(); s, info = build_lab(sys.argv[1], sys.argv[2], int(sys.argv[3])); t1 = time.time(); m = s.compile(); show_lids(m); d = mujoco.MjData(m); reset_robot(m, d)
    print(sys.argv[1], "build", round(t1 - t, 1), "compile", round(time.time() - t1, 1), "ngeom", m.ngeom, "nv", m.nv, "faces", m.nmeshface, "ncon", d.ncon)
    m.vis.global_.fovy = 62
    r = mujoco.Renderer(m, 720, 1280, max_geom=40000); ims = []
    for v in sys.argv[5:] or ["top", "35"]:
        o = mujoco.MjvOption(); o.geomgroup[4] = v != 'top'; r.update_scene(d, camera(info, v), o); ims.append(r.render().copy())
    Image.fromarray(np.vstack(ims)).save(sys.argv[4])
    for b in info["modules"]:
        print(b["tag"], b["type"], b["items"], end="; ")
