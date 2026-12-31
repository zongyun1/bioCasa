"""Every layout x style: builds, stays still under physics, and the robot drives to every station without touching anything."""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("MUJOCO_GL", "egl"); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); warnings.filterwarnings("ignore")
from multiprocessing import Pool
import mujoco, numpy as np
from envs.lab.build import build_lab, reset_robot
from envs.lab.layouts import LAYOUTS, STYLES


def one(a):
    from view_labs import path
    (l, s, k), drive = a
    try:
        sp, info = build_lab(l, s, k); m = sp.compile(); d = mujoco.MjData(m); reset_robot(m, d)
        eq = {j: d.joint(j).qpos[0] for j in (o.get("joint") for o in info["objects"]) if j}
        t0 = time.time(); mujoco.mj_step(m, d, 500); rt = 1 / (time.time() - t0)
        drift = max(abs(d.joint(j).qpos[0] - q) for j, q in eq.items()); bad = []
        if drive:
            home = np.array(info["stations"][0][:3]); cur = home[:2]; base = m.body("base").id
            for x, y, yaw, tag in info["stations"]:
                for p in (path(info, cur, (x, y)) or [None])[::4] + [np.array([x, y])]:
                    if p is None:
                        bad.append(tag + ":no path"); break
                    d.joint("base_x").qpos[0], d.joint("base_y").qpos[0] = p - home[:2]; d.joint("base_yaw").qpos[0] = yaw - home[2]; mujoco.mj_forward(m, d)
                    for c in d.contact[:d.ncon]:
                        g = [m.geom(i) for i in (c.geom1, c.geom2)]
                        if any(m.body_rootid[q.bodyid[0]] == base for q in g) and not all(m.body_rootid[q.bodyid[0]] == base for q in g) and "floor" not in (g[0].name, g[1].name):
                            bad.append(f"{tag}:{m.body(g[0].bodyid[0]).name}/{m.body(g[1].bodyid[0]).name}")
                cur = np.array([x, y])
        return l, s, len(info["stations"]), round(float(drift), 4), round(rt, 1), sorted(set(bad))
    except Exception as e:
        return l, s, 0, 9, 0, [str(e)]


if __name__ == "__main__":
    J = [((l, s, i), i == 0) for l in LAYOUTS for i, s in enumerate(STYLES)]
    with Pool(int(os.environ.get("JOBS", 4))) as p:
        R = p.map(one, J, chunksize=1)
    for l in LAYOUTS:
        r = [x for x in R if x[0] == l]; print(f"{l:10s} stations {r[0][2]:2d} | styles ok {sum(x[3] < .02 and not x[5] for x in r)}/{len(r)} | worst joint drift {max(x[3] for x in r)} | realtime x{min(x[4] for x in r)}", [x[5] for x in r if x[5]][:2])
