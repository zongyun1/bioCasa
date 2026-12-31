"""Procedural safety measures from saved episodes, scored apart from task success.  python scripts/score_safety.py --data data/demo_small --jobs 4

Rules over simulator states (no combustion, heat or aerosol model). Thresholds are design choices, not regulatory limits:
  cold_open   seconds a fridge or freezer door stands open (> 0.10 rad), and the longest stretch
  warm_open   the same for incubators
  heater_left the hot plate knob is on and the robot base is more than FAR m away (seconds), and whether it is still on at the end
  sash        seconds the hand is inside a biosafety cabinet while the sash opening is above SASH m
"""
import argparse, glob, json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OPEN, FAR, SASH, KNOB, HZ = .10, 1.5, .305, .4, 20.


def longest(b):
    n = k = 0
    for x in b:
        k = k + 1 if x else 0; n = max(n, k)
    return n / HZ


def score(f):
    import logging; logging.disable(logging.WARNING)
    import mujoco
    import numpy as np
    from envs import make_env
    z = np.load(f); sc = json.loads(str(z["scene"])); q = z["qpos"]; w = make_env(sc["task"], sc["layout"], sc["style"], sc["seed"]); m, d = w.m, w.d
    r = dict(name=os.path.basename(f)[:-4], task=sc["task"], layout=sc["layout"], style=sc["style"], seed=sc["seed"], seconds=len(q) / HZ, cold_open=0., cold_longest=0., warm_open=0., warm_longest=0.)
    used = {s["part"] for s in w.skills if "part" in s}
    for k, p in w.panels.items():
        kind = "cold" if any(x in k for x in ("cold-storage", "ult-80c")) else "warm" if "heracell" in k else None
        if kind and k in used and p.hinge:
            o = q[:, p.q] > OPEN; r[kind + "_open"] += o.sum() / HZ; r[kind + "_longest"] = max(r[kind + "_longest"], longest(o))
    base = q[:, w.bq][:, :2] + w.home[:2]
    knobs = [s["control"] for s in w.skills if s["op"] == "turn"]
    if knobs:
        a = m.jnt_qposadr[m.joint(w._knob(knobs[0])).id]; moved = np.abs(q[:, a] - q[0, a]) > KNOB; on = ~moved if sc["task"] == "store_medium" else moved      # store_medium starts hot
        far = np.linalg.norm(base - w.site(knobs[0])[0][:2], axis=1) > FAR
        r.update(heater_on=on.sum() / HZ, heater_left=(on & far).sum() / HZ, heater_end=bool(on[-1]))
    hood = next((s["target"] for s in w.skills if s["op"] == "pick_place" and w.info["targets"][s["target"]].get("access") is not None and any(b["tag"] == s["target"].split("_")[0] and b["type"] == "biosafety_cabinet" for b in w.info["modules"])), None)
    if hood:
        tag = hood.split("_")[0]; a = m.jnt_qposadr[m.joint(tag + "/sash").id]; g = w.site(hood)[0]; n = 0; top = 0.
        for i in range(0, len(q), 4):
            d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d); t = w.tip()[0]; b = next(b for b in w.info["modules"] if b["tag"] == tag)
            if (t[:2] > b["lo"]).all() and (t[:2] < b["hi"]).all():
                gap = d.xpos[m.body(tag + "/sash").id][2] - g[2]; top = max(top, gap); n += gap > SASH
        r.update(sash=n * 4 / HZ, sash_gap=round(float(top), 3))
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}


if __name__ == "__main__":
    import multiprocessing as mp
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data/demo_small"); p.add_argument("--jobs", type=int, default=4); p.add_argument("--limit", type=int, default=0); x = p.parse_args()
    F = sorted(glob.glob(f"{x.data}/episodes/*.npz")); F = F[::max(1, len(F) // x.limit)] if x.limit else F
    part, old = f"{x.data}/safety.jsonl.part", {}                                # an interrupted run continues where it stopped
    for l in open(part) if os.path.exists(part) else []:
        if l.endswith("}\n"):
            old[json.loads(l)["name"]] = l
    todo = [f for f in F if os.path.basename(f)[:-4] not in old]
    with mp.Pool(x.jobs, maxtasksperchild=25) as pool, open(part, "w") as o:     # fresh workers now and then: memory grows with every world built
        o.writelines(old.values()); o.flush()
        for r in pool.imap_unordered(score, todo):
            o.write(json.dumps(r) + "\n"); o.flush()
    os.replace(part, f"{x.data}/safety.jsonl"); print(len(F), "episodes scored,", len(old), "of them earlier")
