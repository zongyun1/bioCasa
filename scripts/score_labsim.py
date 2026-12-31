"""Score saved episodes with envs/labsim: temperatures, contamination by touch, instrument states, spills.  python scripts/score_labsim.py --data data/demo_small --jobs 4   -> DATA/labsim.jsonl

The saved states are replayed one by one, not simulated again."""
import argparse, glob, json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def replay(w, z):
    """Runs env.labsim over a saved episode; yields after every frame."""
    import mujoco
    import numpy as np
    from envs.utils.sim import CTRL_DT                                           # noqa: F401
    q, v, stage = z["qpos"], z["qvel"], z["stage"]; w.done = set()
    for i in range(len(q)):
        w.d.qpos[:] = q[i]; w.d.qvel[:] = v[i]; mujoco.mj_fwdPosition(w.m, w.d); mujoco.mj_fwdVelocity(w.m, w.d)
        now = int(stage[i + 1]) if i + 1 < len(stage) else len(w.skills)            # the stage is stored before the action, buttons count from the frame after
        w.done |= {s["control"] for s in w.skills[:now] if "control" in s}; w.labsim.step(); yield i


def score(f):
    import logging; logging.disable(logging.WARNING)
    import numpy as np
    from envs import make_env
    z = np.load(f); c = json.loads(str(z["scene"])); w = make_env(c["task"], c["layout"], c["style"], c["seed"], labsim=True)
    for _ in replay(w, z):
        pass
    return dict(name=os.path.basename(f)[:-4], task=c["task"], layout=c["layout"], seed=c["seed"], seconds=len(z["qpos"]) / 20, **w.labsim.report())


if __name__ == "__main__":
    import multiprocessing as mp
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data/demo_small"); p.add_argument("--jobs", type=int, default=4); p.add_argument("--limit", type=int, default=0); p.add_argument("--out"); x = p.parse_args()
    F = sorted(glob.glob(f"{x.data}/episodes/*.npz")); F = F[::max(1, len(F) // x.limit)][:x.limit] if x.limit else F; out = x.out or f"{x.data}/labsim.jsonl"
    old = {json.loads(l)["name"] for l in open(out) if l.endswith("}\n")} if os.path.exists(out) else set(); todo = [f for f in F if os.path.basename(f)[:-4] not in old]
    with mp.get_context("spawn").Pool(x.jobs, maxtasksperchild=25) as pool, open(out, "a") as o:
        for r in pool.imap_unordered(score, todo):
            o.write(json.dumps(r) + "\n"); o.flush()
    print(len(F), "episodes,", len(F) - len(todo), "of them scored earlier")
