"""Turn saved episodes into policy training data (LeRobot v3, one dataset per task). The format is described in policy_io.py.

  $SIM_PY scripts/export_lerobot.py --check 4 --data data/demo_small --tasks make_medium     first: run the exported actions in the simulator; only episodes that still succeed are exported
  python  scripts/export_lerobot.py --data data/demo_small --tasks make_medium [--limit 5]   then: write the dataset; this Python needs lerobot
SIM_PY is the Python with mujoco (default: python). Output: data/lerobot/TASK
"""
import argparse, glob, json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from policy_io import CAMS, FPS, N, Cameras, absolute, load, scene
SIM_PY = os.environ.get("SIM_PY", "python")


def world(f, visual):
    import logging; logging.disable(logging.WARNING)
    from envs import make_env
    sc = scene(f); return make_env(sc["task"], sc["layout"], sc["style"], sc["seed"], visual)


def render(f):                                                                   # raw frames to stdout: for each time step the cameras in order
    out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1); os.environ.setdefault("MUJOCO_GL", "egl")
    import numpy as np
    w = world(f, True); cam = Cameras(w)
    for q in np.load(f)["qpos"]:
        w.d.qpos[:] = q
        for im in cam.render(w.d):
            out.write(im.tobytes())
    out.flush(); cam.close()


def replay(f):
    w = world(f, False); A = load(f)[2]; ok = False; b = w.d.qpos[w.bq] + w.home
    for a in A:
        t = absolute(a, b); ok = ok or bool(w.step(t)); b = t[:3]
    for _ in range(20):                                                          # let the last motion settle
        ok = ok or bool(w.step(t))
    print("replay", "ok" if ok else f"FAILED at step {w.stage}/{len(w.skills)}", os.path.basename(f), flush=True); return ok


def check(x):                                                                    # which episodes still succeed with the exported actions -> OUT/replay.json
    import multiprocessing as mp
    F = [f for t in x.tasks.split(",") for f in sorted(glob.glob(f"{x.data}/episodes/{t}__*.npz"))]; j = f"{x.out}/replay.json"; os.makedirs(x.out, exist_ok=True); ok = json.load(open(j)) if os.path.exists(j) else {}
    F = [f for f in F if os.path.basename(f) not in ok]
    with mp.Pool(x.check, maxtasksperchild=20) as pool:
        for f, r in zip(F, pool.imap(replay, F)):
            ok[os.path.basename(f)] = r
    json.dump(ok, open(j, "w"), indent=0); print("checked", len(F), "ok", sum(ok.values()), "of", len(ok), flush=True)


def export(x, task):
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    F = sorted(glob.glob(f"{x.data}/episodes/{task}__*.npz")); ok = json.load(open(f"{x.out}/replay.json")) if os.path.exists(f"{x.out}/replay.json") else {}; assert F and all(os.path.basename(f) in ok for f in F), "no episodes, or they were not checked: run with --check first"
    n = len(F); F = [f for f in F if ok[os.path.basename(f)]]; print(task, len(F), "of", n, "episodes replay successfully", flush=True); F = F[::max(1, len(F) // x.limit)][:x.limit] if x.limit else F
    root = f"{x.out}/{task}"; assert not os.path.exists(root), f"{root} exists already"
    names = [f"joint{i}" for i in range(1, 8)] + ["gripper"]; ft = {f"observation.images.{c}": dict(dtype="video", shape=(N, N, 3), names=["height", "width", "channels"]) for c in CAMS}
    ft["observation.state"] = dict(dtype="float32", shape=(8,), names=names); ft["action"] = dict(dtype="float32", shape=(11,), names=["base_dx", "base_dy", "base_dyaw"] + names); ft["stage"] = dict(dtype="int64", shape=(1,), names=None)
    D = LeRobotDataset.create(f"biocasa/{task}", FPS, ft, root=root, robot_type="panda_mobile", image_writer_threads=6); src = open(f"{root}/sources.jsonl", "w")
    for k, f in enumerate(F):
        z, S, A, G = load(f); size = N * N * 3; log = open(f"{root}/render.log", "ab")
        p = subprocess.Popen([SIM_PY, "-W", "ignore", os.path.abspath(__file__), "--render", f], stdout=subprocess.PIPE, stderr=log)
        for i in range(len(S)):
            im = {}
            for c in CAMS:
                b = p.stdout.read(size); assert len(b) == size, f"renderer stopped at frame {i} of {f}; see {root}/render.log"; im[f"observation.images.{c}"] = np.frombuffer(b, np.uint8).reshape(N, N, 3)
            D.add_frame({**im, "observation.state": S[i], "action": A[i], "stage": np.array([G[i]], np.int64), "task": str(z["instruction"])})
        assert not p.stdout.read(1) and p.wait() == 0, f"renderer failed on {f}"
        D.save_episode(); src.write(json.dumps(dict(episode=k, file=os.path.basename(f), scene={a: b for a, b in json.loads(str(z["scene"])).items() if a != "resolved"})) + "\n"); src.flush(); print(task, k + 1, "/", len(F), os.path.basename(f), len(S), flush=True)
    D.finalize(); print("done", root, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/demo_small"); p.add_argument("--tasks", default="make_medium"); p.add_argument("--out", default="data/lerobot"); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--check", type=int, default=0, help="replay all episodes with this many processes"); p.add_argument("--render", help=argparse.SUPPRESS); x = p.parse_args()
    if x.render:
        render(x.render)
    elif x.check:
        check(x)
    else:
        for t in x.tasks.split(","):
            export(x, t)
