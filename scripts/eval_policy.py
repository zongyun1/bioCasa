"""Closed-loop evaluation of a policy from policy/NAME in the simulator.

  python scripts/eval_policy.py --policy ACT --task make_medium --ckpt PATH [--config default] [--seeds 1000-1099] [--out DIR]
  python scripts/eval_policy.py --episode EPISODE.npz --out DIR      test of this script: sends the exported actions of a saved episode, which must succeed
Two processes: this one holds the policy, a child (SIM_PY, the Python with mujoco) holds the simulator, so both can have their own environment.
The policy gets no privileged state. Success is the simulator's own check, as for the expert. Output: results.jsonl, summary.json and videos in DIR."""
import argparse, importlib, json, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from policy_io import CAMS, FPS, N, Cameras, absolute, load, scene
SIM_PY = os.environ.get("SIM_PY", "python")


def sim(x):                                                                      # child: observation out, action in, over stdin/stdout
    out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1); inp = sys.stdin.buffer; os.environ.setdefault("MUJOCO_GL", "egl")
    import logging; logging.disable(logging.WARNING)
    from envs import make_env
    w = make_env(x.task, x.layout, x.style, x.seed, visual=True); d = w.d; cam = Cameras(w)
    say = lambda o: (out.write((json.dumps(o) + "\n").encode()), out.flush())
    say(dict(instruction=w.instruction, steps=len(w.skills))); target = d.qpos[w.bq] + w.home
    for t in range(x.limit):
        for im in cam.render(d):
            out.write(im.tobytes())
        for z in cam.depth(d) if x.depth else ():
            out.write(z.tobytes())
        out.write(np.r_[d.qpos[w.aq], d.qpos[w.fq].sum() / .08].astype(np.float32).tobytes()); out.flush()
        b = inp.read(44)
        if len(b) < 44:                                                          # the policy process has gone
            break
        a = np.frombuffer(b, np.float32).astype(float); a[10] = np.clip(a[10], 0, 1); u = absolute(a, target); target = u[:3]; ok = bool(w.step(u)); say(dict(ok=ok, stage=w.stage))
        if ok or not np.isfinite(d.qpos).all():
            break
    cam.close()


def episode(x, task, seed, layout, style, act, reset, video):
    """act(observation) -> action (11). observation: images {camera: HxWx3 uint8}, state (8), instruction, step, and depth {camera: HxW metres} if the policy asks for it."""
    p = subprocess.Popen([SIM_PY, "-W", "ignore", os.path.abspath(__file__), "--sim", "--task", task, "--layout", layout, "--style", style, "--seed", str(seed), "--limit", str(x.limit), *(["--depth"] if x.depth else [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{x.out}/sim.log", "ab"))
    h = p.stdout.readline(); assert h, f"the simulator did not start, see {x.out}/sim.log"
    h = json.loads(h); reset(); n = N * N * 3; stage = t = 0; ok = False; vw = None
    if video:
        import av
        c = av.open(video, "w"); vw = c.add_stream("libx264", rate=FPS); vw.width, vw.height, vw.pix_fmt = 3 * N, N, "yuv420p"
    for t in range(x.limit):
        size = 3 * n + (12 * N * N if x.depth else 0) + 32; b = p.stdout.read(size)
        if len(b) != size:                                                 # the state blew up: counts as a failure
            break
        im = [np.frombuffer(b, np.uint8, n, k * n).reshape(N, N, 3) for k in range(3)]; st = np.frombuffer(b, np.float32, 8, size - 32); more = dict(depth={c_: np.frombuffer(b, np.float32, N * N, 3 * n + 4 * N * N * k).reshape(N, N) for k, c_ in enumerate(CAMS)}) if x.depth else {}
        if vw:
            c.mux(vw.encode(av.VideoFrame.from_ndarray(np.hstack(im), format="rgb24")))
        a = np.asarray(act(dict(images=dict(zip(CAMS, im)), state=st, instruction=h["instruction"], step=t, **more)), np.float32); assert a.shape == (11,), f"the policy returned shape {a.shape}, expected (11,)"
        p.stdin.write(a.tobytes()); p.stdin.flush(); q = json.loads(p.stdout.readline()); stage = max(stage, q["stage"]); ok = q["ok"]
        if ok:
            break
    p.stdin.close(); p.stdout.close(); code = p.wait(); assert ok or code == 0, f"the simulator crashed, see {x.out}/sim.log"
    if vw:
        c.mux(vw.encode()); c.close()
    return dict(task=task, layout=layout, style=style, seed=seed, ok=ok, stage=stage, steps=h["steps"], frames=t + 1)


def main(x):
    import yaml
    if x.episode:
        A = load(x.episode)[2]; s = scene(x.episode); os.makedirs(x.out, exist_ok=True)
        r = episode(x, s["task"], s["seed"], s["layout"], s["style"], lambda o: A[min(o["step"], len(A) - 1)], lambda: None, f"{x.out}/replay.mp4"); print(r); sys.exit(not r["ok"])
    E = yaml.safe_load(open(f"{ROOT}/env_cfg/eval/{x.config}.yml")); D = f"{ROOT}/policy/{x.policy}"; args = yaml.safe_load(open(f"{D}/deploy_policy.yml")) or {}
    args.update({k: v for k, v in dict(ckpt=x.ckpt, task=x.task).items() if v}); args.update(kv.split("=", 1) for kv in x.set); x.out = x.out or f"eval_result/{x.policy}/{x.task}"; x.limit = E["step_limit"]
    os.makedirs(x.out, exist_ok=True); assert not os.path.exists(f"{x.out}/results.jsonl"), f"{x.out} already holds results; give another --out"
    sys.path.insert(0, D); P = importlib.import_module("deploy_policy"); x.depth = getattr(P, "NEEDS_DEPTH", False); model = P.get_model(args); L, S = E["layouts"], E["styles"]; a, b = map(int, (x.seeds or E["seeds"]).split("-")); R = []
    for k, seed in enumerate(range(a, b + 1)):                                   # layouts and styles take turns over the seeds
        l, s = L[k % len(L)], S[k % len(S)]; r = episode(x, x.task, seed, l, s, lambda o: P.get_action(model, o), lambda: P.reset_model(model), f"{x.out}/{l}_{seed}.mp4" if k < E["videos"] else None); R.append(r); print(r, flush=True)
        with open(f"{x.out}/results.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
    q = dict(policy=x.policy, task=x.task, args=args, episodes=len(R), success=sum(r["ok"] for r in R) / len(R), steps_completed=float(np.mean([r["stage"] / r["steps"] for r in R]))); json.dump(q, open(f"{x.out}/summary.json", "w"), indent=1); print(q)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="ACT"); p.add_argument("--task"); p.add_argument("--ckpt"); p.add_argument("--config", default="default"); p.add_argument("--seeds"); p.add_argument("--out"); p.add_argument("--episode")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override entries of deploy_policy.yml"); p.add_argument("--limit", type=int, default=2500, help=argparse.SUPPRESS)
    p.add_argument("--sim", action="store_true", help=argparse.SUPPRESS); p.add_argument("--depth", action="store_true", help=argparse.SUPPRESS); p.add_argument("--layout", help=argparse.SUPPRESS); p.add_argument("--style", help=argparse.SUPPRESS); p.add_argument("--seed", type=int, help=argparse.SUPPRESS); x = p.parse_args()
    if x.sim:
        sim(x)
    elif x.episode:
        x.out = x.out or "eval_result/replay"; main(x)
    else:
        assert x.task, "--task is needed"; main(x)
