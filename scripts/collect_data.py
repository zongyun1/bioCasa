"""Automatic data generation: the scripted expert runs a task in many laboratories in parallel; every attempt is logged, successful ones are saved.

  python scripts/collect_data.py TASK|all CONFIG [--jobs 4] [--layouts ...] [--styles ...] [--seeds 0-9] [--shard 0/4] [--budget 3000]
CONFIG is the name of a file in env_cfg/task_config. Options on the command line win over the file. Output: data/CONFIG/
  episodes/*.npz   qpos and qvel (full state, so any camera can be rendered later), state (11), action (11), stage, instruction, scene (json)
  results.jsonl    one line per attempt, failures included; attempts found here are skipped when the command is run again
"""
import argparse, itertools, json, os, signal, sys, threading, time, traceback
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)


def episode(a):
    task, layout, style, seed, out, limit = a
    import logging; logging.disable(logging.WARNING)
    import numpy as np
    from envs import PlanError, make_env, task_class
    name = f"{task}__{layout}__{style}__{seed}"; t0 = time.time(); w = None
    r = dict(name=name, task=task, layout=layout, style=style, seed=seed, status="failed", why="")

    def alarm(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, alarm); signal.alarm(limit)
    try:
        w = make_env(task, layout, style, seed); L = dict(qpos=[], qvel=[], state=[], action=[], stage=[])

        def record(w, a):
            L["qpos"].append(w.d.qpos.astype(np.float32)); L["qvel"].append(w.d.qvel.astype(np.float32)); L["action"].append(np.asarray(a, np.float32)); L["stage"].append(w.stage)
            L["state"].append(np.r_[w.d.qpos[w.bq] + w.home, w.d.qpos[w.aq], w.d.qpos[w.fq].sum() / .08].astype(np.float32))
        ok = w.rollout(record); r["status"] = "ok" if ok else "failed"; r["why"] = "" if ok else w.explain()
        if ok:
            f = f"{out}/episodes/{name}.npz"
            np.savez_compressed(f + ".tmp.npz", **{k: np.array(v) for k, v in L.items()}, instruction=w.instruction, scene=json.dumps(dict(task=task, layout=layout, style=style, seed=seed, resolved={k: w.task[k] for k in ("objects", "skills", "start")})))
            os.replace(f + ".tmp.npz", f)
    except TimeoutError:
        r.update(status="failed", why=f"planning took longer than {limit} s | " + (w.explain() if w else ""))
    except PlanError as e:
        r.update(status="unsupported", why=str(e))                                   # this lab lacks an instrument the task needs
    except Exception as e:
        r.update(status="crash", why=traceback.format_exc(limit=-3))
    signal.alarm(0)
    r.update(steps=len(task_class(task).spec()["skills"]), done=w.stage if w else 0, frames=w.t if w else 0, retries=getattr(w, "retries", 0), seconds=round(time.time() - t0, 1))
    return r


def pick(s, all_):
    if s == "all":
        return list(all_)
    s = s.split(",") if isinstance(s, str) else list(s)
    if set(s) - set(all_):
        sys.exit(f"unknown: {', '.join(sorted(set(s) - set(all_)))}; choose from {', '.join(all_)}")
    return s


def config(name):
    import yaml
    with open(os.path.join(ROOT, "env_cfg", "task_config", name + ".yml")) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    import multiprocessing as mp
    from envs import TASK_NAMES
    from envs.lab.layouts import LAYOUTS, STYLES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", help="a task name, several with commas, or all"); p.add_argument("config")
    p.add_argument("--layouts"); p.add_argument("--styles"); p.add_argument("--seeds"); p.add_argument("--jobs", type=int); p.add_argument("--limit", type=int, dest="time_limit"); p.add_argument("--out", dest="save_path")
    p.add_argument("--shard", default="0/1", help="i/n: run the i-th of n equal parts, for a cluster"); p.add_argument("--budget", type=int, default=0, help="stop starting new episodes after this many seconds")
    x = p.parse_args(); c = config(x.config); c.update({k: v for k, v in vars(x).items() if k in ("layouts", "styles", "seeds", "jobs", "time_limit", "save_path") and v is not None})
    out = os.path.join(ROOT, c.get("save_path") or f"data/{x.config}"); jobs, limit = c.get("jobs", 4), c.get("time_limit", 60)
    lo, _, hi = str(c["seeds"]).partition("-"); seeds = range(int(lo), int(hi or lo) + 1); S, L = list(STYLES), list(LAYOUTS)
    combos = [(t, l, s, k) for k in seeds for l in pick(c["layouts"], L) for t in pick(x.task, TASK_NAMES) for s in ([S[(k + L.index(l)) % len(S)]] if c["styles"] == "cycle" else pick(c["styles"], S))]
    i, n = map(int, x.shard.split("/")); combos = combos[i::n]; os.makedirs(f"{out}/episodes", exist_ok=True); log = f"{out}/results{'' if n == 1 else f'_{i}'}.jsonl"
    seen = {json.loads(q)["name"] for q in open(log)} if os.path.exists(log) else set(); todo = [q for q in combos if "__".join(map(str, q)) not in seen]
    t0 = time.time(); c = dict(ok=0, failed=0, unsupported=0, crash=0); print(f"{len(todo)} episodes to run, {len(combos) - len(todo)} already done, {jobs} processes -> {out}", flush=True)
    gate = threading.Semaphore(jobs + 1)

    def feed():
        for q in itertools.takewhile(lambda _: not x.budget or time.time() - t0 < x.budget, todo):
            gate.acquire(); yield (*q, out, limit)
    with mp.get_context("spawn").Pool(jobs, maxtasksperchild=8) as pool, open(log, "a") as f:
        for r in pool.imap_unordered(episode, feed()):
            gate.release(); c[r["status"]] += 1; f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); print(r["status"], r["name"], r["why"][:160], flush=True)
    v = c["ok"] + c["failed"] + c["crash"]
    print(f"{c}; success {c['ok']}/{v} = {c['ok'] / max(v, 1):.0%} of supported attempts in {time.time() - t0:.0f} s")
