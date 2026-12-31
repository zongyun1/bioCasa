"""Checks of envs/labsim. python scripts/test_labsim.py [EPISODE.npz ...]     with episodes: also checks that labsim leaves the robot's actions and states untouched"""
import os, sys, logging, json
os.environ["OMP_NUM_THREADS"] = "1"; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [H, H + "/scripts"]; logging.disable(30)
import mujoco
import numpy as np
from envs import make_env
from envs.labsim import thermal as TH
FAIL = []


def check(name, ok, msg=""):
    print(("ok   " if ok else "FAIL ") + f"{name}: {msg}"); FAIL.append(name) if not ok else None


def put(w, o, place, tilt=0.):
    a = w.oq[o]; p, _ = w.site(place); w.d.qpos[a:a + 3] = p + [0, 0, .001]; w.d.qpos[a + 3:a + 7] = [np.cos(tilt / 2), np.sin(tilt / 2), 0, 0]; mujoco.mj_forward(w.m, w.d)


def physics():
    w = make_env("heat_shock", "galley", labsim=True); L = w.labsim; block = next(n for n in w.info["targets"] if "heat_block/slot0" in n); put(w, "cells", block); L.wait(60)
    tau = TH.RHO_C * TH.ALIQUOT["cells"] / TH.H_WELL; want = 42 * (1 - np.exp(-60 / tau)); check("heating follows the exponential", abs(L.thermal.T["cells"] - want) < .1, f"{L.thermal.T['cells']:.1f} C after 60 s in the 42 C block, formula {want:.1f}")
    L.wait(1200); check("ends at the block temperature", abs(L.thermal.T["cells"] - 42) < .1)
    w = make_env("thaw_cells", "galley", labsim=True); L = w.labsim; b = next(h for h in L.thermal.box if "ult-80c" in h); j = L.thermal.box[b][2]; q = w.panels[j].q; L.wait(300); check("closed freezer stays cold", abs(L.thermal.air[b] + 80) < 1e-6)
    w.d.qpos[q] = 1.5; mujoco.mj_forward(w.m, w.d); L.wait(60); a = L.thermal.air[b]; w.d.qpos[q] = 0; mujoco.mj_forward(w.m, w.d); L.wait(1800); check("open door warms it, closing cools it again", a > -60 and L.thermal.air[b] < -70, f"{a:.0f} C after 60 s open, {L.thermal.air[b]:.0f} C 30 min later"); check("time out of range is counted", L.report()["storage"]["ult-80c-freezer"]["out_of_range"] > 30)


def devices():
    w = make_env("pellet_culture", "galley", labsim=True); L = w.labsim; D = L.devices; h = next(k for k in D.dev if "5810r" in k); lid = w.panels[D.lid(h)].q; slots = [h + f"/slot{i}" for i in range(4)]
    put(w, "culture", slots[0]); w.d.qpos[lid] = 1.2; D.start(h); check("centrifuge refuses an open lid", D.dev[h].state == "refused")
    w.d.qpos[lid] = 0; D.start(h); check("centrifuge stops when unbalanced", D.dev[h].state == "stopped", D.dev[h].why)
    put(w, "balance_tube", slots[1]); same = D.imbalance(h); put(w, "balance_tube", slots[2]); check("only the opposite bucket balances", same > 40 and D.imbalance(h) < 1, f"{same:.0f} g on the same side, {D.imbalance(h):.0f} g opposite")
    D.start(h); L.wait(60); g = D.rcf(h); L.wait(600); check("balanced run reaches speed and ends", D.dev[h].state == "finished" and 2500 < g < 3500, f"{g:.0f} x g")
    w = make_env("pcr_setup", "galley", labsim=True); L = w.labsim; D = L.devices; h = next(k for k in D.dev if "biorad" in k); put(w, "strip", h + "/block"); w.d.qpos[w.panels[D.lid(h)].q] = 0; D.start(h); L.wait(200); hot = L.thermal.hi["strip"]; L.wait(D.length(h)); check("thermocycler heats the strip and ends", hot > 90 and D.dev[h].state == "finished", f"{hot:.0f} C in the first step, {D.length(h) / 60:.0f} min program")


def touch_and_spill():
    w = make_env("passage_prep", "galley", labsim=True); X = w.labsim.touch; X.name = lambda g: g

    class C:
        dist = 0.

        def __init__(s, a, b):
            s.geom1, s.geom2 = a, b

    class D:
        def __init__(s, *c):
            s.contact, s.ncon = c, len(c)
    real, X.w = X.w, type("W", (), {})()
    for i, pair in enumerate([("gripper", "medium"), ("gripper", "cells"), ("gripper", "door")]):
        X.w.d = D(C(*pair)); X.step(i)
    check("marks travel in the order of touch", X.reached() == ["door"], str(X.events)); X.clean(); X.w.d = D(C("gripper", "medium")); X.step(4); check("a cleaned gripper passes nothing on", "medium" not in X.reached())
    w = make_env("make_medium", "galley", labsim=True); Q = w.labsim.liquid; pan = next(n for n in w.info["targets"] if n.endswith("balance/pan")); put(w, "beaker", pan)
    for _ in range(40):
        Q.step(w.d)
    a = Q.spilled; put(w, "beaker", pan, 1.75)
    for _ in range(100):
        Q.step(w.d)
    check("upright beaker keeps its liquid, a fallen one loses it", a == 0 and Q.spilled + Q.in_flight > 20 and abs(Q.total() - 60) < 1e-6, f"{Q.spilled:.0f} of 60 mL")


def untouched(f):
    from score_labsim import replay
    z = np.load(f); c = json.loads(str(z["scene"])); A = []; w = make_env(c["task"], c["layout"], c["style"], c["seed"], labsim=True); ok = w.rollout(lambda w, a: A.append(np.r_[w.d.qpos, a].astype(np.float32))); on = w.labsim.report(); A = np.array(A)
    same = ok and A.shape[0] == len(z["qpos"]) and bool((A == np.c_[z["qpos"], z["action"]]).all()); check("same states and actions with labsim on", same, os.path.basename(f))
    w = make_env(c["task"], c["layout"], c["style"], c["seed"], labsim=True)
    for _ in replay(w, z):
        pass
    off = w.labsim.report(); num = lambda r: np.array([v[k] for v in r["sample"].values() for k in ("end", "low", "high")] + [v[k] for v in r["storage"].values() for k in ("worst", "out_of_range")])
    check("live and replayed scores agree", np.abs(num(on) - num(off)).max() < .3 and on["touch"] == off["touch"] and on["devices"] == off["devices"], f"largest difference {np.abs(num(on) - num(off)).max():.2f}" + ("" if on["touch"] == off["touch"] else f" {on['touch']} {off['touch']}"))


if __name__ == "__main__":
    physics(); devices(); touch_and_spill(); [untouched(f) for f in sys.argv[1:]]
    print("ALL PASSED" if not FAIL else f"FAILED: {FAIL}"); sys.exit(bool(FAIL))
