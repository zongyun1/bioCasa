"""A light version of Harness-VLA (Zhang et al., 2026) for BioCASA: a language model composes a frozen VLA with analytic primitives.

This is our own code after the paper, not the authors' system (github.com/RLinf/RPent): results must be reported as such. Of the two memories only reading is
implemented: memory/global.md and memory/TASK.md are added to the prompt if they exist; the exploration that would write them is not.
The primitives use what a robot would have: joint angles, the images and their depth. No object poses, no map, no success signal.
"""
import importlib.util, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts")]
import kinematics as K                                                           # noqa: E402
import planner                                                                   # noqa: E402
from policy_io import FOV, HEAD, LOOK                                            # noqa: E402

NEEDS_DEPTH = True
STOW, DT = np.array([0, -.9, 0, -2.4, 0, 1.4, .785]), .05
DOWN = np.diag([1., -1, -1]); FORWARD = np.array([[0, 0, 1.], [0, -1, 0], [1, 0, 0]])            # hand rotations: fingers point down / forward


class Harness:
    def __init__(self, args):
        self.a = args; self.vla = self.vla_model = None
        if args.get("vla"):                                                      # the frozen policy: another folder of policy/
            s = importlib.util.spec_from_file_location("vla_deploy", os.path.join(HERE, "..", args["vla"], "deploy_policy.py")); self.vla = importlib.util.module_from_spec(s); s.loader.exec_module(self.vla)
            self.vla_model = self.vla.get_model({**args, "ckpt": args.get("vla_ckpt") or args["ckpt"]})
        self.ask = planner.Script(args["script"]) if args.get("script") else planner.Model(args["model"], args["max_calls"], args["max_usd"])
        self.memory = "".join(f"\n\n{t}\n" + open(p).read() for t, p in (("General lessons:", f"{HERE}/memory/global.md"), ("Lessons for this task:", f"{HERE}/memory/{args.get('task')}.md")) if os.path.exists(p))
        self.log = open(args["log"], "a") if args.get("log") else None; self.reset()

    def reset(self):
        self.queue, self.vla_left, self.vla_text, self.history, self.last, self.turn, self.over = [], 0, "", [], None, 0, False

    # ------------------------------------------------------------ primitives: each fills the queue with actions and returns a remark
    def arm(self, q1, speed=.8):
        q0, g = self.q.copy(), self.g; n = max(2, int(np.ceil(np.abs(q1 - q0).max() / (speed * DT))))
        self.queue += [np.r_[0, 0, 0, q0 + (q1 - q0) * (3 * s**2 - 2 * s**3), g] for s in np.arange(1, n + 1) / n] + [np.r_[0, 0, 0, q1, g]] * 6; self.q = np.array(q1)

    def to(self, p, R):
        lift = K.ik(p, R, self.q)
        if lift is None:
            return f"not done: the arm cannot reach {np.round(p, 2).tolist()}"
        self.arm(lift); return f"moved the fingertips to {np.round(p, 2).tolist()}"

    def call(self, c, obs):
        t = c["tool"]; f = lambda k, d=0.: float(c.get(k, d) or 0)
        if t == "vla_act":
            if self.vla is None:
                return "not done: no VLA is loaded"
            self.vla_left, self.vla_text = int(np.clip(f("steps", 60), 1, 200)), c.get("instruction") or obs["instruction"]; self.vla.reset_model(self.vla_model); return "the VLA ran"
        if t == "move_base":
            d = np.array([f("dx"), f("dy")]); d *= min(1, 1.5 / max(np.linalg.norm(d), 1e-9)); w = float(np.clip(f("dyaw"), -1.6, 1.6)); n = max(4, int(np.ceil(max(np.linalg.norm(d) / .4, abs(w) / .8) / DT))); s = (np.arange(n + 1) / n); s = 3 * s**2 - 2 * s**3; h = w * s
            for i in range(n):                                                   # each action is a motion in the frame of the previous one
                v = (s[i + 1] - s[i]) * d; k = h[i]; self.queue.append(np.r_[np.cos(k) * v[0] + np.sin(k) * v[1], -np.sin(k) * v[0] + np.cos(k) * v[1], h[i + 1] - h[i], self.q, self.g])
            self.queue += [np.r_[0, 0, 0, self.q, self.g]] * 6; return f"drove {np.round(d, 2).tolist()} m and turned {w:.2f} rad, unless something was in the way"
        if t == "move_to":
            n = c.get("camera", "head_left"); p = K.pixel_to_point(K.camera(n, self.q, HEAD, LOOK, FOV), f("u"), f("v"), obs["depth"][n]); return f"the pixel is at {np.round(p, 2).tolist()}; " + self.to(p + [0, 0, f("dz")], FORWARD if c.get("approach") == "forward" else DOWN)
        if t == "move_tip":
            p, R = K.tip(self.q); return self.to(p + [f("dx"), f("dy"), f("dz")], R)
        if t == "gripper":
            self.g = float(np.clip(f("opening"), 0, 1)); self.queue += [np.r_[0, 0, 0, self.q, self.g]] * 12; return "done"
        if t == "stow":
            self.arm(STOW); return "done"
        self.over = True; return "finished"

    def act(self, obs):
        if obs["step"] == 0:
            self.q, self.g = obs["state"][:7].astype(float), 1.
        if self.vla_left > 0:
            self.vla_left -= 1; a = np.asarray(self.vla.get_action(self.vla_model, {**obs, "instruction": self.vla_text}), float); self.q, self.g = a[3:10].copy(), float(np.clip(a[10], 0, 1)); return a
        while not self.queue and not self.over and self.turn < int(self.a["max_turns"]):
            self.turn += 1; p, R = K.tip(obs["state"][:7]); w = float(obs["state"][7])
            text = f"Task: {obs['instruction']}{self.memory}\n\nCalls so far:\n" + ("\n".join(self.history[-20:]) or "none") + f"\n\nNow: fingertips at {np.round(p, 2).tolist()}, fingers point along {np.round(R[:, 2], 1).tolist()}, gripper opening {w:.2f}" + (" (it is closed on something)" if self.g < .1 < w else "") + f". Call {self.turn} of at most {self.a['max_turns']}. Next call?"
            t0 = time.time(); c = self.ask(text, obs["images"]); r = self.call(c, obs); self.history.append(f"{self.turn}. {json.dumps({k: v for k, v in c.items() if k != 'thought'})} -> {r}")
            if self.log:
                self.log.write(json.dumps(dict(step=obs["step"], tip=np.round(p, 3).tolist(), call=c, result=r, seconds=round(time.time() - t0, 1), calls=self.ask.calls, usd=round(self.ask.usd, 4))) + "\n"); self.log.flush()
            if self.vla_left:
                return self.act(obs)
        return self.queue.pop(0) if self.queue else np.r_[0, 0, 0, self.q, self.g]


def get_model(args):
    return Harness(args)


def get_action(model, obs):
    return model.act(obs)


def reset_model(model):
    model.reset()
