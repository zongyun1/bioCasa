"""Base class of all tasks: builds a laboratory, places the objects, steps the simulator and checks success.

Actions are absolute: [base x, y, yaw, 7 joint angles, gripper opening 0..1] at 20 Hz.
"""
import json, os
import mujoco
import numpy as np
from .lab.build import TRAVEL, build_lab, show_lids
from .lab.objects import add_object
from .robot.expert import OPEN_DOOR, OPEN_LID, Expert
from .robot.panel import Panel
from .robot.planner import Planner, PlanError
from .utils.resolver import Resolver
from .utils.sim import CTRL_DT, ROOT, SIM_DT, TIP


def instruction(name):
    with open(os.path.join(ROOT, "description", "task_instruction", name + ".json")) as f:
        return json.load(f)["full_description"]


class Base_Task(Expert):
    """Subclasses define load_actors() and play_once(); see any task file in this folder."""
    zh = ""                                                                   # Chinese title, shown on web pages

    # ------------------------------------------------------------ what a task file defines
    def load_actors(self):
        """Place the loose objects with add_object() and open what is open at the start with set_open()."""
        raise NotImplementedError

    def play_once(self):
        """List the steps in order with pick_place(), open_part(), close_part(), press() and turn(). This declares the workflow;
        the expert plans the motions, and success is checked step by step against the same list."""
        raise NotImplementedError

    def add_object(self, name, kind, at):
        self._spec["objects"].append(dict(id=name, kind=kind, at=at))

    def set_open(self, part, fraction=1):
        self._spec.setdefault("start", {})[part] = fraction

    def _do(self, op, **k):
        self._spec["skills"].append(dict(op=op, **k))

    def pick_place(self, name, target):
        self._do("pick_place", object=name, target=target)

    def open_part(self, part):
        self._do("open", part=part)

    def close_part(self, part):
        self._do("close", part=part)

    def press(self, control):
        self._do("press", control=control)

    def turn(self, control):
        self._do("turn", control=control)

    @classmethod
    def spec(cls):
        """The task as plain data: name, text, objects, start, skills. Needs no simulator."""
        t = object.__new__(cls); t._spec = dict(name=cls.__name__, zh=cls.zh, text=instruction(cls.__name__), objects=[], skills=[])
        t.load_actors(); t.play_once()
        return t._spec

    # ------------------------------------------------------------ simulation
    def __init__(self, layout="island", style="maple_black", seed=0, visual=False, task=None, labsim=False):
        """task: a task as plain data instead of the one this class defines (used by code_gen).
        labsim=True: also follow temperatures, contamination, instruments and open liquids, see envs/labsim. It reads the state and changes nothing.
        visual=False leaves out everything that is only for looks: same physics, 1/60 of the memory. Render by replaying qpos in a visual=True world."""
        task = task or self.spec()
        self.layout, self.style, self.seed, self.task = layout, style, seed, task
        self.rng = np.random.default_rng(seed + 1000)
        s, self.info = build_lab(layout, style, seed, extra=self._add)
        s.compiler.discardvisual = not visual
        self.m = m = s.compile(); self.d = mujoco.MjData(m); mujoco.mj_forward(m, self.d)
        try:
            self.task = task = Resolver(self.info, lambda n: self.site(n)[0]).task(task)              # item names -> this lab's names
        except LookupError as e:
            raise PlanError(str(e))
        self.skills, self.instruction = task["skills"], task.get("text", "")
        J = lambda n: int(m.joint(n).qposadr[0])
        self.aq, self.bq = [J(f"joint{i}") for i in range(1, 8)], [J(n) for n in ("base_x", "base_y", "base_yaw")]
        self.fq = [J("finger_joint1"), J("finger_joint2")]; self.oq = {o["id"]: J(o["id"]) for o in task["objects"]}
        self.ctrl = [m.actuator(n).id for n in ("base_x", "base_y", "base_yaw", *[f"actuator{i}" for i in range(1, 8)], "actuator8")]
        self.home = np.array(self.info["stations"][0][:3]); self.hand = m.body("hand").id
        self.fingers = {m.body(n).id for n in ("left_finger", "right_finger")}
        self.parts = {o["joint"]: o for o in self.info["objects"] if o.get("joint") and "knob" not in o["joint"]}
        mujoco.mj_forward(m, self.d)
        self.panels = {j: Panel(m, self.d, j) for j in self.parts if not j.endswith("/sash")}
        a = self.ctrl[3:10]; v = [int(m.joint(f"joint{i}").dofadr[0]) for i in range(1, 8)]
        self.lag = (m.dof_damping[v] - m.actuator_biasprm[a, 2]) / m.actuator_gainprm[a, 0]              # seconds the arm trails a moving target
        self.reset(); self.plan = Planner(self)
        if visual:
            show_lids(m)
        self.labsim = None
        if labsim:
            from .labsim import LabSim
            self.labsim = LabSim(self)

    # ------------------------------------------------------------ scene
    def _add(self, s, mats, info, rng):
        for i, o in enumerate(self.task["objects"]):
            add_object(s, mats, o["id"], o["kind"], [0, 0, -5 - i], 0, rng)                           # moved to its place in reset()

    def site(self, n, d=None):
        d = d or self.d; i = self.m.site(n).id
        return d.site_xpos[i].copy(), d.site_xmat[i].reshape(3, 3).copy()

    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d); r = np.random.default_rng(self.seed + 2000)
        for j in self.panels:
            f = self.task.get("start", {}).get(j, 0)
            d.qpos[self.panels[j].q] = f * (OPEN_DOOR if abs(self.panels[j].a[2]) > .7 else OPEN_LID) if f != "ajar" else np.arcsin(.10 / self.panels[j].up[0])
        for j in self.parts:
            if j.endswith("/sash"):
                d.joint(j).qpos[0] = .34
        for i, q in zip(self.aq, TRAVEL):
            d.qpos[i] = q
        d.qpos[self.fq] = .04
        mujoco.mj_forward(m, d)
        for o in self.task["objects"]:
            p, R = self.site(o["at"]); T = self.info["targets"][o["at"]]; a = self.oq[o["id"]]
            j = min(.35 * T["tol"], .012) if T["tol"] > .015 else 0
            yaw = np.arctan2(R[1, 0], R[0, 0]) + (r.uniform(-.25, .25) if j else 0); p = p + R @ [r.uniform(-j, j), r.uniform(-j, j), .001]
            d.qpos[a:a + 3] = p; d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.act = np.r_[self.home, TRAVEL, 1.]; self._send(self.act)
        mujoco.mj_forward(m, d); mujoco.mj_step(m, d, 100)
        self.t, self.stage, self.hold, self.done, self.log = 0, 0, 0, set(), []
        self.knob0 = {n: float(d.joint(self._knob(n)).qpos[0]) for n, t in self.info["targets"].items() if t.get("kind") == "knob"}
        self.p0 = {o: self.obj(o)[0] for o in self.oq}

    def _knob(self, n):
        return n.rsplit("/", 1)[0] + "/" + self.info["targets"][n]["joint"]

    def _send(self, a):
        self.d.ctrl[self.ctrl[:3]] = a[:3] - self.home; self.d.ctrl[self.ctrl[3:10]] = a[3:10]; self.d.ctrl[self.ctrl[10]] = 255 * a[10]

    def obj(self, n):
        b = self.m.body(n).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def tip(self):
        R = self.d.xmat[self.hand].reshape(3, 3).copy()
        return self.d.xpos[self.hand] + TIP * R[:, 2], R

    # ------------------------------------------------------------ checks
    def holds(self, s):
        op, d = s["op"], self.d
        if op in ("open", "close"):
            p = self.panels[s["part"]]; q = d.qpos[p.q]
            return bool(q > (1.1 if abs(p.a[2]) > .7 else .95)) if op == "open" else bool(q < .06)
        if op in ("press", "turn"):
            return s["control"] in self.done
        p, R = self.obj(s["object"]); T = self.info["targets"][s["target"]]; g, _ = self.site(s["target"])
        free = d.qpos[self.fq].sum() > .06 or np.linalg.norm(self.tip()[0] - p) > .20
        if T.get("kind") == "drop":
            return bool(np.hypot(*(p - g)[:2]) < .16 and p[2] < g[2] - .03 and free)
        return bool(np.hypot(*(p - g)[:2]) < T["tol"] + .006 and abs(p[2] - g[2]) < .018 and R[2, 2] > .94 and free)

    def step(self, a):
        a = np.asarray(a, float); self.act = a; self._send(a)
        mujoco.mj_step(self.m, self.d, nstep=round(CTRL_DT / SIM_DT)); self.t += 1
        now = self.skills[self.stage] if self.stage < len(self.skills) else None
        if now and now["op"] == "press":
            p, _ = self.site(now["control"])
            for i in range(self.d.ncon):
                c = self.d.contact[i]
                if (self.m.geom_bodyid[c.geom1] in self.fingers) != (self.m.geom_bodyid[c.geom2] in self.fingers) and np.linalg.norm(c.pos - p) < .025:
                    self.done.add(now["control"])
        if now and now["op"] == "turn" and abs(self.d.joint(self._knob(now["control"])).qpos[0] - self.knob0[now["control"]]) > .8:
            self.done.add(now["control"])
        if getattr(self, "labsim", None):
            self.labsim.step()
        while self.stage < len(self.skills) and self.holds(self.skills[self.stage]):
            self.stage += 1; self.log.append(self.t)
        last = {s.get("part") or s.get("control") or s["object"]: s for s in self.skills}
        self.hold = self.hold + 1 if self.stage == len(self.skills) and all(self.holds(s) for s in last.values()) else 0
        return self.hold >= 5

    def explain(self):
        if self.stage == len(self.skills):
            last = {s.get("part") or s.get("control") or s["object"]: s for s in self.skills}
            return "every step was done but this did not last: " + "; ".join(f"{s['op']} {n}" for n, s in last.items() if not self.holds(s))
        return f"step {self.stage + 1}/{len(self.skills)} {self.skills[self.stage]}: {getattr(self, 'why', 'not finished')} | first try: {next((t for t in getattr(self, 'trail', []) if t != 'ok'), '-')}"
