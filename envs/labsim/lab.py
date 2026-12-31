import numpy as np
from .devices import Devices
from .thermal import Thermal
from .touch import Touch

FILL = dict(beaker=dict(medium=60.))                                             # mL in open vessels; every other container has a cap or a lid


class LabSim:
    def __init__(self, env, liquid=True):
        self.w, self.dt, self.t = env, .05, 0.; self.devices = Devices(env); self.thermal = Thermal(env); self.touch = Touch(env); self.liquid = None; self.carried = set()
        V = {o["id"]: dict(kind="lab_beaker@0.86", fill=FILL[o["kind"]]) for o in env.task["objects"] if o["kind"] in FILL}
        if liquid and V:
            from ..liquid import LiquidSystem
            self.liquid = LiquidSystem(env.m, V, couple_mass=False)                 # weightless here: the demonstrations were made without liquid

    def opening(self):
        return {j: max(0., float(self.w.d.qpos[p.q])) / 1.5 for j, p in self.w.panels.items()}

    def step(self):
        """Once per control step, after the physics."""
        self.t += self.dt; self.devices.step(self.dt, self.w.done); self.touch.step(self.t); self.thermal.step(self.dt, self.devices, self.opening())
        if self.liquid:
            self.liquid.step(self.w.d)

    def wait(self, seconds, dt=1.):
        """Let machine time pass while nothing moves."""
        for _ in range(int(np.ceil(seconds / dt))):
            self.t += dt; self.devices.step(dt, self.w.done); self.thermal.step(dt, self.devices, self.opening())

    def report(self):
        th, short = self.thermal, lambda n: n.split("_", 2)[2] if n.count("_") >= 2 else n; r = {}
        r["sample"] = {o["id"]: dict(start=round(th.trace[o["id"]][0], 1), end=round(float(th.T[o["id"]]), 1), low=round(float(th.lo[o["id"]]), 1), high=round(float(th.hi[o["id"]]), 1)) for o in self.w.task["objects"]}
        used = {s["part"] for s in self.w.skills if "part" in s}; r["storage"] = {short(h): dict(kind=b[0], worst=round(float(th.worst[h]), 1), out_of_range=round(th.out[h], 1)) for h, b in th.box.items() if b[2] in used}
        r["touch"] = dict(sources=sorted(self.touch.source), reached=[short(n) for n in self.touch.reached()]); r["devices"] = [dict(x, device=short(x["device"])) for x in self.devices.log]
        if self.liquid:
            r["liquid"] = dict(start=sum(sum(v.values()) for v in FILL.values()), spilled=round(self.liquid.spilled, 2), left=round(sum(self.liquid.volume(n) for n in self.liquid.vessels), 2))
        return r
