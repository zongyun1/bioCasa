"""Instruments that react to what the robot did: a centrifuge that refuses to start, a thermocycler that runs a program, a hotplate that is on.

Machine time does not pass by itself in the benchmark. LabSim.wait(seconds) skips it: temperatures and programs advance while the robot stands still."""
import numpy as np

G = 9.81
IMBALANCE = 10.                                                                  # grams of difference between opposite buckets at which the rotor stops; nominal
SPIN = dict(rpm=4000., radius=.17, ramp=20., seconds=600.)                        # pelleting bacteria; radius to the tube bottom
PCR = dict(cycles=30, steps=((95., 15.), (58., 15.), (72., 30.)), start=(95., 120.), rate=3.)      # temperatures [C], times [s], ramp [C/s]
MASS = dict(tube=23., bottle=300., beaker=90., strip=2.)                          # grams, with content


class Device:
    state, why, t = "idle", "", 0.


class Devices:
    def __init__(self, env, fill=None):
        self.w = env; T = env.info["targets"]; self.fill = fill or {}; self.dev = {}; self.log = []
        for n, t in T.items():
            if t.get("kind") == "button":
                self.dev[n.rsplit("/", 1)[0]] = Device()
        self.knob = {n: n.rsplit("/", 1)[0] for n, t in T.items() if t.get("kind") == "knob"}; self.q0 = {n: float(env.d.joint(env._knob(n)).qpos[0]) for n in self.knob}
        self.hot = env.task["name"] == "store_medium"; self.plates = {h: self.hot for h in self.knob.values()}; self.pressed = set()

    def lid(self, h):
        return next((j for j in self.w.panels if j.startswith(h + "/")), None)

    def load(self, h):
        """Slots of the rotor that hold a tube -> grams."""
        out = {}
        for n, t in self.w.info["targets"].items():
            if n.startswith(h + "/slot"):
                g, _ = self.w.site(n)
                for o in self.w.task["objects"]:
                    p, _ = self.w.obj(o["id"])
                    if np.hypot(*(p - g)[:2]) < t["tol"] + .01 and abs(p[2] - g[2]) < .03:
                        out[n] = self.fill.get(o["id"], MASS.get(o["kind"], 20.))
        return out

    def imbalance(self, h):
        """Difference in grams between two opposite buckets, as one would balance them on a scale. The slots of one bucket lie on the same side of the rotor."""
        S = [n for n in self.w.info["targets"] if n.startswith(h + "/slot")]; P = np.array([self.w.site(n)[0][:2] for n in S]); P = P - P.mean(0)
        axis = np.linalg.svd(P)[2][0]; m = self.load(h); return abs(sum(m.get(n, 0.) * np.sign(p @ axis) for n, p in zip(S, P)))

    def start(self, h):
        x = self.dev[h]; lid = self.lid(h)
        if x.state == "running":
            return
        x.t = 0.; x.state, x.why = "running", ""
        if lid and self.w.d.qpos[self.w.panels[lid].q] > .06:
            x.state, x.why = "refused", "the lid is open"
        elif "centrifuge" in h or "centrifug" in h:
            g = self.imbalance(h)
            if not self.load(h):
                x.why = "empty"
            elif g > IMBALANCE:
                x.state, x.why = "stopped", f"imbalance of {g:.0f} g"
        self.log.append(dict(device=h, state=x.state, why=x.why))

    def step(self, dt, done):
        for n in done - self.pressed:
            h = n.rsplit("/", 1)[0]
            if h in self.dev:
                self.start(h)
        self.pressed |= done
        for n, h in self.knob.items():
            moved = abs(float(self.w.d.joint(self.w._knob(n)).qpos[0]) - self.q0[n]) > .4; self.plates[h] = moved != self.hot
        for h, x in self.dev.items():
            if x.state == "running":
                x.t += dt
                if x.t >= self.length(h):
                    x.state = "finished"

    def length(self, h):
        if "biorad" in h:
            return PCR["start"][1] + PCR["cycles"] * sum(s for _, s in PCR["steps"])
        return SPIN["seconds"]

    def rcf(self, h):
        """Relative centrifugal force right now."""
        x = self.dev[h]
        if x.state != "running" or "biorad" in h:
            return 0.
        w = SPIN["rpm"] * min(1., x.t / SPIN["ramp"], max(0., self.length(h) - x.t) / SPIN["ramp"]) * 2 * np.pi / 60; return w * w * SPIN["radius"] / G

    def temperature(self, h):
        """Set temperature of a block, or None for a device at room temperature."""
        x = self.dev.get(h)
        if x is None or "biorad" not in h or x.state != "running":
            return None
        if x.t < PCR["start"][1]:
            return PCR["start"][0]
        t = (x.t - PCR["start"][1]) % sum(s for _, s in PCR["steps"])
        for T, s in PCR["steps"]:
            if t < s:
                return T
            t -= s
