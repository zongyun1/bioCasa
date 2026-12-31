"""Temperatures by lumped heat capacity: dT/dt = (T_around - T) / tau, tau = rho c V / (h A), one temperature per object and per compartment.

No gradients inside an object and no latent heat, so a frozen sample that crosses 0 C thaws faster here than in reality."""
import numpy as np

ROOM = 22.
RHO_C = 4.18e6                                                                   # water [J/m3 K]; frozen samples have about half
H_AIR, H_WELL = 10., 200.                                                        # [W/m2 K] still air with radiation; wall contact in a block, ice or rotor
SIZE = dict(tube=.0058, bottle=.0105, beaker=.0085, flask=.011, dish=.0045, tflask=.0035, strip=.0014, cryobox=.0085)        # V / A of the content [m]
ALIQUOT = dict(cells=.0015, dna=.0015, sample=.0015)                                 # small volumes at the bottom of a tube
STORE = {"fms-explosion-proof-cold-storage": ("fridge", 4.), "ult-80c-freezer": ("freezer", -80.), "thermo-heracell-vios-160i": ("incubator", 37.), "infors-multitron-pro": ("incubator", 37.)}
WELL = dict(ice_box=0., heat_block=42.)
TAU_OPEN, TAU_CLOSED = 120., 600.                                                # air of a compartment [s]: towards the room with the door wide open, back when closed
BAND = dict(fridge=(-1e9, 8.), freezer=(-1e9, -60.), incubator=(35., 1e9))         # outside: the compartment counts as out of range
PLATE_ON, TAU_PLATE = 100., 180.                                                 # surface of the hotplate


class Thermal:
    def __init__(self, env):
        self.w = env; T = env.info["targets"]; self.T = {}; self.box = {}; self.item = {}
        for n in T:
            h = n.rsplit("/", 1)[0]; self.item[n] = h.split("_", 2)[2] if h.count("_") >= 2 else h
        for n, t in T.items():
            if t.get("part") and self.item[n] in STORE:
                self.box[n.rsplit("/", 1)[0]] = [*STORE[self.item[n]], n.rsplit("/", 1)[0] + "/" + t["part"]]
        self.air = {h: b[1] for h, b in self.box.items()}; self.worst = dict(self.air); self.out = {h: 0. for h in self.box}; self.plate = {}
        self.names = [n for n in T if T[n].get("kind") not in ("button", "knob", "drop")]; self.xyz = np.array([env.site(n)[0] for n in self.names]); self.tol = np.array([T[n]["tol"] for n in self.names])
        self.size = {o["id"]: ALIQUOT.get(o["id"], SIZE[o["kind"]]) if o["kind"] == "tube" else SIZE[o["kind"]] for o in env.task["objects"]}
        for o in env.task["objects"]:
            self.T[o["id"]] = self.start(o)
        self.trace = {k: [v] for k, v in self.T.items()}; self.lo, self.hi = dict(self.T), dict(self.T); self.clock = 0.

    def start(self, o):
        i = self.item[o["at"]]
        return STORE[i][1] if i in STORE else WELL.get(i, 37. if "bioshake" in i else PLATE_ON * .6 if "hotplate" in i and self.w.task["name"] == "store_medium" else ROOM)

    def where(self, p):
        """The place an object stands in, or None in the hand or on the way."""
        d = self.xyz - p; k = np.flatnonzero((np.hypot(d[:, 0], d[:, 1]) < self.tol + .01) & (abs(d[:, 2]) < .03)); return self.names[k[0]] if len(k) else None

    def around(self, p, devices):
        n = self.where(p)
        if n is None:
            return ROOM, H_AIR
        h, i = n.rsplit("/", 1)[0], self.item[n]
        if h in self.air:
            return self.air[h], H_AIR
        if i in WELL:
            return WELL[i], H_WELL
        if "hotplate" in i:
            return self.plate.get(h, ROOM), H_WELL
        t = devices.temperature(h)
        return (ROOM, H_AIR) if t is None else (t, H_WELL)

    def step(self, dt, devices, opening):
        self.clock += dt
        for h, (kind, set_, joint) in self.box.items():
            f = min(1., opening[joint]); a = self.air[h]; a += dt * (f * (ROOM - a) / TAU_OPEN + (1 - f) * (set_ - a) / TAU_CLOSED); self.air[h] = a; lo, hi = BAND[kind]
            self.worst[h] = max(self.worst[h], a) if set_ < ROOM else min(self.worst[h], a); self.out[h] += dt * (not lo <= a <= hi)
        for h, on in devices.plates.items():
            t = self.plate.setdefault(h, PLATE_ON if on else ROOM); self.plate[h] = t + dt * ((PLATE_ON if on else ROOM) - t) / TAU_PLATE
        for o in self.w.task["objects"]:
            i = o["id"]; T, h = self.around(self.w.obj(i)[0], devices); tau = RHO_C * (.5 if self.T[i] < 0 else 1.) * self.size[i] / h
            self.T[i] = T + (self.T[i] - T) * np.exp(-dt / tau); self.lo[i], self.hi[i] = min(self.lo[i], self.T[i]), max(self.hi[i], self.T[i])
        if self.clock >= len(self.trace[next(iter(self.trace))]):                   # once a second
            for i, t in self.T.items():
                self.trace[i].append(round(float(t), 2))
