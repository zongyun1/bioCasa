"""Liquids by volume bookkeeping: horizontal free surface, weir flow over the lip, ballistic stream, pipettes.

All public volumes are millilitres. Nothing is added to the MuJoCo model: call step(data) once per control step and
draw(scene) after Renderer.update_scene. The liquid's weight is felt by the vessel's body (couple_mass)."""
import copy
import mujoco
import numpy as np
from .shapes import Shape, shape

G, ML = 9.81, 1e-6
SUB = 5
COLORS = dict(water=(.62, .80, .90), medium=(.88, .24, .32), buffer=(.55, .75, .90), agar=(.93, .80, .45), dna=(.35, .45, .85), dye=(.12, .30, .80),
              bacteria=(.90, .84, .60), ethanol=(.80, .88, .90), lysis=(.30, .55, .85), neutral=(.95, .93, .80), stain=(.50, .20, .60))


class Vessel:
    def __init__(self, name, body, shp, pos, R, vol, closed):
        self.name, self.body, self.shape, self.pos, self.R, self.vol, self.closed = name, body, shp, pos, R, vol, closed
        self.s, self.sd, self.v_prev = np.zeros(2), np.zeros(2), None          # slosh angle, its rate
        self.lip_prev = None
        self.poured = 0.                                                          # mL that ever left over the lip


class Pipette:
    """tip/axis in the tool body's frame (axis points out of the tip). capacity mL is the dialled stroke volume."""

    def __init__(self, name, body, tip, axis, capacity, rate, residue, bore):
        self.name, self.body, self.tip, self.axis = name, body, np.array(tip, float), np.array(axis, float)
        self.capacity, self.rate, self.residue, self.bore = capacity, rate, residue, bore
        self.plunger = self.target = 0.                                          # 0 released, 1 pressed
        self.stack = []                                                          # drawn segments, tip-most last: volume vector or float (air)


class LiquidSystem:
    def __init__(self, model, vessels, tools=None, colors=None, slosh=True, couple_mass=True, dt=.05, seed=0, pipette_cv=0.):
        """vessels: {name: dict(kind=str|Shape, body=<body name, default name>, fill={species: mL}, pos=(0,0,0), quat=None, closed=False)}
        tools:   {name: dict(body=<body name>, tip=(x,y,z), axis=(0,0,-1), capacity=mL, rate=mL/s, residue=fraction left in the tip, bore=drawn radius)}"""
        self.m, self.dt, self.slosh, self.couple = model, dt, slosh, couple_mass
        self.rng, self.cv = np.random.default_rng(seed), pipette_cv
        sp = []
        for v in vessels.values():
            sp += [s for s in v.get("fill", {}) if s not in sp]
        self.species, self.colors = sp or ["water"], {**COLORS, **(colors or {})}
        self.rgb = np.array([self.colors.get(s, (.6, .75, .9)) for s in self.species])
        self.vessels, self.tools = {}, {}
        bid = lambda b: self._id(b)
        for n, v in vessels.items():
            shp = v["kind"] if isinstance(v["kind"], Shape) else shape(v["kind"])
            q = np.array(v.get("quat") or (1, 0, 0, 0), float); R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
            vol = np.array([float(v.get("fill", {}).get(s, 0)) for s in self.species])
            if vol.sum() > shp.capacity:
                raise ValueError(f"vessel '{n}': {vol.sum():.1f} mL does not fit, it holds {shp.capacity:.1f} mL")
            self.vessels[n] = Vessel(n, bid(v.get("body", n)), shp, np.array(v.get("pos", (0, 0, 0)), float), R.reshape(3, 3), vol, bool(v.get("closed")))
        for n, t in (tools or {}).items():
            self.tools[n] = Pipette(n, bid(t["body"]), t["tip"], t.get("axis", (0, 0, -1)), t["capacity"], t.get("rate", t["capacity"] * 1.2), t.get("residue", 0.), t.get("bore", .0024))
        self.base = {v.body: (model.body_mass[v.body], model.body_ipos[v.body].copy(), model.body_inertia[v.body].copy()) for v in self.vessels.values()}
        self.sub0 = model.body_subtreemass.copy()
        self.P = []                                                                # parcels in flight: [pos, vel, vol vector, owner|None, source, serial, first flight time|None, moving things it already ran off]
        self.spill, self.puddles, self.serial, self.t = np.zeros(len(self.species)), [], 0, 0
        self.total0 = self.total(); self._geom = np.zeros(1, np.int32); self._mass_key = None

    def _id(self, b):
        i = b if isinstance(b, (int, np.integer)) else mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, b)
        if i < 0:
            raise KeyError(f"no body named '{b}'")
        return int(i)

    # ------------------------------------------------ queries
    def _d(self, v):
        return {s: float(x) for s, x in zip(self.species, v) if x > 1e-9}

    def volume(self, name):
        if name in self.tools:
            return float(sum(s.sum() for s in self.tools[name].stack if not isinstance(s, float)))
        return float(self.vessels[name].vol.sum())

    def contents(self, name):
        if name in self.tools:
            return self._d(sum((s for s in self.tools[name].stack if not isinstance(s, float)), np.zeros(len(self.species))))
        return self._d(self.vessels[name].vol)

    @property
    def spilled(self):
        return float(self.spill.sum())

    @property
    def in_flight(self):
        return float(sum(p[2].sum() for p in self.P))

    def total(self):
        """Everything, everywhere; constant over time."""
        return float(sum(v.vol.sum() for v in self.vessels.values()) + sum(self.volume(t) for t in self.tools) + self.in_flight + self.spilled)

    def obs(self):
        """Fixed-size vector for datasets: vessel volumes, tool volumes, plungers, spilled, in flight."""
        return np.array([*(self.volume(n) for n in self.vessels), *(self.volume(n) for n in self.tools), *(t.plunger for t in self.tools.values()), self.spilled, self.in_flight])

    def pose(self, data, name):
        v = self.vessels[name]; B = data.xmat[v.body].reshape(3, 3)
        return data.xpos[v.body] + B @ v.pos, B @ v.R

    def surface(self, data, name):
        """World height of the free surface (at rest)."""
        v = self.vessels[name]; p, R = self.pose(data, name)
        return float(p[2] + v.shape.level(v.vol.sum(), np.arccos(np.clip(R[2, 2], -1, 1))))

    # ------------------------------------------------ record / replay
    KEYS = ("P", "spill", "puddles", "serial", "t")

    def state(self):
        return copy.deepcopy(dict(vessels={n: (v.vol, v.s, v.sd, v.v_prev, v.lip_prev, v.poured) for n, v in self.vessels.items()},
                                  tools={n: (t.plunger, t.target, t.stack) for n, t in self.tools.items()}, rng=self.rng.bit_generator.state, **{k: getattr(self, k) for k in self.KEYS}))

    def set_state(self, s):
        s = copy.deepcopy(s)
        for n, x in s["vessels"].items():
            v = self.vessels[n]; v.vol, v.s, v.sd, v.v_prev, v.lip_prev, v.poured = x
        for n, x in s["tools"].items():
            t = self.tools[n]; t.plunger, t.target, t.stack = x
        self.rng.bit_generator.state = s["rng"]
        for k in self.KEYS:
            setattr(self, k, s[k])
        self._weigh()

    # ------------------------------------------------ dynamics
    def set_plunger(self, tool, x):
        """0 released, 1 fully pressed; the plunger follows at the tool's rate. Press, dip, release = aspirate. Press again = dispense."""
        self.tools[tool].target = float(np.clip(x, 0, 1))

    def step(self, data):
        pose = {}
        for n, v in self.vessels.items():
            p, R = self.pose(data, n); pose[n] = (p, R)
            self._slosh(data, v)
            up = np.array([v.s[0], v.s[1], 1.]); up /= np.linalg.norm(up)
            cos = float(np.clip(up @ R[:, 2], -1, 1)); tilt = float(np.arccos(cos))
            lean = up - cos * R[:, 2]; k = np.linalg.norm(lean)                       # uphill direction in the rim plane
            out = -lean / k if k > 1e-6 else R[:, 0]
            lip = p + R[:, 2] * v.shape.zr + out * v.shape.rr
            if not v.closed and v.vol.sum() > v.shape.brim(tilt) - 1e-9 and v.vol.sum() > 0:
                self._pour(v, up, tilt, lip, out)
            v.lip_prev = lip
        for t in self.tools.values():
            self._pipette(data, t, pose)
        self._fly(data, pose)
        self._weigh(); self.t += 1

    def _slosh(self, data, v):
        if not self.slosh:
            return
        w = np.zeros(6); mujoco.mj_objectVelocity(self.m, data, mujoco.mjtObj.mjOBJ_XBODY, v.body, w, 0); vel = w[3:6]
        a = np.zeros(2) if v.v_prev is None else np.clip((vel - v.v_prev)[:2] / self.dt / G, -.6, .6)
        v.v_prev = vel.copy()
        if v.vol.sum() <= 0 or (np.abs(a).max() < 1e-4 and np.abs(v.s).max() < 1e-4 and np.abs(v.sd).max() < 1e-3):
            v.s[:] = 0; v.sd[:] = 0; return
        z = v.shape.z0 + max(1e-3, v.shape.level(v.vol.sum(), 0.) - v.shape.z0); k = 1.84 / v.shape.radius(z)
        o = np.sqrt(G * k * np.tanh(k * (z - v.shape.z0))); h = self.dt / 20
        for _ in range(20):                                                          # first lateral mode of a cylinder, lightly damped
            v.sd += h * (o * o * (a - v.s) - 2 * .12 * o * v.sd); v.s += h * v.sd
        np.clip(v.s, -.7, .7, out=v.s)

    def _pour(self, v, up, tilt, lip, out):
        S, h = v.shape, self.dt / SUB; r = S.rr; prev = v.lip_prev if v.lip_prev is not None else lip
        vlip = (lip - prev) / self.dt; vlip = vlip if np.linalg.norm(vlip) < 2 else np.zeros(3)
        zlip = S.zr * np.cos(tilt) - r * np.sin(tilt); brim = S.brim(tilt); sn = max(np.sin(tilt), .02)
        for i in range(SUB):
            V = v.vol.sum(); excess = V - brim
            if excess <= 1e-9:
                return
            H = S.level(V, tilt) - zlip                                                # head over the lip
            if H < 1e-4:
                return
            w = min(H / sn, 2 * r); x = (np.arange(12) + .5) / 12 * w                     # wetted strip of the opening
            y = np.maximum(H - x * sn, 0); b = 2 * np.sqrt(np.maximum(r * r - (r - x) ** 2, 0)); dA = b * w / 12
            Q = .6 * float((np.sqrt(2 * G * y) * dA).sum()); fill = float(dA.sum()) / (np.pi * r * r)
            glug = .4 * np.pi * r * r * np.sqrt(G * 2 * r)                               # neck running full: air has to come back in
            Q = Q * (1 - fill ** 4) + min(Q, glug) * fill ** 4
            q = min(Q / ML * h, excess * .5)                                             # mL this substep
            d = v.vol * (q / V); v.vol = v.vol - d; v.poured += q
            speed = .6 * np.sqrt(2 * G * H * .5); dirh = out.copy(); dirh[2] = min(dirh[2], 0)
            f = (i + 1) / SUB
            self._emit(prev + (lip - prev) * f + out * .002, vlip + speed * dirh, d, v.name, h * (SUB - 1 - i))

    def _emit(self, pos, vel, vol, src, age=0.):
        self.P.append([np.array(pos, float), np.array(vel, float), vol, None, src, self.serial, age, ()]); self.serial += 1

    def _pipette(self, data, t, pose):
        d = np.clip(t.target - t.plunger, -t.rate * self.dt / t.capacity, t.rate * self.dt / t.capacity)
        if d == 0:
            return
        t.plunger += d; q = abs(d) * t.capacity
        B = data.xmat[t.body].reshape(3, 3); tip = data.xpos[t.body] + B @ t.tip
        host = None
        for n, v in self.vessels.items():
            p, R = pose[n]; x = R.T @ (tip - p)
            if not v.closed and v.shape.z0 - .004 < x[2] < v.shape.zr and np.hypot(*x[:2]) < v.shape.radius(x[2]) + .001:
                host = v; break
        if d < 0:                                                                       # plunger returns: draw
            if self.cv:
                q *= 1 + self.cv * self.rng.standard_normal()
            got = 0.
            if host is not None and host.vol.sum() > 0:
                p, R = pose[host.name]; tl = float(np.arccos(np.clip(R[2, 2], -1, 1)))
                for _ in range(4):                                                       # the level falls while drawing
                    V = host.vol.sum()
                    if V <= 0 or p[2] + host.shape.level(V, tl) < tip[2]:
                        break
                    c = min(q / 4, V); s = host.vol * (c / V); host.vol = host.vol - s; got += c
                    if t.stack and not isinstance(t.stack[-1], float):
                        t.stack[-1] = t.stack[-1] + s
                    else:
                        t.stack.append(s)
            if q - got > 1e-12:
                if t.stack and isinstance(t.stack[-1], float):
                    t.stack[-1] += q - got
                else:
                    t.stack.append(float(q - got))
            return
        out = np.zeros(len(self.species)); last = t.plunger >= 1 - 1e-9
        while t.stack and (q > 1e-12 or last):                                           # full press is the blow-out stop: empty the tip
            s = t.stack[-1]; n = s if isinstance(s, float) else s.sum()
            if n > q and not last:
                if isinstance(s, float):
                    t.stack[-1] = s - q
                else:
                    out += s * (q / n); t.stack[-1] = s * (1 - q / n)
                q = 0
            else:
                out += 0 if isinstance(s, float) else s; q = max(0, q - n); t.stack.pop()
        if last and t.residue and out.sum() > 0:
            keep = out * t.residue; out = out - keep; t.stack.append(keep)
        if out.sum() > 0:
            if host is not None and pose[host.name][0][2] + host.shape.level(host.vol.sum(), 0.) >= tip[2] and pose[host.name][1][2, 2] > .9:
                host.vol = host.vol + out                                                   # tip under the surface
            else:
                a = B @ t.axis; v0 = min(.6, 1e-6 * out.sum() / self.dt / (np.pi * .0009 ** 2))
                for i in range(SUB):
                    self._emit(tip + a * .001, a * v0, out / SUB, t.name, self.dt / SUB * (SUB - 1 - i))
                    if host is not None:
                        self.P[-1][3] = host.name

    def _fly(self, data, pose):
        keep, g = [], np.array([0, 0, -G])
        for q in self.P:
            born, T = q[6] is not None, self.dt if q[6] is None else q[6]; q[6] = None
            a = q[0].copy(); b = a + q[1] * T + .5 * g * T * T; vel = q[1] + g * T
            done = False
            for n, v in (self.vessels.items() if q[3] is None else ()):
                if v.closed or n == q[4]:
                    continue
                p, R = pose[n]
                za, zb = R[:, 2] @ (a - p) - v.shape.zr, R[:, 2] @ (b - p) - v.shape.zr
                if born and za < 0:                                                          # lip or tip already inside this vessel
                    x = R.T @ (a - p)
                    if x[2] > v.shape.z0 and np.hypot(x[0], x[1]) < v.shape.radius(x[2]):
                        q[3] = n; break
                if za >= 0 > zb:                                                            # crossed the plane of this opening
                    x = R.T @ (a + (b - a) * za / (za - zb) - p)
                    if np.hypot(x[0], x[1]) < v.shape.rr:
                        q[3] = n; break
            if q[3] is not None:                                                         # inside a vessel: fall to its surface
                v = self.vessels[q[3]]; p, R = pose[q[3]]; x = R.T @ (b - p)
                top = p[2] + v.shape.level(v.vol.sum(), float(np.arccos(np.clip(R[2, 2], -1, 1))))
                if b[2] <= top or x[2] <= v.shape.z0:
                    v.vol = v.vol + q[2]; done = True
                else:                                                                      # the wall guides it down
                    r, lim = np.hypot(x[0], x[1]), v.shape.radius(x[2]) * .9
                    if r > lim:
                        x[:2] *= lim / r; b = p + R @ x; vel = vel * [.2, .2, 1]
            else:
                src = self.vessels.get(q[4]) or self.tools.get(q[4]); o = a
                for _ in range(8):
                    D = b - o; L = np.linalg.norm(D)
                    f = mujoco.mj_ray(self.m, data, o, D / L, None, 1, src.body, self._geom) if L > 1e-7 else -1.
                    if not 0 <= f <= L:
                        break
                    hit = o + D * (f / L); root = int(self.m.body_rootid[self.m.geom_bodyid[self._geom[0]]])
                    if root == 0 or not self.m.body_dofnum[root]:
                        self.spill = self.spill + q[2]; self._puddle(hit, q[2]); done = True; break
                    if root not in q[7]:                                                  # hand, arm or loose labware: slows down, runs off and drips on
                        q[7] += (root,); vel = np.array([0, 0, min(vel[2], 0) * .3]); b = hit + [0, 0, -.004]
                    o = hit + D / L * .0015
                if not done and b[2] < -.5:
                    self.spill = self.spill + q[2]; done = True
            if not done:
                q[0], q[1] = b, vel; keep.append(q)
        self.P = keep

    def _puddle(self, pos, vol):
        for u in self.puddles:
            if np.hypot(*(u[0] - pos)[:2]) < .03 + np.sqrt(u[1].sum() * ML / (np.pi * .0015)) and abs(u[0][2] - pos[2]) < .01:
                w = vol.sum() / (u[1].sum() + vol.sum()); u[0] = u[0] + w * (pos - u[0]); u[1] = u[1] + vol; return
        self.puddles.append([np.array(pos), vol.copy()])

    def _weigh(self):
        if not self.couple:
            return
        add = {}
        for v in self.vessels.values():
            if v.body and self.m.body_dofnum[self.m.body_rootid[v.body]]:
                add.setdefault(v.body, []).append((v.vol.sum() * 1e-3, v))
        key = tuple(round(sum(x[0] for x in a), 7) for a in add.values())
        if key == self._mass_key:
            return
        self._mass_key = key; self.m.body_subtreemass[:] = self.sub0
        for b, a in add.items():
            m0, c0, I0 = self.base[b]; M = m0 + sum(x[0] for x in a); c = m0 * c0
            for w, v in a:                                                                # as a point load at mid depth
                z = (v.shape.z0 + v.shape.level(v.vol.sum(), 0.)) / 2; c = c + w * (v.pos + v.R @ [0, 0, z])
            self.m.body_mass[b], self.m.body_ipos[b], self.m.body_inertia[b] = M, c / M, I0 * M / m0
            i = b
            while i >= 0:
                self.m.body_subtreemass[i] += M - m0
                if i == 0:
                    break
                i = self.m.body_parentid[i]

    # ------------------------------------------------ drawing
    def color(self, vol, a=1.):
        n = vol.sum()
        return np.array([*((self.rgb * vol[:, None]).sum(0) / n if n > 0 else self.rgb[0]), a], np.float32)

    def draw(self, scene, data):
        """Add surfaces, streams, tip contents and puddles to an mjvScene. Costs no bodies, geoms or DOFs."""
        for n, v in self.vessels.items():
            V = v.vol.sum()
            if V < .02:
                continue
            p, R = self.pose(data, n); up = np.array([v.s[0], v.s[1], 1.]); up /= np.linalg.norm(up)
            tilt = float(np.arccos(np.clip(up @ R[:, 2], -1, 1))); h = v.shape.level(V, tilt)
            body, top = clip_below(v.shape.mesh, R.T @ up, h); c = self.color(v.vol)
            self._tris(scene, body @ R.T + p, c); c2 = c.copy(); c2[:3] = np.minimum(1, c2[:3] * 1.12 + .04)
            self._tris(scene, top @ R.T + p, c2)
        last = {}
        for q in self.P:
            o = last.get(q[4]); r = float(np.clip(np.sqrt(q[2].sum() * ML / (self.dt / SUB) / np.pi / max(np.linalg.norm(q[1]), .15)), .0006, .008))
            if o is not None and q[5] - o[5] <= 2 and np.linalg.norm(o[0] - q[0]) < .12:
                self._capsule(scene, o[0], q[0], r, self.color(q[2]))
            else:
                self._ellipsoid(scene, q[0], [r, r, r * 1.5], self.color(q[2]))
            last[q[4]] = q
        for pos, vol in self.puddles[-60:]:
            r = np.sqrt(vol.sum() * ML / (np.pi * .0015))
            self._ellipsoid(scene, pos + [0, 0, .0006], [r * 1.15, r, .0014], self.color(vol))
        for t in self.tools.values():
            V = self.volume(t.name)
            if V > 1e-6:
                B = data.xmat[t.body].reshape(3, 3); tip = data.xpos[t.body] + B @ t.tip; r = t.bore
                L = min(V * ML / (np.pi * r * r), .2); vol = sum(s for s in t.stack if not isinstance(s, float))
                self._capsule(scene, tip - B @ t.axis * .004, tip - B @ t.axis * (.004 + L), r, self.color(vol))

    def _new(self, scene, kind, size, pos, mat, rgba):
        if scene.ngeom >= scene.maxgeom:
            return None
        g = scene.geoms[scene.ngeom]; scene.ngeom += 1
        mujoco.mjv_initGeom(g, kind, size, pos, mat, rgba); g.specular, g.shininess, g.emission = .35, .6, .12
        return g

    def _tris(self, scene, T, rgba):
        if len(T) == 0:
            return
        e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; n = np.cross(e1, e2); A = np.linalg.norm(n, axis=1); ok = A > 1e-12
        M = np.stack([e1[ok], e2[ok], n[ok] / A[ok, None]], 2).reshape(-1, 9); one = np.ones(3)
        for a, m in zip(T[ok, 0], M):
            self._new(scene, mujoco.mjtGeom.mjGEOM_TRIANGLE, one, a, m, rgba)

    def _capsule(self, scene, a, b, r, rgba):
        g = self._new(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, np.array([r, r, r]), np.zeros(3), np.eye(3).ravel(), rgba)
        if g is not None:
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, a, b)

    def _ellipsoid(self, scene, p, s, rgba):
        self._new(scene, mujoco.mjtGeom.mjGEOM_ELLIPSOID, np.array(s, float), np.array(p, float), np.eye(3).ravel(), rgba)


def clip_below(T, u, h):
    """Keep the part of triangles T where x.u < h; also return the free surface as a triangle fan."""
    s = T @ u - h; k = (s < 0).sum(1); out, cut = [T[k == 3]], []
    for c in (1, 2):
        I = np.nonzero(k == c)[0]
        if not len(I):
            continue
        neg = s[I] < 0; lone = np.argmax(neg if c == 1 else ~neg, 1); r = np.arange(len(I))
        A, B, C = (T[I, (lone + j) % 3] for j in range(3)); a, b, d = (s[I, (lone + j) % 3][:, None] for j in range(3))
        P, Q = A + (B - A) * a / (a - b), A + (C - A) * a / (a - d); cut += [P, Q]
        out += [np.stack([A, P, Q], 1)] if c == 1 else [np.stack([P, B, C], 1), np.stack([P, C, Q], 1)]
    if not cut:
        return np.concatenate(out), np.zeros((0, 3, 3))
    c = np.concatenate(cut); m = c.mean(0); e = np.cross(u, [1., 0, 0] if abs(u[0]) < .8 else [0, 1., 0]); e /= np.linalg.norm(e); f = np.cross(u, e)
    q = c - m; c = c[np.argsort(np.arctan2(q @ f, q @ e))]; n = np.roll(c, -1, 0)
    return np.concatenate(out), np.stack([np.broadcast_to(m, c.shape), c, n], 1)
