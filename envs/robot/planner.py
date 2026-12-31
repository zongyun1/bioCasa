"""Motion planning for the mobile Franka: robot-only IK, collision checks in the full scene, RRT-connect, base docking."""
import contextlib
import copy, heapq
import mujoco
import numpy as np
from ..utils.sim import TIP, add_panda, frame_from
from ..lab.build import ROBOT_R, TRAVEL
from ..lab.fixtures import BENCH_H

O = mujoco.mjtObj


class PlanError(RuntimeError):
    pass


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def cross(a, b):                                                                  # np.cross is 20x slower on single vectors
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class Arm:
    """IK for the arm alone, in the frame of its shoulder mount."""

    def __init__(self):
        s = mujoco.MjSpec(); add_panda(s, pedestal=False)
        self.m = s.compile(); self.d = mujoco.MjData(self.m); self.h = self.m.body("hand").id
        r = self.m.jnt_range[:7]; self.lo, self.hi = r[:, 0] + .03, r[:, 1] - .03
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    def fk(self, q):
        self.d.qpos[:7] = q; mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.h].reshape(3, 3).copy()
        return self.d.xpos[self.h] + TIP * R[:, 2], R

    def ik(self, p, R, q0, iters=60, null=.03, tol=8e-4):
        q = np.array(q0, float); m, d = self.m, self.d
        if np.linalg.norm(p - .1034 * R[:, 2] - [0, 0, .333]) > .86:                            # the wrist cannot get there
            return q, 9.
        for k in range(iters):
            if k == 30 and e @ e > .0064:                                                   # not converging
                break
            c, Rc = self.fk(q)
            e = p - c; w = .5 * (cross(Rc[:, 0], R[:, 0]) + cross(Rc[:, 1], R[:, 1]) + cross(Rc[:, 2], R[:, 2]))
            if e @ e < tol * tol and w @ w < 4e-5:
                break
            mujoco.mj_comPos(m, d); mujoco.mj_jac(m, d, self.jp, self.jr, c, self.h)
            J = np.vstack([self.jp[:, :7], .4 * self.jr[:, :7]]); v = np.concatenate([np.minimum(np.maximum(e, -.08), .08), .4 * np.minimum(np.maximum(w, -.4), .4)])
            Jp = J.T @ np.linalg.inv(J @ J.T + DAMP)
            q = np.clip(q + np.clip(Jp @ v + (EYE7 - Jp @ J) @ (null * (NEUTRAL - q)), -.25, .25), self.lo, self.hi)
        return q, float(np.linalg.norm(e)) + .1 * float(np.linalg.norm(w))


DAMP, EYE7 = 1e-4 * np.eye(6), np.eye(7)
NEUTRAL = np.array([0, -.4, 0, -2.1, 0, 1.8, .785])


class Planner:
    def __init__(self, world):
        self.w, self.m = world, copy.copy(world.m)                                 # own copy: the arm links get a safety margin here
        self.d = mujoco.MjData(world.m); self.arm = Arm(); self.rng = np.random.default_rng(world.seed + 99)
        m = self.m; root = m.body("base").id
        self.rob = np.array([m.body_rootid[b] == root for b in range(m.nbody)])
        self.grip_b = {m.body(n).id for n in ("hand", "left_finger", "right_finger")}
        self.palm = m.body("hand").id; self.things = {m.body(n).id for n in world.oq}
        self.aq = world.aq; self.bq = world.bq; self.fq = world.fq
        self.nchecks = 0; self.margin = .012; self.trees = {}; self.keeps = {}; self.seen = (None, {})
        links = {m.body(f"link{i}").id for i in range(2, 8)}; self.link_g = np.array([b in links for b in m.geom_bodyid])
        self.arm_g = self.link_g | np.array([b in self.grip_b for b in m.geom_bodyid]); self.m.geom_margin[self.arm_g] = .03; self.wide = False    # wide: hand and fingers keep the distance too

    # -------------------------------------------------- state
    def sync(self):
        self.d.qpos[:] = self.w.d.qpos

    def put(self, base, q, held=None, grip=None):
        d = self.d
        if base is not None:
            d.qpos[self.bq] = np.asarray(base) - self.w.home
        d.qpos[self.aq] = q
        if grip is not None:
            d.qpos[self.fq] = .04 * grip
        if held:
            p, R = self.tip(base, q); a = self.w.oq[held[0]]
            d.qpos[a:a + 3] = p + R @ held[1]; mujoco.mju_mat2Quat(d.qpos[a + 3:a + 7], (R @ held[2]).ravel())

    def base(self):
        return self.d.qpos[self.bq] + self.w.home

    def tip(self, base, q):
        b = self.base() if base is None else base
        p, R = self.arm.fk(q); Z = rotz(b[2])
        return np.array([b[0], b[1], BENCH_H]) + Z @ p, Z @ R

    def ik(self, base, p, R, q0, **k):
        Z = rotz(base[2])
        return self.arm.ik(Z.T @ (np.asarray(p) - [base[0], base[1], BENCH_H]), Z.T @ R, q0, **k)

    def hit(self, base, q, held=None, grip=None, allow=(), obj_allow=()):
        """Name of the first forbidden contact, or None. allow: bodies the robot may touch; obj_allow: bodies the held object may touch."""
        self.nchecks += 1
        self.put(base, q, held, grip); d, m = self.d, self.m
        mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
        h = m.body(held[0]).id if held else -1
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > -5e-4 and not (c.dist < self.margin and (G := self.arm_g if self.wide else self.link_g)[c.geom1] != G[c.geom2] and self.rob[m.geom_bodyid[c.geom1]] | (m.geom_bodyid[c.geom1] == h) != self.rob[m.geom_bodyid[c.geom2]] | (m.geom_bodyid[c.geom2] == h)):
                continue
            a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            ra, rb = self.rob[a], self.rob[b]
            if ra and rb:
                if a in self.grip_b and b in self.grip_b:                              # closed fingers touch each other
                    continue
                return "itself"
            if self.palm in (a, b) and (a in self.things or b in self.things):              # an object pressed against the palm gets pushed out of the fingers
                return "the palm touches the object"
            if a == h or b == h:
                o = b if a == h else a
                if o in self.grip_b or o in obj_allow or (self.rob[o] is False and o in obj_allow):
                    continue
                return f"held {held[0]} hits {self.name(o, c.geom1 if a != h else c.geom2)}"
            if ra or rb:
                o = b if ra else a
                if o in allow or self.m.geom(c.geom1).name == "floor" or self.m.geom(c.geom2).name == "floor":
                    continue
                return f"arm hits {self.name(o, c.geom2 if ra else c.geom1)}"
        return None

    def name(self, b, g):
        while b and not self.m.body(b).name:
            b = self.m.body_parentid[b]
        return self.m.body(b).name or self.m.geom(g).name

    # -------------------------------------------------- arm paths
    def line(self, base, q0, P, held=None, grip=None, allow=(), obj_allow=(), step=.015, wstep=.12, tol=.004, moving=None):
        """Straight tip motion through poses P=[(p, R), ...]. moving(i) sets other joints in the scratch state."""
        q, out = np.array(q0), []
        p0, R0 = self.tip(base, q)
        for k, (p1, R1) in enumerate(P):
            dq, qa, qb = np.zeros(3), np.zeros(4), np.zeros(4)
            mujoco.mju_mat2Quat(qa, R0.ravel()); mujoco.mju_mat2Quat(qb, np.ascontiguousarray(R1).ravel()); mujoco.mju_subQuat(dq, qb, qa)
            n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / step, np.linalg.norm(dq) / wstep))))
            for i in range(1, n + 1):
                qt = qa.copy(); mujoco.mju_quatIntegrate(qt, dq, i / n); Rt = np.zeros(9); mujoco.mju_quat2Mat(Rt, qt)
                q1, e = self.ik(base, p0 + (p1 - p0) * i / n, Rt.reshape(3, 3), q, iters=25)
                if e > tol:
                    return None, f"out of reach ({e*1000:.0f} mm)"
                if np.abs(q1 - q).max() > .6:
                    return None, "arm would flip"
                if moving:
                    moving(k + i / n)
                h = self.hit(base, q1, held, grip, allow, obj_allow)
                if h:
                    return None, h
                q = q1; out.append(q)
            p0, R0 = p1, R1
        return out, None

    def free_edge(self, base, a, b, held, grip, allow):
        n = max(1, int(np.ceil(np.abs(b - a).max() / .12)))
        return all(self.hit(base, a + (b - a) * i / n, held, grip, allow) is None for i in range(1, n + 1))

    def connect(self, base, a, b, held=None, grip=None, allow=(), iters=250, upright=False):
        """Collision-free joint path a -> b (RRT-connect with shortcuts). upright: keep the held object within 25 degrees of vertical."""
        ok = lambda x, y: self.free_edge(base, x, y, held, grip, allow) and (not upright or self.level(x, y, held))
        a, b = np.array(a), np.array(b)
        if ok(a, b):
            return [b]
        lo, hi = np.minimum(np.minimum(a, b) - .9, self.arm.lo), np.maximum(np.maximum(a, b) + .9, self.arm.hi)
        lo, hi = np.maximum(lo, self.arm.lo), np.minimum(hi, self.arm.hi)
        T = [[(a, -1)], [(b, -1)]]
        for it in range(iters):
            s = self.rng.uniform(lo, hi) if self.rng.random() < .8 else a + (b - a) * self.rng.random() + self.rng.normal(0, .35, 7)
            s = np.clip(s, self.arm.lo, self.arm.hi); A, B = T[it % 2], T[1 - it % 2]
            i = int(np.argmin([np.linalg.norm(x - s) for x, _ in A])); x = A[i][0]
            y = x + (s - x) * min(1, .5 / np.linalg.norm(s - x))
            if not ok(x, y):
                continue
            A.append((y, i)); j = int(np.argmin([np.linalg.norm(z - y) for z, _ in B]))
            z = B[j][0]; good = True
            while np.linalg.norm(z - y) > 1e-9:
                n = z + (y - z) * min(1, .5 / np.linalg.norm(y - z))
                if not ok(z, n):
                    good = False; break
                B.append((n, j)); j = len(B) - 1; z = n
            if good:
                def back(t, k):
                    r = []
                    while k >= 0:
                        r.append(t[k][0]); k = t[k][1]
                    return r
                p = back(A, len(A) - 1)[::-1] + back(B, j)[1:]
                if it % 2:
                    p = p[::-1]
                for _ in range(40):
                    if len(p) < 3:
                        break
                    u, v = sorted(self.rng.choice(len(p), 2, replace=False))
                    if v - u > 1 and ok(p[u], p[v]):
                        p = p[:u + 1] + p[v:]
                return p[1:]
        return None

    def level(self, a, b, held):
        for t in (.25, .5, .75, 1.):
            _, R = self.arm.fk(a + (b - a) * t)
            if (R @ held[2])[2, 2] < .93:
                return False
        return True

    # -------------------------------------------------- base paths
    def grid(self):
        """Free floor cells given how far doors currently stand open."""
        info = self.w.info; F = info["free"].copy(); c = .05
        gx, gy = np.meshgrid((np.arange(F.shape[0]) + .5) * c, (np.arange(F.shape[1]) + .5) * c, indexing="ij")
        for ref, p in self.w.panels.items():
            if p.hinge and abs(p.a[2]) > .7 and self.w.d.qpos[p.q] > .03:
                for t in np.linspace(.1, 1, 9):
                    x = p.point(self.w.d.qpos[p.q], t * p.up[0], 0, 0)[0]; F &= np.hypot(gx - x[0], gy - x[1]) > ROBOT_R
        return F

    def drive(self, a, b, held=None, grip=None):
        """Waypoints [(x, y, yaw)] from base pose a to b with the arm folded (or at its carry pose q)."""
        with self.roomy(held):
            for self.margin, self.wide in ((.025, True), (.010, True), (.003, True) if held else (0., False)):         # keep clear of open doors; it may have to start or dock next to furniture
                try:
                    return self._drive(a, b, held, grip)
                except PlanError:
                    if self.margin < .005:
                        raise

    @contextlib.contextmanager
    def roomy(self, held):
        """Inside, self.margin / self.wide may be set so that the hand and the held object keep a distance as well."""
        old = self.margin, self.wide
        hg = np.flatnonzero(self.m.geom_bodyid == self.m.body(held[0]).id) if held else np.zeros(0, int); g0 = self.m.geom_margin[hg].copy(), self.arm_g[hg].copy()
        try:
            self.m.geom_margin[hg] = .03; self.arm_g[hg] = True
            yield
        finally:
            self.margin, self.wide = old; self.m.geom_margin[hg], self.arm_g[hg] = g0

    def reach(self, base, qa, qb, **k):
        """Free arm path; prefers one that keeps the whole hand clear of handles and doors on the way."""
        old = self.margin, self.wide
        try:
            for self.margin, self.wide in ((.028, True), (.018, True), old):
                r = self.connect(base, qa, qb, **k)
                if r is not None:
                    return r
        finally:
            self.margin, self.wide = old
        return None

    def carry(self, base, qa, qb, held):
        """Arm path with an upright object, clear of bench edges and doors where there is room."""
        with self.roomy(held):
            for self.margin, self.wide in ((.028, True), (.018, True)):
                r = self.connect(base, qa, qb, held, upright=True)
                if r is not None:
                    return r
        return None

    def _drive(self, a, b, held, grip):
        """Straight route first; else back out of the start and / or drive straight into the goal, turning only in the open."""
        why, off = None, lambda x, r: x - [r * np.cos(x[2]), r * np.sin(x[2]), 0]
        for ra, rb in ((0, 0), (.45, 0), (0, .45), (.45, .45), (.8, .45)):
            a1, b1 = off(a, ra), off(b, rb)
            try:
                W = self._route(a1, b1, held, grip, a if ra else None, b if rb else None)
            except PlanError as e:
                why = why or e
                if "no drivable" in str(e):
                    raise
                continue
            return ([a1] if ra else []) + W + ([np.r_[b[:2], W[-1][2]]] if rb else [])
        if self.wide and self.margin > .02:                                       # the tighter pass runs the full search
            raise why
        return self._weave(a, b, held, grip) if self.wide else self._raise(why)

    def _raise(self, e):
        raise e

    def _weave(self, a, b, held, grip, c=.10, K=24, budget=9000):
        """A* over position and heading together, for tight aisles next to open doors."""
        q = self.w.d.qpos[self.aq].copy(); key = (c, K, self.margin, held and held[0], np.round(a, 3).tobytes(), np.round(q, 3).tobytes(), self.grid().tobytes())
        if self.seen[0] != key:
            self.seen = key, {}
        ok = self.seen[1]; F = self.grid(); st = 2 * np.pi / K; n0 = len(ok)
        X = lambda u: np.array([a[0] + u[0] * c / 2, a[1] + u[1] * c / 2, a[2] + u[2] * st / 2])      # half steps, so that midpoints get checked too
        def free(u):
            u = (u[0], u[1], u[2] % (2 * K))
            if u not in ok:
                x = X(u); i, j = int(x[0] / .05), int(x[1] / .05)
                ok[u] = 0 <= i < F.shape[0] and 0 <= j < F.shape[1] and self.hit(x, q, held, grip) is None
            return ok[u]
        def line(u, v):
            n = max(2, int(np.ceil(max(np.linalg.norm(v[:2] - u[:2]) / .05, abs(wrap(v[2] - u[2])) / .12))))
            return all(self.hit(u + np.r_[v[:2] - u[:2], wrap(v[2] - u[2])] * i / n, q, held, grip) is None for i in range(1, n + 1))
        far = lambda u: np.hypot(*(X(u)[:2] - b[:2])) + .15 * abs(wrap(X(u)[2] - b[2]))
        D, H, last = {(0, 0, 0): (0., None)}, [(far((0, 0, 0)), (0, 0, 0))], None
        while H and len(ok) - n0 < budget:
            _, u = heapq.heappop(H); d = D[u][0]
            if np.hypot(*(X(u)[:2] - b[:2])) < .13 and abs(wrap(X(u)[2] - b[2])) < st and line(X(u), b):
                last = u; break
            for m in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if i or j or k]:
                v = (u[0] + 2 * m[0], u[1] + 2 * m[1], u[2] + 2 * m[2]); n = d + c * np.hypot(m[0], m[1]) + .15 * st * abs(m[2]) + .002
                if (v not in D or n < D[v][0] - 1e-9) and free(v) and free((u[0] + m[0], u[1] + m[1], u[2] + m[2])):
                    D[v] = (n, u); heapq.heappush(H, (n + 1.3 * far(v), v))
        if last is None:
            raise PlanError("no collision-free way to turn while driving there")
        W, u = [], last
        while u is not None:
            W.append(X(u)); u = D[u][1]
        W = W[::-1]; out, i = [], 0
        while i < len(W) - 1:                                                   # cut corners where that is free
            j = min(len(W) - 1, i + 14)
            while j > i + 1 and (abs(W[j][2] - W[i][2]) > 2.5 or not line(W[i], W[j])):
                j -= 1
            out.append(W[j]); i = j
        return out + [np.r_[b[:2], (out[-1][2] if out else a[2]) + wrap(b[2] - (out[-1][2] if out else a[2]))]]

    def _route(self, a, b, held, grip, a0=None, b0=None):
        q = self.w.d.qpos[self.aq].copy(); c = .05; F = self.grid()
        def clear(u, v):
            n = max(1, int(np.ceil(max(np.linalg.norm(v[:2] - u[:2]) / .06, abs(wrap(v[2] - u[2])) / .15))))
            for i in range(1, n + 1):
                x = u + np.r_[v[:2] - u[:2], wrap(v[2] - u[2])] * i / n
                if self.hit(x, q, held, grip):
                    return False
            return True
        if a0 is not None and not clear(a0, a) or b0 is not None and not clear(b, b0):
            raise PlanError("no room to back straight out")
        if np.linalg.norm(b[:2] - a[:2]) < .5 and clear(a, b):
            return [b]
        ij = np.array(np.nonzero(F)).T; P = (ij + .5) * c
        if not len(P):
            raise PlanError("the floor is blocked")
        def exits(x):                                                        # nearest grid cells that can be reached in a straight line
            o = np.argsort(np.linalg.norm(P - x[:2], axis=1))
            for k in o[:60:4]:
                if np.linalg.norm(P[k] - x[:2]) < .7 and clear(np.r_[P[k], x[2]], x) and self.hit(np.r_[P[k], x[2]], q, held, grip) is None:
                    yield tuple(ij[k])
        s, g = next(exits(a), None), next(exits(b), None)
        if s is None or g is None:
            raise PlanError("the base cannot leave its place" if s is None else "the base cannot dock there")
        key = (s, F.tobytes()); D = self.trees.get(key); H = [] if D else [(0, s)]       # shortest-path tree from here, shared by all candidate goals
        if D is None:
            self.trees = {key: (D := {s: (0, None)})}; self.keeps = {}
        while H:
            n0, u = heapq.heappop(H)
            if n0 > D[u][0] + 1e-9:
                continue
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    v = (u[0] + di, u[1] + dj)
                    if (di or dj) and 0 <= v[0] < F.shape[0] and 0 <= v[1] < F.shape[1] and F[v] and F[u[0], v[1]] and F[v[0], u[1]]:
                        n = n0 + (1.4142135623730951 if di and dj else 1.)
                        if v not in D or n < D[v][0] - 1e-9:
                            D[v] = (n, u); heapq.heappush(H, (n, v))
        if g not in D:
            raise PlanError("no drivable path; an open door may be in the way")
        if (s, g) not in self.keeps:
            path, u = [], g
            while u is not None:
                path.append((np.array(u) + .5) * c); u = D[u][1]
            path = path[::-1]; L = np.r_[0, np.cumsum([np.linalg.norm(y - x) for x, y in zip(path, path[1:])])]
            def straight(x, y):
                n = int(np.linalg.norm(y - x) / .03) + 2
                return all(F[int((x + (y - x) * t)[0] / c), int((x + (y - x) * t)[1] / c)] for t in np.linspace(0, 1, n))
            keep, i = [0], 0
            while i < len(path) - 1:
                j = len(path) - 1
                while j > i + 1 and not straight(path[i], path[j]):
                    j -= 1
                keep.append(j); i = j
            self.keeps[s, g] = path, L, keep
        path, L, keep = self.keeps[s, g]
        dy = wrap(b[2] - a[2]); T = max(L[-1], 1e-6)
        for (t0, t1) in ((0, 1), (.0, .35), (.65, 1), (.35, .65), (0, .02), (.98, 1)):                  # when along the way to turn
            for turn in (dy, dy - np.sign(dy or 1) * 2 * np.pi):
                f = lambda l: a[2] + turn * np.clip((l / T - t0) / (t1 - t0), 0, 1)
                fine, k = [], 0
                for u, v in zip(keep, keep[1:]):
                    n = max(1, int(np.ceil((L[v] - L[u]) / .10)))
                    for r in range(1, n + 1):
                        fine.append(np.r_[path[u] + (path[v] - path[u]) * r / n, f(L[u] + (L[v] - L[u]) * r / n)])
                W = [np.r_[path[0], a[2]], *fine]; W.append(np.r_[W[-1][:2], a[2] + turn]); W.append(np.r_[b[:2], a[2] + turn])
                if clear(a, W[0]) and all(clear(u, v) for u, v in zip(W, W[1:])):
                    return W
        raise PlanError("no collision-free way to turn while driving there")
