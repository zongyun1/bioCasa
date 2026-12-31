"""The scripted expert: plans every step of a task from the full simulator state, checks the outcome and tries again. Mixed into Base_Task.

It is privileged (object poses and collision geometry, no images). Actions: base x, y, yaw, 7 joint angles, gripper opening 0..1, at 20 Hz.
"""
import itertools
import mujoco
import numpy as np
from .handle_path import fingers_path, rot
from .planner import PlanError, rotz, wrap
from ..lab.build import ROBOT_R, TRAVEL
from ..lab.objects import KINDS
from ..utils.sim import CTRL_DT, SIM_DT, TIP, frame_from

DOWN, UP = np.array([0, 0, -1.]), np.array([0, 0, 1.])
AJAR, OPEN_DOOR, OPEN_LID = .16, 1.5, 1.22


def ease(X, ramp):
    """Resample a constant-speed sequence so that it speeds up and slows down over `ramp` steps."""
    L = len(X) - 1; r = min(ramp, L); T = L + r                                  # trapezoidal speed profile
    X = np.array(X); out = []
    for t in range(1, T + 1):
        s = t * t / (2 * r) if t <= r else (t - r / 2 if t <= T - r else L - (T - t) ** 2 / (2 * r))
        i = min(int(s), L - 1); out.append(X[i] + (X[i + 1] - X[i]) * min(s - i, 1))
    return out


class Expert:
    # ------------------------------------------------------------ expert
    def _follow(self, qs, speed=1.3, settle=3, grip=None):
        """Stream a joint path. speed: rad/s of the fastest joint; a short settle lets the arm catch up."""
        q = self.act[3:10].copy(); pts = [q, *qs]; X = [q]
        for a, b in zip(pts, pts[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / (speed * CTRL_DT))))
            X += [a + (b - a) * i / n for i in range(1, n + 1)]
        base, g = self.act[:3].copy(), self.act[10] if grip is None else grip
        E = ease(X, 6) if len(X) > 1 else []
        for i, x in enumerate(E):                                                # lead the target by the lag, so the arm stays on the checked path
            y = E[i + 1] if i + 1 < len(E) else x
            yield np.r_[base, np.clip(x + self.lag * (y - x) / CTRL_DT, self.plan.arm.lo, self.plan.arm.hi) if i + 1 < len(E) else x, g]
        for _ in range(settle):
            yield self.act.copy()

    def _grip(self, g, n=9):
        for _ in range(n):
            yield np.r_[self.act[:10], g]

    def _drive(self, W, v=.65, w=1.5):
        cur, X = self.act[:3].copy(), [self.act[:3].copy()]
        for x in W:
            x = np.array([x[0], x[1], cur[2] + wrap(x[2] - cur[2])])
            n = max(1, int(np.ceil(max(np.linalg.norm(x[:2] - cur[:2]) / v, abs(x[2] - cur[2]) / w) / CTRL_DT)))
            X += [cur + (x - cur) * i / n for i in range(1, n + 1)]; cur = x
        rest = self.act[3:].copy()
        for x in ease(X, 14):
            yield np.r_[x, rest]
        for _ in range(7):
            yield self.act.copy()

    def _bases(self, at, face, near=(.42, .97), n=1000, spread=1.0):
        """Candidate base poses around a work point, best guesses first. face: horizontal direction the robot looks in."""
        r = self.plan.rng; f = np.arctan2(face[1], face[0])
        for i in range(n):
            s = spread * min(1, (i + 5) / 60); a = f + r.uniform(-s, s); dist = r.uniform(*near); yaw = a + r.uniform(-.7, .7) * min(1, i / 40)
            yield np.array([at[0] - dist * np.cos(a), at[1] - dist * np.sin(a), yaw])

    def _base_ok(self, b, held, q):
        X, Y, _ = self.info["room"]
        return .3 < b[0] < X - .3 and .3 < b[1] < Y - .3 and self.plan.hit(b, q, held) is None

    def _grasp_frames(self, kind, p, R, face, only=None):
        """(mode, tip pos, hand R) options for an object standing at pose p, R. face: direction into the cabinet or bench."""
        r = self.plan.rng; yo = np.arctan2(R[1, 0], R[0, 0]); f0 = np.arctan2(face[1], face[0])
        for mode, h, yaws in KINDS[kind]["grasps"]:
            if only and mode != only:
                continue
            for off, k in [(o, k) for o in ((0, .004, .008, .012, .024) if mode == "front" else (0,)) for k in range({"top": 4}.get(mode, 8 if yaws is None else 6))]:
                if mode == "top":
                    y = (f0 + [0, .5, -.5, 1.][k]) if yaws is None else yo + yaws[k % len(yaws)] - np.pi / 2       # y: approach-azimuth; fingers close across it
                    H = frame_from(DOWN, rotz(y) @ np.array([0, 1. if k % 2 == 0 else -1., 0]))
                else:
                    y = f0 + [0, .35, -.35, 0, .35, -.35, 0, 0][k] if yaws is None else yo + np.pi / 2 + yaws[k % len(yaws)]
                    if yaws is not None and abs(wrap(y - f0)) > .9:
                        y += np.pi
                    pt = [.2, .2, .2, .42, .42, .42, .6, .05][k] if yaws is None else [1., .8, .55][k // 2]
                    z = np.cos(pt) * (rotz(y) @ [1., 0, 0]) + np.sin(pt) * DOWN
                    H = frame_from(z, rotz(y) @ np.array([0, 1. if k % 2 == 0 else -1., 0]))
                back = np.array([H[0, 2], H[1, 2], 0]) / max(np.hypot(H[0, 2], H[1, 2]), 1e-6) * off if off else 0
                yield mode, p + UP * h - back, H

    def _face(self, ref):
        """Horizontal direction from the aisle into the furniture that carries a target."""
        tag = ref.split("/")[0].split("_")[0]
        y = next(b["yaw"] for b in self.info["modules"] if b["tag"] == tag)
        return rotz(y) @ np.array([0, 1., 0])

    def _where(self, p):
        return min(self.info["targets"], key=lambda n: np.linalg.norm(self.site(n)[0] - p))

    def _search(self, bases, ways, held=None, limit=700, drive=True, per=99):
        """First (base, result, route) that works. ways: functions base -> (result, why). Reports the reasons for failure by count."""
        P, why, n = self.plan, {}, 0; ways = list(ways); no = lambda h: why.__setitem__(h, why.get(h, 0) + 1)
        for b in bases:
            P.sync()
            if not self._base_ok(b, held if drive else None, self.act[3:10] if drive else TRAVEL):
                no("(base does not fit)"); continue
            for i in (range(len(ways)) if len(ways) <= per else P.rng.choice(len(ways), per, replace=False)):
                n += 1; P.sync(); res, h = ways[i](b)
                if res is None:
                    no(h); continue
                if not drive:
                    return b, res, None
                try:
                    P.sync(); return b, res, P.drive(self.act[:3], b, held)
                except PlanError as e:
                    no(str(e)); n += 15; break                                    # a failed drive costs far more than a failed reach
            if n > limit:
                break
        top = sorted(((c, h) for h, c in why.items() if h[0] != "("), reverse=True)[:3] or [(c, h) for h, c in why.items()]
        raise PlanError("; ".join(f"{h} ({c}x)" for c, h in top))

    def _carry(self, base, q, held, allow=()):
        """Compact arm pose that keeps the grasped object upright."""
        P = self.plan; R = P.arm.fk(q)[1]; z = R[:, 2]; az = np.arctan2(z[1], z[0]) if np.hypot(z[0], z[1]) > .25 else np.arctan2(R[1, 1], R[0, 1]) - np.pi / 2
        best = None
        for fwd, up in ((.34, .42), (.40, .36), (.38, .52), (.46, .45)):
            for t in ((-az,) if np.hypot(z[0], z[1]) > .25 else (-az, -az + np.pi)):
                q1, e = P.arm.ik(np.array([fwd, 0, up]), rotz(t) @ R, TRAVEL, iters=120)
                if e < .004 and P.hit(base, q1, held) is None:
                    c = np.abs(q1 - q).max()
                    if best is None or c < best[0]:
                        best = (c, q1)
            if best:
                return best[1]
        return None

    def _pick(self, s):
        P, n = self.plan, s["object"]; kind = next(o["kind"] for o in self.task["objects"] if o["id"] == n)
        p, R = self.obj(n); ref = self._where(p); face = self._face(ref); T = self.info["targets"][ref]; front = T["access"] == "front"
        dstf = self.info["targets"][s["target"]]["access"] == "front"
        only = "front" if (front or dstf) and any(g[0] == "front" for g in KINDS[kind]["grasps"]) else None
        body = {self.m.body(n).id}; part = self.m.body_parentid

        def way(mode, g, H):
            def f(b):
                back = g - H[:, 2] * (.09 if mode == "top" else .16)
                q0, e = P.ik(b, back, H, TRAVEL, iters=80)
                if e > .004:
                    return None, "out of reach"
                h = P.hit(b, q0, grip=1.)
                if h:
                    return None, h
                a, h = P.line(b, q0, [(g, H)], grip=1., allow=body)
                if a is None:
                    return None, h
                held = (n, H.T @ (p - g), H.T @ R)
                sup = self._support(ref)
                P.sync(); c, h = P.line(b, a[-1], [(g + (.02 if front else .04) * UP, H)] + ([(g + .02 * UP - H[:, 2] * .22, H)] if front else [(g + .13 * UP, H)]), held=held, grip=.5, obj_allow=sup)
                if c is None:
                    return None, h
                t = P.reach(b, self.act[3:10], q0, grip=1.)
                if t is None:
                    return None, "no arm path to the object"
                return (t, a, c), None
            return f
        best, errs = None, []
        for g in self._grasp_frames(kind, p, R, face, only):                  # keep the first grasp that also works at the destination
            H = g[2]; held = (n, H.T @ (p - g[1]), H.T @ R)
            if self._palm(held):
                errs.append("the palm touches the object"); continue
            try:
                bases, ways = self._place_ways(s, held, hypothetical=True)
                self.hint[n, s["target"]] = self._search(bases, ways, limit=260, drive=False)[0]
            except PlanError as e:
                errs.append(f"target: {e}"); continue
            try:
                best = self._search(self._bases(p, face), [way(*g)], limit=200); break
            except PlanError as e:
                errs.append(f"object: {e}")
        if best is None:
            errs = [e for e in errs if e != "the palm touches the object"] or errs or ["no grasp for this object"]
            raise PlanError(" || ".join(dict.fromkeys([errs[0], errs[-1]])))
        b, (t, a, c), W = best
        yield from self._drive(W); yield from self._grip(1., 2)
        yield from self._follow(t); yield from self._follow(a, .7, 4); yield from self._grip(0.); yield from self._follow(c, .6)
        held = self._held(n)
        if held is None:
            self.why = f"{n} slipped out of the gripper"; yield from self._stow(); return False
        P.sync(); q = self._carry(self.act[:3], self.act[3:10], held)
        r = q is not None and P.carry(self.act[:3], self.act[3:10], q, held)
        if not r:
            P.sync(); r = [] if P.hit(self.act[:3], self.act[3:10], held) is None else []
        yield from self._follow(r, .6)
        if self._held(n) is None:
            self.why = f"{n} was dropped while lifting"; yield from self._stow(); return False
        return True

    def _fallen(self, n):
        """Tipped over or on the floor: nothing the scripted expert can recover from."""
        p, R = self.obj(n); T = self.info["targets"]
        binned = any(t.get("kind") == "drop" and np.linalg.norm(p[:2] - self.site(k)[0][:2]) < .2 for k, t in T.items())       # waste may lie any way it likes
        return bool(not binned and (R[2, 2] < .5 or (p[2] < .45 and self._held(n) is None)))

    def _palm(self, held):
        """Would the object press against the palm (with 6 mm to spare)?"""
        P = self.plan; P.sync(); P.put(self.home, np.array([0, -.3, 0, -1.8, 0, 1.5, .785]), (held[0], held[1] - [0, 0, .006], held[2]), 1.)
        mujoco.mj_kinematics(P.m, P.d); mujoco.mj_collision(P.m, P.d); h = self.m.body(held[0]).id
        return any(c.dist < -5e-4 and {int(P.m.geom_bodyid[c.geom1]), int(P.m.geom_bodyid[c.geom2])} == {h, P.palm} for c in P.d.contact[:P.d.ncon])

    def _support(self, ref):
        """Bodies an object may brush while it leaves or enters its place."""
        i = self.m.site(ref).bodyid[0]
        return {int(i)} | {b for b in range(self.m.nbody) if self.m.body(b).name.startswith(ref.rsplit("/", 1)[0] + "/bucket")}

    def _held(self, n):
        p, R = self.obj(n); g, H = self.tip()
        w = self.d.qpos[self.fq].sum()
        return (n, H.T @ (p - g), H.T @ R) if np.linalg.norm(p - g) < .16 and w > .004 and R[2, 2] > .5 else None

    def _place_ways(self, s, held, hypothetical=False):
        P, n = self.plan, s["object"]; kind = next(o["kind"] for o in self.task["objects"] if o["id"] == n); K = KINDS[kind]
        T = self.info["targets"][s["target"]]; g, S = self.site(s["target"]); face = self._face(s["target"]); front = T["access"] == "front"; drop = T.get("kind") == "drop"
        Rh = held[2].T                                                                          # hand orientation in the object frame
        z = Rh[:, 2]; az0 = np.arctan2(z[1], z[0]); side = np.hypot(z[0], z[1]) > .25
        f0 = np.arctan2(face[1], face[0]); ys = np.arctan2(S[1, 0], S[0, 0])
        if K["sym"]:
            yaws = [f0 - az0 + t for t in (0, .3, -.3, .6, -.6)] if side else [f0 + t - np.arctan2(Rh[1, 1], Rh[0, 1]) for t in (np.pi / 2, -np.pi / 2, 0, np.pi, .8, -.8)]
        else:
            yaws = [ys, ys + np.pi] if not drop else [ys + t for t in (0, np.pi / 2, np.pi, -np.pi / 2)]
        sup = self._support(s["target"])
        dz = .06 if drop else .003 if T["tol"] > .015 else .004

        def way(yaw):
            Ro = rotz(yaw); H = Ro @ Rh; goal = g + dz * UP; tip = goal - H @ held[1]
            hi = tip + UP * (.13 if kind == "tube" else .025 if front else .10)
            pre = hi - H[:, 2] * .22 if front and side else hi

            def f(b):
                q0, e = P.ik(b, pre, H, self.act[3:10], iters=100)
                if e > .004:
                    q0, e = P.ik(b, pre, H, TRAVEL, iters=100)
                if e > .004:
                    return None, "out of reach"
                h = P.hit(b, q0, held)
                if h:
                    return None, h
                a, h = P.line(b, q0, ([(hi, H)] if pre is not hi else []) + [(tip, H)], held=held, obj_allow=sup)
                if a is None:
                    return None, h
                out, h = P.line(b, a[-1], [(tip - H[:, 2] * .18, H)] if side else [(tip + UP * .14, H)], grip=1., allow={self.m.body(n).id})
                if out is None:
                    return None, h
                P.sync(); t = [q0] if hypothetical else P.carry(b, self.act[3:10], q0, held)
                if t is None:
                    return None, "no arm path to the target"
                return (t, a, out, H, goal), None
            return f
        return self._bases(g, face), [way(y) for y in yaws]

    def _place(self, s):
        P, n = self.plan, s["object"]; held = self._held(n)
        if held is None:
            self.why = f"{n} is not in the gripper"; return False
        front = self.info["targets"][s["target"]]["access"] == "front"; sup = self._support(s["target"]); z = held[2].T[:, 2]; side = np.hypot(z[0], z[1]) > .25
        bases, ways = self._place_ways(s, held); k = self.hint.get((n, s["target"]))
        if k is not None:                                                        # start around the base pose that worked in the rehearsal
            bases = itertools.chain([k], (k + P.rng.normal(0, [.05, .05, .12]) for _ in range(80)), bases)
        b, (t, a, out, H, goal), W = self._search(bases, ways, held)
        yield from self._drive(W); yield from self._follow(t, .6, 6)
        now = self._held(n)
        if now is None:
            self.why = f"{n} was dropped on the way"; yield from self._stow(); return False
        # aim again with the object where it really sits in the hand
        P.sync(); H1 = H; tip = goal - H1 @ now[1]; lift = P.tip(b, a[-1])[0]
        a1, h = P.line(b, self.act[3:10], [(tip + UP * (.05 if not front else .035), H1), (tip, H1)], held=now, obj_allow=sup | {self.m.body(n).id}, tol=.006)
        if self.info["targets"][s["target"]]["tol"] < .015 and a1:                # tight hole: stop above it, look again, go in slowly
            k = int(np.argmin([abs(P.tip(b, q)[0][2] - tip[2] - .05) for q in a1]))
            yield from self._follow(a1[:k + 1], .5, 8); now = self._held(n) or now
            P.sync(); g1, _ = self.tip(); want = goal - H1 @ now[1]; c0 = P.tip(b, self.act[3:10])[0]; off = np.r_[(c0 - g1)[:2], 0]          # steady-state droop
            a2, h = P.line(b, self.act[3:10], [(want + off + UP * .05, H1), (want + off, H1)], held=now, obj_allow=sup | {self.m.body(n).id}, tol=.006)
            yield from self._follow(a2 or a1[k + 1:] or a1[-1:], .25, 8)
        else:
            yield from self._follow(a1 if a1 else a, .55, 6)
        yield from self._grip(1., 8); P.sync()
        o, h = P.line(b, self.act[3:10], [(self.tip()[0] - H[:, 2] * .18, H)] if side else [(self.tip()[0] + UP * .14, H)], grip=1., allow={self.m.body(n).id}, tol=.01)
        yield from self._follow(o or out, .8)
        yield from self._stow()
        return True

    def _stow(self):
        P = self.plan; q = self.act[3:10].copy()
        if np.abs(q - TRAVEL).max() < .02:
            return
        try:
            r = None
            for P.margin, P.wide in ((.028, True), (.015, True), (.012, False)):          # keep well clear of open doors if there is room
                P.sync(); r = P.connect(self.act[:3], q, TRAVEL, grip=self.act[10])
                if r:
                    yield from self._follow(r); return
            P.margin, P.wide = 0., False                                         # may start close to furniture
            yield from self._fold()
        finally:
            P.margin, P.wide = .012, False

    def _fold(self):
        P = self.plan; P.sync()
        if np.abs(self.act[3:10] - TRAVEL).max() < .02:
            return
        r = P.connect(self.act[:3], self.act[3:10], TRAVEL, grip=self.act[10])
        if r is None:                                                        # back the base away a little and try again
            c, s = np.cos(self.act[2]), np.sin(self.act[2])
            for k, side in ((.12, 0), (.25, 0), (.4, 0), (.3, .15), (.3, -.15), (.55, 0), (.45, .3), (.45, -.3)):
                b = self.act[:3] - [k * c + side * s, k * s - side * c, 0]; P.sync()
                if all(P.hit(self.act[:3] + (b - self.act[:3]) * t, self.act[3:10], grip=self.act[10]) is None for t in np.linspace(.1, 1, 8)):
                    r = P.connect(b, self.act[3:10], TRAVEL, grip=self.act[10], iters=1200)
                    if r:
                        yield from self._drive([b], .3); break
        if r is None:
            raise PlanError("the arm cannot fold back")
        yield from self._follow(r)

    def _follow_all(self, path, grip, speed=.9, v=.22, settle=6):
        """Stream base and arm together."""
        for b, q in path:
            b0, q0 = self.act[:3].copy(), self.act[3:10].copy(); db = np.r_[b[:2] - b0[:2], wrap(b[2] - b0[2])]
            n = max(1, int(np.ceil(max(np.abs(q - q0).max() / speed, np.linalg.norm(db[:2]) / v, abs(db[2]) / .6) / CTRL_DT)))
            for i in range(1, n + 1):
                yield np.r_[b0 + db * i / n, q0 + (q - q0) * i / n, grip]
        for _ in range(settle):
            yield self.act.copy()

    def _door(self, s):
        """Take the handle and swing the door or lid; for doors the base drives part of the arc around the hinge."""
        P, p, op = self.plan, self.panels[s["part"]], s["op"]; q0 = float(self.d.qpos[p.q]); lid = abs(p.a[2]) < .7
        goal = ((OPEN_LID if p.up[0] > .4 else min(1.47, p.hi - .03)) if lid else min(OPEN_DOOR, p.hi - .05)) if op == "open" else -.04
        root = self.m.jnt_bodyid[p.j]; mine = {b for b in range(self.m.nbody) if self._under(b, root)}; pre = s["part"].rsplit("/", 1)[0]
        _, r0, n0 = p.point(q0, 0, 0, 0); sg = np.sign(p.a[2]); qs = np.linspace(q0, goal, 22)
        z0, y0 = (-r0, n0) if lid else (-n0, r0)                                        # hand direction, finger direction

        def way(hs, phi, kap, th, fl):
            bar = self.site(f"{pre}/handle{hs}")[0]; H0 = frame_from(rot(p.a, th) @ z0, fl * (rot(p.a, th) @ y0))
            def f(b):
                g = bar + .010 * H0[:, 2]; back = g - H0[:, 2] * .10
                if np.linalg.norm(back - [b[0], b[1], 1.23]) > (.9 if lid else .82):
                    return None, "handle out of reach"
                q, e = P.ik(b, back, H0, TRAVEL, iters=100)
                if e > .004:
                    return None, "handle out of reach"
                h = P.hit(b, q, grip=1.)
                if h:
                    return None, h
                a, h = P.line(b, q, [(g, H0)], grip=1., allow=mine)
                if a is None:
                    return None, h
                path, qa = [], a[-1]
                for x in qs[1:]:
                    dq = x - q0; Z = rot(p.a, dq); c = p.c
                    bx = np.array([*(c[:2] + (rotz(sg * phi * dq) @ np.r_[b[:2] - c[:2], 0])[:2]), b[2] + sg * phi * dq])
                    H = rot(p.a, kap * dq) @ H0; t = c + Z @ (bar - c) + H[:, 2] * .010
                    q1, e = P.ik(bx, t, H, qa, iters=40)
                    if e > .008 or np.abs(q1 - qa).max() > .7:
                        return None, f"cannot follow the door past {dq * 57:.0f} degrees"
                    P.d.qpos[p.q] = max(x, 0)
                    h = P.hit(bx, q1, grip=.3, allow=mine)
                    if h:
                        return None, h
                    path.append((bx, q1)); qa = q1
                if op == "open":                                             # after letting go the arm must fold without dragging the door back
                    bx, q1 = path[-1]; t1, H1 = P.tip(bx, q1); P.d.qpos[p.q] = goal
                    o, h = P.line(bx, q1, [(t1 - H1[:, 2] * .10, H1)], grip=1., allow=mine, tol=.015)
                    if o is None:
                        return None, h
                    try:
                        P.margin, P.wide = .015, True; r = P.connect(bx, o[-1], TRAVEL, grip=1.)
                    finally:
                        P.margin, P.wide = .012, False
                    if r is None:
                        return None, "no way to fold the arm next to the open door"
                P.sync(); t = P.reach(b, self.act[3:10], q, grip=1.)
                return ((t, a, path), None) if t else (None, "no arm path to the handle")
            return f
        mk = lambda kaps: [way(h, phi, kap, th, fl) for h in (0, 1, 2) for phi in ((0,) if lid else (.5, .75, .3, 1., 0)) for kap in ((1., .6) if not lid else (.3, .6, 0, 1.) if p.up[0] > .4 or op == "close" else kaps) for th in ((0, .4, -.4, .8, -.8) if lid else (0, .4, -.4)) for fl in (1, -1)]
        bar = self.site(f"{pre}/handle1")[0]
        cand = lambda: self._bases(bar, self._face(s["part"]) if lid else -n0, (.38, .95), 900)
        try:                                                                     # a hand that turns with the lid lets go of it cleanly
            b, (t, a, path), W = self._search(cand(), mk((.6, .8, 1.)), limit=1500 if lid else 2500, per=8)
        except PlanError:
            if not lid:
                raise
            b, (t, a, path), W = self._search(cand(), mk((.3, .45, .6, 0)), limit=2500, per=8)
        yield from self._drive(W); yield from self._grip(1., 2); yield from self._follow(t); yield from self._follow(a, .7, 5); yield from self._grip(0., 9)
        yield from self._follow_all(path, 0.); yield from self._grip(1., 8)
        if lid and op == "open":                                                 # move off to the side the lid came from, so that it stays up
            r = self.site(f"{pre}/handle1")[0] - p.c; tc = -np.cross(p.a, r - p.a * (p.a @ r)); tc /= np.linalg.norm(tc); H = self.tip()[1]
            for w in (tc, tc - H[:, 2], tc - .4 * H[:, 2], tc + UP, UP - H[:, 2]):
                w = w / np.linalg.norm(w); P.sync(); g, H = self.tip()
                o, _ = P.line(self.act[:3], self.act[3:10], [(g + w * .03, H)], grip=1., allow=mine, tol=.015)
                o2, _ = P.line(self.act[:3], o[-1], [(g + w * .11, H)], grip=1., tol=.015) if o else (None, 0)
                if o2:
                    yield from self._follow(o + o2, .5); break
        for v in (.10, .07, .045):                                               # back straight off the bar, or folding drags the door along
            P.sync(); g, H = self.tip(); o, _ = P.line(self.act[:3], self.act[3:10], [(g - H[:, 2] * v, H)], grip=1., allow=mine, tol=.015)
            if o:
                yield from self._follow(o, .6); break
        P.sync(); g, H = self.tip(); c = np.cos(self.act[2]), np.sin(self.act[2])
        if op == "close" and min(np.linalg.norm(self.site(f"{pre}/handle{i}")[0] - g) for i in range(3)) < .06:    # still around the bar: back the base off
            back = self.act[:3] - [.15 * c[0], .15 * c[1], 0]
            if P.hit(back, self.act[3:10], grip=1.) is None:
                yield from self._drive([back], .3)
        yield from self._stow()
        return True

    def _swing(self, s):
        if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, s["part"].rsplit("/", 1)[0] + "/handle1") >= 0:
            return (yield from self._door(s))
        P, p, op = self.plan, self.panels[s["part"]], s["op"]; q0 = float(self.d.qpos[p.q]); door = abs(p.a[2]) > .7
        goal = (OPEN_DOOR if door else OPEN_LID) if op == "open" else -.05
        root = self.m.jnt_bodyid[p.j]; mine = {b for b in range(self.m.nbody) if self._under(b, root)}
        mid, half = (p.lo[1] + p.up[1]) / 2, (p.up[1] - p.lo[1]) / 2
        tag = s["part"].split("/")[0].split("_")[0]; face = rotz(next(b["yaw"] for b in self.info["modules"] if b["tag"] == tag)) @ np.array([0, 1., 0])
        def paths():
            for k in range(24):
                h = np.clip(mid + P.rng.uniform(-.8, .8) * half, p.lo[1] + .03, p.up[1] - .03)
                z = p.point(q0, .8 * p.up[0], h, 0)[0][2]
                if not .55 < z < 1.75 and k < 20:
                    continue
                r = fingers_path(p, op, q0, goal, h, 14, P.rng.uniform(-.7, .7), 1 if k % 2 else -1)
                if r:
                    yield r
        ways = []
        for app, con in list(paths())[:14]:
            def f(b, app=app, con=con):
                a0 = app[0]
                if max(np.linalg.norm(x[0] - [b[0], b[1], 1.23]) for x in app + con[::4] + con[-1:]) > .84:
                    return None, "door out of reach"
                q, e = P.ik(b, a0[0], a0[1], TRAVEL, iters=100)
                if e > .005:
                    return None, "door out of reach"
                h = P.hit(b, q, grip=0.)
                if h:
                    return None, h
                qs = np.linspace(q0, goal, len(con))
                a, h = P.line(b, q, app[1:] + con[:1], grip=0., allow=mine)
                if a is None:
                    return None, h
                def mv(x):
                    P.d.qpos[p.q] = np.clip(np.interp(x, range(len(qs) - 1), qs[1:]) if len(qs) > 1 else goal, 0, p.hi)
                c, h = P.line(b, a[-1], con[1:], grip=0., allow=mine, moving=mv, tol=.008)
                if c is None:
                    return None, h
                P.sync(); t = P.connect(b, self.act[3:10], q, grip=0.)
                return ((t, a, c), None) if t else (None, "no arm path to the door")
            ways.append(f)
        edge = np.mean([p.point(x, .7 * p.up[0], mid, 0)[0] for x in np.linspace(q0, max(goal, 0), 5)], 0)
        b, (t, a, c), W = self._search(self._bases(edge, face, (.3, .95), 500, 1.7 if door else 1.), ways, limit=900, per=4)
        yield from self._drive(W); yield from self._grip(0., 6); yield from self._follow(t); yield from self._follow(a, .7); yield from self._follow(c, .8, 6)
        P.sync(); g, H = self.tip()
        for v in ((p.n if op == "close" else -H[:, 2]) * .10, -H[:, 2] * .12, UP * .12):
            P.sync(); o, _ = P.line(b, self.act[3:10], [(g + v, H)], grip=0., allow=mine, tol=.01)
            if o:
                yield from self._follow(o, .8); break
        yield from self._stow()
        return True

    def _half_open(self, s):
        """A lid that counts as open but stands lower than it should, in the way of the hand."""
        p = self.panels[s["part"]]
        return abs(p.a[2]) < .7 and self.d.qpos[p.q] < (OPEN_LID if p.up[0] > .4 else min(1.47, p.hi - .03)) - .06

    def _under(self, b, root):
        while b and b != root:
            b = self.m.body_parentid[b]
        return b == root

    def _press(self, s):
        P = self.plan; T = self.info["targets"][s["control"]]; g, S = self.site(s["control"]); face = self._face(s["control"]); n = S @ np.array(T["normal"], float)
        dev = {b for b in range(self.m.nbody) if self.m.body(b).name.startswith(s["control"].rsplit("/", 1)[0] + "/")}
        ways = []
        for tl in (0, .35, .7, 1., -.3):
            for fl in (1, -1):
                z = -n * np.cos(tl) + (DOWN if abs(n[2]) < .5 else face) * np.sin(tl); H = frame_from(z, fl * np.cross(UP, face))
                def f(b, H=H):
                    q, e = P.ik(b, g + .09 * n, H, TRAVEL, iters=100)
                    if e > .004:
                        return None, "button out of reach"
                    h = P.hit(b, q, grip=0.)
                    if h:
                        return None, h
                    a, h = P.line(b, q, [(g + .02 * n, H)], grip=0., allow=dev)
                    if a is None:
                        return None, h
                    e, h = P.line(b, a[-1], [(g - .016 * n, H)], grip=0., allow=dev | {self.m.site(s["control"]).bodyid[0]})
                    if e is None:
                        return None, h
                    a = a + e
                    t = P.connect(b, self.act[3:10], q, grip=0.)
                    return ((t, a, q), None) if t else (None, "no arm path to the button")
                ways.append(f)
        b, (t, a, q), W = self._search(self._bases(g, face), ways)
        yield from self._drive(W); yield from self._grip(0., 6); yield from self._follow(t); yield from self._follow(a, .6, 8); yield from self._follow(a[::-1] + [q], .8); yield from self._stow()
        return True

    def _turn(self, s):
        P = self.plan; j = self._knob(s["control"]); g, _ = self.site(s["control"]); face = self._face(s["control"]); ax = self.d.xaxis[self.m.joint(j).id].copy()
        dev = {b for b in range(self.m.nbody) if self.m.body(b).name.startswith(s["control"].rsplit("/", 1)[0] + "/")}
        ways = []
        for y0 in (0, .6, -.6, np.pi / 2, -np.pi / 2, np.pi, 2.5):
            for sg in (1, -1):
                H = frame_from(-ax, rot(ax, y0) @ face)
                def f(b, H=H, sg=sg):
                    q, e = P.ik(b, g + .09 * ax, H, TRAVEL, iters=100)
                    if e > .004 or P.hit(b, q, grip=1.):
                        return None, "knob out of reach"
                    a, h = P.line(b, q, [(g, H)], grip=1., allow=dev)
                    if a is None:
                        return None, h
                    c, h = P.line(b, a[-1], [(g + .002 * ax, rot(ax, sg * x) @ H) for x in np.linspace(0, 2.1, 9)[1:]], grip=.4, allow=dev)
                    if c is None:
                        return None, h
                    t = P.reach(b, self.act[3:10], q, grip=1.)
                    return ((t, a, c), None) if t else (None, "no arm path to the knob")
                ways.append(f)
        b, (t, a, c), W = self._search(self._bases(g, face), ways)
        yield from self._drive(W); yield from self._grip(1., 2); yield from self._follow(t); yield from self._follow(a, .7, 4); yield from self._grip(0.); yield from self._follow(c, .8, 5); yield from self._grip(1.)
        P.sync(); g1, H = self.tip(); o, _ = P.line(b, self.act[3:10], [(g1 + .10 * ax, H)], grip=1., allow=dev, tol=.01)
        yield from self._follow(o or [], .8); yield from self._stow()
        return True

    def expert(self, tries=3):
        """Yields actions. Plans each step from the state it finds, checks the outcome, and tries again if it failed."""
        self.retries, self.trail, self.hint = 0, [], {}
        for k, s in enumerate(self.skills):
            for a in range(tries):
                if self.stage > k and (a == 0 or s["op"] != "open" or self.holds(s)):          # an opened door must also still be open
                    break
                self.retries += a > 0
                try:
                    if s["op"] == "pick_place":
                        doors = {x["part"]: x for x in self.skills[:k] if "part" in x}          # a door this step relies on that swung back
                        for x in doors.values():
                            if x["op"] == "open" and (not self.holds(x) or a > 0 and self._half_open(x)) and self._held(s["object"]) is None and x["part"].split("/")[0] in (s["target"].split("/")[0], self._where(self.obj(s["object"])[0]).split("/")[0]):
                                self.retries += 1; yield from self._swing(x)
                        ok = self._held(s["object"]) is not None or (yield from self._pick(s))
                        ok = ok and (yield from self._place(s))
                    else:
                        if a == 0 or not self.holds(s):
                            yield from dict(open=self._swing, close=self._swing, press=self._press, turn=self._turn)[s["op"]](s)
                except PlanError as e:
                    self.why = str(e)
                if any(self._fallen(o) for o in self.oq):
                    self.why = getattr(self, "why", "an object fell over"); self.trail.append(self.why); return
                self.trail.append(getattr(self, "why", "no effect") if self.stage <= k else "ok")
                for _ in range(4):
                    yield self.act.copy()
            if self.stage <= k:
                self.why = getattr(self, "why", "the step had no effect"); return
        for s in {s["part"]: s for s in self.skills if "part" in s}.values():         # a door that drifted since it was handled
            if not self.holds(s):
                self.retries += 1
                try:
                    yield from self._swing(s)
                except PlanError as e:
                    self.why = str(e)
        for _ in range(10):
            yield self.act.copy()

    def rollout(self, record=None, max_t=6000):
        for a in self.expert():
            if record:
                record(self, a)
            if self.step(a):
                return True
            if self.t >= max_t:
                self.why = "ran out of time"; break
        return False
