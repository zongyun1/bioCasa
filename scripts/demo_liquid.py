"""Franka pours between beakers and does a pipette transfer. python scripts/demo_liquid.py pour|pipette"""
import os, sys, json, subprocess, time, warnings
os.environ.setdefault("MUJOCO_GL", "egl"); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); warnings.filterwarnings("ignore")
import mujoco, numpy as np
from envs.lab.build import build_lab
from envs.lab.kit import Mats
from envs.lab.layouts import STYLES
from envs.liquid import LiquidSystem, shape
from envs.liquid.ware import TIP as PTIP, add_pipette, add_vessel
from envs.utils.sim import CTRL_DT, HOME, Robot, frame_from

M = lambda t, w, **k: dict(type=t, width=w, **k)
LAB = dict(name="liquid", room=[4.4, 3.4, 2.8], runs=[dict(wall="north", start=.3, modules=[M("bench", 1.2, items=["pipette_stand", "tip_boxes", "falcon_rack"], above="shelf"), M("bench", 1.0, items=[], above="none"), M("bench", 1.2, items=["vortex", "bottles", "tissue_box"], above="shelf")]), dict(wall="south", start=.4, modules=[M("rack", 1.2), M("door", 1.4)])],
           walls=[dict(wall="east", start=.6, type="window", width=1.8)])
CX, Y0, H = 2.0, 3.4, .90                                             # middle of the free bench, wall, bench height
MODE = sys.argv[1] if len(sys.argv) > 1 else "pour"
RX = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])     # tilts the top towards +x


DEEP = .012                                                        # grasp past the axis, so it sits mid-pad and not on the fingertip edge


class Demo:
    def __init__(self, vessels, pipette=None, out=None, cam=(.78, -80, -20)):
        s, self.info = build_lab(LAB, "maple_black", 2, robot_at=(CX, Y0 - 1.17, np.pi / 2))
        mats = Mats(s, STYLES["maple_black"]); mats.done = {x.name: x.name for x in s.materials}
        L = {}
        for n, (kind, x, y, fill, free) in vessels.items():
            add_vessel(s, mats, n, kind, (CX + x, Y0 - y, H), free=free); L[n] = dict(kind=kind, fill=fill)
        if pipette is not None:
            add_pipette(s, mats, "pip", pipette)
        self.m = s.compile(); self.m.geom_group[self.m.geom('wall_north').id] = 5; self.d = mujoco.MjData(self.m); self.rb = Robot(self.m, self.d); self.rb.reset()
        mujoco.mj_forward(self.m, self.d)
        self.L = LiquidSystem(self.m, L, dict(pip=dict(body="pip", tip=PTIP, capacity=5., rate=6., bore=.0045)) if pipette is not None else {})
        self.t0, self.tl, self.n = self.L.total(), 0., 0; self.trace = []
        self.r = mujoco.Renderer(self.m, 720, 1280, max_geom=30000); self.m.vis.global_.fovy = 45; self.o = mujoco.MjvOption(); self.o.geomgroup[4] = 1
        self.c = mujoco.MjvCamera(); self.c.lookat[:] = CX + .05, Y0 - .55, H + .13; self.c.distance, self.c.azimuth, self.c.elevation = cam
        self.ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        self.q = HOME.copy()

    def tick(self, grip):
        self.rb.step(np.r_[self.q, grip]); t = time.perf_counter(); self.L.step(self.d); self.tl += time.perf_counter() - t; self.n += 1
        self.r.update_scene(self.d, self.c, self.o); self.L.draw(self.r.scene, self.d); self.ff.stdin.write(self.r.render().tobytes()); self.trace.append(self.L.obs())

    def solve(self, p, R):
        self.q, e, a = self.rb.ik(p, R, q0=self.q); self.err = max(getattr(self, "err", 0), e); return e

    def move(self, p, R, grip, T=1.2):
        p0, R0 = self.rb.pose(); p0, R0 = (self.last if hasattr(self, "last") else (p0, R0)); q0, q1, dq = np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(q0, R0.ravel()); mujoco.mju_mat2Quat(q1, R.ravel()); mujoco.mju_subQuat(dq, q1, q0); n = int(T / CTRL_DT)
        for i in range(1, n + 1):
            f = i / n; f = f * f * (3 - 2 * f); q = q0.copy(); mujoco.mju_quatIntegrate(q, dq, f); X = np.zeros(9); mujoco.mju_quat2Mat(X, q)
            self.solve(p0 + f * (p - p0), X.reshape(3, 3)); self.tick(grip)
        self.last = (np.array(p), R)

    def reach(self, p, R, grip, T):
        """Joint-space move for the first approach."""
        q0, q = self.q.copy(), HOME.copy()
        for z in np.linspace(.25, 0, 12):
            q, e, _ = self.rb.ik(p + [0, 0, z], R, q0=q)
        n = int(T / CTRL_DT); self.err = max(getattr(self, "err", 0), e)
        for i in range(1, n + 1):
            f = i / n; self.q = q0 + (q - q0) * f * f * (3 - 2 * f); self.tick(grip)
        self.last = (np.array(p), R)

    def wait(self, n, grip):
        for _ in range(n):
            self.tick(grip)

    def rel(self, body):
        """Hand pose in the held body's frame, measured, so a slightly shifted grasp does not matter."""
        b = self.m.body(body).id; Rb = self.d.xmat[b].reshape(3, 3); p, R = self.rb.pose(); return Rb.T @ (p - self.d.xpos[b]), Rb.T @ R

    def carry(self, rel, p, R, T):
        if isinstance(rel, str):
            rel = self.rel(rel)
        self.move(p + R @ rel[0], R @ rel[1], 0., T)

    def end(self, name, **kw):
        self.ff.stdin.close(); self.ff.wait(); L = self.L
        r = dict(ik_err_mm=round(self.err * 1e3, 2), conservation_error_mL=abs(L.total() - self.t0), liquid_us_per_step=round(self.tl / self.n * 1e6), seconds=self.n * CTRL_DT, spilled=round(L.spilled, 3), volumes={n: L.contents(n) for n in L.vessels}, **kw)
        json.dump(r, open(f"data/liquid/{name}.json", "w"), indent=1); np.save(f"data/liquid/{name}_trace.npy", np.array(self.trace)); print(json.dumps(r))


GR = frame_from(np.array([0, np.cos(.9), -np.sin(.9)]), np.array([-1., 0, 0]))      # side grasp pitched 52 deg: in wrist range up to 95 deg of tilt. Avoid ~43 deg, where the pad-cylinder contact blows up


def pour_demo():
    D = Demo(dict(src=("beaker", -.16, .60, dict(dye=150.), True), dst=("lab_beaker", .10, .56, dict(water=60.), True)), out="data/liquid/pour.mp4")
    S, T = shape("beaker"), shape("lab_beaker"); src = np.array([CX - .16, Y0 - .60, H]); g = src + [0, 0, .052] + GR[:, 2] * DEEP
    D.reach(g - GR[:, 2] * .13, GR, 1., 1.8); D.move(g, GR, 1., 1.0); D.wait(8, 0.); rel = D.rel("src")
    D.carry(rel, src + [0, 0, .16], np.eye(3), 1.2)
    lip = np.array([CX + .10 - .012, Y0 - .56, H + T.zr + .015])
    at = lambda a, l: l + [0, 0, S.zr * max(0, np.cos(a))] - RX(a) @ [S.rr, 0, S.zr]           # come in high: the source's base clears the target's rim at every tilt

    def pour(l, goal, got, vmax=.55):
        """Tilt until the measured volume reaches the goal, then tilt back: a volume-feedback pour."""
        a, last, rate = 0., 0., 0.
        while got() + .12 * rate < goal and a < 1.62:                      # stop early by what still runs out while tilting back
            rate, last = .7 * rate + .3 * (got() - last) / CTRL_DT, got(); left = goal - got(); w = vmax if D.L.vessels["src"].poured == p0 else float(np.clip(left / 60, .06, .35)); a += w * CTRL_DT
            D.solve(at(a, l) + RX(a) @ rel[0], RX(a) @ rel[1]); D.tick(0.)
        top = a
        while a > 0:
            a = max(0, a - 1.5 * CTRL_DT); D.solve(at(a, l) + RX(a) @ rel[0], RX(a) @ rel[1]); D.tick(0.)
        D.last = (at(0, l) + rel[0], rel[1]); return np.degrees(top)
    p0 = D.L.vessels["src"].poured
    D.carry(rel, at(0, lip), np.eye(3), 1.4); a1 = pour(lip, 80., lambda: D.L.volume("dst") - 60 + D.L.in_flight); D.wait(8, 0.); hit = D.L.volume("dst") - 60; s1 = D.L.spilled
    miss = lip + [-.115, -.02, -.03]; p0 = D.L.vessels["src"].poured
    D.carry(rel, at(0, miss), np.eye(3), 1.0); a2 = pour(miss, 12., lambda: D.L.spilled - s1 + D.L.in_flight); D.wait(8, 0.)
    D.carry(rel, src + [0, 0, .06], np.eye(3), 1.4); D.carry(rel, src + [0, 0, .002], np.eye(3), .8); D.wait(8, 1.); p, R = D.last; D.move(p - R[:, 2] * .13, R, 1., .9)
    b = D.d.body("src"); D.end("pour", goal_mL=80, reached_target_mL=round(hit, 2), spilled_during_pour_mL=round(s1, 3), deliberate_miss_mL=round(D.L.spilled - s1, 2), tilt_deg=[round(a1), round(a2)], beaker_upright=round(float(b.xmat[8]), 3), grasp="friction, no weld")


def pipette_demo():
    hold = np.array([CX, Y0 - .62, H + .34])
    D = Demo(dict(tube=("lab_beaker", -.13, .58, dict(medium=120.), True), flask=("lab_flask", .12, .58, dict(water=60.), True)), pipette=hold, out="data/liquid/pipette.mp4", cam=(.85, -80, -12))
    q0 = np.r_[hold, 1, 0, 0, 0]; j = D.d.joint("pip"); q = HOME.copy()
    for z in np.linspace(.25, 0, 12):
        q = D.rb.ik(hold + GR[:, 2] * DEEP + [0, 0, z], GR, q0=q)[0]
    D.q = q; D.rb.reset(D.q, .5)
    for i in range(16):                                                      # the pipette starts in the hand: held in place while the fingers close
        j.qpos[:], j.qvel[:] = q0, 0; D.rb.step(np.r_[D.q, 0.])
    D.err = 0; D.last = D.rb.pose(); D.wait(6, 0.); rel = D.rel("pip"); tip = -np.array(PTIP); I = np.eye(3); log, slip = [], []
    A, B = np.array([CX - .13, Y0 - .58, H]), np.array([CX + .12, Y0 - .58, H])
    for k in range(2):
        D.carry("pip", A + [0, 0, .135] + tip, I, 1.4); D.L.set_plunger("pip", 1); D.wait(18, 0.)
        z = D.L.surface(D.d, "tube") - .018; D.carry("pip", np.r_[A[:2], z] + tip, I, 1.0); D.L.set_plunger("pip", 0); D.wait(22, 0.); got = D.L.volume("pip")
        D.carry("pip", A + [0, 0, .150] + tip, I, 1.0); D.carry("pip", B + [0, 0, .155] + tip, I, 1.2); [D.carry("pip", B + [0, 0, z] + tip, I, T) for z, T in ((.150, .5), (.112, .7), (.112, .4))]      # re-measure the grasp and re-align over the neck
        slip.append(round(float(np.linalg.norm(D.rel("pip")[0] - rel[0])) * 1e3, 1)); v = D.L.volume("flask"); D.L.set_plunger("pip", 1); D.wait(26, 0.); log.append([round(got, 4), round(D.L.volume("flask") - v, 4)]); D.carry("pip", B + [0, 0, .160] + tip, I, .8)
    D.end("pipette", dialled_mL=5, drawn_and_delivered_mL=log, grasp="friction, no weld; starts in the hand", slip_mm=slip)


if __name__ == "__main__":
    os.makedirs("data/liquid", exist_ok=True); dict(pour=pour_demo, pipette=pipette_demo)[MODE]()
