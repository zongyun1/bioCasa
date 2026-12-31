"""Simulator basics: constants, loading of instruments, the Franka Panda arm and its control."""
import glob, os
import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSETS = os.environ.get("BIOCASA_ASSETS", os.path.join(ROOT, "assets"))
O = mujoco.mjtObj
HOME = np.array([0, -0.5, 0, -2.2, 0, 1.75, 0.785])
TIP = 0.1034                 # hand frame -> fingertip
PANEL_GROUP = 5              # collision geoms of a real part (hidden)
GEN_PANEL_GROUP = 4          # generated parts, drawn as they collide
CTRL_DT, SIM_DT = 0.05, 0.002


def quat_z(yaw):
    return [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


def load_instrument(slug, joint, keep_free=()):
    """Load an instrument, keep only `joint` articulated and weld everything else."""
    path = glob.glob(f"{ASSETS}/devices/{slug}/mjcf/*.xml")[0]
    s = mujoco.MjSpec.from_file(path)
    base = os.path.dirname(path)
    for m in s.meshes:
        if m.file and not os.path.isabs(m.file):
            m.file = os.path.normpath(os.path.join(base, s.meshdir or "", m.file))
    for t in s.textures:
        if t.file and not os.path.isabs(t.file):
            t.file = os.path.normpath(os.path.join(base, s.texturedir or s.meshdir or "", t.file))
    ref = mujoco.MjSpec()               # physics options come from the scene, not the instrument
    for k in dir(ref.option):
        if not k.startswith('_') and not callable(getattr(ref.option, k)):
            setattr(s.option, k, getattr(ref.option, k))
    s.memory = ref.memory
    for coll in (s.keys, s.sensors, s.actuators, s.equalities, s.tendons, s.excludes):
        for e in list(coll):
            s.delete(e)
    for b in list(s.worldbody.bodies):
        if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in b.joints) and b.name not in keep_free:
            s.delete(b)
    for coll in (s.worldbody.geoms, s.lights, s.cameras):
        for e in list(coll):
            s.delete(e)
    for j in list(s.joints):
        if j.name != joint:
            s.delete(j)
    if joint:
        def mark(b):
            for g in b.geoms:
                if g.contype or g.conaffinity:
                    g.contype = g.conaffinity = 2      # touches robot and labware, not its own chassis
                    g.group = PANEL_GROUP
            for c in b.bodies:
                mark(c)
        root = s.joint(joint).parent
        mark(root)

        def geoms(b):
            return list(b.geoms) + [g for c in b.bodies for g in geoms(c)]
        if not any(g.group == PANEL_GROUP for g in geoms(root)):
            for g in geoms(root):           # collision flags live in a default class: use the visual hulls
                g.contype = g.conaffinity = 2
                g.group = PANEL_GROUP
        # Counterbalanced part: it stays where it is left, so only the robot can open or close it.
        jt = s.joint(joint)
        jt.stiffness, jt.springref = np.zeros_like(jt.stiffness), 0
        jt.frictionloss = min(max(jt.frictionloss, .6), 2.5)

        def balance(b):
            b.gravcomp = 1
            for c in b.bodies:
                balance(c)
        balance(root)
    return s


def add_panda(s, parent=None, pos=(0, 0, 0), pedestal=True):
    p = mujoco.MjSpec.from_file(f"{ASSETS}/panda/panda.xml")
    for k in list(p.keys):
        p.delete(k)
    for b in p.bodies[1:]:
        b.gravcomp = 1
        for g in b.geoms:
            if g.group == 3:                # menagerie collision geoms
                g.contype = g.conaffinity = 3
    grip = p.actuators[-1]                          # stock gains give ~1.5 N on a tube; the real hand holds with up to 70 N
    kp = 1200.                                      # closed target sits 2 cm past contact so thin parts are held firmly too
    grip.gainprm[0], grip.biasprm[0], grip.biasprm[1], grip.biasprm[2] = kp * .06 / 255, -kp * .02, -kp, 0
    # Euler integrates joint damping implicitly but actuator damping explicitly, so move the servo damping to the joints.
    for a in p.actuators[:-1]:
        j = p.joint(a.target)
        j.damping = np.full_like(np.atleast_1d(j.damping), 0) + np.atleast_1d(j.damping)[0] - a.biasprm[2]
        a.biasprm[2] = 0
        a.forcerange = [-1000, 1000]                # the stock limit applied to stiffness and damping together
    for n in ("finger_joint1", "finger_joint2"):
        p.joint(n).damping = np.full_like(np.atleast_1d(p.joint(n).damping), 40.)
    grip.forcerange = [-60, 60]
    for n in ("left_finger", "right_finger"):       # flat pads: the finger hulls squeeze cylinders out sideways
        f = p.body(n)
        for g in f.geoms:
            if g.group == 3 or "collision" in (g.classname.name if g.classname else ""):
                g.contype = g.conaffinity = 0
        f.add_geom(name=n + "_pad", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, .0065, .031], size=[.009, .0065, .021],
                   contype=3, conaffinity=3, group=3, friction=[1.5, .02, .001], condim=4, mass=0)
    s.attach(p, prefix="", frame=(parent or s.worldbody).add_frame(pos=list(pos)))
    s.body("hand").add_camera(name="wrist", pos=[.07, 0, .01], quat=[0, .7071, .7071, 0], fovy=75)
    if not pedestal:
        return
    s.worldbody.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.12, .12, .45],
                         pos=[-.03, 0, -.452], rgba=[.3, .3, .32, 1])


class Robot:
    """Joint-position control with damped least-squares IK on the fingertip frame."""

    def __init__(self, m, d):
        self.m, self.d = m, d
        self.jid = [mujoco.mj_name2id(m, O.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
        self.qa = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.va = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.fq = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, O.mjOBJ_JOINT, f"finger_joint{i}")] for i in (1, 2)])
        self.hand = mujoco.mj_name2id(m, O.mjOBJ_BODY, "hand")
        self.lim = m.jnt_range[self.jid]
        self.ik_d = mujoco.MjData(m)
        self.q_cmd = HOME.copy()
        self.grip = 1.0

    def reset(self, q=HOME, grip=1.0):
        self.d.qpos[self.qa] = q
        self.d.qpos[self.fq] = .04 * grip
        self.q_cmd, self.grip = np.array(q, float), grip
        self.d.ctrl[:7], self.d.ctrl[7] = q, 255 * grip

    def pose(self, d=None):
        d = d or self.d
        R = d.xmat[self.hand].reshape(3, 3).copy()
        return d.xpos[self.hand] + TIP * R[:, 2], R

    def ik(self, pos, R, q0=None, iters=60, rest=HOME, tol=2e-3):
        m, d = self.m, self.ik_d
        q = np.array(self.q_cmd if q0 is None else q0, float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[self.qa] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p, Rc = self.pose(d)
            ep = pos - p
            eR = .5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < tol and np.linalg.norm(eR) < .01:
                break
            mujoco.mj_jac(m, d, jp, jr, p, self.hand)
            J = np.vstack([jp[:, self.va], .4 * jr[:, self.va]])
            e = np.r_[np.clip(ep, -.05, .05), .4 * np.clip(eR, -.3, .3)]
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (.05 * (rest - q))
            q = np.clip(q + np.clip(dq, -.2, .2), self.lim[:, 0] + .02, self.lim[:, 1] - .02)
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(eR))

    def step(self, action):
        """action: 7 absolute joint targets + gripper opening in [0, 1]."""
        a = np.asarray(action, float)
        self.q_cmd = np.clip(a[:7], self.lim[:, 0], self.lim[:, 1])
        self.grip = float(np.clip(a[7], 0, 1))
        self.d.ctrl[:7], self.d.ctrl[7] = self.q_cmd, 255 * self.grip
        mujoco.mj_step(self.m, self.d, nstep=round(CTRL_DT / SIM_DT))


def frame_from(z, y_hint):
    """Hand rotation whose approach axis is z and whose finger axis (y) is close to y_hint."""
    z = z / np.linalg.norm(z)
    y = y_hint - z * (y_hint @ z)
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])
