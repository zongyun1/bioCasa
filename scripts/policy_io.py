"""What a policy sees and what it sends. Shared by export_lerobot.py and eval_policy.py, so that training and evaluation cannot drift apart. Needs only numpy; the cameras need mujoco.

  images   wrist / head_left / head_right, 256x256 RGB; the head cameras ride on the mobile base
  state    (8)  7 joint angles, gripper opening 0..1. The position in the room is left out on purpose: it is privileged.
  action   (11) base motion dx, dy [m], dyaw [rad] of the commanded base target over the next 0.05 s, in the frame of the previous target (add it to the
                last TARGET, not to the measured pose, or the error feeds back), 7 joint angle targets, gripper opening 0..1.
"""
import json
import numpy as np

N, FPS, CAMS = 256, 20, ("wrist", "head_left", "head_right")                      # 20 Hz is the control rate; at 10 Hz about a quarter of the episodes no longer replay
HEAD, LOOK, FOV = (-.30, .42, 1.75), (.60, 0., .95), 70                         # camera position and aim in the base frame [m]; mirrored for the right one


def relative(a, pose):
    dx, dy = a[0] - pose[0], a[1] - pose[1]; c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.r_[c * dx + s * dy, -s * dx + c * dy, (a[2] - pose[2] + np.pi) % (2 * np.pi) - np.pi, a[3:]].astype(np.float32)


def absolute(a, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.r_[pose[0] + c * a[0] - s * a[1], pose[1] + s * a[0] + c * a[1], pose[2] + a[2], a[3:]]


def load(f):
    """A saved episode -> file, states (n, 8), actions (n, 11), stage (n)."""
    z = np.load(f); st, ac = z["state"], z["action"]
    return z, st[:, 3:], np.stack([relative(ac[i], ac[i - 1] if i else st[0]) for i in range(len(ac))]), z["stage"]


def scene(f):
    return json.loads(str(np.load(f)["scene"]))


class Cameras:
    """The three policy cameras of an environment made with visual=True."""

    def __init__(self, env):
        import mujoco
        self.mj, self.m = mujoco, env.m; self.r = mujoco.Renderer(env.m, N, N, max_geom=40000); env.m.vis.global_.fovy = FOV; self.b = env.m.body("base").id

    def depth(self, d):
        """Distances along the viewing axis [m], for policies that set NEEDS_DEPTH: a list of (N, N) arrays in the order of CAMS."""
        self.r.enable_depth_rendering(); x = [z.astype(np.float32).copy() for z in self.render(d)]; self.r.disable_depth_rendering(); return x

    def render(self, d):
        """Yields the images in the order of CAMS."""
        mj, m, r = self.mj, self.m, self.r
        mj.mj_kinematics(m, d); mj.mj_comPos(m, d); mj.mj_camlight(m, d); R, p = d.xmat[self.b].reshape(3, 3), d.xpos[self.b] * [1, 1, 0]
        r.update_scene(d, "wrist"); yield r.render()
        for s in (1, -1):
            a, t = p + R @ (np.array(HEAD) * [1, s, 1]), p + R @ np.array(LOOK); v = t - a; c = mj.MjvCamera()
            c.lookat[:] = t; c.distance = np.linalg.norm(v); c.azimuth = np.degrees(np.arctan2(v[1], v[0])); c.elevation = np.degrees(np.arcsin(v[2] / c.distance))
            r.update_scene(d, c); yield r.render()

    def close(self):
        self.r.close()
