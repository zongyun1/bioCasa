"""Franka Panda kinematics on our base, and pixels to points. Everything is in the frame of the mobile base: x forward, y left, z up, origin on the floor. Needs only numpy."""
import numpy as np

BENCH_H = .90                                                                    # height of the arm's mount, as in envs/lab
A, D, AL = (0, 0, 0, .0825, -.0825, 0, .088), (.333, 0, .316, 0, .384, 0, 0), (0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2)
LO, HI = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973]), np.array([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973])
TIP, WRIST_POS, WRIST_FOV = .1034, np.array([.07, 0, .01]), 75
WRIST_R = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.]])                             # camera axes in the hand frame; a camera looks along its -z


def hand(q):
    """Pose of the hand: position, rotation (z points out of the gripper)."""
    T = np.eye(4); T[2, 3] = BENCH_H
    for a, d, al, t in zip(A, D, AL, q):
        c, s, ca, sa = np.cos(t), np.sin(t), np.cos(al), np.sin(al)
        T = T @ np.array([[c, -s, 0, a], [s * ca, c * ca, -sa, -d * sa], [s * sa, c * sa, ca, d * ca], [0, 0, 0, 1]])
    c = s = np.sqrt(.5); R = T[:3, :3] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return T[:3, 3] + .107 * T[:3, 2], R


def tip(q):
    p, R = hand(q); return p + TIP * R[:, 2], R


def ik(p, R, q0, iters=200):
    """Joint angles that put the fingertips at p with hand rotation R, or None."""
    for start in (q0, np.array([0, -.5, 0, -2.2, 0, 1.75, .785]), np.array([0, .2, 0, -1.9, 0, 2.1, .785])):
        q = np.array(start, float)
        for _ in range(iters):
            x, Q = tip(q); e = np.r_[p - x, .5 * sum(np.cross(Q[:, i], R[:, i]) for i in range(3))]
            if np.linalg.norm(e[:3]) < 2e-3 and np.linalg.norm(e[3:]) < .02:
                return q
            J = np.zeros((6, 7))
            for j in range(7):
                h = q.copy(); h[j] += 1e-5; y, H = tip(h); J[:, j] = np.r_[y - x, .5 * sum(np.cross(Q[:, i], H[:, i]) for i in range(3))] / 1e-5
            q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), -.3, .3), LO, HI)
    return None


def camera(name, q, head, look, fov):
    """Position, rotation and vertical field of view of a policy camera. head, look, fov: the constants of scripts/policy_io.py."""
    if name == "wrist":
        p, R = hand(q); return p + R @ WRIST_POS, R @ WRIST_R, WRIST_FOV
    p = np.array(head) * [1, 1 if name == "head_left" else -1, 1]; z = p - np.array(look); z = z / np.linalg.norm(z); x = np.cross([0, 0, 1], z); x /= np.linalg.norm(x)
    return p, np.stack([x, np.cross(z, x), z], 1), fov


def pixel_to_point(cam, u, v, depth):
    """depth: image of distances along the viewing axis [m]. Uses the median of a small patch."""
    p, R, fov = cam; n = depth.shape[0]; u, v = int(np.clip(u, 0, n - 1)), int(np.clip(v, 0, n - 1)); z = float(np.median(depth[max(0, v - 1):v + 2, max(0, u - 1):u + 2])); f = .5 * n / np.tan(np.radians(fov) / 2)
    return p + R @ (z * np.array([(u + .5 - n / 2) / f, -(v + .5 - n / 2) / f, -1]))
