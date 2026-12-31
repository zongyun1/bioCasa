"""Geometry of one articulated part (lid, door, drawer), measured from its collision meshes."""
import mujoco
import numpy as np
from ..utils.sim import O, PANEL_GROUP, GEN_PANEL_GROUP


class Panel:
    def __init__(self, m, d, joint):
        root = m.jnt_bodyid[mujoco.mj_name2id(m, O.mjOBJ_JOINT, joint)]
        def inside(b):
            while b and b != root:
                b = m.body_parentid[b]
            return b == root
        self.geoms = [g for g in range(m.ngeom) if m.geom_group[g] in (PANEL_GROUP, GEN_PANEL_GROUP) and inside(m.geom_bodyid[g])]
        self.m, self.d = m, d
        self.j = mujoco.mj_name2id(m, O.mjOBJ_JOINT, joint)
        self.q, self.v = m.jnt_qposadr[self.j], m.jnt_dofadr[self.j]
        self.hi = float(m.jnt_range[self.j][1])
        self.hinge = m.jnt_type[self.j] == mujoco.mjtJoint.mjJNT_HINGE
        t = mujoco.MjData(m)
        t.qpos[:] = d.qpos
        t.qpos[self.q] = 0
        mujoco.mj_forward(m, t)
        self.t0 = t
        self.a, self.c = t.xaxis[self.j].copy(), t.xanchor[self.j].copy()
        pts = []
        for g in self.geoms:
            if True:
                R, box = t.geom_xmat[g].reshape(3, 3), m.geom_aabb[g]
                for sx in np.ndindex(2, 2, 2):
                    pts.append(t.geom_xpos[g] + R @ (box[:3] + box[3:] * (2 * np.array(sx) - 1)))
        self.pts = np.array(pts)
        if self.hinge:
            r = self.pts.mean(0) - self.c
            r -= self.a * (r @ self.a)
            # snap to the dominant horizontal/vertical direction so r lies in the closed panel
            k = np.argmax(np.abs(r)); e = np.zeros(3); e[k] = np.sign(r[k])
            e -= self.a * (e @ self.a)
            self.r = e / np.linalg.norm(e)
            self.n = np.cross(self.a, self.r)       # opening direction at q = 0
        else:
            self.n = self.a.copy()
            up = np.array([0, 0, 1.]) if abs(self.a[2]) < .7 else np.array([1., 0, 0])
            self.r = np.cross(up, self.n); self.r /= np.linalg.norm(self.r)
            self.a = np.cross(self.n, self.r)
            self.c = self.pts.mean(0)
        loc = (self.pts - self.c) @ np.column_stack([self.r, self.a, self.n])
        self.lo, self.up = loc.min(0), loc.max(0)

    @property
    def frac(self):
        return float(self.d.qpos[self.q] / self.hi)

    def ray(self, p, v):
        """Distance along v to the nearest geom of this part only."""
        best = None
        for g in self.geoms:
            t, m = self.t0, self.m
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                x = mujoco.mj_rayMesh(m, t, g, p, v, None)
            else:
                x = mujoco.mju_rayGeom(t.geom_xpos[g], t.geom_xmat[g], m.geom_size[g], p, v, m.geom_type[g], None)
            if x >= 0 and (best is None or x < best):
                best = x
        return best

    def surface(self, rho, h, side):
        """Offset along n of the panel's outer (side=+1) or inner (side=-1) face."""
        p = self.c + rho * self.r + h * self.a + side * 1.5 * self.n
        x = self.ray(p, -side * self.n)
        return None if x is None else side * (1.5 - x)

    def point(self, q, rho, h, off):
        """World position and rotated (r, n) axes of a panel-frame point at joint value q."""
        if not self.hinge:
            return self.c + rho * self.r + h * self.a + (off + q) * self.n, self.r, self.n
        cs, sn = np.cos(q), np.sin(q)
        r, n = cs * self.r + sn * self.n, cs * self.n - sn * self.r
        return self.c + rho * r + h * self.a + off * n, r, n
