"""Drawing kit: materials, lathe meshes, and a Kit bound to one local frame (front of furniture is -y, wall at y = 0)."""
import mujoco
import numpy as np
from . import textures as T

G = mujoco.mjtGeom
FACE = [.7071068, .7071068, 0, 0]            # local z -> -y (outward), local y -> up
ALONG_X = [.7071068, 0, .7071068, 0]


class Mats:
    """Lazy material library for one scene."""

    def __init__(self, s, style):
        self.s, self.style, self.done, self.targets = s, style, {}, []

    def flat(self, c, a=1., spec=.2, shin=.3, em=0., refl=0.):
        k = "m_" + "_".join(str(int(round(255 * v))) for v in (*c[:3], a, spec, shin, em, refl))
        if k not in self.done:
            self.done[k] = self.s.add_material(name=k, rgba=[*c[:3], a], specular=spec, shininess=shin, emission=em, reflectance=refl)
        return k

    def tex(self, kind, c=(.5, .5, .5), seed=0, rep=None, em=0., spec=.1, refl=0.):
        k = f"t_{kind}_{''.join('%02x' % int(255 * v) for v in c)}_{seed}_{rep}_{em}"
        if k not in self.done:
            t = k + "_img"
            self.s.add_texture(name=t, type=mujoco.mjtTexture.mjTEXTURE_2D, file=T.make(kind, c, seed))
            m = self.s.add_material(name=k, specular=spec, shininess=.3, emission=em, reflectance=refl)
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t
            if rep:
                m.texuniform, m.texrepeat = True, [1 / rep, 1 / rep]
            self.done[k] = m
        return k

    def __getattr__(self, n):
        st = self.__dict__["style"]
        F = self.flat
        if n in ("cabinet", "panel2"):
            v = st[n]
            return self.tex("wood", v["wood"], 1, rep=.9) if isinstance(v, dict) else F(v, spec=.25)
        table = dict(top=lambda: F(st["top"], spec=.45, shin=.6, refl=.06), steel=lambda: F((.74, .76, .78), spec=.7, shin=.7), dark=lambda: F((.13, .14, .15)),
                     glass=lambda: F((.80, .90, .93), .22, spec=.8, shin=.9), white=lambda: F((.94, .94, .93)), grey=lambda: F((.62, .64, .66)), rubber=lambda: F((.09, .09, .10), spec=.05),
                     accent=lambda: F(st["accent"]), frame=lambda: F(st["frame"]), lamp=lambda: F((1, 1, .98), em=1.), clear=lambda: F((.92, .95, .96), .32, spec=.8, shin=.9),
                     frost=lambda: F((.93, .94, .95), .62, spec=.4), cardboard=lambda: F((.76, .60, .42), spec=.02), red=lambda: F((.78, .13, .11)), blue=lambda: F((.13, .34, .68)),
                     orange=lambda: F((.93, .45, .10)), green=lambda: F((.18, .56, .32)), yellow=lambda: F((.94, .78, .20)), amber=lambda: F((.45, .22, .06), .85, spec=.6))
        if n in table:
            return table[n]()
        raise AttributeError(n)


def lathe(s, name, prof, n=28):
    """Surface of revolution from [(r, z), ...] (bottom to top, closed at both ends). Hard edges get split vertices."""
    if any(m.name == name for m in s.meshes):
        return name
    p = [(1e-4, prof[0][1]), *prof, (1e-4, prof[-1][1])]
    V, F, a = [], [], np.linspace(0, 2 * np.pi, n, endpoint=False)
    for (r0, z0), (r1, z1) in zip(p, p[1:]):
        k = len(V)
        for r, z in ((r0, z0), (r1, z1)):
            V += [[r * np.cos(t), r * np.sin(t), z] for t in a]
        for i in range(n):
            j = (i + 1) % n
            F += [[k + i, k + j, k + n + j], [k + i, k + n + j, k + n + i]]
    V, F = np.array(V, float), np.array(F, int)
    a, b, c = (V[F[:, i]] for i in range(3))            # drop the degenerate triangles at the axis
    F = F[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10]
    m = s.add_mesh(name=name); m.uservert = V.ravel(); m.userface = F.ravel()
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    return name


def extrude(s, name, outline, t):
    """Prism from a convex outline [(x, z), ...] with thickness t along y."""
    if any(m.name == name for m in s.meshes):
        return name
    n = len(outline)
    V = [[x, y, z] for y in (-t / 2, t / 2) for x, z in outline]
    c0, c1 = len(V), len(V) + 1
    cx, cz = np.mean(outline, 0); V += [[cx, -t / 2, cz], [cx, t / 2, cz]]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[c0, i, j], [c1, n + j, n + i], [i, n + i, n + j], [i, n + j, j]]
    m = s.add_mesh(name=name); m.uservert = np.array(V, float).ravel(); m.userface = np.array(F).ravel()
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    return name


class Kit:
    def __init__(self, s, mats, body, rng, solid=False):
        self.s, self.m, self.b, self.r, self.solid, self.tag = s, mats, body, rng, solid, ""

    def sub(self, pos=(0, 0, 0), yaw=0., name=None, solid=None):
        kw = dict(name=name) if name else {}
        b = self.b.add_body(pos=list(pos), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], **kw)
        k = Kit(self.s, self.m, b, self.r, self.solid if solid is None else solid)
        k.tag = self.tag
        return k

    def target(self, name, pos, fits, access="top", tol=.03, body=None, yaw=0., **kw):
        """A place where an object of kind `fits` can stand: a site at its resting point."""
        n = f"{self.tag}/{name}"
        (body or self.b).add_site(name=n, pos=list(pos), size=[.004] * 3, group=5, quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        self.m.targets.append(dict(name=n, fits=tuple(fits), access=access, tol=tol, **kw))

    def hull(self, x, y, z):
        """Hidden collision box."""
        g = self.box(x, y, z, None, solid=True); g.group = 3
        return g

    def block(self, x, y, z, holes, mat):
        """Solid block with square holes [(x0, x1, y0, y1, z_bottom), ...]."""
        from .instrument_compiler import box_minus
        for a, b in box_minus((x[0], y[0], z[0]), (x[1], y[1], z[1]), [(np.array([h[0], h[2], h[4]]), np.array([h[1], h[3], z[1] + .01])) for h in holes]):
            self.box((a[0], b[0]), (a[1], b[1]), (a[2], b[2]), mat, solid=True)

    def _g(self, solid, **kw):
        c = self.solid if solid is None else solid
        kw.setdefault("mass", 0.) if self.b.name == "world" else None
        return self.b.add_geom(contype=int(c), conaffinity=int(c), group=0 if c else 1, **{k: v for k, v in kw.items() if v is not None})

    def box(self, x, y, z, mat, solid=None, **kw):
        """Box from intervals x=(x0,x1) y=(y0,y1) z=(z0,z1)."""
        a, b = np.array([x[0], y[0], z[0]], float), np.array([x[1], y[1], z[1]], float)
        return self._g(solid, type=G.mjGEOM_BOX, pos=(a + b) / 2, size=np.maximum((b - a) / 2, 5e-4), material=mat, **kw)

    def face(self, x, z, y, mat, t=.004, solid=False):
        """Thin front panel whose texture reads upright from the room."""
        return self._g(solid, type=G.mjGEOM_BOX, pos=[(x[0] + x[1]) / 2, y - t / 2, (z[0] + z[1]) / 2], quat=FACE,
                       size=[(x[1] - x[0]) / 2, (z[1] - z[0]) / 2, t / 2], material=mat)

    def cyl(self, p, r, h, mat, axis="z", solid=None):
        q = dict(z=[1, 0, 0, 0], x=ALONG_X, y=FACE)[axis]
        return self._g(solid, type=G.mjGEOM_CYLINDER, pos=list(p), size=[r, h / 2, 0], quat=q, material=mat)

    def rod(self, a, b, r, mat):
        return self._g(False, type=G.mjGEOM_CAPSULE, fromto=[*a, *b], size=[r, 0, 0], material=mat)

    def ball(self, p, r, mat):
        r = [r] * 3 if np.isscalar(r) else r
        return self._g(False, type=G.mjGEOM_ELLIPSOID, pos=list(p), size=r, material=mat)

    def mesh(self, name, p, mat, quat=(1, 0, 0, 0)):
        return self._g(False, type=G.mjGEOM_MESH, meshname=name, pos=list(p), quat=list(quat), material=mat)

    def lathe(self, name, prof, p, mat, quat=(1, 0, 0, 0)):
        return self.mesh(lathe(self.s, name, prof), p, mat, quat)
