"""Graspable open glassware and a pipette, drawn like the lab props, for use with LiquidSystem."""
import mujoco
import numpy as np
from ..lab.kit import Kit, lathe
from .shapes import shape

G = mujoco.mjtGeom


def add_vessel(s, mats, name, kind, pos, mass=.08, free=True, mat=None):
    """Open vessel. Visual: glass with wall thickness. Collision: solid stacked cylinders (tips pass through them)."""
    S = shape(kind); b = s.worldbody.add_body(name=name, pos=list(pos))
    if free:
        b.add_freejoint(name=name)
    inn = [(float(r), float(z)) for r, z in S.inner]; w = S.outer_r - S.rr
    out = [(inn[0][0] + w, 0.)] + [(r + w, z) for r, z in inn[1:]]
    b.add_geom(type=G.mjGEOM_MESH, meshname=lathe(s, "open_" + kind.replace("@", "_"), out + inn[::-1], 32), material=mat or mats.clear, contype=0, conaffinity=0, group=1, mass=0)
    seg = [(a, c) for a, c in zip(out, out[1:]) if c[1] - a[1] > .003]
    for (r0, z0), (r1, z1) in seg:
        b.add_geom(type=G.mjGEOM_CYLINDER, size=[(r0 + r1) / 2, (z1 - z0) / 2, 0], pos=[0, 0, (z0 + z1) / 2], contype=3, conaffinity=3, group=3, mass=mass / len(seg), friction=[1.2, .02, .001], condim=4)
    return b


TIP = (0, 0, -.215)                                 # pipette tip in its body frame


def add_pipette(s, mats, name, pos, free=True, tint=None):
    """5 mL pipette; origin mid-handle, tip straight down. Only the handle collides."""
    b = s.worldbody.add_body(name=name, pos=list(pos))
    if free:
        b.add_freejoint(name=name)
    k = Kit(s, mats, b, None); g = mats.flat((.90, .91, .92), spec=.5)
    for q in (k.rod((0, 0, -.052), (0, 0, .048), .0145, g), k.rod((0, 0, -.12), (0, 0, -.06), .0085, mats.flat((.78, .80, .82))), k.rod((0, 0, .062), (0, 0, .078), .005, mats.white),
              k.rod((0, 0, .078), (0, 0, .086), .010, tint or mats.blue), k.box((-.007, .007), (-.016, -.0135), (.0, .035), mats.dark), k.lathe("ptip", [(.0012, -.215), (.0062, -.150), (.0078, -.118)], (0, 0, 0), mats.clear)):
        q.mass = 0
    b.add_geom(type=G.mjGEOM_CYLINDER, size=[.0145, .05, 0], contype=3, conaffinity=3, group=3, mass=.09, friction=[1.5, .02, .001], condim=4)
    return b
