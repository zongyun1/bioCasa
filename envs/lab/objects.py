"""Things the robot carries: detailed visual, simple collider, and how to grasp them."""
import mujoco
import numpy as np
from .kit import Kit
from .props import BEAKER, BOTTLE, CAP, FLASK, LIQ

G = mujoco.mjtGeom
# grasp: list of (mode, height above the object's base, yaw options in the object frame or None = any)
# top = fingers point down; front = fingers come in from the front, tilted down by 25-50 degrees
KINDS = {
    "tube": dict(name="tube", grasps=[("top", .098, None)], h=.123, sym=True),
    "bottle": dict(name="reagent bottle", grasps=[("front", .064, None), ("top", .122, None)], h=.140, sym=True),
    "beaker": dict(name="beaker", grasps=[("top", .070, None), ("front", .055, None)], h=.085, sym=True),
    "flask": dict(name="culture flask", grasps=[("top", .098, None)], h=.115, sym=True),
    "dish": dict(name="stack of petri dishes", grasps=[("top", .030, None), ("front", .030, None)], h=.052, sym=True),
    "tflask": dict(name="cell culture flask", grasps=[("front", .016, (0, np.pi)), ("top", .016, (0, np.pi))], h=.030, sym=False),
    "strip": dict(name="PCR tube strip", grasps=[("top", .014, (np.pi / 2, -np.pi / 2))], h=.026, sym=False),
    "cryobox": dict(name="cryobox", grasps=[("front", .034, (0, np.pi)), ("top", .040, (0, np.pi, np.pi / 2, -np.pi / 2))], h=.052, sym=False),
}


def add_object(s, mats, name, kind, pos, yaw, rng):
    b = s.worldbody.add_body(name=name, pos=list(pos), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    b.add_freejoint(name=name)
    k = Kit(s, mats, b, rng); liq = mats.flat(LIQ[rng.integers(len(LIQ))], .9, .4)

    def col(t, pos, size, mass):
        b.add_geom(type=getattr(G, "mjGEOM_" + t), pos=pos, size=size, mass=mass, contype=3, conaffinity=3, group=3, friction=[1.8, .03, .002], condim=4, solref=[.004, 1], priority=1)          # stiff contact: a soft one lets held things creep
    if kind == "tube":
        k.lathe("t50l", [(.003, .009), (.0125, .024), (.0125, .06)], (0, 0, 0), liq); k.lathe("t50", [(.004, .007), (.014, .022), (.014, .108)], (0, 0, 0), mats.frost); k.cyl((0, 0, .115), .0155, .016, mats.blue)
        col("CYLINDER", [0, 0, .055], [.014, .055, 0], .04); col("CYLINDER", [0, 0, .1155], [.0155, .0075, 0], .01)
    elif kind == "bottle":
        q = .78; P = lambda p: [(r * q, z * q) for r, z in p]
        k.lathe("obliq", [(.029, .004), (.0305, .008), (.0305, .062)], (0, 0, 0), liq); k.lathe("obottle", P(BOTTLE), (0, 0, 0), mats.clear); k.lathe("ocap", P(CAP), (0, 0, 0), mats.blue)
        k.face((-.018, .018), (.034, .066), -.0332, mats.tex("label", (.3, .5, .7), 1), t=.002)
        col("CYLINDER", [0, 0, .048], [.0335, .048, 0], .13); col("CYLINDER", [0, 0, .1175], [.0165, .0215, 0], .02)
    elif kind == "beaker":
        q = .86; k.lathe("obkl", [(.028, .004), (.0285, .036)], (0, 0, 0), liq); k.lathe("obk", [(r * q, z * q) for r, z in BEAKER], (0, 0, 0), mats.clear); col("CYLINDER", [0, 0, .042], [.0315, .042, 0], .08)
    elif kind == "flask":
        k.lathe("oflaskl", [(.036, .004), (.038, .008), (.030, .034)], (0, 0, 0), liq); k.lathe("oflask", [(r * .92, z * .95) for r, z in FLASK], (0, 0, 0), mats.clear); k.cyl((0, 0, .112), .0175, .010, mats.steel)
        col("CYLINDER", [0, 0, .016], [.041, .016, 0], .06); col("CYLINDER", [0, 0, .055], [.027, .023, 0], .03); col("CYLINDER", [0, 0, .0965], [.0165, .0185, 0], .02)
    elif kind == "dish":
        for i in range(3):
            z = i * .0173; k.cyl((0, 0, z + .006), .028, .006, mats.flat((.93, .82, .50), .95, .4)); k.cyl((0, 0, z + .0085), .031, .0165, mats.clear)
        col("CYLINDER", [0, 0, .026], [.031, .026, 0], .05)
    elif kind == "tflask":
        k.box((-.024, .024), (-.040, .040), (.002, .009), mats.flat((.86, .22, .30), .9), solid=False); k.box((-.025, .025), (-.042, .042), (0, .028), mats.clear, solid=False); k.cyl((0, .050, .016), .010, .016, mats.frost, "y"); k.cyl((0, .064, .016), .0135, .016, mats.red, "y")
        col("BOX", [0, 0, .014], [.025, .042, .014], .05); col("BOX", [0, .058, .016], [.0125, .016, .0125], .01)
    elif kind == "strip":
        k.box((-.038, .038), (-.0055, .0055), (.016, .019), mats.clear, solid=False)
        for i in range(8):
            x = (i - 3.5) * .0092; k.lathe("pcrw", [(.0014, 0), (.0034, .014), (.0034, .019)], (x, 0, 0), mats.frost); k.cyl((x, 0, .0215), .0038, .005, mats.blue if i % 2 else mats.white)
        col("BOX", [0, 0, .012], [.038, .0055, .012], .02)
    elif kind == "cryobox":
        k.box((-.032, .032), (-.032, .032), (0, .034), mats.white, solid=False); k.box((-.0325, .0325), (-.0325, .0325), (.034, .052), mats.blue, solid=False); k.face((-.02, .02), (.008, .028), -.032, mats.tex("label", (.2, .4, .7), 2), t=.001)
        col("BOX", [0, 0, .026], [.0325, .0325, .026], .10)
    for g in b.geoms:
        if g.contype == 0:
            g.mass = 0
    return b
