"""Furniture and floor-standing equipment. A module fills [0, w] along the wall; wall at y = 0, room towards -y."""
import functools, json, os
import mujoco
import numpy as np
from ..utils.sim import load_instrument
from .instrument_compiler import box_minus
from .props import BEAKER, FLASK, CARBOY, CYLINDER, EXT, LIVE, PROPS, pick, tube_slots

BENCH_H, BENCH_D = .90, .76                      # standing bench height; 30 in deep (NIH lab module)
BBOX = json.load(open(os.path.join(os.path.dirname(__file__), "device_bbox.json")))
JOINT = {"beckman-allegra-x15r": "main_lid_hinge", "eppendorf-5415r-microcentrifuge": "main_lid_hinge", "eppendorf-5810r-centrifuge": "top_lid_joint", "hettich-rotanta-460-robotic": "main_lid_hinge",
         "bionex-hig-centrifuge": "access_door_hinge", "biorad-cfx96-touch": "heated_lid_joint", "fms-explosion-proof-cold-storage": "outer_door_hinge", "liconic-stx-incubator": "outer_door_joint",
         "thermo-cytomat-incubator": "outer_service_door_hinge", "thermo-heracell-vios-160i": "outer_door_hinge", "ult-80c-freezer": "outer_door_hinge", "infors-multitron-pro": "front_door_hinge",
         "thermo-quantstudio-5": "veriflex_drawer_joint", "eppendorf-thermomixer-c": "thermotop_lid_joint", "ika-heidolph-hotplate": "temp_knob_joint"}
TINT = {"infors-multitron-pro": [((.72, .56, .34), (.90, .91, .92))]}                  # CAD export painted the white housing tan
BENCHTOP_DEVICES = [k for k, (a, b) in BBOX.items() if b[1] - a[1] <= .74 and b[2] <= .65]


class LabError(ValueError):
    """The lab spec cannot be built. Written to be fed back to the generating agent."""


def device(k, slug, x, front, z, tag):
    """Place a real instrument: x centre, front face at y=front, bottom at z. Its main lid/door/drawer stays articulated."""
    lo, hi = BBOX[slug]
    f = k.b.add_frame(pos=[x - (lo[0] + hi[0]) / 2, front - lo[1], z - lo[2]])
    inst = load_instrument(slug, JOINT.get(slug))
    for tint in TINT.get(slug, []):                                                    # CAD exports carry a few wrong paint colours
        for g in [*inst.geoms, *inst.materials]:
            if np.abs(np.array(g.rgba[:3]) - tint[0]).max() < .06:
                g.rgba = [*tint[1], g.rgba[3]]
    k.tag = tag
    fit_out(k, inst, slug)
    k.s.attach(inst, prefix=tag + "/", frame=f)
    return dict(kind="device", slug=slug, name=tag, joint=f"{tag}/{JOINT[slug]}" if slug in JOINT else None)


HANDLE = {"fms-explosion-proof-cold-storage": (-.295, -.425, .62, 1.10, -.36, False), "thermo-heracell-vios-160i": (-.25, -.500, .30, .60, -.44, True),
          "ult-80c-freezer": (-.40, -.505, .68, 1.06, -.44, True)}                    # x, y, z0, z1, door face, draw it

LID_HANDLE = {"eppendorf-5810r-centrifuge": (-.145, -.025, -.330, .317, -.290), "biorad-cfx96-touch": (-.05, .05, -.150, .325, -.100)}   # x0, x1, y, z, lid face


@functools.lru_cache(None)
def body_at(slug, name):
    m = load_instrument(slug, JOINT[slug]).compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    return d.xpos[m.body(name).id].copy()


def fit_out(k, inst, slug):
    """Make a CAD instrument usable: missing colliders, tube adapters, and the places where things go."""
    w = inst.worldbody
    drop = lambda *names: [inst.delete(b) for b in list(inst.bodies) if b.name in names]
    hull = lambda a, b: w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(np.array(a) + b) / 2, size=(np.array(b) - a) / 2, contype=1, conaffinity=1, group=3)

    def site(name, pos, fits, **kw):
        w.add_site(name=name, pos=pos, size=[.004] * 3, group=5); k.m.targets.append(dict(name=f"{k.tag}/{name}", fits=tuple(fits), **{**dict(access="top", tol=.03), **kw}))
    ALL = ["bottle", "beaker", "tflask", "cryobox", "tube_rack", "dish"]
    if slug in HANDLE:                                                                  # a bar the gripper can close around
        j = inst.joint(JOINT[slug]); fl, dm = (3., 8.) if slug == "ult-80c-freezer" else (1., 2.); j.frictionloss = fl; j.damping = np.r_[dm, np.zeros(np.size(j.damping) - 1)] if np.size(j.damping) > 1 else dm                    # a real door stays where it is left
        x, y, z0, z1, face, draw = HANDLE[slug]; b = inst.body("outer_door"); o = body_at(slug, "outer_door")
        kw = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, contype=2, conaffinity=2, rgba=[.75, .77, .79, 1], density=300, friction=[1.2, .02, .001], group=0 if draw else 3)
        b.add_geom(fromto=[*(np.array([x, y, z0]) - o), *(np.array([x, y, z1]) - o)], size=[.011, 0, 0], **kw)
        for z in (z0, z1):
            b.add_geom(fromto=[*(np.array([x, y, z]) - o), *(np.array([x, face, z]) - o)], size=[.009, 0, 0], **kw)
        for i, t in enumerate((.25, .5, .75)):
            b.add_site(name=f"handle{i}", pos=np.array([x, y, z0 + t * (z1 - z0)]) - o, size=[.004] * 3, group=5)
    if slug in LID_HANDLE:
        x0, x1, y, z, face = LID_HANDLE[slug]; b = inst.joint(JOINT[slug]).parent; o = body_at(slug, b.name)
        kw = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, contype=2, conaffinity=2, rgba=[.75, .77, .79, 1], density=300, friction=[1.2, .02, .001], group=0)
        b.add_geom(fromto=[*(np.array([x0, y, z]) - o), *(np.array([x1, y, z]) - o)], size=[.010, 0, 0], **kw)
        for x in (x0, x1):
            b.add_geom(fromto=[*(np.array([x, y, z]) - o), *(np.array([x, face, z]) - o)], size=[.008, 0, 0], **kw)
        for i, t in enumerate((.25, .5, .75)):
            b.add_site(name=f"handle{i}", pos=np.array([x0 + t * (x1 - x0), y, z]) - o, size=[.004] * 3, group=5)
    if slug == "eppendorf-5810r-centrifuge":
        for a, b in box_minus((-.34, -.285, .03), (.35, .29, .293), [((-.30, -.20, 0), (.135, .225, 1))]):      # housing around the rotor chamber
            hull(a, b)
        for bk, cx, n in ((3, -.2, 0), (1, .0355, 2)):                                                         # 50 ml adapters in the two empty buckets
            H = [(cx, .01 + dy) for dy in (-.03, .03)]
            for a, b in box_minus((cx - .040, -.052, .1525), (cx + .040, .072, .198), [(np.array([x - .0175, y - .0175, .158]), np.array([x + .0175, y + .0175, 1])) for x, y in H]):
                w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(a + b) / 2, size=(b - a) / 2, contype=1, conaffinity=1, group=0, rgba=[.86, .88, .90, 1])
            for i, (x, y) in enumerate(H):
                site(f"slot{n + i}", [x, y, .159], ["tube"], tol=.012, part=JOINT[slug])
        site("start", [.19, -.290, .20], [], kind="button", normal=(0, -1, 0))
    elif slug == "biorad-cfx96-touch":
        site("block", [0, .045, .193], ["strip"], tol=.02, part=JOINT[slug])
        site("start", [0, -.173, .1785], [], kind="button", normal=(0, 0, 1))
    elif slug == "fms-explosion-proof-cold-storage":
        for i, x in enumerate((-.15, .0, .15)):
            site(f"shelf{i}", [x, -.21, .932], ALL, access="front", part=JOINT[slug])
    elif slug == "thermo-heracell-vios-160i":
        drop("inner_glass_door", "shelf_2_slide")                       # the inner glass door is left out: one door per incubator
        for i, x in enumerate((-.10, .06)):
            site(f"shelf{i}", [x, -.27, .281], ALL, access="front", part=JOINT[slug])
    elif slug == "ult-80c-freezer":
        drop("inner_door_lower", "inner_door_upper")                                            # likewise the lower inner door
        for i, x in enumerate((-.22, -.05, .12)):
            site(f"shelf{i}", [x, -.28, .895], ALL, access="front", part=JOINT[slug])
    elif slug == "ika-heidolph-hotplate":
        inst.joint("temp_knob_joint").frictionloss = .03
        g = inst.geom("chassis_lower_col"); lo, hi = np.array(g.pos) - g.size, np.array(g.pos) + g.size                # the coarse box buried the knob
        g.pos = [g.pos[0], (lo[1] + .038 + hi[1]) / 2, g.pos[2]]; g.size = [g.size[0], (hi[1] - lo[1] - .038) / 2, g.size[2]]
        hull([lo[0], lo[1], lo[2]], [hi[0], lo[1] + .038, lo[2] + .018])
        site("knob", [-.055, -.1155, .052], [], kind="knob", joint="temp_knob_joint")
        site("plate", [0, .052, .102], ["beaker", "bottle", "flask"], tol=.04)
    elif slug == "qinstruments-bioshake-3000t":
        b = inst.worldbody.add_body(name="adapter", pos=[0, 0, 0])
        for q in box_minus((-.060, -.040, .056), (.060, .040, .106), [(np.array([x - .0165, -.0165, .062]), np.array([x + .0165, .0165, 1])) for x in (-.03, .03)]):
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(q[0] + q[1]) / 2, size=(q[1] - q[0]) / 2, contype=1, conaffinity=1, rgba=[.75, .77, .80, 1])
        for i, x in enumerate((-.03, .03)):
            site(f"slot{i}", [x, 0, .063], ["tube"], tol=.012)


@functools.lru_cache(None)
def prop_box(name):
    """Bounding box of a static prop, so that the planner keeps clear of it."""
    from .kit import Kit, Mats
    from .layouts import STYLES
    lo, hi = np.full(3, 9.), np.full(3, -9.)
    for seed in range(3):
        s = mujoco.MjSpec(); s.compiler.degree = False
        PROPS[name][0](Kit(s, Mats(s, STYLES["blue_white"]), s.worldbody.add_body(), np.random.default_rng(seed)))
        m = s.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        for g in range(m.ngeom):
            R = d.geom_xmat[g].reshape(3, 3); a = m.geom_aabb[g]; c, e = d.geom_xpos[g] + R @ a[:3], np.abs(R) @ a[3:]
            lo, hi = np.minimum(lo, c - e), np.maximum(hi, c + e)
    return lo, hi


def handle(k, x, y, z, L=.13, vert=True):
    a, b = ((x, y - .028, z - L / 2), (x, y - .028, z + L / 2)) if vert else ((x - L / 2, y - .028, z), (x + L / 2, y - .028, z))
    k.rod(a, b, .005, k.m.steel)
    for p in (a, b):
        k.rod(p, (p[0], y, p[2]), .004, k.m.steel)


def base_cabinet(k, w, kind="auto"):
    d, h = BENCH_D - .05, BENCH_H - .035
    k.box((0, w), (-d + .02, 0), (.10, h), k.m.cabinet, solid=True); k.box((0, w), (-d + .08, 0), (0, .10), k.m.dark, solid=True)
    n = max(1, round(w / .48)); c = w / n
    for i in range(n):
        x0, x1, y = i * c + .003, (i + 1) * c - .003, -d
        t = kind if kind != "auto" else pick(k, "drawers", "door", "door")
        rows = [(.105, .36), (.366, .60), (.606, h - .004)] if t == "drawers" else [(.105, .68), (.686, h - .004)]
        for a, b in rows:
            k.box((x0, x1), (y, y + .02), (a, b), k.m.cabinet)
            if b - a > .4:
                handle(k, x0 + .045 if i % 2 else x1 - .045, y, b - .11)
            else:
                handle(k, (x0 + x1) / 2, y, (a + b) / 2, vert=False)


def worktop(k, w, mat=None):
    k.box((0, w), (-BENCH_D, 0), (BENCH_H - .035, BENCH_H), mat or k.m.top, solid=True); k.box((0, w), (-.02, 0), (BENCH_H, BENCH_H + .10), mat or k.m.top, solid=True)


def stool(k, x, y):
    s = k.sub((x, y, 0), k.r.uniform(0, 6))
    for i in range(5):
        t = i * 2 * np.pi / 5; s.rod((0, 0, .09), (.25 * np.cos(t), .25 * np.sin(t), .06), .013, k.m.dark); s.ball((.25 * np.cos(t), .25 * np.sin(t), .028), .028, k.m.rubber)
    s.cyl((0, 0, .34), .026, .52, k.m.steel); s.lathe("seat", [(.17, 0), (.19, .015), (.19, .05), (.16, .065)], (0, 0, .58), k.m.accent if k.r.random() < .5 else k.m.dark)
    for i in range(16):
        a, b = i * np.pi / 8, (i + 1) * np.pi / 8; s.rod((.19 * np.cos(a), .19 * np.sin(a), .26), (.19 * np.cos(b), .19 * np.sin(b), .26), .008, k.m.steel)


def spread(k, items, w, y, z, tag, found, depth):
    """Lay items out left to right; real instruments and props share the row."""
    size = []
    for it in items:
        if it in BBOX:
            lo, hi = BBOX[it]; size.append((hi[0] - lo[0], hi[1] - lo[1]))
        elif it in PROPS:
            size.append(PROPS[it][1:])
        else:
            raise LabError(f"unknown item '{it}'; props: {sorted(PROPS)}; instruments: {sorted(BENCHTOP_DEVICES)}")
        if size[-1][1] > depth:
            raise LabError(f"item '{it}' is {size[-1][1]:.2f} m deep and does not fit a {depth:.2f} m deep surface; put it on the floor as an 'equipment' module")
    need = sum(a for a, _ in size)
    if need > w - .02:
        raise LabError(f"items {items} need {need:.2f} m but the surface is {w:.2f} m wide; remove items or widen the module")
    gap = (w - need) / len(items) if items else 0
    x = gap / 2
    for i, (it, (a, d)) in enumerate(zip(items, size)):
        cx = x + a / 2 + k.r.uniform(-.25, .25) * min(gap, .1)
        if it in BBOX:
            found.append(device(k, it, cx, -min(depth - .03, max(d + .06, .60)), z, f"{tag}_{i}_{it}"))
        else:
            cy = np.clip(y - (.10 if it == "workspace" and depth > .6 else 0) + k.r.uniform(-.05, .05), -depth + d / 2 + .02, -d / 2 - .03)
            q = k.sub((cx, cy, z), k.r.uniform(-.12, .12)); q.tag = f"{tag}_{i}_{it}"; PROPS[it][0](q)
            if it not in LIVE:
                a_, b_ = prop_box(it); q.hull(*zip(a_ + [0, 0, .001], b_))
            found.append(dict(kind="prop", name=f"{tag}_{i}_{it}"))
        x += a + gap


def reagent_shelf(k, w, both=False):
    """Two-tier shelf above the bench with power strip and task light, as in the reference photos."""
    y0, y1 = (-.31, -.005)
    for x in (.02, w - .02):
        k.box((x - .018, x + .018), (-.045, -.005), (BENCH_H, 1.92), k.m.frame)
    for z in (1.40, 1.72):
        k.box((0, w), (y0, y1), (z, z + .022), k.m.frame, solid=True); k.box((0, w), (y0, y0 + .006), (z + .022, z + .055), k.m.frame)
        x = .05
        while x < w - .12:
            t = pick(k, "bottle", "bottle", "bottle", "box", "tips", "gloves", "gap")
            c = k.sub((x, -.17 + k.r.uniform(-.03, .03), z + .022), k.r.uniform(-.08, .08))
            if t == "bottle":
                n = int(min(k.r.integers(2, 6), (w - x - .05) // .112))
                for i in range(n):
                    PROPS["bottle"][0](c, x=.05 + i * .112)
                x += max(n, 1) * .112
            elif t == "box" and x + .3 < w - .04:
                c.b.pos = [x + .14, -.17, z + .022]; pick(k, PROPS["drawer_box"][0], PROPS["tissue_box"][0])(c); x += .29
            elif t == "tips" and x + .27 < w - .04:
                c.b.pos = [x + .13, -.17, z + .022]; PROPS["tip_boxes"][0](c); x += .27
            elif t == "gloves" and x + .26 < w - .04:
                c.b.pos = [x + .13, -.17, z + .022]; PROPS["glove_box"][0](c); x += .27
            else:
                x += .1
    k.box((.03, w - .03), (-.06, -.022), (1.12, 1.19), k.m.white)                       # power raceway
    for i in range(max(2, int(w / .35))):
        x = .15 + i * (w - .3) / max(1, int(w / .35) - 1)
        k.face((x - .035, x + .035), (1.13, 1.18), -.06, k.m.grey, t=.003); k.face((x - .012, x + .012), (1.145, 1.165), -.063, k.m.dark, t=.002)
    k.box((.06, w - .06), (y0 + .03, y0 + .08), (1.385, 1.40), k.m.lamp)


def upper_cabinet(k, w):
    z0, z1, d = 1.58, 2.25, .33
    k.box((0, w), (-d, 0), (z0, z0 + .02), k.m.cabinet, solid=True); k.box((0, w), (-d, 0), (z1 - .02, z1), k.m.cabinet, solid=True); k.box((0, w), (-.015, 0), (z0, z1), k.m.cabinet)
    k.box((.02, w - .02), (-d + .03, -.02), (1.90, 1.91), k.m.white)
    n = max(1, round(w / .45)); c = w / n
    for i in range(n + 1):
        k.box((max(0, i * c - .01), min(w, i * c + .01)), (-d, 0), (z0, z1), k.m.cabinet)
    for i in range(n):
        x0, x1 = i * c + .004, (i + 1) * c - .004
        for a, b in (((x0, x1), (z0 + .004, z0 + .065)), ((x0, x1), (z1 - .065, z1 - .004)), ((x0, x0 + .055), (z0 + .004, z1 - .004)), ((x1 - .055, x1), (z0 + .004, z1 - .004))):
            k.box(a, (-d - .02, -d), b, k.m.cabinet)
        k.box((x0 + .055, x1 - .055), (-d - .012, -d - .008), (z0 + .065, z1 - .065), k.m.glass)
        handle(k, x0 + .03 if i % 2 else x1 - .03, -d - .02, z0 + .17)
        for z in (z0 + .02, 1.91):
            for j in range(int((c - .1) / .11)):
                if k.r.random() < .85:
                    PROPS[pick(k, "bottle", "bottle", "beakers")][0](k.sub((x0 + .1 + j * .11, -.16, z)))
    k.box((.06, w - .06), (-d + .03, -d + .08), (z0 - .015, z0), k.m.lamp)


def bench(k, w, spec, tag, found):
    base_cabinet(k, w, spec.get("base", "auto")); worktop(k, w)
    top_part(k, w, spec, tag, found)


def top_part(k, w, spec, tag, found):
    up = spec.get("above", "none")
    if up == "shelf":
        reagent_shelf(k, w)
    elif up == "cabinet":
        upper_cabinet(k, w)
    elif up != "none":
        raise LabError(f"module '{tag}': above must be shelf, cabinet or none")
    limit = 1.38 if up == "shelf" else 1.56
    for it in spec.get("items", []):
        if up != "none" and it in BBOX and BENCH_H + BBOX[it][1][2] > limit:
            raise LabError(f"module '{tag}': '{it}' is {BBOX[it][1][2]:.2f} m tall and hits the {up} above; use above: none")
    spread(k, spec.get("items", []), w, -.42, BENCH_H, tag, found, BENCH_D)


def knee_bench(k, w, spec, tag, found):
    """Sit-down place (microscopy, computer): open knee space, legs, stool."""
    worktop(k, w)
    for x in (.02, w - .02):
        k.box((x - .02, x + .02), (-BENCH_D + .04, -.02), (0, BENCH_H - .035), k.m.frame, solid=True)
    k.box((.04, w - .04), (-.05, -.03), (.45, .75), k.m.frame)
    stool(k, w / 2 + k.r.uniform(-.1, .1), -BENCH_D - .12)
    top_part(k, w, spec, tag, found)


def sink(k, w, spec, tag, found):
    base_cabinet(k, w, "door")
    a, b, c = w / 2 - .25, w / 2 + .25, k.m.top                                      # worktop with a real opening
    z = (BENCH_H - .035, BENCH_H)
    for x, y in (((0, a), (-BENCH_D, 0)), ((b, w), (-BENCH_D, 0)), ((a, b), (-BENCH_D, -.60)), ((a, b), (-.20, 0))):
        k.box(x, y, z, c, solid=True)
    k.box((0, w), (-.02, 0), (BENCH_H, BENCH_H + .10), c)
    k.box((a, b), (-.60, -.20), (BENCH_H - .034, BENCH_H - .028), k.m.steel, solid=True)
    for x, y in (((a, a + .008), (-.6, -.2)), ((b - .008, b), (-.6, -.2)), ((a, b), (-.6, -.592)), ((a, b), (-.208, -.2))):
        k.box(x, y, (BENCH_H - .03, BENCH_H + .004), k.m.steel)
    k.cyl((w / 2, -.4, BENCH_H - .027), .03, .004, k.m.dark); k.tag = tag
    k.target("basin", (w / 2 + .10, -.48, BENCH_H - .027), ["beaker", "flask"], tol=.06); k.target("basin1", (w / 2 - .10, -.48, BENCH_H - .027), ["beaker", "flask"], tol=.06)
    P = [(w / 2, -.14, BENCH_H), (w / 2, -.14, BENCH_H + .30)] + [(w / 2, -.14 - .09 * (1 - np.cos(t)), BENCH_H + .30 + .09 * np.sin(t)) for t in np.linspace(0, np.pi, 9)[1:]] + [(w / 2, -.32, BENCH_H + .22)]
    for p, q in zip(P, P[1:]):
        k.rod(p, q, .011, k.m.steel)
    for sx, c in ((-1, k.m.red), (1, k.m.blue)):
        k.cyl((w / 2 + sx * .09, -.14, BENCH_H + .03), .012, .06, k.m.steel); k.box((w / 2 + sx * .09 - .035, w / 2 + sx * .09 + .035), (-.146, -.134), (BENCH_H + .06, BENCH_H + .072), c)
    k.box((.05, w - .05), (-.02, 0), (1.25, 2.0), k.m.steel)                          # peg drying rack
    for i in range(int((w - .2) / .13)):
        for j in range(5):
            x, z = .13 + i * .13 + (j % 2) * .05, 1.33 + j * .135
            k.rod((x, -.02, z), (x, -.13, z + .045), .005, k.m.white)
            if k.r.random() < .45:
                q = [np.cos(1.0), np.sin(1.0), 0, 0]                                     # glassware hangs mouth-down on the pegs
                k.lathe(*pick(k, ("flask", FLASK), ("beaker", BEAKER)), (x, -.15, z + .055), k.m.clear, q)
    PROPS["wash_bottle"][0](k.sub((.12, -.12, BENCH_H))); PROPS["wash_bottle"][0](k.sub((w - .12, -.12, BENCH_H)))


def biosafety_cabinet(k, w, spec, tag, found):
    """Class II cabinet on a stand; work surface at bench height so the arm can use it. The sash slides."""
    d, z0, z1, h = .80, BENCH_H - .10, 2.15, BENCH_H
    W, S = k.m.white, k.m.steel
    for x in (.05, w - .05):
        for y in (-d + .06, -.06):
            k.box((x - .025, x + .025), (y - .025, y + .025), (0, z0), k.m.grey, solid=True)
        k.box((x - .02, x + .02), (-d + .06, -.06), (.12, .16), k.m.grey)
    k.box((0, w), (-d, 0), (z0, h - .012), W, solid=True); k.box((.05, w - .05), (-d + .03, -.08), (h - .012, h), S, solid=True)
    for x in ((0, .05), (w - .05, w)):
        k.box(x, (-d, 0), (z0, 1.62), W, solid=True)
    k.box((.05, w - .05), (-.08, 0), (h, 1.62), S, solid=True)
    for x in ((.05, .054), (w - .054, w - .05)):
        k.box(x, (-d + .08, -.08), (h, 1.60), S)
    k.box((0, w), (-d + .14, 0), (1.60, z1), W, solid=True)
    k.b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=wedge(k.s, w, d, 1.60, z1), material=W, contype=0, conaffinity=0, group=1)
    n = int((w - .2) / .03)
    for i in range(n):
        x = .1 + (i + .5) * (w - .2) / n
        k.box((x - .006, x + .006), (-d + .045, -d + .095), (h, h + .001), k.m.dark); k.box((x - .005, x + .005), (-.081, -.079), (h + .03, h + .10), k.m.dark)
    k.box((.12, w - .12), (-.34, -.28), (1.585, 1.60), k.m.lamp)
    k.face((w * .36, w * .64), (1.72, 1.80), -d + .055, k.m.flat((.10, .16, .20))); k.face((w * .38, w * .5), (1.735, 1.785), -d + .050, k.m.flat((.25, .75, .85), em=.7))
    for i in range(4):
        k.cyl((w * (.53 + .025 * i), -d + .048, 1.76), .008, .008, pick(k, k.m.green, k.m.white, k.m.blue), "y")
    k.box((0, w), (-d - .006, -d + .03), (h - .055, h - .012), k.m.accent)
    s = k.b.add_body(name=tag + "/sash", pos=[w / 2, -d + .05, 1.18], gravcomp=1)
    s.add_joint(name=tag + "/sash", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[-.27, .36], limited=True, frictionloss=8, damping=20)
    kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=2, conaffinity=2, group=0)
    s.add_geom(pos=[0, 0, .24], size=[w / 2 - .055, .003, .24], material=k.m.glass, mass=3, **kw); s.add_geom(pos=[0, -.008, .012], size=[w / 2 - .055, .014, .012], material=S, mass=1, **kw)
    found.append(dict(kind="fixture", name=tag + "/sash", joint=tag + "/sash"))
    spread(k.sub((.08, -.12, 0)), spec.get("items", ["bottles", "workspace", "falcon_rack"]), w - .16, -.40, h, tag, found, d - .24)


def wedge(s, w, d, z0, z1):
    n = f"wedge{w:.2f}"
    if not any(m.name == n for m in s.meshes):
        o = [(-d + .02, z0), (-d + .14, z1), (-d + .15, z1), (-d + .15, z0)]
        V = [[x, y, z] for x in (0, w) for y, z in o]; F = []
        for i in range(4):
            j = (i + 1) % 4; F += [[i, j, 4 + j], [i, 4 + j, 4 + i]]
        F += [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
        m = s.add_mesh(name=n); m.uservert = np.array(V, float).ravel(); m.userface = np.array(F).ravel(); m.smoothnormal = False
    return n


def equipment(k, w, spec, tag, found):
    slug = spec.get("device")
    if slug not in BBOX:
        raise LabError(f"module '{tag}': device must be one of {sorted(BBOX)}")
    lo, hi = BBOX[slug]; dw, dd, dh = np.subtract(hi, lo)
    if dw > w:
        raise LabError(f"module '{tag}': {slug} is {dw:.2f} m wide, the module only {w:.2f} m")
    n = int(spec.get("stack", 1)); z = float(spec.get("lift", 0))
    if n * dh + z > 2.3:
        raise LabError(f"module '{tag}': a stack of {n} x {slug} is {n*dh+z:.2f} m tall; the limit is 2.30 m")
    if z > 0:                                                                          # steel stand
        for x in (w / 2 - dw / 2 + .03, w / 2 + dw / 2 - .03):
            for y in (-dd - .01, -.07):
                k.box((x - .02, x + .02), (y - .02, y + .02), (0, z - .03), k.m.grey, solid=True)
        k.box((w / 2 - dw / 2, w / 2 + dw / 2), (-dd - .04, -.04), (z - .03, z), k.m.steel, solid=True); k.box((w / 2 - dw / 2 + .02, w / 2 + dw / 2 - .02), (-dd - .02, -.06), (.2, .22), k.m.steel)
        for i in range(max(1, int(dw / .36))):
            PROPS["carton"][0](k.sub((w / 2 - dw / 2 + .22 + i * .36, -dd / 2, .22)))
    for i in range(n):
        found.append(device(k, slug, w / 2, -dd - .04, z + i * dh, f"{tag}_{i}_{slug}"))
    if spec.get("boxes", n == 1 and dh > 1):
        for i in range(max(1, int(dw / .36))):
            pick(k, PROPS["styro"][0], PROPS["carton"][0])(k.sub((w / 2 - dw / 2 + .2 + i * .34, -dd * .5, z + dh), k.r.uniform(-.1, .1)))


def rack(k, w, spec, tag, found):
    """Chrome wire shelving with supplies."""
    d = .46
    for x in (.02, w - .02):
        for y in (-d, -.03):
            k.cyl((x, y, .97), .0125, 1.94, k.m.steel, solid=True)
    for z in (.18, .62, 1.05, 1.48, 1.90):
        for y in (-d, -.03):
            k.rod((.02, y, z), (w - .02, y, z), .006, k.m.steel); k.rod((.02, y, z - .035), (w - .02, y, z - .035), .004, k.m.steel)
        for i in range(int(w / .1)):
            k.rod((.06 + i * .1, -d, z), (.06 + i * .1, -.03, z), .004, k.m.steel)
        k.box((0, w), (-d, -.03), (z - .006, z - .001), k.m.flat((.7, .72, .74), .15), solid=True)
        x = .05
        while x < w - .3:
            it = pick(k, "carton", "carton", "styro", "drawer_box", "glove_box", "carboy", "bottles")
            if it == "carboy":
                if z < 1.8:
                    k.lathe("carboyl", [(.122, .008), (.122, .17)], (x + .14, -.24, z), k.m.flat((.80, .88, .94), .8)); k.lathe("carboy", CARBOY, (x + .14, -.24, z), k.m.frost); k.cyl((x + .14, -.24, z + .40), .045, .03, k.m.blue)
                x += .31
            else:
                a = PROPS[it][1]
                if x + a > w - .03:
                    x += .1; continue
                PROPS[it][0](k.sub((x + a / 2, -.24, z), k.r.uniform(-.06, .06))); x += a + .03


def gas(k, w, spec, tag, found):
    for i, x in enumerate(np.arange(.16, w - .1, .3)):
        k.lathe("gascyl", CYLINDER, (x, -.17, 0), k.m.flat([(.45, .47, .50), (.20, .42, .30), (.55, .20, .18)][i % 3])); k.cyl((x, -.17, 1.49), .025, .10, k.m.flat((.75, .62, .25)))
        k.rod((x, -.17, 1.50), (x + .07, -.17, 1.50), .008, k.m.flat((.75, .62, .25))); k.cyl((x + .06, -.21, 1.55), .03, .02, k.m.white, "y")
    k.box((0, w), (-.32, -.31), (.75, .79), k.m.steel); k.box((0, w), (-.32, 0), (0, 1.4), k.m.flat((1, 1, 1), 0), solid=True)


def coats(k, w, spec, tag, found):
    k.box((.02, w - .02), (-.03, 0), (1.62, 1.70), k.m.cabinet)
    O = [(-.20, 0), (.20, 0), (.19, .55), (.17, .85), (.05, .97), (-.05, .97), (-.17, .85), (-.19, .55)]
    from .kit import extrude
    for i in range(int((w - .1) / .22)):
        x = .16 + i * .22; q = k.r.uniform(-.25, .25); c = k.sub((x, -.10, .68), q)
        c.mesh(extrude(k.s, "coat", O, .07), (0, 0, 0), k.m.flat((.95, .95, .96), spec=.02))
        for sx in (-1, 1):
            c.rod((sx * .17, -.01, .80), (sx * .22, -.02, .30), .036, k.m.flat((.93, .93, .945), spec=.02))
        c.rod((0, -.037, .02), (0, -.037, .80), .003, k.m.grey); c.box((-.13, -.04), (-.04, -.034), (.34, .46), k.m.flat((.90, .90, .92))); k.rod((x, -.03, 1.66), (x, -.10, 1.63), .006, k.m.steel)


def bins(k, w, spec, tag, found):
    for i, c in enumerate(["red", "blue", "grey"][:max(1, int(w / .38))]):
        x = .19 + i * .38
        k.lathe("bin", [(.13, 0), (.165, .50)], (x, -.2, 0), getattr(k.m, c)); k.lathe("binrim", [(.165, .49), (.176, .495), (.176, .515), (.150, .515)], (x, -.2, 0), getattr(k.m, c)); k.cyl((x, -.2, .516), .150, .002, k.m.rubber)
        k.tag = tag; k.box((x - .13, x + .13), (-.33, -.07), (0, .02), k.m.dark, solid=True)
        for t in np.arange(12) * np.pi / 6:                                    # open drum: twelve wall panels
            q = k.b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x + .157 * np.cos(t), -.2 + .157 * np.sin(t), .25], size=[.006, .043, .25], quat=[np.cos(t / 2), 0, 0, np.sin(t / 2)], contype=1, conaffinity=1, group=3)
        k.target(f"bin{i}", (x, -.2, .52), ["dish", "strip", "tube"], kind="drop", tol=.14, waste=True)
        k.face((x - .06, x + .06), (.22, .38), -.35, k.m.tex("notice" if i == 0 else "label", (.2, .5, .3) if i else (.5, .5, .5)))


def door(k, w, spec, tag, found):
    x0, x1 = w / 2 - .47, w / 2 + .47
    k.box((x0 - .06, x0), (-.05, .0), (0, 2.12), k.m.frame); k.box((x1, x1 + .06), (-.05, 0), (0, 2.12), k.m.frame); k.box((x0 - .06, x1 + .06), (-.05, 0), (2.06, 2.12), k.m.frame)
    k.box((x0, x1), (-.035, 0), (.005, 2.06), k.m.panel2, solid=True); k.box((x1 - .30, x1 - .14), (-.038, -.034), (1.0, 1.85), k.m.flat((.45, .58, .64), .9, .9, .9)); handle(k, x1 - .07, -.035, 1.05, .22)
    k.face((x0 + .15, x0 + .36), (1.40, 1.70), -.036, k.m.tex("notice")); k.lathe("ext", EXT, (x1 + .22, -.12, .30), k.m.red); k.box((x1 + .20, x1 + .24), (-.05, 0), (.5, .56), k.m.steel)
    k.box((w / 2 - .17, w / 2 + .17), (-.06, 0), (2.2, 2.34), k.m.flat((.10, .55, .30), em=.6)); k.face((w / 2 - .12, w / 2 + .12), (2.24, 2.30), -.06, k.m.lamp, t=.002)


def window(k, w, spec, tag, found):
    z0, z1 = 1.0 if not spec.get("low") else .4, 2.35
    k.face((.08, w - .08), (z0, z1), -.002, k.m.tex("sky", em=.9))
    n = max(1, round(w / .9))
    for i in range(n + 1):
        x = .06 + i * (w - .12) / n; k.box((x - .025, x + .025), (-.05, 0), (z0 - .03, z1 + .03), k.m.white)
    for z in (z0, z0 + .95, z1):
        k.box((.04, w - .04), (-.05, 0), (z - .025, z + .025), k.m.white)
    k.box((0, w), (-.13, 0), (z0 - .055, z0 - .025), k.m.white); k.box((.02, w - .02), (-.07, -.02), (z1 + .03, z1 + .10), k.m.white)


def wall_art(k, w, spec, tag, found):
    if spec.get("board"):
        a, b = max(0, w / 2 - .75), min(w, w / 2 + .75)
        k.box((a, b), (-.025, 0), (1.05, 2.0), k.m.steel); k.face((a + .03, b - .03), (1.08, 1.97), -.025, k.m.tex("whiteboard", seed=1)); k.box((a + .1, b - .1), (-.08, 0), (1.04, 1.055), k.m.steel)
        return
    for i in range(int(w / .85)):
        x = .1 + i * .85; k.face((x, x + .62), (1.10, 1.97), -.001, k.m.tex("poster", k.m.style["accent"] if i % 2 else (.2, .35, .6), i + 1))


MODULES = dict(bench=bench, knee_bench=knee_bench, sink=sink, biosafety_cabinet=biosafety_cabinet, equipment=equipment, rack=rack, gas=gas, coats=coats, bins=bins, door=door, window=window, wall_art=wall_art)
