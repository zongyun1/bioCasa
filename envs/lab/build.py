"""Compile a whole-lab spec into one MuJoCo scene with a mobile Franka."""
import mujoco
import numpy as np
from ..utils.sim import SIM_DT, add_panda
from .fixtures import BENCH_H, MODULES, LabError
from .kit import Kit, Mats
from .layouts import LAYOUTS, STYLES

G = mujoco.mjtGeom
CEIL = 4                                        # geom group of the ceiling, so views from above can hide it (instruments use 0-3 and 5)
WALLS = ("north", "south", "east", "west")
DEPTH = dict(door=.05, coats=.2, gap=0, gas=.35, bins=.4, rack=.5)


def wall_frame(wall, start, X, Y):
    """Origin and yaw of a run whose back is against `wall`; local x runs left to right when facing the wall."""
    return {"north": ([start, Y], 0.), "south": ([X - start, 0], np.pi), "west": ([0, start], np.pi / 2), "east": ([X, Y - start], -np.pi / 2)}[wall]


def build_lab(layout="island", style="maple_black", seed=0, robot=True, robot_at=None, extra=None):
    lab = LAYOUTS[layout] if isinstance(layout, str) else layout
    st = STYLES[style] if isinstance(style, str) else style
    rng = np.random.default_rng(seed)
    X, Y, Z = lab["room"]
    s = mujoco.MjSpec()
    s.compiler.degree = False
    s.option.timestep, s.option.integrator, s.option.cone = SIM_DT, mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio, s.option.noslip_iterations = 20, 5
    v, gl = s.visual, getattr(s.visual, "global_")
    v.headlight.ambient, v.headlight.diffuse, v.headlight.specular = [.50] * 3, [.20] * 3, [0] * 3
    v.quality.shadowsize, v.map.znear, v.map.zfar, v.quality.offsamples = 8192, .01, 40, 8
    gl.offwidth, gl.offheight = 1920, 1080
    s.stat.extent, s.stat.center = 3., [X / 2, Y / 2, 1]
    s.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.93, .94, .95], rgb2=[.80, .83, .86], width=256, height=1536)
    mats, w = Mats(s, st), s.worldbody

    def plane(name, pos, size, z, mat, solid, x=None):
        z = np.array(z, float); x = np.array(x if x is not None else ([1, 0, 0] if abs(z[0]) < .5 else [0, 1, 0]), float)
        R = np.column_stack([x, np.cross(z, x), z]); q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel())
        w.add_geom(name=name, type=G.mjGEOM_PLANE, pos=pos, size=[*size, .1], quat=q, material=mat, contype=int(solid), conaffinity=int(solid), group=CEIL if name == "ceiling" else 0)
    plane("floor", [X / 2, Y / 2, 0], [X / 2, Y / 2], [0, 0, 1], mats.tex("vinyl", st["floor"], 1, rep=1.2, spec=.3, refl=.07), True)
    plane("ceiling", [X / 2, Y / 2, Z], [X / 2, Y / 2], [0, 0, -1], mats.tex("ceiling", rep=.6, em=.42), False)
    wm = mats.flat(st["wall"], spec=.05, em=.10)
    for n, p, h, z in (("north", [X / 2, Y, Z / 2], (X / 2, Z / 2), [0, -1, 0]), ("south", [X / 2, 0, Z / 2], (X / 2, Z / 2), [0, 1, 0]), ("west", [0, Y / 2, Z / 2], (Y / 2, Z / 2), [1, 0, 0]), ("east", [X, Y / 2, Z / 2], (Y / 2, Z / 2), [-1, 0, 0])):
        plane("wall_" + n, p, h, z, wm, True)
    room = Kit(s, mats, w, rng)
    for x, y in (((0, X), (0, .012)), ((0, X), (Y - .012, Y)), ((0, .012), (0, Y)), ((X - .012, X), (0, Y))):
        room.box(x, y, (0, .10), mats.dark)
    nx, ny = max(1, round(X / 2.4)), max(1, round(Y / 2.2))
    for i in range(nx):
        for j in range(ny):
            cx, cy = (i + .5) * X / nx, (j + .5) * Y / ny
            room.box((cx - .6, cx + .6), (cy - .15, cy + .15), (Z - .012, Z - .001), mats.white).group = CEIL
            room.box((cx - .57, cx + .57), (cy - .12, cy + .12), (Z - .014, Z - .011), mats.lamp).group = CEIL
    for (dx, dy), c, sh in (((.18, .28), .36, True), ((-.35, -.25), .24, False)):
        w.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[X / 2, Y / 2, Z - .1], dir=[dx, dy, -1], diffuse=[c] * 3, specular=[.12] * 3, castshadow=sh)

    found, boxes, k = [], [], 0
    for r in lab["runs"]:
        if "wall" in r:
            if r["wall"] not in WALLS:
                raise LabError(f"wall must be one of {WALLS}, not '{r['wall']}'")
            p, yaw = wall_frame(r["wall"], r["start"], X, Y)
            L, have = r["start"] + sum(m["width"] for m in r["modules"]), X if r["wall"] in ("north", "south") else Y
            if L > have + 1e-6:
                raise LabError(f"the {r['wall']} run ends at {L:.2f} m but that wall is only {have:.2f} m long; drop a module or enlarge the room")
        else:
            p, yaw = r["at"], np.radians(r.get("yaw", 0))
        c, sn = np.cos(yaw), np.sin(yaw); x = 0.
        for m in r["modules"]:
            t, wd = m["type"], float(m["width"])
            if t != "gap":
                if t not in MODULES:
                    raise LabError(f"unknown module type '{t}'; use {sorted(MODULES) + ['gap']}")
                tag = f"m{k}"; k += 1
                pos = [p[0] + c * x, p[1] + sn * x, 0]
                kit = room.sub(pos, yaw, tag)
                n0 = len(found); MODULES[t](kit, wd, m, tag, found)
                D = DEPTH.get(t, .80)
                if t == "equipment":
                    from .fixtures import BBOX
                    D = BBOX[m["device"]][1][1] - BBOX[m["device"]][0][1] + .05
                Q = np.array([[pos[0] + c * a - sn * b, pos[1] + sn * a + c * b] for a in (0, wd) for b in (0, -D)])
                boxes.append(dict(tag=tag, type=t, lo=Q.min(0), hi=Q.max(0), front=[pos[0] + c * wd / 2 + sn * D, pos[1] + sn * wd / 2 - c * D], yaw=yaw, width=wd, items=m.get("items", [m["device"]] if "device" in m else [])))
                for f in found[n0:]:
                    f["module"] = tag
            x += wd
    for i, a in enumerate(boxes):
        if (a["lo"] < -.02).any() or (a["hi"] > [X + .02, Y + .02]).any():
            raise LabError(f"module {a['tag']} ({a['type']}) sticks out of the {X} x {Y} m room")
        for b in boxes[:i]:
            o = np.minimum(a["hi"], b["hi"]) - np.maximum(a["lo"], b["lo"])
            if o.min() > .02:
                raise LabError(f"modules {b['tag']} ({b['type']}) and {a['tag']} ({a['type']}) overlap by {o[0]:.2f} x {o[1]:.2f} m; move one of them")
    for i, m in enumerate(lab.get("walls", [])):
        p, yaw = wall_frame(m["wall"], m["start"], X, Y)
        MODULES[m["type"]](room.sub([*p, 0], yaw, f"w{i}"), float(m["width"]), m, f"w{i}", found)
    info = dict(room=[X, Y, Z], modules=boxes, objects=found)
    info["free"], info["stations"] = floor_plan(info)
    info["targets"] = {t["name"]: t for t in mats.targets}
    if extra:
        extra(s, mats, info, rng)
    if robot:
        a = robot_at or info["stations"][0]
        add_mobile_panda(s, mats, *a[:3])
    return s, info


ROBOT_R = .36


def floor_plan(info, cell=.05):
    """Occupancy grid of the floor for the mobile base. Every station must be reachable from every other one."""
    X, Y, _ = info["room"]; nx, ny = int(X / cell), int(Y / cell)
    gx, gy = np.meshgrid((np.arange(nx) + .5) * cell, (np.arange(ny) + .5) * cell, indexing="ij")
    free = (gx > ROBOT_R) & (gx < X - ROBOT_R) & (gy > ROBOT_R) & (gy < Y - ROBOT_R)
    for b in info["modules"]:
        d = np.hypot(np.maximum(0, np.maximum(b["lo"][0] - gx, gx - b["hi"][0])), np.maximum(0, np.maximum(b["lo"][1] - gy, gy - b["hi"][1])))
        free &= d > ROBOT_R
    st = []
    for b in info["modules"]:
        if b["type"] in ("coats", "gas", "bins", "door", "rack"):
            continue
        d = np.array([np.sin(b["yaw"]), -np.cos(b["yaw"])])
        p = np.array(b["front"]) + d * (ROBOT_R + .04)
        i, j = int(p[0] / cell), int(p[1] / cell)
        if not (0 <= i < nx and 0 <= j < ny and free[max(0, i - 1):i + 2, max(0, j - 1):j + 2].any()):
            raise LabError(f"no room for the robot in front of module {b['tag']} ({b['type']} {b['items']}); it needs a clear {2*ROBOT_R+.04:.2f} m aisle")
        st.append((float(p[0]), float(p[1]), float(b["yaw"] + np.pi / 2), b["tag"]))
    lab = np.zeros_like(free, int); i, j = int(st[0][0] / cell), int(st[0][1] / cell)
    i, j = min(((a, b) for a in range(max(0, i - 2), min(nx, i + 3)) for b in range(max(0, j - 2), min(ny, j + 3)) if free[a, b]), key=lambda q: abs(q[0] - i) + abs(q[1] - j))
    S = [(i, j)]; lab[i, j] = 1
    while S:
        a, b = S.pop()
        for u, v in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= u < nx and 0 <= v < ny and free[u, v] and not lab[u, v]:
                lab[u, v] = 1; S.append((u, v))
    for x, y, _, t in st:
        i, j = int(x / cell), int(y / cell)
        if not lab[max(0, i - 2):i + 3, max(0, j - 2):j + 3].any():
            raise LabError(f"the robot cannot drive to module {t}; widen the aisle that leads to it")
    return free, st


def add_mobile_panda(s, mats, x, y, yaw):
    """Franka on a holonomic base. Shoulder sits at bench height; base joints are world x, y and heading."""
    b = s.worldbody.add_body(name="base", pos=[x, y, 0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], gravcomp=1)
    c, sn = np.cos(yaw), np.sin(yaw)                                                   # joint axes in the body frame, so qpos is world-aligned
    for n, t, ax in (("base_x", "SLIDE", [c, -sn, 0]), ("base_y", "SLIDE", [sn, c, 0]), ("base_yaw", "HINGE", [0, 0, 1])):
        b.add_joint(name=n, type=getattr(mujoco.mjtJoint, "mjJNT_" + t), axis=ax, damping=900 if t == "SLIDE" else 500, armature=5)
    k = Kit(s, mats, b, None, solid=False)
    w, d = mats.flat((.93, .94, .95), spec=.5), mats.dark
    b.add_geom(name="base_hull", type=G.mjGEOM_BOX, pos=[-.06, 0, .22], size=[.28, .24, .16], contype=1, conaffinity=1, group=3, mass=60)
    k.box((-.32, .20), (-.24, .24), (.07, .36), w, mass=1); k.box((-.34, .22), (-.22, .22), (.10, .15), d, mass=1); k.box((-.20, .12), (-.15, .15), (.36, .40), d, mass=1)
    k.box((-.13, .09), (-.11, .11), (.40, BENCH_H - .02), w, mass=5); k.box((-.12, .08), (-.115, .115), (.45, .80), mats.grey, mass=1); k.box((-.15, .11), (-.13, .13), (BENCH_H - .02, BENCH_H), d, mass=1)
    k.b.add_geom(type=G.mjGEOM_BOX, pos=[.221, 0, .28], size=[.002, .12, .012], material=mats.flat((.2, .7, .9), em=.8), contype=0, conaffinity=0, mass=0)
    for sx in (-.24, .12):
        for sy in (-.19, .19):
            k.cyl((sx, sy, .06), .06, .05, mats.rubber, "y")
    add_panda(s, b, (0, 0, BENCH_H), pedestal=False)
    for n, kp in (("base_x", 20000), ("base_y", 20000), ("base_yaw", 8000)):
        a = s.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0], a.biasprm[1] = kp, -kp


TRAVEL = np.array([0, -.9, 0, -2.4, 0, 1.4, .785])     # folded arm, reaches 0.32 m from the base axis: inside ROBOT_R


def reset_robot(m, d, pose=TRAVEL):
    for i, q in enumerate(pose):
        d.joint(f"joint{i+1}").qpos[0] = q; d.actuator(f"actuator{i+1}").ctrl[0] = q
    for f in ("finger_joint1", "finger_joint2"):
        d.joint(f).qpos[0] = .04
    d.actuator("actuator8").ctrl[0] = 255
    mujoco.mj_forward(m, d)


def show_lids(m):
    """The lid of the large centrifuge sits in a display group that is never drawn. Call this on models that are only rendered: the planner reads the groups."""
    for g in range(m.ngeom):
        if m.geom_group[g] == 5 and "/geom_vis_top_lid__epp_" in m.geom(g).name:
            m.geom_group[g] = 2
