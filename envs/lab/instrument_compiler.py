"""Compile a generated InstrumentSpec (JSON) into an articulated MuJoCo model.

Convention: origin at the bottom centre, front face towards -y, metres everywhere.
The body is a solid box minus axis-aligned cavities, so every collision shape is an exact box.
"""
import mujoco
import numpy as np
from ..utils.sim import GEN_PANEL_GROUP as PANEL_GROUP

G = mujoco.mjtGeom
PALETTE = dict(white=(.93, .93, .92), ivory=(.90, .87, .79), grey=(.55, .57, .6), charcoal=(.2, .21, .23),
               blue=(.16, .36, .68), teal=(.1, .52, .54), green=(.2, .55, .3), orange=(.9, .45, .12),
               red=(.75, .15, .13), steel=(.72, .74, .77), black=(.08, .08, .09), yellow=(.92, .76, .2))


class SpecError(ValueError):
    """The spec is not buildable. The message is written to be fed back to the generating agent."""


def color(c, a=1.0):
    if isinstance(c, str):
        if c not in PALETTE:
            raise SpecError(f"unknown color '{c}'; use one of {sorted(PALETTE)}")
        c = PALETTE[c]
    return [*map(float, c[:3]), a]


def box_minus(lo, hi, holes):
    """Decompose box [lo, hi] minus axis-aligned holes into a small set of boxes."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    cuts = [sorted({lo[k], hi[k], *(float(np.clip(h[i][k], lo[k], hi[k])) for h in holes for i in (0, 1))}) for k in range(3)]
    n = [len(c) - 1 for c in cuts]
    solid = np.ones(n, bool)
    for idx in np.ndindex(*n):
        c = [(cuts[k][idx[k]] + cuts[k][idx[k] + 1]) / 2 for k in range(3)]
        solid[idx] = not any(all(h[0][k] < c[k] < h[1][k] for k in range(3)) for h in holes)
    out = []
    for idx in np.ndindex(*n):
        if not solid[idx]:
            continue
        e = [i + 1 for i in idx]
        for k in (0, 1, 2):                         # greedy growth along each axis
            while e[k] < n[k]:
                sl = [slice(idx[j], e[j]) for j in range(3)]
                sl[k] = slice(e[k], e[k] + 1)
                if not solid[tuple(sl)].all():
                    break
                e[k] += 1
        solid[tuple(slice(idx[j], e[j]) for j in range(3))] = False
        a = np.array([cuts[k][idx[k]] for k in range(3)]); b = np.array([cuts[k][e[k]] for k in range(3)])
        if (b - a).min() > 1e-5:
            out.append((a, b))
    return out


def need(ok, msg):
    if not ok:
        raise SpecError(msg)


def add_box(body, a, b, rgba, **kw):
    a, b = np.array(a, float), np.array(b, float)
    return body.add_geom(type=G.mjGEOM_BOX, pos=(a + b) / 2, size=(b - a) / 2, rgba=rgba, **kw)


def compile_instrument(spec):
    """Return (MjSpec, meta). meta lists parts, controls and placement targets in the instrument frame."""
    W, D, H = map(float, spec["body"]["size"])
    need(.08 <= W <= .7 and .08 <= D <= .6 and .03 <= H <= .7,
         f"body.size {W, D, H} is outside the bench-top range w .08-.70, d .08-.60, h .03-.70")
    s = mujoco.MjSpec()
    s.modelname = "gen"
    s.compiler.degree = False
    root = s.worldbody.add_body(name="chassis")
    meta = dict(name=spec["name"], category=spec["category"], parts={}, controls={}, targets={}, size=[W, D, H])
    lo, hi = np.array([-W / 2, -D / 2, 0]), np.array([W / 2, D / 2, H])
    body_c = color(spec["body"]["color"])
    accent = color(spec["body"].get("accent", "charcoal"))
    holes, t = [], .012

    for i, p in enumerate(spec.get("parts", [])):
        name, kind = p["name"], p["type"]
        need(name not in meta["parts"], f"duplicate part name '{name}'")
        cx, w = float(p.get("x", 0)), float(p["width"])
        need(abs(cx) + w / 2 <= W / 2 - .008, f"part '{name}': |x|+width/2 must be <= body width/2 - 0.008 = {W/2-.008:.3f}")
        c = color(p["color"], .45 if p.get("window") else 1)
        th = float(np.clip(p.get("thickness", .015), .008, .05))
        cont = p.get("contents", "empty")
        if kind == "top_lid":
            dp, depth = float(p["depth"]), float(p["cavity_depth"])
            y0 = float(p.get("y", 0))
            need(abs(y0) + dp / 2 <= D / 2 - .008, f"part '{name}': |y|+depth/2 must be <= body depth/2 - 0.008 = {D/2-.008:.3f}")
            need(.02 <= depth <= H - .01, f"part '{name}': cavity_depth must be between 0.02 and body height - 0.01 = {H-.01:.3f}")
            a, b = np.array([cx - w / 2 + t, y0 - dp / 2 + t, H - depth]), np.array([cx + w / 2 - t, y0 + dp / 2 - t, H + .01])
            holes.append((a, b))
            lid = root.add_body(name=name, gravcomp=1, pos=[cx, y0 + dp / 2, H + .002])
            lid.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-1, 0, 0], range=[0, 1.5], limited=True,
                          damping=.6, frictionloss=.7, armature=.01)
            add_box(lid, [-w / 2, -dp, 0], [w / 2, 0, th], c, group=PANEL_GROUP, contype=2, conaffinity=2, density=300)
            add_box(lid, [-.05 if w > .12 else -w / 4, -dp - .018, 0], [.05 if w > .12 else w / 4, -dp, .012], accent,
                    group=PANEL_GROUP, contype=2, conaffinity=2, density=300)
            region, access = (a, b), "top"
            rng = 1.5
        elif kind == "front_door":
            h, z0 = float(p["height"]), float(p["z"])
            depth = float(p["cavity_depth"])
            need(z0 >= .008 and z0 + h <= H - .004, f"part '{name}': need z >= 0.008 and z+height <= body height - 0.004 = {H-.004:.3f}")
            need(.03 <= depth <= D - .01, f"part '{name}': cavity_depth must be between 0.03 and body depth - 0.01 = {D-.01:.3f}")
            a, b = np.array([cx - w / 2 + t, -D / 2 - .01, z0 + t]), np.array([cx + w / 2 - t, -D / 2 + depth, z0 + h - t])
            holes.append((a, b))
            side = p.get("hinge", "right")
            need(side in ("left", "right", "bottom"), f"part '{name}': hinge must be left, right or bottom")
            sg = 1 if side == "right" else -1
            if side == "bottom":
                door = root.add_body(name=name, gravcomp=1, pos=[cx, -D / 2 - .002, z0]); ax = [1, 0, 0]
                P = ([-w / 2, -th, 0], [w / 2, 0, h]); K = ([-w / 4, -th - .03, h - .035], [w / 4, -th - .018, h - .02])
            else:
                door = root.add_body(name=name, gravcomp=1, pos=[cx + sg * w / 2, -D / 2 - .002, z0]); ax = [0, 0, sg]
                P = (np.minimum([-sg * w, -th, 0], [0, 0, h]), np.maximum([-sg * w, -th, 0], [0, 0, h]))
                xh = -sg * (w - .03)
                K = ([xh - .007, -th - .03, h * .3], [xh + .007, -th - .018, h * .7])
            door.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax, range=[0, 1.75], limited=True,
                           damping=.6, frictionloss=.7, armature=.01)
            add_box(door, *P, c, group=PANEL_GROUP, contype=2, conaffinity=2, density=300)
            add_box(door, *K, accent, contype=0, conaffinity=0, density=300)
            region, access, rng = (a, b), "front", 1.75
        elif kind == "drawer":
            h, z0, depth = float(p["height"]), float(p["z"]), float(p["cavity_depth"])
            need(h >= .035, f"part '{name}': drawer height must be >= 0.035")
            need(z0 >= .008 and z0 + h <= H - .004, f"part '{name}': need z >= 0.008 and z+height <= body height - 0.004 = {H-.004:.3f}")
            need(.06 <= depth <= D - .01, f"part '{name}': cavity_depth must be between 0.06 and body depth - 0.01 = {D-.01:.3f}")
            holes.append((np.array([cx - w / 2 + .004, -D / 2 - .01, z0 + .004]), np.array([cx + w / 2 - .004, -D / 2 + depth, z0 + h - .002])))
            dr = root.add_body(name=name, pos=[cx, -D / 2, z0])
            trav = min(.8 * depth, .22)
            dr.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0], range=[0, trav], limited=True,
                         damping=4, frictionloss=1.5, armature=.01)
            kw = dict(contype=2, conaffinity=2, density=250, friction=[1.5, .02, .001])
            a, b = np.array([-w / 2 + .012, 0, .008]), np.array([w / 2 - .012, depth - .012, h - .004])
            add_box(dr, [-w / 2, -th, 0], [w / 2, 0, h], c, group=PANEL_GROUP, **kw)
            zc = h / 2
            add_box(dr, [-min(.05, w / 3), -th - .045, zc - .006], [min(.05, w / 3), -th - .03, zc + .006], accent, group=PANEL_GROUP, **kw)
            for sx in (-1, 1):
                x = sx * min(.05, w / 3)
                add_box(dr, [x - .004, -th - .032, zc - .004], [x + .004, -th, zc + .004], accent, **kw)
            for q in box_minus(a, b, [(a + [.005, .0, .005], b + [-.005, -.005, .01])]):
                add_box(dr, *q, c, **kw)
            region, access, rng = (a + [.005, 0, .005], b - [.005, .005, 0]), "drawer", trav
        else:
            raise SpecError(f"part '{name}': type must be top_lid, front_door or drawer")
        meta["parts"][name] = dict(type=kind, range=rng)
        host = root if access != "drawer" else dr
        add_contents(host, name, cont, region, access, meta, p)

    top = spec.get("top_surface", "none")
    if top != "none":
        need(not any(p["type"] == "top_lid" for p in spec.get("parts", [])), "top_surface needs a body without a top_lid part")
        r = min(W, D) * .36
        need(r >= .035, "top_surface needs a body at least 0.10 m wide and deep")
        cy = .06 if spec.get("controls") and H < .16 and D > .24 else 0
        if top == "tube_block":
            tube_block(root, "top", np.array([-r, cy - r, H]), np.array([r, cy + r, H + .05]), "top", meta, accent)
        else:
            cc = color({"hot_plate": "white", "weigh_pan": "steel", "shaker_platform": "charcoal", "flat": "grey"}.get(top, "grey"))
            root.add_geom(type=G.mjGEOM_CYLINDER if top != "shaker_platform" else G.mjGEOM_BOX, size=[r, r if top == "shaker_platform" else .004, .004],
                          pos=[0, cy, H + .004], rgba=cc, contype=2, conaffinity=2)
            meta["targets"]["top"] = dict(kind="surface", pos=[0, cy, H + .008], access="top", tol=r * .75, clear=9.)

    for q in box_minus(lo, hi, holes):
        add_box(root, *q, body_c, contype=1, conaffinity=1)

    for c in spec.get("controls", []):
        name, kind, x, z = c["name"], c["type"], float(c["x"]), float(c["z"])
        r = float(np.clip(c.get("radius", .012), .008, .03))
        need(abs(x) + r <= W / 2 and r <= z <= H - r, f"control '{name}' at x={x}, z={z} is off the front face (|x|<={W/2-r:.3f}, {r}<=z<={H-r:.3f})")
        for p in spec.get("parts", []):
            if p["type"] == "top_lid":
                continue
            inside = abs(x - float(p.get("x", 0))) < float(p["width"]) / 2 + r and float(p["z"]) - r < z < float(p["z"]) + float(p["height"]) + r
            need(not inside or kind == "screen_decor", f"control '{name}' overlaps part '{p['name']}'; move it to a free area of the front face")
        for o, om in meta["controls"].items():
            need(np.hypot(om["pos"][0] - x, om["pos"][2] - z) > r + om["r"] + .012, f"controls '{name}' and '{o}' are closer than 12 mm")
        rgba = color(c["color"])
        b = root.add_body(name=name, pos=[x, -D / 2, z])
        if kind == "button":
            b.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[0, .007], limited=True,
                        stiffness=250, damping=4, armature=.005)
            b.add_geom(type=G.mjGEOM_CYLINDER, size=[r, .006, 0], pos=[0, -.006, 0], quat=[.7071, .7071, 0, 0], rgba=rgba,
                       contype=2, conaffinity=2, mass=.01)
        elif kind == "knob":
            b.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0], range=[-2.6, 2.6], limited=True,
                        damping=.02, frictionloss=.02, armature=.001)
            b.add_geom(type=G.mjGEOM_CYLINDER, size=[r, .012, 0], pos=[0, -.014, 0], quat=[.7071, .7071, 0, 0], rgba=rgba,
                       contype=2, conaffinity=2, mass=.02, friction=[1.5, .02, .001], condim=4)
            b.add_geom(type=G.mjGEOM_BOX, size=[.0015, .001, r * .45], pos=[0, -.027, r * .5], rgba=[1, 1, 1, 1], contype=0, conaffinity=0, mass=0)
        else:
            raise SpecError(f"control '{name}': type must be button or knob")
        meta["controls"][name] = dict(type=kind, pos=[x, -D / 2, z], r=r)

    for k, d in enumerate(spec.get("decor", [])[:12]):          # visual only
        face = d.get("face", "front")
        need(face in ("front", "top", "left", "right"), f"decor[{k}].face must be front, top, left or right")
        u, v, a, b = (float(d[q]) for q in ("u", "v", "width", "height"))
        e = .0015
        pos, size = {"front": ([u, -D / 2 - e, v], [a / 2, e, b / 2]), "top": ([u, v, H + e], [a / 2, b / 2, e]),
                     "left": ([-W / 2 - e, u, v], [e, a / 2, b / 2]), "right": ([W / 2 + e, u, v], [e, a / 2, b / 2])}[face]
        root.add_geom(type=G.mjGEOM_BOX, pos=pos, size=size, rgba=color(d["color"]), contype=0, conaffinity=0, mass=0)
    need(meta["parts"] or meta["controls"] or meta["targets"], "the instrument has nothing to interact with; add a part, control or top_surface")
    return s, meta


def tube_block(host, name, a, b, access, meta, rgba, r=.0165, prefix="slot"):
    """Block with square holes for 50 ml tubes."""
    size = b - a
    pitch = 2 * r + .02
    nx, ny = max(1, min(4, int(size[0] // pitch))), max(1, min(3, int(size[1] // pitch)))
    need(size[0] >= 2 * r + .012 and size[1] >= 2 * r + .012, f"'{name}': the cavity is too small for a 50 ml tube block (needs 0.05 x 0.05 m inside)")
    c = (a + b) / 2
    top = min(b[2], a[2] + .055)
    holes, k = [], 0
    for i in range(nx):
        for j in range(ny):
            x, y = c[0] + (i - (nx - 1) / 2) * pitch, c[1] + (j - (ny - 1) / 2) * pitch
            holes.append((np.array([x - r, y - r, a[2] + .006]), np.array([x + r, y + r, top + .01])))
            meta["targets"][f"{name}/{prefix}{k}"] = dict(kind="hole", pos=[x, y, a[2] + .006], access=access, tol=.012, part=name, top=float(top), clear=float(min(pitch, .05)))
            k += 1
    for q in box_minus(a, [b[0], b[1], top], holes):
        add_box(host, *q, rgba, contype=1, conaffinity=1, density=300)


def add_contents(host, name, cont, region, access, meta, p):
    a, b = np.array(region[0]), np.array(region[1])
    if access == "top":
        b[2] = min(b[2], p["_H"]) if "_H" in p else b[2] - .01
    if cont == "empty":
        return
    if cont in ("rotor", "tube_block"):
        need(access in ("top", "drawer"), f"part '{name}': {cont} needs a top_lid or drawer")
        h = b[2] - a[2]
        if access == "top":                     # raise the block so that tubes can be gripped above the rim
            z = max(a[2], b[2] - .075)
            tube_block(host, name, np.array([a[0], a[1], z]), np.array([b[0], b[1], z + .055]), access, meta, color("charcoal" if cont == "rotor" else "steel"))
        else:
            tube_block(host, name, a, np.array([b[0], b[1], a[2] + min(.04, h)]), access, meta, color("steel"))
    elif cont in ("shelf", "nest"):
        z = a[2]
        if cont == "shelf" and access == "front" and b[2] - a[2] > .32:
            z = (a[2] + b[2]) / 2 - .06
            add_box(host, [a[0], a[1] + .02, z - .006], [b[0], b[1], z], color("steel", .9), contype=1, conaffinity=1)
        y = (a[1] + min(b[1], a[1] + .18)) / 2 if access == "front" else (a[1] + b[1]) / 2
        # drawers only expose the part of the tray that slides out of the body
        if access == "drawer":
            y = a[1] + min(.8 * float(p["cavity_depth"]), .22) / 2
        meta["targets"][f"{name}/floor"] = dict(kind="surface", pos=[float((a[0] + b[0]) / 2), float(y), float(z)], access=access, part=name,
                                              tol=float(min(b[0] - a[0], .16) * .35), clear=float(min(b[0] - a[0], 1)), height=float(b[2] - z))
    else:
        raise SpecError(f"part '{name}': contents must be empty, rotor, tube_block, shelf or nest")


# ---------------------------------------------------------------- labware
LABWARE = {
    "tube_50ml": dict(profile=[(.014, 0, .098, "white"), (.0155, .098, .115, "blue")], grasp_z=.085, grasp_r=.014, mass=.05, alpha=.55),
    "conical_flask": dict(profile=[(.036, 0, .03, "white"), (.029, .03, .055, "white"), (.02, .055, .075, "white"), (.013, .075, .12, "white")],
                          grasp_z=.10, grasp_r=.013, mass=.09, alpha=.5),
    "beaker": dict(profile=[(.031, 0, .085, "white")], grasp_z=.06, grasp_r=.031, mass=.08, alpha=.5),
    "reagent_bottle": dict(profile=[(.029, 0, .085, "ivory"), (.016, .085, .098, "ivory"), (.018, .098, .122, "blue")], grasp_z=.06, grasp_r=.029, mass=.12, alpha=1),
    "petri_dish": dict(profile=[(.030, 0, .016, "white"), (.032, .012, .018, "white")], grasp_z=.010, grasp_r=.032, mass=.03, alpha=.6),
    "sample_vial": dict(profile=[(.012, 0, .05, "white"), (.013, .05, .066, "red")], grasp_z=.048, grasp_r=.013, mass=.03, alpha=.7),
}


def add_labware(s, name, kind, pos, tint=None):
    L = LABWARE[kind]
    b = s.worldbody.add_body(name=name, pos=list(pos))
    b.add_freejoint(name=name)
    for i, (r, z0, z1, c) in enumerate(L["profile"]):
        rgba = color(tint if tint and i == len(L["profile"]) - 1 else c, L["alpha"])
        b.add_geom(type=G.mjGEOM_CYLINDER, size=[r, (z1 - z0) / 2, 0], pos=[0, 0, (z0 + z1) / 2], rgba=rgba, contype=3, conaffinity=3,
                   mass=L["mass"] / len(L["profile"]), friction=[1.2, .02, .001], condim=4)
    return b


def add_rack(s, name, pos, rgba, n=(2, 2), r=.0165):
    """Bench rack for 50 ml tubes; returns world positions of the hole bottoms."""
    b = s.worldbody.add_body(name=name, pos=list(pos))
    p = 2 * r + .022
    e = np.array([n[0] * p / 2 + .004, n[1] * p / 2 + .004])
    holes, out = [], []
    for i in range(n[0]):
        for j in range(n[1]):
            x, y = (i - (n[0] - 1) / 2) * p, (j - (n[1] - 1) / 2) * p
            holes.append(([x - r, y - r, .006], [x + r, y + r, 1]))
            out.append(np.array(pos) + [x, y, .006])
    for q in box_minus([-e[0], -e[1], 0], [e[0], e[1], .055], [(np.array(a), np.array(c)) for a, c in holes]):
        add_box(b, *q, rgba, contype=1, conaffinity=1)
    return out
