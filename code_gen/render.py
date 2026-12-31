"""Pictures for the review cards."""
import os
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from envs.lab.build import reset_robot
from envs.utils.sim import GEN_PANEL_GROUP

W, H = 1200, 675


def font(n):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",):
        if os.path.exists(f):
            return ImageFont.truetype(f, n)
    return ImageFont.load_default()


class Shot:
    def __init__(self, s, info):
        self.info = info; self.m = s.compile(); self.d = mujoco.MjData(self.m); reset_robot(self.m, self.d)
        self.m.vis.global_.fovy = 60; self.r = mujoco.Renderer(self.m, H, W, max_geom=40000)

    def camera(self, view):
        X, Y, Z = self.info["room"]; c = mujoco.MjvCamera()
        if view == "top":
            c.lookat[:], c.distance, c.azimuth, c.elevation = (X / 2, Y / 2, .4), .92 * max(X / 1.6, Y) + 1.6, 90, -68
        elif isinstance(view, str):
            a = np.radians(float(view)); u = np.array([np.cos(a), np.sin(a)])
            e = np.r_[np.array([X, Y]) / 2 - np.array([.44 * X, .42 * Y]) * u, 1.75]; t = np.r_[np.array([X, Y]) / 2 + .2 * np.array([X, Y]) * u, 1.]; v = t - e
            c.lookat[:], c.distance, c.azimuth, c.elevation = t, np.linalg.norm(v), np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / np.linalg.norm(v)))
        else:                                                              # (point, yaw of its module)
            p, yaw = view; c.lookat[:], c.distance, c.azimuth, c.elevation = p, 1.45, np.degrees(yaw) + 108, -24
        return c

    def grab(self, view, marks=(), path=()):
        """marks: [(world point, text, colour)]"""
        o = mujoco.MjvOption(); o.geomgroup[4] = view != "top"
        self.r.update_scene(self.d, self.camera(view), o); im = Image.fromarray(self.r.render()); g = ImageDraw.Draw(im)
        q = lambda p: self.pixel(p)
        P = [q(p) for p in path]
        for a, b in zip(P, P[1:]):
            if a and b:
                g.line([a, b], fill=(30, 60, 90), width=3)
        used = []
        for p, t, col in marks:
            a = q(p)
            if not a or not (0 <= a[0] < W and 0 <= a[1] < H):
                continue
            x, y = a; k = 0
            while any(np.hypot(x - u, y - v) < 34 for u, v in used) and k < 12:
                k += 1; x = a[0] + 36 * ((k + 1) // 2) * (1 if k % 2 else -1)
            used.append((x, y)); r = 17
            if k:
                g.line([a, (x, y)], fill=col, width=2)
            g.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(255, 255, 255), width=2); g.text((x, y), t, fill=(255, 255, 255), font=font(18), anchor="mm")
        return im

    def pixel(self, p):
        a, b = self.r.scene.camera[0], self.r.scene.camera[1]; pos = (np.array(a.pos) + b.pos) / 2; f, u = np.array(a.forward), np.array(a.up); rt = np.cross(f, u); v = np.asarray(p) - pos; z = v @ f
        if z < .05:
            return None
        k = H / 2 / np.tan(np.radians(self.m.vis.global_.fovy) / 2) / z
        return W / 2 + (v @ rt) * k, H / 2 - (v @ u) * k

    def save(self, out, name, view, caption, marks=(), path=()):
        self.grab(view, marks, path).save(os.path.join(out, name), quality=88)
        return dict(file=name, caption=caption)


def asset_shots(spec, meta, out):
    from .assets import build
    s = mujoco.MjSpec(); s.compiler.degree = False
    v = s.visual; v.headlight.ambient, v.headlight.diffuse, v.headlight.specular = [.5] * 3, [.35] * 3, [.1] * 3; getattr(v, "global_").offwidth, getattr(v, "global_").offheight = W, H; v.quality.shadowsize = 4096
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.95, .96, .97], rgb2=[.84, .87, .89], width=64, height=384)
    w = s.worldbody; w.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[.35, .5, -1], diffuse=[.5] * 3, castshadow=True)
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.2, .6, .02], pos=[0, .1, -.02], rgba=[.62, .66, .66, 1])
    s.attach(build(spec)[0], prefix="a/", frame=w.add_frame())
    m = s.compile(); d = mujoco.MjData(m); r = mujoco.Renderer(m, H, W); o = mujoco.MjvOption(); o.geomgroup[GEN_PANEL_GROUP] = 1
    S = np.array(meta["size"]); media = []

    def shot(name, az, el, k, cap):
        mujoco.mj_forward(m, d); c = mujoco.MjvCamera(); c.lookat[:], c.distance, c.azimuth, c.elevation = (0, 0, S[2] * .5), k * np.linalg.norm(S) + .12, az, el
        r.update_scene(d, c, o); Image.fromarray(r.render()).save(os.path.join(out, name), quality=90); media.append(dict(file=name, caption=cap))
    shot("front.jpg", 62, -22, 1.5, f"{S[0]*100:.0f} × {S[1]*100:.0f} × {S[2]*100:.0f} 厘米（宽 × 深 × 高）")
    if meta["parts"]:
        for p, x in meta["parts"].items():
            d.joint("a/" + p).qpos[0] = .8 * x["range"]
        shot("open.jpg", 62, -32, 2.2, "门、盖、抽屉打开")
    shot("side.jpg", 118, -20, 1.5, "另一侧")
    r.close()
    return media


PICK, PLACE, ACT = (184, 110, 10), (22, 96, 160), (120, 60, 140)


def task_shots(x, info, out):
    """Lab with loose objects in place and every step numbered where it happens."""
    from envs.lab.objects import add_object
    from .checks import make_lab
    t = x["task"]
    s, info = make_lab(x, extra=lambda s, mats, info, rng: [add_object(s, mats, o["id"], o["kind"], [0, 0, -5 - i], 0, rng) for i, o in enumerate(t["objects"])])
    S = Shot(s, info); m, d = S.m, S.d; site = lambda n: d.site_xpos[m.site(n).id].copy()
    for o in t["objects"]:
        i = m.site(o["at"]).id; a = m.joint(o["id"]).qposadr[0]; d.qpos[a:a + 3] = d.site_xpos[i]; mujoco.mju_mat2Quat(d.qpos[a + 3:a + 7], d.site_xmat[i])
    mujoco.mj_forward(m, d)
    where = {o["id"]: o["at"] for o in t["objects"]}; marks, path = [], []
    for k, q in enumerate(t["skills"], 1):
        if q["op"] == "pick_place":
            if k == 1 or where[q["object"]] != t["skills"][k - 2].get("target"):
                marks.append((site(where[q["object"]]) + [0, 0, .08], str(k), PICK, where[q["object"]])); path.append(marks[-1][0])
            where[q["object"]] = q["target"]; marks.append((site(q["target"]) + [0, 0, .08], str(k), PLACE, q["target"]))
        elif "control" in q:
            marks.append((site(q["control"]), str(k), ACT, q["control"]))
        else:
            b = m.jnt_bodyid[m.joint(q["part"]).id]; g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b]
            marks.append((np.mean([d.geom_xpos[i] for i in g], 0) if g else d.xpos[b].copy(), str(k), ACT, q["part"]))
        path.append(marks[-1][0])
    media = [S.save(out, "top.jpg", "top", "路线。橙色：从这里拿；蓝色：放到这里；紫色：开关门盖或按键。数字是步骤", [a[:3] for a in marks], path)]
    from envs.robot.expert import OPEN_DOOR, OPEN_LID
    for q in t["skills"] + [dict(part=j) for j in t.get("start", {})]:              # open what is used, so that the inside can be seen
        for n in (q.get("part"), *[f"{r.rsplit('/', 1)[0]}/{info['targets'][r]['part']}" for r in (q.get("target"), *[o["at"] for o in t["objects"]]) if r and info["targets"][r].get("part")]):
            if n:
                j = m.joint(n); d.qpos[j.qposadr[0]] = OPEN_DOOR if abs(d.xaxis[j.id][2]) > .7 else OPEN_LID
    mujoco.mj_forward(m, d); done = set()
    for p, k, c, ref in marks:
        tag = ref.split("/")[0].split("_")[0]
        if tag in done or len(done) >= 5:
            continue
        done.add(tag); yaw = next(b["yaw"] for b in info["modules"] if b["tag"] == tag); mine = [a[:3] for a in marks if a[3].split("/")[0].split("_")[0] == tag]
        media.append(S.save(out, f"at_{tag}.jpg", (np.mean([a[0] for a in mine], 0), yaw), "步骤 " + "、".join(dict.fromkeys(a[1] for a in mine)) + "（门盖画成打开，便于看清）", mine))
    return media
