"""Machine checks and renders. python -m code_gen.checks lab|asset|task|rollout IN.json OUTDIR | places IN.json | catalog [lab]

Prints progress to stderr and one JSON verdict as the last line of stdout: {"ok", "error", "status", "media", ...}
"""
import json, os, re, sys, warnings
os.environ.setdefault("MUJOCO_GL", "egl"); warnings.filterwarnings("ignore")
import numpy as np


class CheckError(ValueError):
    """Something the proposing agent can fix. The text goes back to it."""


# ------------------------------------------------------------------ labs
TALL = ("biosafety_cabinet", "equipment", "rack", "coats", "door", "sink")


def lab_rules(lab):
    """Rules that build_lab does not know about."""
    if not isinstance(lab.get("room"), list) or len(lab["room"]) != 3:
        raise CheckError("room must be [X, Y, Z]")
    X, Y, Z = lab["room"]
    if not (4 <= X <= 14 and 3 <= Y <= 10 and 2.6 <= Z <= 3.4):
        raise CheckError(f"room {lab['room']} is outside X 4-14, Y 3-10, Z 2.6-3.4")
    spans, doors, E = {}, 0, []
    for r in lab.get("runs", []):
        x = r.get("start", 0)
        for m in r.get("modules", []):
            if "width" not in m or "type" not in m:
                raise CheckError(f"a module lacks type or width: {json.dumps(m)}")
            doors += m["type"] == "door"
            if "wall" in r and m["type"] != "gap":
                spans.setdefault(r["wall"], []).append((x, x + m["width"], m))
            x += m["width"]
    if not 1 <= doors <= 2:
        E.append(f"the lab has {doors} doors; it needs one or two")
    for d in lab.get("walls", []):
        L = X if d["wall"] in ("north", "south") else Y; a, b = d["start"], d["start"] + d["width"]
        if b > L:
            E.append(f"{d['type']} on the {d['wall']} wall ends at {b:.2f} m but the wall is {L:.2f} m long")
        for p, q, m in spans.get(d["wall"], []):
            if min(b, q) - max(a, p) > .03 and (m["type"] in TALL or m.get("above", "none") != "none"):
                E.append(f"{d['type']} on the {d['wall']} wall ({a:.2f}-{b:.2f} m) is hidden behind the {m['type']} at {p:.2f}-{q:.2f} m; free places on that wall must be used")
    if E:
        raise CheckError("; ".join(E))


def make_lab(x, **kw):
    from envs.lab.build import build_lab
    from envs.lab.fixtures import LabError
    from envs.lab.layouts import LAYOUTS, STYLES
    from .assets import register_kept
    register_kept()
    if x["style"] not in STYLES:
        raise CheckError(f"style must be one of {list(STYLES)}")
    if isinstance(x["layout"], dict):
        lab_rules(x["layout"])
    try:
        return build_lab(x["layout"], x["style"], x.get("seed", 0), **kw)
    except LabError as e:
        raise CheckError(str(e))
    except (KeyError, TypeError) as e:
        raise CheckError(f"malformed lab spec: {type(e).__name__} {e}")


def check_lab(x, out):
    from .render import Shot
    s, info = make_lab(x)
    X, Y, _ = info["room"]
    for b in info["modules"]:                                               # keep the doorway free
        if b["type"] == "door":
            d = np.array([np.sin(b["yaw"]), -np.cos(b["yaw"])]); c = np.array(b["front"]) + d * .55
            for o in info["modules"]:
                if o is not b and (np.maximum(o["lo"] - c, c - o["hi"]).max() < .40):
                    raise CheckError(f"the {o['type']} {o['items']} stands in front of the door; keep 1 m free there")
    T = info["targets"]; mods = {n.split("/")[0].split("_")[0] for n in T}
    if len(mods) < 4:
        raise CheckError(f"only {len(mods)} modules have a place a task can use ({sorted(T)[:6]}); add live items such as workspace, falcon_rack, ice_box, heat_block, a sink, bins or usable instruments")
    m = Shot(s, info)
    media = [m.save(out, "room1.jpg", "35", "室内，从西南角看"), m.save(out, "room2.jpg", "215", "室内，从东北角看"), m.save(out, "top.jpg", "top", "俯视")]
    return dict(media=media, stations=len(info["stations"]), modules=len(info["modules"]), places=len(T), bodies=int(m.m.nbody))


# ------------------------------------------------------------------ assets
def check_asset(x, out):
    from envs.lab.instrument_compiler import SpecError, compile_instrument
    from .render import asset_shots
    sp = x["spec"]
    try:
        s, meta = compile_instrument(sp)
    except SpecError as e:
        raise CheckError(str(e))
    except (KeyError, TypeError, ValueError) as e:
        raise CheckError(f"malformed spec: {type(e).__name__} {e}")
    W, D, H = meta["size"]; dec = sp.get("decor", [])
    if len(dec) < 3:
        raise CheckError("a bare box: add at least 3 decor elements (display, stripe, label, vents, base band)")
    for i, d in enumerate(dec):
        lu, lv0, lv1 = {"front": (W / 2, 0, H), "top": (W / 2, -D / 2, D / 2)}.get(d.get("face", "front"), (D / 2, 0, H))
        if abs(d["u"]) + d["width"] / 2 > lu + .002 or d["v"] - d["height"] / 2 < lv0 - .002 or d["v"] + d["height"] / 2 > lv1 + .002:
            raise CheckError(f"decor[{i}] sticks out of the {d.get('face', 'front')} face (|u|+width/2 <= {lu:.3f}, v from {lv0:.3f} to {lv1:.3f})")
    return dict(media=asset_shots(sp, meta, out), size=meta["size"], parts=list(meta["parts"]), controls=list(meta["controls"]), usable=[n for n, t in meta["targets"].items() if n.startswith("top")])


# ------------------------------------------------------------------ tasks
def lab_places(info):
    """What a task writer needs to know about a lab, as text and as a dict."""
    mod = {b["tag"]: b for b in info["modules"]}; T = info["targets"]; dev = lambda n: n.rsplit("/", 1)[0]
    parts = {o["joint"]: o for o in info["objects"] if o.get("joint") and not o["joint"].endswith(("/sash", "knob_joint"))}
    L = []
    for tag, b in mod.items():
        mine = [n for n in T if n.split("/")[0].split("_")[0] == tag]
        pj = [j for j in parts if j.split("/")[0].split("_")[0] == tag]
        if not mine:
            continue
        p = (b["lo"] + b["hi"]) / 2; L.append(f"\n{tag}: {b['type']} at x={p[0]:.1f} y={p[1]:.1f}")
        for n in mine:
            t = T[n]
            if t.get("kind") in ("button", "knob"):
                L.append(f"  {'BUTTON' if t['kind'] == 'button' else 'KNOB'} {n}")
            else:
                L.append(f"  PLACE {n}  fits {', '.join(t['fits'])}" + (f"  inside PART {dev(n)}/{t['part']}" if t.get("part") else "") + ("  (bin: things stay there)" if t.get("kind") == "drop" else ""))
        used = {f"{dev(n)}/{T[n]['part']}" for n in mine if T[n].get("part")}
        L += [f"  PART {j}" for j in pj if j in used]
    return "\n".join(L), parts


def check_static(t, info):
    from envs.lab.objects import KINDS
    T = info["targets"]; _, parts = lab_places(info); E = []; dev = lambda n: n.rsplit("/", 1)[0]; mod = lambda n: n.split("/")[0].split("_")[0]
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]{3,40}", t.get("name", "")):
        E.append("name must be CamelCase letters and digits")
    sk, start = t.get("skills", []), t.get("start", {})
    for j, v in start.items():
        if j not in parts:
            E.append(f"start: no part '{j}' in this lab")
        elif not (v == "ajar" or isinstance(v, (int, float)) and 0 <= v <= 1):
            E.append(f"start of '{j}' must be 'ajar' or a number 0..1")
    where, ids = {}, set()
    for o in t.get("objects", []):
        if o["id"] in ids or not re.fullmatch(r"[a-z][a-z0-9_]{1,20}", o["id"]) or o["id"] in ("base", "hand", "world"):
            E.append(f"object id '{o['id']}' is a duplicate or not a short lower-case word")
        ids.add(o["id"])
        if o["kind"] not in KINDS:
            E.append(f"object '{o['id']}': kind '{o['kind']}' is not one of {list(KINDS)}"); continue
        p = T.get(o["at"])
        if p is None:
            E.append(f"object '{o['id']}': no place '{o['at']}' in this lab")
        elif o["kind"] not in p["fits"]:
            E.append(f"object '{o['id']}': a {o['kind']} does not fit at '{o['at']}' (fits {', '.join(p['fits']) or 'nothing'})")
        elif p.get("kind") == "drop":
            E.append(f"object '{o['id']}' cannot start in a bin")
        elif o["at"] in where.values():
            E.append(f"two objects start at '{o['at']}'")
        where[o["id"]] = o["at"]
    state = {j: ("open" if start.get(j) != "ajar" and float(start.get(j, 0)) >= .9 else "ajar" if start.get(j) == "ajar" else "closed") for j in parts}
    binned, seen, used = set(), [], set()

    def inside(ref, k, what):
        q = T[ref].get("part")
        if q and state[f"{dev(ref)}/{q}"] != "open":
            E.append(f"step {k}: {what} '{ref}' is inside '{dev(ref)}/{q}', which is {state[f'{dev(ref)}/{q}']} at that moment; open it first or start it at 1.0")
    for k, s in enumerate(sk, 1):
        op = s.get("op")
        if seen and seen[-1] == s:
            E.append(f"step {k} repeats step {k - 1}")
        seen.append(s)
        if op == "pick_place":
            o, g = s.get("object"), s.get("target")
            if o not in where or g not in T:
                E.append(f"step {k}: unknown object '{o}' or place '{g}'"); continue
            kind = next(x["kind"] for x in t["objects"] if x["id"] == o)
            if kind not in T[g]["fits"]:
                E.append(f"step {k}: a {kind} does not fit at '{g}' (fits {', '.join(T[g]['fits']) or 'nothing'})"); continue
            if o in binned:
                E.append(f"step {k}: '{o}' is already in the bin")
            if where[o] in T:
                inside(where[o], k, "the object is at")
                used.add(mod(where[o]))
            inside(g, k, "target")
            if g in where.values() and T[g].get("kind") != "drop":
                E.append(f"step {k}: '{g}' is taken" + (" by the object itself" if where[o] == g else ""))
            if T[g].get("kind") == "drop":
                binned.add(o)
            where[o] = g; used.add(mod(g))
        elif op in ("open", "close"):
            p = s.get("part")
            if p not in parts:
                E.append(f"step {k}: no part '{p}'; parts: {list(parts)}"); continue
            if op == "open" and state[p] == "open":
                E.append(f"step {k}: '{p}' is already open")
            if op == "open" and state[p] == "closed" and not any(q.get("part") == p and q["op"] == "close" for q in sk[:k - 1]):
                E.append(f"step {k}: '{p}' must start 'ajar' so that the robot can open it")
            if op == "open" and any(q.get("part") == p and q["op"] == "close" for q in sk[:k - 1]):
                E.append(f"step {k}: '{p}' was shut before and can not be opened again (no edge to hook)")
            if op == "close" and state[p] != "open":
                E.append(f"step {k}: '{p}' is not open")
            state[p] = "open" if op == "open" else "closed"; used.add(mod(p))
        elif op in ("press", "turn"):
            c = s.get("control")
            if T.get(c, {}).get("kind") != dict(press="button", turn="knob")[op]:
                E.append(f"step {k}: '{c}' is not a {dict(press='button', turn='knob')[op]}"); continue
            for j in parts:
                if dev(j) == dev(c) and state[j] != "closed" and op == "press":
                    E.append(f"step {k}: close '{j}' before pressing '{c}'")
            used.add(mod(c))
        else:
            E.append(f"step {k}: op '{op}' is not pick_place, open, close, press or turn")
    if not 3 <= len(sk) <= 8:
        E.append(f"{len(sk)} steps; a task has 3 to 8")
    if len(used) < 2:
        E.append("the task uses only one module; it must take the robot to at least two")
    idle = ids - {s.get("object") for s in sk}
    if idle:
        E.append(f"objects {sorted(idle)} are never used")
    if E:
        raise CheckError("; ".join(E[:8]))
    return dict(modules=len(used), steps=len(sk))


def check_task(x, out):
    from .render import task_shots
    s, info = make_lab(x); r = check_static(x["task"], info)
    return dict(media=task_shots(x, info, out), **r)


def check_rollout(x, out):
    from .rollout import run
    make_lab(x)                                                              # registers kept assets, raises if the lab is gone
    return run(x, out)


# ------------------------------------------------------------------ catalog
def catalog(what="lab"):
    from envs.lab.fixtures import BBOX, BENCHTOP_DEVICES
    from envs.lab.layouts import STYLES
    from envs.lab.props import LIVE, PROPS
    from .assets import register_kept
    gen = {n for n, _ in register_kept()}
    USABLE = ("eppendorf-5810r-centrifuge", "biorad-cfx96-touch", "fms-explosion-proof-cold-storage", "thermo-heracell-vios-160i", "ult-80c-freezer", "ika-heidolph-hotplate", "qinstruments-bioshake-3000t")
    sz = lambda n: np.subtract(BBOX[n][1], BBOX[n][0])
    L = ["Props for `items` (width x depth, m):"] + ["  " + ", ".join(f"{n} {v[1]:.2f}x{v[2]:.2f}" + (" [live]" if n in LIVE or n in gen else "") + (" [kept studio asset]" if n in gen else "") for n, v in PROPS.items())]
    L += ["Instruments for `items` (width x depth x height, m):"] + [f"  {n} {sz(n)[0]:.2f}x{sz(n)[1]:.2f}x{sz(n)[2]:.2f}" + (" [usable]" if n in USABLE else "") for n in BENCHTOP_DEVICES]
    L += ["Floor-standing, for `equipment` modules:"] + [f"  {n} {sz(n)[0]:.2f}x{sz(n)[1]:.2f}x{sz(n)[2]:.2f}" + (" [usable]" if n in USABLE else "") for n in BBOX if n not in BENCHTOP_DEVICES or n.startswith("infors")]
    return "\n".join(L + ["Styles: " + ", ".join(STYLES)])


def main():
    a = sys.argv[1:]
    if a[0] == "catalog":
        return print(catalog())
    with open(a[1]) as f:
        x = json.load(f)
    if a[0] == "places":
        return print(lab_places(make_lab(x)[1])[0])
    os.makedirs(a[2], exist_ok=True)
    try:
        r = {"ok": True, "error": None, **{"lab": check_lab, "asset": check_asset, "task": check_task, "rollout": check_rollout}[a[0]](x, a[2])}
    except CheckError as e:
        r = dict(ok=False, error=str(e), media=[])
    print(json.dumps(r, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
