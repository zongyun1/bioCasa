"""Kept assets become bench items that a lab spec can name (gen_<slug>). Registered at run time, nothing on disk is edited."""
import re
import mujoco
import numpy as np
from envs.lab.instrument_compiler import compile_instrument

FITS = {"tube_block": ["tube"], "shaker_platform": ["flask", "beaker"], "hot_plate": ["beaker", "bottle", "flask"], "weigh_pan": ["beaker", "bottle", "dish"], "flat": ["beaker", "bottle", "dish", "cryobox"]}


def item_name(spec):
    return "gen_" + re.sub(r"[^a-z0-9]+", "-", spec["name"].lower()).strip("-")[:32]


def build(spec):
    """compile_instrument, with overlapping decor layered (later ones on top) so that the faces do not flicker."""
    s, meta = compile_instrument(spec); k = 0
    for g in s.geoms:
        z = np.array(g.size); i = int(np.argmin(z))
        if g.contype == 0 and g.type == mujoco.mjtGeom.mjGEOM_BOX and abs(z[i] - .0015) < 1e-9:
            p = np.array(g.pos); p[i] += .0006 * k * (-1 if i == 1 else np.sign(p[i])); g.pos = p; k += 1
    return s, meta


def register(spec):
    from envs.lab import fixtures, props
    name = item_name(spec); _, meta = compile_instrument(spec); w, d, _ = meta["size"]

    def draw(k):
        inst, me = build(spec); tag = getattr(k, "tag", None) or name
        for n, t in me["targets"].items():
            if n.startswith("top"):
                k.target(n.replace("/", "_"), tuple(t["pos"]), FITS[spec["top_surface"]], tol=float(min(t["tol"], .04)))
        k.s.attach(inst, prefix=f"{tag}_a/", frame=k.b.add_frame())
    props.PROPS[name] = (draw, w + .02, d + .08)
    if name not in fixtures.LIVE:
        fixtures.LIVE = fixtures.LIVE + (name,)
    return name


def register_kept():
    from .store import kept
    out = []
    for c in kept("asset"):
        try:
            out.append((register(c["versions"][-1]["data"]["spec"]), c))
        except Exception:                                                    # a broken asset must not take the labs down
            pass
    return out
