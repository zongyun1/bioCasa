"""Whole-lab floor plans x styles. Both are plain JSON, so an agent can write or edit them too.

lab = {"name", "room": [X, Y, Z], "runs": [run...], "walls": [decor...]}
run  = {"wall": "north|south|east|west", "start": metres from the run's left end (seen facing the wall), "modules": [...]}
     | {"at": [x, y], "yaw": degrees, "modules": [...]}      free-standing (islands: two runs back to back)
module = {"type": bench|knee_bench|sink|biosafety_cabinet|equipment|rack|gas|coats|bins|door|gap, "width": m, ...}
decor  = {"wall", "start", "type": window|wall_art, "width"}
"""
M = lambda t, w, **k: dict(type=t, width=w, **k)
B = lambda w, items, above="shelf", **k: dict(type="bench", width=w, items=items, above=above, **k)
EQ = lambda dev, w, **k: dict(type="equipment", width=w, device=dev, **k)

# --- zones, each one a place where a real workflow step happens
CULTURE = [M("biosafety_cabinet", 1.35, items=["falcon_rack", "workspace", "bottles"]), EQ("thermo-heracell-vios-160i", .75, stack=2)]
SCOPE = [M("knee_bench", 1.3, items=["microscope", "imager"], above="none")]
SPIN = [EQ("eppendorf-5810r-centrifuge", .82, lift=.60), B(.88, ["eppendorf-5415r-microcentrifuge", "falcon_rack"], "none")]
PCR = [B(1.9, ["biorad-cfx96-touch", "pipette_stand", "micro_rack", "tip_boxes", "ice_box"], "none")]
QPCR = [M("knee_bench", 1.6, items=["thermo-quantstudio-5", "monitor", "pen_cup"], above="none")]
GEL = [B(1.5, ["gel_tank", "vortex", "qinstruments-bioshake-3000t", "heat_block"], "shelf")]
MEDIA = [B(1.6, ["balance", "ika-heidolph-hotplate", "workspace", "bottles"], "cabinet")]
SINK = [M("sink", 1.0)]
MICRO = [B(1.7, ["workspace", "petri_stack", "tube_rack", "flasks", "pen_cup"], "none")]
SHAKE = [EQ("infors-multitron-pro", 1.15, stack=2, lift=.35)]
COLD = [EQ("ult-80c-freezer", 1.2), EQ("fms-explosion-proof-cold-storage", .85)]
FRIDGE = [EQ("fms-explosion-proof-cold-storage", .85)]
RACK, BINS, GAS, DOOR = [M("rack", 1.2)], [M("bins", .8)], [M("gas", .62)], [M("door", 1.5)]
# compact versions for the smaller labs, where one bench serves several steps
SCOPE_S = [M("knee_bench", 1.0, items=["microscope", "imager"], above="none")]
SCOPE_SPIN = [M("knee_bench", 1.1, items=["imager", "workspace", "falcon_rack"], above="none"), *SPIN[:1]]
PCR_HEAT = [B(1.9, ["biorad-cfx96-touch", "pipette_stand", "ice_box", "heat_block", "qinstruments-bioshake-3000t"], "none")]
MICRO_HEAT = [B(1.7, ["workspace", "petri_stack", "heat_block", "qinstruments-bioshake-3000t", "tube_rack"], "none")]
QPCR_CELLS = [M("knee_bench", 1.6, items=["imager", "monitor", "thermo-quantstudio-5"], above="none")]
GAP = lambda w: [M("gap", w)]
R = lambda wall, start, *z: dict(wall=wall, start=start, modules=sum(z, []))
D = lambda wall, start, t, w, **k: dict(wall=wall, start=start, type=t, width=w, **k)


def island(x, y, yaw, front, back):
    """Two benches back to back; (x, y) is the left end of the spine seen from the front side."""
    import math
    L = sum(m["width"] for m in front); a = math.radians(yaw)
    return [dict(at=[x, y], yaw=yaw, modules=front), dict(at=[x + L * math.cos(a), y + L * math.sin(a)], yaw=yaw + 180, modules=back)]


LAYOUTS = {
    "one_wall": dict(room=[8.7, 3.6, 2.8], runs=[R("north", .1, CULTURE, SCOPE_SPIN, PCR_HEAT, MEDIA, SINK, GAP(.05)), R("south", .3, DOOR, BINS, RACK, COLD[::-1]), R("west", 1.4, [M("coats", 1.0)])],
                     walls=[D("south", 6.2, "wall_art", 2.0, board=True), D("east", 1.0, "window", 1.8)]),
    "galley": dict(room=[8.0, 3.9, 2.8], runs=[R("north", .1, SPIN, PCR, GEL, MEDIA, SINK), R("south", .1, SCOPE, CULTURE, SHAKE, COLD, BINS), R("west", 1.0, DOOR)],
                   walls=[D("east", .9, "window", 2.1)]),
    "l_shape": dict(room=[8.9, 6.2, 2.8], runs=[R("north", .1, MICRO_HEAT, MEDIA, SINK, CULTURE, SCOPE_S), R("east", 1.3, PCR, SPIN), R("south", .95, COLD, RACK, DOOR, BINS), R("west", 1.2, [M("coats", 1.0)])],
                    walls=[D("west", 2.6, "wall_art", 1.9, board=True)]),
    "u_shape": dict(room=[7.9, 6.6, 2.8], runs=[R("west", .9, GEL, MEDIA, SINK), R("north", 1.1, CULTURE, QPCR_CELLS, SPIN), R("east", 1.4, PCR, MICRO), R("south", .95, COLD, RACK, DOOR, BINS)],
                    walls=[D("north", 3.25, "window", 1.5), D("south", 5.9, "wall_art", 1.8, board=True)]),
    "island": dict(room=[8.4, 6.6, 2.9], runs=[R("north", .1, CULTURE, SCOPE, SPIN, SINK, MEDIA), R("south", .3, COLD, SHAKE, RACK, DOOR, BINS), *island(2.3, 3.35, 0, PCR + MICRO, GEL + QPCR + GAP(.5)), R("west", 2.4, [M("coats", 1.0)])],
                   walls=[D("east", 1.4, "window", 3.6)]),
    "peninsula": dict(room=[8.0, 6.8, 2.9], runs=[R("north", .1, MEDIA, SINK, MICRO, SPIN, CULTURE[1:]), R("east", 1.2, CULTURE[:1], SCOPE, QPCR), *island(.02, 3.3, 0, PCR + GEL, B(1.7, ["petri_stack", "tube_rack", "vortex", "flasks"]) and [B(1.7, ["petri_stack", "tube_rack", "vortex", "flasks"]), B(1.7, ["pipette_stand", "tissue_box", "bottles", "notebook"])]),
                                                     R("south", .95, COLD, SHAKE, DOOR, BINS, RACK)],
                      walls=[D("east", 2.7, "window", 2.6)]),
    "open_plan": dict(room=[11.0, 7.0, 3.0], runs=[R("north", .1, CULTURE, CULTURE, SCOPE, SCOPE, MEDIA, SINK), R("south", .3, COLD, COLD, SHAKE, RACK, DOOR, BINS, GAS), *island(2.6, 1.95 + .85, 0, PCR + MICRO, SPIN + GEL + GAP(.4)), *island(6.9, 1.95 + .85, 0, QPCR + GEL, [B(1.55, ["petri_stack", "vortex", "tube_rack"]), B(1.55, ["pipette_stand", "tip_boxes", "bottles"])]), R("west", 2.6, [M("coats", 1.2)])],
                      walls=[D("east", 1.0, "window", 5.0), D("north", 9.0, "wall_art", 1.9)]),
}

maple = dict(wood=(.80, .62, .42))
STYLES = {
    "maple_black": dict(cabinet=maple, panel2=maple, top=(.10, .10, .11), frame=(.62, .64, .66), accent=(.16, .30, .55), wall=(.93, .92, .88), floor=(.60, .62, .65)),
    "blue_white": dict(cabinet=(.36, .48, .68), panel2=(.90, .91, .92), top=(.88, .89, .89), frame=(.85, .86, .87), accent=(.72, .20, .22), wall=(.95, .95, .94), floor=(.50, .57, .56)),
    "white_modern": dict(cabinet=(.93, .94, .94), panel2=(.86, .88, .90), top=(.30, .32, .34), frame=(.80, .82, .84), accent=(.05, .50, .52), wall=(.96, .96, .96), floor=(.74, .75, .75)),
    "grey_steel": dict(cabinet=(.66, .69, .72), panel2=(.55, .60, .65), top=(.70, .72, .74), frame=(.35, .37, .40), accent=(.88, .47, .12), wall=(.90, .92, .93), floor=(.44, .47, .50)),
    "sage_oak": dict(cabinet=(.56, .66, .58), panel2=dict(wood=(.72, .56, .38)), top=(.16, .17, .18), frame=(.90, .90, .87), accent=(.80, .55, .18), wall=(.95, .94, .90), floor=(.70, .66, .60)),
    "walnut_white": dict(cabinet=dict(wood=(.50, .34, .23)), panel2=dict(wood=(.50, .34, .23)), top=(.90, .90, .88), frame=(.25, .26, .28), accent=(.24, .45, .32), wall=(.94, .93, .91), floor=(.58, .56, .54)),
}
