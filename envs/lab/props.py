"""Bench-top props modelled after what is on real benches. Each function draws at the kit's origin (front is -y)."""
import numpy as np

BOTTLE = [(.041, 0), (.043, .004), (.043, .105), (.038, .125), (.020, .142), (.018, .150)]
CAP = [(.022, .146), (.022, .172), (.020, .174)]
FLASK = [(.044, 0), (.046, .006), (.018, .092), (.0165, .118), (.020, .122)]
BEAKER = [(.034, 0), (.036, .004), (.036, .094), (.039, .098)]
WASH = [(.034, 0), (.036, .006), (.036, .115), (.028, .140), (.015, .150)]
CARBOY = [(.125, 0), (.13, .01), (.13, .27), (.10, .33), (.04, .37), (.04, .39)]
CYLINDER = [(.114, 0), (.115, .01), (.115, 1.22), (.09, 1.32), (.045, 1.38), (.045, 1.44)]
EXT = [(.074, 0), (.078, .01), (.078, .40), (.055, .46), (.022, .48), (.022, .52)]
LIQ = [(.86, .28, .30), (.93, .73, .30), (.85, .90, .93), (.55, .75, .90), (.95, .90, .72), (.90, .55, .65)]


def pick(k, *a):
    return a[k.r.integers(len(a))]


def scale(p, s):
    return [(r * s, z * s) for r, z in p]


def liquid(k):
    return k.m.flat(LIQ[k.r.integers(len(LIQ))], .85, .5)


def bottle(k, s=None, x=0., y=0., z=0.):
    s = s or pick(k, .8, 1., 1.2)
    f = pick(k, .35, .6, .8)
    k.lathe(f"liq{s}{f}", [(.038 * s, .004), (.0395 * s, .008), (.0395 * s, .105 * s * f)], (x, y, z), liquid(k))
    k.lathe(f"bottle{s}", scale(BOTTLE, s), (x, y, z), k.m.clear if k.r.random() < .8 else k.m.amber)
    k.lathe(f"cap{s}", scale(CAP, s), (x, y, z), pick(k, k.m.blue, k.m.blue, k.m.blue, k.m.orange, k.m.dark))
    k.face((x - .024 * s, x + .024 * s), (z + .04 * s, z + .085 * s), y - .0425 * s, k.m.tex("label", (.3, .5, .7), int(k.r.integers(3))), t=.002)


def bottles(k, n=4):
    for i in range(n):
        bottle(k, x=(i - (n - 1) / 2) * .108, y=k.r.uniform(-.02, .02))


def flask(k, x=0., y=0.):
    k.lathe("flaskliq", [(.040, .004), (.042, .008), (.034, .036)], (x, y, 0), liquid(k))
    k.lathe("flask", FLASK, (x, y, 0), k.m.clear)


def flasks(k):
    for i in range(3):
        flask(k, (i - 1) * .1, k.r.uniform(-.03, .03))


def beaker(k, x=0., y=0.):
    if k.r.random() < .7:
        k.lathe("beakerliq", [(.033, .004), (.0335, .045)], (x, y, 0), liquid(k))
    k.lathe("beaker", BEAKER, (x, y, 0), k.m.clear)


def beakers(k):
    beaker(k, -.055, 0); beaker(k, .05, -.04)


def wash_bottle(k):
    k.lathe("wash", WASH, (0, 0, 0), k.m.frost)
    c = pick(k, k.m.red, k.m.blue, k.m.white)
    k.cyl((0, 0, .158), .017, .022, c); k.rod((0, 0, .165), (0, 0, .195), .003, k.m.white); k.rod((0, 0, .195), (.055, 0, .178), .003, k.m.white)


def tube_rack(k, nx=8, ny=3, c=None):
    p, c = .026, c or pick(k, k.m.white, k.m.white, k.m.blue, k.m.green, k.m.orange)
    w, d = nx * p / 2 + .006, ny * p / 2 + .006
    for z in (.004, .034, .064):                 # lattice of rails
        for j in range(ny + 1):
            k.box((-w, w), ((j - ny / 2) * p - .0025, (j - ny / 2) * p + .0025), (z, z + .005), c)
        for i in range(nx + 1):
            k.box(((i - nx / 2) * p - .0025, (i - nx / 2) * p + .0025), (-d, d), (z, z + .005), c)
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.box((sx * w - .004, sx * w + .004), (sy * d - .004, sy * d + .004), (0, .069), c)
    cap = pick(k, k.m.blue, k.m.orange, k.m.red)
    for i in range(nx):
        for j in range(ny):
            if k.r.random() < .5:
                x, y = (i - (nx - 1) / 2) * p, (j - (ny - 1) / 2) * p
                k.lathe("t15", [(.002, .008), (.0082, .028), (.0082, .118)], (x, y, 0), k.m.frost); k.cyl((x, y, .124), .0095, .013, cap)


TUBE = .0165                                     # half width of a hole for a 50 ml tube


def tube_slots(k, nx, ny, z0, z1, mat, pitch=.056, pad=.028, c=(0, 0), first=0):
    """Block with holes for 50 ml tubes, each registered as a target."""
    H = [(c[0] + (i - (nx - 1) / 2) * pitch, c[1] + (j - (ny - 1) / 2) * pitch) for j in range(ny) for i in range(nx)]
    w, d = (nx - 1) * pitch / 2 + pad, (ny - 1) * pitch / 2 + pad
    k.block((c[0] - w, c[0] + w), (c[1] - d, c[1] + d), (z0, z1), [(x - TUBE, x + TUBE, y - TUBE, y + TUBE, z0 + .006) for x, y in H], mat)
    for n, (x, y) in enumerate(H):
        k.target(f"slot{first + n}", (x, y, z0 + .007), ["tube"], tol=.012)


def falcon_rack(k):
    tube_slots(k, 3, 2, 0, .055, pick(k, k.m.blue, k.m.orange, k.m.white))


def ice_box(k):
    """Rectangular ice pan: two tube holes on the left, flat ice on the right."""
    c = k.m.blue
    k.box((-.14, .14), (-.09, .09), (0, .012), c, solid=True)
    for x, y in (((-.14, -.132), (-.09, .09)), ((.132, .14), (-.09, .09)), ((-.132, .132), (-.09, -.082)), ((-.132, .132), (.082, .09))):
        k.box(x, y, (.012, .072), c, solid=True)
    ice = k.m.flat((.90, .95, .98), spec=.6)
    k.block((-.132, 0), (-.082, .082), (.012, .062), [(-.066 - TUBE, -.066 + TUBE, y - TUBE, y + TUBE, .018) for y in (-.033, .033)], ice)
    k.box((0, .132), (-.082, .082), (.012, .062), ice, solid=True)
    for i, y in enumerate((-.033, .033)):
        k.target(f"slot{i}", (-.066, y, .019), ["tube"], tol=.012)
    k.target("flat", (.066, 0, .063), ["strip", "bottle", "cryobox"], tol=.035)
    for i in range(26):
        x, y = k.r.uniform(-.125, .125), k.r.uniform(-.075, .075)
        if x > 0 and abs(x - .066) > .05 or abs(y) > .06:
            k.ball((x, y, .063), k.r.uniform(.005, .009), ice)


def heat_block(k):
    k.box((-.10, .10), (-.13, .11), (0, .055), k.m.white, solid=True); k.face((-.07, .02), (.015, .043), -.13, k.m.flat((.10, .12, .14))); k.face((-.06, .0), (.02, .038), -.134, k.m.flat((.95, .30, .15), em=.7), t=.002)
    k.cyl((.06, -.134, .029), .011, .012, k.m.accent, "y"); tube_slots(k, 2, 2, .055, .105, k.m.steel, c=(0, .02))


def workspace(k):
    """Absorbent bench pad: the free area where samples are put down."""
    k.box((-.15, .15), (-.13, .13), (0, .002), k.m.flat((.80, .89, .93), spec=.02), solid=True); k.box((-.14, .14), (-.12, .12), (.002, .0025), k.m.white)
    for i, (x, y) in enumerate(((-.08, -.04), (.08, -.04), (0, .06))):
        k.target(f"spot{i}", (x, y, .003), ["bottle", "beaker", "dish", "tflask", "strip", "cryobox"], tol=.045)


def imager(k):
    """Bench-top cell imager: open stage in front, screen behind."""
    w, d = k.m.flat((.93, .93, .92), spec=.4), k.m.dark
    k.box((-.15, .15), (-.19, .17), (0, .13), w, solid=True); k.box((-.15, .15), (.05, .17), (.13, .46), w, solid=True); k.box((-.05, .05), (-.10, .05), (.40, .46), w, solid=True); k.cyl((0, -.08, .385), .028, .03, d)
    k.box((-.10, .10), (-.17, .03), (.13, .136), d, solid=True); k.cyl((0, -.07, .1365), .022, .001, k.m.lamp); k.face((-.13, .13), (.24, .39), .05, k.m.tex("cells", seed=1, em=.55)); k.face((-.05, .05), (.05, .07), -.19, k.m.accent)
    k.target("stage", (0, -.08, .137), ["tflask", "dish"], access="front", tol=.03)


def micro_rack(k):
    c = pick(k, k.m.orange, k.m.yellow, k.m.green, k.m.blue)
    k.box((-.11, .11), (-.04, .04), (0, .03), c)
    for i in range(12):
        for j in range(4):
            if k.r.random() < .6:
                k.cyl(((i - 5.5) * .0175, (j - 1.5) * .018, .035), .0062, .012, pick(k, k.m.white, k.m.frost, k.m.red, k.m.blue))


def dish(k, x, y, z, c=None):
    k.cyl((x, y, z + .005), .040, .007, k.m.flat(c or pick(k, (.93, .82, .50), (.72, .16, .18), (.88, .90, .75)), .95, .4)); k.cyl((x, y, z + .008), .044, .015, k.m.clear)


def petri_stack(k):
    for i, x in enumerate((-.1, 0, .1)):
        n, c = int(k.r.integers(2, 7)), pick(k, (.93, .82, .50), (.72, .16, .18), (.88, .90, .75))
        for j in range(n):
            dish(k, x + k.r.uniform(-.003, .003), k.r.uniform(-.003, .003) + (i % 2) * .03, j * .0165, c)


def t_flasks(k):
    """Cell-culture flasks lying flat, red medium."""
    for i, (x, y) in enumerate([(-.075, 0), (.045, .02)]):
        for j in range(int(k.r.integers(1, 4))):
            z = j * .032
            k.box((x - .042, x + .042), (y - .05, y + .055), (z + .002, z + .010), k.m.flat((.86, .22, .30), .9)); k.box((x - .044, x + .044), (y - .052, y + .057), (z, z + .030), k.m.clear)
            k.cyl((x, y - .066, z + .017), .012, .026, k.m.frost, "y"); k.cyl((x, y - .088, z + .017), .016, .018, pick(k, k.m.blue, k.m.red), "y")


def pipette(k, x, y, z, c, a=0.):
    """Micropipette hanging from a stand, tip down; a tilts it."""
    s = np.array([np.sin(a), 0, -np.cos(a)]); P = lambda t: np.array([x, y, z]) + s * t
    k.rod(P(-.035), P(-.012), .004, k.m.white); k.rod(P(-.045), P(-.035), .0085, c)
    k.rod(P(0), P(.095), .0135, k.m.flat((.88, .89, .90))); k.rod(P(.10), P(.17), .0075, k.m.flat((.80, .81, .83))); k.rod(P(.17), P(.215), .0035, k.m.white)
    k.box((x - .016, x + .016), (y - .032, y - .010), (z - .012, z + .004), k.m.flat((.88, .89, .90)))


def pipette_stand(k):
    k.cyl((0, 0, .008), .085, .016, k.m.dark); k.cyl((0, 0, .15), .011, .28, k.m.steel); k.cyl((0, 0, .285), .082, .010, k.m.dark)
    C = [k.m.yellow, k.m.blue, k.m.red, k.m.green, k.m.orange, k.m.white]
    for i in range(6):
        t = np.pi / 3 * i + .25
        pipette(k, .092 * np.cos(t), .092 * np.sin(t), .285, C[i])


def tip_box(k, x=0., y=0., z=0.):
    c = pick(k, k.m.yellow, k.m.blue, k.m.green, k.m.red)
    k.box((x - .06, x + .06), (y - .042, y + .042), (z, z + .042), k.m.white); k.box((x - .061, x + .061), (y - .043, y + .043), (z + .042, z + .066), k.m.flat((.85, .9, .95), .4)); k.box((x - .055, x + .055), (y - .037, y + .037), (z + .040, z + .046), c)


def tip_boxes(k):
    tip_box(k, -.065); tip_box(k, .065); tip_box(k, -.06, 0, .066)


def microscope(k):
    w, d = k.m.flat((.92, .92, .90), spec=.4), k.m.dark
    k.box((-.10, .10), (-.17, .15), (0, .045), w); k.box((-.045, .045), (.06, .15), (.045, .34), w)
    k.box((-.05, .05), (-.12, .15), (.33, .40), w); k.box((-.10, .10), (-.13, .05), (.165, .180), d)       # head, stage
    k.cyl((0, -.045, .10), .032, .06, d); k.ball((0, -.045, .048), (.028, .028, .012), k.m.lamp)
    k.cyl((0, -.045, .318), .042, .025, d)
    for t in (0, 2.1, 4.2):
        k.rod((.02 * np.cos(t), -.045 + .02 * np.sin(t), .31), (.028 * np.cos(t), -.045 + .028 * np.sin(t), .235), .012, k.m.steel)
    for x in (-.032, .032):
        k.rod((x, -.10, .40), (x, -.20, .47), .019, w); k.rod((x, -.20, .47), (x, -.235, .495), .016, d)
    k.box((-.055, .055), (-.12, -.02), (.385, .43), w); k.cyl((0, .02, .46), .028, .12, d)
    for x in (-.06, .06):
        k.cyl((x, .10, .12), .030, .03, d, "x")
    k.face((-.025, .025), (.015, .032), -.171, k.m.accent)


def stereo_scope(k):
    w, d = k.m.flat((.90, .90, .88), spec=.4), k.m.dark
    k.box((-.12, .12), (-.14, .14), (0, .035), w); k.cyl((0, -.03, .037), .048, .006, k.m.lamp); k.cyl((0, .11, .19), .015, .34, k.m.steel)
    k.box((-.035, .035), (-.06, .13), (.24, .30), d); k.cyl((0, -.03, .22), .04, .10, w); k.box((-.06, .06), (-.09, .02), (.27, .34), w)
    for x in (-.034, .034):
        k.rod((x, -.07, .33), (x, -.16, .40), .018, d)


def monitor(k, tex="screen"):
    k.box((-.11, .11), (-.08, .08), (0, .012), k.m.dark); k.box((-.02, .02), (.0, .03), (.01, .22), k.m.dark)
    k.box((-.275, .275), (-.012, .015), (.12, .45), k.m.dark); k.face((-.262, .262), (.135, .437), -.012, k.m.tex(tex, seed=1, em=.55))
    k.box((-.22, .22), (-.30, -.17), (0, .018), k.m.dark); k.box((-.21, .21), (-.29, -.18), (.018, .022), k.m.grey); k.ball((.28, -.23, .012), (.03, .05, .018), k.m.dark)


def monitor_cells(k):
    monitor(k, "cells")


def vortex(k):
    k.box((-.06, .06), (-.08, .08), (0, .11), k.m.flat((.20, .32, .52))); k.cyl((0, 0, .125), .030, .03, k.m.dark); k.cyl((0, 0, .143), .026, .008, k.m.rubber)
    k.cyl((0, -.082, .05), .014, .012, k.m.white, "y")


def balance(k):
    """Top-loading balance."""
    k.box((-.10, .10), (-.15, .14), (0, .06), k.m.white, solid=True); k.face((-.06, .06), (.014, .046), -.15, k.m.flat((.55, .75, .68), em=.3)); k.cyl((0, .03, .063), .02, .006, k.m.dark, solid=True); k.cyl((0, .03, .070), .07, .008, k.m.steel, solid=True)
    k.target("pan", (0, .03, .075), ["beaker", "bottle", "dish"], tol=.04)


def gel_tank(k):
    k.box((-.07, .07), (-.11, .11), (0, .055), k.m.flat((.72, .82, .90), .4)); k.box((-.055, .055), (-.05, .05), (.01, .038), k.m.flat((.35, .45, .80), .7))
    k.box((.12, .27), (-.09, .09), (0, .075), k.m.dark); k.face((.14, .21), (.025, .06), -.09, k.m.flat((.2, .85, .5), em=.7))
    k.rod((.07, -.03, .05), (.13, -.03, .055), .003, k.m.red); k.rod((.07, .03, .05), (.13, .03, .055), .003, k.m.rubber)


def burner(k):
    k.cyl((0, 0, .008), .042, .016, k.m.steel); k.cyl((0, 0, .08), .0075, .14, k.m.steel); k.rod((0, .02, .03), (.12, .10, .008), .006, k.m.orange)


def ice_bucket(k):
    k.lathe("ice", [(.09, 0), (.115, .02), (.125, .17)], (0, 0, 0), k.m.blue); k.ball((0, 0, .165), (.112, .112, .03), k.m.white)
    for i in range(5):
        k.cyl((.06 * np.cos(i * 1.3), .06 * np.sin(i * 1.3), .20), .007, .022, pick(k, k.m.red, k.m.yellow, k.m.white))


def tissue_box(k):
    c = pick(k, (.20, .60, .45), (.25, .50, .75))
    k.box((-.11, .11), (-.06, .06), (0, .085), k.m.flat(c)); k.box((-.04, .04), (-.015, .015), (.085, .089), k.m.white); k.ball((0, 0, .10), (.035, .012, .03), k.m.white)
    k.face((-.08, .03), (.02, .065), -.06, k.m.white)


def glove_box(k):
    k.box((-.12, .12), (-.045, .045), (0, .13), k.m.flat(pick(k, (.35, .45, .75), (.55, .40, .70), (.90, .90, .92)))); k.ball((0, -.043, .07), (.055, .008, .028), k.m.flat((.30, .40, .80)))
    k.face((-.1, -.05), (.09, .115), -.045, k.m.white)


def sharps(k):
    k.lathe("sharps", [(.06, 0), (.075, .17)], (0, 0, 0), k.m.yellow); k.cyl((0, 0, .182), .078, .025, k.m.red); k.face((-.035, .035), (.06, .12), -.066, k.m.tex("notice"))


def pen_cup(k):
    k.cyl((0, 0, .05), .038, .10, k.m.white)
    for i in range(6):
        t = i * 1.05; k.rod((.012 * np.cos(t), .012 * np.sin(t), .03), (.036 * np.cos(t), .036 * np.sin(t), .155), .0045, pick(k, k.m.red, k.m.dark, k.m.blue, k.m.green, k.m.yellow))


def notebook(k):
    k.box((-.105, .105), (-.14, .14), (0, .018), pick(k, k.m.dark, k.m.blue, k.m.red)); k.box((-.10, .107), (-.135, .135), (.003, .015), k.m.white)


def carton(k, w=.3, d=.26, h=.2):
    k.box((-w / 2, w / 2), (-d / 2, d / 2), (0, h), k.m.cardboard); k.face((-w * .3, w * .1), (h * .35, h * .7), -d / 2, k.m.tex("label", (.8, .3, .2)), t=.002); k.box((-.025, .025), (-d / 2 - .001, d / 2 + .001), (h * .75, h + .001), k.m.flat((.86, .76, .58)))


def styro(k):
    k.box((-.15, .15), (-.12, .12), (0, .17), k.m.white); k.box((-.155, .155), (-.125, .125), (.17, .20), k.m.flat((.97, .97, .96)))


def drawer_box(k):
    c = pick(k, k.m.blue, k.m.green, k.m.grey)
    k.box((-.13, .13), (-.09, .09), (0, .15), c); k.face((-.05, .05), (.05, .10), -.09, k.m.tex("label"), t=.002)


# item -> (draw, width, depth)
PROPS = dict(bottles=(bottles, .46, .12), bottle=(bottle, .12, .12), flasks=(flasks, .32, .16), beakers=(beakers, .22, .16), wash_bottle=(wash_bottle, .11, .1),
             tube_rack=(tube_rack, .24, .1), falcon_rack=(falcon_rack, .18, .13), micro_rack=(micro_rack, .23, .09), petri_stack=(petri_stack, .31, .13), t_flasks=(t_flasks, .23, .22),
             pipette_stand=(pipette_stand, .25, .25), tip_boxes=(tip_boxes, .26, .1), microscope=(microscope, .3, .4), stereo_scope=(stereo_scope, .28, .3), monitor=(monitor, .6, .34),
             monitor_cells=(monitor_cells, .6, .34), vortex=(vortex, .14, .18), balance=(balance, .22, .31), ice_box=(ice_box, .29, .19), heat_block=(heat_block, .21, .26), workspace=(workspace, .31, .27), imager=(imager, .31, .38), gel_tank=(gel_tank, .36, .24), burner=(burner, .18, .16), ice_bucket=(ice_bucket, .27, .27),
             tissue_box=(tissue_box, .23, .13), glove_box=(glove_box, .25, .1), sharps=(sharps, .17, .17), pen_cup=(pen_cup, .1, .1), notebook=(notebook, .22, .3), carton=(carton, .32, .27),
             styro=(styro, .32, .26), drawer_box=(drawer_box, .27, .19))
LIVE = ("falcon_rack", "ice_box", "heat_block", "workspace", "imager", "balance")          # carry their own colliders and targets
