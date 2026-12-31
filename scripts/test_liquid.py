"""Checks of the liquid model. python scripts/test_liquid.py"""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); warnings.filterwarnings("ignore")
import mujoco, numpy as np
from envs.liquid import LiquidSystem

XML = """<mujoco><option timestep="0.002"/><worldbody><geom type="plane" size="3 3 .1"/>
<body name="src" mocap="true" pos="0 0 .3"><geom type="cylinder" size=".031 .04" pos="0 0 .04" contype="0" conaffinity="0"/></body>
<body name="dst" pos="0 0 0"><geom type="cylinder" size=".034 .045" pos="0 0 .045"/></body>
<body name="tool" mocap="true" pos=".5 0 .3"><geom type="cylinder" size=".002 .05" pos="0 0 .05" contype="0" conaffinity="0"/></body>
<body name="free" pos=".3 .3 0"><freejoint/><geom type="cylinder" size=".031 .0425" pos="0 0 .0425" mass=".08"/></body></worldbody></mujoco>"""
FAIL = []


def check(name, ok, msg):
    print(("ok   " if ok else "FAIL ") + f"{name}: {msg}"); FAIL.append(name) if not ok else None


def world(fill, kind="beaker", dst="lab_beaker", dfill=0, **kw):
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    L = LiquidSystem(m, dict(src=dict(kind=kind, fill=dict(water=fill)), dst=dict(kind=dst, fill=dict(dye=dfill) if dfill else {}), free=dict(kind="beaker", fill=dict(water=50))),
                     dict(p1000=dict(body="tool", tip=(0, 0, 0), capacity=1.0), sero=dict(body="tool", tip=(0, 0, 0), capacity=10., rate=6.)), **kw)
    return m, d, L


def put(d, m, tilt, lip, L, name="src"):
    """Tilt about -y with the lip held at a world point."""
    s = L.vessels[name].shape; i = m.body(name).mocapid[0]; c, sn = np.cos(tilt), np.sin(tilt)
    R = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]]); d.mocap_pos[i] = np.array(lip) - R @ [s.rr, 0, s.zr]; d.mocap_quat[i] = [np.cos(tilt / 2), 0, np.sin(tilt / 2), 0]


def pour(fill, deg, T=6., lip=(0, 0, .16), ramp=1.2, **kw):
    m, d, L = world(fill, **kw); t0 = L.total(); err = 0
    for k in range(int((ramp + T) / .05)):
        put(d, m, np.radians(deg) * min(1, k * .05 / ramp), lip, L); mujoco.mj_step(m, d, 25); L.step(d); err = max(err, abs(L.total() - t0))
    return L, err


def pip(L, m, d, tool, pos, target, n=60):
    i = m.body("tool").mocapid[0]; d.mocap_pos[i] = pos; mujoco.mj_step(m, d, 25); L.set_plunger(tool, target)
    for _ in range(n):
        mujoco.mj_step(m, d, 25); L.step(d)


if __name__ == "__main__":
    t00 = time.time()
    m, d, L = world(200.); v = [L.volume("src")]
    for _ in range(400):
        mujoco.mj_step(m, d, 25); L.step(d)
    check("upright, no leak", L.volume("src") == v[0] and L.spilled == 0, f"200 mL in a 232 mL beaker for 20 s, lost {v[0]-L.volume('src'):.2e} mL")
    A = [0, 15, 30, 45, 60, 75, 90, 110]; R = [pour(150., a) for a in A]; out = [150 - r[0].volume("src") for r in R]
    check("pour monotone in tilt", all(b >= a - 1e-9 for a, b in zip(out, out[1:])) and out[0] == 0 and out[-1] > 149, " ".join(f"{a}deg:{o:.1f}" for a, o in zip(A, out)) + " mL")
    s = R[0][0].vessels["src"].shape
    R = [pour(150., a, T=60.) for a in A]                                             # the last millimetre over the lip drains slowly
    check("what stays after 60 s matches geometry", all(abs(r[0].volume("src") - min(150, s.brim(np.radians(a)))) < 2 for a, r in zip(A, R)), "extra left: " + " ".join("%d:%.2f" % (a, r[0].volume("src") - min(150, s.brim(np.radians(a)))) for a, r in zip(A, R)) + " mL")
    check("conservation", max(r[1] for r in R) < 1e-9, f"max drift {max(r[1] for r in R):.1e} mL over 8 pours")
    L, _ = pour(150., 90); check("hit: pour lands in target", L.spilled < .01 * 150, f"target {L.volume('dst'):.1f}, spilled {L.spilled:.2f}, in flight {L.in_flight:.2f} mL")
    L, e = pour(150., 90, lip=(.09, 0, .16)); check("miss: counted as spill", L.volume("dst") == 0 and L.spilled > 149 and e < 1e-9, f"target {L.volume('dst'):.1f}, spilled {L.spilled:.1f} mL, puddles {len(L.puddles)}")
    a = [pour(150., 70, T=2, slosh=s, seed=3)[0].obs() for s in (True, True)]; check("deterministic", np.array_equal(*a), "two runs identical")
    L, _ = pour(200., 60, T=0.); lo, _ = pour(200., 60, T=0., ramp=3.0); check("slow ramp pours no less than fast", lo.volume("dst") + lo.in_flight >= L.volume("dst"), f"{L.volume('dst'):.1f} vs {lo.volume('dst'):.1f} mL at the end of the ramp")
    m, d, L = world(690., kind="lab_bottle"); t = 0
    while L.volume("src") > 10 and t < 60:
        put(d, m, np.radians(min(170, t * 400)), (0, 0, .5), L); mujoco.mj_step(m, d, 25); L.step(d); t += .05
    check("bottle upside down drains by glugging", 3 < t < 20, f"690 mL through a 33 mm neck in {t:.1f} s")
    # pipette
    m, d, L = world(150., dfill=100.); z = L.surface(d, "src") - .01; t0 = L.total()
    pip(L, m, d, "p1000", (0, 0, .9), 1); pip(L, m, d, "p1000", (0, 0, z), 0); g = L.volume("p1000"); pip(L, m, d, "p1000", (0, 0, .13), 1)
    check("pipette 1 mL", abs(g - 1) < 1e-9 and abs(L.volume("dst") - 101) < 1e-6, f"drew {g:.4f}, target got {L.volume('dst')-100:.4f} mL, mix {({k: round(x, 2) for k, x in L.contents('dst').items()})}")
    pip(L, m, d, "p1000", (0, 0, .9), 1); pip(L, m, d, "p1000", (0, 0, L.surface(d, "src") + .005), 0); check("tip above surface draws air", L.volume("p1000") == 0, f"{L.volume('p1000'):.3f} mL")
    pip(L, m, d, "sero", (0, 0, .9), 1); pip(L, m, d, "sero", (0, 0, .3 + .01), 0); g = L.volume("sero"); pip(L, m, d, "sero", (.4, .4, .3), 1)
    check("10 mL serological, dispensed beside the vessel", abs(g - 10) < 1e-6 and abs(L.spilled - 10) < 1e-6 and abs(L.total() - t0) < 1e-9, f"drew {g:.3f}, spilled {L.spilled:.3f} mL")
    # shallow liquid: tip runs dry and takes air after liquid
    m, d, L = world(5.); pip(L, m, d, "sero", (0, 0, .9), 1); pip(L, m, d, "sero", (0, 0, .3 + .0030), 0); g = L.volume("sero")
    check("runs dry", 0 < g < 5, f"5 mL film, tip 1 mm off the floor: drew {g:.2f} mL then air")
    # weight and replay
    m, d, L = world(0.); 
    for _ in range(40):
        mujoco.mj_step(m, d, 25); L.step(d)
    f = np.zeros(6); F = 0
    for i in range(d.ncon):
        if m.body("free").id in m.geom_bodyid[d.contact[i].geom]:
            mujoco.mj_contactForce(m, d, i, f); F += f[0]
    check("liquid has weight", abs(F - (.08 + .05) * 9.81) < .02, f"beaker 80 g + 50 mL presses with {F/9.81*1e3:.1f} g")
    m, d, L = world(150.); S = None
    for k in range(60):
        put(d, m, min(1.2, k * .05), (0, 0, .16), L); mujoco.mj_step(m, d, 25)
        if k == 30:
            S = L.state(); q = (d.qpos.copy(), d.qvel.copy(), d.mocap_pos.copy(), d.mocap_quat.copy(), d.time)
        L.step(d)
    a = L.obs(); L.set_state(S)
    for k in range(30, 60):
        put(d, m, min(1.2, k * .05), (0, 0, .16), L); mujoco.mj_forward(m, d) if False else mujoco.mj_step(m, d, 25); L.step(d)
    check("state restore", np.allclose(a, L.obs(), atol=.5), f"max diff {np.abs(a-L.obs()).max():.3f} mL (physics not rewound, liquid only)")
    # shaking spills a full beaker, a gentle carry does not
    for amp, lab in ((.02, "gentle"), (.12, "violent")):
        m, d, L = world(205.); i = m.body("src").mocapid[0]
        b = m.body("free").id; L2 = LiquidSystem(m, dict(free=dict(kind="beaker", fill=dict(water=205.))))
        for k in range(100):
            d.qpos[:3] = [.3 + amp * np.sin(k * .05 * 9), .3, .2]; d.qpos[3:7] = [1, 0, 0, 0]; d.qvel[:] = 0; d.qvel[0] = amp * 9 * np.cos(k * .05 * 9); mujoco.mj_forward(m, d); L2.step(d)
        check(f"{lab} shaking", (L2.vessels['free'].poured == 0) == (amp < .05), f"amplitude {amp*100:.0f} cm at 1.4 Hz: lost {L2.vessels['free'].poured:.1f} of 205 mL (full 232)")
    # speed
    m, d, L = world(200.); n = 2000; t = time.time()
    for _ in range(n):
        L.step(d)
    idle = (time.time() - t) / n; m, d, L = world(230.); t = time.time(); n = 0
    for k in range(80):
        put(d, m, min(1.6, k * .04), (0, 0, .16), L); mujoco.mj_forward(m, d); t1 = time.time(); L.step(d); n += time.time() - t1
    check("speed", idle < .002 and n / 80 < .005, f"3 vessels idle {idle*1e6:.0f} us/step (x{.05/idle:.0f} realtime), pouring {n/80*1e6:.0f} us/step (x{.05/(n/80):.0f})")
    print(f"{'ALL PASSED' if not FAIL else 'FAILED: ' + ', '.join(FAIL)} in {time.time()-t00:.1f} s"); sys.exit(bool(FAIL))
