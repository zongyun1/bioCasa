"""Adapter to the task engine: make_env(task, layout, style, seed).rollout(record) and .explain().

status: success | failed (the task or its places are at fault: goes to the repair loop) | unchecked (the engine itself broke: a person is told, no repair is spent)
"""
import os, subprocess, sys, time, traceback


def run(x, out, seed=None):
    import mujoco
    import numpy as np
    seed = x.get("seed", 0) if seed is None else seed; t0 = time.time()
    try:
        from envs import make_env
        from envs.robot.planner import PlanError
    except Exception as e:
        return dict(status="unchecked", ok=None, error=f"task engine not available: {type(e).__name__}: {e}", media=[])
    try:
        w = make_env(x["task"], x["layout"], x["style"], seed)
        v = make_env(x["task"], x["layout"], x["style"], seed, visual=True)               # looks only; the trial itself runs on the light model
        v.m.vis.global_.fovy = 58; r = mujoco.Renderer(v.m, 540, 960, max_geom=40000); c = mujoco.MjvCamera(); o = mujoco.MjvOption(); f = os.path.join(out, "rollout.mp4")
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x540", "-r", "20", "-i", "-", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", f], stdin=subprocess.PIPE)
        base = w.m.body("base").id; X, Y, Z = w.info["room"]; st = dict(az=None, look=None, n=0)

        def record(w, a):                                                     # follow the robot over its shoulder, 2x speed
            st["n"] += 1
            if st["n"] % 2:
                return
            R = w.d.xmat[base].reshape(3, 3); yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0])) - 32; look = w.d.xpos[base] + [0, 0, 1.1] + .45 * R[:, 0]
            st["az"] = yaw if st["az"] is None else st["az"] + np.clip((yaw - st["az"] + 180) % 360 - 180, -4, 4); st["look"] = look if st["look"] is None else st["look"] + .15 * (look - st["look"])
            a_, e_ = np.radians(st["az"]), np.radians(-24); u = -np.array([np.cos(e_) * np.cos(a_), np.cos(e_) * np.sin(a_), np.sin(e_)]); dist = 2.1
            for k, hi in enumerate((X - .1, Y - .1)):
                if abs(u[k]) > 1e-6:
                    dist = min(dist, max(.4, ((hi if u[k] > 0 else .1) - st["look"][k]) / u[k]))
            c.lookat[:], c.distance, c.azimuth, c.elevation = st["look"], dist, st["az"], -24; o.geomgroup[4] = 1
            v.d.qpos[:] = w.d.qpos; mujoco.mj_kinematics(v.m, v.d); mujoco.mj_camlight(v.m, v.d); r.update_scene(v.d, c, o); ff.stdin.write(r.render().tobytes())
        ok = bool(w.rollout(record)); ff.stdin.close(); ff.wait(); r.close()
        done = int(getattr(w, "stage", 0)); n = len(x["task"]["skills"])
        return dict(status="success" if ok else "failed", ok=ok, error=None if ok else w.explain(), steps_done=done, steps=n, sim_seconds=round(w.t * .05, 1), retries=int(getattr(w, "retries", 0)), seconds=round(time.time() - t0, 1),
                    media=[dict(file="rollout.mp4", caption=f"机器人试做，2 倍速。完成 {done}/{n} 步")] if os.path.exists(f) and os.path.getsize(f) > 1000 else [])
    except PlanError as e:
        return dict(status="failed", ok=False, error=str(e), media=[])
    except Exception as e:
        traceback.print_exc(file=sys.stderr); tb = traceback.extract_tb(e.__traceback__)[-1]
        return dict(status="unchecked", ok=None, error=f"task engine error, not the task's fault: {type(e).__name__}: {e} ({os.path.basename(tb.filename)}:{tb.lineno})", media=[])
