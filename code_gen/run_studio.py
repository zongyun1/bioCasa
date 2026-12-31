"""BioCASA Studio: agents propose labs, instruments and tasks; you review them at http://127.0.0.1:8091

python code_gen/run_studio.py [--port 8091] [--model NAME] [--max-calls 40] [--max-usd 2] [--propose labs=3,assets=3,tasks=5] [--stats] [--no-web]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--port", type=int, default=8091)
p.add_argument("--model", default=os.environ.get("LLM_MODEL", ""), help="default: $LLM_MODEL")
p.add_argument("--max-calls", type=int, default=40, help="hard limit on model calls until the next restart")
p.add_argument("--max-usd", type=float, default=2, help="no new model call once this much was spent since the start")
p.add_argument("--workers", type=int, default=2)
p.add_argument("--propose", default="", help="queue proposals at the start, e.g. labs=3,assets=3,tasks=5")
p.add_argument("--stats", action="store_true", help="print the numbers for the report and stop")
p.add_argument("--no-web", action="store_true", help="work through the queue, then stop")
a = p.parse_args()
os.environ.update(LLM_MODEL=a.model, STUDIO_MAX_CALLS=str(a.max_calls), STUDIO_MAX_USD=str(a.max_usd))
from code_gen import server, store, worker

if a.stats:
    print(json.dumps(store.summary(), indent=1)); sys.exit()
srv = None if a.no_web else server.serve(a.port)                              # fails here if the port is taken, before any work starts
LABS = ["A cell culture suite: two safety cabinets, incubators, microscope, cold storage", "A molecular biology lab around one long central island: PCR, gels, centrifugation", "A compact microbiology teaching lab with shaker, plates and media preparation",
        "A narrow sequencing prep room with two facing benches", "A shared core facility with many instruments"]
ASSETS = ["A vortex mixer sized like a real one, with a small flat top cup", "A gel documentation imager with a front door", "A dry bath with a tube block on top", "A magnetic stirrer with a white ceramic top", "A bench-top autoclave"]
q = {k: int(v) for k, v in (x.split("=") for x in a.propose.split(",") if x)}
for i in range(q.get("labs", 0)):
    store.add_job("propose_lab", brief=LABS[i % len(LABS)])
for i in range(q.get("assets", 0)):
    store.add_job("propose_asset", brief=ASSETS[i % len(ASSETS)])
n = q.get("tasks", 0)
for lab, k in (("island/maple_black", (n + 1) // 2), ("u_shape/blue_white", n // 2)):
    if k:
        store.add_job("propose_tasks", lab=lab, n=k)
worker.start(a.workers)
try:
    if srv:
        print(f"BioCASA Studio: http://127.0.0.1:{a.port}   limit {a.max_calls} calls, ${a.max_usd}   Ctrl-C stops it", flush=True); srv.serve_forever()
    while any(j["status"] in ("queued", "running") for j in store.jobs()):
        time.sleep(1)
except KeyboardInterrupt:
    pass
print(json.dumps(store.summary(), indent=1))
