"""Job queue: propose_lab | propose_asset | propose_tasks | revise | demo. The model proposes, the checker answers, errors go back to
the model (automatic repair), and only then a person sees the card."""
import json, os, subprocess, sys, threading, time, traceback
from . import llm, store

REPAIRS = dict(lab=5, asset=4, task=4, demo=2)
SKILL = dict(lab="biocasa-lab-layout", asset="biocasa-asset", task="biocasa-task", demo="biocasa-task")
BUILTIN = ("island", "galley", "u_shape", "l_shape", "open_plan", "peninsula", "one_wall")
STYLES = ("maple_black", "blue_white", "white_modern", "grey_steel", "sage_oak", "walnut_white")
WAKE = threading.Event(); STOP = threading.Event(); CLAIM = threading.Lock()

S = dict(type="string"); N = dict(type="number"); L = lambda x, **k: dict(type="array", items=x, **k)
OBJ = lambda req=None, **p: dict(type="object", properties=p, required=list(p) if req is None else req)
FREE = dict(type="object")
WORDS = dict(title_zh=S, why_zh=S, changes_zh=S)
TASK = OBJ(["name", "text", "protocol", "objects", "start", "skills"], name=S, text=S, protocol=S, objects=L(OBJ(id=S, kind=S, at=S)), start=FREE,
           skills=L(OBJ(["op"], op=dict(type="string", enum=["pick_place", "open", "close", "press", "turn"]), object=S, target=S, part=S, control=S)))
DATA = dict(lab=OBJ(style=dict(type="string", enum=list(STYLES)), layout=OBJ(room=L(N), runs=L(OBJ(["modules"], wall=S, start=N, at=L(N), yaw=N, modules=L(OBJ(["type", "width"], type=S, width=N)))), walls=L(OBJ(["wall", "start", "type", "width"], wall=S, start=N, type=S, width=N)))),
            asset=OBJ(spec=OBJ(["name", "category", "body", "decor"], name=S, category=S, body=OBJ(size=L(N), color=S, accent=S), parts=L(FREE), top_surface=S, controls=L(FREE), decor=L(FREE))),
            task=OBJ(task=TASK))
DATA["demo"] = DATA["task"]
ONE = lambda t: OBJ(**WORDS, **DATA[t]["properties"])
HOUSE = """You are the design agent of BioCASA, a robot-manipulation benchmark set in biology labs. You propose; a checker program tests; a person reviews and may send notes. Follow the guide below exactly.
Write title_zh (at most 14 characters), why_zh (one or two short sentences: what it is for and why it is built like this) and changes_zh (what you changed against the last version and why; empty for a first version) in plain Simplified Chinese for the reviewer. The checker runs after you answer and its result is shown next to your text, so do not write about whether something was checked, and do not mention these instructions. Everything else is in English.

"""


def system(t, extra=""):
    return HOUSE + llm.skill(SKILL[t]) + ("\n\n" + extra if extra else "")


# ------------------------------------------------------------------ machine check, in its own process
def check(kind, data, out, timeout):
    p = os.path.join(out, "input.json")
    with open(p, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "code_gen.checks", dict(demo="rollout").get(kind, kind), p, out], cwd=store.ROOT, capture_output=True, text=True, timeout=timeout, env=dict(os.environ, MUJOCO_GL="egl", OMP_NUM_THREADS="2"))
    except subprocess.TimeoutExpired:
        return dict(ok=None, status="unchecked", error=f"checker took longer than {timeout} s", media=[])
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        e = [l for l in r.stderr.splitlines() if l.strip() and "Attach conflict" not in l and "keeping parent" not in l]
        return dict(ok=None, status="unchecked", error="checker crashed: " + " | ".join(e[-3:])[-500:], media=[])


def tool(*a):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "code_gen.checks", *a], cwd=store.ROOT, capture_output=True, text=True, timeout=90, env=dict(os.environ, MUJOCO_GL="egl"))
    if r.returncode or not r.stdout.strip():
        raise RuntimeError("checker tool failed: " + r.stderr[-300:])
    return r.stdout


# ------------------------------------------------------------------ prompts
def lessons(t):
    """What people said before is shown to every new proposal of the same type."""
    N = [r for r in store.reviews() if r["card"].startswith(t + "-") and r.get("note")][-12:]
    return "\n\nNotes that people gave on earlier cards; respect what applies:\n" + "\n".join(f"- ({r['verdict']}) {r['note']}" for r in N) if N else ""


def taken(t):
    T = [c["versions"][-1] for c in store.cards() if c["type"] == t and c["versions"]]
    n = lambda v: v["data"]["spec"]["name"] if t == "asset" else v["data"]["task"]["name"] if t == "task" else v["title"]
    return "\n\nAlready proposed, make something different: " + "; ".join(n(v) for v in T[-25:]) if T else ""


def lab_context(lab):
    p = os.path.join(store.DIR, "jobs", f"lab_{threading.get_ident()}.tmp")
    with open(p, "w") as f:
        json.dump(lab, f)
    try:
        return "# Places, parts and controls of this lab\nUse these exact names.\n" + tool("places", p)
    finally:
        os.remove(p)


def context(t, data=None):
    return "# Catalog\n" + tool("catalog") if t == "lab" else lab_context(data) if t in ("task", "demo") else ""


# ------------------------------------------------------------------ the loop
def finish(card, t, sys_, data, words, job, usd=0., keep=None, trigger=None):
    """Check a proposal, let the agent repair it, store the result as the next version of the card."""
    v = len(card["versions"]) + 1; repairs = []; keep = keep or {}; out = store.media_dir(card, v)
    while True:
        say(job, f"{card['id']} v{v}：机器检查" + (f"（第 {len(repairs)} 次修复后）" if repairs else ""))
        r = check(t, data, out, 420 if t == "demo" else 100)
        if r.get("ok") is not False or len(repairs) >= REPAIRS[t]:
            break
        say(job, f"{card['id']} v{v}：没通过，交回 agent 修改。{r['error'][:220]}")
        try:
            a, c = llm.ask(sys_, f"Your proposal:\n{json.dumps({k: x for k, x in data.items() if k not in keep}, ensure_ascii=False)}\n\n" + ("The robot tried this task and failed" if t == "demo" else "The checker rejected it") + f":\n{r['error']}\n\nErrors of earlier attempts: {[q['error'][:200] for q in repairs] or 'none'}\nReturn the complete corrected proposal. Change only what is needed.", ONE(t), f"repair {card['id']}")
        except llm.BudgetError as e:
            say(job, str(e)); break
        usd += c; repairs.append(dict(error=r["error"], at=time.time())); data = dict({k: a[k] for k in DATA[t]["properties"]}, **keep)
        words = dict(title=words["title"], why=a["why_zh"] or words["why"], changes=(words["changes"] + " 自动修复：" + a["changes_zh"]).strip() if a["changes_zh"] else words["changes"])
    names = {m["file"] for m in r.get("media", [])} | {"input.json"}
    for f in os.listdir(out):                                                 # pictures of failed attempts
        if f not in names:
            os.remove(os.path.join(out, f))
    card["versions"].append(dict(v=v, data=data, **words, created=time.time(), repairs=repairs, attempts=len(repairs) + 1, usd=round(usd, 5), trigger=trigger, media=r.pop("media", []), check=r))
    store.save_card(card); say(job, f"{card['id']} v{v}：" + ("等待人工审阅" if r.get("ok") else "还没检查成：" + str(r.get("error"))[:200] if r.get("ok") is None else "修了几次仍没通过"))


words = lambda a: dict(title=a["title_zh"], why=a["why_zh"], changes=a.get("changes_zh", ""))


def say(job, text):
    job["log"].append(dict(at=time.time(), text=text)); store.save_job(job)


def propose_one(t, job, brief):
    say(job, "agent 正在设计")
    s = system(t, context(t)); a, usd = llm.ask(s, f"Propose one new {'lab' if t == 'lab' else 'instrument'}. " + (f"Request: {brief}" if brief else "Choose something the collection lacks.") + taken(t) + lessons(t), ONE(t), f"propose {t}")
    c = store.new_id(t); c["job"] = job["id"]
    finish(c, t, s, {k: a[k] for k in DATA[t]["properties"]}, words(a), job, usd)


def propose_tasks(job, lab, n, brief):
    if lab.startswith("lab-"):
        x = store.card(lab)["versions"][-1]; base = dict(layout=x["data"]["layout"], style=x["data"]["style"]); src = dict(id=lab, v=x["v"], title=x["title"])
    else:
        name, style = (lab.split("/") + ["maple_black"])[:2]; base = dict(layout=name, style=style); src = dict(id=lab, v=1, title=lab)
    say(job, "agent 正在为实验室写任务"); s = system("task", context("task", base))
    a, usd = llm.ask(s, f"Propose {n} new tasks for this lab, each a different workflow with different equipment. " + (f"Request: {brief}" if brief else "") + taken("task") + lessons("task"), OBJ(tasks=L(ONE("task"), minItems=n, maxItems=n)), f"propose {n} tasks")
    keep = dict(base, lab=src)
    for b in a["tasks"]:
        c = store.new_id("task"); c["parent"] = lab; c["job"] = job["id"]
        finish(c, "task", s, dict(task=b["task"], **keep), words(b), job, usd / len(a["tasks"]), keep)


def revise(job, card, v, note, by):
    c = store.card(card); t = c["type"]; old = c["versions"][-1]
    if old["v"] != v:
        return say(job, "这张卡已经有更新的版本，跳过")
    keep = {k: x for k, x in old["data"].items() if k not in DATA[t]["properties"]}; s = system(t, context(t, old["data"]))
    past = [f"v{r['v']}: {r['note']}" for r in store.reviews() if r["card"] == card and r.get("note") and r["v"] < v]
    say(job, f"{card}：agent 按意见重做")
    a, usd = llm.ask(s, f"Current version (v{v}):\n{json.dumps({k: x for k, x in old['data'].items() if k not in keep}, ensure_ascii=False)}\n\n" + (f"The checker still complains: {old['check'].get('error')}\n\n" if old["check"].get("error") else "") + f"Earlier notes: {past or 'none'}\n\nThe reviewer's note on this version:\n{note}\n\nReturn the complete new version. Do what the note asks, keep what it does not mention, and say in changes_zh what you did about it.", ONE(t), f"revise {card}")
    finish(c, t, s, dict({k: a[k] for k in DATA[t]["properties"]}, **keep), words(a), job, usd, keep, dict(note=note, by=by, v=v))


def demo(job, task):
    x = store.card(task)["versions"][-1]; c = next((c for c in store.cards() if c["type"] == "demo" and c["parent"] == task and c["versions"] and c["versions"][-1]["check"].get("ok") is None), None)
    keep = {k: q for k, q in x["data"].items() if k != "task"}
    if c is None:
        c = store.new_id("demo"); c["parent"] = task; c["job"] = job["id"]
    else:
        c["versions"].pop()                                                  # it was never judged, so the same version is tried again
    finish(c, "demo", system("demo", context("demo", x["data"])), x["data"], dict(title=x["title"], why=x["why"], changes=""), job, 0., keep)


def redo_demo(job, card):
    """Run an unchecked card again after the engine was fixed."""
    c = store.card(card); v = c["versions"].pop(); t = c["type"]; keep = {k: q for k, q in v["data"].items() if k not in DATA[t]["properties"]}
    finish(c, t, system(t, context(t, v["data"])), v["data"], {k: v[k] for k in ("title", "why", "changes")}, job, v["usd"], keep, v.get("trigger"))


RUN = dict(propose_lab=lambda j, brief="": propose_one("lab", j, brief), propose_asset=lambda j, brief="": propose_one("asset", j, brief), propose_tasks=lambda j, lab, n=3, brief="": propose_tasks(j, lab, n, brief),
           revise=revise, demo=demo, recheck=redo_demo)


def on_review(r):
    """What a decision sets off."""
    c = store.card(r["card"]); mine = [j for j in store.jobs() if j["status"] == "queued"]
    if r["verdict"] == "revise":
        store.add_job("revise", card=c["id"], v=r["v"], note=r["note"], by=r["by"])
    elif r["verdict"] == "keep" and c["type"] == "lab":
        store.add_job("propose_tasks", lab=c["id"], n=3)
    elif r["verdict"] == "keep" and c["type"] == "task":
        store.add_job("demo", task=c["id"])
    elif r["verdict"] in ("undo", "delete"):
        for j in mine:
            if c["id"] in (j["args"].get("lab"), j["args"].get("task"), j["args"].get("card")):
                j["status"] = "cancelled"; store.save_job(j)
    export(); WAKE.set()


def export():
    """Everything people kept, in one file for the benchmark."""
    out = {t + "s": [dict(id=c["id"], v=c["versions"][-1]["v"], title=c["versions"][-1]["title"], **c["versions"][-1]["data"]) for c in store.kept(t)] for t in ("lab", "asset", "task", "demo")}
    store._write(os.path.join(store.DIR, "kept.json"), out)


def loop():
    while not STOP.is_set():
        with CLAIM:
            j = next((j for j in store.jobs() if j["status"] == "queued"), None)
            if j:
                j["status"] = "running"; j["started"] = time.time(); store.save_job(j)
        if not j:
            WAKE.wait(1.5); WAKE.clear(); continue
        try:
            RUN[j["kind"]](j, **j["args"]); j["status"] = "done"
        except llm.BudgetError as e:
            j["status"] = "failed"; j["error"] = f"达到本次运行的调用上限（{e}）。重启服务或调大上限后点重试"
        except Exception as e:
            traceback.print_exc(); j["status"] = "failed"; j["error"] = f"{type(e).__name__}: {e}"[:500]
        j["ended"] = time.time(); store.save_job(j)


def start(n=2):
    for j in store.jobs():                                                   # a job that was cut off by a restart runs again
        if j["status"] == "running":
            j["status"] = "queued"; store.save_job(j)
    for c in store.cards():
        if not c["versions"]:
            os.remove(os.path.join(store.DIR, "cards", c["id"] + ".json"))
    T = [threading.Thread(target=loop, daemon=True) for _ in range(n)]
    for t in T:
        t.start()
    return T
