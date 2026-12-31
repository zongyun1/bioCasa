"""Plain-file store. data/studio/{cards/*.json, jobs/*.json, reviews.jsonl, calls.jsonl, media/<card>/v<n>/*}.

card   = {id, type: lab|asset|task|demo, parent, created, versions: [version, ...]}
version = {v, data, title, why, changes, created, repairs: [{error}], attempts, usd, check: {ok, error, ...}, media: [{file, caption}]}
review = {card, v, verdict: keep|revise|delete, note, by, at}
"""
import json, os, threading, time, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.environ.get("STUDIO_DIR") or os.path.join(ROOT, "data", "studio")
LOCK = threading.RLock()
for _d in ("cards", "jobs", "media"):
    os.makedirs(os.path.join(DIR, _d), exist_ok=True)


def _write(p, x):
    t = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(t, "w") as f:
        json.dump(x, f, ensure_ascii=False, indent=1)
    os.replace(t, p)


def _all(d):
    out = []
    for f in sorted(os.listdir(os.path.join(DIR, d))):
        if f.endswith(".json"):
            with open(os.path.join(DIR, d, f)) as h:
                out.append(json.load(h))
    return out


def _lines(name):
    p = os.path.join(DIR, name)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def append(name, x):
    with LOCK, open(os.path.join(DIR, name), "a") as f:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")


cards = lambda: _all("cards")
jobs = lambda: _all("jobs")
reviews = lambda: _lines("reviews.jsonl")
calls = lambda: _lines("calls.jsonl")


def card(i):
    with open(os.path.join(DIR, "cards", os.path.basename(i) + ".json")) as f:
        return json.load(f)


def save_card(c):
    with LOCK:
        _write(os.path.join(DIR, "cards", c["id"] + ".json"), c)


def new_id(kind):
    with LOCK:
        n = max([int(c["id"].split("-")[1]) for c in cards() if c["type"] == kind] or [0]) + 1
        c = dict(id=f"{kind}-{n:03d}", type=kind, parent=None, created=time.time(), versions=[])
        save_card(c)                                                       # reserves the number
        return c


def media_dir(c, v):
    d = os.path.join(DIR, "media", c["id"], f"v{v}"); os.makedirs(d, exist_ok=True)
    return d


def status(c, rv=None):
    """making | failed | unchecked | waiting | keep | revise | delete. The last decision on the current version counts."""
    if not c["versions"]:
        return "making"
    v = c["versions"][-1]
    mine = [r for r in (reviews() if rv is None else rv) if r["card"] == c["id"] and r["v"] == v["v"]]
    if mine and mine[-1]["verdict"] != "undo":
        return mine[-1]["verdict"]
    if v["check"].get("status") == "unchecked":
        return "unchecked"
    return "waiting" if v["check"].get("ok") else "failed"


def kept(kind):
    rv = reviews()
    return [c for c in cards() if c["type"] == kind and status(c, rv) == "keep"]


def add_job(kind, **args):
    with LOCK:
        for j in jobs():                                                    # the same job is not queued twice
            if j["kind"] == kind and j["args"] == args and j["status"] == "queued":
                return j
        j = dict(id=f"{time.time():.3f}-{uuid.uuid4().hex[:6]}-{kind}", kind=kind, args=args, status="queued", created=time.time(), log=[])
        save_job(j)
        return j


def save_job(j):
    with LOCK:
        _write(os.path.join(DIR, "jobs", j["id"] + ".json"), j)


def summary():
    """The numbers for the report."""
    rv, cs, cl = reviews(), cards(), calls(); out = {}
    for t in ("lab", "asset", "task", "demo"):
        C = [c for c in cs if c["type"] == t and c["versions"]]; V = [v for c in C for v in c["versions"]]; st = [status(c, rv) for c in C]
        out[t] = dict(cards=len(C), versions=len(V), first_try=sum(v["check"].get("ok") is True and not v["repairs"] for v in V), repaired=sum(v["check"].get("ok") is True and bool(v["repairs"]) for v in V),
                      not_fixed=sum(v["check"].get("ok") is False for v in V), repairs=sum(len(v["repairs"]) for v in V), usd=round(sum(v.get("usd", 0) for v in V), 4), **{s: st.count(s) for s in ("waiting", "keep", "revise", "delete", "failed", "unchecked")})
    out["reviews"] = {k: sum(r["verdict"] == k for r in rv) for k in ("keep", "revise", "delete")}
    out["calls"], out["usd"] = len(cl), round(sum(c["usd"] for c in cl), 4)
    return out
