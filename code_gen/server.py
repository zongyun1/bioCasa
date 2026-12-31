"""Local review page. Only listens on 127.0.0.1."""
import json, os, re, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from . import llm, store, worker

PAGE = os.path.join(os.path.dirname(__file__), "page.html")
MIME = dict(jpg="image/jpeg", png="image/png", mp4="video/mp4", json="application/json")


def state():
    rv = store.reviews(); C = []
    for c in store.cards():
        if c["versions"]:
            C.append(dict(c, status=store.status(c, rv), reviews=[r for r in rv if r["card"] == c["id"]]))
    J = sorted(store.jobs(), key=lambda j: j["created"])
    live = [j for j in J if j["status"] in ("queued", "running")]
    return dict(cards=C, jobs=live + [j for j in J if j["status"] in ("done", "failed", "cancelled")][-20:][::-1], summary=store.summary(), run=llm.used(), builtin=list(worker.BUILTIN), styles=list(worker.STYLES))


def review(x):
    c = store.card(str(x["card"])); v = c["versions"][-1]["v"]; note = str(x.get("note") or "").strip()[:4000]; verdict = x["verdict"]; st = store.status(c)
    if verdict not in ("keep", "revise", "delete", "undo"):
        raise ValueError("未知的操作")
    if x["v"] != v:
        raise ValueError(f"这张卡已经更新到 v{v}，请看过新版本再决定")
    if verdict == "undo":
        if st not in ("keep", "delete"):
            raise ValueError("只有保留或删除可以撤销")
    elif st in ("keep", "revise", "delete"):
        raise ValueError("这个版本已经审过了")
    if verdict == "revise" and not note:
        raise ValueError("要写一句意见，agent 才知道怎么改")
    if verdict == "keep" and st != "waiting":
        raise ValueError("机器检查没通过的卡不能保留；写意见重做，或者删除")
    r = dict(card=c["id"], v=v, verdict=verdict, note=note, by=str(x.get("by") or "").strip()[:40] or "未署名", at=time.time())
    store.append("reviews.jsonl", r); worker.on_review(r)
    return r


def propose(x):
    brief = str(x.get("brief") or "").strip()[:2000]; k = x["kind"]
    if k in ("lab", "asset"):
        n = min(5, max(1, int(x.get("n", 1))))
        J = [store.add_job("propose_" + k, brief=brief + (f" (variant {i + 1} of {n}; make the variants clearly different)" if n > 1 else "")) for i in range(n)]
    elif k == "task":
        lab = str(x["lab"]); a, _, b = lab.partition("/")
        if not (lab in [c["id"] for c in store.kept("lab")] or a in worker.BUILTIN and b in worker.STYLES):
            raise ValueError("先选一间已保留的实验室")
        J = [store.add_job("propose_tasks", lab=lab, n=min(6, max(1, int(x.get("n", 3)))), brief=brief)]
    else:
        raise ValueError("未知的类型")
    worker.WAKE.set()
    return [j["id"] for j in J]


def job(x):
    j = next(j for j in store.jobs() if j["id"] == x["id"])
    if x["action"] == "retry" and j["status"] in ("failed", "cancelled"):
        j.update(status="queued", error=None)
    elif x["action"] == "cancel" and j["status"] == "queued":
        j["status"] = "cancelled"
    else:
        raise ValueError("这个作业现在不能这样操作")
    store.save_job(j); worker.WAKE.set()


def recheck(x):
    c = store.card(str(x["card"]))
    if store.status(c) != "unchecked":
        raise ValueError("只有还没检查的卡需要重新检查")
    store.add_job("recheck", card=c["id"]); worker.WAKE.set()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, body, mime="application/json", **h):
        body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", mime + ("; charset=utf-8" if "text" in mime or "json" in mime else "")); self.send_header("Content-Length", str(len(body)))
        for k, v in h.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def local(self):
        """Other web pages in the same browser must not be able to read or trigger anything here."""
        p = self.server.server_port; ok = (f"127.0.0.1:{p}", f"localhost:{p}")
        return self.headers.get("Host") in ok and self.headers.get("Origin", "http://" + ok[0]) in ["http://" + o for o in ok]

    def do_GET(self):
        if not self.local():
            return self.send(403, dict(error="forbidden"))
        p = self.path.split("?")[0]
        if p == "/":
            with open(PAGE, "rb") as f:
                return self.send(200, f.read(), "text/html", Cache_Control="no-store")
        if p == "/api/state":
            return self.send(200, state(), Cache_Control="no-store")
        m = re.fullmatch(r"/media/([a-z]+-\d+)/(v\d+)/([\w.-]+\.(\w+))", p); f = m and os.path.join(store.DIR, "media", m[1], m[2], m[3])
        if not f or not os.path.isfile(f) or m[4] not in MIME:
            return self.send(404, dict(error="not found"))
        with open(f, "rb") as h:
            b = h.read()
        g = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if g and int(g[1]) < len(b):
            i, k = int(g[1]), min(int(g[2] or len(b) - 1), len(b) - 1)
            return self.send(206, b[i:k + 1], MIME[m[4]], Accept_Ranges="bytes", Content_Range=f"bytes {i}-{k}/{len(b)}")
        self.send(200, b, MIME[m[4]], Accept_Ranges="bytes")

    do_HEAD = do_GET

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(min(n, 100_000))
        if not self.local() or "application/json" not in self.headers.get("Content-Type", ""):
            return self.send(403, dict(error="forbidden"))
        f = {"/api/review": review, "/api/propose": propose, "/api/job": job, "/api/recheck": recheck}.get(self.path)
        if not f:
            return self.send(404, dict(error="not found"))
        try:
            with store.LOCK:
                r = f(json.loads(body))
            self.send(200, dict(ok=True, result=r))
        except (ValueError, KeyError, StopIteration, FileNotFoundError) as e:
            self.send(400, dict(error=str(e) or "请求不对"))


def serve(port):
    s = ThreadingHTTPServer(("127.0.0.1", port), H); s.daemon_threads = True
    return s
