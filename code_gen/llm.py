"""Language model calls with a schema, a cost log and hard limits."""
import json, os, re, subprocess, threading, time
from . import store

CLI, MODEL = os.environ.get("LLM_CLI", ""), os.environ.get("LLM_MODEL", "")          # the command-line client of a language model, see README.md
RUN = f"{time.time():.0f}"                                                   # one server start = one run
LIMIT = dict(calls=int(os.environ.get("STUDIO_MAX_CALLS", 40)), usd=float(os.environ.get("STUDIO_MAX_USD", 2)))
_used = dict(calls=0, usd=0.); _lock = threading.Lock()


class BudgetError(RuntimeError):
    pass


def used():
    return dict(_used, max_calls=LIMIT["calls"], max_usd=LIMIT["usd"], model=MODEL)


def skill(name):
    """The project skill is the prompt: people and the pipeline read the same text."""
    with open(os.path.join(store.ROOT, "code_gen", "skills", name, "SKILL.md")) as f:
        return re.sub(r"\A---\n.*?\n---\n", "", f.read(), flags=re.S)


def ask(system, prompt, schema, purpose):
    """Returns (answer dict, usd)."""
    if not CLI or not MODEL:
        raise RuntimeError("no language model: set LLM_CLI and LLM_MODEL, see README.md")
    with _lock:
        if _used["calls"] >= LIMIT["calls"] or _used["usd"] >= LIMIT["usd"]:
            raise BudgetError(f"limit of this run reached: {_used['calls']} calls, ${_used['usd']:.2f}")
        _used["calls"] += 1
    t = time.time()
    r = subprocess.run([CLI, "-p", "--model", MODEL, "--safe-mode", "--tools", "", "--system-prompt", system, "--output-format", "json", "--no-session-persistence",
                        "--max-budget-usd", "0.6", "--json-schema", json.dumps(schema)], input=prompt, capture_output=True, text=True, timeout=300, cwd=store.DIR)
    try:
        x = json.loads(r.stdout)
    except ValueError:
        raise RuntimeError("the model gave no answer: " + (r.stderr or r.stdout)[-300:])
    usd = float(x.get("total_cost_usd") or 0)
    with _lock:
        _used["usd"] += usd
    store.append("calls.jsonl", dict(at=t, run=RUN, purpose=purpose, model=MODEL, usd=usd, seconds=round(time.time() - t, 1), out_tokens=x.get("usage", {}).get("output_tokens"), error=x.get("is_error")))
    a = x.get("structured_output")
    if a is None:
        try:
            a = json.loads(x.get("result") or "")
        except ValueError:
            raise RuntimeError("the model answered without JSON: " + str(x.get("result"))[:300])
    return a, usd
