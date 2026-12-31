"""The planner: a language model that sees the camera images and picks the next primitive. Runs the command in $LLM_CLI with a schema and hard limits on calls and money."""
import base64, io, json, os, subprocess, tempfile

SYSTEM = """You steer a mobile robot (a Franka arm on a holonomic base) through a biology laboratory task by calling one primitive at a time.
Frame of all numbers: the robot base, x forward, y left, z up, metres and radians, floor at z = 0; benches are 0.90 high. The arm reaches about 0.75 m from (0, 0, 1.23).
You see three 256x256 images: head_left and head_right look forward and down over the arm, wrist looks along the gripper. Pixels are (u right, v down) from the top left.

Primitives
  vla_act    instruction, steps (20-200): a frozen vision-language-action policy moves the robot; use it for contact: grasping, inserting, doors, lids, buttons, knobs. Give it one short instruction.
  move_base  dx, dy, dyaw: drive relative to the current pose, at most 1.5 m and 1.6 rad at once. Nothing checks for collisions; look first and use small moves near furniture.
  move_to    camera, u, v, dz, approach ("down" or "forward"): bring the fingertips to the surface point under that pixel, dz metres above it.
  move_tip   dx, dy, dz: shift the fingertips.
  gripper    opening (0 closed, 1 open).
  stow       fold the arm; do this before driving.
  finish     the task is done, or nothing more can be tried.
Steps of the task must be done in the order of the instruction. After each call you get new images and whether the call worked. If an attempt fails, change something: restage the robot, then try again."""
NUM = dict(type="number")
SCHEMA = dict(type="object", required=["thought", "tool"], properties=dict(thought=dict(type="string", description="one or two sentences"), tool=dict(type="string", enum=["vla_act", "move_base", "move_to", "move_tip", "gripper", "stow", "finish"]),
              instruction=dict(type="string"), steps=dict(type="integer"), dx=NUM, dy=NUM, dz=NUM, dyaw=NUM, camera=dict(type="string", enum=["wrist", "head_left", "head_right"]), u=NUM, v=NUM, approach=dict(type="string", enum=["down", "forward"]), opening=NUM))


class BudgetError(RuntimeError):
    """Stops the evaluation. It must not be counted as a failed episode."""


def png(im):
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(im).save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()


class Model:
    def __init__(self, model, max_calls, max_usd):
        self.cli, model = os.environ.get("LLM_CLI"), model or os.environ.get("LLM_MODEL")
        if not self.cli or not model:
            raise RuntimeError("no language model: set LLM_CLI (command-line client) and LLM_MODEL")
        self.model, self.max_calls, self.max_usd, self.calls, self.usd = model, int(max_calls), float(max_usd), 0, 0.

    def __call__(self, text, images):
        if self.calls >= self.max_calls or self.usd >= self.max_usd:
            raise BudgetError(f"planner limit reached: {self.calls} calls, ${self.usd:.2f}; raise max_calls or max_usd in deploy_policy.yml")
        self.calls += 1; c = [dict(type="text", text=text)]
        for n, im in images.items():
            c += [dict(type="text", text=n + ":"), dict(type="image", source=dict(type="base64", media_type="image/png", data=png(im)))]
        msg = json.dumps(dict(type="user", message=dict(role="user", content=c))) + "\n"
        with tempfile.TemporaryDirectory() as d:                                 # an empty folder: the planner must not see the project
            r = subprocess.run([self.cli, "-p", "--model", self.model, "--safe-mode", "--tools", "", "--system-prompt", SYSTEM, "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                                "--no-session-persistence", "--max-budget-usd", "0.5", "--json-schema", json.dumps(SCHEMA)], input=msg, capture_output=True, text=True, timeout=300, cwd=d)
        x = next((q for q in (json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")) if q.get("type") == "result"), None)
        if x is None:
            raise RuntimeError("the planner gave no answer: " + (r.stderr or r.stdout)[-300:])
        self.usd += float(x.get("total_cost_usd") or 0); a = x.get("structured_output")
        if a is None:
            raise RuntimeError("the planner answered without JSON: " + str(x.get("result"))[:300])
        return a


class Script:
    """Reads the calls from a JSON file instead of asking a model: for tests and for replaying a log."""
    calls = usd = 0

    def __init__(self, path):
        with open(path) as f:
            self.todo = json.load(f)

    def __call__(self, text, images):
        return self.todo.pop(0) if self.todo else dict(thought="end of the script", tool="finish")
