"""One file per task, one class per file, both with the name of the task."""
import importlib, os
from ._base_task import Base_Task
from .robot.planner import PlanError

TASK_NAMES = sorted(f[:-3] for f in os.listdir(os.path.dirname(os.path.abspath(__file__))) if f.endswith(".py") and not f.startswith("_"))


def task_class(name):
    if name not in TASK_NAMES:
        raise KeyError(f"no task '{name}'; there are {', '.join(TASK_NAMES)}")
    return getattr(importlib.import_module(f"{__name__}.{name}"), name)


def make_env(task, layout="island", style="maple_black", seed=0, visual=False, labsim=False):
    """task: the name of a task file, or a task as plain data (dict)."""
    return Base_Task(layout, style, seed, visual, task=task, labsim=labsim) if isinstance(task, dict) else task_class(task)(layout, style, seed, visual, labsim=labsim)
