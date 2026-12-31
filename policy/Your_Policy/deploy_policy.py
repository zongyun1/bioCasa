"""Copy this folder, fill in the three functions, then: python scripts/eval_policy.py --policy YOUR_FOLDER --task TASK --ckpt PATH"""
import numpy as np


def get_model(args):
    """args: the entries of deploy_policy.yml, plus ckpt and task from the command line. Return anything; it is handed to the functions below."""
    return dict(args)


def get_action(model, obs):
    """Called at 20 Hz of simulated time. obs: images {"wrist", "head_left", "head_right": 256x256x3 uint8}, state (8,), instruction (str), step (int).
    Return (11,): base dx, dy [m], dyaw [rad] for the next 0.05 s, 7 joint angle targets [rad], gripper opening 0..1. This example stands still."""
    return np.r_[0, 0, 0, obs["state"][:7], obs["state"][7]].astype(np.float32)


def reset_model(model):
    """Called at the start of every episode: clear histories and action queues."""
