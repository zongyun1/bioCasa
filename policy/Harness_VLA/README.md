# Harness-VLA (after Zhang et al., 2026)

A language model looks at the camera images and calls one primitive at a time: `vla_act` (a frozen VLA, for contact), `move_base`, `move_to`, `move_tip`, `gripper`, `stow`. **This is our own light version of the idea**, not the authors' system, which is part of [RPent](https://github.com/RLinf/RPent). Report results as "Harness-VLA (our implementation)".

- The frozen VLA is another folder of `policy/`, by default `pi0`, and must be trained on BioCASA first.
- The planner uses images, depth and joint angles. It gets no object poses and no success signal.
- Text files `memory/global.md` and `memory/TASK.md` are added to the prompt if they exist. The exploration phase that writes them in the paper is not implemented.
- Every planner call goes through the command in `LLM_CLI` (see the main README) and may cost money. Limits are in `deploy_policy.yml`; the run stops with an error when one is reached.

`python scripts/eval_policy.py --policy Harness_VLA --task make_medium --ckpt PATH_OF_THE_VLA --set log=calls.jsonl`
