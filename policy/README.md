# Policies

| Folder | Method | Runs through | State |
|---|---|---|---|
| `ACT` | Action Chunking with Transformers | LeRobot 0.7.1 | training and evaluation run |
| `DP` | Diffusion Policy | LeRobot 0.7.1 | training and evaluation run |
| `pi0` | π0, action expert fine-tuned from `lerobot/pi0_base` | LeRobot 0.7.1 | **not run yet**; its tokenizer needs a licence you accept on Hugging Face |
| `Harness_VLA` | a language model plans, analytic motions move, a VLA does the contact part | own light version, not the authors' code | planner and motions run; **no VLA attached yet** |
| `LoopWAM` | world-action model | HTTP client to the authors' server | client tested against a stand-in server; **the model itself has not been run** |
| `Your_Policy` | template | | |

"Run" means that a few training steps, saving, loading and a short episode work. It says nothing about success rates.

```bash
export SIM_PY=/path/to/simulator/python POLICY_PY=/path/to/policy/python
bash policy/process_data.sh make_medium expert_paper     # replay check, then data/lerobot/make_medium
bash policy/ACT/train.sh make_medium 0                   # GPU 0; also DP, pi0
bash policy/eval.sh ACT make_medium 0                    # 50 episodes on unseen seeds
```

**Observations:** three cameras (`head_left`, `head_right`, `wrist`, 256 x 256), 8 state values, the instruction. **Actions:** 11 values at 20 Hz: base motion relative to the current pose, 7 joint targets, gripper. Details are in `scripts/policy_io.py`. Seeds from 1000 on are for evaluation only.

**Nothing is uploaded.** LeRobot 0.7.1 sends training logs to a Hugging Face Space by default when you are logged in; `_lerobot/train.sh` turns this off with `--trackio.enable=false`. Keep that option if you call `lerobot-train` yourself.

**Memory:** loading π0 needs about 14 GB of free main memory on top of the GPU.
