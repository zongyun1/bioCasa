# BioCASA

**Benchmarking Biology Lab Robots on Chained Activities across Spaces and Apparatus.** A mobile Franka Panda carries out 15 multi-step biology workflows in 7 whole-room laboratories with 6 styles, simulated in MuJoCo. The repository is organised like [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin): one file per task, one command to collect data, one folder per policy.

```
BioCASA/
├── collect_data.sh          generate demonstrations with the scripted expert
├── envs/                    one file per task (pcr_setup.py, ...)
│   ├── _base_task.py        builds the lab, steps the simulator, checks success
│   ├── lab/                 layouts, styles, furniture, instruments, objects
│   ├── robot/               the scripted expert and its motion planner
│   ├── liquid/              liquid model: pouring, pipetting, spilling
│   ├── labsim/              temperature, contamination by touch, instrument states, liquid in open vessels
│   └── utils/               simulator basics; item names -> places in a lab
├── env_cfg/task_config/     what to collect: layouts, styles, seeds
├── env_cfg/eval/            how policies are evaluated
├── description/             the language instruction of every task
├── policy/                  ACT, DP, pi0 (LeRobot), Harness_VLA, LoopWAM, and Your_Policy as a template; policy/README.md says what has been run
├── scripts/                 collect, export, evaluate, render, score safety, check labs
├── code_gen/                BioCASA Studio: a language model proposes labs, instruments and tasks, a person reviews them
├── assets/                  downloaded, see below
└── data/                    output
```

## Installation

Python 3.12, `ffmpeg`, and a GPU for rendering. Tested on Linux.

```bash
pip install -r scripts/requirements.txt
python assets/_download.py          # about 400 MB
```

Training and policy evaluation also need `policy/requirements.txt`. Keep that in a separate environment and tell the scripts where both are: `export SIM_PY=/path/to/simulator/python POLICY_PY=/path/to/policy/python`.

## Collect data

```bash
bash collect_data.sh make_medium demo_small      # one task, one lab, two seeds: a first test
bash collect_data.sh all expert_paper            # the 2100 attempts of the paper
```

The second argument is a file in `env_cfg/task_config/`; copy `_config_template.yml` for your own. Results go to `data/CONFIG/`: `episodes/*.npz` holds the full simulator state of every successful episode, `results.jsonl` one line per attempt including failures. An interrupted run continues where it stopped.

```bash
python scripts/render_episode.py data/demo_small/episodes/*.npz     # videos
python scripts/score_safety.py --data data/demo_small               # doors left open, hotplate left on
```

The planner has a limit of 60 s of computing time per episode, so a slower or busier machine can fail more often, mostly in the open-plan lab.

## Tasks

| Group | Tasks |
|---|---|
| Microbiology | `heat_shock` `pellet_culture` `unload_spin` `incubate_plates` |
| Molecular biology | `pcr_setup` `collect_pcr` `digest_dna` |
| Cell culture | `passage_prep` `check_cells` `freeze_samples` `thaw_cells` `discard_culture` |
| Media and housekeeping | `make_medium` `store_medium` `clean_up` |

A task names instruments, never coordinates, so the same file runs in every layout:

```python
class pcr_setup(Base_Task):
    def load_actors(self):
        self.add_object("reagent", "bottle", at="fridge/shelf0")
        self.add_object("strip", "strip", at="ice_box/flat")
        self.set_open("thermocycler", 1.17)

    def play_once(self):
        self.open_part("fridge")
        self.pick_place("reagent", "workspace@thermocycler/spot0")     # the free bench space closest to the thermocycler
        self.close_part("fridge")
        self.pick_place("strip", "thermocycler/block")
        self.close_part("thermocycler")
        self.press("thermocycler/start")
```

**Difference to RoboTwin:** `play_once()` lists the steps, it does not move the robot. The expert plans the motions for the lab it is in, and success is checked step by step against the same list.

To add a task, create `envs/NAME.py` with a class `NAME` and `description/task_instruction/NAME.json`. It is found by its file name.

## Train and evaluate a policy

```bash
bash policy/process_data.sh make_medium expert_paper     # replay check, then a LeRobot dataset
bash policy/ACT/train.sh make_medium 0                   # GPU 0, 100k steps; also DP, pi0
bash policy/eval.sh ACT make_medium 0                    # 50 episodes on unseen seeds
```

For another method, copy `policy/Your_Policy/` and fill in `get_model`, `get_action` and `reset_model`. Observations and actions are described in `scripts/policy_io.py`. Seeds from 1000 on are for evaluation only.

## What a lab adds to rigid bodies

`make_env(..., labsim=True)` follows four things while the robot works. They only read the simulator state, so the motions stay the same and saved episodes can be scored afterwards.

| Part | What it follows | Model |
|---|---|---|
| Temperature | samples, and the air in fridge, freezer and incubators, which drifts while the door is open | one temperature per object, heat transfer coefficients from textbooks |
| Contamination | which objects, doors and lids were touched after a culture without cleaning the gripper | marks passed on by contact |
| Instruments | centrifuge: refuses an open lid, stops when unbalanced; thermocycler: runs its program; hotplate: on or off | state machines; `env.labsim.wait(seconds)` skips machine time |
| Liquid | 60 mL in every open beaker: sloshing, spilling | `envs/liquid` |

```bash
python scripts/score_labsim.py --data data/demo_small                       # -> data/demo_small/labsim.jsonl
python scripts/render_labsim.py data/demo_small/episodes/*.npz              # videos with the values next to the picture
python scripts/test_labsim.py data/demo_small/episodes/*.npz
```

The coefficients are nominal and not calibrated. Frozen samples have no latent heat, so they thaw too fast. None of this counts towards task success.

## Look at the labs, make new ones

```bash
python scripts/view_labs.py            # http://localhost:8090/live
python scripts/check_labs.py           # every layout and style: builds, nothing overlaps, every station can be reached
python code_gen/run_studio.py          # http://localhost:8091; calls a language model, which may cost money (limits: --max-calls, --max-usd)
```

Studio and `Harness_VLA` call a language model through a command-line client of your choice: `export LLM_CLI=COMMAND LLM_MODEL=NAME`. The client has to accept the options used in `code_gen/llm.py` and `policy/Harness_VLA/planner.py` (among them `-p`, `--model`, `--system-prompt`, `--json-schema`, `--output-format json`) and answer in the same format; for another client, change these two functions. Everything else works without a language model.

## Limits

The expert reads the full simulator state and is a feasibility reference, not a policy. Reactions and biological results are not simulated, and machine run times only pass through `labsim`. The safety measures are simple conventions of our own, not a safety standard.

## Credits

Instruments: [SimReady Lab Instruments](https://huggingface.co/datasets/antoniocao/bio-lab-simready-101) by antoniocao, CC BY 4.0, modified in code when a lab is built. Robot: Franka Emika Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), Apache 2.0. The folder structure follows RoboTwin; no RoboTwin code is included.
