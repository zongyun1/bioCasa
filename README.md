# BioCASA

**Benchmarking Biology Lab Robots on Complete Activities for Scientific Automation**

[Project website](https://biocasa.vercel.app) · Yun Zong, University of Minnesota · Advisor: Zhutian Chen

![Overview of BioCASA: laboratories, instruments, steps and workflows](docs/overview.jpg)

BioCASA is a simulation benchmark for robots that carry out whole laboratory procedures. A mobile Franka Panda sets up a PCR, pellets a culture or thaws cells, and has to do every step in order while it moves between instruments.

- **15 workflows** of 3 to 6 steps, from microbiology to cell culture
- **7 room layouts in 6 styles**. A task names instruments and never coordinates, so the same file runs in every room
- **A scripted expert** that generates demonstrations and completes 95% of 2100 attempts
- **Laboratory effects** that a success rate does not show: sample temperature, contamination by touch, instrument states, liquid
- **BioCASA Studio**, where a language model drafts new labs, instruments and tasks and a person decides what is kept

## Quick start

You need Linux, Python 3.12, `ffmpeg` and a GPU for rendering.

```bash
git clone https://github.com/zongyun1/bioCasa.git && cd bioCasa
pip install -r scripts/requirements.txt
python assets/_download.py                                         # instruments and robot, about 400 MB

bash collect_data.sh make_medium demo_small                        # one task, one lab, two episodes
python scripts/render_episode.py data/demo_small/episodes/*.npz    # videos in data/videos
python scripts/view_labs.py                                        # walk through the labs: http://localhost:8090/live
```

## Workflows and results

| Group | Workflow | Steps | Expert | ACT | Diffusion Policy |
|---|---|---|---|---|---|
| Microbiology | `heat_shock` | 3 | 100% | 7% | 5% |
|  | `pellet_culture` | 4 | 99% | 9% | 13% |
|  | `unload_spin` | 4 | 100% | 2% | 0% |
|  | `incubate_plates` | 4 | 95% | 6% | 3% |
| Molecular biology | `pcr_setup` | 6 | 99% | 1% | 0% |
|  | `collect_pcr` | 6 | 90% | 3% | 0% |
|  | `digest_dna` | 5 | 99% | 0% | 0% |
| Cell culture | `passage_prep` | 6 | 88% | 0% | 0% |
|  | `check_cells` | 4 | 98% | 11% | 7% |
|  | `freeze_samples` | 4 | 96% | 5% | 2% |
|  | `thaw_cells` | 4 | 94% | 9% | 12% |
|  | `discard_culture` | 4 | 99% | 4% | 10% |
| Media and housekeeping | `make_medium` | 3 | 100% | 22% | 15% |
|  | `store_medium` | 5 | 87% | 4% | 5% |
|  | `clean_up` | 5 | 87% | 0% | 0% |

Success rates over 140 attempts per workflow for the expert and 100 episodes for each policy. The expert reads the full simulator state. It shows that a workflow can be done and is not a baseline for policies.

## Collect demonstrations

```bash
bash collect_data.sh all expert_paper      # all 2100 attempts; continues where it stopped
```

The second argument is a file in `env_cfg/task_config/` that sets the layouts, styles and seeds. Copy `_config_template.yml` to make your own. Successful episodes are saved in `data/CONFIG/episodes/`, and `results.jsonl` has one line per attempt, failures included. The expert has 60 s of computing time per episode, so a slow or busy machine may fail more often.

## Train and evaluate a policy

Policies need their own Python environment with `policy/requirements.txt`.

```bash
export SIM_PY=/path/to/simulator/python POLICY_PY=/path/to/policy/python
bash policy/process_data.sh make_medium expert_paper     # LeRobot dataset, every episode checked by replay
bash policy/ACT/train.sh make_medium 0                   # on GPU 0; DP works the same way
bash policy/eval.sh ACT make_medium 0                    # 100 episodes on unseen seeds
```

There are also interfaces for π0, Harness-VLA and LoopWAM, which have not been evaluated yet. Policies see three camera images, 8 state values and the instruction, and return 11 action values at 20 Hz (`scripts/policy_io.py`). To connect your own method, copy `policy/Your_Policy/`. Seeds from 1000 on are for evaluation only.

## Add a task

Create `envs/NAME.py` with a class of the same name, and `description/task_instruction/NAME.json` with the instruction:

```python
class pcr_setup(Base_Task):
    def load_actors(self):
        self.add_object("reagent", "bottle", at="fridge/shelf0")
        self.add_object("strip", "strip", at="ice_box/flat")
        self.set_open("thermocycler", 1.17)

    def play_once(self):
        self.open_part("fridge")
        self.pick_place("reagent", "workspace@thermocycler/spot0")   # free bench space closest to the thermocycler
        self.close_part("fridge")
        self.pick_place("strip", "thermocycler/block")
        self.close_part("thermocycler")
        self.press("thermocycler/start")
```

`play_once()` only lists the steps. The expert plans the motions for the room it is in, and success is checked against the same list.

## Safety and laboratory effects

```bash
python scripts/score_safety.py --data data/demo_small            # doors left open, hotplate left on
python scripts/score_labsim.py --data data/demo_small            # temperature, contamination, instruments, spills
python scripts/render_labsim.py data/demo_small/episodes/*.npz   # videos with the values beside the picture
```

These scores do not change the success rate. The models are simple and not calibrated against real equipment, and the safety measures are our own conventions, not a safety standard.

## BioCASA Studio

```bash
export LLM_CLI=COMMAND LLM_MODEL=NAME
python code_gen/run_studio.py              # http://localhost:8091
```

Studio calls a language model through a command-line client, which may cost money. Set limits with `--max-calls` and `--max-usd`. The options the client must accept are in `code_gen/llm.py`. Everything except Studio and Harness-VLA works without a language model.

## Folders

| Folder | Content |
|---|---|
| `envs/` | tasks, labs (`lab/`), expert (`robot/`), laboratory effects (`labsim/`, `liquid/`) |
| `env_cfg/` | settings for data collection and evaluation |
| `description/` | task instructions |
| `policy/` | training and evaluation of policies |
| `scripts/` | collect, export, evaluate, render, score |
| `code_gen/` | BioCASA Studio |

## Credits

Instruments: [SimReady Lab Instruments](https://huggingface.co/datasets/antoniocao/bio-lab-simready-101) by antoniocao, CC BY 4.0, modified in code when a lab is built. Robot: Franka Emika Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), Apache 2.0. The folder structure follows [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin); no RoboTwin code is included.
