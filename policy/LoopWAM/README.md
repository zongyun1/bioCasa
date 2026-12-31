# LoopWAM (Guo et al., 2026)

LoopWAM has its own code and server, so BioCASA talks to it over HTTP. **Status:** the client is tested against a stand-in server that speaks the same protocol, and the data converter is tested. The model itself has not been trained or run here: it builds on Wan2.2-TI2V-5B and needs a server GPU. Their RoboCasa checkpoint does not fit our robot.

1. `python policy/LoopWAM/process_data.py make_medium` writes `data/loopwam/make_medium` (LeRobot v2.1, in the vector layout of their RoboCasa pipeline). Needs `data/lerobot/make_medium` from `policy/process_data.sh`.
2. In a clone of [LoopWAM](https://github.com/loop-wam/LoopWAM), follow its README for the environment and Wan2.2, copy `biocasa.yaml` to `configs/data/`, compute the text embeddings, and train with `data=biocasa`.
3. Start `experiments/robocasa/serve_robocasa_policy.py` with your checkpoint on port 7891, then `python scripts/eval_policy.py --policy LoopWAM --task make_medium --set server_url=http://HOST:7891`.

Training on expert data alone is the first stage of LoopWAM. Its closed-loop stage also needs rollouts of a trained policy with quality scores; that is not prepared here.
