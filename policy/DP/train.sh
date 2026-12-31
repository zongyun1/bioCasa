#!/bin/bash
# bash policy/DP/train.sh TASK GPU_ID [STEPS]     two past observations, 16 predicted actions, 8 executed; DDIM with 10 steps at test time
NAME=DP; STEPS=100000
ARGS=(--policy.type=diffusion --batch_size=16 --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10 --policy.crop_ratio=0.9)
source "$(dirname "$0")/../_lerobot/train.sh"
