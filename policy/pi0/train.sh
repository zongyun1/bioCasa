#!/bin/bash
# bash policy/pi0/train.sh TASK GPU_ID [STEPS]     fine-tunes lerobot/pi0_base (14 GB download). First accept the licence of google/paligemma-3b-pt-224 on Hugging Face and log in: its tokenizer is needed.
# Only the action expert is trained, which fits on a 16 GB GPU. For full fine-tuning on a large GPU add: --policy.train_expert_only=false --batch_size=32
NAME=pi0; STEPS=30000
ARGS=(--policy.path=lerobot/pi0_base --policy.dtype=bfloat16 --policy.train_expert_only=true --policy.gradient_checkpointing=true --batch_size=4
  --rename_map='{"observation.images.head_left": "observation.images.base_0_rgb", "observation.images.wrist": "observation.images.left_wrist_0_rgb", "observation.images.head_right": "observation.images.right_wrist_0_rgb"}')
source "$(dirname "$0")/../_lerobot/train.sh"
