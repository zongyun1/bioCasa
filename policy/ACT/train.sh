#!/bin/bash
# bash policy/ACT/train.sh TASK GPU_ID [STEPS]
NAME=ACT; STEPS=100000; ARGS=(--policy.type=act --batch_size=8)
source "$(dirname "$0")/../_lerobot/train.sh"
