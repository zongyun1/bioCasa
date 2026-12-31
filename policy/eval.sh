#!/bin/bash
# bash policy/eval.sh POLICY TASK GPU_ID [CKPT] [more options of scripts/eval_policy.py]
set -euo pipefail
cd "$(dirname "$0")/.."
policy=$1; task=$2; export CUDA_VISIBLE_DEVICES=$3; ckpt=${4:-policy/$policy/checkpoints/$task/checkpoints/last/pretrained_model}; shift $(( $# < 4 ? $# : 4 ))
"${POLICY_PY:-python}" -W ignore scripts/eval_policy.py --policy "$policy" --task "$task" --ckpt "$ckpt" "$@"
