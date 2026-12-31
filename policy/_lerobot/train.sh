# sourced by policy/NAME/train.sh, which sets NAME and ARGS.   usage: train.sh TASK GPU_ID [STEPS] [more lerobot-train options]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
task=$1; export CUDA_VISIBLE_DEVICES=$2; steps=${3:-$STEPS}; shift $(( $# < 3 ? $# : 3 ))
"${POLICY_PY:-python}" -W ignore policy/_lerobot/train.py --dataset.repo_id="biocasa/$task" --dataset.root="data/lerobot/$task" --policy.device=cuda --policy.push_to_hub=false \
  --output_dir="policy/$NAME/checkpoints/$task" --steps="$steps" --save_freq=20000 --trackio.enable=false "${ARGS[@]}" "$@"
