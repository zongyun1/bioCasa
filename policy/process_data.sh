#!/bin/bash
# bash policy/process_data.sh TASK CONFIG [JOBS]     data/CONFIG/episodes -> data/lerobot/TASK, the training data of every policy
set -euo pipefail
cd "$(dirname "$0")/.."
task=$1; config=$2; jobs=${3:-3}
"${SIM_PY:-python}" -W ignore scripts/export_lerobot.py --check "$jobs" --data "data/$config" --tasks "$task"
"${POLICY_PY:-python}" -W ignore scripts/export_lerobot.py --data "data/$config" --tasks "$task"
