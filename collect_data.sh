#!/bin/bash
# bash collect_data.sh TASK|all CONFIG [more options of scripts/collect_data.py]     e.g. bash collect_data.sh make_medium demo_small
set -euo pipefail
cd "$(dirname "$0")"
export MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1
"${SIM_PY:-python}" -W ignore scripts/collect_data.py "$@"
