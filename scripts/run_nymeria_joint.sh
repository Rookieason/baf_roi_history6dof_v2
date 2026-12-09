#!/usr/bin/env bash
# Code lives in the repo; every generated artifact lives under Eason.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${JOINT_PYTHON:-/home/tonic/Jupyter/envs/nstc/bin/python}"
output_root="/home/tonic/Projects/NSTC/EXTRA-DISC/Eason"
stage="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi
output="${JOINT_OUTPUT:-${output_root}/nymeria_joint_$(date -u +%Y%m%dT%H%M%SZ)}"
cd -- "$repo"
"$python_bin" -B -c 'import sys; from baf_roi_joint.common import output_path; output_path(sys.argv[1])' "$output"
mkdir -p -- "$output"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$output/matplotlib"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
exec "$python_bin" -B -u -m baf_roi_joint "$stage" --output "$output" "$@"
