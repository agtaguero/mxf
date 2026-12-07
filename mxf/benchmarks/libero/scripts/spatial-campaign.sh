#!/usr/bin/env bash
set -euo pipefail
script=$(realpath -- "${BASH_SOURCE[0]}")
cd -- "$(dirname -- "$script")/../../../.."

root=${1:?Pass a new path for the campaign}
reference_python=".runtime/envs/libero/bin/python"
motrix_python="$PWD/.runtime/envs/motrix/bin/python"
export PYTHONDONTWRITEBYTECODE=1
if [[ -n ${MXF_MUJOCO_EGL_DEVICE:-} ]]; then
    export MUJOCO_EGL_DEVICE_ID="$MXF_MUJOCO_EGL_DEVICE"
fi
reference_gpu=()
motrix_gpu=()
if [[ -n ${MXF_REFERENCE_GPU:-} ]]; then reference_gpu=(--gpu "$MXF_REFERENCE_GPU"); fi
if [[ -n ${MXF_MOTRIX_GPU:-} ]]; then motrix_gpu=(--gpu "$MXF_MOTRIX_GPU"); fi

mkdir -p "$(dirname "$root")"
mkdir "$root"
printf '%s\n' "$$" >"$root/pid"
child=
finish() {
    status=$?
    if [[ -n $child ]]; then
        kill "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    printf '%s\n' "$status" >"$root/exit-code"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

run_worker() {
    "$@" &
    child=$!
    wait "$child"
    child=
}

run_pair() {
    local phase=$1 episodes=$2
    shift 2
    local output="$root/$phase"
    mkdir "$output"
    printf '%s\n' "$phase" >"$root/phase"
    run_worker "$reference_python" -m mxf.benchmarks.libero.evaluation --tasks "$@" \
        --episodes "$episodes" "${reference_gpu[@]}" --output "$output/mujoco" >"$output/mujoco.log" 2>&1
    WGPU_BACKEND="${WGPU_BACKEND:-vulkan}" \
    run_worker "$motrix_python" -m mxf.benchmarks.libero.evaluation --engine motrixsim \
        --scenes "$output/mujoco" --tasks "$@" --episodes "$episodes" "${motrix_gpu[@]}" \
        --output "$output/motrixsim" >"$output/motrixsim.log" 2>&1
    python3 -m mxf.benchmarks.libero.comparison "$output/mujoco" "$output/motrixsim" --output "$output/comparison.json"
    "$motrix_python" -m mxf.benchmarks.libero.diagnostics.audit "$output/mujoco" "$output/motrixsim" --output "$output/evidence"
    python3 - "$output/comparison.json" "$episodes" "$#" <<'PY'
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
if not data["complete"] or data["pairs"] != int(sys.argv[2]) * int(sys.argv[3]):
    raise SystemExit("Incomplete paired comparison")
PY
}

run_pair pilot 20 1 2 8
run_pair spatial 50 {0..9}
printf '%s\n' complete >"$root/phase"
