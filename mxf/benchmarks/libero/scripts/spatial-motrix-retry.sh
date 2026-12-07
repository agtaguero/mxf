#!/usr/bin/env bash
set -euo pipefail
script=$(realpath -- "${BASH_SOURCE[0]}")
cd -- "$(dirname -- "$script")/../../../.."

reference=${1:?Pass the full MuJoCo run directory}
root=${2:?Pass a new directory for the MotrixSim retry}
python="$PWD/.runtime/envs/motrix/bin/python"
export PYTHONDONTWRITEBYTECODE=1
export WGPU_BACKEND="${WGPU_BACKEND:-vulkan}"
gpu=()
if [[ -n ${MXF_MOTRIX_GPU:-} ]]; then gpu=(--gpu "$MXF_MOTRIX_GPU"); fi

mkdir -p "$(dirname "$root")"
mkdir "$root"
printf '%s\n' "$$" >"$root/pid"
child=
finish() {
    status=$?
    if [[ -n "$child" ]]; then
        kill "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    printf '%s\n' "$status" >"$root/exit-code"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

"$python" -m mxf.benchmarks.libero.evaluation --engine motrixsim \
    --scenes "$reference" --wait-for-scenes 240 --tasks {0..9} \
    --episodes 50 "${gpu[@]}" --output "$root/motrixsim" \
    >"$root/motrixsim.log" 2>&1 &
child=$!
wait "$child"
child=
python3 -m mxf.benchmarks.libero.comparison "$reference" "$root/motrixsim" --output "$root/comparison.json"
"$python" -m mxf.benchmarks.libero.diagnostics.audit "$reference" "$root/motrixsim" --output "$root/evidence"
