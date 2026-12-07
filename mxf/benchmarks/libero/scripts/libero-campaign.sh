#!/usr/bin/env bash
# One serial policy stream per suite. Each suite starts a fresh seeded worker.
set -euo pipefail
script=$(realpath -- "${BASH_SOURCE[0]}")
cd -- "$(dirname -- "$script")/../../../.."
scenes=${1:?Pass the prepared four-suite export root}
output=${2:?Pass the output root}
gpu=${3:?Pass the policy GPU index}
shift 3
if (( $# == 0 )); then
    set -- libero_spatial libero_object libero_goal libero_10
fi
export WGPU_BACKEND=vulkan OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$output"
for suite in "$@"; do
    .runtime/envs/motrix/bin/python -m mxf.benchmarks.libero.evaluation --engine motrixsim --suite "$suite" --scenes "$scenes/$suite" \
        --tasks {0..9} --episodes 50 --episodes-per-process "${MXF_EPISODES_PER_PROCESS:-3}" --gpu "$gpu" --compact --no-video --output "$output/$suite" \
        > "$output/$suite.log" 2>&1
done
