#!/usr/bin/env bash
set -euo pipefail
cd "${REPO:?Set REPO to the tested Speculators checkout}"
[[ $(git rev-parse HEAD) == 46698f9f17af2af8e29c16c77c403c2d7b9c2ae9 ]]
unset PYTHONPATH
unset TORCH_COMPILE_DISABLE
export OMP_NUM_THREADS=2 USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
"${PYTHON:-python}" -m pytest \
    -o addopts= -q \
    tests/unit/models/test_eagle4.py \
    tests/unit/train/config/test_schema.py
