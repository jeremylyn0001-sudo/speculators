#!/usr/bin/env bash
set -euo pipefail
cd "${REPO:?Set REPO to the tested Speculators checkout}"
[[ $(git rev-parse HEAD) == ae85943ef0413e12a2b33108e3da0199a3729e40 ]]
unset PYTHONPATH
unset TORCH_COMPILE_DISABLE
export OMP_NUM_THREADS=2 USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
"${PYTHON:-python}" -m pytest \
    -o addopts= -q \
    tests/unit/models/test_eagle4.py \
    tests/unit/train/config/test_schema.py \
    tests/unit/train/test_data.py::test_shift_batch
