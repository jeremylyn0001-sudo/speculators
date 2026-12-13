#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}
REPO=$(realpath "${REPO:?Set REPO to the tested Speculators checkout}")
MODEL=$(realpath "${MODEL:?Set MODEL to the local Qwen3-8B directory}")
HEAD_SHA=be2085121bd8b95a569742c607915717e0eba770

unset PYTHONPATH TORCH_COMPILE_DISABLE
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd "$REPO"
[[ $(git rev-parse HEAD) == "$HEAD_SHA" ]] || { echo "Expected $HEAD_SHA" >&2; exit 1; }
[[ -z $(git status --porcelain) ]] || { echo "Use a clean checkout" >&2; exit 1; }
"$PYTHON" - <<'PY'
import sys

import torch
import transformers

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    sys.exit("The default-backend smoke test requires a BF16-capable CUDA GPU.")
print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, "
      f"Transformers {transformers.__version__}, CUDA {torch.version.cuda}")
PY

RUN=$(mktemp -d "${OUT_ROOT:-$HERE}/default.XXXXXX")
printf 'Run directory: %s\n' "$RUN"
exec > >(tee "$RUN/run.log") 2>&1
trap 'status=$?; printf "exit_code=%s\n" "$status" > "$RUN/exit-status.txt"' EXIT
"$PYTHON" -m pip freeze > "$RUN/requirements-lock.txt"
timeout --kill-after=30s 20m "$PYTHON" "$HERE/collect.py" "$MODEL" "$RUN" \
    2>&1 | tee "$RUN/hidden-states.log"
timeout --kill-after=30s 20m "$PYTHON" -m speculators.train \
    --speculator-type eagle4 --verifier-name-or-path "$MODEL" \
    --target-layer-ids 2 18 33 --data-path "$RUN/data" \
    --hidden-states-path "$RUN/hs" --on-missing raise --total-seq-len 128 \
    --ttt-steps 3 --num-workers 0 --train-data-ratio 0.75 \
    --hidden-states-dtype bfloat16 --epochs 1 --max-steps 2 \
    --scheduler-type none --log-freq 1 --save-path "$RUN/default" \
    2>&1 | tee "$RUN/train.log"
grep -q "draft_attn_impl='simple_flex_attention'" "$RUN/train.log"
grep -q "loss_implementation='fused'" "$RUN/train.log"
EXPECTED_WORLD_SIZE=1 EXPECTED_ATTENTION=simple_flex_attention \
    "$PYTHON" "$HERE/check_checkpoint.py" "$RUN/default/0" \
    2>&1 | tee "$RUN/check.log"
printf 'Qwen3-8B default Flex Attention + fused loss smoke: PASS\n' \
    | tee "$RUN/result.txt"
