#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}
REPO=$(realpath "${REPO:?Set REPO to the tested Speculators checkout}")
MODEL=$(realpath "${MODEL:?Set MODEL to the local Qwen3-8B directory}")
HEAD_SHA=46698f9f17af2af8e29c16c77c403c2d7b9c2ae9
BASE_SHA=d8b27e270895cc40beed69dc43089961906ea19c

unset PYTHONPATH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
export TORCH_COMPILE_DISABLE=1
cd "$REPO"
[[ $(git rev-parse HEAD) == "$HEAD_SHA" ]] || { echo "Expected $HEAD_SHA" >&2; exit 1; }
[[ -z $(git status --porcelain) ]] || { echo "Use a clean checkout" >&2; exit 1; }
"$PYTHON" - <<'PY'
from pathlib import Path
import sys

import torch
import transformers

import speculators

if not Path(speculators.__file__).resolve().is_relative_to(Path.cwd()):
    sys.exit("The environment must use the pinned Speculators checkout.")
if torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available():
    sys.exit("DDP/FSDP smoke requires at least two CUDA GPUs and NCCL.")
for index in range(2):
    with torch.cuda.device(index):
        if not torch.cuda.is_bf16_supported():
            sys.exit(f"GPU {index} does not support bfloat16.")
print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, "
      f"Transformers {transformers.__version__}, CUDA {torch.version.cuda}")
PY

RUN=$(mktemp -d "${OUT_ROOT:-$HERE}/run.XXXXXX")
printf 'Run directory: %s\n' "$RUN"
exec > >(tee "$RUN/run.log") 2>&1
trap 'status=$?; printf "exit_code=%s\n" "$status" > "$RUN/exit-status.txt"' EXIT
printf 'base=%s\nhead=%s\nworktree=clean\n' "$BASE_SHA" "$HEAD_SHA" | tee "$RUN/git.txt"
nvidia-smi | tee "$RUN/nvidia-smi.txt"
"$PYTHON" -m pip freeze > "$RUN/requirements-lock.txt"
timeout --kill-after=30s 20m "$PYTHON" "$HERE/collect.py" "$MODEL" "$RUN" \
    2>&1 | tee "$RUN/hidden-states.log"

common=(
    --speculator-type eagle4 --verifier-name-or-path "$MODEL" --target-layer-ids 2 18 33
    --data-path "$RUN/data" --hidden-states-path "$RUN/hs" --on-missing raise
    --total-seq-len 128 --ttt-steps 3 --num-workers 0 --train-data-ratio 0.75
    --draft-attn-impl eager --loss-implementation eager --hidden-states-dtype bfloat16
    --epochs 1 --max-steps 2 --scheduler-type none --log-freq 1
)

for mode in ddp fsdp; do
    flags=()
    if [[ $mode == fsdp ]]; then
        flags+=(--fsdp-shard)
    fi
    timeout --kill-after=30s 15m "$PYTHON" -m torch.distributed.run \
        --standalone --nproc-per-node=2 --module speculators.train \
        "${common[@]}" "${flags[@]}" --save-path "$RUN/$mode" \
        2>&1 | tee "$RUN/$mode.log"
    "$PYTHON" "$HERE/check_checkpoint.py" "$RUN/$mode/0" 2>&1 | tee "$RUN/$mode-check.log"
done
printf '2-GPU Stage 1 DDP and FSDP: PASS\n' | tee "$RUN/result.txt"
