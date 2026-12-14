#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
cd "$kit/../.."
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO OMP_NUM_THREADS=2
unset TORCH_COMPILE_DISABLE PYTHONOPTIMIZE
mode=${1:-compat}
case "$mode" in
  compat|regression) devices=1 ;;
  ddp|fsdp|eager) devices=2 ;;
  *) echo 'Usage: bash review.sh [compat|regression|ddp|fsdp|eager]' >&2; exit 2 ;;
esac
python -c 'import sys, torch; sys.exit(0 if torch.cuda.device_count() >= int(sys.argv[1]) else "Not enough visible CUDA devices")' "$devices"
if [[ $mode == compat ]]; then
  exec python -m pytest -o addopts= -q -v \
    tests/unit/models/test_eagle4.py::test_packed_ttt_matches_separate_documents
fi
if [[ $mode == regression ]]; then
  python -m pytest -o addopts= -q tests/unit/models/test_eagle4.py tests/unit/models/test_eagle3_metrics.py tests/unit/train/config/test_schema.py
  exec python -m pytest -o addopts= -q tests/integration/models/test_model_forward.py \
    -k 'eagle3 or TestNormOutputParams'
fi
: "${MODEL:?Set MODEL to the local Qwen3-8B directory}"
work=$(mktemp -d "${TMPDIR:-/tmp}/eagle4-$mode.XXXXXX")
echo "Run directory: $work"
python "$kit/collect.py" "$MODEL" "$work"
extra=(--scheduler-type none)
case "$mode" in
  fsdp) extra+=(--fsdp-shard) ;;
  eager) export TORCH_COMPILE_DISABLE=1
    extra=(--draft-attn-impl eager --loss-implementation eager --scheduler-type linear --scheduler-total-steps 8) ;;
esac
for epochs in 1 2; do
  python -m torch.distributed.run --standalone --nproc-per-node=2 --module speculators.train \
    --speculator-type eagle4 --verifier-name-or-path "$MODEL" --target-layer-ids 2 18 33 \
    --data-path "$work/data" --hidden-states-path "$work/hs" --on-missing raise \
    --total-seq-len 256 --ttt-steps 3 --num-workers 0 --train-data-ratio 0.75 \
    --hidden-states-dtype bfloat16 --epochs "$epochs" --log-freq 1 \
    --save-path "$work/out" "${extra[@]}" 2>&1 | tee "$work/epoch-$epochs.log"
done
python "$kit/verify.py" "$work/out"
