# EAGLE-4 Stage 1: two-GPU smoke test

[PR #1548](https://github.com/vllm-project/speculators/pull/1548) · [tested code](https://github.com/jeremylyn0001-sudo/speculators/commit/29b3ddedb595336b3e12c7d21f16e4388c0495cd) · [run summary](evidence/summary.txt) · [pytest log](evidence/gpu-unit-tests.log)

At `29b3dde`, 46 tests passed on CPU and 46 on CUDA, including the shared `shift_batch` test. Both two-rank runs completed two optimizer updates, validation, checkpoint save and reload. Both validation losses matched the earlier run. The linked logs and `evidence/` files are the original `46698f9` records (47 CUDA tests before test consolidation).

| Mode | Validation loss | Recorded evidence |
| --- | ---: | --- |
| DDP | 4.683902 | [command and config](evidence/ddp) · [metrics](evidence/ddp/0/val_metrics.json) |
| FSDP2 (`--fsdp-shard`) | 4.656246 | [command and config](evidence/fsdp) · [metrics](evidence/fsdp/0/val_metrics.json) |

These losses are observations, not acceptance thresholds or a comparison of model quality. This smoke test does not establish convergence, optimizer resume, compiled distributed training, long-context behavior or inference acceptance rates.

## Reproduce

Use Linux, Bash, GNU coreutils, Git, Python 3.12 and two BF16-capable CUDA GPUs with NCCL. The original `46698f9` run used two RTX 5090s, driver 580.76.05, Python 3.12.3, PyTorch 2.12.1+cu130 and Transformers 5.25.0. The `29b3dde` rerun used driver 595.71.05 with the same GPUs and package versions. Allow space for the verifier, environment and two checkpoints. Start in an empty directory. The harness lives on a separate branch; extract it **outside** the source checkout before checking out the tested commit.

```bash
set -euo pipefail
git clone --depth 2 --single-branch --branch repro/eagle4-pr1548-29b3dde --no-checkout https://github.com/jeremylyn0001-sudo/speculators.git src
git -C src archive HEAD repro/eagle4-pr1548 | tar -xf -
git -C src checkout --detach 29b3ddedb595336b3e12c7d21f16e4388c0495cd
export REPO="$PWD/src" MODEL="$PWD/Qwen3-8B" KIT="$PWD/repro/eagle4-pr1548"
python3.12 -m venv .venv
source .venv/bin/activate
# Use the local editable projects rather than the two VCS entries in pip freeze.
grep -v '^-e ' "$KIT/evidence/requirements-lock.txt" > packages.txt
python -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu130 -r packages.txt
python -m pip install --no-deps -e "$REPO/hs_connectors" -e "$REPO"
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir "$MODEL"
bash "$KIT/gpu-unit-tests.sh"
bash "$KIT/run.sh"
```

The install commands reconstruct the recorded environment; a clean-room install has not been verified. The run did not use torchaudio or vLLM. If the weights already exist, set `MODEL` to the pinned local directory and skip the download. Keep the `.cache/huggingface/download` metadata: the collector checks the revision of the index, indexed shards, config and tokenizer. The scripts run offline after setup. `run.sh` creates a fresh `run.*` under `KIT` or an existing `OUT_ROOT` and refuses a dirty or mismatched checkout.

## What the scripts check

- [Collection](collect.py): 12 synthetic prompts, 64 tokens each, processed by real Qwen3-8B weights. Transformers hooks capture the inputs to layers 2, 18 and 33 and the final norm. No external dataset or vLLM server is needed.
- [Training](run.sh): same hidden states, 75/25 split, packed length 128, three TTT steps, BF16, eager attention and loss, `TORCH_COMPILE_DISABLE=1`. [Unit tests](gpu-unit-tests.sh) run with that override unset.
- [Reload](check_checkpoint.py): check world size, optimizer steps, finite validation loss, presence of optimizer state, EAGLE-4 defaults and exact equality of the saved and reloaded FC weight at the loaded dtype. This is not an all-parameter comparison between DDP and FSDP.

[Provenance](evidence): base and head, package snapshot, selected log lines, pytest output, both resolved configs, training commands, clean-tree patches, training states and validation metrics. Machine paths in the records were replaced with `${REPO}`, `${MODEL}`, `${RUN}` and `${VENV}`. Use the launchers rather than executing the recorded worker argv. The Python scripts are unchanged from the final run; shell wrappers were adapted for portable paths and log capture. Weights, checkpoints and hidden states are not distributed.

Codex assisted with the validation scripts, test execution and preparation of these records.
