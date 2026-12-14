# EAGLE-4 Stage 1 validation — PR #1548

[PR #1548](https://github.com/vllm-project/speculators/pull/1548) · [Tested source](https://github.com/jeremylyn0001-sudo/speculators/tree/0e060ed2802a520f913f9b68a64f5a2059b61068) · December 14, 2026

**82 tests passed on a CUDA host.** Qwen3-8B also completed offline training, validation, checkpoint reload and a second optimizer step after restart under both DDP and FSDP2. These are functional checks on synthetic prompts, not convergence or serving benchmarks.

The Qwen3-8B experiments used `f3d43a0`. Since then, the branch has picked up upstream DFlash changes, trimmed tests and added comments. The 45 unit tests include 17 training-schema cases outside the previous 67-test selection.

## Why test EAGLE-3 for an EAGLE-4 change?

EAGLE-4 reuses the EAGLE-3 training loop. This PR changes how that loop aligns teacher targets, masks document boundaries across TTT steps and reports metrics. We therefore tested **backward compatibility with existing EAGLE-3 training**, not just the new EAGLE-4 path. This is not a claim that the two checkpoint formats are interchangeable.

The quickest check runs the same two-document example through `Eagle3DraftModel` and `Eagle4DraftModel` separately. For each model it compares packed vs. independent first-step logits, summed loss and every reported metric. The expected supervised counts are 9, 7 and 5 across three TTT steps. Packed document IDs stay on CPU while the model runs on CUDA.

## Reviewer quick start

Use Linux with Bash, a CUDA-enabled project test environment and Python 3.12. The first two modes require one GPU but **no Qwen download**. The script imports this checkout's `src` and rejects CPU fallback.

```bash
git clone --depth 1 --branch repro/eagle4-pr1548-0e060ed https://github.com/jeremylyn0001-sudo/speculators.git speculators-review
cd speculators-review
bash repro/eagle4-pr1548/review.sh compat      # 2 cases, included in the 82 below
bash repro/eagle4-pr1548/review.sh regression  # 45 unit + 37 integration cases
```

Optional two-GPU checks: use a local Qwen3-8B snapshot at the revision below, including its Hugging Face `.cache/huggingface/download` metadata. Set `TMPDIR` to a writable directory with at least 10 GiB free per run. Each invocation creates a fresh directory, captures 12 prompts, trains one epoch, restarts to finish epoch two, and checks the saved states and reloaded weights. Logs and checkpoints stay in the printed directory. Pick one mode or run each separately.

```bash
export MODEL=/absolute/path/to/Qwen3-8B
bash repro/eagle4-pr1548/review.sh ddp
bash repro/eagle4-pr1548/review.sh fsdp
bash repro/eagle4-pr1548/review.sh eager
```

The 512-token and rounding controls below are additional experiments, not part of these commands.

## CUDA regression tests

| Selection | Result | What it checks |
| --- | ---: | --- |
| EAGLE-4, EAGLE-3 metrics and training schema | 45 passed | Packed vs. separate documents, CPU document IDs with CUDA inputs, chunked vs. dense loss and gradients, TTT alignment, configuration and checkpoint round trips |
| EAGLE-3 forward and normalization integration tests | 37 passed, 58 deselected | Forward/backward, reduced vocabulary, attention backends, TTT depths and normalization variants |

Before the fix, both EAGLE-3 and EAGLE-4 failed the packed-document case when document IDs stayed on CPU. The shared forward now moves IDs once for both attention and TTT boundary masks.

## Offline Qwen3-8B runs

Two RTX PRO 6000 Blackwell GPUs, PyTorch 2.12.1+cu130, Transformers 5.25.0, BF16, seed 42 and three TTT steps. We captured 12 synthetic prompts of 64 tokens each from Qwen3-8B (`b968826d9c46dd6066d109eabc6255188de91218`), using layers 2, 18 and 33 plus the final verifier state. Each restart used the original save directory. The first three runs used 256 tokens per rank and one optimizer step per epoch.

| Configuration | First validation loss | After restart | Result |
| --- | ---: | ---: | --- |
| DDP, Flex Attention, fused loss, no scheduler | 7.302766 | 4.857864 | Passed |
| FSDP2, Flex Attention, fused loss, no scheduler | 7.306243 | 4.875506 | Passed |
| DDP, eager attention and loss, compilation off, linear scheduler | 7.306353 | 5.106102 | Passed |
| DDP, 512 tokens, two accumulation microbatches, one loader worker, linear scheduler | 7.392113 | Not run | Passed |

The 512-token check reused 24 earlier samples to exercise multiple scoring chunks. All four final checkpoints reloaded with all 17 saved tensors matching. We checked finite validation metrics and frozen embedding, LM heads and verifier norm. On restart, the global step advanced from 1 to 2 and the FC weights changed. [Recorded states and validation metrics](evidence/)

## Resume precision

Resume works, but **does not reproduce uninterrupted FP32 training state bit for bit**. The no-scheduler DDP runs matched at step 1. At step 2, validation loss was 4.746009 uninterrupted vs. 4.857864 after restart. The shared checkpointer saves floating-point model and optimizer state in BF16. Rounding those tensors through BF16 between epochs without restarting reproduced the resumed run exactly: all 17 saved tensors, optimizer state, training state and validation metrics matched. [Comparison](evidence/rounding.txt)

## Earlier runs

The previous 145-test CUDA run and 102-step DDP stability run predate the document-ID fix. Their coverage overlaps the current selection; the counts are not additive. The [earlier reproduction kit](https://github.com/jeremylyn0001-sudo/speculators/tree/075b152bd1e9a932a0c2f159d047a92e5e4375be/repro/eagle4-pr1548) targets an older checkout, not the runs above.
