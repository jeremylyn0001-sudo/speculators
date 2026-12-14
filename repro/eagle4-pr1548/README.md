# EAGLE-4 Stage 1 validation — PR #1548

[PR #1548](https://github.com/vllm-project/speculators/pull/1548) · [Tested source](https://github.com/jeremylyn0001-sudo/speculators/tree/f3d43a0bcc57d945b7e399be8bef4d992c607b9d) · December 14, 2026

**67 CUDA tests passed.** Qwen3-8B also completed offline training, validation, checkpoint reload and a second optimizer step after restart under both DDP and FSDP2. These are functional checks on synthetic prompts, not convergence or serving benchmarks.

The tested source tree is identical to `cc35595`; only the commit messages changed.

## CUDA regression tests

| Selection | Result | What it checks |
| --- | ---: | --- |
| EAGLE-4 unit tests and EAGLE-3 metrics | 30 passed | Packed vs. separate documents, CPU document IDs with CUDA inputs, chunked vs. dense loss and gradients, TTT alignment, configuration and checkpoint round trips |
| EAGLE-3 forward and normalization integration tests | 37 passed, 58 deselected | Forward/backward, reduced vocabulary, attention backends, TTT depths and normalization variants |

Before the fix, both EAGLE-3 and EAGLE-4 failed the packed-document case when document IDs stayed on CPU. The shared forward now moves IDs once for both attention and TTT boundary masks.

Run from the source checkout with CUDA and the project test dependencies installed:

```bash
python -m pytest -o addopts= -q tests/unit/models/test_eagle4.py tests/unit/models/test_eagle3_metrics.py
python -m pytest -o addopts= -q tests/integration/models/test_model_forward.py -k 'eagle3 or TestNormOutputParams'
```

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
