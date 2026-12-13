"""Check that a two-rank Stage 1 run trained, validated, and saved a draft."""

import json
import logging
import math
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from speculators import SpeculatorModel
from speculators.models.eagle4 import Eagle4DraftModel

WORLD_SIZE = int(os.environ.get("EXPECTED_WORLD_SIZE", "2"))
EXPECTED_STEPS = 2
SLIDING_WINDOW = 4096
logger = logging.getLogger(__name__)


def check_checkpoint(checkpoint: Path) -> None:
    state = json.loads((checkpoint / "training_state.json").read_text())
    metrics = json.loads((checkpoint / "val_metrics.json").read_text())
    command = (checkpoint / "train_command.txt").read_text()
    if state["global_step"] != EXPECTED_STEPS or (
        f"# World size: {WORLD_SIZE}" not in command.splitlines()
    ):
        raise ValueError(f"Expected two optimizer steps on two ranks: {state}")
    if not math.isfinite(metrics["loss_epoch"]):
        raise ValueError(f"Non-finite validation loss: {metrics['loss_epoch']}")
    if not (checkpoint / "optimizer_state_dict.pt").is_file():
        raise FileNotFoundError("Missing optimizer state")

    model = SpeculatorModel.from_pretrained(checkpoint, local_files_only=True)
    config = model.config
    if not (
        isinstance(model, Eagle4DraftModel)
        and config.speculators_config.algorithm == "eagle4"
        and config.fc_norm
        and config.norm_output
        and not config.norm_before_residual
        and config.draft_vocab_size == config.target_vocab_size
        and config.transformer_layer_config.sliding_window == SLIDING_WINDOW
    ):
        raise ValueError(f"Unexpected Stage 1 checkpoint configuration: {checkpoint}")
    expected_attention = os.environ.get("EXPECTED_ATTENTION")
    if expected_attention and (
        config.transformer_layer_config._attn_implementation != expected_attention
    ):
        raise ValueError(f"Unexpected draft attention backend: {expected_attention}")

    with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
        fc = weights.get_tensor("fc.weight")
        torch.testing.assert_close(
            model.fc.weight, fc.to(model.fc.weight.dtype), rtol=0, atol=0
        )
    logger.info(
        "Reload OK; optimizer steps=%s; validation loss=%.6f",
        state["global_step"],
        metrics["loss_epoch"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    check_checkpoint(Path(sys.argv[1]))
