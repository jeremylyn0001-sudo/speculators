"""Capture offline EAGLE-4 training examples from the pinned local Qwen3-8B."""

import json
import logging
import sys
from pathlib import Path

import torch
from datasets import Dataset
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYER_IDS = (2, 18, 33)
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SAMPLE_LEN = 64
logger = logging.getLogger(__name__)
TOPICS = (
    "rain",
    "seeds",
    "rivers",
    "waves",
    "orbits",
    "soil",
    "trees",
    "weather",
    "salt",
    "ice",
    "wind",
    "stars",
)


def collect(model_path: Path, output: Path) -> None:
    index_name = "model.safetensors.index.json"
    index = json.loads((model_path / index_name).read_text())
    download = model_path / ".cache/huggingface/download"
    for name in {
        "config.json",
        "tokenizer.json",
        index_name,
        *index["weight_map"].values(),
    }:
        revision = (download / f"{name}.metadata").read_text().splitlines()[0]
        if not (model_path / name).is_file() or revision != MODEL_REVISION:
            raise ValueError(f"Missing or unexpected Qwen3-8B asset: {name}")
    logger.info("Qwen/Qwen3-8B revision: %s", MODEL_REVISION)

    device = torch.accelerator.current_accelerator(check_available=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        )
        .to(device)
        .eval()
    )
    captured: dict[int | str, torch.Tensor] = {}

    def capture(key: int | str):
        def hook(_module, args):
            captured[key] = args[0][0].detach().cpu()

        return hook

    handles = [
        model.model.layers[i].register_forward_pre_hook(capture(i)) for i in LAYER_IDS
    ]
    handles.append(model.model.norm.register_forward_pre_hook(capture("final")))
    hidden_dir = output / "hs"
    hidden_dir.mkdir()
    rows = []
    for i, topic in enumerate(TOPICS):
        prompt = (
            f"Write a beginner-friendly lesson about {topic} for a science class. "
            "Start by defining the topic in everyday language. Describe what a student "
            "might observe outside on a clear morning or after a storm. Compare two "
            "concrete examples, explain how they change over the course of a week, "
            "and suggest a small observation that students can make safely at home. "
            "For each example, distinguish what you saw directly from what "
            "you inferred. "
            "End with a question the class could investigate together tomorrow."
        )
        ids = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=SAMPLE_LEN
        ).input_ids
        if ids.shape[1] != SAMPLE_LEN:
            raise ValueError(
                f"Sample {i} has {ids.shape[1]} tokens, expected {SAMPLE_LEN}"
            )
        captured.clear()
        with torch.inference_mode():
            model.model(ids.to(device), use_cache=False)
        hidden = torch.stack([captured[key] for key in (*LAYER_IDS, "final")], dim=1)
        if hidden.shape != (SAMPLE_LEN, len(LAYER_IDS) + 1, model.config.hidden_size):
            raise ValueError(f"Unexpected sample {i} shape: {hidden.shape}")
        if not torch.isfinite(hidden).all():
            raise ValueError(f"Non-finite hidden states in sample {i}")
        save_file(
            {
                "hidden_states": hidden,
                "token_ids": ids[0],
                "layer_ids": torch.tensor([*LAYER_IDS, len(model.model.layers)]),
            },
            hidden_dir / f"hs_{i}.safetensors",
        )
        rows.append(
            {
                "input_ids": ids[0].tolist(),
                "seq_len": SAMPLE_LEN,
                "loss_mask": [True] * SAMPLE_LEN,
            }
        )
    for handle in handles:
        handle.remove()
    Dataset.from_list(rows).with_format("torch").save_to_disk(output / "data")
    logger.info(
        "Captured %s samples of %s tokens; layers=%s",
        len(rows),
        SAMPLE_LEN,
        LAYER_IDS,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
