"""Check the two epochs produced by review.sh."""

import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from speculators import SpeculatorModel
from speculators.models.eagle4 import Eagle4DraftModel

root = Path(sys.argv[1])
previous = None
for epoch in (0, 1):
    checkpoint = root / str(epoch)
    state = json.loads((checkpoint / "training_state.json").read_text())
    metrics = json.loads((checkpoint / "val_metrics.json").read_text())
    assert state["epoch"] == epoch and state["global_step"] == epoch + 1, state
    assert math.isfinite(metrics["loss_epoch"])
    assert all(map(math.isfinite, metrics.values()))
    assert (checkpoint / "optimizer_state_dict.pt").stat().st_size > 0
    with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
        fc = weights.get_tensor("fc.weight")
        assert torch.isfinite(fc).all()
        if previous is not None:
            assert not torch.equal(previous, fc), "FC weights did not update"
        previous = fc.clone()
    print(epoch, state["global_step"], metrics["loss_epoch"])

model = SpeculatorModel.from_pretrained(checkpoint, local_files_only=True, dtype=torch.bfloat16)
assert isinstance(model, Eagle4DraftModel)
assert model.config.draft_vocab_size == model.config.target_vocab_size
with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
    assert len(weights.keys()) == 17
    for name in weights.keys():
        loaded = model.state_dict()[name]
        assert torch.equal(weights.get_tensor(name).to(loaded.dtype), loaded), name
for layer in (model.embed_tokens, model.lm_head, model.verifier_lm_head, model.verifier_norm):
    assert not any(p.requires_grad for p in layer.parameters())
print("Verified resume, FC update, 17 saved tensors and frozen parameters.")
