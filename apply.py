"""Install a saved seed-194 update on the frozen BF16 recipient for inference."""

from pathlib import Path
import torch


@torch.no_grad()
def apply(model, donor="Qwen", mode="hidden", gain=1.0):
    if donor not in ("Qwen", "SmolLM2") or mode not in ("hidden", "given"):
        raise ValueError("Unsupported model or mapping")
    state = torch.load(
        Path(__file__).with_name(f"{donor}_{mode}.pt"),
        map_location="cpu",
        weights_only=True,
    )
    w = model.model.layers[-1].mlp.down_proj.weight
    left = state["left"].to(w.device)
    right = state["right"].to(w.device)
    if w.shape != (right.shape[0], left.shape[0]):
        raise ValueError(f"Load the recipient checkpoint {state['models'][1]} first.")
    original = w.detach().clone()
    w.copy_(w.float() + ((left * gain) @ right.T).T)
    return original
