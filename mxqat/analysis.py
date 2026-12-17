"""Post-hoc analyses that need only a trained checkpoint (no retraining)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import mx_layers
from .mx import CONVERSIONS, fake_quantize
from .train import evaluate


@torch.no_grad()
def weight_error(model: nn.Module, mode: str, rule: str = "round") -> dict[str, float]:
    """Relative RMS error ||Q(w) - w|| / ||w|| per quantized conv layer."""
    out = {}
    for name, m in mx_layers(model):
        w = m.weight.detach()
        out[name] = ((fake_quantize(w, mode, rule) - w).norm() / w.norm()).item()
    return out


def conversion_ablation(model: nn.Module, loader, device="cpu", rules=None,
                        max_batches=None) -> dict[str, float]:
    """Accuracy of the derived MXINT4 view under each MXINT8 -> MXINT4 rule."""
    return {rule: evaluate(model, loader, device, "mx8to4", rule, max_batches=max_batches)
            for rule in (rules or CONVERSIONS)}


def layer_sensitivity(model: nn.Module, loader, device="cpu", base: str = "mx8",
                      probe: str = "mx8to4", rule: str = "round",
                      max_batches=None) -> dict[str, float]:
    """Accuracy when only one layer is switched from ``base`` to ``probe``.

    Points to the layers that should stay at 8 bits in a mixed-precision
    deployment.
    """
    names = [n for n, _ in mx_layers(model)]
    result = {"(none)": evaluate(model, loader, device, base, rule, max_batches=max_batches)}
    for name in names:
        result[name] = evaluate(model, loader, device, base, rule, layers={name: probe},
                                max_batches=max_batches)
    result["(all)"] = evaluate(model, loader, device, probe, rule, max_batches=max_batches)
    return result
