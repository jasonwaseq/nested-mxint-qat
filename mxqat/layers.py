"""Drop-in replacements for ``nn.Conv2d``.

Both layers keep ``nn.Conv2d``'s parameters (``weight``, ``bias``) and state
dict keys, so checkpoints move freely between plain, quantized and noisy
models.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mx import MODES, ste_quantize


class MXConv2d(nn.Conv2d):
    """Conv2d whose weights are fake-quantized on every forward pass.

    The float master weights are what the optimizer updates; the forward pass
    (training *and* inference) sees the quantized values, and gradients reach
    the master weights through a straight-through estimator.
    """

    def __init__(self, *args, mode: str = "fp", rule: str = "round", **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = mode
        self.rule = rule

    def quantized_weight(self) -> torch.Tensor:
        return ste_quantize(self.weight, self.mode, self.rule)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(x, self.quantized_weight(), self.bias)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, mode={self.mode}, rule={self.rule}"


class NoisyConv2d(nn.Conv2d):
    """Conv2d that adds zero-mean Gaussian noise to its *input* activations.

    A cheap stand-in for analog / in-memory compute, where the values seen by
    the MAC array are perturbed. Noise is applied in eval mode too, so the
    model is always evaluated under the same conditions it would face on
    noisy hardware.
    """

    def __init__(self, *args, noise_std: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.noise_std = noise_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, noise_std={self.noise_std}"


def mx_layers(model: nn.Module) -> list[tuple[str, MXConv2d]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, MXConv2d)]


def set_mode(model: nn.Module, mode: str, rule: str | None = None,
             layers: dict[str, str] | None = None) -> nn.Module:
    """Set the quantization mode of every MXConv2d.

    ``layers`` optionally overrides the mode for specific layer names, e.g.
    ``{"layer3.0.conv2": "mx8"}`` for mixed precision.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    for name, m in mx_layers(model):
        m.mode = (layers or {}).get(name, mode)
        if rule is not None:
            m.rule = rule
    return model
