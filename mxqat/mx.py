"""Microscaling (MX) integer formats with a shared power-of-two block scale.

A weight tensor ``[Cout, Cin, kh, kw]`` is flattened to one row per output
channel and cut into blocks of 32 consecutive elements. The last block of a
row is zero-padded, and blocks never span two channels. Each block shares one
E8M0 exponent ``e``, and every element stores a symmetric integer code ``q``:

    format   code range    value
    MXINT8   [-127, 127]   2**e * q / 64
    MXINT4   [-7, 7]       2**e * q / 4

``e = floor(log2(max |w|))`` over the block, clamped to [-127, 127]; an
all-zero block uses e = 0. With that choice the block maximum lands in
[1, 2) * 2**e, so the MXINT8 code of the largest element sits in [64, 128).

The *nested* scheme stores only MXINT8. An MXINT4 view of the same weights is
derived from the 8-bit codes and the same exponent: the 4-bit step is 16x the
8-bit step, so ``q4 = convert(q8 / 16)``. The ``CONVERSIONS`` below are
different hardware-friendly ways to do that division.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

BLOCK_SIZE = 32


@dataclass(frozen=True)
class MXIntFormat:
    name: str
    bits: int

    @property
    def qmax(self) -> int:
        return 2 ** (self.bits - 1) - 1

    @property
    def scale(self) -> int:
        """Codes per unit of the shared scale (q / scale * 2**e = value)."""
        return 2 ** (self.bits - 2)


MXINT8 = MXIntFormat("mxint8", 8)
MXINT4 = MXIntFormat("mxint4", 4)


# ------------------------------------------------------------------ blocking
def to_blocks(w: torch.Tensor, block: int = BLOCK_SIZE) -> tuple[torch.Tensor, int]:
    """Reshape ``w`` to ``[Cout, n_blocks, block]``; returns (blocks, row length)."""
    rows = w.reshape(w.shape[0], -1)
    n = rows.shape[1]
    pad = (-n) % block
    if pad:
        rows = F.pad(rows, (0, pad))
    return rows.reshape(w.shape[0], -1, block), n


def from_blocks(blocks: torch.Tensor, shape: torch.Size, n: int) -> torch.Tensor:
    return blocks.reshape(shape[0], -1)[:, :n].reshape(shape)


def shared_exponent(blocks: torch.Tensor) -> torch.Tensor:
    """E8M0 exponent per block, ``[..., 1]``, as an integer tensor."""
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    _, k = torch.frexp(amax)            # amax = m * 2**k, m in [0.5, 1)
    e = (k - 1).clamp(-127, 127)
    return torch.where(amax == 0, torch.zeros_like(e), e)


# --------------------------------------------------------------- encode/decode
def encode(w: torch.Tensor, fmt: MXIntFormat = MXINT8, block: int = BLOCK_SIZE):
    """Return integer-valued codes ``[Cout, n_blocks, block]`` and exponents."""
    blocks, _ = to_blocks(w, block)
    e = shared_exponent(blocks)
    x = torch.exp2(e.to(blocks.dtype))
    codes = torch.round(blocks / x * fmt.scale).clamp(-fmt.qmax, fmt.qmax)  # ties to even
    return codes, e


def decode(codes: torch.Tensor, e: torch.Tensor, fmt: MXIntFormat,
           shape: torch.Size) -> torch.Tensor:
    n = int(torch.Size(shape)[1:].numel())
    values = torch.exp2(e.to(codes.dtype)) * codes / fmt.scale
    return from_blocks(values, shape, n)


# --------------------------------------------------- MXINT8 -> MXINT4 rules
def _round_even(q8):            # nearest, ties to even (torch.round)
    return torch.round(q8 / 16)


def _round_half_up(q8):         # (q8 + 8) >> 4: one add + arithmetic shift
    return torch.floor((q8 + 8) / 16)


def _round_half_away(q8):       # sign-magnitude rounding
    return torch.sign(q8) * torch.floor((q8.abs() + 8) / 16)


def _floor(q8):                 # q8 >> 4: keep the top bits, biased towards -inf
    return torch.floor(q8 / 16)


def _toward_zero(q8):           # sign-magnitude truncation
    return torch.trunc(q8 / 16)


CONVERSIONS = {
    "round": _round_even,
    "round_half_up": _round_half_up,
    "round_half_away": _round_half_away,
    "floor": _floor,
    "toward_zero": _toward_zero,
}


def mx8_to_mx4_codes(q8: torch.Tensor, rule: str = "round") -> torch.Tensor:
    """Derive MXINT4 codes from MXINT8 codes (same block exponents)."""
    try:
        fn = CONVERSIONS[rule]
    except KeyError:
        raise ValueError(f"unknown conversion {rule!r}; choose from {list(CONVERSIONS)}") from None
    return fn(q8).clamp(-MXINT4.qmax, MXINT4.qmax)


# ------------------------------------------------------------ fake quantize
MODES = ("fp", "mx8", "mx4", "mx8to4")


def fake_quantize(w: torch.Tensor, mode: str, rule: str = "round") -> torch.Tensor:
    """Quantize-dequantize ``w`` (float in, float out, same shape).

    mode: ``fp`` (identity), ``mx8``, ``mx4`` (directly from float) or
    ``mx8to4`` (MXINT4 derived from the MXINT8 encoding with ``rule``).
    """
    if mode == "fp":
        return w
    if mode == "mx8":
        q, e = encode(w, MXINT8)
        return decode(q, e, MXINT8, w.shape)
    if mode == "mx4":
        q, e = encode(w, MXINT4)
        return decode(q, e, MXINT4, w.shape)
    if mode == "mx8to4":
        q8, e = encode(w, MXINT8)
        return decode(mx8_to_mx4_codes(q8, rule), e, MXINT4, w.shape)
    raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")


class _STEQuantize(torch.autograd.Function):
    """Fake quantization with a straight-through gradient."""

    @staticmethod
    def forward(ctx, w, mode, rule):
        return fake_quantize(w, mode, rule)

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


def ste_quantize(w: torch.Tensor, mode: str, rule: str = "round") -> torch.Tensor:
    return w if mode == "fp" else _STEQuantize.apply(w, mode, rule)
