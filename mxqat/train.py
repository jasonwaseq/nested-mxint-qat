"""Training and evaluation loops.

Training objectives (``objective``):

    fp       plain float training
    mx8      QAT for MXINT8 only
    mx4      QAT for MXINT4 only (directly from float weights)
    nested   one set of master weights, two forward passes per batch:
             loss = CE(model_mx8(x), y) + lam * CE(model_mx8to4(x), y)
             Gradients from both precisions accumulate on the shared float
             weights, so the optimizer looks for weights whose MXINT8
             encoding *and* the MXINT4 codes derived from it both classify well.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import set_mode

OBJECTIVES = ("fp", "mx8", "mx4", "nested")


@torch.no_grad()
def evaluate(model: nn.Module, loader, device="cpu", mode: str | None = None,
             rule: str | None = None, layers: dict | None = None, max_batches: int | None = None) -> float:
    """Top-1 accuracy in percent. ``mode`` switches every MXConv2d if given."""
    if mode is not None:
        set_mode(model, mode, rule, layers)
    model.eval()
    correct = total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


@dataclass
class TrainConfig:
    objective: str = "nested"
    epochs: int = 20
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lam: float = 1.0            # weight of the derived-MXINT4 loss (nested only)
    rule: str = "round"         # MXINT8 -> MXINT4 conversion (nested only)
    log_every: int = 100


@dataclass
class History:
    epochs: list = field(default_factory=list)

    def log(self, **kw):
        self.epochs.append(kw)
        print("  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                        for k, v in kw.items()), flush=True)


def train_step(model, x, y, cfg: TrainConfig) -> float:
    """Forward/backward for one batch; returns the summed loss. No optimizer step."""
    if cfg.objective == "nested":
        set_mode(model, "mx8", cfg.rule)
        loss8 = F.cross_entropy(model(x), y)
        loss8.backward()
        set_mode(model, "mx8to4", cfg.rule)
        loss4 = cfg.lam * F.cross_entropy(model(x), y)
        loss4.backward()
        return loss8.item() + loss4.item()
    set_mode(model, cfg.objective if cfg.objective != "fp" else "fp")
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    return loss.item()


def eval_modes(objective: str) -> tuple[str, ...]:
    return {"fp": ("fp",), "mx8": ("mx8",), "mx4": ("mx4",),
            "nested": ("mx8", "mx8to4")}[objective]


def fit(model: nn.Module, train_loader, eval_loader, cfg: TrainConfig, device="cpu",
        on_epoch=None) -> History:
    if cfg.objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {cfg.objective!r}; choose from {OBJECTIVES}")
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    hist = History()
    for epoch in range(cfg.epochs):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            running += train_step(model, x, y, cfg)
            opt.step()
            n += 1
        sched.step()
        accs = {f"acc_{m}": evaluate(model, eval_loader, device, m, cfg.rule)
                for m in eval_modes(cfg.objective)}
        hist.log(epoch=epoch + 1, loss=running / max(n, 1), **accs,
                 seconds=time.time() - t0)
        if on_epoch:
            on_epoch(epoch, accs)
    return hist
