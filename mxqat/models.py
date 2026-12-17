"""Small CIFAR models. Every model takes a ``conv`` factory so the same
architecture can be built with plain, quantized or noisy convolutions."""
from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MXConv2d, NoisyConv2d


class BasicBlock(nn.Module):
    def __init__(self, conv, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = conv(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = conv(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(conv(in_ch, out_ch, 1, stride=stride, bias=False),
                                          nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet(nn.Module):
    """CIFAR-style ResNet; ``ResNet8`` is the MLPerf-Tiny-sized variant."""

    def __init__(self, blocks=(1, 1, 1), widths=(16, 32, 64), num_classes: int = 100,
                 conv=nn.Conv2d):
        super().__init__()
        self.conv1 = conv(3, widths[0], 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(widths[0])
        in_ch, stages = widths[0], []
        for i, (n, w) in enumerate(zip(blocks, widths)):
            strides = [1 if i == 0 else 2] + [1] * (n - 1)
            layers = []
            for s in strides:
                layers.append(BasicBlock(conv, in_ch, w, s))
                in_ch = w
            stages.append(nn.Sequential(*layers))
        self.layer1, self.layer2, self.layer3 = stages
        self.linear = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer3(self.layer2(self.layer1(out)))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.linear(out)


def resnet8(num_classes: int = 100, conv=nn.Conv2d) -> ResNet:
    return ResNet((1, 1, 1), (16, 32, 64), num_classes, conv)


class SmallCNN(nn.Module):
    """Three conv stages (conv -> downsample -> BN -> ReLU) and a linear head.

    ``downsample='pool'`` uses 2x2 max pooling after a stride-1 conv;
    ``downsample='stride'`` folds the downsampling into a stride-2 conv,
    so every stage sees the same activation sizes either way.
    """

    def __init__(self, num_classes: int = 100, widths=(32, 32, 64), downsample: str = "pool",
                 conv=nn.Conv2d, image_size: int = 32):
        super().__init__()
        if downsample not in ("pool", "stride"):
            raise ValueError("downsample must be 'pool' or 'stride'")
        self.downsample = downsample
        stride = 2 if downsample == "stride" else 1
        chans = (3, *widths)
        self.convs = nn.ModuleList(conv(chans[i], chans[i + 1], 3, stride=stride, padding=1,
                                        bias=False) for i in range(len(widths)))
        self.bns = nn.ModuleList(nn.BatchNorm2d(c) for c in widths)
        spatial = image_size // 2 ** len(widths)
        self.fc = nn.Linear(widths[-1] * spatial * spatial, num_classes, bias=False)

    def forward(self, x):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x)
            if self.downsample == "pool":
                x = F.max_pool2d(x, 2)
            x = F.relu(bn(x))
        return self.fc(x.flatten(1))


MODELS = {"resnet8": resnet8, "smallcnn": SmallCNN}


def build_model(name: str = "resnet8", *, quantized: bool = False, noise_std: float = 0.0,
                **kwargs) -> nn.Module:
    """Build a model with plain, MX-quantized or noisy convolutions."""
    if quantized and noise_std:
        raise ValueError("choose either quantized or noisy convolutions")
    conv = nn.Conv2d
    if quantized:
        conv = MXConv2d
    elif noise_std:
        conv = partial(NoisyConv2d, noise_std=noise_std)
    try:
        return MODELS[name](conv=conv, **kwargs)
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}") from None


def load_checkpoint(model: nn.Module, path, map_location="cpu") -> nn.Module:
    state = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    return model
