"""CIFAR-100 loaders."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset

MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


def _transforms(train: bool):
    import torchvision.transforms as T
    steps = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] if train else []
    return T.Compose([*steps, T.ToTensor(), T.Normalize(MEAN, STD)])


def cifar100(root: str = "./data", batch_size: int = 128, num_workers: int = 2,
             val_size: int = 0, seed: int = 0):
    """Return (train, val, test) loaders. ``val`` is None unless ``val_size`` > 0;
    it is carved out of the training set and uses test-time transforms."""
    from torchvision.datasets import CIFAR100
    train_set = CIFAR100(root, train=True, download=True, transform=_transforms(True))
    test_set = CIFAR100(root, train=False, download=True, transform=_transforms(False))
    val_loader = None
    if val_size:
        perm = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(seed))
        val_idx, train_idx = perm[:val_size].tolist(), perm[val_size:].tolist()
        val_set = Subset(CIFAR100(root, train=True, transform=_transforms(False)), val_idx)
        train_set = Subset(train_set, train_idx)
        val_loader = DataLoader(val_set, batch_size, shuffle=False, num_workers=num_workers)
    train_loader = DataLoader(train_set, batch_size, shuffle=True, num_workers=num_workers,
                              drop_last=False)
    test_loader = DataLoader(test_set, batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
