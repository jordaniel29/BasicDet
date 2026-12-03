"""Domain-adversarial pieces shared by the ReID trainers.

A gradient-reversal layer (Ganin & Lempitsky, 2015) in front of a small domain
classifier: the classifier learns to tell domains apart, the reversed gradient
teaches the encoder to make that impossible. ``reid_clipfgdi`` uses it on the
prompt stage with the *source* as the domain (the paper); ``reid_personvit`` can
attach it to the pre-BN feature with the *camera* as the domain.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as nnf
from torch.utils.data import Dataset

from basicdet.models.reid_data import ReIDSplit


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    """Identity in the forward pass; scales the gradient by ``-lambd`` (Ganin & Lempitsky)."""
    out: torch.Tensor = _GradReverse.apply(x, lambd)
    return out


class DomainClassifier(nn.Module):
    """Two-layer MLP returning log-probabilities (consume with ``nll_loss``)."""

    def __init__(self, input_size: int, hidden_size: int, num_domains: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_domains)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nnf.log_softmax(self.fc2(self.relu(self.bn1(self.fc1(x)))), dim=1)


def compact_labels(values: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Relabel arbitrary integer ids to ``0..n-1`` (sorted), returning the mapping."""
    mapping = {int(v): i for i, v in enumerate(sorted(set(values.tolist())))}
    return np.asarray([mapping[int(v)] for v in values], dtype=np.int64), mapping


class DomainCropDataset(Dataset):
    """Crops with identity and domain labels — ``(image, pid, domain)`` per item."""

    def __init__(self, split: ReIDSplit, domains: np.ndarray, transform: Callable) -> None:
        if len(domains) != len(split.paths):
            raise ValueError("one domain label per crop is required")
        self.split, self.domains, self.transform = split, domains, transform

    def __len__(self) -> int:
        return len(self.split.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        with Image.open(self.split.paths[idx]) as im:
            img = self.transform(im.convert("RGB"))
        return img, int(self.split.pids[idx]), int(self.domains[idx])
