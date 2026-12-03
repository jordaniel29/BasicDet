"""Neighbor Feature Centralization (NFC) — a training-free test-time feature refinement.

Yuan et al., "From Poses to Identity: Training-Free Person Re-Identification via
Feature Centralization", CVPR 2025 (https://arxiv.org/abs/2503.00938, code
https://github.com/yuanc3/Pose2ID, MIT). Only the NFC half is implemented here — the
pose-generation half needs a diffusion model per crop and is not deployable.

Each L2-normalised feature has the features of its **mutual** k-nearest neighbours
added to it, then is re-normalised: ``z_i <- norm(z_i + sum_{j in M(i)} z_j)`` with
``j in M(i)`` iff ``j`` is in ``i``'s top-``k`` and ``i`` is in ``j``'s top-``k`` (self
excluded). It mirrors ``demo/TransReID-main/utils/NFC.py`` of the official code (k1 = k2;
upstream's k2 is capped at k1 anyway). Upstream applies it to the query set and the
gallery set **separately** — a query never borrows gallery features.

One addition: optional ``groups``. Sources scored within scenario / scene restrict
neighbours to the same group, so a feature is never centralised towards another
recording the scoring would not compare it with.
"""

from __future__ import annotations

import numpy as np
import torch

# Rows per similarity block: 4096 x 66k fp32 is ~1 GB, so mtmmc's gallery fits on any GPU.
_CHUNK = 4096


def _topk_neighbours(feats: torch.Tensor, k: int, groups: torch.Tensor | None) -> torch.Tensor:
    """Indices ``[N, k]`` of each row's ``k`` most similar other rows (same group only).

    Rows with fewer than ``k`` eligible neighbours get ``-1`` in the missing slots.
    """
    n = feats.shape[0]
    out = torch.full((n, k), -1, dtype=torch.long, device=feats.device)
    for start in range(0, n, _CHUNK):
        stop = min(start + _CHUNK, n)
        sim = feats[start:stop] @ feats.T  # cosine: features are unit-norm
        rows = torch.arange(start, stop, device=feats.device)
        sim[rows - start, rows] = -torch.inf  # never your own neighbour
        if groups is not None:
            sim[groups[start:stop, None] != groups[None, :]] = -torch.inf
        val, idx = sim.topk(min(k, n - 1), dim=1)
        idx[val == -torch.inf] = -1
        out[start:stop, : idx.shape[1]] = idx
    return out


def neighbor_feature_centralization(
    features: np.ndarray,
    k: int = 2,
    groups: np.ndarray | None = None,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Centralise each feature towards its mutual k-nearest neighbours.

    Args:
        features: ``[N, D]`` embeddings of ONE set (query or gallery), any norm.
        k: Neighbourhood size (upstream default 2; the paper finds 2-4 best).
        groups: Optional ``[N]`` group id per row; neighbours must share it.
        device: Where to run the similarity search.

    Returns:
        ``[N, D]`` float32, L2-normalised.

    Raises:
        ValueError: If ``k < 1`` or ``groups`` does not match ``features``.
    """
    if k < 1:
        raise ValueError(f"NFC needs k >= 1, got {k}")
    if groups is not None and len(groups) != len(features):
        raise ValueError(f"groups has {len(groups)} rows, features {len(features)}")
    feats = torch.nn.functional.normalize(
        torch.as_tensor(features, dtype=torch.float32, device=device), dim=1
    )
    g = None if groups is None else torch.as_tensor(groups, device=device)
    nbr = _topk_neighbours(feats, k, g)  # [N, k]

    # j is a mutual neighbour of i iff i appears in j's list.
    rows = torch.arange(feats.shape[0], device=device)[:, None].expand_as(nbr)
    valid = nbr >= 0
    back = torch.zeros_like(valid)
    back[valid] = (nbr[nbr[valid]] == rows[valid][:, None]).any(dim=1)
    mutual = valid & back

    out = feats.clone()
    out.index_add_(0, rows[mutual], feats[nbr[mutual]])
    return torch.nn.functional.normalize(out, dim=1).cpu().numpy()
