"""Tests for Neighbor Feature Centralization (basicdet/metrics/nfc.py)."""

from __future__ import annotations

import numpy as np
import pytest

from basicdet.metrics import nfc
from basicdet.metrics.nfc import neighbor_feature_centralization


def _upstream_nfc(feat: np.ndarray, k: int) -> np.ndarray:
    """Direct transcription of Pose2ID's demo/TransReID-main/utils/NFC.py (k1 = k2 = k)."""
    feat = feat / np.linalg.norm(feat, axis=1, keepdims=True)
    dist = ((feat[:, None, :] - feat[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(dist, 1000.0)
    rank = np.argsort(dist, axis=1, kind="stable")[:, :k]
    out = feat.copy()
    for i in range(len(feat)):
        mutual = [j for j in rank[i] if i in rank[j][:k]]
        out[i] += feat[mutual].sum(axis=0)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_matches_upstream_reference(k: int) -> None:
    feats = np.random.default_rng(0).normal(size=(60, 16)).astype(np.float32)
    np.testing.assert_allclose(
        neighbor_feature_centralization(feats, k), _upstream_nfc(feats, k), atol=1e-5
    )


def test_chunking_does_not_change_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    feats = np.random.default_rng(1).normal(size=(50, 8)).astype(np.float32)
    whole = neighbor_feature_centralization(feats, 2)
    monkeypatch.setattr(nfc, "_CHUNK", 7)
    np.testing.assert_allclose(neighbor_feature_centralization(feats, 2), whole, atol=1e-6)


def test_groups_never_borrow_across_groups() -> None:
    # Two identical points in different groups would be each other's mutual
    # neighbour without groups; with groups, a singleton group is left unchanged.
    feats = np.array([[1.0, 0.0], [1.0, 0.01], [0.0, 1.0]], dtype=np.float32)
    out = neighbor_feature_centralization(feats, 1, groups=np.array([0, 1, 1]))
    np.testing.assert_allclose(out[0], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


def test_rejects_bad_arguments() -> None:
    feats = np.ones((3, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="k >= 1"):
        neighbor_feature_centralization(feats, 0)
    with pytest.raises(ValueError, match="groups"):
        neighbor_feature_centralization(feats, 1, groups=np.array([0, 1]))
