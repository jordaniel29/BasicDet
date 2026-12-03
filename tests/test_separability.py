"""Tests for the fixed-gate cosine separability metric."""

from __future__ import annotations

import numpy as np
import pytest

from basicdet.metrics.separability import gate_separability

# 2-D unit vectors make every cosine an exact, hand-checkable number.
_E0 = [1.0, 0.0]
_E1 = [0.0, 1.0]
_DIAG = [float(np.sqrt(0.5)), float(np.sqrt(0.5))]  # 45 degrees from both axes


def _fixture() -> dict[str, np.ndarray]:
    """A split exercising every exclusion rule at once.

    query   q0 (pid 1, cam 1, e0),  q1 (pid 2, cam 1, e1)
    gallery g0 (pid 1, cam 2, e0)   -> positive, cos 1.0
            g1 (pid 2, cam 2, e1)   -> positive for q1, negative for q0
            g2 (pid 1, cam 1, e0)   -> SAME camera as q0, must be dropped
            g3 (pid -1, cam 2, e0)  -> junk, must be dropped (cos 1.0 would
                                       otherwise destroy the AUC)
            g4 (pid 3, cam 2, diag) -> negative for both, cos 0.7071
    """
    return {
        "query_feats": np.array([_E0, _E1], dtype=np.float32),
        "query_pids": np.array([1, 2], dtype=np.int64),
        "query_camids": np.array([1, 1], dtype=np.int64),
        "gallery_feats": np.array([_E0, _E1, _E0, _E0, _DIAG], dtype=np.float32),
        "gallery_pids": np.array([1, 2, 1, -1, 3], dtype=np.int64),
        "gallery_camids": np.array([2, 2, 1, 2, 2], dtype=np.int64),
    }


def test_pair_counts_apply_every_exclusion() -> None:
    result = gate_separability(**_fixture())
    # Positives: (q0,g0) and (q1,g1) only — g2 shares q0's camera.
    assert result["n_pos"] == 2
    # Negatives: each query against g1/g0 (the other identity) and g4; junk g3
    # and same-camera g2 are gone.
    assert result["n_neg"] == 4


def test_moments_match_hand_computed_values() -> None:
    result = gate_separability(**_fixture())
    assert result["pos_mean"] == pytest.approx(1.0)
    assert result["pos_std"] == pytest.approx(0.0, abs=1e-6)
    # Negatives are [0, 0.7071, 0, 0.7071].
    assert result["neg_mean"] == pytest.approx(0.353553, abs=1e-5)
    assert result["neg_std"] == pytest.approx(0.353553, abs=1e-5)
    # pooled std = sqrt((0 + 0.125) / 2) = 0.25
    assert result["d_prime"] == pytest.approx((1.0 - 0.353553) / 0.25, abs=1e-4)


def test_perfect_separation_scores_auc_one_and_zero_eer() -> None:
    # Every positive (1.0) outranks every negative (max 0.7071). This also proves
    # the junk crop was excluded: it is a cos-1.0 negative that would drag AUC down.
    result = gate_separability(**_fixture())
    assert result["auc"] == pytest.approx(1.0)
    assert result["eer"] == pytest.approx(0.0, abs=1e-6)


def test_gate_rates_are_reported_per_gate() -> None:
    result = gate_separability(**_fixture(), gates=(0.40, 0.45, 0.50, 0.80))
    # Two of four negatives sit at 0.7071, so they clear every gate below it.
    for gate in ("0.40", "0.45", "0.50"):
        assert result[f"far@{gate}"] == pytest.approx(0.5)
        assert result[f"frr@{gate}"] == pytest.approx(0.0)
    # Above 0.7071 nothing false-accepts; positives at 1.0 still pass.
    assert result["far@0.80"] == pytest.approx(0.0)
    assert result["frr@0.80"] == pytest.approx(0.0)


def test_far_is_monotone_non_increasing_in_the_gate() -> None:
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(60, 8)).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    result = gate_separability(
        query_feats=feats[:20],
        query_pids=np.arange(20) % 5,
        query_camids=np.zeros(20, dtype=np.int64),
        gallery_feats=feats[20:],
        gallery_pids=np.arange(40) % 5,
        gallery_camids=np.ones(40, dtype=np.int64),
        gates=(0.0, 0.2, 0.4, 0.6),
    )
    rates = [result[f"far@{g:.2f}"] for g in (0.0, 0.2, 0.4, 0.6)]
    assert rates == sorted(rates, reverse=True)


def test_chunking_does_not_change_the_result() -> None:
    # The statistics are accumulated over query chunks; the chunk size is a memory
    # knob and must not be visible in the numbers.
    whole = gate_separability(**_fixture(), chunk_size=1024)
    chunked = gate_separability(**_fixture(), chunk_size=1)
    assert whole == pytest.approx(chunked)


def test_raises_when_no_cross_camera_positive_exists() -> None:
    # Every gallery entry of the query's identity shares its camera — the split
    # cannot answer the question, which must fail loudly rather than score 0.
    with pytest.raises(ValueError, match="no cross-camera positive"):
        gate_separability(
            query_feats=np.array([_E0], dtype=np.float32),
            query_pids=np.array([1], dtype=np.int64),
            query_camids=np.array([1], dtype=np.int64),
            gallery_feats=np.array([_E0, _E1], dtype=np.float32),
            gallery_pids=np.array([1, 2], dtype=np.int64),
            gallery_camids=np.array([1, 2], dtype=np.int64),
        )


def test_groups_keep_only_within_group_pairs() -> None:
    # Move q1 alone into another session: every pair it formed disappears. q0
    # keeps (q0,g0) positive and (q0,g1), (q0,g4) negatives — g2 is still
    # same-camera and g3 still junk.
    result = gate_separability(
        **_fixture(),
        query_groups=np.array([1, 2], dtype=np.int64),
        gallery_groups=np.array([1, 1, 1, 1, 1], dtype=np.int64),
    )
    assert result["n_pos"] == 1
    assert result["n_neg"] == 2


def test_groups_must_be_given_together() -> None:
    with pytest.raises(ValueError, match="both query_groups and gallery_groups"):
        gate_separability(**_fixture(), gallery_groups=np.zeros(5, dtype=np.int64))
