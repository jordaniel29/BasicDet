"""Cosine separability at a fixed similarity gate — how a tracker actually uses ReID.

Retrieval metrics (:mod:`basicdet.metrics.reid`) rank a gallery and ask where the
right answer landed. A tracker never ranks: it compares one embedding against one
candidate and accepts the match when the cosine clears a **fixed** threshold. A
checkpoint can therefore rank well and still gate badly, because ranking is
invariant to any monotonic rescaling of the similarities while a fixed gate is not.

That is not hypothetical here. Every current checkpoint scores rank-1 1.00 and mAP
0.96-0.99 on ``pia_aihub4_v1`` (see that dataset's README), so retrieval separates
nothing on the venue sets; the distribution of same- vs different-person cosines
does.

Pair definition — both sides are restricted to **cross-camera** pairs:

- positive: same identity, different camera
- negative: different identity, different camera

Restricting negatives the same way as positives is what makes the two
distributions comparable, and cross-camera is the decision the multi-camera
tracker actually makes. Gallery entries with the junk identity ``pid == -1``
(Market distractors) are excluded from both sides: their identity is undefined,
so they can be neither a true match nor a known non-match.

Optional groups (e.g. recording session) restrict both sides further to pairs
within one group. A tracker only ever compares people seen in the same session,
so a cross-session pair — the same person on another day, in other clothes — is
a decision it never makes and must not count either way.

Reported quantities:

- ``d_prime`` — standardised distance between the two means, the scale-free
  summary of how separable they are at *any* gate.
- ``auc`` — P(positive scores above a random negative); gate-independent.
- ``eer`` / ``eer_gate`` — the error rate where FAR and FRR meet, and the gate
  that achieves it. Compare ``eer_gate`` against the deployed gate: a large mismatch
  means the checkpoint is well-separated but mis-centred for the deployment.
- ``far@t`` / ``frr@t`` — false-accept and false-reject rates at each configured
  gate. These are the numbers the tracker inherits.
"""

from __future__ import annotations

import logging

import numpy as np

from basicdet.metrics.reid import FloatArray, IntArray

logger = logging.getLogger(__name__)

# Cosine similarity of L2-normalised features is bounded to [-1, 1]; the histogram
# spans exactly that so no pair can fall outside it.
_SIM_MIN = -1.0
_SIM_MAX = 1.0

# Junk identity used by Market-1501 for gallery distractors.
_JUNK_PID = -1


class _MomentAccumulator:
    """Streaming count / sum / sum-of-squares plus a fixed-width histogram.

    The full similarity matrix is never materialised — mtmmc_v2 alone would be
    10,297 x 66,831 pairs — so the statistics are accumulated over query chunks.
    Mean and variance come from the exact moments; rates and AUC come from the
    histogram, so their resolution is one bin.
    """

    def __init__(self, bins: int) -> None:
        self.count = 0
        self.total = 0.0
        self.total_sq = 0.0
        self.hist = np.zeros(bins, dtype=np.int64)
        self._bins = bins

    def update(self, values: FloatArray) -> None:
        """Fold one chunk of similarities into the running statistics."""
        if values.size == 0:
            return
        self.count += int(values.size)
        self.total += float(values.sum(dtype=np.float64))
        self.total_sq += float(np.square(values, dtype=np.float64).sum())
        idx = np.clip(
            ((values - _SIM_MIN) / (_SIM_MAX - _SIM_MIN) * self._bins).astype(np.int64),
            0,
            self._bins - 1,
        )
        self.hist += np.bincount(idx, minlength=self._bins)

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else float("nan")

    @property
    def variance(self) -> float:
        if self.count < 2:
            return float("nan")
        return max(self.total_sq / self.count - self.mean**2, 0.0)


def _bin_edges(bins: int) -> FloatArray:
    """Left edge of every histogram bin, as similarity values."""
    return np.linspace(_SIM_MIN, _SIM_MAX, bins, endpoint=False, dtype=np.float32)


def _rate_at_or_above(hist: np.ndarray, count: int, edges: FloatArray, gate: float) -> float:
    """Fraction of the distribution at or above ``gate`` (histogram resolution)."""
    if count == 0:
        return float("nan")
    first = int(np.searchsorted(edges, gate, side="left"))
    return float(hist[first:].sum() / count)


def _auc(pos_hist: np.ndarray, n_pos: int, neg_hist: np.ndarray, n_neg: int) -> float:
    """P(positive > negative) + 0.5 * P(tie), computed from the two histograms."""
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    neg_pdf = neg_hist / n_neg
    # Negatives strictly below each bin, plus half the ties inside it.
    neg_below = np.concatenate(([0.0], np.cumsum(neg_pdf)[:-1]))
    return float(((pos_hist / n_pos) * (neg_below + 0.5 * neg_pdf)).sum())


def _equal_error_rate(
    pos_hist: np.ndarray,
    n_pos: int,
    neg_hist: np.ndarray,
    n_neg: int,
    edges: FloatArray,
) -> tuple[float, float]:
    """Return ``(eer, gate)`` — the rate where FAR meets FRR, and where it happens."""
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    # FAR(t) = negatives at or above t; FRR(t) = positives below t. Both are
    # evaluated at every bin edge, so the crossing is located to one bin.
    far = np.concatenate((np.cumsum(neg_hist[::-1])[::-1], [0.0])) / n_neg
    frr = np.concatenate(([0.0], np.cumsum(pos_hist))) / n_pos
    crossing = int(np.argmin(np.abs(far - frr)))
    gate = float(edges[crossing]) if crossing < edges.size else _SIM_MAX
    return float((far[crossing] + frr[crossing]) / 2.0), gate


def gate_separability(
    query_feats: FloatArray,
    query_pids: IntArray,
    query_camids: IntArray,
    gallery_feats: FloatArray,
    gallery_pids: IntArray,
    gallery_camids: IntArray,
    gates: tuple[float, ...] = (0.40, 0.45, 0.50),
    chunk_size: int = 256,
    bins: int = 2000,
    query_groups: IntArray | None = None,
    gallery_groups: IntArray | None = None,
) -> dict[str, float]:
    """Score how well same- and different-person cosines separate at a fixed gate.

    Args:
        query_feats: ``[n_query, dim]`` L2-normalised query features.
        query_pids: Query identity labels.
        query_camids: Query camera ids.
        gallery_feats: ``[n_gallery, dim]`` L2-normalised gallery features.
        gallery_pids: Gallery identity labels (``-1`` marks junk distractors).
        gallery_camids: Gallery camera ids.
        gates: Similarity thresholds to report FAR/FRR at. Include the gate the
            deployment uses, so the table carries the number the tracker inherits.
        chunk_size: Query rows per similarity-matrix chunk. Bounds peak memory at
            roughly ``chunk_size * n_gallery`` float32 values.
        bins: Histogram resolution over ``[-1, 1]``. Rates and AUC are exact to
            one bin (2,000 bins = 0.001 similarity).
        query_groups: Optional group id per query; when given, only pairs within
            one group are counted (see the module docstring).
        gallery_groups: Group id per gallery entry; required with ``query_groups``.

    Returns:
        ``{"n_pos": ..., "n_neg": ..., "pos_mean": ..., "pos_std": ...,
        "neg_mean": ..., "neg_std": ..., "d_prime": ..., "auc": ...,
        "eer": ..., "eer_gate": ..., "far@0.45": ..., "frr@0.45": ..., ...}``.

    Raises:
        ValueError: If no cross-camera positive or no cross-camera negative pair
            exists, which means the splits cannot support this measurement, or
            only one of ``query_groups`` / ``gallery_groups`` is given.
    """
    if (query_groups is None) != (gallery_groups is None):
        raise ValueError("pass both query_groups and gallery_groups, or neither")
    valid = gallery_pids != _JUNK_PID
    gallery_feats = gallery_feats[valid]
    gallery_pids = gallery_pids[valid]
    gallery_camids = gallery_camids[valid]
    if gallery_groups is not None:
        gallery_groups = gallery_groups[valid]

    pos = _MomentAccumulator(bins)
    neg = _MomentAccumulator(bins)
    for start in range(0, query_feats.shape[0], chunk_size):
        stop = start + chunk_size
        sims = (query_feats[start:stop] @ gallery_feats.T).astype(np.float32)
        same_pid = query_pids[start:stop, None] == gallery_pids[None, :]
        # Pairs the tracker would actually decide on: cross-camera, and within
        # one group when groups are given.
        eligible = query_camids[start:stop, None] != gallery_camids[None, :]
        if query_groups is not None and gallery_groups is not None:
            eligible &= query_groups[start:stop, None] == gallery_groups[None, :]
        pos.update(sims[same_pid & eligible])
        neg.update(sims[~same_pid & eligible])

    if pos.count == 0 or neg.count == 0:
        raise ValueError(
            f"no cross-camera {'positive' if pos.count == 0 else 'negative'} pairs — "
            "the query/gallery split cannot support a gate measurement"
        )

    edges = _bin_edges(bins)
    pooled_std = float(np.sqrt((pos.variance + neg.variance) / 2.0))
    results: dict[str, float] = {
        "n_pos": float(pos.count),
        "n_neg": float(neg.count),
        "pos_mean": pos.mean,
        "pos_std": float(np.sqrt(pos.variance)),
        "neg_mean": neg.mean,
        "neg_std": float(np.sqrt(neg.variance)),
        "d_prime": (pos.mean - neg.mean) / pooled_std if pooled_std > 0 else float("nan"),
        "auc": _auc(pos.hist, pos.count, neg.hist, neg.count),
    }
    results["eer"], results["eer_gate"] = _equal_error_rate(
        pos.hist, pos.count, neg.hist, neg.count, edges
    )
    for gate in gates:
        results[f"far@{gate:.2f}"] = _rate_at_or_above(neg.hist, neg.count, edges, gate)
        results[f"frr@{gate:.2f}"] = 1.0 - _rate_at_or_above(pos.hist, pos.count, edges, gate)

    logger.info(
        "gate separability: %d pos / %d neg pairs — d'=%.3f auc=%.4f eer=%.4f @ %.3f",
        pos.count,
        neg.count,
        results["d_prime"],
        results["auc"],
        results["eer"],
        results["eer_gate"],
    )
    return results
