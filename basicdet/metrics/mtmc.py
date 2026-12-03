"""Multi-camera tracking metrics: IDF1 and HOTA over all cameras of one scene.

Multi-target multi-camera (MTMC) tracking is scored as one long sequence whose
"frames" are (camera, frame) pairs and whose identities span cameras, as in the
AI City / MTMMC benchmarks. Both metrics follow TrackEval exactly
(https://github.com/JonathonLuiten/TrackEval, ``metrics/identity.py`` and
``metrics/hota.py``):

- **IDF1** (Ristani et al., ECCV-W 2016, https://arxiv.org/abs/1609.01775): a GT box
  and a predicted box *may* match when their IoU >= 0.5; the identity-level bipartite
  matching that maximises such matches gives IDTP.
- **HOTA** (Luiten et al., IJCV 2021, https://arxiv.org/abs/2009.07736): per-frame
  Hungarian matching weighted by a global (identity-level) alignment score, then
  DetA x AssA averaged over IoU thresholds 0.05..0.95.

In the experiments every method shares the same per-camera tracker boxes and only
the cross-camera identity differs, so box overlaps are computed once
(:class:`MtmcEvaluator`) and each candidate labelling is scored cheaply.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

IDF1_IOU = 0.5
HOTA_ALPHAS = np.arange(0.05, 0.99, 0.05)
_EPS = np.finfo(float).eps


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``[n, 4]`` x ``[m, 4]`` ltrb boxes -> ``[n, m]`` IoU."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def _concat(parts: list[np.ndarray], dtype: type) -> np.ndarray:
    return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)


@dataclass
class MtmcCounts:
    """Additive per-scene counts, so scenes can be pooled the TrackEval way.

    Attributes:
        idtp: Identity true positives.
        n_gt: GT boxes.
        n_pred: Predicted boxes.
        hota_tp: ``[alphas]`` HOTA true positives.
        ass_sum: ``[alphas]`` AssA x TP (TP-weighted, so it adds across scenes).
        loc_sum: ``[alphas]`` summed IoU of the TPs.
    """

    idtp: float = 0.0
    n_gt: float = 0.0
    n_pred: float = 0.0
    hota_tp: np.ndarray = field(default_factory=lambda: np.zeros(len(HOTA_ALPHAS)))
    ass_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(HOTA_ALPHAS)))
    loc_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(HOTA_ALPHAS)))

    def __add__(self, other: MtmcCounts) -> MtmcCounts:
        return MtmcCounts(
            self.idtp + other.idtp,
            self.n_gt + other.n_gt,
            self.n_pred + other.n_pred,
            self.hota_tp + other.hota_tp,
            self.ass_sum + other.ass_sum,
            self.loc_sum + other.loc_sum,
        )

    def metrics(self) -> dict[str, float]:
        """IDF1 / IDP / IDR and HOTA / DetA / AssA / LocA (alpha-averaged)."""
        idfn, idfp = self.n_gt - self.idtp, self.n_pred - self.idtp
        tp = self.hota_tp
        fn, fp = self.n_gt - tp, self.n_pred - tp
        det_a = tp / np.maximum(1.0, tp + fn + fp)
        ass_a = self.ass_sum / np.maximum(1.0, tp)
        return {
            "idf1": self.idtp / max(1.0, self.idtp + 0.5 * idfn + 0.5 * idfp),
            "idp": self.idtp / max(1.0, self.n_pred),
            "idr": self.idtp / max(1.0, self.n_gt),
            "hota": float(np.sqrt(det_a * ass_a).mean()),
            "deta": float(det_a.mean()),
            "assa": float(ass_a.mean()),
            "loca": float((self.loc_sum / np.maximum(_EPS, tp)).mean()),
        }


class MtmcEvaluator:
    """Scores identity labellings of a FIXED set of predicted boxes against GT.

    Args:
        gt_keys: ``[n]`` frame key per GT box (unique per (camera, frame)).
        gt_ids: ``[n]`` GT identity per box (scene-wide).
        gt_ltrb: ``[n, 4]`` GT boxes.
        pred_keys: ``[m]`` frame key per predicted box, same keying as ``gt_keys``.
        pred_ltrb: ``[m, 4]`` predicted boxes.

    Raises:
        ValueError: If array lengths disagree.
    """

    def __init__(
        self,
        gt_keys: np.ndarray,
        gt_ids: np.ndarray,
        gt_ltrb: np.ndarray,
        pred_keys: np.ndarray,
        pred_ltrb: np.ndarray,
    ) -> None:
        if not (len(gt_keys) == len(gt_ids) == len(gt_ltrb)):
            raise ValueError("gt_keys, gt_ids and gt_ltrb must have the same length")
        if len(pred_keys) != len(pred_ltrb):
            raise ValueError("pred_keys and pred_ltrb must have the same length")
        _, self.gt_ids = np.unique(gt_ids, return_inverse=True)
        self.n_gt_ids = int(self.gt_ids.max()) + 1 if len(gt_ids) else 0
        self.n_gt, self.n_pred = len(gt_keys), len(pred_keys)
        self.gt_id_count = np.bincount(self.gt_ids, minlength=self.n_gt_ids).astype(float)

        # Every overlapping (gt, pred) pair, with the per-frame HOTA alignment term.
        g_order, p_order = np.argsort(gt_keys, kind="stable"), np.argsort(pred_keys, kind="stable")
        g_keys, p_keys = gt_keys[g_order], pred_keys[p_order]
        common = np.intersect1d(g_keys, p_keys)
        g_lo, g_hi = np.searchsorted(g_keys, common), np.searchsorted(g_keys, common, "right")
        p_lo, p_hi = np.searchsorted(p_keys, common), np.searchsorted(p_keys, common, "right")
        pair_g, pair_p, pair_iou, pair_align, frame_of = [], [], [], [], []
        for f, (a, b, c, d) in enumerate(zip(g_lo, g_hi, p_lo, p_hi, strict=True)):
            gi, pi = g_order[a:b], p_order[c:d]
            sim = _iou(gt_ltrb[gi], pred_ltrb[pi])
            denom = sim.sum(axis=0)[None, :] + sim.sum(axis=1)[:, None] - sim
            align = np.where(denom > _EPS, sim / np.maximum(denom, _EPS), 0.0)
            r, c2 = np.nonzero(sim > 0)
            pair_g.append(gi[r])
            pair_p.append(pi[c2])
            pair_iou.append(sim[r, c2])
            pair_align.append(align[r, c2])
            frame_of.append(np.full(len(r), f))
        self.pair_g = _concat(pair_g, np.int64)
        self.pair_p = _concat(pair_p, np.int64)
        self.pair_iou = _concat(pair_iou, np.float64)
        self.pair_align = _concat(pair_align, np.float64)
        frame = _concat(frame_of, np.int64)
        # Pairs grouped by frame, for the per-frame Hungarian step.
        self.frame_bounds = np.flatnonzero(np.diff(frame, prepend=-1, append=-2))

    def score(self, pred_ids: np.ndarray) -> MtmcCounts:
        """Count IDF1 and HOTA terms for one labelling of the predicted boxes.

        Args:
            pred_ids: ``[m]`` identity per predicted box (any ints).

        Returns:
            The scene's additive counts.

        Raises:
            ValueError: If ``pred_ids`` does not have one id per predicted box.
        """
        if len(pred_ids) != self.n_pred:
            raise ValueError(f"expected {self.n_pred} predicted ids, got {len(pred_ids)}")
        out = MtmcCounts(n_gt=float(self.n_gt), n_pred=float(self.n_pred))
        if self.n_gt == 0 or self.n_pred == 0:
            return out
        _, pid = np.unique(pred_ids, return_inverse=True)
        n_pid = int(pid.max()) + 1
        pid_count = np.bincount(pid, minlength=n_pid).astype(float)
        g, p = self.gt_ids[self.pair_g], pid[self.pair_p]

        # IDF1: identity-level bipartite matching on "could match" (IoU >= 0.5) counts.
        ok = self.pair_iou >= IDF1_IOU
        potential = np.zeros((self.n_gt_ids, n_pid))
        np.add.at(potential, (g[ok], p[ok]), 1.0)
        rows, cols = linear_sum_assignment(-potential)
        out.idtp = float(potential[rows, cols].sum())

        # HOTA: global alignment, then per-frame matching weighted by it.
        pmc = np.zeros((self.n_gt_ids, n_pid))
        np.add.at(pmc, (g, p), self.pair_align)
        align = pmc / (self.gt_id_count[:, None] + pid_count[None, :] - pmc)
        weight = align[g, p] * self.pair_iou
        matched = np.zeros(len(g), dtype=bool)
        for lo, hi in zip(self.frame_bounds[:-1], self.frame_bounds[1:], strict=True):
            fg, fp_ = self.pair_g[lo:hi], self.pair_p[lo:hi]
            ug, ig = np.unique(fg, return_inverse=True)
            up, ip = np.unique(fp_, return_inverse=True)
            mat = np.zeros((len(ug), len(up)))
            mat[ig, ip] = weight[lo:hi]
            r, c = linear_sum_assignment(-mat)
            lookup = np.full((len(ug), len(up)), -1)
            lookup[ig, ip] = np.arange(lo, hi)
            sel = lookup[r, c]
            matched[sel[sel >= 0]] = True
        mg, mp, miou = g[matched], p[matched], self.pair_iou[matched]
        for a, alpha in enumerate(HOTA_ALPHAS):
            keep = miou >= alpha - _EPS
            tp = float(keep.sum())
            counts = np.zeros((self.n_gt_ids, n_pid))
            np.add.at(counts, (mg[keep], mp[keep]), 1.0)
            ass = counts / np.maximum(1.0, self.gt_id_count[:, None] + pid_count[None, :] - counts)
            out.hota_tp[a] = tp
            out.ass_sum[a] = float((counts * ass).sum())
            out.loc_sum[a] = float(miou[keep].sum())
        return out
