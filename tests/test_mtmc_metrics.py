"""IDF1 / HOTA on hand-checkable multi-camera cases."""

import numpy as np
import pytest

from basicdet.metrics.mtmc import MtmcEvaluator

# Two people, two cameras, two frames each: 8 GT boxes. key = camera * 100 + frame.
KEYS = np.array([101, 101, 102, 102, 201, 201, 202, 202])
IDS = np.array([1, 2, 1, 2, 1, 2, 1, 2])
BOXES = np.array([[0, 0, 10, 20], [50, 0, 60, 20]] * 4, dtype=float)


def _evaluator() -> MtmcEvaluator:
    return MtmcEvaluator(KEYS, IDS, BOXES, KEYS, BOXES)


def test_perfect_labelling_scores_one() -> None:
    m = _evaluator().score(IDS).metrics()
    assert m["idf1"] == pytest.approx(1.0)
    assert m["hota"] == pytest.approx(1.0)
    assert m["deta"] == pytest.approx(1.0)


def test_ids_only_need_to_be_consistent_not_equal() -> None:
    assert _evaluator().score(IDS + 1000).metrics()["idf1"] == pytest.approx(1.0)


def test_unlinked_cameras_halve_identity_scores() -> None:
    # Each camera keeps its own ids (no cross-camera linking): 4 predicted ids.
    split = IDS + 10 * (KEYS // 100)
    m = _evaluator().score(split).metrics()
    # IDTP = 2 boxes per GT id -> 4 of 8; IDF1 = 4 / (4 + 2 + 2).
    assert m["idf1"] == pytest.approx(0.5)
    assert m["deta"] == pytest.approx(1.0)
    # Every TP pair: 2 shared boxes / (4 GT + 2 pred - 2) = 0.5.
    assert m["assa"] == pytest.approx(0.5)
    assert m["hota"] == pytest.approx(np.sqrt(0.5))


def test_wrong_cross_camera_link_is_penalised() -> None:
    # Camera 2 swaps the two people.
    swapped = np.where(KEYS // 100 == 2, 3 - IDS, IDS)
    m = _evaluator().score(swapped).metrics()
    assert m["idf1"] == pytest.approx(0.5)


def test_missed_and_extra_boxes_lower_detection() -> None:
    pred_keys, pred_boxes = KEYS[:6], BOXES[:6]
    extra = np.array([[200, 200, 210, 220]], dtype=float)
    ev = MtmcEvaluator(KEYS, IDS, BOXES, np.append(pred_keys, 101), np.vstack([pred_boxes, extra]))
    m = ev.score(np.append(IDS[:6], 9)).metrics()
    # 6 TP, 2 FN, 1 FP -> DetA = 6 / 9; IDF1 = 6 / (6 + 1 + 0.5).
    assert m["deta"] == pytest.approx(6 / 9)
    assert m["idf1"] == pytest.approx(6 / 7.5)


def test_counts_pool_across_scenes() -> None:
    ev = _evaluator()
    pooled = (ev.score(IDS) + ev.score(IDS + 10 * (KEYS // 100))).metrics()
    # IDTP 8 + 4 over 16 GT and 16 pred boxes.
    assert pooled["idf1"] == pytest.approx(12 / 16)


def test_wrong_length_labelling_raises() -> None:
    with pytest.raises(ValueError, match="predicted ids"):
        _evaluator().score(IDS[:3])
