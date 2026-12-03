"""Dispatch a loaded config to the matching model pipeline by its ``family``.

Imports are lazy and per-family, so running a YOLO job never imports RF-DETR
(and its heavy ``rfdetr``/``supervision``/``pycocotools`` stack), and vice
versa. Adding a new model family means adding one ``elif`` branch here plus a
module under ``basicdet/models/`` exposing ``train`` / ``evaluate`` / ``predict``.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # importing it eagerly would pull torch into every dispatch
    from basicdet.models.reid_data import EmbeddedEval

from basicdet.utils.config import (
    ClipFGDIExperimentConfig,
    ClipReIDExperimentConfig,
    FtNetExperimentConfig,
    PersonViTExperimentConfig,
    RFDETRExperimentConfig,
    YOLOExperimentConfig,
)

AnyConfig = (
    YOLOExperimentConfig
    | RFDETRExperimentConfig
    | FtNetExperimentConfig
    | ClipReIDExperimentConfig
    | PersonViTExperimentConfig
    | ClipFGDIExperimentConfig
)


def _model(family: str) -> ModuleType:
    """Return the pipeline module for a model family (imported lazily)."""
    if family == "yolo":
        from basicdet.models import yolo

        return yolo
    if family == "rfdetr":
        from basicdet.models import rfdetr

        return rfdetr
    if family == "reid_ftnet":
        from basicdet.models import reid_ftnet

        return reid_ftnet
    if family == "reid_clipreid":
        from basicdet.models import reid_clipreid

        return reid_clipreid
    if family == "reid_personvit":
        from basicdet.models import reid_personvit

        return reid_personvit
    if family == "reid_clipfgdi":
        from basicdet.models import reid_clipfgdi

        return reid_clipfgdi
    raise ValueError(f"Unknown model family: {family!r}")


def train(config: AnyConfig) -> Any:
    """Run training for the config's model family."""
    return _model(config.family).train(config)


def evaluate(
    config: AnyConfig, weights: str, split: str = "test", conf: float | None = None
) -> Any:
    """Run evaluation for the config's model family."""
    return _model(config.family).evaluate(config, weights=weights, split=split, conf=conf)


def embed_eval(config: AnyConfig, weights: str) -> EmbeddedEval:
    """Embed a ReID config's query/gallery splits for offline scoring.

    Retrieval metrics and gate separability both need the same embeddings, and
    embedding is the expensive half, so the benchmark asks for them once rather
    than calling :func:`evaluate` twice.

    Args:
        config: A validated ReID experiment configuration.
        weights: Path to the checkpoint to embed with.

    Returns:
        The query/gallery splits and their L2-normalised features.

    Raises:
        ValueError: If the config's family is a detection family, which has no
            query/gallery splits to embed.
    """
    module = _model(config.family)
    embed = getattr(module, "embed_eval", None)
    if embed is None:
        raise ValueError(
            f"family {config.family!r} cannot embed crops — the ReID benchmark covers "
            "reid_ftnet / reid_clipreid / reid_personvit only"
        )
    return embed(config, weights)


def predict(config: AnyConfig, weights: str, source: Path, output: Path, conf: float = 0.25) -> Any:
    """Run inference for the config's model family."""
    return _model(config.family).predict(
        config, weights=weights, source=source, output=output, conf=conf
    )
