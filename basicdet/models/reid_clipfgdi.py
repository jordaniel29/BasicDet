"""CLIP-FGDI ReID pipeline — train / evaluate / predict (native port).

CLIP-FGDI ("CILP-FGDI: Exploiting Vision-Language Model for Generalizable Person
Re-Identification", Zhao, Qi, Geng — IEEE TIFS 2025; code at
https://github.com/Qi5Lei/CLIP-FGDI) is CLIP-ReID with a domain-generalisation
recipe on top. The released code is a fork of CLIP-ReID (MIT) whose own additions
carry no licence and whose trained weights were never released, so the method is
re-stated here from that code, on top of :mod:`basicdet.models.clip_tower`, and
trained on our own data. Reference run of the released code (its ``logs/``):
protocol-1 mean mAP 82.3 after ~9 h on one GPU.

**The method**, stage by stage (``run.py`` of the release):

1. *prior* — a few epochs of the image encoder on ID (label-smoothed CE on the
   CLS and projected features) + batch-hard soft-margin triplet on all three
   features (pre-``ln_post`` CLS, CLS, projection).
2. *prompt* — CLIP-ReID's identity prompts (``"A photo of a X X X X person."``,
   four learnable tokens per identity) trained with image<->text SupCon on cached
   image features, PLUS a domain classifier behind a gradient-reversal layer on the
   text features (weight ``omega``), so the identity prompts carry no domain cue.
3. *domain prompt* — one learnable token per source domain in
   ``"A photo of a X X X X person from X dataset."`` (identity tokens frozen),
   trained with the same SupCon, plus a plain domain classifier on the text.
4. *image encoder* — CLIP-ReID stage 2 (ID + triplet + image-to-text CE against
   every identity prompt, weight ``1 - beta``) plus the **APN loss** (weight
   ``beta``): the image feature against its domain-free prompt (``p``) and its
   domain-specific prompt (``n``). ⚠ The released ``APNLoss`` feeds cosine
   *similarities* into a distance-style soft-margin, i.e. it pulls the image
   toward the domain-specific prompt. ``train.apn_mode`` keeps that (``as_released``,
   the default — it is what produced the published numbers) or uses
   ``1 - cos`` (``distance``, the reading the a/p/n naming suggests).

Inputs are 224x224 (square, unlike CLIP-ReID's 256x128), patch stride 16, no SIE,
and the normalisation is a per-image *instance norm* (``nn.InstanceNorm2d(3)`` on
the [0,1] tensor) rather than CLIP's mean/std. Training augmentation is
grayscale / pad+crop / flip / colour jitter / AugMix (fast-reid's PIL AugMix).

**Read-out.** The release concatenates the pre-BN CLS (768) and projected (512)
features and ranks by Euclidean distance (``feat_norm=False``). Our benchmark and
TRACE rank by cosine on L2-normalised features and gate at a fixed cosine, and the
PersonViT A/B (TRACE ``docs/report/2026-09-10-personvit-reid-ab.md``) showed the
read-out point moves a model across that gate, so ``model.readout`` selects among
``concat/cls/proj`` x ``before/after`` (BN). Every read-out comes from one
checkpoint; the choice is an evaluation setting, not a training one.

**Deployment contract.** ``model.state_dict()`` is saved verbatim:

    image_encoder.*   # CLIP ViT-B/16 tower, OpenAI ``visual.*`` names (+ ``proj``)
    bottleneck.*      # BN neck on the 768-d CLS
    bottleneck_proj.* # BN neck on the 512-d projection
    classifier*.*     # identity heads — training only
    promptlearner.* / text_encoder.* / dc.* / dcgrl.*   # text side — training only

TRACE's candidate adapter (``apps/trace/worker/reid/clip_fgdi.py``) reads the first
three groups; ``build_model(..., with_text=False)`` here loads the same subset.

Domains come from the identity id: the combined sets offset each source's pids by
a multiple of ``train.domain_divisor`` (``curation/reid/combine.py``), so
``pid // divisor`` is the source index. A dataset without that convention gets one
domain, which degrades the domain terms to no-ops.
"""

from __future__ import annotations

import logging
import random
import time
from bisect import bisect_right
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from timm.scheduler.cosine_lr import CosineLRScheduler
from torch import nn
from torch.nn import functional as nnf
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from basicdet.models.clip_tower import (
    EMBED_DIM,
    VISION_WIDTH,
    TextTower,
    Tokenizer,
    VisionTower,
    build_clip_towers,
)
from basicdet.models.domain_adv import DomainClassifier, grad_reverse  # noqa: F401
from basicdet.models.reid_data import (
    EmbeddedEval,
    MarketDataset,
    RandomIdentitySampler,
    ReIDSplit,
    embed_query_gallery,
    extract_features,
    load_crop_dir,
    load_market_dataset,
    parse_market_name,
    save_embeddings,
    score_embedded,
    score_model,
)
from basicdet.models.reid_personvit import batch_hard_triplet_loss
from basicdet.utils import tracking
from basicdet.utils.config import ClipFGDIExperimentConfig
from basicdet.utils.runtime import resolve_torch_device
from basicdet.utils.seed import set_seed

logger = logging.getLogger(__name__)

RUNS_DIR = Path("runs/reid")

# Prompt templates of the release. ``X`` placeholders are replaced by learnable
# context vectors: four per identity, one per domain.
PROMPT_CLS = "A photo of a X X X X person."
PROMPT_DOMAIN = "A photo of a X X X X person from X dataset."
N_PREFIX = 4  # "a photo of a" — the tokens between SOT and the identity context
N_CLS_CTX = 4
N_DOMAIN_CTX = 1
N_DOMAIN_INTERMEDIATE = 2  # "person from" — between the identity and domain context

READOUTS = ("concat_before", "concat_after", "cls_before", "cls_after", "proj_before", "proj_after")
READOUT_DIM = {
    "concat_before": VISION_WIDTH + EMBED_DIM,
    "concat_after": VISION_WIDTH + EMBED_DIM,
    "cls_before": VISION_WIDTH,
    "cls_after": VISION_WIDTH,
    "proj_before": EMBED_DIM,
    "proj_after": EMBED_DIM,
}
TEXT_PREFIXES = ("text_encoder.", "promptlearner.", "dc.", "dcgrl.")

# The release's RandomErasing fills with the ImageNet mean (on the [0,1] tensor).
_ERASE_FILL = (0.485, 0.456, 0.406)
_INSTANCE_NORM_EPS = 1e-5


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class PromptLearner(nn.Module):
    """CoOp-style prompts: learnable identity context, plus a per-domain token.

    Args:
        num_classes: Training identities (one 4-token context each).
        num_domains: Source domains (one token each).
        text: The CLIP text tower, for its token embedding (read once, frozen).
        tokenizer: CLIP BPE tokenizer.
    """

    def __init__(
        self, num_classes: int, num_domains: int, text: TextTower, tokenizer: Tokenizer
    ) -> None:
        super().__init__()
        ctx_dim = text.token_embedding.embedding_dim
        tokenized = tokenizer.tokenize(PROMPT_CLS)
        tokenized_domain = tokenizer.tokenize(PROMPT_DOMAIN)
        with torch.no_grad():
            embedding = text.token_embedding(tokenized)
            embedding_domain = text.token_embedding(tokenized_domain)

        self.clsctx = nn.Parameter(torch.empty(num_classes, N_CLS_CTX, ctx_dim))
        self.dmctx = nn.Parameter(torch.empty(max(num_domains, 1), N_DOMAIN_CTX, ctx_dim))
        nn.init.normal_(self.clsctx, std=0.02)
        nn.init.normal_(self.dmctx, std=0.02)

        start = N_PREFIX + 1  # after SOT + "a photo of a"
        self.tokenized_prompts: torch.Tensor
        self.tokenized_prompts_domain: torch.Tensor
        self.token_prefix: torch.Tensor
        self.token_suffix: torch.Tensor
        self.token_prefix_domain: torch.Tensor
        self.token_intermediate_domain: torch.Tensor
        self.token_suffix_domain: torch.Tensor
        self.register_buffer("tokenized_prompts", tokenized)
        self.register_buffer("tokenized_prompts_domain", tokenized_domain)
        self.register_buffer("token_prefix", embedding[:, :start])
        self.register_buffer("token_suffix", embedding[:, start + N_CLS_CTX :])
        mid = start + N_CLS_CTX
        self.register_buffer("token_prefix_domain", embedding_domain[:, :start])
        self.register_buffer(
            "token_intermediate_domain", embedding_domain[:, mid : mid + N_DOMAIN_INTERMEDIATE]
        )
        self.register_buffer(
            "token_suffix_domain",
            embedding_domain[:, mid + N_DOMAIN_INTERMEDIATE + N_DOMAIN_CTX :],
        )

    def forward(self, label: torch.Tensor, domain: torch.Tensor | None = None) -> torch.Tensor:
        """Embedded prompts ``[B, 77, ctx_dim]`` for identities ``label`` (and domains).

        With ``domain`` the identity context is detached, as in the release: the
        domain-prompt stage trains only the domain token.
        """
        batch = label.shape[0]
        cls_ctx = self.clsctx[label]
        if domain is None:
            return torch.cat(
                [
                    self.token_prefix.expand(batch, -1, -1),
                    cls_ctx,
                    self.token_suffix.expand(batch, -1, -1),
                ],
                dim=1,
            )
        return torch.cat(
            [
                self.token_prefix_domain.expand(batch, -1, -1),
                cls_ctx.detach(),
                self.token_intermediate_domain.expand(batch, -1, -1),
                self.dmctx[domain],
                self.token_suffix_domain.expand(batch, -1, -1),
            ],
            dim=1,
        )


def _init_kaiming(module: nn.Module) -> None:
    if isinstance(module, nn.BatchNorm1d) and module.affine:
        nn.init.constant_(module.weight, 1.0)
        nn.init.constant_(module.bias, 0.0)


def _init_classifier(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.001)


def readout_features(
    cls: torch.Tensor,
    proj: torch.Tensor,
    bn_cls: torch.Tensor,
    bn_proj: torch.Tensor,
    readout: str,
) -> torch.Tensor:
    """Select the inference feature. ``before``/``after`` = pre/post BN neck."""
    if readout == "concat_before":
        return torch.cat([cls, proj], dim=1)
    if readout == "concat_after":
        return torch.cat([bn_cls, bn_proj], dim=1)
    if readout == "cls_before":
        return cls
    if readout == "cls_after":
        return bn_cls
    if readout == "proj_before":
        return proj
    if readout == "proj_after":
        return bn_proj
    raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")


class CLIPFGDI(nn.Module):
    """CLIP-FGDI network: image tower + BN necks + heads (+ text side for training).

    Args:
        vision: Image tower (OpenAI weights already loaded).
        num_classes: Training identities (sizes the classifiers and prompts).
        readout: Inference feature, one of :data:`READOUTS`.
        text: Text tower; ``None`` builds an image-only network for inference.
        tokenizer: Needed with ``text``.
        num_domains: Source domains; needed with ``text``.
        epsilon: Gradient-reversal strength on the adversarial domain classifier.
    """

    def __init__(
        self,
        vision: VisionTower,
        num_classes: int,
        readout: str = "concat_before",
        text: TextTower | None = None,
        tokenizer: Tokenizer | None = None,
        num_domains: int = 1,
        epsilon: float = 0.1,
    ) -> None:
        super().__init__()
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
        self.readout = readout
        self.epsilon = epsilon
        self.num_classes = num_classes
        self.num_domains = num_domains
        self.image_encoder = vision
        self.bottleneck = nn.BatchNorm1d(VISION_WIDTH)
        self.bottleneck_proj = nn.BatchNorm1d(EMBED_DIM)
        for neck in (self.bottleneck, self.bottleneck_proj):
            neck.bias.requires_grad_(False)
            neck.apply(_init_kaiming)
        self.classifier = nn.Linear(VISION_WIDTH, num_classes, bias=False)
        self.classifier_proj = nn.Linear(EMBED_DIM, num_classes, bias=False)
        self.classifier.apply(_init_classifier)
        self.classifier_proj.apply(_init_classifier)

        self.text_encoder: TextTower | None = None
        if text is not None:
            if tokenizer is None:
                raise ValueError("a text tower needs a tokenizer")
            for param in text.parameters():  # frozen; gradients still reach the prompts
                param.requires_grad_(False)
            self.text_encoder = text
            self.promptlearner = PromptLearner(num_classes, num_domains, text, tokenizer)
            self.dc = DomainClassifier(EMBED_DIM, 128, num_domains)
            self.dcgrl = DomainClassifier(EMBED_DIM, 128, num_domains)

    # -- image side ---------------------------------------------------------
    def image_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(last, cls, proj)`` class-token features: pre-``ln_post``, post, projected."""
        last, tokens, proj = self.image_encoder(x)
        return last[:, 0], tokens[:, 0], proj[:, 0]

    def train_forward(
        self, x: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        """Training outputs: ``([cls_score, proj_score], [last, cls, proj], proj)``."""
        last, cls, proj = self.image_features(x)
        feat = self.bottleneck(cls)
        feat_proj = self.bottleneck_proj(proj)
        return [self.classifier(feat), self.classifier_proj(feat_proj)], [last, cls, proj], proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inference feature per ``self.readout`` (raw; callers L2-normalise)."""
        _, cls, proj = self.image_features(x)
        return readout_features(
            cls, proj, self.bottleneck(cls), self.bottleneck_proj(proj), self.readout
        )

    # -- text side ----------------------------------------------------------
    def text_features(
        self, label: torch.Tensor, domain: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Prompt text features ``[B, 512]`` for identities (and optional domains)."""
        if self.text_encoder is None:
            raise RuntimeError("this CLIPFGDI was built image-only (with_text=False)")
        prompts = self.promptlearner(label, domain)
        tokenized = (
            self.promptlearner.tokenized_prompts
            if domain is None
            else self.promptlearner.tokenized_prompts_domain
        )
        return self.text_encoder(prompts, tokenized)

    def domain_logits_adversarial(self, text: torch.Tensor) -> torch.Tensor:
        """Domain log-probs through the gradient-reversal layer (identity-prompt stage)."""
        return self.dcgrl(grad_reverse(text, self.epsilon))

    def domain_logits(self, text: torch.Tensor) -> torch.Tensor:
        """Domain log-probs on detached text (domain-prompt stage trains only ``dc``)."""
        return self.dc(text.detach())


def build_model(
    weights: Path | None,
    clip_weights: Path,
    input_size: tuple[int, int],
    stride: int,
    readout: str,
    num_classes: int = 1,
    num_domains: int = 1,
    epsilon: float = 0.1,
    with_text: bool = True,
) -> CLIPFGDI:
    """Build a CLIP-FGDI network, from OpenAI CLIP (training) or a trained checkpoint.

    Args:
        weights: A ``fgdi_*.pth`` checkpoint, or ``None`` to start from CLIP.
        clip_weights: The OpenAI ``ViT-B-16.pt`` (always needed: it provides the
            token embedding the prompts are built from, and the text tower).
        input_size: Input ``(H, W)``.
        stride: Patch stride (16 = the release).
        readout: Inference feature.
        num_classes: Training identities (ignored when ``weights`` is given — the
            checkpoint's heads size the network).
        num_domains: Source domains (same).
        epsilon: Gradient-reversal strength.
        with_text: Keep the text side. ``False`` builds an image-only network and
            loads only the deployed subset of the checkpoint.

    Raises:
        FileNotFoundError: If a weights file is missing.
        RuntimeError: If the checkpoint does not match the network.
    """
    state: dict[str, torch.Tensor] | None = None
    if weights is not None:
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"checkpoint not found: {weights}")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        num_classes = int(state["classifier.weight"].shape[0])
        if "promptlearner.dmctx" in state:
            num_domains = int(state["promptlearner.dmctx"].shape[0])
        pos = state["image_encoder.positional_embedding"]
        grid = ((input_size[0] - 16) // stride + 1, (input_size[1] - 16) // stride + 1)
        if pos.shape[0] != grid[0] * grid[1] + 1:
            raise RuntimeError(
                f"{weights}: positional embedding has {pos.shape[0]} tokens but input_size "
                f"{input_size} / stride {stride} needs {grid[0] * grid[1] + 1}"
            )
    vision, text = build_clip_towers(clip_weights, input_size, stride)
    model = CLIPFGDI(
        vision,
        num_classes,
        readout=readout,
        text=text if with_text else None,
        tokenizer=Tokenizer() if with_text else None,
        num_domains=num_domains,
        epsilon=epsilon,
    )
    if state is not None:
        if not with_text:
            state = {k: v for k, v in state.items() if not k.startswith(TEXT_PREFIXES)}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or [k for k in missing if not k.startswith(TEXT_PREFIXES)]:
            raise RuntimeError(
                f"{weights}: state_dict mismatch missing={missing} unexpected={unexpected}"
            )
        if missing:
            logger.warning(
                "%s: text side not in checkpoint (%d keys kept from CLIP)", weights, len(missing)
            )
    return model


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def supcon_loss(
    anchors: torch.Tensor,
    contrasts: torch.Tensor,
    anchor_labels: torch.Tensor,
    contrast_labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Supervised contrastive loss between two sets (CLIP-ReID's ``SupConLoss``).

    For each anchor, the mean log-probability of its same-identity contrasts under a
    softmax over all contrasts (Khosla et al. 2020, as used by CLIP-ReID with
    temperature 1 and unnormalised features).
    """
    anchors, contrasts = anchors.float(), contrasts.float()
    mask = (anchor_labels.unsqueeze(1) == contrast_labels.unsqueeze(0)).float()
    logits = anchors @ contrasts.t() / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits - torch.log(torch.exp(logits).sum(1, keepdim=True))
    mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
    return -mean_log_prob_pos.mean()


def apn_loss(
    image: torch.Tensor, text_p: torch.Tensor, text_n: torch.Tensor, mode: str = "as_released"
) -> torch.Tensor:
    """CLIP-FGDI's anchor/positive/negative loss between an image and its two prompts.

    ``soft_margin(d_an - d_ap)`` where, in ``as_released`` mode, ``d`` is the cosine
    *similarity* exactly as the public ``APNLoss`` computes it; ``distance`` mode
    uses ``1 - cos``. The release's ``inf`` fallback to a 0.3 hinge is kept.

    Args:
        image: ``[B, 512]`` projected image features.
        text_p: ``[B, 512]`` domain-free identity prompt features.
        text_n: ``[B, 512]`` domain-specific identity prompt features.
        mode: ``as_released`` or ``distance``.
    """
    cos_ap = nnf.cosine_similarity(image.float(), text_p.float(), dim=1, eps=1e-6)
    cos_an = nnf.cosine_similarity(image.float(), text_n.float(), dim=1, eps=1e-6)
    if mode == "as_released":
        d_ap, d_an = cos_ap, cos_an
    elif mode == "distance":
        d_ap, d_an = 1.0 - cos_ap, 1.0 - cos_an
    else:
        raise ValueError(f"apn_mode must be 'as_released' or 'distance', got {mode!r}")
    target = torch.ones_like(d_an)
    loss = nnf.soft_margin_loss(d_an - d_ap, target)
    if torch.isinf(loss):
        loss = nnf.margin_ranking_loss(d_an, d_ap, target, margin=0.3)
    return loss


def ie_lr_factor(
    step: int,
    milestones: tuple[int, ...] = (30, 50),
    gamma: float = 0.1,
    warmup_factor: float = 0.1,
    warmup_steps: int = 10,
) -> float:
    """Image-encoder LR multiplier (CLIP-ReID's ``WarmupMultiStepLR``, linear warm-up).

    ``step`` counts epochs across the prior AND image-encoder stages, as the release
    shares one scheduler between them and steps it before every epoch (so the first
    epoch runs at ``step == 1``).
    """
    factor = 1.0
    if step < warmup_steps:
        alpha = step / warmup_steps
        factor = warmup_factor * (1 - alpha) + alpha
    return factor * gamma ** bisect_right(list(milestones), step)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def domain_labels(split: ReIDSplit, divisor: int) -> tuple[np.ndarray, dict[int, int]]:
    """Per-crop domain index from the pid offset blocks of the combined sets.

    Args:
        split: A split whose paths carry the ORIGINAL pids in their names.
        divisor: Block size of the pid offsets (1,000,000 for ``combined_v*``).

    Returns:
        ``[len(split)]`` compact domain ids and the ``{block: index}`` mapping.
    """
    blocks = np.asarray([parse_market_name(p)[0] // divisor for p in split.paths], dtype=np.int64)
    mapping = {int(b): i for i, b in enumerate(sorted(set(blocks.tolist())))}
    return np.asarray([mapping[int(b)] for b in blocks], dtype=np.int64), mapping


class FGDICropDataset(Dataset):
    """Crops with identity and domain labels."""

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


# -- AugMix (fast-reid's PIL version, as vendored by the release) -------------
def _int_level(level: float, maxval: float) -> int:
    return int(level * maxval / 10)


def _float_level(level: float, maxval: float) -> float:
    return float(level) * maxval / 10.0


def _sample_level(n: float) -> float:
    return float(np.random.uniform(low=0.1, high=n))


def _flip_sign(value: float) -> float:
    return -value if np.random.uniform() > 0.5 else value


def _autocontrast(img: Image.Image, _level: float) -> Image.Image:
    return ImageOps.autocontrast(img)


def _equalize(img: Image.Image, _level: float) -> Image.Image:
    return ImageOps.equalize(img)


def _posterize(img: Image.Image, level: float) -> Image.Image:
    return ImageOps.posterize(img, 4 - _int_level(_sample_level(level), 4))


def _rotate(img: Image.Image, level: float) -> Image.Image:
    return img.rotate(
        _flip_sign(_int_level(_sample_level(level), 30)), resample=Image.Resampling.BILINEAR
    )


def _solarize(img: Image.Image, level: float) -> Image.Image:
    return ImageOps.solarize(img, 256 - _int_level(_sample_level(level), 256))


def _affine(img: Image.Image, matrix: tuple[float, ...]) -> Image.Image:
    return img.transform(
        img.size, Image.Transform.AFFINE, matrix, resample=Image.Resampling.BILINEAR
    )


def _shear_x(img: Image.Image, level: float) -> Image.Image:
    return _affine(img, (1, _flip_sign(_float_level(_sample_level(level), 0.3)), 0, 0, 1, 0))


def _shear_y(img: Image.Image, level: float) -> Image.Image:
    return _affine(img, (1, 0, 0, _flip_sign(_float_level(_sample_level(level), 0.3)), 1, 0))


def _translate_x(img: Image.Image, level: float) -> Image.Image:
    shift = _flip_sign(_int_level(_sample_level(level), img.size[0] / 3))
    return _affine(img, (1, 0, shift, 0, 1, 0))


def _translate_y(img: Image.Image, level: float) -> Image.Image:
    shift = _flip_sign(_int_level(_sample_level(level), img.size[1] / 3))
    return _affine(img, (1, 0, 0, 0, 1, shift))


AUGMIX_OPS: tuple[Callable[[Image.Image, float], Image.Image], ...] = (
    _autocontrast,
    _equalize,
    _posterize,
    _rotate,
    _solarize,
    _shear_x,
    _shear_y,
    _translate_x,
    _translate_y,
)


class AugMix:
    """AugMix (Hendrycks et al. 2020) on PIL images; returns an HWC uint8 array.

    The release's parameters: ``width`` chains of ``depth`` ops at ``severity``,
    Dirichlet/Beta coefficient ``alpha``, applied with probability ``prob``.
    """

    def __init__(
        self,
        prob: float = 0.5,
        alpha: float = 0.1,
        width: int = 3,
        depth: int = 1,
        severity: float = 1.0,
    ) -> None:
        self.prob, self.alpha, self.width, self.depth, self.severity = (
            prob,
            alpha,
            width,
            depth,
            severity,
        )

    def __call__(self, image: Image.Image) -> np.ndarray:
        if random.random() > self.prob:
            return np.asarray(image).copy()
        ws = np.random.dirichlet([self.alpha] * self.width).astype(np.float32)
        m = float(np.random.beta(self.alpha, self.alpha))
        base = np.asarray(image, dtype=np.float32)
        mix = np.zeros_like(base)
        for i in range(self.width):
            aug = image.copy()
            depth = self.depth if self.depth > 0 else int(np.random.randint(1, 4))
            for _ in range(depth):
                op = AUGMIX_OPS[np.random.randint(len(AUGMIX_OPS))]
                aug = op(aug, self.severity)
            mix += ws[i] * np.asarray(aug, dtype=np.float32)
        return ((1 - m) * base + m * mix).astype(np.uint8)


def instance_norm(x: torch.Tensor) -> torch.Tensor:
    """Per-image, per-channel standardisation (``nn.InstanceNorm2d(3)`` on a ``[3,H,W]``)."""
    return nnf.instance_norm(x.unsqueeze(0), eps=_INSTANCE_NORM_EPS).squeeze(0)


def build_train_transform(config: ClipFGDIExperimentConfig) -> Callable:
    """The release's training augmentation at ``model.input_size``."""
    h, w = config.model.input_size
    tr = config.train
    ops: list[Callable] = [
        transforms.Resize((h, w), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomGrayscale(p=tr.gray_scale),
        transforms.Pad(tr.pad),
        transforms.RandomCrop((h, w)),
        transforms.RandomHorizontalFlip(p=tr.horizontal_flip),
        transforms.RandomApply([transforms.ColorJitter(0.15, 0.1, 0.05, 0.05)], p=tr.color_jitter),
        AugMix(prob=tr.aug_mix),
        transforms.ToTensor(),
    ]
    if tr.random_erasing > 0:
        ops.append(transforms.RandomErasing(p=tr.random_erasing, value=_ERASE_FILL))
    ops.append(instance_norm)
    return transforms.Compose(ops)


def build_test_transform(input_size: tuple[int, int]) -> Callable:
    """Deterministic preprocessing — must mirror TRACE's ``clip_fgdi`` adapter."""
    h, w = input_size
    return transforms.Compose(
        [
            transforms.Resize((h, w), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            instance_norm,
        ]
    )


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _adam(groups: list[dict[str, Any]]) -> torch.optim.Adam:
    return torch.optim.Adam(groups)


def _image_encoder_optimizer(model: CLIPFGDI, config: ClipFGDIExperimentConfig) -> torch.optim.Adam:
    """Everything but the text side; biases at ``bias_lr_factor`` x (the release's rule)."""
    tr = config.train
    groups = []
    for name, param in model.named_parameters():
        if name.startswith(TEXT_PREFIXES) or not param.requires_grad:
            continue
        lr = tr.image_encoder_lr * (tr.bias_lr_factor if "bias" in name else 1.0)
        groups.append({"params": [param], "lr": lr, "weight_decay": tr.weight_decay})
    return _adam(groups)


def _prompt_optimizer(
    model: CLIPFGDI, config: ClipFGDIExperimentConfig, domain: bool
) -> torch.optim.Adam:
    """Identity context + adversarial classifier, or domain context + plain classifier."""
    tr = config.train
    ctx = model.promptlearner.dmctx if domain else model.promptlearner.clsctx
    clf = model.dc if domain else model.dcgrl
    groups = [{"params": [ctx], "lr": tr.prompt_lr, "weight_decay": tr.weight_decay}]
    groups += [
        {"params": [p], "lr": tr.domain_classifier_lr, "weight_decay": tr.weight_decay}
        for p in clf.parameters()
    ]
    return _adam(groups)


def _cosine_scheduler(optimizer: torch.optim.Optimizer, epochs: int) -> CosineLRScheduler:
    """CLIP-ReID's prompt-stage schedule: 5 warm-up epochs from 1e-5, cosine to 1e-6."""
    return CosineLRScheduler(
        optimizer,
        t_initial=epochs,
        lr_min=1e-6,
        warmup_t=5,
        warmup_lr_init=1e-5,
        cycle_limit=1,
        t_in_epochs=True,
    )


def _set_lr_factor(optimizer: torch.optim.Optimizer, factor: float) -> None:
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
        group["lr"] = group["initial_lr"] * factor


class _Stats:
    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self.n = 0

    def add(self, **values: float) -> None:
        for k, v in values.items():
            self.totals[k] = self.totals.get(k, 0.0) + v
        self.n += 1

    def mean(self) -> dict[str, float]:
        return {k: v / max(1, self.n) for k, v in self.totals.items()}


def _log_epoch(
    stage: str, epoch: int, epochs: int, stats: dict[str, float], lr: float, sec: float
) -> None:
    body = " ".join(f"{k}={v:.4f}" for k, v in stats.items())
    logger.info("%s %d/%d: %s lr=%.2e %.0fs", stage, epoch, epochs, body, lr, sec)


@torch.no_grad()
def _cache_image_features(
    model: CLIPFGDI, loader: DataLoader, device: str, amp: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Projected CLS features of every training crop (eval mode), with labels and domains."""
    model.eval()
    feats, labels, domains = [], [], []
    for images, pids, doms in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            feats.append(model.image_features(images.to(device, non_blocking=True))[2].float())
        labels.append(pids)
        domains.append(doms)
    return torch.cat(feats), torch.cat(labels).to(device), torch.cat(domains).to(device)


def _train_prompts(
    model: CLIPFGDI,
    cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    config: ClipFGDIExperimentConfig,
    domain_stage: bool,
    log: Callable[[dict[str, float]], None],
) -> None:
    """Stage 2 / 3: learn identity (or domain) prompt context on cached image features."""
    tr = config.train
    feats, labels, domains = cache
    epochs = tr.prompt_domain_epochs if domain_stage else tr.prompt_epochs
    optimizer = _prompt_optimizer(model, config, domain_stage)
    scheduler = _cosine_scheduler(optimizer, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=tr.amp)
    ce = nn.CrossEntropyLoss()
    batch = tr.batch
    n_batches = len(labels) // batch  # the release drops the remainder too
    name = "prompt-domain" if domain_stage else "prompt"
    for epoch in range(1, epochs + 1):
        model.train()
        scheduler.step(epoch)
        stats, start = _Stats(), time.time()
        for i in range(n_batches):
            sl = slice(i * batch, (i + 1) * batch)
            target, domain, image = labels[sl], domains[sl], feats[sl]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=tr.amp):
                if domain_stage:
                    text = model.text_features(target, domain)
                    dc_logits = model.domain_logits(text)
                else:
                    text = model.text_features(target)
                    dc_logits = model.domain_logits_adversarial(text)
            loss_i2t = supcon_loss(image, text, target, target)
            loss_t2i = supcon_loss(text, image, target, target)
            dc_loss = ce(dc_logits.float(), domain)
            loss = loss_i2t + loss_t2i + tr.omega * dc_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            stats.add(
                loss=float(loss.item()),
                i2t=float(loss_i2t.item()),
                t2i=float(loss_t2i.item()),
                dc=float(dc_loss.item()),
                dom_acc=float((dc_logits.argmax(1) == domain).float().mean()),
            )
        mean = stats.mean()
        _log_epoch(name, epoch, epochs, mean, optimizer.param_groups[0]["lr"], time.time() - start)
        log({f"{name}/{k}": v for k, v in mean.items()} | {f"{name}/epoch": epoch})


def _id_and_triplet(
    scores: list[torch.Tensor], feats: list[torch.Tensor], target: torch.Tensor, ce: nn.Module
) -> tuple[torch.Tensor, torch.Tensor]:
    id_loss = torch.stack([ce(s.float(), target) for s in scores]).sum()
    tri_loss = torch.stack([batch_hard_triplet_loss(f, target, None) for f in feats]).sum()
    return id_loss, tri_loss


def _train_image_encoder(
    model: CLIPFGDI,
    loader: DataLoader,
    config: ClipFGDIExperimentConfig,
    optimizer: torch.optim.Optimizer,
    lr_step: list[int],
    stage: str,
    epochs: int,
    device: str,
    text_all: torch.Tensor | None,
    text_n_all: torch.Tensor | None,
    log: Callable[[dict[str, float]], None],
    on_epoch_end: Callable[[int], None] | None = None,
) -> None:
    """Stage 1 (prior: ID + triplet) or stage 4 (+ image-to-text CE + APN).

    ``lr_step`` is the one-element mutable epoch counter the two stages share.
    """
    tr = config.train
    scaler = torch.amp.GradScaler("cuda", enabled=tr.amp)
    ce = nn.CrossEntropyLoss(label_smoothing=tr.label_smoothing)
    for epoch in range(1, epochs + 1):
        lr_step[0] += 1
        factor = ie_lr_factor(
            lr_step[0], tr.lr_milestones, tr.lr_gamma, tr.warmup_factor, tr.warmup_epochs
        )
        _set_lr_factor(optimizer, factor)
        model.train()
        stats, start = _Stats(), time.time()
        for images, pids, _doms in loader:
            images = images.to(device, non_blocking=True)
            target = pids.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=tr.amp):
                scores, feats, proj = model.train_forward(images)
                id_loss, tri_loss = _id_and_triplet(scores, feats, target, ce)
                loss = id_loss + tri_loss
                extra: dict[str, float] = {}
                if text_all is not None and text_n_all is not None:
                    logits = proj @ text_all.t()
                    i2t_loss = ce(logits.float(), target)
                    apn = apn_loss(proj, text_all[target], text_n_all[target], tr.apn_mode)
                    loss = loss + (1.0 - tr.beta) * i2t_loss + tr.beta * apn
                    extra = {"i2t": float(i2t_loss.item()), "apn": float(apn.item())}
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            acc = ((scores[0] + scores[1]).argmax(1) == target).float().mean()
            stats.add(
                loss=float(loss.item()),
                id=float(id_loss.item()),
                tri=float(tri_loss.item()),
                acc=float(acc.item()),
                **extra,
            )
        mean = stats.mean()
        _log_epoch(stage, epoch, epochs, mean, optimizer.param_groups[0]["lr"], time.time() - start)
        log({f"{stage}/{k}": v for k, v in mean.items()} | {f"{stage}/epoch": epoch})
        if on_epoch_end is not None:
            on_epoch_end(epoch)


@torch.no_grad()
def _all_text_features(
    model: CLIPFGDI, domain_of_class: torch.Tensor, batch: int, amp: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Domain-free and domain-specific prompt features for every identity.

    The release recomputes both per batch with the prompts frozen; the values are
    the same, so computing them once is a pure speed-up.
    """
    model.eval()
    labels = torch.arange(model.num_classes, device=domain_of_class.device)
    plain, specific = [], []
    for i in range(0, model.num_classes, batch):
        lab = labels[i : i + batch]
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            plain.append(model.text_features(lab).float())
            specific.append(model.text_features(lab, domain_of_class[lab]).float())
    return torch.cat(plain), torch.cat(specific)


def _score_pooled(
    model: CLIPFGDI, data: MarketDataset, input_size: tuple[int, int], device: str
) -> dict[str, float]:
    """Pooled query/gallery retrieval on the training set's own eval split (progress only)."""
    return score_model(model, data, build_test_transform(input_size), device, flip_tta=False)


def train(config: ClipFGDIExperimentConfig) -> Path:
    """Run the four CLIP-FGDI stages on the configured Market-1501-layout dataset.

    Stage checkpoints (``prior.pth``, ``prompts_cls.pth``, ``prompts_domain.pth``) let
    an interrupted run resume at the stage after the last one that completed.

    Args:
        config: The validated experiment configuration.

    Returns:
        Path to ``runs/reid/<name>/fgdi_last.pth``.

    Raises:
        FileNotFoundError: If the dataset, the CLIP checkpoint or the tokenizer is missing.
        ValueError: If the batch cannot form a P x K batch.
    """
    set_seed(config.train.seed, deterministic=False)
    device = resolve_torch_device(config.train.device)
    if not device.startswith("cuda"):
        raise ValueError("CLIP-FGDI training needs a CUDA device (fp16 autocast + GradScaler)")
    tr = config.train
    data = load_market_dataset(config.data.dataset_dir)
    domains, domain_map = domain_labels(data.train, tr.domain_divisor)
    num_domains = len(domain_map)
    out_dir = RUNS_DIR / tr.name
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(
        None,
        config.model.clip_weights,
        config.model.input_size,
        config.model.stride,
        config.model.readout,
        num_classes=data.num_train_pids,
        num_domains=num_domains,
        epsilon=config.model.epsilon,
        with_text=True,
    ).to(device)
    # domain of each (relabelled) identity — one domain per identity by construction
    domain_of_class = torch.zeros(data.num_train_pids, dtype=torch.long)
    domain_of_class[torch.as_tensor(data.train.pids)] = torch.as_tensor(domains)
    domain_of_class = domain_of_class.to(device)

    loader_pk = DataLoader(
        FGDICropDataset(data.train, domains, build_train_transform(config)),
        batch_size=tr.batch,
        sampler=RandomIdentitySampler(data.train, tr.batch, tr.num_instances),
        num_workers=tr.workers,
        pin_memory=True,
        drop_last=True,
    )
    loader_plain = DataLoader(
        FGDICropDataset(data.train, domains, build_test_transform(config.model.input_size)),
        batch_size=tr.batch,
        shuffle=True,
        num_workers=tr.workers,
        pin_memory=True,
    )

    use_wandb = tracking.resolve_wandb_enabled(config.wandb)
    if use_wandb:
        import wandb

        wandb.init(
            project=config.wandb.project,
            entity=config.wandb.entity,
            name=tr.name,
            config=config.model_dump(mode="json"),
        )

    def log(values: dict[str, float]) -> None:
        if use_wandb:
            wandb.log(values)

    logger.info(
        "CLIP-FGDI train: %d ids / %d crops / %d domains %s, batch %dx%d, stages %d+%d+%d+%d, "
        "apn_mode=%s -> %s",
        data.num_train_pids,
        len(data.train.paths),
        num_domains,
        domain_map,
        tr.batch // tr.num_instances,
        tr.num_instances,
        tr.prior_epochs,
        tr.prompt_epochs,
        tr.prompt_domain_epochs,
        tr.image_encoder_epochs,
        tr.apn_mode,
        out_dir,
    )
    ie_optimizer = _image_encoder_optimizer(model, config)
    lr_step = [0]
    prior_ckpt, cls_ckpt, dom_ckpt = (
        out_dir / "prior.pth",
        out_dir / "prompts_cls.pth",
        out_dir / "prompts_domain.pth",
    )

    # Stage 1 — prior
    if prior_ckpt.is_file():
        model.load_state_dict(torch.load(prior_ckpt, map_location=device, weights_only=True))
        lr_step[0] = tr.prior_epochs
        logger.info("resumed after the prior stage from %s", prior_ckpt)
    else:
        _train_image_encoder(
            model,
            loader_pk,
            config,
            ie_optimizer,
            lr_step,
            "prior",
            tr.prior_epochs,
            device,
            None,
            None,
            log,
        )
        torch.save(model.state_dict(), prior_ckpt)

    # Stages 2 + 3 — prompts, on cached image features
    if dom_ckpt.is_file():
        model.promptlearner.load_state_dict(
            torch.load(dom_ckpt, map_location=device, weights_only=True)
        )
        logger.info("resumed after the prompt stages from %s", dom_ckpt)
    else:
        cache = _cache_image_features(model, loader_plain, device, tr.amp)
        if cls_ckpt.is_file():
            model.promptlearner.load_state_dict(
                torch.load(cls_ckpt, map_location=device, weights_only=True)
            )
            logger.info("resumed after the identity-prompt stage from %s", cls_ckpt)
        else:
            _train_prompts(model, cache, config, domain_stage=False, log=log)
            torch.save(model.promptlearner.state_dict(), cls_ckpt)
        _train_prompts(model, cache, config, domain_stage=True, log=log)
        torch.save(model.promptlearner.state_dict(), dom_ckpt)
        del cache
        torch.cuda.empty_cache()

    # Stage 4 — image encoder
    text_all, text_n_all = _all_text_features(model, domain_of_class, tr.batch, tr.amp)

    def on_epoch_end(epoch: int) -> None:
        if tr.eval_period and epoch % tr.eval_period == 0:
            scores = _score_pooled(model, data, config.model.input_size, device)
            logger.info("pooled eval @%d: %s", epoch, scores)
            log({f"pooled/{k}": v for k, v in scores.items()} | {"pooled/epoch": epoch})
        if tr.checkpoint_period and epoch % tr.checkpoint_period == 0:
            torch.save(model.state_dict(), out_dir / f"fgdi_{epoch:03d}.pth")

    _train_image_encoder(
        model,
        loader_pk,
        config,
        ie_optimizer,
        lr_step,
        "image-encoder",
        tr.image_encoder_epochs,
        device,
        text_all,
        text_n_all,
        log,
        on_epoch_end,
    )
    last = out_dir / "fgdi_last.pth"
    torch.save(model.state_dict(), last)
    if use_wandb:
        wandb.finish()
    logger.info("saved %s (TRACE-ready: backend: clip_fgdi, weights_path: <this>)", last)
    return last


# --------------------------------------------------------------------------- #
# Evaluation / inference
# --------------------------------------------------------------------------- #
def _inference_model(config: ClipFGDIExperimentConfig, weights: str, device: str) -> CLIPFGDI:
    model = build_model(
        Path(weights),
        config.model.clip_weights,
        config.model.input_size,
        config.model.stride,
        config.model.readout,
        with_text=False,
    ).to(device)
    model.eval()
    return model


def embed_eval(config: ClipFGDIExperimentConfig, weights: str) -> EmbeddedEval:
    """Embed query/gallery with ``model.readout``, no flip TTA, L2-normalised.

    Args:
        config: Dataset + read-out + device.
        weights: An ``fgdi_*.pth`` checkpoint.

    Returns:
        The query/gallery splits and their features.
    """
    device = resolve_torch_device(config.train.device)
    data = load_market_dataset(config.data.dataset_dir, require_train=False)
    model = _inference_model(config, weights, device)
    transform = build_test_transform(config.model.input_size)
    return embed_query_gallery(model, data, transform, device, flip_tta=False)


def evaluate(
    config: ClipFGDIExperimentConfig, weights: str, split: str = "test", conf: float | None = None
) -> dict[str, float]:
    """mAP / CMC on the query-gallery split with the configured read-out."""
    del split, conf
    return score_embedded(embed_eval(config, weights))


def predict(
    config: ClipFGDIExperimentConfig, weights: str, source: Path, output: Path, conf: float = 0.25
) -> Any:
    """Embed every crop under ``source``; save ``features.npy`` + ``index.csv``."""
    del conf
    device = resolve_torch_device(config.train.device)
    crops = load_crop_dir(source)
    model = _inference_model(config, weights, device)
    feats = extract_features(
        model, crops, build_test_transform(config.model.input_size), device, flip_tta=False
    )
    save_embeddings(output, crops.paths, feats)
    return feats
