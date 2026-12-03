"""Convert a generic timm ViT into a TransReID-layout PersonViT backbone.

PersonViT's advantage comes from person-specific pre-training on LUPerson, which is
research-only ("commercial usage is forbidden"). Fine-tuning a GENERIC backbone
with the same recipe measures how much of the result that pre-training carries —
and a permissively licensed backbone is the fallback if the gap is small.

The default is ``vit_base_patch16_224.augreg_in21k`` (Steiner et al., "How to
train your ViT?", 2021, https://arxiv.org/abs/2106.10270; Apache-2.0): the same
ViT-B/16 geometry as PersonViT (12 blocks, 768 wide, qkv bias, CLS pooling, no
register tokens) and the same mean=std=0.5 input normalisation, so the result is
a drop-in ``backend: personvit`` checkpoint for TRACE. Two things change:

- ``pos_embed`` is resampled from the 14x14 grid (224x224) to the ReID grid
  (16x8 for 256x128), bicubically via timm — TRACE checks that token count.
- The ImageNet head is dropped; ``build_model`` initialises BNNeck and the
  identity classifier fresh, as for the other backbone-only starts.

``--any-arch`` converts ANY timm image encoder (SigLIP 2, OpenAI CLIP, MetaCLIP,
DINOv3, Perception Encoder, ...) for the ``model.timm_arch`` path of ``reid_personvit``
instead — not TRACE-loadable, for benchmarking backbones. timm itself resamples any
absolute position embedding to the ReID grid on load (RoPE models need nothing); the
model's own input normalisation (CLIP / ImageNet mean/std, ...) is folded into the
patch embedding so the 0.5/0.5 ReID pipeline feeds it exactly what it was pretrained
on (see :func:`fold_input_norm`).

Usage (from the repo root, conda env ``persondet``):
    python -m curation.convert_timm_vit
    python -m curation.convert_timm_vit --any-arch --model vit_base_patch16_siglip_256.v2_webli \
        --dst assets/model/reid/siglip2b_256x128_backbone.pth
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import cast

import torch

logger = logging.getLogger("curation.timm_vit")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "vit_base_patch16_224.augreg_in21k"
DEFAULT_OUT = REPO_ROOT / "assets/model/reid/vitb16_augreg_in21k_256x128_backbone.pth"
REID_INPUT_SIZE = (256, 128)

# The ReID pipeline's input normalisation (reid_personvit.PIXEL_MEAN / PIXEL_STD).
REID_MEAN = (0.5, 0.5, 0.5)
REID_STD = (0.5, 0.5, 0.5)

# ImageNet classifier / pre-logits tensors; ReID trains its own head.
DROP_PREFIXES = ("head.", "fc_norm.", "pre_logits.")


def convert(model_name: str, dst: Path, input_size: tuple[int, int]) -> None:
    """Write a timm ViT as a TransReID ``base.*`` state-dict at the ReID resolution.

    Args:
        model_name: timm model name with pretrained weights.
        dst: Destination ``.pth``.
        input_size: ``(H, W)`` the ReID model will run at.

    Raises:
        ValueError: If the model is not a class-token ViT with absolute position
            embeddings and no register tokens, or ``input_size`` is not a multiple
            of its patch size — the shapes TRACE's loader accepts.
    """
    import timm
    from timm.layers import resample_abs_pos_embed

    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    patch = model.patch_embed.patch_size[0]
    if model.num_reg_tokens or model.cls_token is None or model.pos_embed is None:
        raise ValueError(
            f"{model_name}: need a CLS-token ViT with absolute pos_embed, no registers"
        )
    if input_size[0] % patch or input_size[1] % patch:
        raise ValueError(f"input_size {input_size} is not a multiple of patch {patch}")

    state = {k: v for k, v in model.state_dict().items() if not k.startswith(DROP_PREFIXES)}
    grid = (input_size[0] // patch, input_size[1] // patch)
    state["pos_embed"] = resample_abs_pos_embed(
        state["pos_embed"], new_size=list(grid), num_prefix_tokens=1
    )
    backbone = {f"base.{k}": v for k, v in state.items()}

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(backbone, dst)
    logger.info(
        "wrote %s — %s, %d tensors, pos_embed=%s (grid %dx%d)",
        dst,
        model_name,
        len(backbone),
        tuple(backbone["base.pos_embed"].shape),
        *grid,
    )


def fold_input_norm(
    model: torch.nn.Module,
    src_mean: tuple[float, ...],
    src_std: tuple[float, ...],
    dst_mean: tuple[float, ...] = REID_MEAN,
    dst_std: tuple[float, ...] = REID_STD,
) -> None:
    """Make ``model`` see ``dst``-normalised input (default the ReID 0.5/0.5) as ``src``, exactly.

    ``x_src = scale * x_reid + shift`` per channel. The scale goes into the patch
    conv weight. The shift, a constant per channel, becomes a constant vector added
    to every PATCH token: it goes into the patch conv bias when there is one
    (ImageNet ViTs, DINOv3), else into the patch slots of ``pos_embed`` (CLIP's
    patch conv has no bias). Exact because the stride == kernel patch conv has no
    padding.

    Args:
        model: A timm ViT-style model with ``patch_embed.proj`` and a patch bias
            and/or an absolute ``pos_embed``.
        src_mean: Per-channel mean the model was pretrained with.
        src_std: Per-channel std the model was pretrained with.
        dst_mean: Per-channel mean of the input pipeline it will be fed.
        dst_std: Per-channel std of the input pipeline it will be fed.

    Raises:
        ValueError: If the model has neither a patch bias nor an absolute
            ``pos_embed`` to carry the shift.
    """
    s_mean, s_std = torch.tensor(src_mean), torch.tensor(src_std)
    scale = torch.tensor(dst_std) / s_std
    shift = (torch.tensor(dst_mean) - s_mean) / s_std
    patch_embed = cast(torch.nn.Module, model.patch_embed)
    proj = cast(torch.nn.Conv2d, patch_embed.proj)
    pos_embed = cast("torch.Tensor | None", getattr(model, "pos_embed", None))
    if proj.bias is None and pos_embed is None:
        raise ValueError("fold_input_norm: no patch bias and no absolute pos_embed to fold into")
    with torch.no_grad():
        weight = proj.weight  # [D, 3, k, k]
        delta = (weight.sum(dim=(2, 3)) * shift[None, :]).sum(dim=1)  # [D]
        weight.mul_(scale[None, :, None, None])
        if proj.bias is not None:
            proj.bias += delta
        elif pos_embed is not None:
            pos_embed[:, model.num_prefix_tokens :] += delta


def convert_any(model_name: str, dst: Path, input_size: tuple[int, int]) -> None:
    """Write any timm image encoder as a ``base.*`` state-dict for ``model.timm_arch``.

    Args:
        model_name: timm model name with pretrained weights (``arch.tag``).
        dst: Destination ``.pth``.
        input_size: ``(H, W)`` the ReID model will run at.

    Raises:
        ValueError: If the model has neither a patch bias nor an absolute ``pos_embed``
            to fold the input shift into.
    """
    import timm

    model = timm.create_model(model_name, pretrained=True, img_size=input_size, num_classes=0)
    cfg = model.pretrained_cfg
    fold_input_norm(model, tuple(cfg["mean"]), tuple(cfg["std"]))
    backbone = {f"base.{k}": v for k, v in model.state_dict().items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(backbone, dst)
    logger.info(
        "wrote %s — %s (mean %s std %s folded to 0.5/0.5), %d tensors, pos_embed=%s. "
        "Train/eval with model.timm_arch: %s",
        dst,
        model_name,
        cfg["mean"],
        cfg["std"],
        len(backbone),
        None if getattr(model, "pos_embed", None) is None else tuple(model.pos_embed.shape),
        model_name.split(".")[0],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="timm model name")
    ap.add_argument("--dst", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--any-arch",
        action="store_true",
        help="convert any timm encoder for model.timm_arch (not TRACE-loadable)",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    (convert_any if args.any_arch else convert)(args.model, args.dst, REID_INPUT_SIZE)


if __name__ == "__main__":
    main()
