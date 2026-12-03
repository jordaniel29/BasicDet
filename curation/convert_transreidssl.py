"""Resample a released TransReID-SSL checkpoint to another ReID input resolution.

TransReID-SSL (Luo et al., "Self-Supervised Pre-Training for Transformer-Based Person
Re-Identification", 2021, https://arxiv.org/abs/2111.12084; MIT code, DINO on LUPerson)
ships its ViT-B/16 + IBN-conv-stem ("ics") ReID weights at 384x128. ``reid_personvit``
deliberately never interpolates the position embedding at load time (TRACE's adapter
checks the token count), so a different resolution needs a converted checkpoint — the
same split of responsibilities as :mod:`curation.convert_timm_vit`.

Only ``base.pos_embed`` changes: its patch grid is resampled bicubically via timm
(24x8 -> 16x8 for 384x128 -> 256x128); the class-token slot is kept as is. The
TransReID layout (``base.*``, ``bottleneck.*``, ``classifier.*``) is preserved, so the
result loads through ``reid_personvit.build_model`` like the original.

Usage (from the repo root, conda env ``persondet``):
    python -m curation.convert_transreidssl \
        --src assets/model/reid/public_released/transreidssl_vitb16ics_384x128_msmt17.pth \
        --dst assets/model/reid/public_released/transreidssl_vitb16ics_256x128_msmt17.pth
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

logger = logging.getLogger("curation.transreidssl")

PATCH = 16  # effective patch side of every TransReID-SSL ViT, conv stem or not
DEFAULT_SIZE = (256, 128)


def convert(src: Path, dst: Path, input_size: tuple[int, int]) -> None:
    """Write ``src`` with its position embedding resampled to ``input_size``.

    Args:
        src: Released TransReID-layout checkpoint.
        dst: Destination ``.pth``.
        input_size: ``(H, W)`` the ReID model will run at.

    Raises:
        FileNotFoundError: If ``src`` does not exist.
        ValueError: If ``input_size`` is not a multiple of the patch, or the source
            embedding is not a 1 + H*W token grid.
    """
    from timm.layers import resample_abs_pos_embed

    if not src.is_file():
        raise FileNotFoundError(f"checkpoint not found: {src}")
    if input_size[0] % PATCH or input_size[1] % PATCH:
        raise ValueError(f"input_size {input_size} is not a multiple of patch {PATCH}")

    state = torch.load(src, map_location="cpu", weights_only=True)
    pos = state["base.pos_embed"]
    n_patch = pos.shape[1] - 1
    # TransReID crops are portrait 2:1 or 3:1; the width side is always 128 / 16 = 8.
    old_w = 8
    if n_patch % old_w:
        raise ValueError(f"{src.name}: {n_patch} patch tokens is not an H x {old_w} grid")
    old_grid = (n_patch // old_w, old_w)
    new_grid = (input_size[0] // PATCH, input_size[1] // PATCH)
    state["base.pos_embed"] = resample_abs_pos_embed(
        pos, new_size=list(new_grid), old_size=list(old_grid), num_prefix_tokens=1
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, dst)
    logger.info("wrote %s — pos_embed grid %dx%d -> %dx%d", dst, *old_grid, *new_grid)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--input-size", type=int, nargs=2, default=list(DEFAULT_SIZE))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    convert(args.src, args.dst, (args.input_size[0], args.input_size[1]))


if __name__ == "__main__":
    main()
