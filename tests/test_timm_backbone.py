"""Any-timm backbone path of reid_personvit: exact normalisation fold + build/reload."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from curation.convert_timm_vit import REID_MEAN, REID_STD, fold_input_norm

_HW = (32, 16)
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _tiny_vit(**kwargs):  # noqa: ANN003, ANN202 — thin timm factory
    from timm.models.vision_transformer import VisionTransformer

    torch.manual_seed(0)
    return VisionTransformer(
        img_size=_HW, patch_size=8, embed_dim=64, depth=1, num_heads=1, num_classes=0, **kwargs
    ).eval()


def _normalise(
    pixels: torch.Tensor, mean: tuple[float, ...], std: tuple[float, ...]
) -> torch.Tensor:
    return (pixels - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]


@pytest.mark.parametrize(
    "kwargs",
    [
        # CLIP-like: class token, pre-norm, patch conv WITHOUT bias.
        {"class_token": True, "global_pool": "token", "pre_norm": True},
        # SigLIP-like: no class token, attention-pool (MAP) read-out.
        {"class_token": False, "global_pool": "map"},
    ],
)
def test_fold_input_norm_is_exact(kwargs: dict) -> None:
    model = _tiny_vit(**kwargs)
    for p in model.parameters():  # off the trivial init so the check bites
        torch.nn.init.normal_(p, std=0.05)
    pixels = torch.rand(2, 3, *_HW)
    with torch.no_grad():
        expected = model(_normalise(pixels, _CLIP_MEAN, _CLIP_STD))
        fold_input_norm(model, _CLIP_MEAN, _CLIP_STD)
        got = model(_normalise(pixels, REID_MEAN, REID_STD))
    assert torch.allclose(got, expected, atol=1e-5)


def _tiny_eva(**kwargs):  # noqa: ANN003, ANN202 — DINOv3-like: RoPE, registers, patch bias
    from timm.models.eva import Eva

    torch.manual_seed(0)
    return Eva(
        img_size=_HW,
        patch_size=8,
        embed_dim=64,
        depth=1,
        num_heads=1,
        num_classes=0,
        use_abs_pos_emb=False,
        use_rot_pos_emb=True,
        num_reg_tokens=2,
        dynamic_img_size=True,
        **kwargs,
    ).eval()


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@pytest.mark.parametrize("global_pool", ["token", "avg"])
def test_fold_input_norm_into_patch_bias_is_exact(global_pool: str) -> None:
    model = _tiny_eva(global_pool=global_pool)
    assert model.pos_embed is None and model.patch_embed.proj.bias is not None
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    pixels = torch.rand(2, 3, *_HW)
    with torch.no_grad():
        expected = model(_normalise(pixels, _IMAGENET_MEAN, _IMAGENET_STD))
        fold_input_norm(model, _IMAGENET_MEAN, _IMAGENET_STD)
        got = model(_normalise(pixels, REID_MEAN, REID_STD))
    assert torch.allclose(got, expected, atol=1e-5)


def test_fold_input_norm_needs_a_carrier() -> None:
    from timm.models.vision_transformer import VisionTransformer

    model = VisionTransformer(
        img_size=_HW, patch_size=8, embed_dim=64, depth=1, num_heads=1, num_classes=0
    )
    model.pos_embed = None
    model.patch_embed.proj.bias = None
    with pytest.raises(ValueError, match="no patch bias and no absolute pos_embed"):
        fold_input_norm(model, _IMAGENET_MEAN, _IMAGENET_STD)


def _timm_checkpoint(path: Path, arch: str) -> None:
    import timm

    model = timm.create_model(arch, pretrained=False, img_size=_HW, num_classes=0)
    torch.save({f"base.{k}": v for k, v in model.state_dict().items()}, path)


def test_timm_arch_build_and_reload(tmp_path: Path) -> None:
    from basicdet.models.reid_personvit import build_model

    arch = "vit_tiny_patch16_224"
    src = tmp_path / "backbone.pth"
    _timm_checkpoint(src, arch)
    model = build_model(src, num_classes=5, input_size=_HW, drop_path_rate=0.0, timm_arch=arch)
    model.train()
    logits, pre_bn = model(torch.randn(4, 3, *_HW))
    assert logits.shape == (4, 5) and pre_bn.shape == (4, 192)

    ours = tmp_path / "transformer_last.pth"
    torch.save(model.state_dict(), ours)
    reloaded = build_model(ours, num_classes=1, input_size=_HW, drop_path_rate=0.0, timm_arch=arch)
    model.eval()
    reloaded.eval()
    images = torch.randn(2, 3, *_HW)
    with torch.no_grad():
        assert torch.allclose(model(images), reloaded(images), atol=1e-6)


def test_timm_arch_mismatch_fails_loudly(tmp_path: Path) -> None:
    from basicdet.models.reid_personvit import build_model

    src = tmp_path / "backbone.pth"
    _timm_checkpoint(src, "vit_tiny_patch16_224")
    with pytest.raises(RuntimeError, match="does not match timm"):
        build_model(src, num_classes=3, input_size=_HW, timm_arch="vit_small_patch16_224")


def test_timm_global_pool_override_changes_the_readout(tmp_path: Path) -> None:
    """``timm_global_pool`` reaches timm: CLS vs mean-of-patches read-outs differ.

    A DINOv3-style Eva (``use_fc_norm=False``) has the same parameters under both
    poolings, so one backbone checkpoint loads into both builds.
    """
    from basicdet.models.reid_personvit import build_model

    arch = "vit_tiny_patch16_dinov3_qkvb"
    src = tmp_path / "backbone.pth"
    _timm_checkpoint(src, arch)
    default = build_model(src, 1, _HW, 0.0, timm_arch=arch).eval()
    token = build_model(src, 1, _HW, 0.0, timm_arch=arch, timm_global_pool="token").eval()
    assert default.base.global_pool == "avg" and token.base.global_pool == "token"
    images = torch.randn(2, 3, *_HW)
    with torch.no_grad():
        assert not torch.allclose(token(images), default(images))
