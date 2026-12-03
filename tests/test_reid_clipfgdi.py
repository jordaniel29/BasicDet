"""Tests for the CLIP-FGDI pipeline: prompts, losses, schedule, data, read-outs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from basicdet.models import reid_clipfgdi as fgdi
from basicdet.models.clip_tower import DEFAULT_CLIP_WEIGHTS, Tokenizer, VisionTower
from basicdet.models.reid_data import ReIDSplit
from basicdet.utils.config import ClipFGDIExperimentConfig, load_experiment

REPO = Path(__file__).resolve().parent.parent
CLIP_WEIGHTS = DEFAULT_CLIP_WEIGHTS.expanduser()
needs_clip = pytest.mark.skipif(not CLIP_WEIGHTS.is_file(), reason="OpenAI ViT-B-16.pt not cached")


# --------------------------------------------------------------------------- #
# losses and schedule
# --------------------------------------------------------------------------- #
def test_apn_loss_as_released_treats_similarity_as_distance() -> None:
    # Image aligned with the "negative" prompt: the released form is happy (small loss),
    # the distance form is not — the two readings differ exactly in sign.
    img = torch.tensor([[1.0, 0.0]])
    text_p = torch.tensor([[0.0, 1.0]])
    text_n = torch.tensor([[1.0, 0.0]])
    released = fgdi.apn_loss(img, text_p, text_n, "as_released")
    distance = fgdi.apn_loss(img, text_p, text_n, "distance")
    # cos_ap = 0, cos_an = 1 -> released: log(1 + e^-1); distance: d_ap=1, d_an=0 -> log(1 + e^1)
    assert released.item() == pytest.approx(math.log1p(math.exp(-1.0)))
    assert distance.item() == pytest.approx(math.log1p(math.exp(1.0)))
    with pytest.raises(ValueError, match="apn_mode"):
        fgdi.apn_loss(img, text_p, text_n, "nope")


def test_supcon_loss_known_answer() -> None:
    # Two anchors, two contrasts, one positive each, logits = identity matrix.
    a = torch.eye(2)
    labels = torch.tensor([0, 1])
    loss = fgdi.supcon_loss(a, a, labels, labels)
    # per anchor: -log(e^1 / (e^1 + e^0))
    assert loss.item() == pytest.approx(-math.log(math.e / (math.e + 1.0)))


def test_supcon_loss_averages_over_several_positives() -> None:
    anchors = torch.tensor([[1.0, 0.0]])
    contrasts = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    loss = fgdi.supcon_loss(anchors, contrasts, torch.tensor([7]), torch.tensor([7, 3, 7]))
    z = math.log(2 * math.e + 1.0)
    assert loss.item() == pytest.approx(-((1 - z) + (1 - z)) / 2)


def test_grad_reverse_flips_and_scales_the_gradient() -> None:
    x = torch.ones(3, requires_grad=True)
    y = fgdi.grad_reverse(x, 0.1)
    assert torch.equal(y, x)
    y.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.full((3,), -0.1))


def test_ie_lr_factor_matches_the_released_log() -> None:
    # The release's train_log shows the prior stage's first epoch at 9.50e-07 = 5e-6 x 0.19.
    assert fgdi.ie_lr_factor(1) == pytest.approx(0.19)
    assert fgdi.ie_lr_factor(0) == pytest.approx(0.1)
    assert fgdi.ie_lr_factor(10) == pytest.approx(1.0)
    assert fgdi.ie_lr_factor(29) == pytest.approx(1.0)
    assert fgdi.ie_lr_factor(30) == pytest.approx(0.1)
    assert fgdi.ie_lr_factor(50) == pytest.approx(0.01)
    assert fgdi.ie_lr_factor(63) == pytest.approx(0.01)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def test_domain_labels_from_pid_blocks(tmp_path: Path) -> None:
    names = ["2_c1_a.jpg", "1010002_c3_b.jpg", "4000001_c9_c.jpg", "1020000_c3_d.jpg"]
    paths = [tmp_path / n for n in names]
    split = ReIDSplit(paths, np.zeros(4, np.int64), np.zeros(4, np.int64))
    domains, mapping = fgdi.domain_labels(split, 1_000_000)
    assert mapping == {0: 0, 1: 1, 4: 2}
    assert domains.tolist() == [0, 1, 2, 1]


def test_augmix_returns_uint8_array_of_the_same_size() -> None:
    np.random.seed(0)
    img = Image.fromarray(np.random.randint(0, 255, (40, 24, 3), dtype=np.uint8))
    out = fgdi.AugMix(prob=1.0)(img)
    assert out.shape == (40, 24, 3) and out.dtype == np.uint8
    assert not np.array_equal(out, np.asarray(img))
    skipped = fgdi.AugMix(prob=0.0)(img)
    assert np.array_equal(skipped, np.asarray(img))


def test_instance_norm_standardises_each_channel() -> None:
    x = torch.rand(3, 8, 8) * 5 + 2
    y = fgdi.instance_norm(x)
    assert torch.allclose(y.mean(dim=(1, 2)), torch.zeros(3), atol=1e-5)
    assert torch.allclose(y.var(dim=(1, 2), unbiased=False), torch.ones(3), atol=1e-3)


def test_test_transform_is_square_instance_normalised() -> None:
    img = Image.fromarray(np.random.randint(0, 255, (100, 50, 3), dtype=np.uint8))
    x = fgdi.build_test_transform((224, 224))(img)
    assert x.shape == (3, 224, 224)
    assert torch.allclose(x.mean(dim=(1, 2)), torch.zeros(3), atol=1e-4)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def test_readout_dims() -> None:
    cls, proj = torch.zeros(2, 768), torch.zeros(2, 512)
    for name, dim in fgdi.READOUT_DIM.items():
        assert fgdi.readout_features(cls, proj, cls, proj, name).shape == (2, dim)
    with pytest.raises(ValueError, match="readout"):
        fgdi.readout_features(cls, proj, cls, proj, "cls")


def test_vision_tower_three_way_output_and_pos_embed_grid() -> None:
    tower = VisionTower(input_size=(64, 32), stride=16, width=32, layers=2, heads=2, output_dim=8)
    assert tower.grid == (4, 2)
    assert tower.positional_embedding.shape == (9, 32)
    last, tokens, proj = tower(torch.randn(2, 3, 64, 32))
    assert last.shape == (2, 9, 32) and tokens.shape == (2, 9, 32) and proj.shape == (2, 9, 8)


def test_resample_pos_embed_keeps_class_token() -> None:
    from basicdet.models.clip_tower import resample_pos_embed

    pos = torch.randn(1 + 4 * 4, 6)
    out = resample_pos_embed(pos, (2, 3))
    assert out.shape == (1 + 6, 6)
    assert torch.equal(out[0], pos[0])
    assert torch.equal(resample_pos_embed(pos, (4, 4)), pos)


@needs_clip
def test_prompt_learner_token_layout() -> None:
    # The learnable contexts must sit exactly where the "X" placeholders are.
    from basicdet.models.clip_tower import TextTower, load_clip_state_dict

    tok = Tokenizer()
    text = TextTower()
    state = load_clip_state_dict(CLIP_WEIGHTS)
    text.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith("visual.") and k != "logit_scale"}
    )
    pl = fgdi.PromptLearner(num_classes=3, num_domains=2, text=text, tokenizer=tok)
    ids = tok.tokenize(fgdi.PROMPT_CLS)[0]
    ids_dom = tok.tokenize(fgdi.PROMPT_DOMAIN)[0]
    x_id = tok._impl.encode("x")[0]
    assert ids[5:9].tolist() == [x_id] * 4
    assert ids_dom[5:9].tolist() == [x_id] * 4 and ids_dom[11].item() == x_id
    label = torch.tensor([2, 0])
    prompts = pl(label)
    assert prompts.shape == (2, 77, 512)
    assert torch.equal(prompts[:, 5:9], pl.clsctx[label])
    assert torch.equal(prompts[0, :5], text.token_embedding(ids[:5]))
    assert torch.equal(prompts[0, 9:], text.token_embedding(ids[9:]))
    prompts_dom = pl(label, torch.tensor([1, 0]))
    assert torch.equal(prompts_dom[:, 5:9], pl.clsctx[label].detach())
    assert torch.equal(prompts_dom[:, 11:12], pl.dmctx[torch.tensor([1, 0])])
    assert torch.equal(prompts_dom[0, 9:11], text.token_embedding(ids_dom[9:11]))
    assert torch.equal(prompts_dom[0, 12:], text.token_embedding(ids_dom[12:]))
    assert not prompts_dom.requires_grad or prompts_dom.grad_fn is not None


@needs_clip
def test_build_model_round_trips_and_loads_image_only(tmp_path: Path) -> None:
    model = fgdi.build_model(
        None, CLIP_WEIGHTS, (224, 224), 16, "concat_before", num_classes=5, num_domains=3
    )
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        feat = model(x)
        text = model.text_features(torch.tensor([0, 4]))
        text_dom = model.text_features(torch.tensor([0, 4]), torch.tensor([2, 1]))
    assert feat.shape == (2, 1280) and text.shape == (2, 512) and text_dom.shape == (2, 512)
    ckpt = tmp_path / "fgdi_last.pth"
    torch.save(model.state_dict(), ckpt)
    lean = fgdi.build_model(ckpt, CLIP_WEIGHTS, (224, 224), 16, "proj_after", with_text=False)
    assert lean.text_encoder is None and lean.num_classes == 5
    lean.eval()
    with torch.no_grad():
        assert lean(x).shape == (2, 512)
        _, cls, proj = lean.image_features(x)
        _, cls0, proj0 = model.image_features(x)
    assert torch.allclose(cls, cls0) and torch.allclose(proj, proj0)
    with pytest.raises(RuntimeError, match="positional embedding"):
        fgdi.build_model(ckpt, CLIP_WEIGHTS, (256, 128), 16, "cls_after", with_text=False)


@needs_clip
def test_checkpoint_loads_into_trace_vision_encoder(tmp_path: Path) -> None:
    # TRACE's piaspace_clip_reid encoder (OpenAI visual.* names) must take the image
    # tower as-is — that is the deployment contract the adapter relies on.
    import sys

    packages = REPO.parent / "TRACE_SSAVE-AI-MVP" / "packages"
    pkg = packages / "piaspace-clip-reid" / "src"
    if not (pkg / "piaspace_clip_reid").is_dir():
        pytest.skip("TRACE repo not checked out next to this one")
    # piaspace_clip_reid/__init__ imports its engine module, which needs the sibling runtime.
    for entry in (pkg, packages / "piaspace-trt-runtime" / "src"):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))
    from piaspace_clip_reid.vision_encoder import CLIPVisionEncoder

    model = fgdi.build_model(None, CLIP_WEIGHTS, (224, 224), 16, "cls_after", num_classes=2)
    state = model.state_dict()
    trunk = {
        k[len("image_encoder.") :]: v for k, v in state.items() if k.startswith("image_encoder.")
    }
    trunk.pop("proj")
    trunk.update({k: v for k, v in state.items() if k.startswith("bottleneck.")})
    enc = CLIPVisionEncoder(stride=16, input_resolution=(224, 224))
    missing, unexpected = enc.load_state_dict(trunk, strict=True)
    assert not missing and not unexpected
    model.eval()
    enc.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(enc(x), model(x), atol=1e-4)


def test_config_loads_example_and_experiment() -> None:
    cfg = load_experiment(REPO / "configs" / "reid" / "example_clipfgdi.yaml")
    assert isinstance(cfg, ClipFGDIExperimentConfig)
    assert cfg.train.prompt_epochs == 120 and cfg.model.readout == "concat_before"
    with pytest.raises(Exception, match="readout"):
        ClipFGDIExperimentConfig.model_validate(
            {"data": {"dataset_dir": "x"}, "model": {"readout": "cls"}}
        )
