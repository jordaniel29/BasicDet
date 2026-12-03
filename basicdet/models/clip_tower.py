"""OpenAI CLIP ViT-B/16 image + text towers, loadable from the released ``ViT-B-16.pt``.

A trimmed, fp32 re-statement of OpenAI's ``clip/model.py`` (MIT) with the two changes
CLIP-ReID (Syliz517/CLIP-ReID, MIT) makes for re-identification: a configurable
patch stride (overlapping patches when ``stride < patch``) and a non-square input
grid with the positional embedding resampled to it. Parameter names follow the
released checkpoint (``visual.conv1.weight`` -> ``conv1.weight`` and so on), so a
``visual.*`` state-dict loads unchanged and a trained tower drops into TRACE's
``piaspace_clip_reid`` encoder, which uses the same names.

Why not ``import clip``: the pip package is not in the env, its vision tower cannot
take a stride or a rectangular grid, and CLIP-ReID's copy sits in
``third_party/CLIP-ReID`` under module names (``model``, ``datasets``, ``utils``)
too generic to import in-process. Only the BPE tokenizer is borrowed from that
checkout, by file path, so no top-level name is shadowed.
"""

from __future__ import annotations

import importlib.util
import math
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as nnf

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CLIPREID_DIR = _REPO_ROOT / "third_party" / "CLIP-ReID"
_TOKENIZER_FILE = CLIPREID_DIR / "model" / "clip" / "simple_tokenizer.py"

# The released OpenAI checkpoint; CLIP-ReID and CLIP-FGDI both start from it.
DEFAULT_CLIP_WEIGHTS = Path("~/.cache/clip/ViT-B-16.pt")

CONTEXT_LENGTH = 77
VISION_WIDTH = 768
VISION_LAYERS = 12
VISION_HEADS = 12
VISION_PATCH = 16
EMBED_DIM = 512
TEXT_WIDTH = 512
TEXT_LAYERS = 12
TEXT_HEADS = 8
VOCAB_SIZE = 49408


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    """Pre-LN transformer block; ``attn_mask`` makes it causal for the text tower."""

    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor | None = None) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, d_model * 4)),
                    ("gelu", QuickGELU()),
                    ("c_proj", nn.Linear(d_model * 4, d_model)),
                ]
            )
        )
        self.ln_2 = nn.LayerNorm(d_model)
        self.attn_mask = attn_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = None
        if self.attn_mask is not None:
            mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False, attn_mask=mask)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(
        self, width: int, layers: int, heads: int, attn_mask: torch.Tensor | None = None
    ) -> None:
        super().__init__()
        self.resblocks = nn.Sequential(
            *[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.resblocks(x)
        return out


class VisionTower(nn.Module):
    """CLIP ViT image tower with the CLIP-ReID three-way output.

    ``forward`` returns ``(tokens_after_11_blocks, ln_post(tokens), ln_post(tokens) @ proj)``
    with the class token at index 0 of each, which is what CLIP-ReID and CLIP-FGDI
    read their ``last`` / ``cls`` / ``proj`` features from.

    Args:
        input_size: Input ``(H, W)`` in pixels.
        stride: Patch-embedding stride; ``16`` is vanilla CLIP, ``12`` is CLIP-ReID's
            overlapping-patch variant.
    """

    def __init__(
        self,
        input_size: tuple[int, int] = (224, 224),
        stride: int = VISION_PATCH,
        patch_size: int = VISION_PATCH,
        width: int = VISION_WIDTH,
        layers: int = VISION_LAYERS,
        heads: int = VISION_HEADS,
        output_dim: int = EMBED_DIM,
    ) -> None:
        super().__init__()
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.stride = stride
        self.grid = (
            (self.input_size[0] - patch_size) // stride + 1,
            (self.input_size[1] - patch_size) // stride + 1,
        )
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=stride, bias=False)
        scale = width**-0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn(self.grid[0] * self.grid[1] + 1, width)
        )
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.conv1(x)  # [B, width, gh, gw]
        x = x.flatten(2).permute(0, 2, 1)  # [B, gh*gw, width]
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).permute(1, 0, 2)  # NLD -> LND
        blocks = self.transformer.resblocks
        x_last = blocks[:-1](x)
        x = blocks[-1](x_last)
        x_last = x_last.permute(1, 0, 2)
        x = self.ln_post(x.permute(1, 0, 2))
        return x_last, x, x @ self.proj


class TextTower(nn.Module):
    """CLIP text transformer taking already-embedded prompts (CoOp-style)."""

    def __init__(
        self,
        width: int = TEXT_WIDTH,
        layers: int = TEXT_LAYERS,
        heads: int = TEXT_HEADS,
        context_length: int = CONTEXT_LENGTH,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = EMBED_DIM,
    ) -> None:
        super().__init__()
        mask = torch.full((context_length, context_length), float("-inf")).triu_(1)
        self.transformer = Transformer(width, layers, heads, attn_mask=mask)
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, width))
        self.ln_final = nn.LayerNorm(width)
        self.text_projection = nn.Parameter(torch.empty(width, embed_dim))

    def forward(self, prompts: torch.Tensor, tokenized_prompts: torch.Tensor) -> torch.Tensor:
        """Encode pre-embedded prompts ``[B, 77, width]``; reads the EOT position."""
        x = prompts + self.positional_embedding.to(prompts.dtype)
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_final(x).to(prompts.dtype)
        eot = tokenized_prompts.argmax(dim=-1)
        out: torch.Tensor = x[torch.arange(x.shape[0]), eot] @ self.text_projection
        return out


def resample_pos_embed(
    pos_embed: torch.Tensor, grid: tuple[int, int], old_grid: int | None = None
) -> torch.Tensor:
    """Bilinearly resample a square ``[1 + g*g, D]`` positional embedding to ``grid``.

    The class-token row is kept; the patch rows are reshaped to the old square grid,
    interpolated, and flattened (CLIP-ReID's ``resize_pos_embed``).
    """
    tok, patches = pos_embed[:1], pos_embed[1:]
    old = old_grid or int(math.sqrt(len(patches)))
    if old * old != len(patches):
        raise ValueError(f"positional embedding has {len(patches)} patch rows, not a square")
    if (old, old) == tuple(grid):
        return pos_embed
    grid_embed = patches.reshape(1, old, old, -1).permute(0, 3, 1, 2)
    grid_embed = nnf.interpolate(grid_embed, size=grid, mode="bilinear", align_corners=False)
    return torch.cat([tok, grid_embed.permute(0, 2, 3, 1).reshape(grid[0] * grid[1], -1)], dim=0)


def load_clip_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """Read the released checkpoint (a TorchScript archive or a plain state-dict)."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"CLIP weights not found at {path} — download ViT-B-16.pt from OpenAI "
            "(https://github.com/openai/CLIP) or point model.clip_weights at it"
        )
    try:
        state = torch.jit.load(str(path), map_location="cpu").eval().state_dict()
    except RuntimeError:
        state = torch.load(path, map_location="cpu")
    return {k: v.float() for k, v in state.items() if v.dtype in (torch.float16, torch.float32)}


def build_clip_towers(
    clip_weights: Path, input_size: tuple[int, int], stride: int
) -> tuple[VisionTower, TextTower]:
    """Build both towers at ``input_size``/``stride`` and load OpenAI's weights (fp32).

    Raises:
        FileNotFoundError: If the checkpoint is missing.
        RuntimeError: If the checkpoint is not a ViT-B/16 CLIP release.
    """
    state = load_clip_state_dict(clip_weights)
    if "visual.proj" not in state or state["visual.conv1.weight"].shape[0] != VISION_WIDTH:
        raise RuntimeError(f"{clip_weights} is not a CLIP ViT-B/16 checkpoint")
    vision = VisionTower(input_size=input_size, stride=stride)
    text = TextTower()
    vis_state = {k[len("visual.") :]: v for k, v in state.items() if k.startswith("visual.")}
    vis_state["positional_embedding"] = resample_pos_embed(
        vis_state["positional_embedding"], vision.grid
    )
    vision.load_state_dict(vis_state, strict=True)
    txt_state = {
        k: v for k, v in state.items() if not k.startswith("visual.") and k != "logit_scale"
    }
    text.load_state_dict(txt_state, strict=True)
    return vision, text


class Tokenizer:
    """CLIP's BPE tokenizer, loaded from the CLIP-ReID checkout by file path."""

    def __init__(self, tokenizer_file: Path = _TOKENIZER_FILE) -> None:
        if not tokenizer_file.is_file():
            raise FileNotFoundError(
                f"CLIP tokenizer not found at {tokenizer_file} — clone CLIP-ReID into "
                f"{CLIPREID_DIR} (see basicdet.models.reid_clipreid)"
            )
        spec = importlib.util.spec_from_file_location("_clip_simple_tokenizer", tokenizer_file)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._impl = module.SimpleTokenizer()
        self.sot = self._impl.encoder["<|startoftext|>"]
        self.eot = self._impl.encoder["<|endoftext|>"]

    def tokenize(self, text: str, context_length: int = CONTEXT_LENGTH) -> torch.Tensor:
        """``[1, context_length]`` token ids: SOT, BPE tokens, EOT, zero padding."""
        tokens = [self.sot, *self._impl.encode(text), self.eot]
        if len(tokens) > context_length:
            raise ValueError(f"prompt is longer than {context_length} tokens: {text!r}")
        out = torch.zeros(1, context_length, dtype=torch.long)
        out[0, : len(tokens)] = torch.tensor(tokens)
        return out
