"""Typed experiment configuration loaded from YAML.

Keeps all tunable values out of the Python source (see CLAUDE.md: configuration
as code). A single YAML file fully describes a training run; nothing in the
training code is hardcoded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, Field, TypeAdapter

_ConfigT = TypeVar("_ConfigT", bound=BaseModel)


class DataConfig(BaseModel):
    """Dataset location.

    Attributes:
        yaml_path: Path to the Ultralytics dataset config (``data.yaml``). It
            defines the class names and the train/val/test image directories.
    """

    yaml_path: Path


class ModelConfig(BaseModel):
    """Model and input-resolution settings.

    Attributes:
        weights: Pretrained checkpoint to fine-tune from. YOLO26 variants:
            ``yolo26n.pt`` (nano) .. ``yolo26x.pt`` (xlarge); larger = more
            accurate and slower.
        imgsz: Square input resolution in pixels.
    """

    weights: str = "yolo26s.pt"
    imgsz: int = 640


class TrainConfig(BaseModel):
    """Training-loop hyperparameters passed through to Ultralytics.

    Attributes:
        epochs: Number of training epochs.
        batch: Images per batch. Use a float in (0, 1] to auto-size to a
            fraction of GPU memory (Ultralytics convention).
        optimizer: Optimizer name, or ``"auto"`` to let Ultralytics choose.
        lr0: Initial learning rate.
        patience: Early-stopping patience (epochs without val improvement).
        workers: Dataloader worker processes.
        seed: Global RNG seed for reproducibility.
        device: ``"auto"`` (pick CUDA if available), ``"cpu"``, or a CUDA index
            string such as ``"0"`` or ``"0,1"``.
        fraction: Fraction of the train set to use, in (0, 1]. ``1.0`` is the
            full dataset; lower values give fast smoke/debug runs.
        cache: Image caching to avoid re-decoding JPEGs every epoch — ``"ram"``
            (fastest, needs RAM), ``"disk"`` (cached .npy), or ``False`` (off).
            Big speedup when training is data-loading bound.
        deterministic: Force deterministic algorithms (reproducible but slower);
            ``False`` enables cuDNN autotuning for speed.
        project: Ultralytics project label. Runs are written to
            ``runs/detect/<project>/<name>`` (Ultralytics prepends its
            ``runs_dir/detect``), so use a plain label, not a path.
        name: Run name; the run is written to ``<project>/<name>``.
        extra: Extra keyword args forwarded verbatim to ``model.train`` — the
            escape hatch for Ultralytics settings this schema does not name
            (``save_period``, ``warmup_epochs``, ``freeze``, ``cos_lr``,
            ``mosaic``, …). Mirrors the RF-DETR config's passthrough. Keys here
            override the typed fields above, so do not restate ``lr0`` or
            ``epochs`` in it.
    """

    epochs: int = 100
    batch: int | float = 16
    optimizer: str = "auto"
    lr0: float = 0.01
    patience: int = 50
    workers: int = 8
    seed: int = 42
    device: str = "auto"
    fraction: float = 1.0
    cache: bool | str = False
    deterministic: bool = True
    project: str = "yolo26"
    name: str = "basicdet"
    extra: dict[str, Any] = Field(default_factory=dict)


class WandbConfig(BaseModel):
    """Weights & Biases experiment-tracking settings.

    Attributes:
        enabled: Toggle W&B logging off for quick local debugging.
        project: W&B project name.
        entity: W&B team/user, or ``None`` for the logged-in default.
        log_model: Upload the best checkpoint as a W&B artifact at train end.
    """

    enabled: bool = True
    project: str = "person-det"
    entity: str | None = None
    log_model: bool = True


class YOLOExperimentConfig(BaseModel):
    """Full configuration for a single YOLO training/evaluation run.

    Attributes:
        family: Discriminator selecting the YOLO pipeline. Always ``"yolo"``.
    """

    family: Literal["yolo"] = "yolo"
    data: DataConfig
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


# --------------------------------------------------------------------------- #
# RF-DETR
#
# RF-DETR consumes a COCO-layout directory (train/ valid/ test/, each with an
# _annotations.coco.json), not a YOLO data.yaml. Its train() API is also less
# standardized across releases than Ultralytics', so model construction and
# training take typed common fields plus an ``extra`` passthrough dict for
# version-specific kwargs — no Python edits needed to add an argument.
# --------------------------------------------------------------------------- #


class RFDETRDataConfig(BaseModel):
    """Dataset location for RF-DETR.

    Attributes:
        dataset_dir: Directory containing ``train/``, ``valid/``, ``test/``
            subfolders, each with images and an ``_annotations.coco.json``.
    """

    dataset_dir: Path


class RFDETRModelConfig(BaseModel):
    """Model variant and construction settings.

    Attributes:
        variant: Model size — ``nano`` / ``small`` / ``medium`` / ``base`` /
            ``large`` (smaller = faster, less accurate).
        resolution: Square input resolution in pixels; must be divisible by 56.
            ``None`` uses the variant's default.
        num_classes: Number of classes. ``None`` lets RF-DETR infer from the
            dataset (correct for this single-class ``person`` set).
    """

    variant: Literal["nano", "small", "medium", "base", "large"] = "base"
    resolution: int | None = None
    num_classes: int | None = None


class RFDETRTrainConfig(BaseModel):
    """RF-DETR training hyperparameters.

    Attributes:
        epochs: Number of training epochs.
        batch_size: Images per batch (RF-DETR is memory-hungry; 4 is typical).
        grad_accum_steps: Gradient-accumulation steps; effective batch =
            ``batch_size * grad_accum_steps``.
        lr: Base learning rate.
        num_workers: Dataloader worker processes.
        seed: Global RNG seed for reproducibility.
        early_stopping: Stop early when validation stops improving.
        tensorboard: Enable RF-DETR's TensorBoard logging.
        output_dir: Where checkpoints and logs are written.
        run_name: Run name (W&B run + output subdirectory label).
        extra: Extra keyword args forwarded verbatim to ``model.train`` — use
            for release-specific options without editing code.
    """

    epochs: int = 50
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 1e-4
    num_workers: int = 8
    seed: int = 42
    early_stopping: bool = True
    tensorboard: bool = False
    output_dir: str = "runs/rfdetr/basicdet"
    run_name: str = "basicdet"
    extra: dict[str, Any] = Field(default_factory=dict)


class RFDETRExperimentConfig(BaseModel):
    """Full configuration for an RF-DETR training/evaluation run.

    Attributes:
        family: Discriminator selecting the RF-DETR pipeline. Always ``"rfdetr"``.
    """

    family: Literal["rfdetr"] = "rfdetr"
    data: RFDETRDataConfig
    model: RFDETRModelConfig = Field(default_factory=RFDETRModelConfig)
    train: RFDETRTrainConfig = Field(default_factory=RFDETRTrainConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


# --------------------------------------------------------------------------- #
# ReID (person re-identification embedders for the downstream TRACE tracker)
#
# ReID consumes identity-labelled person crops in the Market-1501 directory
# layout (``bounding_box_train/``, ``query/``, ``bounding_box_test/``; filenames
# ``<pid>_c<camid>_...jpg``), not detection boxes. Two families:
#   - ``reid_ftnet``:    layumi ft_net (ResNet-50 + bottleneck head) trained
#                        natively here; checkpoint drops into TRACE's
#                        ``piapf/reid/ftnet_reid.py`` loader unchanged.
#   - ``reid_clipreid``: orchestrates the official CLIP-ReID two-stage trainer
#                        (third_party checkout); the output ``.pth`` is consumed
#                        verbatim by TRACE's ``piaspace_clip_reid`` package.
#   - ``reid_personvit``: PersonViT ViT-B/16 (LUPerson MIM pretraining +
#                        TransReID fine-tune) trained natively here from a
#                        released ReID checkpoint; the output ``.pth`` keeps the
#                        TransReID key layout TRACE's ``backend: personvit``
#                        adapter loads unchanged.
#   - ``reid_clipfgdi``: CLIP-FGDI (CLIP-ReID + domain-generalisation prompts),
#                        ported natively on the OpenAI CLIP towers; the output
#                        ``.pth`` is read by TRACE's candidate ``clip_fgdi`` adapter.
# --------------------------------------------------------------------------- #


class ReIDDataConfig(BaseModel):
    """Dataset location for ReID (Market-1501 directory layout).

    Attributes:
        dataset_dir: Directory containing ``bounding_box_train/``, ``query/``
            and ``bounding_box_test/`` folders of identity-labelled crops named
            ``<pid>_c<camid>_<...>.jpg``.
    """

    dataset_dir: Path


class FtNetModelConfig(BaseModel):
    """ft_net architecture settings — MUST match the TRACE inference config.

    Attributes:
        linear_num: Bottleneck feature dim (``0`` = use the raw 2048-d pooled
            feature). TRACE's ``ftnet_reid.py`` default is 512.
        stride: Stride of the last ResNet block (``1`` = denser map, BoT trick).
            TRACE's default is 2.
        droprate: Dropout after the bottleneck BN during training (parameter-free
            at inference; does not affect checkpoint compatibility).
        imagenet_init: Start from ImageNet-pretrained ResNet-50 (standard).
        input_size: Crop input size ``[H, W]`` — must match TRACE inference
            (256x128).
    """

    linear_num: int = 512
    stride: int = 2
    droprate: float = 0.5
    imagenet_init: bool = True
    input_size: tuple[int, int] = (256, 128)


class ReIDTrainConfig(BaseModel):
    """ReID training-loop hyperparameters (ft_net native trainer).

    Attributes:
        epochs: Training epochs (layumi baseline: 60).
        batch: Crops per batch.
        lr: Learning rate for NEW parameters (bottleneck + classifier); the
            pretrained backbone uses ``lr * backbone_lr_scale``.
        backbone_lr_scale: Backbone LR multiplier (layumi baseline: 0.1).
        weight_decay: SGD weight decay.
        label_smoothing: Cross-entropy label smoothing.
        step_lr_epochs: Decay LR by ``step_lr_gamma`` every N epochs.
        step_lr_gamma: LR decay factor.
        warmup_epochs: Linear LR warm-up epochs.
        random_erasing: Random-erasing probability (0 disables).
        workers: Dataloader worker processes.
        seed: Global RNG seed.
        device: ``"auto"``, ``"cpu"``, or a CUDA index string.
        name: Run name; outputs land in ``runs/reid/<name>/``.
    """

    epochs: int = 60
    batch: int = 32
    lr: float = 0.05
    backbone_lr_scale: float = 0.1
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    step_lr_epochs: int = 20
    step_lr_gamma: float = 0.1
    warmup_epochs: int = 5
    random_erasing: float = 0.5
    workers: int = 8
    seed: int = 42
    device: str = "auto"
    name: str = "ftnet_person"


class FtNetExperimentConfig(BaseModel):
    """Full configuration for an ft_net ReID fine-tune.

    Attributes:
        family: Discriminator selecting the ft_net pipeline.
    """

    family: Literal["reid_ftnet"] = "reid_ftnet"
    data: ReIDDataConfig
    model: FtNetModelConfig = Field(default_factory=FtNetModelConfig)
    train: ReIDTrainConfig = Field(default_factory=ReIDTrainConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


class ClipReIDModelConfig(BaseModel):
    """CLIP-ReID architecture settings — must match the deployed TRT encoder.

    Attributes:
        backbone: CLIP vision backbone (deployed engine is ViT-B-16).
        stride: Patch-embedding stride (deployed engine: 12 — overlapping
            patches).
        sie_camera: Enable Side Information Embeddings over camera ids during
            training (the deployed ``12x12sie`` checkpoints used this;
            inference ignores SIE).
        input_size: Crop input size ``[H, W]`` (deployed engine: 256x128).
    """

    backbone: Literal["ViT-B-16"] = "ViT-B-16"
    stride: int = 12
    sie_camera: bool = True
    input_size: tuple[int, int] = (256, 128)


class ClipReIDTrainConfig(BaseModel):
    """CLIP-ReID two-stage training settings (forwarded to the official repo).

    Attributes:
        stage1_epochs: Prompt-learning stage epochs (official person cfg: 120
            iterations-based; see repo configs).
        stage2_epochs: Image-encoder fine-tune epochs (official: 60).
        batch: Stage-2 batch size (P*K sampler; official person cfg: 64).
        num_instances: Crops per identity in a batch (K of the PK sampler).
        base_lr_stage2: Stage-2 base learning rate.
        pretrain_weights: Starting checkpoint — path to a CLIP-ReID ``.pth``
            (e.g. the deployed MSMT17 one, to fine-tune from it) or ``null`` to
            start from OpenAI CLIP weights as in the official recipe.
        workers: Dataloader worker processes.
        seed: Global RNG seed.
        device: ``"auto"``, ``"cpu"``, or a CUDA index string.
        name: Run name; outputs land in ``runs/reid/<name>/``.
        piaspace_pkg: Path to the ``piaspace-clip-reid`` package ``src/``
            dir — evaluation embeds through the DEPLOYED encoder so every eval
            doubles as a deployment-contract test.
        extra: Extra ``KEY: value`` overrides merged verbatim onto the official
            repo's yacs config (dotted keys, e.g. ``SOLVER.STAGE2.IMS_PER_BATCH``).
    """

    stage1_epochs: int = 120
    stage2_epochs: int = 60
    batch: int = 64
    num_instances: int = 4
    base_lr_stage2: float = 5e-6
    pretrain_weights: Path | None = None
    workers: int = 8
    seed: int = 42
    device: str = "auto"
    name: str = "clipreid_person"
    # A placeholder, not a usable default: evaluation fails with an actionable
    # message until a config points it at a real checkout.
    piaspace_pkg: Path = Path("<path/to/piaspace-clip-reid>/src")
    extra: dict[str, Any] = Field(default_factory=dict)


class ClipReIDExperimentConfig(BaseModel):
    """Full configuration for a CLIP-ReID fine-tune.

    Attributes:
        family: Discriminator selecting the CLIP-ReID pipeline.
    """

    family: Literal["reid_clipreid"] = "reid_clipreid"
    data: ReIDDataConfig
    model: ClipReIDModelConfig = Field(default_factory=ClipReIDModelConfig)
    train: ClipReIDTrainConfig = Field(default_factory=ClipReIDTrainConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


class PersonViTModelConfig(BaseModel):
    """PersonViT architecture + read-out — must match TRACE's ``personvit`` backend.

    The backbone geometry (width / depth / patch size) is NOT configurable: it is
    read off the starting checkpoint, which makes an architecture mismatch
    impossible. Only the resolution and the read-out point are choices.

    Attributes:
        weights: Starting checkpoint to fine-tune from — a released PersonViT
            ReID ``.pth`` (https://huggingface.co/lakeAGI/PersonViTReID) or one
            of our own runs. The default is the MSMT17 checkpoint TRACE deploys
            (``tuned/default_general.personvit-msmt17.yaml``) and that won the
            2026-08-27 A/B; the backbone and BNNeck are warm-started from it and
            the identity head re-initialised.
        input_size: Crop input size ``[H, W]``. Must be the checkpoint's training
            resolution — the position embedding is not interpolated (256x128 for
            every released checkpoint).
        neck_feat: Which feature evaluation scores: ``after`` (BNNeck output, what
            TRACE deploys) or ``before`` (pre-BN class token, the upstream
            ``TEST.NECK_FEAT``). Keep ``after`` unless reproducing that A/B's
            losing arm — the pre-BN feature's compressed cosine scale sits inside
            the production similarity gates.
        drop_path: Stochastic-depth rate during training (upstream MODEL.DROP_PATH).
        timm_arch: Build the backbone as this timm architecture (e.g.
            ``vit_base_patch16_siglip_256``) instead of the TRACE-deployable plain
            ViT. A state-dict cannot record it, so every consumer of such a
            checkpoint (train, eval, the benchmark's ``model`` overrides) must
            pass the same value. Such checkpoints are NOT loadable by TRACE.
        timm_global_pool: Pooling of the ``timm_arch`` backbone when its timm default
            is not the one wanted — e.g. ``token`` (class token) for DINOv3, whose
            timm default is ``avg`` while upstream and our BNNeck read the class
            token. Like ``timm_arch`` it is not recorded in the state-dict, so every
            consumer must pass the same value. ``None`` keeps the timm default.
    """

    weights: Path = Path(
        "~/src/PersonViT/weights/msmt.vitb.lup.256x128.wopt.csk.4-8.ar.375.n8.e0260"
        ".transformer_120.pth"
    )
    input_size: tuple[int, int] = (256, 128)
    neck_feat: Literal["before", "after"] = "after"
    drop_path: float = 0.1
    timm_arch: str | None = None
    timm_global_pool: str | None = None


class CameraAdvConfig(BaseModel):
    """Camera-adversarial head on the pre-BN feature (gradient reversal + MLP).

    A classifier is trained to name the camera a crop came from; its reversed
    gradient pushes the encoder to drop camera-specific cues (colour cast,
    viewpoint, resolution). Domain = the ``c<camid>`` in the filename, so the
    camera ids must be unique across sources (``release/reid_v1.0`` offsets them).

    Attributes:
        weight: Multiplier on the domain NLL added to the ReID loss.
        grl_scale: Gradient-reversal strength (the ``lambda`` of the GRL).
        hidden: Hidden width of the two-layer domain classifier.
        head_lr_factor: LR multiplier for the head (its own SGD group). The head
            starts from scratch while the encoder is warm-started, so at the
            encoder's LR it may never learn the cameras — and a head at chance
            gives the encoder nothing to unlearn.
    """

    weight: float = 0.1
    grl_scale: float = 1.0
    hidden: int = 512
    head_lr_factor: float = 1.0


class PersonViTTrainConfig(BaseModel):
    """PersonViT fine-tune hyperparameters (the released checkpoints' TransReID recipe).

    Defaults reproduce the upstream fine-tuning run for these weights
    (``PersonViT/transreid_pytorch/configs/msmt17/vit_base.yml`` plus the
    overrides in the shipped ``train_log.txt``: SGD, base LR 4e-4, 120 epochs,
    20-epoch warm-up, ID + soft-margin triplet, no label smoothing). Warm-starting
    from an ALREADY fine-tuned ReID checkpoint (the default) is a shorter journey
    than upstream's from-MIM-pretraining one, so a lower ``lr`` and fewer
    ``epochs`` are usually the first things to try.

    Attributes:
        epochs: Training epochs.
        batch: Crops per batch — P * K, so it must divide by ``num_instances``.
        num_instances: K, crops per identity per batch (the batch-hard triplet
            loss needs K >= 2).
        lr: SGD base learning rate for non-bias parameters.
        bias_lr_factor: Bias LR multiplier (upstream SOLVER.BIAS_LR_FACTOR).
        weight_decay: Weight decay for non-bias parameters.
        weight_decay_bias: Weight decay for biases.
        warmup_epochs: Linear LR warm-up epochs before the cosine decay.
        id_loss_weight: Weight on the identity cross-entropy.
        triplet_loss_weight: Weight on the batch-hard triplet loss.
        triplet_margin: Triplet hinge margin, or ``null`` for the soft-margin
            form the released checkpoints used (``MODEL.NO_MARGIN: True``).
        label_smoothing: ID-loss label smoothing (upstream: off, i.e. 0.0).
        random_erasing: Random-erasing probability (0 disables).
        amp: Train under fp16 autocast + GradScaler (upstream does).
        eval_period: Score query/gallery mAP every N epochs (0 disables). Costs
            a full embedding pass; useful on multi-hour runs to see progress.
        checkpoint_period: Write ``transformer_<epoch>.pth`` every N epochs.
        workers: Dataloader worker processes.
        seed: Global RNG seed.
        device: ``"auto"``, ``"cpu"``, or a CUDA index string.
        name: Run name; outputs land in ``runs/reid/<name>/``.
        camera_adv: Camera-adversarial head settings, or ``null`` (default) for
            the plain ID + triplet recipe.
    """

    epochs: int = 120
    batch: int = 64
    num_instances: int = 4
    lr: float = 4e-4
    bias_lr_factor: float = 2.0
    weight_decay: float = 1e-4
    weight_decay_bias: float = 1e-4
    warmup_epochs: int = 20
    id_loss_weight: float = 1.0
    triplet_loss_weight: float = 1.0
    triplet_margin: float | None = None
    label_smoothing: float = 0.0
    random_erasing: float = 0.5
    amp: bool = True
    eval_period: int = 0
    checkpoint_period: int = 20
    workers: int = 8
    seed: int = 42
    device: str = "auto"
    name: str = "personvit_person"
    camera_adv: CameraAdvConfig | None = None


class PersonViTExperimentConfig(BaseModel):
    """Full configuration for a PersonViT ReID fine-tune.

    Attributes:
        family: Discriminator selecting the PersonViT pipeline.
    """

    family: Literal["reid_personvit"] = "reid_personvit"
    data: ReIDDataConfig
    model: PersonViTModelConfig = Field(default_factory=PersonViTModelConfig)
    train: PersonViTTrainConfig = Field(default_factory=PersonViTTrainConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


class ClipFGDIModelConfig(BaseModel):
    """CLIP-FGDI architecture + read-out — must match TRACE's ``clip_fgdi`` adapter.

    Attributes:
        clip_weights: OpenAI ``ViT-B-16.pt`` the towers start from (and that provides
            the token embedding the prompts are built on, so evaluation needs it too).
        input_size: Input ``[H, W]``. The release trains and tests at 224x224.
        stride: Patch-embedding stride (16 = the release; 12 = CLIP-ReID's overlap).
        readout: Inference feature — ``concat`` (768 + 512), ``cls`` (768) or ``proj``
            (512), each ``_before`` or ``_after`` the BN neck. The release ranks on
            ``concat_before``; TRACE gates on cosine, so the benchmark decides.
        epsilon: Gradient-reversal strength on the adversarial domain classifier.
    """

    clip_weights: Path = Path("~/.cache/clip/ViT-B-16.pt")
    input_size: tuple[int, int] = (224, 224)
    stride: int = 16
    readout: Literal[
        "concat_before", "concat_after", "cls_before", "cls_after", "proj_before", "proj_after"
    ] = "concat_before"
    epsilon: float = 0.1


class ClipFGDITrainConfig(BaseModel):
    """CLIP-FGDI four-stage training settings (defaults = the release's ``cfgs.py``).

    Attributes:
        prior_epochs: Stage 1 — image encoder on ID + triplet before any prompt exists.
        prompt_epochs: Stage 2 — identity prompt context (+ adversarial domain head).
        prompt_domain_epochs: Stage 3 — domain prompt token (+ plain domain head).
        image_encoder_epochs: Stage 4 — image encoder with the full loss.
        batch: P * K crops per batch (release: 128).
        num_instances: K crops per identity (release: 4).
        prompt_lr: Adam LR for the prompt contexts (cosine, 5 warm-up epochs).
        domain_classifier_lr: Adam LR for both domain classifiers (release ``lamda``).
        image_encoder_lr: Adam LR for the image encoder, necks and heads.
        bias_lr_factor: Bias LR multiplier in the image-encoder optimizer.
        weight_decay: Adam weight decay, all groups.
        lr_milestones: Image-encoder LR x ``lr_gamma`` at these shared-counter epochs.
        lr_gamma: Step decay factor.
        warmup_epochs: Linear warm-up length of the image-encoder LR (shared counter
            across the prior and image-encoder stages, as in the release).
        warmup_factor: LR multiplier at the start of that warm-up.
        beta: Weight of the APN loss; the image-to-text CE gets ``1 - beta``.
        omega: Weight of the domain-classifier loss in the prompt stages.
        apn_mode: ``as_released`` reproduces the public ``APNLoss`` (cosine similarity
            fed to a distance-style soft margin); ``distance`` uses ``1 - cos``.
        label_smoothing: ID-loss label smoothing (release: 0.1).
        domain_divisor: pid block size that encodes the source domain
            (``combined_v*``: 1,000,000).
        gray_scale: Random-grayscale probability.
        pad: Padding before the random crop.
        horizontal_flip: Flip probability.
        color_jitter: Probability of ColorJitter(0.15, 0.1, 0.05, 0.05).
        aug_mix: AugMix probability.
        random_erasing: Random-erasing probability (release: 0 = off).
        amp: fp16 autocast + GradScaler.
        eval_period: Pooled query/gallery mAP every N image-encoder epochs (0 = off).
        checkpoint_period: Write ``fgdi_<epoch>.pth`` every N image-encoder epochs.
        workers: Dataloader worker processes.
        seed: Global RNG seed.
        device: ``"auto"``, or a CUDA index string (CPU training is not supported).
        name: Run name; outputs land in ``runs/reid/<name>/``.
    """

    prior_epochs: int = 3
    prompt_epochs: int = 120
    prompt_domain_epochs: int = 30
    image_encoder_epochs: int = 60
    batch: int = 128
    num_instances: int = 4
    prompt_lr: float = 3.5e-4
    domain_classifier_lr: float = 0.01
    image_encoder_lr: float = 5e-6
    bias_lr_factor: float = 2.0
    weight_decay: float = 1e-4
    lr_milestones: tuple[int, ...] = (30, 50)
    lr_gamma: float = 0.1
    warmup_epochs: int = 10
    warmup_factor: float = 0.1
    beta: float = 0.1
    omega: float = 0.01
    apn_mode: Literal["as_released", "distance"] = "as_released"
    label_smoothing: float = 0.1
    domain_divisor: int = 1_000_000
    gray_scale: float = 0.1
    pad: int = 10
    horizontal_flip: float = 0.4
    color_jitter: float = 0.1
    aug_mix: float = 0.6
    random_erasing: float = 0.0
    amp: bool = True
    eval_period: int = 10
    checkpoint_period: int = 20
    workers: int = 8
    seed: int = 42
    device: str = "auto"
    name: str = "clipfgdi_person"


class ClipFGDIExperimentConfig(BaseModel):
    """Full configuration for a CLIP-FGDI training run.

    Attributes:
        family: Discriminator selecting the CLIP-FGDI pipeline.
    """

    family: Literal["reid_clipfgdi"] = "reid_clipfgdi"
    data: ReIDDataConfig
    model: ClipFGDIModelConfig = Field(default_factory=ClipFGDIModelConfig)
    train: ClipFGDITrainConfig = Field(default_factory=ClipFGDITrainConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


def load_yaml(path: Path, schema: type[_ConfigT]) -> _ConfigT:
    """Load and validate a YAML file against a Pydantic schema.

    Args:
        path: Path to the YAML config.
        schema: The Pydantic model class to validate against.

    Returns:
        The validated config instance.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        pydantic.ValidationError: If the YAML does not match the schema.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    return schema.model_validate(raw)


def load_config(path: Path) -> YOLOExperimentConfig:
    """Load and validate a YOLO experiment config from a YAML file."""
    return load_yaml(path, YOLOExperimentConfig)


def load_rfdetr_config(path: Path) -> RFDETRExperimentConfig:
    """Load and validate an RF-DETR experiment config from a YAML file."""
    return load_yaml(path, RFDETRExperimentConfig)


# Tagged union: the ``family`` field selects which schema validates the YAML,
# so a single entrypoint can load either model's config (BasicSR-style dispatch).
AnyExperiment = (
    YOLOExperimentConfig
    | RFDETRExperimentConfig
    | FtNetExperimentConfig
    | ClipReIDExperimentConfig
    | PersonViTExperimentConfig
    | ClipFGDIExperimentConfig
)
AnyExperimentConfig = Annotated[AnyExperiment, Field(discriminator="family")]
_EXPERIMENT_ADAPTER: TypeAdapter[AnyExperiment] = TypeAdapter(AnyExperimentConfig)


def load_experiment(path: Path) -> AnyExperiment:
    """Load any experiment config, dispatching on its ``family`` field.

    Args:
        path: Path to the YAML config. Must contain a top-level ``family`` key
            (``yolo`` / ``rfdetr`` / ``reid_ftnet`` / ``reid_clipreid`` /
            ``reid_personvit`` / ``reid_clipfgdi``).

    Returns:
        The validated config for the matching family.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        pydantic.ValidationError: If ``family`` is missing/unknown or the YAML
            does not match the selected schema.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    return _EXPERIMENT_ADAPTER.validate_python(raw)
