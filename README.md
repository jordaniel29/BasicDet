# basicdet — Person Detection & ReID

Repo for fine-tuning and evaluating the models used for multi-camera tracking:

- **Person detection** — YOLO26 (Ultralytics) and RF-DETR
- **Person ReID embedders** — `reid_ftnet` (layumi ft_net), `reid_clipreid`
  (official CLIP-ReID two-stage recipe), `reid_personvit` (PersonViT
  ViT-B/16, TransReID fine-tune) and `reid_clipfgdi` (CLIP-FGDI, a native port
  of CLIP-ReID + domain-generalisation prompts)

One YAML fully describes a run; its `family` field selects the pipeline, so a
single entry point works for every model. No hyperparameters live in the code.

## Install

Managed with **conda** (env name `persondet`), targeting **Python 3.11+**:

```bash
conda activate persondet
pip install -e ".[dev]"
```

## Usage

All three entry points are config-driven and run as modules:

```bash
python -m basicdet.train    --config configs/yolo/example.yaml
python -m basicdet.evaluate  --config <config.yaml> --weights <checkpoint>
python -m basicdet.predict   --config <config.yaml> --weights <checkpoint> --source <images>
```

Score ReID checkpoints on a fixed set of eval splits (copy the example first):

```bash
python -m basicdet.benchmark --bench configs/reid/bench/example_bench.yaml \
    --family reid_personvit --weights <checkpoint> --label <run>
```

> Run as `python -m basicdet.train` (module form) — invoking `basicdet/train.py`
> by path breaks the package import. Long runs go in `tmux`.

The config's `family` key dispatches to the right pipeline:

| `family` | Model | Start from |
|---|---|---|
| `yolo` | YOLO26 detection | `configs/yolo/example.yaml` |
| `rfdetr` | RF-DETR detection | `configs/rfdetr/example.yaml` |
| `reid_ftnet` | ft_net ReID embedder | `configs/reid/example_ftnet.yaml` |
| `reid_clipreid` | CLIP-ReID embedder | `configs/reid/example_clipreid.yaml` |
| `reid_personvit` | PersonViT ReID embedder | `configs/reid/example_personvit.yaml` |
| `reid_clipfgdi` | CLIP-FGDI ReID embedder (CLIP-ReID + DG prompts, native) | `configs/reid/example_clipfgdi.yaml` |

Each `example*.yaml` is a documented template covering every field the schema
accepts — copy one to start an experiment. Configs from past runs are kept in
`configs/experiments/`, which is gitignored: they are a record of what was run
here, not something to copy from.

## Layout

Flat layout (BasicSR-style): the importable package sits at the repo root.

```text
basicdet/                 # importable package (pip-installed editable)
├── train.py  evaluate.py  predict.py   # config-driven entry points
├── benchmark.py          # score ReID checkpoints on a frozen set of eval splits
├── models/               # per-family pipelines (yolo, rfdetr, reid_*)
├── metrics/              # COCO mAP, ReID mAP/CMC, gate separability, MTMC IDF1/HOTA, NFC
└── utils/                # config schemas, registry, seed, tracking
configs/{yolo,rfdetr,reid}/example*.yaml  # documented templates, one per family
configs/reid/bench/example_*.yaml         # benchmark + roster templates
configs/experiments/      # past run configs (gitignored — a local record)
curation/                 # dataset tooling
├── reid/                 #   reusable: cut crops, review, package, combine, audit
├── convert_*.py          #   checkpoint converters (PersonViT MIM, timm ViT, TransReID-SSL)
└── local/                #   one module or YAML per dataset actually built, plus the
                          #   MTMDC detection pipeline (gitignored — a local record)
assets/                   # datasets and checkpoints (gitignored)
runs/                     # training / eval outputs (gitignored)
tests/                    # pytest
```

Datasets and checkpoints are **not** committed (`assets/` and `runs/` are
gitignored). Experiment tracking uses **Weights & Biases** (project `person-det`).

## Development

Tooling is configured in `pyproject.toml` and enforced via pre-commit:

```bash
ruff format .        # format (line length 100)
ruff check --fix .   # lint + import sort
mypy basicdet/       # type check
pytest               # tests
```

See [CLAUDE.md](CLAUDE.md) for the full coding conventions and project-specific
guidance (dataset versioning, ReID deployment contracts, etc.).

## Adding a model

Add a `basicdet/models/<x>.py` exposing `train` / `evaluate` / `predict`, a
config schema in `basicdet/utils/config.py`, and one branch in
`basicdet/utils/registry.py`.
