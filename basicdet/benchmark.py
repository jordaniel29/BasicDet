"""Entrypoint: score ReID checkpoints on a FROZEN set of per-source eval splits.

Run it by hand after a training finishes — nothing here hooks into ``train``.

Why a frozen benchmark exists. The combined training sets grew their own eval
splits alongside them (combined_v2.1 -> v2.2 -> v3.1), so each run reported a pooled
number over a DIFFERENT query/gallery and the three are not comparable: E7's 33.5 %
against E6's 32.0 % measures the eval set change, not the model. This module pins
the sources once, scores every checkpoint on all of them, and appends the rows to
one CSV so the table accumulates across sessions.

Two metric families, from one embedding pass each (see
:mod:`basicdet.metrics.reid` and :mod:`basicdet.metrics.separability`):

- retrieval (mAP / rank-k) — separates on market, IUST and mtmmc.
- gate separability (d', AUC, EER, FAR/FRR) — the venue sets saturate retrieval
  (every checkpoint scores rank-1 1.00 on ``pia_aihub4_v1``), so this is the only
  place they carry signal, and it is what a fixed-gate tracker actually inherits.

``in_domain`` marks whether the checkpoint trained on that source's TRAIN
identities. Eval identities are disjoint either way — this is domain familiarity,
not leakage — but a column that mixes the two reads as a fair comparison when it is
not. Only E7 trained on IUST, so its IUST row is not comparable to the others'.

Usage:
    # score one checkpoint you just trained
    python -m basicdet.benchmark --bench configs/reid/bench/example_bench.yaml \\
        --family reid_personvit --weights runs/reid/<run>/transformer_last.pth \\
        --label personvit_combined_v3 --trained-on market_1501,mtmmc_v2,IUSTPersonReID

    # re-run the whole roster (the one-time baseline sweep)
    python -m basicdet.benchmark --bench configs/reid/bench/example_bench.yaml \\
        --roster configs/reid/bench/example_roster.yaml

    # check paths and config without embedding anything
    python -m basicdet.benchmark --bench ... --roster ... --dry-run

The benchmark DEFINITION (which sources, which gates) is tracked; the RESULTS are
a record of what was measured on this host and land under ``runs/`` (gitignored),
the same split the rest of the repo uses.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, Field

from basicdet.metrics.nfc import neighbor_feature_centralization
from basicdet.metrics.reid import IntArray, evaluate_retrieval
from basicdet.metrics.separability import gate_separability
from basicdet.utils import registry
from basicdet.utils.config import (
    ClipFGDIExperimentConfig,
    ClipReIDExperimentConfig,
    FtNetExperimentConfig,
    PersonViTExperimentConfig,
    load_yaml,
)
from basicdet.utils.logging import setup_logging
from basicdet.utils.runtime import get_git_commit

logger = logging.getLogger(__name__)

RESULTS_FILENAME = "results.csv"

# Columns that do not depend on the configured gates. Gate columns are appended
# in order afterwards, so a CSV's header fully describes the gates it was run at.
_FIXED_COLUMNS = (
    "timestamp",
    "bench",
    "label",
    "family",
    "source",
    "in_domain",
    "n_query",
    "n_gallery",
    "mAP",
    "rank1",
    "rank5",
    "rank10",
    "n_pos",
    "n_neg",
    "pos_mean",
    "pos_std",
    "neg_mean",
    "neg_std",
    "d_prime",
    "auc",
    "eer",
    "eer_gate",
    "weights",
    "git_commit",
)


class BenchSource(BaseModel):
    """One frozen evaluation split.

    Attributes:
        name: Stable identifier; also the key ``trained_on`` lists match against,
            so renaming one invalidates every earlier row's ``in_domain``.
        dataset_dir: Market-1501-layout directory. Only ``query`` and
            ``bounding_box_test`` are read, so an eval-only set (empty
            ``bounding_box_train``) is fine.
        note: One line on what this source measures, echoed into the summary.
        group_pattern: Optional regex searched in each crop's filename; its first
            capture group is the crop's group id (e.g. ``_s(\\d+)_`` for the
            mtmmc scenario). When set, both metric families only compare crops
            within one group — see :func:`parse_groups`.
    """

    name: str
    dataset_dir: Path
    note: str = ""
    group_pattern: str | None = None


class FamilyDefaults(BaseModel):
    """Per-family settings needed to build a config around a bare checkpoint.

    A checkpoint on disk does not carry its architecture, and these MUST match
    what TRACE deploys or the benchmark measures something the tracker cannot
    reach. They live here rather than per checkpoint because every checkpoint of
    a family shares them.

    Attributes:
        model: Forwarded verbatim to the family's model schema.
        train: Forwarded verbatim to the family's train schema — only the fields
            evaluation reads (``device``, and CLIP-ReID's ``piaspace_pkg``).
        pythonpath: Directories prepended to ``sys.path`` before embedding with
            this family. CLIP-ReID's deployed embedder lives outside this repo
            and pulls in a sibling TRACE package, so it needs one; recording it
            here keeps the benchmark reproducible instead of depending on
            whatever ``PYTHONPATH`` the shell happened to carry.
    """

    model: dict[str, Any] = Field(default_factory=dict)
    train: dict[str, Any] = Field(default_factory=dict)
    pythonpath: list[Path] = Field(default_factory=list)


class BenchConfig(BaseModel):
    """The frozen benchmark definition.

    Attributes:
        name: Benchmark identifier, written into every row. Bump it when the
            source list or the gates change, rather than editing in place — old
            rows stay meaningful that way.
        output_dir: Directory the results CSV is appended to.
        gates: Cosine thresholds to report FAR/FRR at. Include the gate the
            tracker deploys.
        sources: The evaluation splits, scored one at a time and never pooled.
        families: Per-family architecture defaults.
    """

    name: str
    output_dir: Path = Path("runs/reid/_bench")
    gates: tuple[float, ...] = (0.40, 0.45, 0.50)
    sources: list[BenchSource]
    families: dict[str, FamilyDefaults] = Field(default_factory=dict)


class RosterEntry(BaseModel):
    """One checkpoint to score.

    Attributes:
        label: Short name for the row (e.g. ``clipreid_combined_v3``).
        family: ``reid_ftnet`` / ``reid_clipreid`` / ``reid_personvit``.
        weights: Path to the checkpoint.
        trained_on: Source names whose TRAIN identities this checkpoint saw.
            Drives the ``in_domain`` column; an empty list means the checkpoint
            is out-of-domain everywhere (an external baseline).
        note: Free text, e.g. the experiment id.
        model: Architecture overrides merged over the family's ``model``
            defaults, for a checkpoint trained with a non-default architecture
            setting (e.g. a different ``input_size``). A state-dict cannot record these,
            so omitting one scores a network the checkpoint was not trained as.
        nfc_k: Apply Neighbor Feature Centralization with this ``k`` to the query
            and gallery features (each set separately, within group) before
            scoring; 0 scores the raw features. See :mod:`basicdet.metrics.nfc`.
    """

    label: str
    family: str
    weights: Path
    trained_on: list[str] = Field(default_factory=list)
    note: str = ""
    model: dict[str, Any] = Field(default_factory=dict)
    nfc_k: int = Field(default=0, ge=0)


class Roster(BaseModel):
    """A list of checkpoints to sweep in one invocation."""

    checkpoints: list[RosterEntry]


_CONFIG_BY_FAMILY: dict[str, type[BaseModel]] = {
    "reid_ftnet": FtNetExperimentConfig,
    "reid_clipreid": ClipReIDExperimentConfig,
    "reid_personvit": PersonViTExperimentConfig,
    "reid_clipfgdi": ClipFGDIExperimentConfig,
}


def build_eval_config(
    bench: BenchConfig,
    family: str,
    dataset_dir: Path,
    model_overrides: dict[str, Any] | None = None,
) -> Any:
    """Assemble a family experiment config pointed at one benchmark source.

    Args:
        bench: The benchmark definition, for the family defaults.
        family: Model family name.
        dataset_dir: The source's Market-1501-layout directory.
        model_overrides: Per-checkpoint ``model`` keys that win over the
            family defaults (see :class:`RosterEntry`).

    Returns:
        A validated experiment config for that family.

    Raises:
        ValueError: If the family is not a ReID family the benchmark covers.
    """
    schema = _CONFIG_BY_FAMILY.get(family)
    if schema is None:
        raise ValueError(
            f"family {family!r} is not scoreable — expected one of {sorted(_CONFIG_BY_FAMILY)}"
        )
    defaults = bench.families.get(family, FamilyDefaults())
    return schema.model_validate(
        {
            "family": family,
            "data": {"dataset_dir": dataset_dir},
            "model": {**defaults.model, **(model_overrides or {})},
            "train": defaults.train,
            "wandb": {"enabled": False},
        }
    )


def prepare_imports(bench: BenchConfig, family: str) -> None:
    """Prepend a family's configured ``pythonpath`` entries to ``sys.path``."""
    for entry in bench.families.get(family, FamilyDefaults()).pythonpath:
        resolved = str(entry.expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
            logger.info("added to sys.path for %s: %s", family, resolved)


def parse_groups(paths: list[Path], pattern: str) -> IntArray:
    """Read each crop's group id out of its filename.

    Grouping exists for sources whose identities span several recording sessions
    (mtmmc_v2 merges a person across ~20 scenarios recorded on different days, in
    different clothes). The tracker only ever matches within a session, so scoring
    cross-session pairs measures clothes-changing ReID, which it never needs.

    Args:
        paths: Crop paths.
        pattern: Regex with one capture group holding an integer group id.

    Returns:
        ``[len(paths)]`` group ids.

    Raises:
        ValueError: If the pattern has no capture group, or a filename does not
            match it — a silently ungrouped crop would compare across sessions.
    """
    regex = re.compile(pattern)
    if regex.groups < 1:
        raise ValueError(f"group_pattern {pattern!r} needs a capture group")
    groups = np.empty(len(paths), dtype=np.int64)
    for i, path in enumerate(paths):
        match = regex.search(path.name)
        if match is None:
            raise ValueError(f"group_pattern {pattern!r} does not match {path.name!r}")
        groups[i] = int(match.group(1))
    return groups


def score_one(bench: BenchConfig, entry: RosterEntry, source: BenchSource) -> dict[str, float]:
    """Embed one source with one checkpoint and score both metric families.

    Args:
        bench: The benchmark definition (gates, family defaults).
        entry: The checkpoint to score.
        source: The evaluation split.

    Returns:
        Retrieval and separability metrics merged into one flat mapping.
    """
    prepare_imports(bench, entry.family)
    config = build_eval_config(bench, entry.family, source.dataset_dir, entry.model)
    emb = registry.embed_eval(config, str(entry.weights))
    query_groups: IntArray | None = None
    gallery_groups: IntArray | None = None
    if source.group_pattern is not None:
        query_groups = parse_groups(emb.query.paths, source.group_pattern)
        gallery_groups = parse_groups(emb.gallery.paths, source.group_pattern)
    query_feats, gallery_feats = emb.query_feats, emb.gallery_feats
    if entry.nfc_k:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        query_feats = neighbor_feature_centralization(
            query_feats, entry.nfc_k, query_groups, device
        )
        gallery_feats = neighbor_feature_centralization(
            gallery_feats, entry.nfc_k, gallery_groups, device
        )
    retrieval = evaluate_retrieval(
        query_feats,
        emb.query.pids,
        emb.query.camids,
        gallery_feats,
        emb.gallery.pids,
        emb.gallery.camids,
        query_groups=query_groups,
        gallery_groups=gallery_groups,
    )
    separability = gate_separability(
        query_feats,
        emb.query.pids,
        emb.query.camids,
        gallery_feats,
        emb.gallery.pids,
        emb.gallery.camids,
        gates=bench.gates,
        query_groups=query_groups,
        gallery_groups=gallery_groups,
    )
    return {
        "n_query": float(len(emb.query.paths)),
        "n_gallery": float(len(emb.gallery.paths)),
        **retrieval,
        **separability,
    }


def _columns(bench: BenchConfig) -> list[str]:
    """Full CSV header for this benchmark's gate set."""
    gate_columns = [f"{kind}@{gate:.2f}" for gate in bench.gates for kind in ("far", "frr")]
    return [*_FIXED_COLUMNS[:-2], *gate_columns, *_FIXED_COLUMNS[-2:]]


def append_rows(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    """Append result rows to the CSV, writing the header on first use.

    Args:
        path: Destination CSV.
        columns: Full header, derived from the benchmark's gates.
        rows: Rows to append.

    Raises:
        ValueError: If the file exists with a different header — that means the
            gate set changed, and silently mixing the two would produce a table
            whose columns mean different things per row.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    if exists:
        with path.open(newline="") as handle:
            existing = next(csv.reader(handle), [])
        if existing != columns:
            raise ValueError(
                f"{path} was written with a different header (gates changed?).\n"
                f"  on disk: {existing}\n  now:     {columns}\n"
                "Bump the benchmark's `name` and point `output_dir` somewhere new."
            )
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def _validate_targets(bench: BenchConfig, roster: Roster) -> None:
    """Check every path and family up front, before any embedding starts.

    A sweep is tens of minutes per checkpoint, so a typo must surface now rather
    than three hours in.

    Raises:
        FileNotFoundError: If a checkpoint or dataset directory is missing.
        ValueError: If a family is unknown or a ``trained_on`` name is not a
            source in this benchmark.
    """
    known = {source.name for source in bench.sources}
    for source in bench.sources:
        if not source.dataset_dir.is_dir():
            raise FileNotFoundError(
                f"source {source.name!r}: {source.dataset_dir} is not a directory"
            )
        if source.group_pattern is not None:
            # Every crop gets parsed at scoring time; checking the query split now
            # catches a bad pattern before minutes of embedding.
            parse_groups(sorted((source.dataset_dir / "query").glob("*.jpg")), source.group_pattern)
    for family, defaults in bench.families.items():
        for path in defaults.pythonpath:
            if not path.expanduser().is_dir():
                raise FileNotFoundError(
                    f"family {family!r}: pythonpath entry {path} is not a directory"
                )
    for entry in roster.checkpoints:
        if entry.family not in _CONFIG_BY_FAMILY:
            raise ValueError(
                f"{entry.label}: family {entry.family!r} is not scoreable — expected one of "
                f"{sorted(_CONFIG_BY_FAMILY)}"
            )
        if not entry.weights.is_file():
            raise FileNotFoundError(f"{entry.label}: checkpoint not found: {entry.weights}")
        unknown = sorted(set(entry.trained_on) - known)
        if unknown:
            raise ValueError(
                f"{entry.label}: trained_on names {unknown} are not sources in "
                f"benchmark {bench.name!r} — in_domain would be silently wrong"
            )


def run(bench: BenchConfig, roster: Roster, only: set[str] | None = None) -> list[dict[str, Any]]:
    """Score every (checkpoint, source) pair and append the rows to the CSV.

    A failure in one pair is logged and the sweep continues — losing a whole
    unattended run to one bad cell is worse than a gap in the table — but the
    failures are re-reported at the end and make the command exit non-zero.

    Args:
        bench: The benchmark definition.
        roster: Checkpoints to score.
        only: Source names to restrict to, or ``None`` for all of them.

    Returns:
        The rows that were written.
    """
    sources = [s for s in bench.sources if only is None or s.name in only]
    commit = get_git_commit()
    columns = _columns(bench)
    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    total = len(roster.checkpoints) * len(sources)
    done = 0
    for entry in roster.checkpoints:
        for source in sources:
            done += 1
            logger.info("[%d/%d] %s x %s", done, total, entry.label, source.name)
            try:
                metrics = score_one(bench, entry, source)
            except Exception as error:  # noqa: BLE001 — one bad cell must not end the sweep
                logger.exception("[%d/%d] FAILED %s x %s", done, total, entry.label, source.name)
                failures.append(f"{entry.label} x {source.name}: {error}")
                continue
            row: dict[str, Any] = {
                "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "bench": bench.name,
                "label": entry.label,
                "family": entry.family,
                "source": source.name,
                "in_domain": "in" if source.name in entry.trained_on else "out",
                "weights": str(entry.weights),
                "git_commit": commit,
                **{key: round(value, 6) for key, value in metrics.items()},
            }
            rows.append(row)
            # Append per pair: a sweep killed halfway still leaves what it measured.
            append_rows(bench.output_dir / RESULTS_FILENAME, columns, [row])

    if failures:
        logger.error("%d of %d pairs failed:\n  %s", len(failures), total, "\n  ".join(failures))
    return rows


def format_summary(rows: list[dict[str, Any]], gate: float) -> str:
    """Render the rows as a markdown table for immediate reading.

    Args:
        rows: Result rows.
        gate: Which gate's FAR/FRR to show; the full set is in the CSV.

    Returns:
        A markdown table, or a note when there is nothing to show.
    """
    if not rows:
        return "(no results)"
    header = f"| label | source | dom | mAP | rank1 | d' | AUC | EER | FAR@{gate:.2f} |"
    lines = [header, "|" + "---|" * 9]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['source']} | {row['in_domain']} | "
            f"{row['mAP']:.4f} | {row['rank1']:.4f} | {row['d_prime']:.3f} | "
            f"{row['auc']:.4f} | {row['eer']:.4f} | {row[f'far@{gate:.2f}']:.4f} |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score ReID checkpoints on the frozen per-source benchmark."
    )
    parser.add_argument("--bench", type=Path, required=True, help="Benchmark definition YAML.")
    parser.add_argument("--roster", type=Path, help="YAML listing several checkpoints to sweep.")
    parser.add_argument("--weights", type=Path, help="Single checkpoint (instead of --roster).")
    parser.add_argument("--family", help="Family of --weights, e.g. reid_personvit.")
    parser.add_argument("--label", help="Row label for --weights; defaults to its parent dir.")
    parser.add_argument(
        "--trained-on",
        default="",
        help="Comma-separated source names this checkpoint trained on (drives in_domain).",
    )
    parser.add_argument(
        "--sources", default="", help="Comma-separated subset of sources; default is all."
    )
    parser.add_argument(
        "--model-overrides",
        default="{}",
        help='JSON of model keys for --weights, e.g. \'{"neck_feat": "before"}\'.',
    )
    parser.add_argument(
        "--nfc-k",
        type=int,
        default=0,
        help="Neighbor Feature Centralization k for --weights (0 = off; Pose2ID uses 2).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate paths and config, embed nothing."
    )
    return parser.parse_args()


def _roster_from_args(args: argparse.Namespace) -> Roster:
    """Build the roster from either ``--roster`` or the single-checkpoint flags.

    Raises:
        ValueError: If neither or both input forms are given, or ``--family`` is
            missing alongside ``--weights``.
    """
    if bool(args.roster) == bool(args.weights):
        raise ValueError("pass exactly one of --roster or --weights")
    if args.roster:
        return load_yaml(args.roster, Roster)
    if not args.family:
        raise ValueError("--weights also needs --family (e.g. --family reid_personvit)")
    trained_on = [name for name in args.trained_on.split(",") if name]
    return Roster(
        checkpoints=[
            RosterEntry(
                label=args.label or args.weights.parent.name,
                family=args.family,
                weights=args.weights,
                trained_on=trained_on,
                model=json.loads(args.model_overrides),
                nfc_k=args.nfc_k,
            )
        ]
    )


def main() -> None:
    setup_logging()
    args = parse_args()
    bench: BenchConfig = load_yaml(args.bench, BenchConfig)
    roster = _roster_from_args(args)
    only = {name for name in args.sources.split(",") if name} or None
    if only and (unknown := sorted(only - {s.name for s in bench.sources})):
        raise ValueError(f"--sources names {unknown} are not in benchmark {bench.name!r}")

    _validate_targets(bench, roster)
    if args.dry_run:
        pairs = len(roster.checkpoints) * len(only or bench.sources)
        logger.info("dry run OK — %d pair(s) would be scored", pairs)
        return

    rows = run(bench, roster, only)
    print(format_summary(rows, bench.gates[len(bench.gates) // 2]))
    print(f"\nappended {len(rows)} row(s) to {bench.output_dir / RESULTS_FILENAME}")
    expected = len(roster.checkpoints) * len(only or bench.sources)
    if len(rows) != expected:
        raise SystemExit(f"{expected - len(rows)} of {expected} pair(s) failed — see the log above")


if __name__ == "__main__":
    main()
