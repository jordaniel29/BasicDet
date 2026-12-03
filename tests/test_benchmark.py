"""Tests for the ReID benchmark runner's deterministic parts.

Embedding needs a GPU and real checkpoints, so what is covered here is everything
around it: config assembly, the in_domain bookkeeping, and the CSV contract.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from basicdet.benchmark import (
    BenchConfig,
    BenchSource,
    Roster,
    RosterEntry,
    _columns,
    _validate_targets,
    append_rows,
    build_eval_config,
    format_summary,
    parse_groups,
)
from basicdet.utils.config import ClipReIDExperimentConfig, PersonViTExperimentConfig

BENCH_YAML = Path("configs/reid/bench/example_bench.yaml")
ROSTER_YAML = Path("configs/reid/bench/example_roster.yaml")


@pytest.fixture
def bench() -> BenchConfig:
    return BenchConfig(
        name="test_bench",
        output_dir=Path("runs/reid/_bench"),
        gates=(0.40, 0.45),
        sources=[
            BenchSource(name="market_1501", dataset_dir=Path("a")),
            BenchSource(name="pia_aihub4_v1", dataset_dir=Path("b")),
        ],
        families={
            "reid_clipreid": {"model": {"stride": 12}, "train": {"device": "0"}},
            "reid_personvit": {"model": {"neck_feat": "before"}, "train": {"device": "cpu"}},
        },
    )


def test_shipped_bench_and_roster_yaml_validate() -> None:
    # The tracked examples must stay loadable — they are what users copy.
    loaded = BenchConfig.model_validate(yaml.safe_load(BENCH_YAML.read_text()))
    assert loaded.name == "example_bench"
    roster = Roster.model_validate(yaml.safe_load(ROSTER_YAML.read_text()))
    known = {s.name for s in loaded.sources}
    for entry in roster.checkpoints:
        # A typo here would silently mislabel in_domain.
        assert set(entry.trained_on) <= known, entry.label
    grouped = {s.name: s.group_pattern for s in loaded.sources if s.group_pattern}
    # The shipped pattern must parse real scenario-tagged filenames.
    for pattern in grouped.values():
        assert parse_groups([Path("107_c1_s10_f006150.jpg")], pattern).tolist() == [10]


def test_build_eval_config_applies_family_defaults(bench: BenchConfig) -> None:
    config = build_eval_config(bench, "reid_clipreid", Path("assets/data/reid/source/market_1501"))
    assert isinstance(config, ClipReIDExperimentConfig)
    assert config.data.dataset_dir == Path("assets/data/reid/source/market_1501")
    assert config.model.stride == 12
    assert config.train.device == "0"
    assert config.wandb.enabled is False


def test_build_eval_config_dispatches_per_family(bench: BenchConfig) -> None:
    config = build_eval_config(bench, "reid_personvit", Path("x"))
    assert isinstance(config, PersonViTExperimentConfig)
    assert config.model.neck_feat == "before"


def test_build_eval_config_rejects_a_detection_family(bench: BenchConfig) -> None:
    with pytest.raises(ValueError, match="not scoreable"):
        build_eval_config(bench, "yolo", Path("x"))


def test_columns_carry_every_gate_in_order(bench: BenchConfig) -> None:
    columns = _columns(bench)
    assert columns[-2:] == ["weights", "git_commit"]
    assert columns[-6:-2] == ["far@0.40", "frr@0.40", "far@0.45", "frr@0.45"]
    assert len(columns) == len(set(columns))


def test_append_rows_writes_header_once(tmp_path: Path, bench: BenchConfig) -> None:
    path = tmp_path / "results.csv"
    columns = _columns(bench)
    append_rows(path, columns, [{"label": "a", "source": "market_1501"}])
    append_rows(path, columns, [{"label": "b", "source": "market_1501"}])
    lines = path.read_text().strip().splitlines()
    assert lines[0] == ",".join(columns)
    assert len(lines) == 3


def test_append_rows_refuses_a_changed_header(tmp_path: Path, bench: BenchConfig) -> None:
    # Mixing gate sets in one CSV would make a column mean different things per row.
    path = tmp_path / "results.csv"
    append_rows(path, _columns(bench), [{"label": "a"}])
    wider = BenchConfig(name=bench.name, gates=(0.40, 0.45, 0.50), sources=bench.sources)
    with pytest.raises(ValueError, match="different header"):
        append_rows(path, _columns(wider), [{"label": "b"}])


def test_validate_targets_rejects_an_unknown_trained_on_name(
    tmp_path: Path, bench: BenchConfig
) -> None:
    weights = tmp_path / "ckpt.pth"
    weights.write_bytes(b"")
    for source in bench.sources:
        (tmp_path / source.name).mkdir()
    bench.sources = [BenchSource(name=s.name, dataset_dir=tmp_path / s.name) for s in bench.sources]
    roster = Roster(
        checkpoints=[
            RosterEntry(
                label="x",
                family="reid_clipreid",
                weights=weights,
                trained_on=["market_1501", "typo_source"],
            )
        ]
    )
    with pytest.raises(ValueError, match="typo_source"):
        _validate_targets(bench, roster)


def test_validate_targets_rejects_a_missing_checkpoint(bench: BenchConfig) -> None:
    roster = Roster(
        checkpoints=[RosterEntry(label="x", family="reid_clipreid", weights=Path("/nope/ckpt.pth"))]
    )
    with pytest.raises(FileNotFoundError):
        _validate_targets(bench, roster)


def test_roster_entry_requires_a_family() -> None:
    with pytest.raises(ValidationError):
        RosterEntry.model_validate({"label": "x", "weights": "a.pth"})


def test_format_summary_marks_domain_and_handles_empty() -> None:
    assert format_summary([], 0.45) == "(no results)"
    table = format_summary(
        [
            {
                "label": "clipreid_combined_v3",
                "source": "IUSTPersonReID",
                "in_domain": "in",
                "mAP": 0.5,
                "rank1": 0.8,
                "d_prime": 1.25,
                "auc": 0.9,
                "eer": 0.1,
                "far@0.45": 0.2,
            }
        ],
        0.45,
    )
    assert "FAR@0.45" in table
    assert "| in |" in table


def test_parse_groups_reads_the_capture_group() -> None:
    paths = [Path("1_c1_s10_f1.jpg"), Path("2_c3_s7_f9.jpg")]
    assert parse_groups(paths, r"_s(\d+)_").tolist() == [10, 7]


def test_parse_groups_refuses_an_unmatched_filename() -> None:
    # An ungrouped crop would silently be compared across sessions.
    with pytest.raises(ValueError, match="does not match"):
        parse_groups([Path("1_c1_s10_f1.jpg"), Path("0001_c1s1_000151_01.jpg")], r"_s(\d+)_")


def test_parse_groups_needs_a_capture_group() -> None:
    with pytest.raises(ValueError, match="capture group"):
        parse_groups([Path("1_c1_s10_f1.jpg")], r"_s\d+_")


def test_build_eval_config_applies_per_checkpoint_model_overrides(bench: BenchConfig) -> None:
    # A per-checkpoint key wins over the family default; untouched defaults survive.
    config = build_eval_config(bench, "reid_personvit", Path("data"), {"neck_feat": "after"})
    assert config.model.neck_feat == "after"
    assert config.model.input_size == (256, 128)
    assert build_eval_config(bench, "reid_personvit", Path("data")).model.neck_feat == "before"
