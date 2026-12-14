import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.flight_log import _csv_only_meta
from coinrush.bot.lamp_eval import evaluate_lamps, export_library
from coinrush.bot.lamp_layout import load_library
from coinrush.cli import main
from coinrush.vision.config import VisionConfig


def episode(*, observed="multi", actual_ms=300.0):
    return {
        "kind": "cliff", "observed": observed,
        "outcome": "crossed" if observed == "single" else "interrupted",
        "prediction": "multi", "support": 999, "expected_next_ms": 10,
        "actual_next_ms": actual_ms if observed == "multi" else None,
        "feature": {"first_px": 80, "first_y": 331, "visible": [], "coins": []},
        "cutoff_ms": 80, "next_offset_px": 450 if observed == "multi" else None,
    }


def save_evidence(path: Path, rows: list[dict], *, omitted=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_stats": {"lamp_evidence": {
        "schema_version": 1, "encounters": rows, "omitted_encounters": omitted,
    }}}), encoding="utf-8")


def test_walk_forward_never_trains_on_current_run_or_same_timestamp(tmp_path):
    for name, rows in (
        ("010000", [episode(), episode(), episode()]),
        ("010001", [episode()]),
        ("010002", [episode(actual_ms=330)]),
        ("010002-1", [episode()]),
        ("010003", [episode(actual_ms=360)]),
        ("010004", [episode(observed="single")]),
    ):
        path = tmp_path / "runs" / f"run-20261215-{name}"
        save_evidence(path / "meta.json", rows)
        (path / "bot_trace.csv").write_text("idx,t\n0,0.0\n", encoding="utf-8")
    report, library = evaluate_lamps(tmp_path, VisionConfig(), BotConfig(), through="20261215-010003")
    rows = report["runs"]
    assert report["sources"] == {"digital": 5}
    assert [row["earlier_runs"] for row in rows] == [0, 1, 2, 2, 4]
    assert all(item["prediction"] == "unknown" for row in rows[:-1] for item in row["encounters"])
    [final] = rows[-1]["encounters"]
    assert final["prediction"] == "multi"
    assert final["support"] == 4
    assert final["expected_next_ms"] == 300
    assert final["actual_next_ms"] == 360
    assert report["cliff"]["error_median_ms"] == 60
    assert len(library) == 7


def test_digital_csv_only_source_and_explicit_empty_summary_take_precedence(tmp_path):
    stamp = "2026-12-12T11:22:22.172038+00:00"
    (tmp_path / "runs.csv").write_text(f"timestamp,run_dir\n{stamp},\n", encoding="utf-8")
    save_evidence(_csv_only_meta(tmp_path, stamp), [episode()])
    clip = tmp_path / "runs" / "run-20261215-000002"
    save_evidence(clip / "meta.json", [], omitted=2)
    (clip / "bot_trace.csv").write_text("idx,t\n0,0.0\n", encoding="utf-8")
    report, library = evaluate_lamps(tmp_path, VisionConfig(), BotConfig())
    assert report["sources"] == {"digital": 2}
    assert report["omitted_encounters"] == 2
    assert report["runs"][1]["encounters"] == []
    assert len(library) == 1


def test_legacy_tail_uses_jpegs_and_trace_without_writing_recordings(tmp_path):
    run = tmp_path / "录制" / "runs" / "run-20261215-000001"
    frames = run / "frames"
    frames.mkdir(parents=True)
    ok, jpg = cv2.imencode(".jpg", np.zeros((720, 1280, 3), dtype=np.uint8))
    assert ok
    image = frames / "000000.jpg"
    image.write_bytes(jpg.tobytes())
    trace = run / "bot_trace.csv"
    trace.write_text("idx,t,space_down,reason\n0,0,0,quiet\n1,.04,1,recorded\n", encoding="utf-8")
    report, samples = evaluate_lamps(run.parent, VisionConfig(), BotConfig())
    [entry] = report["runs"]
    assert entry["source"] == "tail"
    assert (entry["frames_used"], entry["frames_skipped"]) == (1, 1)
    assert samples == ()
    assert set(run.iterdir()) == {trace, frames}
    assert list(frames.iterdir()) == [image]


def test_damaged_digital_summary_cannot_poison_later_runs(tmp_path):
    candidates = [
        episode(), {**episode(), "refusal": ["invalid"], "feature": None},
        episode(actual_ms=1e308), episode(),
    ]
    for i, row in enumerate(candidates):
        path = tmp_path / "runs" / f"run-20261215-00000{i}"
        save_evidence(path / "meta.json", [row])
    report, library = evaluate_lamps(tmp_path, VisionConfig(), BotConfig())
    assert [row["source"] for row in report["runs"]] == ["digital", "unavailable", "unavailable", "digital"]
    assert report["runs"][-1]["earlier_runs"] == 1
    assert len(library) == 2


def test_cli_exports_versioned_library_and_does_not_overwrite(tmp_path, capsys):
    root = tmp_path / "录制"
    path = root / "runs" / "run-20261215-000000" / "meta.json"
    save_evidence(path, [episode()])
    output = tmp_path / "build" / "灯.json"
    argv = ["lamp-eval", "--recordings-dir", str(root), "--json", "--export", str(output)]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["training_samples"] == 1
    [sample] = load_library(output)
    assert sample.next_ms == 300
    original = output.read_bytes()
    assert main(argv) == 2
    assert output.read_bytes() == original
    with pytest.raises(ValueError, match="录制目录之外"):
        export_library(root / "new.json", root, (sample,))
    assert not (root / "new.json").exists()
