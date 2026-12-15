from __future__ import annotations

import json

import pytest

from coinrush.bot.flight_log import lamp_encounter_counts, save_run_observation, summarize_runs
from coinrush.cli import main


def _encounter(kind, prediction, observed, outcome):
    return {
        "kind": kind, "prediction": prediction, "observed": observed, "outcome": outcome,
        "support": 3 if prediction == "multi" else 0, "expected_next_ms": None, "actual_next_ms": None,
    }


def test_lamp_report_handles_previous_runs_predictions_and_unfinished_observations(tmp_path, capsys):
    (tmp_path / "runs.csv").write_text(
        "timestamp,run_dir,death_cause\nold,runs/old,unknown\nnew,runs/new,fell_in_cliff\n",
        encoding="utf-8",
    )
    meta = tmp_path / "runs" / "new" / "meta.json"
    meta.parent.mkdir(parents=True)
    lamps = {
        "schema_version": 1,
        "omitted_encounters": 4,
        "encounters": [
            _encounter("cliff", "multi", "multi", "crossed"),
            _encounter("cliff", "multi", "unknown", "unknown"),
            _encounter("laser", "unknown", "unknown", "interrupted"),
        ],
    }
    meta.write_text(json.dumps({"run_stats": {"lamp_evidence": lamps}}), encoding="utf-8")
    unfinished = {"schema_version": 1, "encounters": [_encounter("cliff", "unknown", "unknown", "interrupted")]}
    save_run_observation(tmp_path, "focus_lost", {"lamp_evidence": unfinished})
    save_run_observation(tmp_path, "paused", {"pickup_evidence": {"source": "live"}})

    baseline = summarize_runs(tmp_path)
    assert "lamp_evidence" not in baseline["records"][1]
    assert "unfinished_lamp_observations" not in baseline

    args = ["run-report", "--lamps", "--recordings-dir", str(tmp_path)]
    assert main([*args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["count"] == 2
    assert result["records"][0]["lamp_evidence"] is None
    assert result["records"][1]["lamp_evidence"] == lamps
    assert [(part["ended_by"], part["lamp_evidence"]) for part in result["unfinished_lamp_observations"]] == [
        ("focus_lost", unfinished),
    ]
    assert "unfinished_pickup_observations" not in result

    assert main(args) == 0
    stdout = capsys.readouterr().out
    assert "遭遇未知（无有效记录）" in stdout
    assert "接灯记录未知" in stdout
    assert "终局疑似坠崖" in stdout
    assert "记录 3 次遭遇（省略 4 次）" in stdout
    assert "多灯预测 2（核对多灯 1，观测单灯 0，未核实 1）" in stdout
    assert "确认通过 1，未确认 1" in stdout
    assert "中断 focus_lost" in stdout


def test_lamp_report_explains_plans_even_if_lamp_observation_failed(tmp_path, capsys):
    planning = {
        "schema_version": 1, "mode": "shadow", "status": "ready",
        "suggested_releases": 1, "sent_releases": 0, "omitted_examples": 0, "error_frames": 2,
        "examples": [
            {"action": "baseline", "route": "unknown", "reason": "occluded", "hold_ms": 200},
            {"action": "release", "route": "relay", "reason": "visible", "target_px": 720, "at_ms": 2450},
        ],
    }
    evidence = {"schema_version": 1, "encounters": [], "observer_failed": True, "planning": planning}
    save_run_observation(tmp_path, "stopped", {"lamp_evidence": evidence})
    args = ["run-report", "--lamps", "--recordings-dir", str(tmp_path)]
    assert main(args) == 0
    stdout = capsys.readouterr().out
    assert "仅评估 | 建议提前松手 1 次 | 成功发送 0 次" in stdout
    assert "评估失败 2 帧" in stdout
    assert "沿用原策略 · unknown · occluded · 持爪 200 ms" in stdout
    assert "建议提前松手 · relay · visible · 目标 720 px · 局内 2450 ms" in stdout
    assert "遭遇未知（观察失败）" in stdout


@pytest.mark.parametrize("version", [True, 1.0, 2])
def test_lamp_report_treats_unsupported_schema_as_unknown(tmp_path, version):
    (tmp_path / "runs.csv").write_text("timestamp,run_dir\ntest,runs/test\n", encoding="utf-8")
    meta = tmp_path / "runs" / "test" / "meta.json"
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({
        "run_stats": {"lamp_evidence": {"schema_version": version, "encounters": []}},
    }), encoding="utf-8")
    assert summarize_runs(tmp_path, include_lamps=True)["records"][0]["lamp_evidence"] is None


def test_lamp_report_with_only_partial_observations(tmp_path, capsys):
    lamps = {"schema_version": 1, "encounters": [_encounter("laser", "unknown", "unknown", "interrupted")]}
    save_run_observation(tmp_path, "stopped", {"lamp_evidence": lamps})

    assert main(["run-report", "--lamps", "--recordings-dir", str(tmp_path)]) == 0
    stdout = capsys.readouterr().out
    assert "暂无跑局记录" in stdout
    assert "激光 1 次" in stdout
    assert "中断 stopped" in stdout


def test_first_lamp_conflict_does_not_verify_either_prediction_outcome():
    multi = _encounter("cliff", "multi", "multi", "crossed")
    single = _encounter("cliff", "multi", "single", "crossed")
    rows = [multi, single, {**multi, "first_lamp_conflict": True}, {**single, "first_lamp_conflict": True}]
    counts = lamp_encounter_counts(rows)
    assert counts["matched_multi"] == counts["predicted_multi_observed_single"] == 1
    assert counts["predicted_multi"] == counts["crossed"] == 4
    assert counts["observed_multi"] == 2


def test_run_report_scores_release_flight_and_preserves_layout_with_invalid_records(tmp_path, capsys):
    (tmp_path / "runs.csv").write_text(
        "timestamp,run_dir\nold,runs/old\ncurrent,runs/current\n", encoding="utf-8",
    )
    meta = tmp_path / "runs" / "current" / "meta.json"
    meta.parent.mkdir(parents=True)
    scored = {
        "status": "scored", "reason": "landed", "samples": 3, "release_ms": 67,
        "y0_px": 400, "vx_px_s": 800, "next_visible_lamp_px": None, "fixed_y_at_200ms_px": 364,
        "height_y_at_200ms_px": 255.06, "fixed_mae_px": 42, "height_mae_px": 12,
    }
    lamps = {
        "schema_version": 1, "encounters": [_encounter("cliff", "multi", "multi", "crossed")],
        "release_flight": {"events": [scored, {**scored, "release_ms": float("inf")}]},
    }
    meta.write_text(json.dumps({"run_stats": {"lamp_evidence": lamps}}), encoding="utf-8")
    # The same round can also have an unfinished observation.
    save_run_observation(tmp_path, "focus_lost", {"lamp_evidence": {
        **lamps, "release_flight": {"events": [{**scored, "reason": "focus_lost"}]},
    }})
    args = ["run-report", "--lamps", "--recordings-dir", str(tmp_path)]
    assert main([*args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    metrics = result["lamp_release_flight"]
    assert metrics["missing_records"] == metrics["scored_events"] == metrics["invalid_entries"] == 1
    assert metrics["height_mae_px"] == 12
    evidence = result["records"][1]["lamp_evidence"]
    assert evidence["encounters"] == lamps["encounters"]
    assert evidence["release_flight"]["events"] == [scored]
    assert len(result["unfinished_lamp_observations"]) == 1
    assert main(args) == 0
    stdout = capsys.readouterr().out
    assert "固定初速 42.0 px，按高度 12.0 px" in stdout
    assert "结束原因 landed 1" in stdout
