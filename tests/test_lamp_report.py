from __future__ import annotations

import json

import pytest

from coinrush.bot.flight_log import save_run_observation, summarize_runs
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
    assert "终局疑似坠崖" in stdout
    assert "记录 3 次遭遇（省略 4 次）" in stdout
    assert "多灯预测 2（核对多灯 1，观测单灯 0，未核实 1）" in stdout
    assert "确认通过 1，未确认 1" in stdout
    assert "中断 focus_lost" in stdout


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
