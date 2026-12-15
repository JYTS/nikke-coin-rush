from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from coinrush.bot.config import BotConfig
from coinrush.cli import main
from coinrush.sim.cliff_rebuild import _Scene, rebuild_cliffs
from coinrush.vision.config import VisionConfig


def _clip(path: Path, ticks: range, *, edge: int = 800, bank: int = 1560,
          lamps: tuple[int, ...] = (900, 1340), fps: int = 30,
          clock: str | None = None) -> None:
    frame_dir = path / "frames"
    frame_dir.mkdir(parents=True)
    with (path / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("idx", "t", "foreground", "skipped"))
        for index, tick in enumerate(ticks):
            shift = 720 * tick // fps
            frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
            cv2.rectangle(frame, (430, 20), (540, 60), (20, 210, 240), -1)
            cv2.rectangle(frame, (785, 20), (825, 65), (20, 140, 245), -1)
            cv2.rectangle(frame, (493, 81), (725, 95), (235, 130, 20), -1)
            if edge > shift:
                cv2.rectangle(frame, (0, 565), (edge - shift - 1, 576), (30, 45, 155), -1)
            cv2.rectangle(frame, (bank - shift, 565), (1279, 576), (30, 45, 155), -1)
            for lamp in lamps:
                x = lamp - shift
                cv2.rectangle(frame, (x - 75, 223), (x + 75, 323), (9, 9, 9), -1)
                cv2.rectangle(frame, (x - 73, 225), (x + 73, 321), (155, 221, 247), -1)
            # A unique visual marker outside the detector's viewport keeps
            # every timestamped image identifiable across overlapping clips.
            frame[0, 0, 0] = tick
            ok, png = cv2.imencode(".png", frame)
            assert ok
            (frame_dir / f"{index:06d}.png").write_bytes(png.tobytes())
            writer.writerow((index, f"{index / fps:.6f}" if clock is None else clock, 1, ""))


def _rebuild(*runs: Path) -> dict:
    return rebuild_cliffs(list(runs), VisionConfig(), BotConfig())


def test_measured_geometry_and_overlapping_capture_deduplication(tmp_path):
    run = tmp_path / "run-20261214-123456"
    _clip(run, range(46))
    _clip(run / "events" / "00-grapple_whiff", range(22, 60))
    report = _rebuild(run, run / "frames" / "..")

    [case] = report["cases"]
    assert case["first_lead_px"] == pytest.approx(100, abs=3)
    assert case["offsets_px"] == [0, pytest.approx(440, abs=6)]
    assert case["landing_gap_px"] == pytest.approx(220, abs=6)
    assert (case["speed_px_s"], case["fps"]) == (720, 30)
    assert case["bank_observed"] is True
    assert case["observed_count"] == 2
    assert case["geometry"] == "complete"
    assert case["clip"] == "tail"
    assert case["clips"] == ["00-grapple_whiff", "tail"]
    assert case["assumptions"] == {}
    assert report["summary"]["duplicate_frames"] == 24
    assert report["summary"]["duplicate_run_arguments"] == 1
    assert report["summary"]["observed_scenes"] == 1


def test_high_fps_bootstraps_from_visual_motion_without_bot_trace(tmp_path):
    run = tmp_path / "run-20261214-123456"
    _clip(run, range(110), fps=60)
    [case] = _rebuild(run)["cases"]
    assert (case["fps"], case["speed_px_s"], case["observed_count"]) == (60, 720, 2)
    assert case["geometry"] == "complete"


def test_bank_evidence_needs_continuous_visible_motion():
    scene = _Scene(0.0, 800, True)
    for index in range(4):
        scene.observe_bank(index * 0.025, 813, 0)
    assert scene.bank_points == []

    scene.observe_bank(1.00, 813, 500)
    scene.observe_bank(1.03, 791, 522)
    scene.observe_bank(1.06, None, 543)
    scene.observe_bank(1.09, 748, 565)
    assert scene.bank_points == []
    scene.observe_bank(1.12, 726, 587)
    scene.observe_bank(1.15, 705, 608)
    assert scene.bank_points == [1313, 1313, 1313]


def test_bank_confirmation_accepts_capture_faster_than_rendering():
    scene = _Scene(0.0, 800, True)
    for tick in range(6):
        x = 813 - (tick // 2) * 24
        scene.observe_bank(tick / 60, x, tick * 12)
    assert scene.bank_points == [813, 813, 813]


def test_unknown_ending_extends_only_beyond_observed_prefix(tmp_path):
    run = tmp_path / "run-20261214-123456"
    _clip(run, range(32), bank=2200)
    report = _rebuild(run)

    cases = report["cases"]
    assert [len(case["offsets_px"]) for case in cases] == [2, 3, 4]
    assert len({case["name"] for case in cases}) == len(cases)
    for case in cases:
        assert case["observed_count"] == 2
        assert case["offsets_px"][:2] == [0, pytest.approx(440, abs=6)]
        assert not case["bank_observed"]
        assert case["geometry"] == "partial"
        assert case["offsets_px"][-1] + case["landing_gap_px"] > case["observed_void_to_px"]
        assert case["assumptions"]["additional_lamps"] == len(case["offsets_px"]) - 2
        assert "lag_ms" not in case and "detach_dist_px" not in case
        assert all(a < b for a, b in zip(case["offsets_px"], case["offsets_px"][1:]))


@pytest.mark.parametrize(("options", "ticks", "reason"), [
    ({"clock": ""}, range(44), "no_clips"),
    ({"clock": "1e308"}, range(4), "no_clips"),
    ({}, range(20, 56), "entry_truncated"),
    ({"lamps": (900,)}, range(55), "single_lamp_or_no_supported_ending"),
    ({"lamps": ()}, range(44), "no_confirmed_lamp"),
])
def test_explains_why_observation_has_no_search_case(tmp_path, options, ticks, reason):
    run = tmp_path / "run-20261214-123456"
    _clip(run, ticks, **options)
    report = _rebuild(run)
    assert report["cases"] == []
    assert reason in {row["reason"] for row in report["skipped"]}


def test_cli_uses_config_and_inclusive_cutoff_and_writes_only_json(tmp_path, capsys):
    recordings = tmp_path / "历史 录制"
    config = tmp_path / "offline.toml"
    config.write_text(f"[recording]\ndir = '{recordings.as_posix()}'\n", encoding="utf-8")
    runs = recordings / "runs"
    (runs / "run-20261214-123455").mkdir(parents=True)
    (runs / "run-20261214-123456-2").mkdir()
    (runs / "run-20261214-123457").mkdir()
    assert main(["--config", str(config), "cliff-rebuild", "--through", "20261214-123456", "--json"]) == 0
    cap = capsys.readouterr()
    payload = json.loads(cap.out)
    assert payload["schema_version"] == 1 and payload["experiment"] == "cliff-rebuild"
    assert payload["cases"] == []
    assert payload["summary"]["runs"] == 2
    assert str(recordings) not in cap.out and not cap.err


def test_rebuild_output_drives_cliff_search_with_utf8_bom(tmp_path, capsys):
    run = tmp_path / "run-20261214-123456"
    _clip(run, range(32), bank=2200)
    config = tmp_path / "offline.toml"
    config.write_text("", encoding="utf-8")

    assert main(["--config", str(config), "cliff-rebuild", str(run), "--json"]) == 0
    rebuilt_stdout = capsys.readouterr().out
    rebuilt = json.loads(rebuilt_stdout)
    assert [len(case["offsets_px"]) for case in rebuilt["cases"]] == [2, 3, 4]

    cases_path = tmp_path / "崖段.json"
    cases_path.write_text(rebuilt_stdout, encoding="utf-8-sig")
    assert main([
        "cliff-search", "--cases-json", str(cases_path), "--train-seed", "1200", "--val-seed", "3401", "--json",
    ]) == 0
    search = json.loads(capsys.readouterr().out)

    assert search["experiment"] == "cliff-search"
    assert search["input"]["selected_cases"] == search["validation"]["paired_trials"] == 3
    assert search["input"]["excluded_cases"] == 0
    assert search["input"]["selected_reconstructed_runs"] == [run.name]
    assert search["prefix_invariants_passed"]
    assert {
        (row["name"], tuple(row["offsets_px"]), row["observed_count"], row["bank_observed"])
        for row in search["cases"]
    } == {
        (row["name"], tuple(row["offsets_px"]), row["observed_count"], row["bank_observed"])
        for row in rebuilt["cases"]
    }


def test_cli_rejects_invalid_calendar_dates_on_stderr(tmp_path, capsys):
    assert main(["cliff-rebuild", "--recordings-dir", str(tmp_path), "--through", "20260230-123456", "--json"]) == 2
    cap = capsys.readouterr()
    assert not cap.out and "--through" in cap.err


def test_cli_explicit_directories_and_duplicate_paths(tmp_path, capsys):
    run = tmp_path / "run-20261214-123456"
    run.mkdir()
    assert main(["cliff-rebuild", str(run), str(run), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["runs"] == 1
    assert payload["summary"]["duplicate_run_arguments"] == 1
