from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from coinrush import cli
from coinrush.bot import BotConfig, evaluate_fault_bank
from coinrush.vision.config import VisionConfig
from tests.test_vision import _blank_frame, _draw_floor, _draw_hud, _draw_player


def _write_jpg(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def _write_trace(path: Path, times: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "t"])
        for i, t in enumerate(times):
            w.writerow([i, f"{t:.6f}"])


def test_fault_eval_passes_on_clean_synthetic_cases_and_detects_rush_stuck(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run-20261213-000001"
    (run_dir / "meta.json").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(
        json.dumps({"death_cause": "fell_in_cliff"}),
        encoding="utf-8",
    )

    # Death tail: solid floor walking into cliff on right -> must trigger JUMP_TAP before stepping off
    tail_frames: list[np.ndarray] = []
    for k in range(12):
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        cliff_x1 = max(475, 650 - k * 18)
        _draw_floor(f, [(372, cliff_x1)])
        _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
        tail_frames.append(f)
        _write_jpg(run_dir / "frames" / f"{k:06d}.jpg", f)
    _write_trace(run_dir / "bot_trace.csv", [i * 0.03 for i in range(len(tail_frames))])

    # Event clip with RUSH mode neon floor + coins -> should stay grounded & jump for coins
    ev_dir = run_dir / "events" / "00-grapple_whiff"
    rush_frames = 20
    for k in range(rush_frames):
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        cv2.rectangle(f, (445, 62), (500, 118), (240, 200, 40), -1)  # cyan blueprint RUSH badge
        _draw_player(f, cx=445, cy=505, with_eyes=True, shield=False)  # feet ~ 537 (<542)
        if k >= 4:
            cv2.circle(f, (555, 420), 17, (10, 10, 10), -1)
            cv2.circle(f, (555, 420), 14, (30, 205, 240), -1)
        _write_jpg(ev_dir / "frames" / f"{k:06d}.jpg", f)
    _write_trace(ev_dir / "bot_trace.csv", [i * 0.03 for i in range(rush_frames)])

    report_ok = evaluate_fault_bank(
        [run_dir],
        BotConfig(enable_human_jitter=False),
        VisionConfig(),
        seed=0,
    )
    assert report_ok.passed is True
    assert report_ok.total_cases == 2
    assert report_ok.total_rush_stuck == 0
    assert report_ok.total_missed_cliff_jumps == 0
    assert report_ok.total_midair_jump_taps == 0

    # Raising grounded_y_min above RUSH standing feet (~537) simulates ground lock -> caught cleanly
    report_fail = evaluate_fault_bank(
        [run_dir],
        BotConfig(grounded_y_min=550.0, enable_human_jitter=False),
        VisionConfig(),
        seed=0,
    )
    assert report_fail.passed is False
    assert report_fail.total_rush_stuck == 1


def test_fault_eval_detects_midair_jump_tap_regression(tmp_path: Path, monkeypatch) -> None:
    from coinrush.bot import fault_eval
    from coinrush.bot.policy import ActionDecision

    run_dir = tmp_path / "runs" / "run-20261213-000003"
    ev_dir = run_dir / "events" / "00-grapple_whiff"
    for k in range(4):
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=360, with_eyes=True, shield=False)  # mid-air feet ~ 392 (< 515)
        _write_jpg(ev_dir / "frames" / f"{k:06d}.jpg", f)
    _write_trace(ev_dir / "bot_trace.csv", [i * 0.03 for i in range(4)])

    calls = {"n": 0}

    def _fake_step(self, ts):
        calls["n"] += 1
        if calls["n"] == 2:
            return ActionDecision(True, "JUMP_TAP", "jump_rush_chandelier")
        return ActionDecision(False, "IDLE", "hold_none")

    monkeypatch.setattr(fault_eval.BotPolicy, "step", _fake_step)
    report = evaluate_fault_bank([run_dir], BotConfig(enable_human_jitter=False), VisionConfig(), seed=0)
    assert report.passed is False
    assert report.total_midair_jump_taps == 1


def test_fault_eval_cli_invocation_and_argument_validation(tmp_path: Path) -> None:
    assert cli.main(["fault-eval", "--last", "0"]) == 2
    assert cli.main(["fault-eval", str(tmp_path / "does-not-exist")]) == 2

    run_dir = tmp_path / "run-20261213-000002"
    f = _blank_frame()
    _draw_hud(f, hp_frac=0.8)
    _draw_floor(f, [(372, 908)])
    _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
    _write_jpg(run_dir / "frames" / "000000.jpg", f)
    _write_trace(run_dir / "bot_trace.csv", [0.0])
    assert cli.main(["fault-eval", str(run_dir), "--no-jitter"]) == 0


def test_fault_eval_skips_corrupt_frames_and_catches_late_missed_cliff(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-20261213-000003"
    (run_dir / "meta.json").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps({"death_cause": "fell_in_cliff"}), encoding="utf-8")

    # Early obstacle triggers JUMP_TAP at t=0.00..0.09, then a corrupt/wrong-shape frame is skipped,
    # then cliff approaches at t=1.20 without a fresh evade (e.g. jump_cooldown_s=5.0 prevents 2nd jump)
    for k in range(3):
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
        cv2.rectangle(f, (530, 530), (575, 560), (25, 30, 210), -1)  # early table obstacle
        _write_jpg(run_dir / "frames" / f"{k:06d}.jpg", f)

    # Corrupt byte frame + wrong-resolution frame -> must be skipped safely without crashing
    (run_dir / "frames" / "000003.jpg").write_bytes(b"not-a-jpeg")
    small = np.zeros((100, 100, 3), dtype=np.uint8)
    _write_jpg(run_dir / "frames" / "000004.jpg", small)

    f_cliff = _blank_frame()
    _draw_hud(f_cliff, hp_frac=0.8)
    _draw_floor(f_cliff, [(372, 480)])  # cliff edge at +35px ahead of 445
    _draw_player(f_cliff, cx=445, cy=528, with_eyes=True, shield=False)
    _write_jpg(run_dir / "frames" / "000005.jpg", f_cliff)

    _write_trace(run_dir / "bot_trace.csv", [0.00, 0.03, 0.06, 0.50, 0.80, 1.20])

    # Long cooldown prevents jumping at the 2nd hazard: early obstacle jump MUST NOT mask it
    report = evaluate_fault_bank(
        [run_dir],
        BotConfig(jump_cooldown_s=5.0, enable_human_jitter=False),
        VisionConfig(),
        seed=0,
    )
    assert report.passed is False
    assert report.total_missed_cliff_jumps == 1


def test_fault_eval_late_press_cannot_hide_a_missed_cliff(tmp_path: Path, monkeypatch) -> None:
    from coinrush.bot import fault_eval
    from coinrush.bot.policy import ActionDecision

    run_dir = tmp_path / "run-20261214-004004"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text('{"death_cause": "fell_in_cliff"}', encoding="utf-8")
    for idx, edge in enumerate((480, 432)):
        f = _blank_frame()
        _draw_hud(f)
        _draw_floor(f, [(372, edge)])
        _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
        _write_jpg(run_dir / "frames" / f"{idx:06d}.jpg", f)
    _write_trace(run_dir / "bot_trace.csv", [0.0, 0.03])

    def late_cliff_jump(self, ts):
        if ts.t > 0.0:
            return ActionDecision(True, "JUMP_TAP", "jump_cliff")
        return ActionDecision(False, "IDLE", "hold_none")

    monkeypatch.setattr(fault_eval.BotPolicy, "step", late_cliff_jump)
    report = evaluate_fault_bank([run_dir], BotConfig(), VisionConfig())
    assert report.total_missed_cliff_jumps == 1
    assert not report.passed


def test_fault_eval_terminal_oracle_detects_input_when_guard_is_bypassed(tmp_path: Path, monkeypatch) -> None:
    from coinrush.bot import fault_eval

    run_dir = tmp_path / "run-20261214-010904"
    empty_hp = _blank_frame()
    _draw_hud(empty_hp, hp_frac=0.0)
    false_playing = _blank_frame()
    _draw_hud(false_playing, hp_frac=0.3)
    for idx, frame in enumerate((empty_hp, empty_hp, false_playing)):
        _write_jpg(run_dir / "frames" / f"{idx:06d}.jpg", frame)
    with (run_dir / "bot_trace.csv").open("w", encoding="utf-8", newline="") as f_csv:
        w = csv.writer(f_csv)
        w.writerow(["idx", "t", "game_state", "eff_y", "has_ground", "space_down"])
        w.writerow([0, 0.0, "game_over_pending", "", 0, 0])
        w.writerow([1, 0.03, "game_over_pending", "", 0, 0])
        w.writerow([2, 1.50, "playing", "", 0, 1])

    cfg = BotConfig(enable_human_jitter=False)
    report = evaluate_fault_bank([run_dir], cfg, VisionConfig())
    assert report.passed
    assert report.total_terminal_frames == 3
    assert report.total_terminal_input_frames == 0
    assert report.total_legacy_terminal_input_frames == 1

    monkeypatch.setattr(fault_eval.TerminalStateGuard, "update", lambda self, t, p: p)
    report = evaluate_fault_bank([run_dir], cfg, VisionConfig())
    assert not report.passed
    assert report.total_terminal_input_frames == 1


def test_fault_eval_cutoff_and_reports_empty_and_missing_data(tmp_path: Path, capsys) -> None:
    from coinrush.bot.fault_eval import discover_run_dirs
    from coinrush.config import AppConfig

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "run-20261214-010904"
    ev_dir = run_dir / "events" / "00-rush_entry"
    (ev_dir / "frames").mkdir(parents=True)
    (ev_dir / "frames" / "000001.jpg").write_bytes(b"corrupt")
    _write_trace(ev_dir / "bot_trace.csv", [0.0, 0.03, 0.06])
    (runs_root / "run-20261214-010905").mkdir()
    assert discover_run_dirs(runs_root, through="20261214-010904") == [run_dir]
    report = evaluate_fault_bank([run_dir], BotConfig(), VisionConfig())
    assert not report.passed
    assert [c.case_id for c in report.skipped_cases] == [f"{run_dir.name}/00-rush_entry"]
    assert report.total_valid_frames == 0
    assert report.total_skipped_frames == 3
    assert cli.cmd_fault_eval(cfg, [], through="20261214-010904") == 2
    output = capsys.readouterr().out
    assert "缺失或损坏帧=3" in output
    assert "rush_entry" in output
    assert cli.cmd_fault_eval(cfg, [], through="20261214-010903") == 2
    assert "有效样本=0/0" in capsys.readouterr().out
    assert cli.cmd_fault_eval(cfg, [], through="20261214-10600") == 2

    _write_jpg(ev_dir / "frames" / "000002.jpg", _blank_frame())
    report = evaluate_fault_bank([run_dir], BotConfig(), VisionConfig())
    assert report.passed
    assert not report.skipped_cases
    assert report.total_valid_frames == 1
    assert report.total_skipped_frames == 2


def test_fault_eval_keeps_low_hp_playable_despite_legacy_pending_label(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-20261212-192240"
    frame = _blank_frame()
    _draw_hud(frame, hp_frac=0.0)
    vcfg = VisionConfig()
    cv2.rectangle(frame, (vcfg.hp_x1, vcfg.hp_y1), (vcfg.hp_x1 + 115, vcfg.hp_y2), (20, 110, 245), -1)
    _draw_floor(frame, [(372, 480)])
    _draw_player(frame, cx=445, cy=528, with_eyes=True, shield=False)
    for idx in range(2):
        _write_jpg(run_dir / "frames" / f"{idx:06d}.jpg", frame)
    with (run_dir / "bot_trace.csv").open("w", encoding="utf-8", newline="") as f_csv:
        w = csv.writer(f_csv)
        w.writerow(["idx", "t", "game_state"])
        w.writerow([0, 0.0, "game_over_pending"])
        w.writerow([1, 0.03, "game_over_pending"])

    report = evaluate_fault_bank([run_dir], BotConfig(enable_human_jitter=False), vcfg)
    assert report.passed
    assert report.total_valid_frames == 2
    assert report.total_terminal_frames == 0
