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
