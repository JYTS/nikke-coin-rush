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

    # Raising grounded_y_min above RUSH standing feet (~537) simulates ground lock -> caught cleanly
    report_fail = evaluate_fault_bank(
        [run_dir],
        BotConfig(grounded_y_min=550.0, enable_human_jitter=False),
        VisionConfig(),
        seed=0,
    )
    assert report_fail.passed is False
    assert report_fail.total_rush_stuck == 1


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
