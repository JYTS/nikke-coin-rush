from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import coinrush.bot.frame_timing as frame_timing
import coinrush.bot.run_stats as run_stats_module
import coinrush.bot.runner as runner_module
import coinrush.capture as capture_module
from coinrush.bot.flight_log import save_run_artifacts, summarize_runs
from coinrush.bot.policy import ActionDecision
from coinrush.bot.runner import BotRunner
from coinrush.bot.tracker import PerceptionTracker
from coinrush.capture import Capture, VirtualScreen
from coinrush.cli import main
from coinrush.config import AppConfig, HumanizerConfig
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController
from coinrush.vision.config import VisionConfig
from coinrush.vision.settlement import parse_ocr_lines
from coinrush.vision.types import FramePerception, GameState, PlayerState
from coinrush.window import Rect
from tests.test_bot_runner import FakeKeyBackend, FakeOcrBackend, FakeWindowProvider, _win


def test_capture_matches_original_pixels_across_reused_and_clipped_frames(monkeypatch) -> None:
    capture = Capture()
    rng = np.random.default_rng(50)
    monkeypatch.setattr(capture_module, "get_virtual_screen", lambda: VirtualScreen(0, 0, 2500, 1440))
    raw = None

    def grab(monitor):
        nonlocal raw
        raw = rng.integers(0, 256, (monitor["height"], monitor["width"], 4), dtype=np.uint8)
        return raw

    monkeypatch.setattr(capture, "_get_sct", lambda: SimpleNamespace(grab=grab))
    previous = None
    for client, (x1, y1) in [
        (Rect(0, 0, 2316, 1303), (368, 0)),
        (Rect(0, 0, 1280, 720), (368, 0)),
        (Rect(-870, -37, 1446, 1266), (481, 20)),
        (Rect(0, 0, 2316, 1303), (368, 0)),
    ]:
        canvas = capture.grab_playfield_canvas(client, 368, 912)
        assert canvas is not None
        bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        expected = np.zeros_like(canvas)
        if bgr.shape[:2] != (720 - y1, 912 - x1):
            bgr = cv2.resize(bgr, (912 - x1, 720 - y1), interpolation=cv2.INTER_LINEAR)
        expected[y1:, x1:912] = bgr
        np.testing.assert_array_equal(canvas, expected)
        if previous is not None:
            assert canvas is previous
        previous = canvas


def test_bounded_percentiles_keep_exact_interval_and_slow_frame_totals(monkeypatch) -> None:
    monkeypatch.setattr(frame_timing, "_MAX_SAMPLES_PER_METRIC", 3)
    timings = frame_timing.RunTiming(60)
    for step in (0, 1, 3, 6, 7, 9):
        timings.observe(step / 64, 4.0, 7.0, None)
    timings.intervals.break_sequence()
    timings.observe(200.0, 4.0, 7.0, None)
    result = timings.summary()
    assert result["effective_fps"] == pytest.approx(5 * 64 / 9)
    assert result["slow_frame_threshold_ms"] == 25.0
    assert result["slow_frame_count"] == 3
    assert result["frame_interval_ms"]["count"] == 5
    assert result["frame_interval_ms"]["sample_count"] == 3
    assert result["grab_ms"] == {"count": 7, "sample_count": 3, "p50_ms": 4.0, "p95_ms": 4.0}
    assert result["decision_to_input_ms"] is None


@pytest.mark.parametrize(("interrupt", "save_logs"), [("pause", True), ("focus", True), ("capture", True), ("pause", False)])
def test_runner_measures_current_frames_across_observation_breaks(monkeypatch, tmp_path, interrupt, save_logs) -> None:
    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    cfg.bot = replace(cfg.bot, save_run_logs=save_logs, save_death_clip=False, auto_restart=True, max_runs=1)
    clock = 0.0
    marker = 0
    active = True
    pause_count = 0
    foreground = True
    stopped = False
    captured_stats = []
    sequence = iter([1, 2, *([None] if interrupt == "capture" else []), 3, 4, 5, 6, 7, 8])
    playing = FramePerception(
        GameState.PLAYING, 0.8, PlayerState(True, None, 540, True, False),
        True, (), None, (), (), (), 6.0,
    )

    def grab(*_args):
        nonlocal clock, marker
        marker = next(sequence)
        clock += 0.007 if marker in (1, 2) else 0.004
        return None if marker is None else np.full((720, 1280, 3), marker, dtype=np.uint8)

    def analyze(canvas):
        nonlocal clock
        frame_marker = canvas[0, 0, 0]
        clock += 0.006
        if frame_marker == 8:
            return replace(playing, state=GameState.SETTLEMENT)
        return replace(playing, is_transition=(frame_marker == 5))

    def decide(_ts):
        nonlocal clock
        clock += 0.002
        return ActionDecision(marker in (3, 4, 6), "IDLE", "")

    class TimedKeys(FakeKeyBackend):
        def send(self, scancode, up):
            nonlocal clock
            clock += 0.003
            return super().send(scancode, up)

    def stop():
        nonlocal stopped
        stopped = True

    def wait(delay):
        nonlocal clock, active, foreground, pause_count
        clock += delay
        if delay >= 0.05:
            clock += 2.0
            active = foreground = True
        elif marker == 2:
            if active and interrupt == "pause":
                pause_count += 1
            active = interrupt != "pause"
            foreground = interrupt != "focus"
        elif marker == 6:
            clock += 0.020

    class Hotkeys:
        stop_event = SimpleNamespace(is_set=lambda: stopped, set=stop, wait=wait)

        @property
        def is_active(self):
            return active

        @property
        def pause_count(self):
            return pause_count

    if not save_logs:
        monkeypatch.setattr(run_stats_module, "RunTiming", lambda *_: pytest.fail("timing started with saving disabled"))
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(runner_module, "is_settlement_ready", lambda *_: True)
    monkeypatch.setattr(
        runner_module, "save_run_artifacts", lambda **kwargs: captured_stats.append(kwargs["run_stats"]),
    )

    runner = BotRunner(
        capture_source=SimpleNamespace(grab_playfield_canvas=grab, close_thread=lambda: None),
        window_provider=FakeWindowProvider([_win()], lambda _: foreground),
        key_controller=KeyController(
            backend=TimedKeys(), is_foreground=lambda: foreground,
            humanizer=Humanizer(HumanizerConfig(enabled=False)), register_atexit=False,
        ),
        detector=SimpleNamespace(analyze=analyze),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=SimpleNamespace(step=decide, reset=lambda: None),
        hotkeys=Hotkeys(),
        cfg=cfg,
        active_hwnd_box=[0],
        ocr_backend=FakeOcrBackend(),
    )
    assert runner.run() == 0
    if not save_logs:
        assert captured_stats == []
        return
    assert len(captured_stats) == 1
    timing = captured_stats[0]["frame_timing"]
    assert timing["source"] == "gameplay_samples"
    assert timing["grab_ms"]["count"] == 4
    assert timing["grab_ms"]["p50_ms"] == pytest.approx(4.0)
    assert timing["infer_ms"]["p95_ms"] == pytest.approx(6.0)
    assert timing["frame_interval_ms"]["count"] == 2
    assert timing["frame_interval_ms"]["p50_ms"] == pytest.approx(26.666667)
    assert timing["frame_interval_ms"]["p95_ms"] == pytest.approx(35.666667)
    assert timing["slow_frame_count"] == 1
    assert timing["effective_fps"] == pytest.approx(37.5)
    assert timing["decision_to_input_ms"]["count"] == 3
    assert timing["decision_to_input_ms"]["p50_ms"] == pytest.approx(5.0)


@pytest.mark.parametrize("save_clip", [False, True])
def test_report_reads_persisted_timing_with_either_save_switch(tmp_path, capsys, save_clip) -> None:
    timings = frame_timing.RunTiming(60)
    timings.observe(0.0, 4.0, 7.0, None)
    timings.observe(0.03, 5.0, 8.0, 0.75)
    timing = timings.summary()
    save_run_artifacts(
        out_root=tmp_path,
        entries=[],
        settlement_canvas=None,
        vision_cfg=VisionConfig(),
        settlement=parse_ocr_lines(["DIST 500", "COIN 300"]),
        death_cause="hp_drained",
        run_stats={"frame_timing": timing, "duration_s": 20.0, "frames": 2},
        save_clip=save_clip,
        save_csv=not save_clip,
    )
    args = ["run-report", "--recordings-dir", str(tmp_path), "--last", "1"]
    assert main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["records"][0]["frame_timing"] == timing
    assert main([*args, "--timing"]) == 0
    report = capsys.readouterr().out
    assert "FPS 33.3" in report
    assert "30.0/30.0 ms" in report


def test_historical_trace_reports_only_adjacent_gameplay_intervals(tmp_path: Path) -> None:
    run = tmp_path / "old"
    run.mkdir()
    (tmp_path / "runs.csv").write_text("timestamp,run_dir\n1,old\n2,\n", encoding="utf-8")
    (run / "bot_trace.csv").write_text(
        "idx,t,game_state\n"
        "0,0.000,playing\n1,0.025,playing\n"
        "2,0.100,game_over_pending\n3,0.150,playing\n"
        "5,0.400,playing\n6,0.455,playing\n"
        "7,0.225,playing\n8,0.800,playing\n9,1.100,settlement\n",
        encoding="utf-8",
    )
    records = summarize_runs(tmp_path)["records"]
    timing = records[0]["frame_timing"]
    assert timing["source"] == "terminal_trace"
    assert timing["frame_interval_ms"]["count"] == 2
    assert timing["frame_interval_ms"]["p95_ms"] == pytest.approx(53.5)
    assert timing["effective_fps"] == pytest.approx(25.0)
    assert timing["slow_frame_count"] is None
    assert timing["grab_ms"] is timing["infer_ms"] is timing["decision_to_input_ms"] is None
    assert records[1]["frame_timing"] is None
