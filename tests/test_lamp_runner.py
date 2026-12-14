from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from coinrush.bot import lamp_layout, runner as runner_module
from coinrush.bot.flight_log import summarize_runs
from coinrush.bot.policy import ActionDecision
from coinrush.bot.runner import BotRunner
from coinrush.bot.tracker import TrackedState
from coinrush.config import AppConfig, HumanizerConfig, load_config
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, PlayerState
from tests.test_bot_runner import FakeKeyBackend, FakeOcrBackend, FakeWindowProvider, _win


def _playing(edge: int, **changes) -> FramePerception:
    player = PlayerState(True, BBox(421, 425, 469, 470), 470, False, False)
    anchor = edge + 80
    lamp = Chandelier(BBox(anchor - 73, 220, anchor + 73, 310), anchor, 310, anchor - 445)
    playing = FramePerception(
        GameState.PLAYING, 0.8, player, True, (CliffSegment(edge, 908),), edge - 445, (), (lamp,), (), 2.0,
    )
    return replace(playing, **changes)


def _run_synthetic(
    monkeypatch, out_root, *, save: bool = True, clip: bool = False, enabled: bool = True,
    after_focus: str | None = None,
):
    cfg = AppConfig()
    cfg.recording.dir = str(out_root)
    cfg.bot = replace(cfg.bot, save_run_logs=save, save_death_clip=clip, save_lamp_evidence=enabled)
    frames = [
        _playing(620), _playing(595),
        _playing(610, is_transition=True),
        _playing(650), _playing(625),
        _playing(600, is_rush=True),
        _playing(630),
        _playing(650), _playing(625), _playing(600),
        _playing(575, state=GameState.GAME_OVER_PENDING),
        _playing(580, state=GameState.SETTLEMENT),
        _playing(600, state=GameState.COUNTDOWN),
        _playing(620), _playing(595),
        _playing(580, state=GameState.PAUSED),
        _playing(650),
    ]
    if after_focus == "restart":
        frames[7:7] = [_playing(650, state=GameState.COUNTDOWN)] * 2
    elif after_focus == "false_countdown":
        frames.insert(7, _playing(650, state=GameState.COUNTDOWN))
    elif after_focus == "false_settlement":
        frames[7:7] = [
            _playing(650, state=GameState.SETTLEMENT), _playing(645, state=GameState.PAUSED),
            _playing(700), _playing(675),
        ]
    index = -1
    clock = 1.0
    stopped = False
    foreground = True
    triggered_focus_loss = False
    decisions = []
    backend = FakeKeyBackend()
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

    def grab(*_args):
        nonlocal index
        index += 1
        return canvas

    def update(t, perc):
        return TrackedState(t, perc, 600, perc.player.feet_y, 0, False, perc.chandeliers)

    def choose(tracked):
        decision = ActionDecision(index in {0, 1, 4, 6, 7, 13, 14, 16}, "IDLE", str(index))
        decisions.append((tracked, decision))
        return decision

    def wait(delay):
        nonlocal foreground, triggered_focus_loss, clock, stopped
        clock += delay
        if not foreground:
            foreground = True
        elif index == 6 and not triggered_focus_loss:
            foreground = False
            triggered_focus_loss = True
        if index == len(frames) - 1:
            stopped = True

    monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(
        runner_module, "is_settlement_ready", lambda *_: after_focus != "false_settlement" or index != 7,
    )
    controller = KeyController(
        backend=backend, is_foreground=lambda: foreground,
        humanizer=Humanizer(HumanizerConfig(enabled=False)), register_atexit=False,
    )
    runner = BotRunner(
        capture_source=SimpleNamespace(grab_playfield_canvas=grab, close_thread=lambda: None),
        window_provider=FakeWindowProvider([_win()], lambda _: foreground),
        key_controller=controller,
        detector=SimpleNamespace(analyze=lambda _: frames[index]),
        tracker=SimpleNamespace(update=update, reset=lambda: None),
        policy=SimpleNamespace(step=choose, reset=lambda: None),
        hotkeys=SimpleNamespace(
            is_active=True, pause_count=0, stop_event=SimpleNamespace(is_set=lambda: stopped, wait=wait),
        ),
        cfg=cfg,
        active_hwnd_box=[0],
        ocr_backend=FakeOcrBackend(),
        report=lambda _: None,
    )
    assert runner.run() == 0
    assert not controller.pressed_keys
    assert backend.events and backend.events[-1] == (0x39, True)
    return backend.events, decisions


@pytest.mark.parametrize("library_status", ["missing", "unreadable", "loaded"])
def test_runner_lamp_observation_preserves_actions_and_separates_segments(monkeypatch, tmp_path, library_status):
    library = tmp_path / "test-lamp-library.json"
    if library_status == "unreadable":
        library.write_text('{"schema_version":1,"samples":NaN}', encoding="utf-8")
    elif library_status == "loaded":
        feature = lamp_layout.LampFeature(80, 310, frozenset(), frozenset())
        samples = [
            lamp_layout.LampSample(str(run), feature, "multi", 300, 416).record()
            for run in range(3)
        ]
        library.write_text(json.dumps({"schema_version": 1, "samples": samples}), encoding="utf-8")

    calls = []
    observers = []
    original_load = lamp_layout.load_library

    def load(path):
        calls.append(path)
        return original_load(path)

    class RecordingObserver(lamp_layout.LampObserver):
        def __init__(self, vision, library):
            super().__init__(vision, library=library)
            self.calls = []
            observers.append(self)

        def observe(self, tracked, reason, space_pressed, *, space_released=False):
            self.calls.append(("observe", reason, space_pressed))
            super().observe(tracked, reason, space_pressed, space_released=space_released)

        def interrupt(self, reason):
            self.calls.append(("interrupt", reason))
            super().interrupt(reason)

    monkeypatch.setattr(lamp_layout, "DEFAULT_LIBRARY_PATH", library)
    monkeypatch.setattr(lamp_layout, "load_library", load)
    monkeypatch.setattr(lamp_layout, "LampObserver", RecordingObserver)
    off = tmp_path / "off"
    without_observer = _run_synthetic(monkeypatch, off, enabled=False)
    assert calls == observers == []
    assert summarize_runs(off, include_lamps=True)["records"][0]["lamp_evidence"] is None

    on = tmp_path / "on"
    assert _run_synthetic(monkeypatch, on) == without_observer
    assert calls == [library]
    assert len(observers) == 2
    assert observers[0].calls == [
        ("observe", "0", True), ("observe", "1", False), ("interrupt", "transition"),
        ("observe", "3", False), ("observe", "4", True), ("interrupt", "rush_entered"),
        ("observe", "6", True), ("interrupt", "focus_lost"),
        ("observe", "7", True), ("observe", "8", False), ("observe", "9", False),
        ("interrupt", "game_over_pending"),
    ]
    assert observers[1].calls == [
        ("observe", "13", True), ("observe", "14", False), ("interrupt", "paused"),
        ("observe", "16", True), ("interrupt", "stopped"),
    ]

    report = summarize_runs(on, include_lamps=True)
    assert report["count"] == 1
    settled = report["records"][0]["lamp_evidence"]
    sidecars = report["unfinished_lamp_observations"]
    assert [part["ended_by"] for part in sidecars] == ["stopped"]
    assert [entry["end_reason"] for entry in settled["encounters"]] == [
        "transition", "rush_entered", "focus_lost", "game_over_pending",
    ]
    finished = settled["encounters"][-1]
    if library_status == "loaded":
        assert (finished["prediction"], finished["support"], finished["expected_next_ms"]) == ("multi", 3, 300)
    else:
        assert finished["prediction"] == "unknown"
    assert finished["actual_next_ms"] is None
    assert settled["observation_timing"]["frames"] == 8
    assert settled["observation_timing"]["max_ms"] >= settled["observation_timing"]["avg_ms"] >= 0
    for evidence in [settled, *(part["lamp_evidence"] for part in sidecars)]:
        assert evidence["library_status"] == library_status
        assert evidence["observer_failed"] is False
        assert all(entry["outcome"] == "interrupted" for entry in evidence["encounters"])
        if library_status != "loaded":
            assert all(entry["prediction"] == "unknown" for entry in evidence["encounters"])
        json.dumps(evidence, allow_nan=False)


def test_countdown_after_focus_keeps_earlier_round_in_partial_records(monkeypatch, tmp_path):
    monkeypatch.setattr(lamp_layout, "DEFAULT_LIBRARY_PATH", tmp_path / "missing.json")
    _run_synthetic(monkeypatch, tmp_path, after_focus="restart")

    report = summarize_runs(tmp_path, include_lamps=True)
    summary, = report["records"]
    assert [entry["end_reason"] for entry in summary["lamp_evidence"]["encounters"]] == ["game_over_pending"]
    abandoned, stopped = report["unfinished_lamp_observations"]
    assert abandoned["ended_by"] == "new_countdown"
    assert [entry["end_reason"] for entry in abandoned["lamp_evidence"]["encounters"]] == [
        "transition", "rush_entered", "focus_lost",
    ]
    assert stopped["ended_by"] == "stopped"


@pytest.mark.parametrize("after_focus", ["false_countdown", "false_settlement"])
def test_unconfirmed_scene_change_keeps_earlier_lamp_segments(monkeypatch, tmp_path, after_focus):
    monkeypatch.setattr(lamp_layout, "DEFAULT_LIBRARY_PATH", tmp_path / "missing.json")
    _run_synthetic(monkeypatch, tmp_path, after_focus=after_focus)

    report = summarize_runs(tmp_path, include_lamps=True)
    summary, = report["records"]
    assert [entry["end_reason"] for entry in summary["lamp_evidence"]["encounters"]] == [
        "transition", "rush_entered", "focus_lost", "game_over_pending",
    ]
    assert [part["ended_by"] for part in report["unfinished_lamp_observations"]] == ["stopped"]


def test_runner_with_only_clip_saving_records_lamps(monkeypatch, tmp_path):
    monkeypatch.setattr(lamp_layout, "DEFAULT_LIBRARY_PATH", tmp_path / "missing.json")
    _run_synthetic(monkeypatch, tmp_path, save=False, clip=True)
    report = summarize_runs(tmp_path, include_lamps=True)
    assert not (tmp_path / "runs.csv").exists()
    assert report["count"] == 1
    assert report["records"][0]["lamp_evidence"]["encounters"]


def test_lamp_recording_can_be_disabled_in_config(tmp_path):
    path = tmp_path / "test.toml"
    path.write_text("[bot]\nsave_lamp_evidence = false\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.bot.save_lamp_evidence is False
    assert cfg.bot.save_run_logs is True


def test_lamp_observer_failure_preserves_input_and_key_release(monkeypatch, tmp_path):
    class BrokenObserver(lamp_layout.LampObserver):
        def observe(self, *_args, **_kwargs):
            raise RuntimeError("synthetic observer failure")

    monkeypatch.setattr(lamp_layout, "DEFAULT_LIBRARY_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(lamp_layout, "LampObserver", BrokenObserver)
    without_observer = _run_synthetic(monkeypatch, tmp_path / "off", enabled=False)
    assert _run_synthetic(monkeypatch, tmp_path / "on") == without_observer
    report = summarize_runs(tmp_path / "on", include_lamps=True)
    evidence = report["records"][0]["lamp_evidence"]
    assert evidence["observer_failed"] is True
    assert evidence["encounters"] == []


def test_runner_never_reads_lamp_library_with_all_saving_disabled(monkeypatch, tmp_path):
    def unexpected(*_args, **_kwargs):
        pytest.fail("lamp evidence accessed with saving disabled")

    monkeypatch.setattr(lamp_layout, "load_library", unexpected)
    monkeypatch.setattr(lamp_layout, "LampObserver", unexpected)
    _run_synthetic(monkeypatch, tmp_path, save=False)
    assert list(tmp_path.iterdir()) == []
