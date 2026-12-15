from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import partial
import random
from types import SimpleNamespace

import numpy as np
import pytest

from coinrush.bot import lamp_layout, runner as runner_module
from coinrush.bot.flight_log import summarize_runs
from coinrush.bot.lamp_horizon import LampHorizonTracker
from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.run_stats import LampPlanningStats
from coinrush.bot.runner import BotRunner
from coinrush.bot.tracker import TrackedState
from coinrush.config import AppConfig, HumanizerConfig, load_config
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, PlayerState
from tests.test_bot_runner import FakeKeyBackend, FakeOcrBackend, FakeWindowProvider, _win
from tests.test_lamp_planner import _frame as _policy_frame, _hold_frame, _lamp


_LAMP_OBSERVER = lamp_layout.LampObserver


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


@dataclass(frozen=True)
class _Plan:
    action: str
    reason: str
    applied: bool = False
    route: str = "relay"
    target_px: float | None = 714.3


def _run_planning(
    monkeypatch, root, mode, *, save=True, evidence=True, lose_focus=False, fail_planning=False,
    library_status="loaded", planner_error=False, strategy="route", countdown=False,
):
    cfg = AppConfig()
    cfg.recording.dir = str(root)
    cfg.bot = replace(
        cfg.bot, lamp_planning=mode, lamp_strategy=strategy,
        save_run_logs=save, save_death_clip=False, save_lamp_evidence=evidence,
    )
    frame = -1
    clock = 1.0
    foreground = True
    stopped = False
    playing = _playing(650)
    frames = [playing] * 9 + [replace(playing, state=GameState.SETTLEMENT)]
    if countdown:
        playing = replace(playing, hp_ratio=1.0)
        frames[:9] = [replace(playing, state=GameState.COUNTDOWN)] + [playing] * 8
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    enabled, loaded, observed_libraries, reported, options = [], [], [], [], []
    feature = lamp_layout.LampFeature(80, 310, frozenset(), frozenset())
    library = (lamp_layout.LampSample("synthetic", feature, "multi", 300, 416),)

    class Backend(FakeKeyBackend):
        def send(self, scancode, up):
            self.events.append((frame, scancode, up, foreground))
            return not (frame == 6 and up)

    class Policy:
        active = False
        enabled = False
        last_lamp_plan = None

        def reset(self):
            self.last_lamp_plan = None

        def enable_lamp_planning(self, vision, library, *, active=False, **kwargs):
            self.active = active
            self.enabled = True
            enabled.append((vision, library, active))
            options.append(kwargs)

        def step(self, tracked):
            nonlocal foreground
            self.last_lamp_plan = None
            if self.enabled and frame == 2 and fail_planning:
                raise RuntimeError("synthetic planner failure")
            if frame in (0, 5, 8):
                return ActionDecision(True, "GRAPPLING", "grapple_chandelier")
            if self.enabled and frame == 1:
                self.last_lamp_plan = _Plan("baseline", "insufficient_evidence")
            if self.enabled and planner_error and frame in (2, 3):
                self.last_lamp_plan = _Plan("baseline", "planner_error")
                return ActionDecision(True, "GRAPPLING", "grapple_hold")
            if self.enabled and frame in (2, 3, 6, 9) and (not self.active or frame != 3):
                self.last_lamp_plan = _Plan("release", "visible_next_lamp", self.active)
                if self.active:
                    if lose_focus and frame == 2:
                        foreground = False
                    return ActionDecision(False, "AIRBORNE", "grapple_release")
            if frame in (4, 7):
                return ActionDecision(False, "AIRBORNE", "grapple_release")
            if self.active and frame == 3:
                return ActionDecision(False, "AIRBORNE", "hold_none")
            return ActionDecision(True, "GRAPPLING", "grapple_hold")

    def grab(*_args):
        nonlocal frame
        frame += 1
        return canvas

    def wait(delay):
        nonlocal clock, foreground, stopped
        clock += delay
        foreground = True
        stopped = frame == len(frames) - 1

    def update(t, perc):
        return TrackedState(t, perc, 600, perc.player.feet_y, 0, False, perc.chandeliers)

    def load(path):
        loaded.append(path)
        if library_status == "unreadable":
            raise ValueError("invalid synthetic library")
        return library if library_status == "loaded" else None

    class Observer(_LAMP_OBSERVER):
        def __init__(self, vision, library):
            observed_libraries.append(library)
            super().__init__(vision, library=library)

    monkeypatch.setattr(lamp_layout, "load_library", load)
    monkeypatch.setattr(lamp_layout, "LampObserver", Observer)
    monkeypatch.setattr(runner_module, "BotPolicy", lambda *_args, **_kwargs: Policy())
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(runner_module, "is_settlement_ready", lambda *_: True)
    backend = Backend()
    ctl = KeyController(
        backend=backend, is_foreground=lambda: foreground,
        humanizer=Humanizer(HumanizerConfig(enabled=False)), register_atexit=False,
    )
    runner = BotRunner(
        capture_source=SimpleNamespace(grab_playfield_canvas=grab, close_thread=lambda: None),
        window_provider=FakeWindowProvider([_win()], lambda _: foreground),
        key_controller=ctl,
        detector=SimpleNamespace(analyze=lambda _: frames[frame]),
        tracker=SimpleNamespace(update=update, reset=lambda: None),
        policy=Policy(),
        hotkeys=SimpleNamespace(
            is_active=True, pause_count=0,
            stop_event=SimpleNamespace(is_set=lambda: stopped, wait=wait),
        ),
        cfg=cfg,
        active_hwnd_box=[0],
        ocr_backend=FakeOcrBackend(),
        report=reported.append,
    )
    assert runner.run() == 0
    assert ctl.pressed_keys == set()
    return SimpleNamespace(
        events=[(index, up, fg) for index, _, up, fg in backend.events],
        loaded=loaded, planner=enabled, observers=observed_libraries, reported=reported, options=options,
    )


def test_three_lamp_modes_preserve_shadow_input_and_count_only_successful_early_release(monkeypatch, tmp_path):
    off = _run_planning(monkeypatch, tmp_path / "original", "off")
    shadow = _run_planning(monkeypatch, tmp_path / "shadow", "shadow")
    active = _run_planning(monkeypatch, tmp_path / "active", "active")
    assert off.events == shadow.events == [
        (0, False, True), (4, True, True), (5, False, True), (7, True, True), (8, False, True), (9, True, True),
    ]
    assert active.events == [
        (0, False, True), (2, True, True), (5, False, True), (6, True, True), (7, True, True),
        (8, False, True), (9, True, True),
    ]
    assert not off.planner and len(off.loaded) == len(off.observers) == 1
    for run, active_arg in ((shadow, False), (active, True)):
        (_, library, applied), = run.planner
        assert applied is active_arg and len(run.loaded) == len(run.observers) == 1
        assert run.observers[0] is library
    for folder, mode, suggested, sent in (("original", "off", 0, 0), ("shadow", "shadow", 2, 0), ("active", "active", 2, 1)):
        row, = summarize_runs(tmp_path / folder, include_lamps=True)["records"]
        planning = row["lamp_evidence"]["planning"]
        assert (planning["mode"], planning["suggested_releases"], planning["sent_releases"]) == (mode, suggested, sent)
        if mode != "off":
            rejected, first, second = planning["examples"]
            assert rejected["reason"] == "insufficient_evidence"
            assert first["target_px"] == 714.3 and first["hold_ms"] > 0
            assert (first["sent_at_ms"] is not None) is (mode == "active")
            assert second["sent_at_ms"] is None


@pytest.mark.parametrize("save,evidence", [(False, True), (True, False)])
def test_shadow_skips_optional_files_and_active_keeps_control_without_lamp_records(monkeypatch, tmp_path, save, evidence):
    shadow = _run_planning(monkeypatch, tmp_path / "shadow", "shadow", save=save, evidence=evidence)
    active = _run_planning(monkeypatch, tmp_path / "active", "active", save=save, evidence=evidence)
    assert (4, True, True) in shadow.events and (2, True, True) in active.events
    assert not shadow.loaded and not shadow.planner and not shadow.observers
    assert len(active.loaded) == len(active.planner) == 1 and not active.observers
    for mode in ("shadow", "active"):
        records = summarize_runs(tmp_path / mode, include_lamps=True)["records"]
        if save:
            assert len(records) == 1 and records[0]["lamp_evidence"] is None
        else:
            assert not (tmp_path / mode).exists()


def test_runner_loads_rolling_history_once_and_sets_a_cutoff_only_from_countdown(monkeypatch, tmp_path):
    starts, loads = [], []
    history = SimpleNamespace(start_run=starts.append, observe=lambda _: None,
                              note_dispatch=lambda *_args, **_kwargs: None, interrupt=lambda: None)

    def load(vision):
        loads.append(vision)
        return history

    monkeypatch.setattr(runner_module, "load_rolling_history", load)
    off = _run_planning(monkeypatch, tmp_path / "off", "off", strategy="rolling", countdown=True)
    assert not loads and not off.planner
    shadow = _run_planning(monkeypatch, tmp_path / "shadow", "shadow", strategy="rolling", countdown=True)
    assert len(loads) == 1
    assert shadow.options == [{"strategy": "rolling", "action_lookup": history}]
    assert shadow.events == off.events
    assert any(value is not None for value in starts)
    starts.clear()
    _run_planning(monkeypatch, tmp_path / "late", "shadow", strategy="rolling")
    assert starts and set(starts) == {None}

    def broken(_vision):
        raise ValueError("synthetic invalid history")

    monkeypatch.setattr(runner_module, "load_rolling_history", broken)
    fallback = _run_planning(monkeypatch, tmp_path / "fallback", "active", strategy="rolling")
    assert fallback.options == [{"strategy": "rolling", "action_lookup": None}]
    assert (2, True, True) in fallback.events


def test_losing_focus_after_planning_releases_unconditionally_without_counting_it(monkeypatch, tmp_path):
    result = _run_planning(monkeypatch, tmp_path, "active", lose_focus=True)
    assert (2, True, False) in result.events
    row, = summarize_runs(tmp_path, include_lamps=True)["records"]
    assert row["lamp_evidence"]["planning"]["sent_releases"] == 0


def test_planning_failure_releases_space_and_finishes_with_visible_degradation(monkeypatch, tmp_path):
    result = _run_planning(monkeypatch, tmp_path, "active", fail_planning=True)
    assert (2, True, True) in result.events
    assert any("接灯规划运行失败" in line for line in result.reported)
    row, = summarize_runs(tmp_path, include_lamps=True)["records"]
    planning = row["lamp_evidence"]["planning"]
    assert (planning["status"], planning["sent_releases"]) == ("failed", 0)


def test_policy_declared_errors_are_visible_after_a_normal_rejection_and_without_saving(monkeypatch, tmp_path):
    result = _run_planning(monkeypatch, tmp_path / "saved", "shadow", planner_error=True)
    assert sum("接灯评估出现异常" in line for line in result.reported) == 1
    row, = summarize_runs(tmp_path / "saved", include_lamps=True)["records"]
    planning = row["lamp_evidence"]["planning"]
    assert planning["error_frames"] == 2 and planning["suggested_releases"] == 1
    assert planning["examples"][0]["reason"] == "insufficient_evidence"

    unsaved = _run_planning(monkeypatch, tmp_path / "unsaved", "active", save=False, planner_error=True)
    assert sum("接灯评估出现异常" in line for line in unsaved.reported) == 1
    assert not (tmp_path / "unsaved").exists()


@pytest.mark.parametrize("library_status,message", [("missing", "缺失"), ("unreadable", "无法读取")])
def test_active_can_use_visible_evidence_without_a_library(monkeypatch, tmp_path, library_status, message):
    result = _run_planning(monkeypatch, tmp_path, "active", library_status=library_status)
    assert len(result.loaded) == len(result.planner) == 1
    assert result.planner[0][1] is None and result.observers == [None]
    assert (2, True, True) in result.events
    assert any("吊灯模板库" in line and message in line for line in result.reported)
    row, = summarize_runs(tmp_path, include_lamps=True)["records"]
    assert row["lamp_evidence"]["library_status"] == library_status


def test_real_policy_runner_shadow_matches_baseline_and_active_dispatches_confirmed_relay(monkeypatch, tmp_path):
    frames = [_policy_frame(0.0, 449.0, (_lamp(210.0),), vy=300.0)]
    frames.extend(_hold_frame(tick, 350, 160) for tick in range(1, 15))
    frames.append(replace(frames[-1], t=0.375, perception=replace(frames[-1].perception, state=GameState.SETTLEMENT)))
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    monkeypatch.setattr(lamp_layout, "DEFAULT_LIBRARY_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(runner_module, "is_settlement_ready", lambda *_: True)

    def run(mode, *, folder=None):
        cfg = AppConfig()
        cfg.bot = replace(cfg.bot, target_fps=40, lamp_planning=mode, save_death_clip=False)
        output = tmp_path / (folder or mode)
        cfg.recording.dir = str(output)
        rng = random.Random(31)
        policy = BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=rng)
        policy.enable_lamp_planning = partial(policy.enable_lamp_planning, strategy="release")
        index = -1
        clock = 1.0
        stopped = False
        events = []
        reports = []

        def grab(*_args):
            nonlocal index, clock
            index += 1
            clock = 1.0 + frames[index].t
            return canvas

        def wait(delay):
            nonlocal clock, stopped
            clock += delay
            stopped = index == len(frames) - 1

        def send(scancode, up):
            events.append((index, scancode, up))
            return True

        monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: clock))
        submit = KeyController(
            backend=SimpleNamespace(send=send), is_foreground=lambda: True,
            humanizer=Humanizer(HumanizerConfig(enabled=False)), register_atexit=False,
        )
        runner = BotRunner(
            capture_source=SimpleNamespace(grab_playfield_canvas=grab, close_thread=lambda: None),
            window_provider=FakeWindowProvider([_win()], lambda _: True),
            key_controller=submit,
            detector=SimpleNamespace(analyze=lambda _: frames[index].perception),
            tracker=SimpleNamespace(update=lambda t, p: replace(frames[index], t=t, perception=p), reset=lambda: None),
            policy=policy,
            hotkeys=SimpleNamespace(
                is_active=True, pause_count=0, stop_event=SimpleNamespace(is_set=lambda: stopped, wait=wait),
            ),
            cfg=cfg,
            active_hwnd_box=[0],
            ocr_backend=FakeOcrBackend(),
            report=reports.append,
        )
        assert runner.run() == 0 and not submit.pressed_keys
        row, = summarize_runs(output, include_lamps=True)["records"]
        return events, rng.getstate(), row["lamp_evidence"]["planning"], reports

    baseline_keys, baseline_random, baseline, _ = run("off")
    shadow_keys, shadow_random, shadow, _ = run("shadow")
    active_keys, _, active, _ = run("active")
    assert baseline_keys == shadow_keys == [(0, 0x39, False), (15, 0x39, True)]
    assert baseline_random == shadow_random
    assert active_keys == [(0, 0x39, False), (12, 0x39, True)]
    assert baseline["suggested_releases"] == baseline["sent_releases"] == 0
    assert shadow["suggested_releases"] == 1 and shadow["sent_releases"] == 0
    assert active["suggested_releases"] == active["sent_releases"] == 1
    relay, = [example for example in active["examples"] if example["action"] == "release"]
    assert (relay["route"], relay["reason"], relay["target_px"], relay["sent_hold_ms"]) == (
        "relay", "relay_window_better_now", 160.0, 300.0,
    )

    update = LampHorizonTracker.update
    failures = []

    def update_with_failure(tracker, tracked):
        if tracked.t >= 1.27:
            failures.append(tracked.t)
            raise RuntimeError("synthetic horizon failure")
        return update(tracker, tracked)

    with monkeypatch.context() as patch:
        patch.setattr(LampHorizonTracker, "update", update_with_failure)
        failed_keys, failed_random, failed, reports = run("active", folder="active-failed")

    assert len(failures) == 1
    assert failed_keys == baseline_keys and failed_random == baseline_random
    assert failed["suggested_releases"] == failed["sent_releases"] == 0
    assert failed["status"] == "failed" and failed["failure_reason"] == "horizon_error"
    assert sum("接灯视野更新失败" in line for line in reports) == 1


def test_planning_sample_limit_does_not_cap_per_grapple_totals():
    stats = LampPlanningStats("shadow", "ready")
    for started in range(20):
        stats.observe(started, None, "grapple_chandelier", space_down=True, space_released=False)
        stats.observe(started + 0.2, _Plan("baseline", "occluded"), "grapple_hold", space_down=True, space_released=False)
        for delta in (0.3, 0.4):
            stats.observe(started + delta, _Plan("release", "visible"), "grapple_hold", space_down=True, space_released=False)
        stats.observe(started + 0.5, None, "grapple_release", space_down=False, space_released=True)
    result = stats.summary()
    assert result["suggested_releases"] == 20 and result["sent_releases"] == 0
    assert len(result["examples"]) == 16 and result["omitted_examples"] == 24


@pytest.mark.parametrize("raw,expected", [
    ("", "shadow"), ('"off"', "off"), ('"shadow"', "shadow"), ('"active"', "active"),
    ('"Active"', "off"), ('"active "', "off"), ("true", "off"),
])
def test_lamp_planning_config_requires_exact_active_opt_in(tmp_path, raw, expected):
    config = tmp_path / "config.toml"
    config.write_text("[bot]\n" + (f"lamp_planning = {raw}\n" if raw else ""), encoding="utf-8")
    assert load_config(config).bot.lamp_planning == expected
