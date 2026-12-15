from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from coinrush.bot import lamp_layout, runner as runner_module
from coinrush.bot.flight_log import summarize_runs
from coinrush.bot.policy import ActionDecision
from coinrush.bot.runner import BotRunner
from coinrush.bot.tracker import TrackedState
from coinrush.cli import cmd_run_report
from coinrush.config import AppConfig, HumanizerConfig, load_config
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController
from coinrush.vision.types import GameState
from tests.test_bot_runner import FakeKeyBackend, FakeOcrBackend, FakeWindowProvider, _win
from tests.test_lamp_runner import _playing


@dataclass(frozen=True)
class _Plan:
    action: str
    reason: str
    applied: bool
    target_px: float = 705.0
    support: int = 3
    speed_px_s: float = 600.0


def _run(monkeypatch, root, mode, *, save=True, lamp_mode="off", fault=None):
    cfg = AppConfig()
    cfg.recording.dir = str(root)
    cfg.bot = replace(
        cfg.bot, rush_planning=mode, lamp_planning=lamp_mode, save_run_logs=save,
        save_death_clip=False, save_event_clips=False,
    )
    rush = _playing(650, is_rush=True)
    frames = [rush] * 6 + [replace(rush, is_rush=False), replace(rush, state=GameState.SETTLEMENT)]
    if fault == "gap":
        frames[1] = replace(rush, state=GameState.UNKNOWN)
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame, clock, foreground, stopped = -1, 1.0, True, False
    reports, sends, rush_enabled, lamp_enabled = [], [], [], []

    class Backend(FakeKeyBackend):
        def send(self, scancode, up):
            ok = not ((fault == "down" and frame == 3 and not up) or (fault == "up" and frame in (1, 2) and up))
            sends.append((frame, up, foreground, ok))
            return ok

    class Policy:
        rush = None
        plan = None

        def reset(self):
            self.plan = None

        @property
        def last_rush_plan(self):
            if self.rush is not None and (
                (fault == "rush_read" and frame == 3) or (fault == "shadow_read" and frame == 1)
            ):
                raise RuntimeError("synthetic RUSH observer failure")
            return self.plan

        @property
        def last_lamp_plan(self):
            if fault == "lamp_read" and frame == 3:
                raise RuntimeError("synthetic lamp observer failure")
            return None

        def enable_lamp_planning(self, _vision, _library, *, active=False):
            lamp_enabled.append(active)
            if fault == "lamp_init":
                raise RuntimeError("synthetic lamp initialization failure")

        def enable_rush_planning(self, *, active=False):
            rush_enabled.append(active)
            self.rush = active
            if fault == "rush_init":
                raise RuntimeError("synthetic RUSH initialization failure")

        def step(self, tracked):
            nonlocal foreground
            self.plan = None
            if self.rush is not None and tracked.perception.is_rush:
                if frame < 3 and not (fault in ("up", "focus_wait") and frame == 0):
                    self.plan = _Plan("wait", "early", self.rush and frame < 2)
                    if self.rush:
                        if fault == "focus_wait" and frame == 1:
                            foreground = False
                        return ActionDecision(False, "IDLE", "rush_predict_wait")
                elif frame == 3:
                    self.plan = _Plan("jump", "window", self.rush)
                    if self.rush:
                        if fault == "focus":
                            foreground = False
                        return ActionDecision(True, "JUMP_TAP", "jump_rush_predicted")
                elif frame == 4 and self.rush and fault not in ("down", "focus", "rush_read", "lamp_read"):
                    return ActionDecision(True, "JUMP_TAP", "jump_hold")
            if frame in (0, 1):
                return ActionDecision(True, "JUMP_TAP", "jump_rush_chandelier")
            return ActionDecision(False, "IDLE", "hold_none")

    if fault == "missing_rush":
        Policy.enable_rush_planning = None

    def grab(*_args):
        nonlocal frame
        frame += 1
        return canvas

    def wait(delay):
        nonlocal clock, stopped, foreground
        clock += delay
        stopped = frame == len(frames) - 1
        foreground = True

    def update(t, perception):
        return TrackedState(t, perception, 600, perception.player.feet_y, 0, False, perception.chandeliers)

    monkeypatch.setattr(lamp_layout, "load_library", lambda _: None)
    monkeypatch.setattr(runner_module, "BotPolicy", lambda *_args, **_kwargs: Policy())
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(runner_module, "is_settlement_ready", lambda *_: True)
    controller = KeyController(
        backend=Backend(), is_foreground=lambda: foreground,
        humanizer=Humanizer(HumanizerConfig(enabled=False)), register_atexit=False,
    )
    runner = BotRunner(
        capture_source=SimpleNamespace(grab_playfield_canvas=grab, close_thread=lambda: None),
        window_provider=FakeWindowProvider([_win()], lambda _: foreground), key_controller=controller,
        detector=SimpleNamespace(analyze=lambda _: frames[frame]),
        tracker=SimpleNamespace(update=update, reset=lambda: None),
        policy=Policy(), cfg=cfg, active_hwnd_box=[0], ocr_backend=FakeOcrBackend(), report=reports.append,
        hotkeys=SimpleNamespace(
            is_active=True, pause_count=0, stop_event=SimpleNamespace(is_set=lambda: stopped, wait=wait),
        ),
    )
    assert runner.run() == 0 and not controller.pressed_keys
    report = summarize_runs(root, include_lamps=True)
    row, = report["records"] if save else [None]
    return SimpleNamespace(
        sends=sends, rush=rush_enabled, lamp=lamp_enabled, reports=reports,
        planning=row["rush_planning"] if row else None, unfinished=report["unfinished_rush_observations"],
    )


def test_rush_three_modes_use_dispatch_and_deduplicate_wait(monkeypatch, tmp_path, capsys):
    off = _run(monkeypatch, tmp_path / "off", "off")
    shadow = _run(monkeypatch, tmp_path / "shadow", "shadow")
    active_root = tmp_path / "active"
    active = _run(monkeypatch, active_root, "active")
    assert off.rush == [] and shadow.rush == [False] and active.rush == [True]
    assert off.sends == shadow.sends == [(0, False, True, True), (2, True, True, True)]
    assert active.sends == [(3, False, True, True), (5, True, True, True)]

    for result, mode in ((off, "off"), (shadow, "shadow"), (active, "active")):
        plan = result.planning
        assert plan["mode"] == mode and plan["jump_inputs"] == 1
        assert plan["recommended_jumps"] == plan["recommended_waits"] == plan["waits"] == int(mode != "off")
        assert plan["jump_interventions"] == plan["wait_interventions"] == int(mode == "active")
        sample, = plan["jump_samples"]
        assert sample["intervened"] == (mode == "active")
        assert (sample["at_ms"] > 0) == (mode == "active")

    assert cmd_run_report(AppConfig(), recordings_dir=active_root, show_lamps=True) == 0
    printed = capsys.readouterr().out
    assert "RUSH预测实验" in printed
    assert "实际 起跳 1 次 / 等待 1 段" in printed and "干预 起跳 1 次 / 等待 1 段" in printed


def test_rush_no_save_skips_shadow_and_keeps_active_without_files(monkeypatch, tmp_path):
    shadow = _run(monkeypatch, tmp_path / "shadow", "shadow", save=False)
    active = _run(monkeypatch, tmp_path / "active", "active", save=False)
    assert shadow.rush == [] and active.rush == [True]
    assert [frame for frame, up, _, _ in shadow.sends if not up] == [0]
    assert [frame for frame, up, _, _ in active.sends if not up] == [3]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("fault", "reason"), [("down", "input_failed"), ("focus", "focus_lost")])
def test_refused_rush_jump_is_not_an_actual_jump(monkeypatch, tmp_path, fault, reason):
    result = _run(monkeypatch, tmp_path, "active", fault=fault)
    part, = result.unfinished
    assert part["ended_by"] == reason
    assert part["rush_planning"]["recommended_jumps"] == int(fault == "down")
    assert part["rush_planning"]["jump_inputs"] == part["rush_planning"]["jump_interventions"] == 0
    assert result.planning["jump_inputs"] == 0
    assert not any(ok for _, up, _, ok in result.sends if not up)


def test_focus_lost_during_rush_wait_releases_held_space(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, "active", fault="focus_wait")
    assert result.sends[:2] == [(0, False, True, True), (1, True, False, True)]
    part, = result.unfinished
    assert part["ended_by"] == "focus_lost"
    assert part["rush_planning"]["waits"] == part["rush_planning"]["wait_interventions"] == 0


def test_non_playing_frame_breaks_wait_interval(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, "active", fault="gap")
    assert result.planning["recommended_waits"] == result.planning["waits"] == 2
    assert result.planning["wait_interventions"] == 1


def test_failed_space_release_cannot_count_as_a_rush_wait(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, "active", fault="up")
    assert (1, True, True, False) in result.sends
    assert (2, True, True, False) in result.sends
    assert result.planning["recommended_waits"] == 1 and result.planning["waits"] == 0
    assert result.planning["wait_interventions"] == 0
    assert result.planning["jump_inputs"] == 1 and result.planning["jump_interventions"] == 0


@pytest.mark.parametrize(("fault", "rush_attempts", "lamp_attempts", "status", "reason"), [
    ("missing_rush", [], [True], "unavailable", "interface_missing"),
    ("rush_init", [True], [True, True], "unavailable", "init_error"),
    ("lamp_init", [True], [True], "ready", None),
    ("rush_read", [True], [True, True], "failed", "policy_error"),
    ("lamp_read", [True, True], [True], "ready", None),
])
def test_rush_and_lamp_fail_independently(
    monkeypatch, tmp_path, fault, rush_attempts, lamp_attempts, status, reason,
):
    result = _run(monkeypatch, tmp_path, "active", lamp_mode="active", fault=fault)
    assert result.rush == rush_attempts and result.lamp == lamp_attempts
    assert (result.planning["status"], result.planning["failure_reason"]) == (status, reason)
    if fault in ("missing_rush", "rush_init"):
        assert result.planning["jump_inputs"] == 1 and result.planning["jump_interventions"] == 0
        assert any(message.startswith("[RUSH预测提示]") for message in result.reports)
    if fault == "lamp_init":
        assert result.planning["jump_interventions"] == 1


@pytest.mark.parametrize(("fault", "status", "reason"), [
    ("shadow_read", "failed", "observer_error"), ("rush_init", "unavailable", "init_error"),
])
def test_shadow_observation_failure_preserves_baseline_input(monkeypatch, tmp_path, fault, status, reason):
    baseline = _run(monkeypatch, tmp_path / "off", "off", lamp_mode="active")
    result = _run(monkeypatch, tmp_path / "shadow", "shadow", lamp_mode="active", fault=fault)
    assert result.sends == baseline.sends and result.lamp == baseline.lamp
    assert not result.unfinished
    assert (result.planning["status"], result.planning["failure_reason"]) == (status, reason)


@pytest.mark.parametrize(("raw", "expected"), [
    (None, "shadow"), ('"off"', "off"), ('"shadow"', "shadow"), ('"active"', "active"),
    ('"ACTIVE"', "off"), ('" active "', "off"), ("true", "off"),
])
def test_rush_config_requires_exact_active_opt_in(tmp_path, raw, expected):
    config = tmp_path / "config.toml"
    field = f"rush_planning = {raw}\n" if raw is not None else ""
    config.write_text(f'[bot]\nlamp_planning = "active"\n{field}', encoding="utf-8")
    bot = load_config(config).bot
    assert bot.rush_planning == expected and bot.lamp_planning == "active"
