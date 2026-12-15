from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from coinrush.bot import lamp_layout, runner as runner_module
from coinrush.bot.cliff_route import CliffPlan
from coinrush.bot.flight_log import (
    CLIFF_EXAMPLES_PER_KIND,
    _cliff_planning,
    cliff_planning_example_text,
    cliff_planning_text,
    save_run_observation,
    summarize_runs,
)
from coinrush.bot.policy import ActionDecision
from coinrush.bot.run_stats import CliffPlanningStats
from coinrush.bot.runner import BotRunner
from coinrush.bot.tracker import TrackedState
from coinrush.cli import main
from coinrush.config import AppConfig, HumanizerConfig
from coinrush.gui import Console, GuiServices
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController
from coinrush.vision.types import BBox, FramePerception, GameState, PlayerState
from tests.test_bot_runner import FakeOcrBackend, FakeWindowProvider, _win


@dataclass(frozen=True)
class _Plan:
    action: str
    applied: bool = False
    route: str = "relay"
    reason: str = "synthetic_window"
    target_px: float | None = 729.25
    speed_px_s: float = 626.04
    speed_trusted: bool = True
    window_start_s: float | None = -0.025
    window_end_s: float | None = -0.025
    launch_delay_s: float | None = 0.02
    observed_lamps: int = 2
    template_support: int = 0


def _terminal_hook() -> CliffPlan:
    return CliffPlan(
        "hook", "relay", "landing_short_hook", applied=True, target_px=42.0,
        landing_bank_px=261.5, landing_margin_px=-18.25, flight_samples=6,
    )


def _run(monkeypatch, out_root, mode="active", *, fault=None, save=True, landing_plan=None):
    cfg = AppConfig()
    cfg.bot = replace(cfg.bot, target_fps=40, lamp_planning=mode, save_run_logs=save, save_death_clip=False)
    cfg.recording.dir = str(out_root)
    player = PlayerState(True, BBox(421, 425, 469, 470), 470, False, False)
    playing = FramePerception(GameState.PLAYING, 0.9, player, True, (), None, (), (), (), 2.0)
    rush = replace(playing, is_rush=True)
    transition = replace(playing, is_transition=True)
    settlement = replace(playing, state=GameState.SETTLEMENT)
    frames = [playing] * 4 + [rush, transition] + [playing] * 3 + [settlement]
    canvas = np.zeros((720, 1280, 3), np.uint8)
    index = -1
    clock = 1.0
    stopped = False
    foreground = True
    keys, reports, reads = [], [], []
    hotkeys = SimpleNamespace(is_active=True, pause_count=0)

    class Policy:
        active = False
        last_lamp_plan = None

        def enable_lamp_planning(self, _vision, _library, *, active=False):
            self.active = active

        def reset(self):
            pass

        def step(self, _tracked):
            nonlocal foreground, stopped
            if index == 7 and fault in ("focus", "stop", "pause", "release"):
                if fault == "focus":
                    foreground = False
                elif fault == "stop":
                    stopped = True
                elif fault == "pause":
                    hotkeys.pause_count += 1
                return ActionDecision(False, "AIRBORNE", "grapple_release")
            if not self.active and index < 2:
                return ActionDecision(True, "JUMP_TAP", "jump_cliff" if index == 0 else "tap_hold")
            if self.active:
                if index == 2:
                    return ActionDecision(True, "JUMP_TAP", "jump_cliff")
                if index == 6:
                    return ActionDecision(True, "GRAPPLING", "grapple_chandelier")
                if index == 7:
                    return ActionDecision(True, "GRAPPLING", "grapple_hold")
            return ActionDecision(False, "AIRBORNE", "tap_release" if index <= 3 else "hold_none")

        @property
        def last_cliff_plan(self):
            reads.append(index)
            if fault == "release_only":
                return None
            if index == 3 and fault == "read":
                raise RuntimeError("synthetic telemetry read failure")
            if index == 6 and fault == "focus":
                return _Plan("wait")
            action = {0: "wait", 1: "wait", 2: "jump", 6: "hook", 7: "hook"}.get(index)
            if index == 7 and fault in ("focus", "stop", "pause", "release"):
                action = "wait"
            applied = self.active and not (fault == "original_hook" and index == 6)
            if action == "hook" and landing_plan is not None:
                return replace(landing_plan, applied=applied)
            route = "laser_relay" if action == "hook" else "relay"
            return _Plan(action, applied, route=route) if action is not None else None

    if fault == "legacy":
        monkeypatch.delattr(Policy, "last_cliff_plan")

    def grab(*_args):
        nonlocal index
        index += 1
        return canvas

    def wait(delay):
        nonlocal clock, foreground, stopped
        clock += delay
        foreground = True
        stopped = index == len(frames) - 1

    def send(scancode, up):
        assert scancode == 0x39
        keys.append((index, up, foreground))
        return not ((fault == "input" and index == 6 and not up) or (fault == "release" and index == 7 and up))

    monkeypatch.setattr(lamp_layout, "load_library", lambda _path: None)
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(runner_module, "is_settlement_ready", lambda *_: True)
    controller = KeyController(
        backend=SimpleNamespace(send=send), is_foreground=lambda: foreground,
        humanizer=Humanizer(HumanizerConfig(enabled=False)), register_atexit=False,
    )
    hotkeys.stop_event = SimpleNamespace(is_set=lambda: stopped, wait=wait)
    runner = BotRunner(
        capture_source=SimpleNamespace(grab_playfield_canvas=grab, close_thread=lambda: None),
        window_provider=FakeWindowProvider([_win()], lambda _: foreground),
        key_controller=controller,
        detector=SimpleNamespace(analyze=lambda _: frames[index]),
        tracker=SimpleNamespace(
            update=lambda t, perc: TrackedState(t, perc, 600, 470, 0, False, ()), reset=lambda: None,
        ),
        policy=Policy(),
        hotkeys=hotkeys,
        cfg=cfg, active_hwnd_box=[0], ocr_backend=FakeOcrBackend(), report=reports.append,
    )
    assert runner.run() == 0
    assert not controller.pressed_keys
    return keys, reports, reads


def _planning(out_root: Path) -> dict:
    report = summarize_runs(out_root, include_lamps=True)
    rows = [*report["records"], *report["unfinished_lamp_observations"]]
    planning, = [row["lamp_evidence"]["planning"] for row in rows if row["lamp_evidence"] is not None]
    return planning


def test_cliff_modes_and_read_only_report_surfaces(monkeypatch, tmp_path, capsys):
    original, _, off_reads = _run(monkeypatch, tmp_path / "off", "off")
    shadow, _, _ = _run(monkeypatch, tmp_path / "shadow", "shadow")
    active, _, reads = _run(monkeypatch, tmp_path / "active")
    assert original == shadow == [(0, False, True), (2, True, True)]
    assert active == [(2, False, True), (3, True, True), (6, False, True), (8, True, True)]
    assert not off_reads and reads == [0, 1, 2, 3, 6, 7, 8]
    assert "cliff" not in _planning(tmp_path / "off")
    for mode, executed in (("shadow", 0), ("active", 1)):
        cliff = _planning(tmp_path / mode)["cliff"]
        assert cliff["actions"] == {
            action: {"suggested_frames": frames, "suggested_episodes": 1, "executed": executed}
            for action, frames in (("jump", 1), ("hook", 2), ("wait", 2))
        }
        assert cliff["baseline_inputs"] == {"jump": int(mode == "shadow"), "hook": 0}
        assert not any(cliff["blocked"].values())
    expected = next(row for row in cliff["examples"] if row["action"] == "hook" and row["executed"])
    assert expected["route"] == "laser_relay" and expected["target_px"] == 729.2
    assert expected["speed_px_s"] == 626 and expected["speed_trusted"] is True
    assert expected["window_start_ms"] == expected["window_end_ms"] == -25
    assert expected["launch_delay_ms"] == 20 and expected["observed_lamps"] == 2 and expected["template_support"] == 0

    args = ["run-report", "--recordings-dir", str(tmp_path / "active"), "--lamps"]
    assert main(args + ["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["records"][0]["lamp_evidence"]["planning"]["cliff"] == cliff
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "起跳发送 1 次 · 出钩发送 1 次 · 主动等待 1 段" in text
    assert "已发送出钩 · 连续激光接灯" in text and "相对窗口 -25 ～ -25 ms" in text
    assert main(["run-report", "--recordings-dir", str(tmp_path / "shadow"), "--lamps"]) == 0
    text = capsys.readouterr().out
    assert "原策略发送起跳 · relay" in text and "已发送起跳" not in text

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path / "active")
    ui = Console.__new__(Console)
    ui.rows = GuiServices(cfg).history(recheck_ocr=False, cancelled=lambda: False)["records"]
    lines = []
    ui.details = SimpleNamespace(configure=lambda **values: lines.append(values["text"]))
    ui.tree = SimpleNamespace(selection=lambda: ("0",))
    ui._show_details()
    assert "接灯路线建议（帧 / 段）" in lines[0]
    assert "已发送出钩 · 连续激光接灯" in lines[0] and "建议出钩 · 连续激光接灯" not in lines[0]


def test_optional_route_read_failure_keeps_required_key_release(monkeypatch, tmp_path):
    keys, reports, _ = _run(monkeypatch, tmp_path, fault="read")
    assert (3, True, True) in keys
    assert sum("路线记录读取失败" in message for message in reports) == 1
    cliff = _planning(tmp_path)["cliff"]
    assert cliff["read_error_frames"] == 1 and cliff["actions"]["hook"]["executed"] == 1


def test_original_hook_sent_in_active_mode_is_not_a_route_intervention(monkeypatch, tmp_path):
    keys, _, _ = _run(monkeypatch, tmp_path, fault="original_hook")
    assert (6, False, True) in keys
    cliff = _planning(tmp_path)["cliff"]
    assert cliff["baseline_inputs"]["hook"] == 1 and cliff["actions"]["hook"]["executed"] == 0
    baseline, = (example for example in cliff["examples"] if example["baseline_input"] is not None)
    assert baseline["baseline_input"] == "hook" and not baseline["executed"]


def test_failed_hook_send_remains_a_suggestion(monkeypatch, tmp_path, capsys):
    keys, _, _ = _run(monkeypatch, tmp_path, fault="input")
    assert (6, False, True) in keys and (7, False, True) in keys and (8, True, True) in keys
    cliff = _planning(tmp_path)["cliff"]
    assert cliff["actions"]["hook"] == {
        "suggested_frames": 2, "suggested_episodes": 2, "executed": 0,
    }
    assert cliff["blocked"]["hook"] == 1 and cliff["baseline_inputs"]["hook"] == 0
    blocked, = (example for example in cliff["examples"] if example["blocked_by"] is not None)
    assert blocked["blocked_by"] == "input_failed" and not blocked["executed"]
    assert main(["run-report", "--lamps", "--recordings-dir", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "出钩被拦截（发送失败）" in text and "已发送出钩" not in text


@pytest.mark.parametrize(("fault", "foreground", "cause"), [
    ("focus", False, "focus_lost"), ("stop", True, "stopped"), ("pause", True, "paused"),
    ("release", True, "release_failed"),
])
def test_route_wait_cancelled_after_decision_still_releases(monkeypatch, tmp_path, fault, foreground, cause):
    keys, _, _ = _run(monkeypatch, tmp_path, fault=fault)
    assert (7, True, foreground) in keys
    if fault == "release":
        assert (8, True, True) in keys
    cliff = _planning(tmp_path)["cliff"]
    assert cliff["actions"]["wait"]["executed"] == 1 and cliff["blocked"]["wait"] == 1
    assert cliff["blocked_reasons"][cause] == 1
    if fault == "focus":
        assert cliff["actions"]["wait"]["suggested_episodes"] == 2
    blocked, = (example for example in cliff["examples"] if example["blocked_by"] is not None)
    assert blocked["blocked_by"] == cause and not blocked["executed"]


@pytest.mark.parametrize("fault", ["legacy", "release_only"])
def test_route_is_unknown_when_the_policy_provides_no_route_evidence(monkeypatch, tmp_path, capsys, fault):
    _run(monkeypatch, tmp_path, "shadow", fault=fault)
    assert "cliff" not in _planning(tmp_path)
    assert main(["run-report", "--lamps", "--recordings-dir", str(tmp_path)]) == 0
    assert "接灯路线记录未知" in capsys.readouterr().out


def test_active_without_save_keeps_dispatch(monkeypatch, tmp_path):
    keys, _, _ = _run(monkeypatch, tmp_path / "unsaved", save=False)
    assert (2, False, True) in keys and (6, False, True) in keys
    assert not (tmp_path / "unsaved").exists()


def test_cliff_examples_are_bounded_and_route_change_starts_an_episode():
    stats = CliffPlanningStats("active", 0.0)
    jump = ActionDecision(True, "JUMP_TAP", "jump_cliff")
    for frame in range(20):
        plan = _Plan("jump", True, route="relay" if frame % 2 == 0 else "shore")
        stats.observe(frame / 40, plan, jump, space_pressed=True, space_down=True, interruption=None)
    result = stats.summary()
    assert result["actions"]["jump"] == {"suggested_frames": 20, "suggested_episodes": 20, "executed": 20}
    assert len(result["examples"]) == 6 and result["omitted_examples"] == 34


def test_block_reason_totals_include_reasons_beyond_the_example_limit():
    stats = CliffPlanningStats("active", 0.0)
    jump = ActionDecision(True, "JUMP_TAP", "jump_cliff")
    for frame, reason in enumerate(("input_failed",) * 4 + ("focus_lost",)):
        stats.observe(frame / 40, _Plan("jump", True), jump, space_pressed=False, space_down=False, interruption=reason)
    result = stats.summary()
    assert result["blocked"]["jump"] == 5
    assert result["blocked_reasons"] == {"input_failed": 4, "focus_lost": 1}
    assert all(entry["blocked_by"] != "focus_lost" for entry in result["examples"])
    text = cliff_planning_text({"mode": "active", "cliff": result})
    assert "发送失败 4" in text and "失焦 1" in text


def test_terminal_hook_evidence_is_written_and_read_by_run_report(monkeypatch, tmp_path, capsys):
    keys, _, _ = _run(monkeypatch, tmp_path, landing_plan=_terminal_hook())
    assert (6, False, True) in keys

    cliff = _planning(tmp_path)["cliff"]
    attempts = [row for row in cliff["examples"] if row["reason"] == "landing_short_hook"]
    assert [row["executed"] for row in attempts] == [False, True]
    for row in attempts:
        assert row["landing_bank_px"] == 261.5
        assert row["landing_margin_px"] == -18.25
        assert row["flight_samples"] == 6

    args = ["run-report", "--recordings-dir", str(tmp_path), "--lamps"]
    assert main(args) == 0
    sent, = [line for line in capsys.readouterr().out.splitlines() if "已发送出钩 · relay · landing_short_hook" in line]
    assert "距岸 261.5 px · 预计余量 -18.25 px · 轨迹样本 6 帧" in sent


def test_falling_relay_examples_keep_event_names_and_show_chinese_labels(tmp_path):
    entries = [
        {"action": "hook", "route": "falling_relay", "reason": "falling_relay_last_window", "at_ms": 1},
        {"action": "baseline", "route": "falling_relay", "reason": "falling_relay_uncertain", "at_ms": 2},
        {"action": "hook", "route": "laser_relay", "reason": "laser_catch_window", "at_ms": 3},
    ]
    save_run_observation(tmp_path, "stopped", {
        "lamp_evidence": {"schema_version": 1, "encounters": [], "planning": {
            "schema_version": 1, "mode": "shadow", "status": "ready", "cliff": {"examples": entries},
        }},
    })
    parsed = _planning(tmp_path)["cliff"]["examples"]

    assert [(row["route"], row["reason"]) for row in parsed] == [(e["route"], e["reason"]) for e in entries]
    assert cliff_planning_example_text(parsed[0]).startswith("建议出钩 · 急坠接力 · 确认最后出钩窗口")
    assert cliff_planning_example_text(parsed[1]).startswith("沿用原策略 · 急坠接力 · 裁边灯的出钩证据不足")
    assert cliff_planning_example_text(parsed[2]).startswith("建议出钩 · 连续激光接灯 · laser_catch_window")


def test_landing_evidence_missing_or_invalid_values_stay_unknown(tmp_path):
    variants = [
        ({}, (None, None, None)),
        ({"landing_bank_px": float("inf"), "landing_margin_px": float("nan"), "flight_samples": True},
         (None, None, None)),
        ({"landing_bank_px": -5, "landing_margin_px": "-18", "flight_samples": -1}, (None, None, None)),
        ({"landing_bank_px": True, "landing_margin_px": False, "flight_samples": 4.5}, (None, None, None)),
        ({"flight_samples": 0}, (None, None, None)),
        ({"landing_bank_px": 41.25, "flight_samples": 0}, (41.25, None, 0)),
        ({"landing_bank_px": 0, "landing_margin_px": 0, "flight_samples": 6}, (0, 0, 6)),
    ]
    entries = [
        {"action": "baseline", "route": "shore", "reason": "historical", "at_ms": i, **extra}
        for i, (extra, _) in enumerate(variants)
    ]
    save_run_observation(tmp_path, "stopped", {
        "lamp_evidence": {"schema_version": 1, "encounters": [], "planning": {
            "schema_version": 1, "mode": "shadow", "status": "ready", "cliff": {"examples": entries},
        }},
    })

    parsed = _planning(tmp_path)["cliff"]["examples"]
    for row, (raw, values) in zip(parsed, variants, strict=True):
        assert (row["landing_bank_px"], row["landing_margin_px"], row["flight_samples"]) == values
        for text in (cliff_planning_example_text(row), cliff_planning_example_text({**row, **raw})):
            assert ("距岸" in text) is (values[0] is not None)
            assert ("预计余量" in text) is (values[1] is not None)
            assert ("轨迹样本" in text) is (values[2] is not None)


@pytest.mark.parametrize("terminal_at", [0, CLIFF_EXAMPLES_PER_KIND])
def test_landing_hook_survives_example_cap_and_brief_selection(terminal_at):
    stats = CliffPlanningStats("active", 0.0)
    hook = ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    for frame in range(CLIFF_EXAMPLES_PER_KIND + 2):
        plan = _terminal_hook() if frame == terminal_at else _Plan("hook", True)
        stats.observe(frame / 40, plan, hook, space_pressed=True, space_down=True, interruption=None)

    cliff = stats.summary()
    assert cliff["actions"]["hook"] == {"suggested_frames": 5, "suggested_episodes": 1, "executed": 5}
    assert cliff["omitted_examples"] == 2
    actual = [row for row in cliff["examples"] if row["executed"]]
    assert len(actual) == CLIFF_EXAMPLES_PER_KIND
    landing, = [row for row in actual if row["reason"] == "landing_short_hook"]
    assert landing["at_ms"] == terminal_at * 25 and landing["landing_margin_px"] == -18.25
    chosen, = _cliff_planning(cliff, brief=True)["examples"]
    assert chosen["executed"] and chosen["reason"] == "landing_short_hook"
    assert chosen["flight_samples"] == 6
