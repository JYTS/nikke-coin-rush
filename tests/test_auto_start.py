from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from threading import Event, enumerate as running_threads, get_ident
from time import monotonic
from types import SimpleNamespace

import cv2
import pytest
from pynput import keyboard

from coinrush import cli
from coinrush.bot import BotConfig, BotPolicy, PerceptionTracker
from coinrush.bot import flight_log, runner as runner_module
from coinrush.bot.guarded_grapple import GrappleContact
from coinrush.bot.auto_start import AutoStartBatch
from coinrush.bot.guarded_run import GuardedRestartMouse, GuardedSingleRun
from coinrush.bot.guarded_vision import GuardedSceneEvidence
from coinrush.bot.rolling_lamps import HistoricalHooks
from coinrush.bot.runner import BotRunner
from coinrush.bot.success_routes import SuccessRouteIndex
from coinrush.config import AppConfig, HumanizerConfig
from coinrush.hotkeys import HotkeyListener
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController
from coinrush.vision.detector import VisionDetector
from coinrush.vision.settlement import is_settlement_ready
from coinrush.vision.types import GameState
from coinrush.window import GuardedTargetError
from tests.test_bot_runner import FakeKeyBackend, FakeOcrBackend, _jump_frame, _settle_frame, _settle_unready_frame, _win
from tests.test_vision import _blank_frame, _draw_hud

_F8 = keyboard.Key.f8
_F9 = keyboard.Key.f9


@dataclass(frozen=True)
class Step:
    screen: str = "settle"
    advance: float = 0.25
    foreground: bool = True
    keys: tuple = ()
    hwnd: int = 0x100
    interactive: bool = True
    identity_known: bool = True
    resized: bool = False
    offset_x: int = 0


def _pause_frame():
    frame = _jump_frame()
    frame[230:435, 460:825] //= 2
    cv2.rectangle(frame, (466, 251), (812, 413), (245, 245, 245), -1)
    cv2.rectangle(frame, (587, 242), (707, 268), (25, 25, 25), -1)
    cv2.rectangle(frame, (788, 239), (822, 269), (35, 35, 35), -1)
    cv2.line(frame, (797, 245), (812, 261), (250, 250, 250), 3)
    cv2.line(frame, (812, 245), (797, 261), (250, 250, 250), 3)
    return frame


class ScriptedGame:
    def __init__(self, steps, hk, start_t):
        self.steps = steps
        self.hk = hk
        self.index = 0
        self.t = start_t
        self.closed = False
        self.capture_closed = Event()
        self.capture_threads = set()
        self.closing_thread = None
        self.captured = []
        self.key_frames = []
        self.force_background = False
        countdown = _blank_frame()
        _draw_hud(countdown, hp_frac=1.0)
        cv2.rectangle(countdown, (510, 240), (770, 420), (20, 200, 240), -1)
        cv2.rectangle(countdown, (535, 265), (745, 395), (170, 95, 20), -1)
        fresh_play = _jump_frame()
        _draw_hud(fresh_play, hp_frac=0.98)
        fresh_play[22:45, 599:647] = 235
        fresh_play[22:45, 689:725] = 235
        fresh_play[67:76, 503:519] = 235
        low_hp = _jump_frame()
        low_hp[81:95, 493:784] = 0
        _draw_hud(low_hp, hp_frac=0.436)
        rush_a = fresh_play.copy()
        cv2.rectangle(rush_a, (442, 61), (483, 106), (225, 255, 0), -1)
        rush_b = rush_a.copy()
        rush_b[264, 800] = (200, 200, 200)
        game_over = _blank_frame()
        _draw_hud(game_over, hp_frac=0.0)
        hud_only = _blank_frame()
        _draw_hud(hud_only, hp_frac=0.50)
        flash = _blank_frame()
        flash[:, 372:908] = 248
        rush_flash = rush_a.copy()
        cv2.rectangle(rush_flash, (480, 280), (800, 610), (20, 140, 245), -1)
        rush_exit_flash = fresh_play.copy()
        cv2.rectangle(rush_exit_flash, (480, 280), (800, 610), (20, 140, 245), -1)
        partial_hud_flash = _blank_frame()
        cv2.rectangle(partial_hud_flash, (785, 20), (825, 65), (20, 140, 245), -1)
        cv2.rectangle(partial_hud_flash, (480, 280), (800, 610), (20, 140, 245), -1)
        self.frames = {
            "game_over": game_over, "hud_only": hud_only, "unknown": _blank_frame(), "flash": flash,
            "countdown": countdown, "playing": _jump_frame(), "fresh": fresh_play,
            "rush_a": rush_a, "rush_b": rush_b, "rush_flash": rush_flash,
            "rush_exit_flash": rush_exit_flash, "partial_hud_flash": partial_hud_flash,
            "settle": _settle_frame(), "paused": _pause_frame(), "low_hp": low_hp,
            "unready": _settle_unready_frame(), "missing": None, "loading": _blank_frame() * 0,
        }

    @property
    def step(self):
        return self.steps[self.index]

    def send_hotkeys(self, *keys):
        for key in keys:
            self.hk.handle_key_event(key, pressed=True, injected=False)
            self.hk.handle_key_event(key, pressed=False, injected=False)

    def wait(self, _seconds):
        self.index += 1
        assert self.index < len(self.steps), "Runner did not stop at the scripted limit"
        self.t += self.step.advance
        self.send_hotkeys(*self.step.keys)
        return self.hk.stop_event.is_set()

    def find_window(self):
        return _win(self.step.hwnd)

    def is_foreground(self, hwnd):
        return not self.force_background and self.step.foreground and self.step.hwnd == hwnd

    def guarded_view(self):
        if not self.step.identity_known or self.step.hwnd != 0x100:
            raise GuardedTargetError("目标游戏窗口、进程身份或权限发生变化")
        if not self.step.interactive or not self.is_foreground(0x100):
            return None
        window = self.find_window()
        rect = window.client_rect_screen
        if self.step.resized or self.step.offset_x:
            window = replace(window, client_rect_screen=replace(
                rect, left=rect.left + self.step.offset_x, right=rect.right + self.step.offset_x - self.step.resized,
            ))
        return window

    def grab_playfield_canvas(self, *_args):
        assert self.is_foreground(self.step.hwnd) and self.hk.is_active
        self.capture_threads.add(get_ident())
        self.captured.append(self.index)
        return self.frames[self.step.screen]

    def close_thread(self):
        self.closing_thread = get_ident()
        self.closed = True
        self.capture_closed.set()


class FakeMouse:
    def __init__(self, game, click_ok, fail_first_release, on_move=None):
        self.game = game
        self.click_ok = click_ok
        self.moves = []
        self.events = []
        self.fail_first_release = fail_first_release
        self.on_move = on_move

    def move(self, x, y):
        self.moves.append((self.game.index, x, y))
        if self.on_move is not None:
            self.on_move(self.game)
        return True

    def left_button(self, up):
        self.events.append((self.game.index, up))
        if up and self.fail_first_release:
            self.fail_first_release = False
            return False
        return up or self.click_ok


@pytest.fixture
def run_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def run(
        steps, *, max_runs=1, start_t=0.0, click_ok=True, save_logs=False, automatic=True,
        on_decision=None, fail_key_down_at=None, guarded_seconds=None, expected_code=0,
        restart_delay_s=0.2, cursor_on_target=True, real_save=False, verify_before_click=None,
        fail_first_mouse_release=False, before_work=None, blocked_stage=None, fail_key_up=False, ocr_backend=None,
        on_mouse_move=None, after_run=None, rolling=False,
    ):
        cfg = AppConfig()
        cfg.recording.dir = str(tmp_path)
        cfg.bot = BotConfig(
            max_runs=max_runs, auto_restart=automatic, restart_delay_s=restart_delay_s,
            enable_human_jitter=False, save_run_logs=save_logs, save_death_clip=False,
            lamp_strategy="rolling" if rolling else "route", lamp_planning="active" if rolling else "shadow",
        )
        hk = HotkeyListener(initially_active=True)
        game = ScriptedGame(steps, hk, start_t)
        released = Event()
        if blocked_stage == "capture":
            grab = game.grab_playfield_canvas

            def instrumented_grab(*args):
                before_work(game, released)
                return grab(*args)

            monkeypatch.setattr(game, "grab_playfield_canvas", instrumented_grab)
        monkeypatch.setattr(runner_module, "time", SimpleNamespace(perf_counter=lambda: game.t))
        monkeypatch.setattr(hk.stop_event, "wait", game.wait)
        saved = []
        save_run_artifacts = runner_module.save_run_artifacts

        def save(**kwargs):
            saved.append(kwargs["run_stats"])
            if real_save:
                return save_run_artifacts(**kwargs)
            return None

        monkeypatch.setattr(runner_module, "save_run_artifacts", save)
        monkeypatch.setattr(flight_log, "_code_version", lambda: {})
        mouse = FakeMouse(game, click_ok, fail_first_mouse_release, on_move=on_mouse_move)
        keys = FakeKeyBackend()
        send_key = keys.send

        def send(scancode, up):
            game.key_frames.append((game.index, up))
            if up and not fail_key_up:
                released.set()
            return send_key(scancode, up) and (not fail_key_up if up else game.index != fail_key_down_at)

        monkeypatch.setattr(keys, "send", send)
        policy = BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x)
        detector = VisionDetector(cfg.vision)
        if blocked_stage == "inference":
            analyze = detector.analyze

            def instrumented_analyze(canvas):
                before_work(game, released)
                return analyze(canvas)

            monkeypatch.setattr(detector, "analyze", instrumented_analyze)
        if blocked_stage == "policy":
            decide = policy.step

            def instrumented_policy(ts):
                before_work(game, released)
                return decide(ts)

            monkeypatch.setattr(policy, "step", instrumented_policy)
        if on_decision is not None:
            step = policy.step
            monkeypatch.setattr(policy, "step", lambda tracked: on_decision(game, step(tracked)))
        hwnd = [0x100]
        guarded = (
            None if guarded_seconds is None else GuardedSingleRun(
                guarded_seconds, game.t, game.guarded_view,
                verify_before_click=None if verify_before_click is None else lambda: verify_before_click(game),
            )
        )

        def can_send_input():
            if not (hk.is_active and not hk.stop_event.is_set() and game.is_foreground(hwnd[0])):
                return False
            return guarded is None or (not hk.pause_count and guarded.input_fresh(game.t))

        ctrl = KeyController(
            backend=keys,
            is_foreground=can_send_input,
            humanizer=Humanizer(HumanizerConfig(enabled=False)),
            sleep_fn=lambda _s: None,
            register_atexit=False,
            mouse_backend=mouse if guarded is None else GuardedRestartMouse(mouse, lambda *_point: True, guarded.abort),
            authorize_press=None if guarded is None else lambda point: guarded.authorize_press(
                point, clock=lambda: game.t, cursor_at_point=lambda *_point: cursor_on_target,
            ),
        )
        runner = BotRunner(
            capture_source=game,
            window_provider=game,
            key_controller=ctrl,
            detector=detector,
            tracker=PerceptionTracker(cfg.bot, cfg.vision),
            policy=policy,
            hotkeys=hk,
            cfg=cfg,
            active_hwnd_box=hwnd,
            ocr_backend=ocr_backend if ocr_backend is not None else FakeOcrBackend(),
            auto_start_target=_win() if automatic and guarded is None else None,
            guarded_run=guarded,
            guarded_focus_ok=None if guarded is None else (
                lambda: game.step.interactive and game.is_foreground(0x100)
            ),
        )
        exit_code = runner.run()
        if after_run is not None:
            after_run(game)
        assert exit_code == expected_code
        assert game.closed
        assert bool(ctrl.pressed_keys) == fail_key_up
        assert not any(thread.name == "coinrush-input-lease" for thread in running_threads())
        return game, mouse, keys, saved

    return run


@pytest.mark.parametrize("max_runs", [1, 2])
def test_auto_start_counts_only_new_play_from_own_click(run_batch, max_runs):
    steps = [
        Step("playing"), Step("unready"), Step("settle", foreground=False),
        Step("settle"), Step("settle"), Step("settle"), Step("settle"),
        Step("countdown"), Step("playing"), Step("settle"),
    ]
    if max_runs == 2:
        steps += [Step(), Step(), Step("countdown"), Step("playing"), Step()]
    steps += [Step()]
    game, mouse, keys, saved = run_batch(steps, max_runs=max_runs, save_logs=True)

    click_steps = [4] if max_runs == 1 else [4, 11]
    assert mouse.moves == [(idx, 715, 633) for idx in click_steps]
    assert mouse.events == [(idx, up) for idx in click_steps for up in (False, True)]
    assert keys.events == [(0x39, up) for _ in click_steps for up in (False, True)]
    assert 2 not in game.captured
    assert [stats["start_observed"] for stats in saved] == [True] * max_runs


def _guarded_opening():
    return [Step(advance=0.125)] * 3 + [
        Step("countdown", advance=0.125), Step("fresh", advance=0.125),
    ]


@pytest.mark.parametrize("guarded_seconds", [None, 15])
def test_rolling_active_uses_the_runner_guard_without_replaying_inputs(run_batch, monkeypatch, guarded_seconds):
    decisions, history_threads, starts, configured = [], set(), [], []
    configure = runner_module.configure_lamp_policy

    class HistoryProbe(HistoricalHooks):
        def start_run(self, cutoff):
            starts.append(cutoff)
            super().start_run(cutoff)

        def observe(self, ts):
            history_threads.add(get_ident())
            super().observe(ts)

    def configure_active(policy, *args, **kwargs):
        enabled = configure(policy, *args, **kwargs)
        configured.append((enabled and policy._cliff_actions is not None, kwargs["mode"], kwargs["strategy"]))
        return enabled

    def record_decision(game, decision):
        decisions.append((game.index, get_ident()))
        return decision

    monkeypatch.setattr(runner_module, "load_rolling_history",
                        lambda vision: HistoryProbe(vision, SuccessRouteIndex(())))
    monkeypatch.setattr(runner_module, "configure_lamp_policy", configure_active)
    if guarded_seconds is None:
        steps = [*_guarded_opening(), Step(advance=0.125), Step("fresh", advance=0.125)]
        allowed_presses = {4}
    else:
        steps = [
            *_guarded_opening(), Step("rush_flash", advance=0.125), *([Step("rush_a", advance=0.125)] * 3),
            Step("rush_exit_flash", advance=0.125), *([Step("fresh", advance=0.125)] * 3),
            Step(advance=0.125), Step("fresh", advance=0.125),
        ]
        allowed_presses = {4, 8, 12}
    game, mouse, _, saved = run_batch(
        steps, guarded_seconds=guarded_seconds, save_logs=True, rolling=True, on_decision=record_decision,
        expected_code=0 if guarded_seconds is None else 3,
    )
    assert configured == [(True, "active", "rolling")]
    assert sum(stamp is not None for stamp in starts) == 1
    assert history_threads == {thread for _, thread in decisions} == game.capture_threads
    assert (get_ident() in history_threads) == (guarded_seconds is None)
    presses = [index for index, up in game.key_frames if not up]
    assert presses[0] == 4 and presses[-1] == (4 if guarded_seconds is None else 12)
    assert set(presses) <= allowed_presses
    assert game.key_frames[-1][1] is True
    assert len(mouse.moves) == len(saved) == 1
    assert saved[0]["start_observed"] is True


def test_guarded_rolling_discards_a_late_history_observation(run_batch, monkeypatch, capsys):
    entered, unblock = Event(), Event()
    decisions = []

    class BlockingHistory(HistoricalHooks):
        def observe(self, ts):
            if ts.t >= 0.625:
                entered.set()
                unblock.wait(2.0)
            super().observe(ts)

    def record_decision(game, decision):
        decisions.append(game.index)
        return decision

    def finish_worker(game):
        try:
            assert entered.is_set()
            assert decisions == [4]
            assert game.key_frames == [(4, False), (5, True)]
        finally:
            unblock.set()
            assert game.capture_closed.wait(1.0)

    monkeypatch.setattr(runner_module, "load_rolling_history",
                        lambda vision: BlockingHistory(vision, SuccessRouteIndex(())))
    game, _, _, saved = run_batch(
        [*_guarded_opening(), Step("fresh", advance=0.125), Step("fresh", advance=0.125)],
        guarded_seconds=15, rolling=True, expected_code=1, on_decision=record_decision, after_run=finish_worker,
    )
    assert decisions == [4]
    assert game.key_frames == [(4, False), (5, True)]
    assert not saved
    assert "策略决策超时" in capsys.readouterr().out


def test_guarded_save(run_batch, tmp_path, capsys):
    steps = [
        Step(advance=0.125, interactive=False), Step(advance=0.125, foreground=False),
        Step("unready", advance=0.125),
        *_guarded_opening(), Step("game_over", advance=0.125),
        Step("unready", advance=0.125), Step(advance=0.125),
    ]
    game, mouse, keys, saved = run_batch(
        steps, guarded_seconds=15, save_logs=True, max_runs=20, real_save=True, expected_code=3,
    )
    assert game.captured == [2, 3, 4, 5, 5, 6, 7, 8, 9, 10]
    assert mouse.moves == [(5, 715, 633)]
    assert mouse.events == [(5, False), (5, True)]
    assert keys.events == [(0x39, False), (0x39, True)]
    assert game.key_frames == [(7, False), (8, True)]
    assert [stats["start_observed"] for stats in saved] == [True]
    assert (tmp_path / "runs.csv").is_file()
    assert len(list(tmp_path.glob("runs/*/settlement.png"))) == 1
    assert len(list(tmp_path.glob("runs/*/meta.json"))) == 1
    assert "本局已结算（已完成 1/1 局）" in capsys.readouterr().out


@pytest.mark.parametrize("interrupt", [
    Step(advance=0.125, foreground=False), Step(advance=0.125, interactive=False),
    Step(advance=0.125, identity_known=False), Step(advance=0.125, resized=True),
    Step("unready", advance=0.125), Step(advance=0.125, keys=(_F8, _F8)),
    Step(advance=0.125, keys=(_F9,)),
])
def test_guarded_single_run_cancels_after_readiness_even_before_click(run_batch, interrupt):
    steps = [Step(advance=0.125)] * 3 + [interrupt, Step(advance=0.125)]
    game, mouse, keys, saved = run_batch(
        steps, guarded_seconds=15, restart_delay_s=0.5, expected_code=1,
    )
    assert game.index == 3
    assert not (mouse.moves or mouse.events or keys.events or saved)


@pytest.mark.parametrize("interrupt", [
    Step("fresh", advance=0.125, foreground=False), Step("fresh", advance=0.125, interactive=False),
    Step("fresh", advance=0.125, hwnd=0x200), Step("fresh", advance=0.125, resized=True),
    Step("fresh", advance=0.5), Step("unknown", advance=0.125),
    Step("missing", advance=0.125), Step("countdown", advance=0.125),
    Step("paused", advance=0.125), Step("flash", advance=0.125),
    Step("fresh", advance=0.125, keys=(_F9,)), Step("fresh", advance=0.125, keys=(_F8, _F8)),
])
def test_guarded_single_run_releases_held_key_and_never_recovers(run_batch, interrupt):
    game, mouse, keys, saved = run_batch(
        [*_guarded_opening(), interrupt, Step(advance=0.125)],
        guarded_seconds=15, expected_code=1, save_logs=True,
    )
    assert game.index == 5
    assert mouse.events == [(2, False), (2, True)]
    assert keys.events == [(0x39, False), (0x39, True)]
    assert game.key_frames == [(4, False), (5, True)]
    assert not saved


@pytest.mark.parametrize("next_screen", ["fresh", "unknown"])
def test_guarded_single_run_does_not_take_over_unconfirmed_opening(run_batch, next_screen):
    steps = [Step(advance=0.125)] * 3 + [Step(next_screen, advance=0.125), Step()]
    game, mouse, keys, saved = run_batch(steps, guarded_seconds=15, expected_code=1)
    assert game.index == 3
    assert mouse.events == [(2, False), (2, True)]
    assert not (keys.events or saved)


def test_guarded_single_run_does_not_resume_after_terminal_evidence(run_batch):
    game, mouse, keys, saved = run_batch(
        [*_guarded_opening(), Step("game_over", advance=0.125), Step("fresh", advance=0.125), Step()],
        guarded_seconds=15, expected_code=1,
    )
    assert game.index == 6
    assert game.key_frames == [(4, False), (5, True)]
    assert len(mouse.moves) == 1
    assert not saved


def test_guarded_single_run_rechecks_after_policy(run_batch):
    def lose_focus(game, decision):
        if game.index == 5:
            game.force_background = True
        return decision

    game, mouse, keys, saved = run_batch(
        [*_guarded_opening(), Step("fresh", advance=0.125), Step()],
        guarded_seconds=15, expected_code=1, on_decision=lose_focus,
    )
    assert game.index == 5
    assert game.key_frames == [(4, False), (5, True)]
    assert len(mouse.moves) == 1
    assert not saved


def test_guarded_single_run_refuses_misdirected_click_without_retry(run_batch):
    game, mouse, keys, saved = run_batch(
        [*_guarded_opening(), Step()], guarded_seconds=15, expected_code=1, cursor_on_target=False,
    )
    assert game.index == 2
    assert mouse.moves == [(2, 715, 633)]
    assert not (mouse.events or keys.events or saved)


def test_guarded_single_run_releases_mouse_again_on_failure_and_stops(run_batch):
    game, mouse, keys, saved = run_batch(
        _guarded_opening(), guarded_seconds=15, expected_code=1, fail_first_mouse_release=True,
    )
    assert game.index == 2
    assert mouse.events == [(2, False), (2, True), (2, True)]
    assert not (keys.events or saved)


def test_guarded_single_run_rechecks_build_and_config_before_click(run_batch):
    def version_changed(_game):
        raise ValueError("当前源码、入口或布局库与已核验版本不同")

    game, mouse, keys, saved = run_batch(
        _guarded_opening(), guarded_seconds=15, expected_code=1, verify_before_click=version_changed,
    )
    assert game.index == 2
    assert not (mouse.moves or mouse.events or keys.events or saved)


def test_guarded_click_rechecks_screen_after_reading_build(run_batch):
    def change_page(game):
        game.frames["settle"] = game.frames["unknown"]

    game, mouse, keys, saved = run_batch(
        _guarded_opening(), guarded_seconds=15, expected_code=1, verify_before_click=change_page,
    )
    assert game.index == 2
    assert not (mouse.moves or mouse.events or keys.events or saved)


def test_guarded_click_requires_button_at_cursor(run_batch):
    def obscure_click_point(game):
        frame = game.frames["settle"].copy()
        cv2.rectangle(frame, (698, 623), (731, 644), (30, 30, 30), -1)
        assert is_settlement_ready(frame)
        game.frames["settle"] = frame

    game, mouse, keys, saved = run_batch(
        _guarded_opening(), guarded_seconds=15, expected_code=1, verify_before_click=obscure_click_point,
    )
    assert game.index == 2
    assert not (mouse.moves or mouse.events or keys.events or saved)


def test_guarded_click_rejects_same_foreground_window_shifted_by_move(run_batch):
    def shift_window(game):
        game.steps[game.index] = replace(game.step, offset_x=35)
        assert game.is_foreground(0x100)

    game, mouse, keys, saved = run_batch(
        _guarded_opening(), guarded_seconds=15, expected_code=1, on_mouse_move=shift_window,
    )
    assert game.index == 2
    assert mouse.moves == [(2, 715, 633)]
    assert not (mouse.events or keys.events or saved)


@pytest.mark.parametrize(("blocked_stage", "fault"), [
    ("capture", "focus"), ("capture", "lock"), ("capture", "lease"), ("capture", "stop"),
    ("inference", "focus"), ("policy", "lease"),
])
def test_guarded_releases_while_runner_is_blocked(run_batch, blocked_stage, fault):
    def block_runner(game, released):
        if game.index != 5:
            return
        if fault == "focus":
            game.force_background = True
        elif fault == "lock":
            game.steps[5] = replace(game.step, interactive=False)
        elif fault == "lease":
            game.t += 0.3
        else:
            game.send_hotkeys(_F9)
        assert released.wait(0.5), "Key must be released before the runner can continue"
        game.force_background = False

    game, mouse, keys, saved = run_batch(
        [*_guarded_opening(), Step("fresh", advance=0.125), Step()],
        guarded_seconds=15, expected_code=1, before_work=block_runner, blocked_stage=blocked_stage,
    )
    assert game.index == 5
    assert game.key_frames == [(4, False), (5, True)]
    assert mouse.events == [(2, False), (2, True)]
    assert not saved


@pytest.mark.parametrize(("stage", "reason"), [
    ("capture", "游戏画面采集超时"), ("inference", "游戏画面识别超时"), ("policy", "策略决策超时"),
])
def test_guarded_timeout_returns_without_waiting_for_stalled_call(run_batch, capsys, stage, reason):
    allow_capture_return = Event()
    blocked_at = []
    slot = 5

    def block_capture(game, _released):
        if game.index == slot:
            blocked_at.append(monotonic())
            allow_capture_return.wait(2.0)

    def check_return(game):
        try:
            assert monotonic() - blocked_at[0] < 0.8
            assert not game.capture_closed.is_set()
        finally:
            allow_capture_return.set()
            assert game.capture_closed.wait(0.5)

    game, mouse, _, saved = run_batch(
        [*_guarded_opening(), Step("fresh", advance=0.125), Step()],
        guarded_seconds=15, expected_code=1, before_work=block_capture, blocked_stage=stage,
        after_run=check_return,
    )
    assert game.key_frames == [(4, False), (5, True)]
    assert game.capture_threads == {game.closing_thread}
    assert len(mouse.moves) == 1
    assert not saved
    assert reason in capsys.readouterr().out


@pytest.mark.parametrize("check", ["is_settlement_ready", "is_restart_button_at", "guarded_scene_evidence"])
def test_guarded_visual_gate_is_bounded_before_dispatch(run_batch, monkeypatch, check):
    unblock = Event()
    blocked_at = []

    def stalled(*_args, **_kwargs):
        blocked_at.append(monotonic())
        unblock.wait(2.0)
        return True

    def after_run(game):
        try:
            assert monotonic() - blocked_at[0] < 0.8
            assert not game.capture_closed.is_set()
        finally:
            unblock.set()
            assert game.capture_closed.wait(0.5)

    monkeypatch.setattr(runner_module, check, stalled)
    game, mouse, _, saved = run_batch(
        [*_guarded_opening(), Step("hud_only", advance=0.125), Step()],
        guarded_seconds=15, expected_code=1, after_run=after_run,
    )
    if check == "guarded_scene_evidence":
        assert mouse.events == [(2, False), (2, True)]
        assert game.key_frames == [(4, False), (5, True)]
    else:
        assert not (mouse.moves or mouse.events or game.key_frames)
    assert not saved


@pytest.mark.parametrize("last_screen", ["settle", "unknown"])
def test_guarded_fall_stops_all_input_and_keeps_readable_settlement(run_batch, monkeypatch, tmp_path, last_screen):
    monkeypatch.setattr(
        runner_module, "guarded_scene_evidence",
        lambda _canvas, perc, *_args, **_kwargs: GuardedSceneEvidence(
            full_hud=True, confirmed_fall=not perc.player.detected,
        ),
    )
    game, mouse, _, saved = run_batch(
        [
            *_guarded_opening(), Step("hud_only", advance=0.125),
            Step("fresh", advance=0.125), Step(last_screen, advance=0.125),
        ],
        guarded_seconds=15, expected_code=3 if last_screen == "settle" else 1, real_save=True,
    )
    assert game.index == 7
    assert game.key_frames == [(4, False), (5, True)]
    assert len(mouse.moves) == 1
    assert bool(saved) == (last_screen == "settle")
    assert len(list(tmp_path.glob("runs/*/settlement.png"))) == (1 if last_screen == "settle" else 0)


@pytest.mark.parametrize("outcome", ["settle", "missing_wire", "focus_lost", "slow_frame", "rolling_settle"])
def test_guarded_keeps_only_the_existing_space_hold_through_a_verified_swing(run_batch, monkeypatch, outcome):
    rolling = outcome == "rolling_settle"
    game_in_progress = None
    history_interrupts = []
    if rolling:
        outcome = "settle"

        class HistoryProbe(HistoricalHooks):
            def interrupt(self):
                if game_in_progress is not None:
                    history_interrupts.append(game_in_progress.index)
                super().interrupt()

        monkeypatch.setattr(runner_module, "load_rolling_history",
                            lambda vision: HistoryProbe(vision, SuccessRouteIndex(())))

    def swing_evidence(_canvas, perc, *_args, **_kwargs):
        contact = None
        if perc.player.detected or outcome != "missing_wire":
            contact = GrappleContact(490, 269, not perc.player.detected)
        return GuardedSceneEvidence(full_hud=True, grapple_contact=contact)

    def grapple_decision(game, decision):
        nonlocal game_in_progress
        game_in_progress = game
        hold = game.index <= 5
        return replace(decision, desired_space_down=hold, state="GRAPPLING" if hold else "AIRBORNE")

    def delay_bridge(game, released):
        if game.index == 6:
            game.t += 0.03
            assert released.wait(0.5)

    monkeypatch.setattr(runner_module, "guarded_scene_evidence", swing_evidence)
    game, mouse, _, saved = run_batch(
        [
            *_guarded_opening(), Step("fresh", advance=0.0625),
            Step("hud_only", advance=0.14 if outcome == "slow_frame" else 0.0625),
            Step("fresh", foreground=outcome != "focus_lost", advance=0.0625), Step(advance=0.0625),
        ],
        guarded_seconds=15, expected_code=3 if outcome == "settle" else 1, on_decision=grapple_decision,
        rolling=rolling,
        before_work=delay_bridge if outcome == "slow_frame" else None,
        blocked_stage="inference" if outcome == "slow_frame" else None,
    )
    assert game.key_frames == [(4, False), (6 if outcome in ("missing_wire", "slow_frame") else 7, True)]
    assert len(mouse.moves) == 1
    assert bool(saved) == (outcome == "settle")
    if rolling:
        assert 6 in history_interrupts


def test_guarded_fails_when_key_release_stays_blocked(run_batch, capsys):
    game, mouse, keys, saved = run_batch(
        [*_guarded_opening(), Step(advance=0.125)],
        guarded_seconds=15, expected_code=1, fail_key_up=True,
    )
    assert game.key_frames[0] == (4, False)
    assert all(up for _, up in game.key_frames[1:])
    assert len(game.key_frames) >= 3
    assert len(mouse.moves) == len(saved) == 1
    assert "Windows 未确认释放所有已按下的输入" in capsys.readouterr().out


@pytest.mark.parametrize(("fault", "idx"), [
    (None, 13), ("focus", 6), ("unknown", 6), ("timeout", 11),
])
def test_guarded_only_resumes_same_run_after_rush_transition(run_batch, fault, idx):
    transition = Step("rush_flash", advance=0.125)
    rush = Step("rush_a", advance=0.125)
    gameplay = Step("fresh", advance=0.125)
    if fault == "focus":
        following = [replace(rush, foreground=False), rush]
    elif fault == "unknown":
        following = [Step("unknown", advance=0.125), rush]
    elif fault == "timeout":
        following = [gameplay] * 6
    else:
        following = [rush] * 3 + [replace(transition, screen="rush_exit_flash")] + [gameplay] * 3 + [Step(advance=0.125)]
    game, mouse, _, saved = run_batch(
        [*_guarded_opening(), transition, *following],
        guarded_seconds=15, expected_code=1 if fault else 3,
    )
    assert game.index == idx
    assert game.key_frames[:2] == [(4, False), (5, True)]
    assert all(up or index in (4, 8, 12) for index, up in game.key_frames)
    assert len(mouse.moves) == 1
    assert bool(saved) == (fault is None)


def test_guarded_rejects_native_flash_with_only_a_pause_color_block(run_batch):
    game, mouse, _, saved = run_batch(
        [
            *_guarded_opening(), Step("partial_hud_flash", advance=0.125),
            *([Step("rush_a", advance=0.125)] * 3), Step(),
        ],
        guarded_seconds=15, expected_code=1,
    )
    raw = VisionDetector(AppConfig().vision).analyze(game.frames["partial_hud_flash"])
    assert raw.state == GameState.PLAYING and raw.is_rush_transition
    assert game.index == 5
    assert game.key_frames == [(4, False), (5, True)]
    assert len(mouse.moves) == 1
    assert not saved


@pytest.mark.parametrize(("ocr_mode", "expected_code"), [
    ("consistent", 0), ("missing", 3), ("conflicting", 3), ("error", 3),
])
def test_guarded_score_evidence(run_batch, tmp_path, ocr_mode, expected_code):
    def recognize(_png):
        assert len(list(tmp_path.glob("runs/*/settlement.png"))) == 1
        if ocr_mode == "error":
            raise RuntimeError("fake OCR failure")
        if ocr_mode == "missing":
            return []
        if ocr_mode == "conflicting":
            return ["DIST 100", "DIST 102", "COIN 101", "SCORE 12105"]
        return ["DIST 100", "COIN 101", "SCORE 12105"]

    run_batch(
        [*_guarded_opening(), *([Step("fresh", advance=0.125)] * 85), Step(advance=0.125)],
        guarded_seconds=15, expected_code=expected_code, real_save=True,
        ocr_backend=SimpleNamespace(recognize_png=recognize),
    )
    (evidence,) = tmp_path.glob("runs/*/settlement.png")
    report = json.loads(evidence.with_name("meta.json").read_text(encoding="utf-8"))
    assert report["completion"]["status"] == "observed"
    assert report["run_stats"]["guarded_score_status"] == ("trusted" if expected_code == 0 else "review")
    assert not (tmp_path / "runs.csv").exists()
    assert flight_log.summarize_runs(tmp_path)["scores_count"] == (1 if expected_code == 0 else 0)


def test_guarded_saves_partial_settlement_without_counting_score(run_batch, tmp_path):
    run_batch(
        [*_guarded_opening(), Step("unready", advance=0.125), Step(foreground=False, advance=0.125)],
        guarded_seconds=15, expected_code=1, real_save=True,
    )
    (evidence,) = tmp_path.glob("runs/*/settlement.png")
    report = json.loads(evidence.with_name("meta.json").read_text(encoding="utf-8"))
    assert "guarded_settlement_interrupted" in report["completion"]["review_reasons"]
    assert flight_log.summarize_runs(tmp_path)["scores_count"] == 0


@pytest.mark.parametrize("wait_s", [15, 300])
def test_guarded_single_run_has_finite_preparation(run_batch, wait_s):
    game, mouse, keys, saved = run_batch(
        [Step(foreground=False), Step(advance=wait_s - 0.125, interactive=False), Step(advance=0.125)],
        guarded_seconds=wait_s, expected_code=1,
    )
    assert game.index == 2
    assert not (game.captured or mouse.events or keys.events or saved)


def test_guarded_single_run_times_out_after_one_click(run_batch, capsys):
    steps = [Step(advance=0.125)] * 3 + [Step(advance=0.25)] * 32
    game, mouse, keys, saved = run_batch(steps, guarded_seconds=15, expected_code=1)
    assert game.index == len(steps) - 1
    assert mouse.events == [(2, False), (2, True)]
    assert not (keys.events or saved)
    assert "未在 8 秒内确认本次开局" in capsys.readouterr().out


def test_guarded_single_run_releases_key_at_round_deadline(run_batch, capsys):
    game, mouse, keys, saved = run_batch(
        [*_guarded_opening(), Step("fresh", advance=300.0), Step()],
        guarded_seconds=15, expected_code=1,
    )
    assert game.index == 5
    assert mouse.events == [(2, False), (2, True)]
    assert game.key_frames == [(4, False), (5, True)]
    assert not saved
    assert "已达到本局 5 分钟上限" in capsys.readouterr().out


@pytest.mark.parametrize("max_runs", [0, -1, 21, 2.0, True])
def test_auto_start_rejects_invalid_round_limit(max_runs):
    with pytest.raises(ValueError, match="an integer from 1 to 20"):
        AutoStartBatch(max_runs, 0.0)


@pytest.mark.parametrize("max_runs", [10, 20])
def test_auto_start_stops_at_configured_limit_without_extra_click(run_batch, capsys, max_runs):
    round_steps = [Step(), Step(), Step("countdown"), Step("playing"), Step()]
    # Leave enough ready frames for another click if the runner fails to stop.
    steps = round_steps * max_runs + [Step(), Step(), Step()]
    game, mouse, keys, saved = run_batch(steps, max_runs=max_runs, save_logs=True)

    assert mouse.moves == [(offset + 1, 715, 633) for offset in range(0, len(round_steps) * max_runs, len(round_steps))]
    assert len(mouse.events) == 2 * max_runs
    assert keys.events == [(0x39, False), (0x39, True)] * max_runs
    assert [stats["start_observed"] for stats in saved] == [True] * max_runs
    assert game.captured[-1] == len(round_steps) * max_runs - 1
    assert f"已达到预设局数（已完成 {max_runs}/{max_runs} 局）" in capsys.readouterr().out


def test_auto_start_stops_on_focus_loss_between_rounds_in_long_batch(run_batch, capsys):
    _, mouse, _, saved = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"), Step(),
        Step(), Step(), Step("countdown"), Step("playing"), Step(),
        Step(foreground=False), Step(), Step(), Step(),
    ], max_runs=20, save_logs=True)

    assert mouse.moves == [(1, 715, 633), (6, 715, 633)]
    assert len(saved) == 2
    assert "局间观察中断，停止后续开局（已完成 2/20 局）" in capsys.readouterr().out


@pytest.mark.parametrize("screen", ["settle", "playing"])
def test_unconfirmed_click_does_not_retry_or_take_over_playing(run_batch, capsys, screen):
    _, mouse, keys, saved = run_batch([
        Step(), Step(), Step(screen), Step(screen, advance=89.75),
    ], max_runs=2)

    assert mouse.moves == [(1, 715, 633)]
    assert not keys.events and not saved
    assert "已完成 0/2 局" in capsys.readouterr().out


@pytest.mark.parametrize("foreground,hwnd", [(False, 0x100), (True, 0x200)])
def test_wait_times_out_without_clicking_background_or_replacement_window(run_batch, foreground, hwnd, capsys):
    game, mouse, keys, _ = run_batch([
        Step(foreground=foreground, hwnd=hwnd),
        Step(foreground=foreground, hwnd=hwnd, advance=90.0),
    ])
    assert not game.captured and not mouse.moves and not keys.events
    assert "90 秒" in capsys.readouterr().out


def test_continued_pause_is_never_cleared_by_automation(run_batch):
    game, mouse, keys, _ = run_batch([Step(), Step(keys=(_F8,)), Step(), Step(advance=89.5)])
    assert game.captured == [0]
    assert not game.hk.is_active and not mouse.moves and not keys.events


@pytest.mark.parametrize("interruption", [
    Step("playing", keys=(_F8,)), Step("playing", foreground=False), Step("paused"),
])
def test_interrupted_game_resumes_only_current_round(run_batch, interruption, capsys):
    resume_keys = (_F8,) if interruption.keys else ()
    game, mouse, keys, saved = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"), interruption,
        Step("playing", keys=resume_keys), Step(), Step(),
    ], max_runs=2, save_logs=True)

    assert (4 in game.captured) == (interruption.screen == "paused")
    assert mouse.moves == [(1, 715, 633)]
    assert keys.events == [(0x39, up) for up in (False, True, False, True)]
    assert len(saved) == 1 and saved[0]["start_observed"] is False
    assert "已完成 1/2 局" in capsys.readouterr().out


@pytest.mark.parametrize(("interruption", "reason"), [
    (Step("playing", advance=0.6, keys=(_F8,)), "paused"),
    (Step("playing", advance=0.6, foreground=False), "focus_lost"),
    (Step("missing", advance=0.6), "capture_failed"),
    (Step("paused", advance=0.6), "paused"),
])
def test_interrupted_batch_breaks_timing_and_rush_evidence(run_batch, interruption, reason):
    _, _, _, saved = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"),
        Step("fresh", advance=0.016), Step("rush_a", advance=0.016), Step("rush_b", advance=0.016),
        interruption,
        Step("rush_a", advance=0.6, keys=(_F8,) if interruption.keys else ()),
        Step("rush_b", advance=0.016),
        Step("playing", advance=0.016), Step("fresh", advance=0.016), Step(), Step(),
    ], save_logs=True)

    assert len(saved) == 1
    stats = saved[0]
    assert stats["frame_timing"]["slow_frame_count"] == 0
    assert stats["frame_timing"]["frame_interval_ms"]["count"] == 6
    rush = stats["pickup_evidence"]["rush"]
    assert rush["observed_entry_count"] == 1
    first, resumed = rush["rounds"]
    assert first["end_s"] is None and first["interrupted_by"] == reason
    assert resumed["start_s"] is None and resumed["end_s"] is not None
    assert first["delta"] is None and resumed["delta"] is None


def test_lost_countdown_is_not_reused_on_return_to_playing(run_batch):
    _, mouse, keys, _ = run_batch([
        Step(), Step(), Step("countdown"), Step("playing", foreground=False),
        Step("playing"), Step(), Step(advance=89.0),
    ], max_runs=2)
    assert mouse.moves == [(1, 715, 633)]
    assert not keys.events


def test_fast_pause_and_resume_requires_fresh_settlement_confirmation(run_batch):
    _, mouse, _, _ = run_batch([
        Step(), Step(keys=(_F8, _F8)), Step(), Step(keys=(_F9,)),
    ])
    assert mouse.moves == [(2, 715, 633)]


def test_f9_releases_held_space_and_prevents_a_second_click(run_batch):
    _, mouse, keys, _ = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"), Step(keys=(_F9,)),
    ], max_runs=2)
    assert mouse.events == [(1, False), (1, True)]
    assert keys.events == [(0x39, False), (0x39, True)]


def test_failed_click_ends_batch_without_retry(run_batch, capsys):
    _, mouse, keys, _ = run_batch([Step(), Step(), Step()], click_ok=False)
    assert mouse.events == [(1, False)]
    assert not keys.events
    assert "重新开始点击失败" in capsys.readouterr().out


@pytest.mark.parametrize("start_t", [4 * 3600 - 1, 12 * 3600], ids=["crosses_04_00", "daytime"])
def test_auto_start_completes_two_rounds_at_any_time(run_batch, capsys, start_t):
    # Scripted seconds since midnight: the first round spans 04:00 in the first case.
    _, mouse, keys, saved = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"), Step("playing"),
        Step(), Step(), Step(), Step("countdown"), Step("playing"), Step(), Step(),
    ], max_runs=2, start_t=start_t, save_logs=True)

    assert mouse.moves == [(1, 715, 633), (7, 715, 633)]
    assert keys.events == [(0x39, False), (0x39, True)] * 2
    assert [stats["start_observed"] for stats in saved] == [True, True]
    assert "已达到预设局数（已完成 2/2 局）" in capsys.readouterr().out


def test_releases_held_space_at_round_limit(run_batch, capsys):
    _, mouse, keys, _ = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"),
        Step("playing", advance=299.5),
    ])
    assert mouse.moves == [(1, 715, 633)]
    assert keys.events == [(0x39, False), (0x39, True)]
    assert "本局从点击起已达 5 分钟上限" in capsys.readouterr().out


@pytest.mark.parametrize("invalidated_by", ["round_limit", "pause_resume", "emergency_stop"])
@pytest.mark.parametrize("already_held", [False, True])
def test_auto_start_rechecks_after_policy(run_batch, capsys, invalidated_by, already_held):
    def on_decision(game, decision):
        if game.index == 3:
            return replace(decision, desired_space_down=already_held)
        if game.index == 4:
            if invalidated_by == "pause_resume":
                game.send_hotkeys(_F8, _F8)
            elif invalidated_by == "emergency_stop":
                game.send_hotkeys(_F9)
            else:
                game.t = 301.0
            return replace(decision, desired_space_down=True)
        return decision

    game, _, _, _ = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"), Step("playing"), Step(keys=(_F9,)),
    ], on_decision=on_decision)

    assert game.key_frames == ([(3, False), (4, True)] if already_held else [])
    if invalidated_by == "round_limit":
        assert "5 分钟上限" in capsys.readouterr().out


@pytest.mark.parametrize("automatic", [True, False])
@pytest.mark.parametrize(("between", "delay", "observed"), [
    ([], 0.25, True),
    ([Step("flash", advance=0.125)], 0.125, True),
    ([], 1.0, False),
    ([Step("unknown", advance=0.0625)], 0.0625, False),
    ([Step("game_over", advance=0.0625)], 0.0625, False),
])
def test_countdown_requires_continuous_opening(run_batch, automatic, between, delay, observed):
    opening = [Step(), Step()] if automatic else []
    _, _, keys, saved = run_batch([
        *opening, Step("countdown"), *between, Step("playing", advance=delay),
        Step("playing", advance=0.0625), Step("playing", advance=0.0625),
        Step(), Step(keys=(_F9,)),
    ], automatic=automatic, save_logs=True)

    if automatic and not observed:
        assert not keys.events and not saved
    else:
        assert len(saved) == 1
        assert (saved[0]["start_observed"] is True) == observed


def test_first_space_failure_keeps_confirmed_round_for_settlement(run_batch, capsys):
    game, mouse, _, saved = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"), Step(), Step(),
    ], max_runs=2, save_logs=True, fail_key_down_at=3)

    assert game.key_frames == [(3, False)]
    assert mouse.moves == [(1, 715, 633)]
    assert len(saved) == 1
    stats = saved[0]
    assert stats["frames"] == 1
    assert stats["start_observed"] is False
    assert stats["jumps"] == stats["grapples"] == 0
    assert stats["frame_timing"]["decision_to_input_ms"] is None
    output = capsys.readouterr().out
    assert "本局观察曾中断" in output
    assert "已完成 1/2 局" in output



def test_f9_during_settlement_keeps_already_counted_round(run_batch):
    def stop_at_settlement(game, decision):
        if game.index == 4:
            game.send_hotkeys(_F9)
        return decision

    game, _, _, saved = run_batch([
        Step(), Step(), Step("countdown"), Step("playing"), Step(), Step(),
    ], save_logs=True, on_decision=stop_at_settlement)

    assert game.key_frames == [(3, False), (4, True)]
    assert len(saved) == 1 and saved[0]["frames"] == 1



def test_pause_dialog_releases_space_without_clicking_or_finishing_a_round(run_batch, capsys):
    assert VisionDetector().analyze(_pause_frame()).state == GameState.PAUSED
    _, mouse, keys, saved = run_batch([
        Step("paused"), Step("paused"), Step(), Step(), Step("countdown"), Step("playing"),
        Step("paused"), Step("paused"), Step("paused", keys=(_F9,)),
    ], max_runs=2, save_logs=True)
    assert mouse.moves == [(3, 715, 633)]
    assert keys.events == [(0x39, False), (0x39, True)]
    assert not saved
    assert "本局结算" not in capsys.readouterr().out


@pytest.mark.parametrize("save_logs", [True, False])
def test_manual_run_does_not_finish_or_restart_on_game_pause(run_batch, capsys, save_logs):
    _, mouse, keys, saved = run_batch([
        Step("playing"), Step("unready"), Step("loading"), Step("paused"), Step("paused", advance=3.0),
        Step("paused", keys=(_F9,)),
    ], automatic=False, save_logs=save_logs)
    assert keys.events == [(0x39, False), (0x39, True)]
    assert not mouse.moves and not saved
    assert "本局结算" not in capsys.readouterr().out


@pytest.mark.parametrize("automatic", [True, False])
def test_midgame_countdown_noise_preserves_existing_round(run_batch, automatic):
    opening = [Step(), Step()] if automatic else []
    _, _, _, saved = run_batch([
        *opening, Step("countdown"), Step("playing"), Step("playing"),
        Step("countdown"), Step("playing"), Step(), Step(keys=(_F9,)),
    ], automatic=automatic, save_logs=True)
    assert len(saved) == 1
    assert saved[0]["start_observed"] is True
    assert saved[0]["frames"] == 3
    assert saved[0]["duration_s"] == pytest.approx(0.75)


def test_observed_pause_and_sustained_countdown_can_start_a_new_manual_round(run_batch):
    _, _, _, saved = run_batch([
        Step("playing"), Step("paused"), Step("countdown"), Step("countdown"),
        Step("fresh"), Step(), Step(keys=(_F9,)),
    ], automatic=False, save_logs=True)
    assert len(saved) == 1
    assert saved[0]["start_observed"] is True
    assert saved[0]["frames"] == 1


def test_countdown_followed_by_low_hp_does_not_prove_manual_start(run_batch):
    _, _, _, saved = run_batch([
        Step("countdown"), Step("low_hp"), Step(), Step(keys=(_F9,)),
    ], automatic=False, save_logs=True)
    assert len(saved) == 1 and saved[0]["start_observed"] is False


def test_low_hp_scene_with_countdown_colors_is_not_countdown():
    frame = _blank_frame()
    _draw_hud(frame, hp_frac=0.436)
    cv2.rectangle(frame, (510, 240), (770, 420), (20, 200, 240), -1)
    cv2.rectangle(frame, (535, 265), (745, 395), (170, 95, 20), -1)
    assert VisionDetector().analyze(frame).state != GameState.COUNTDOWN


@pytest.mark.parametrize("interrupted", [True, False])
def test_auto_start_without_countdown_needs_continuous_fresh_play(run_batch, interrupted):
    _, mouse, keys, saved = run_batch([
        Step(), Step(), Step("fresh", advance=0.125),
        Step("fresh", advance=0.125, foreground=not interrupted),
        Step("fresh", advance=0.125), Step("fresh", advance=0.125), Step("fresh", advance=0.125),
        Step(), Step(keys=(_F9,)),
    ], save_logs=True)
    assert mouse.moves == [(1, 715, 633)]
    if interrupted:
        assert not keys.events and not saved
    else:
        assert keys.events == [(0x39, False), (0x39, True)]
        assert len(saved) == 1 and saved[0]["start_observed"] is True


@pytest.mark.parametrize("configured, limit, enabled, expected", [
    (0, None, True, (True, 1)), (9, None, True, (True, 1)), (0, 2, True, (True, 2)),
    (0, None, False, (False, 0)), (0, 0, True, None), (0, 3, True, None), (0, -1, True, None),
])
def test_cli_auto_start_wires_explicit_bounded_mode(monkeypatch, configured, limit, enabled, expected):
    cfg = AppConfig()
    cfg.bot = replace(cfg.bot, max_runs=configured)
    target = _win()
    calls = []
    monkeypatch.setattr(cli, "load_config", lambda _path: cfg)
    monkeypatch.setattr(cli, "Win32WindowBackend", object)
    monkeypatch.setattr(cli, "find_game_window", lambda *_args: target)
    monkeypatch.setattr(cli, "check_elevation", lambda win, _: (calls.append(win) is None, None))
    monkeypatch.setattr(cli, "SendInputKeyBackend", FakeKeyBackend)
    monkeypatch.setattr(cli, "SendInputMouseBackend", object)
    monkeypatch.setattr(cli, "Capture", object)
    monkeypatch.setattr(HotkeyListener, "start", lambda _hk: None)

    def make_runner(**kw):
        assert kw["hotkeys"].is_active is enabled
        assert kw["auto_start_target"] == (target if enabled else None)
        assert (kw["bot_cfg"].auto_restart, kw["bot_cfg"].max_runs) == expected
        return SimpleNamespace(run=lambda: 0)

    monkeypatch.setattr(cli, "BotRunner", make_runner)
    args = ["run", *(["--auto-start"] if enabled else [])]
    if limit is not None:
        args += ["--max-runs", str(limit)]
    assert cli.main(args) == (0 if expected is not None else 2)
    assert calls == ([target] if expected is not None else [])
