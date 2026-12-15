"""Read-only window checks and live session requests for the Windows console."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from coinrush.bot.auto_start import AUTO_START_ROUNDS
from coinrush.bot.config import LampPlanningMode, RushPlanningMode, lamp_planning_mode, rush_planning_mode
from coinrush.bot.flight_log import summarize_runs
from coinrush.cli import run_live
from coinrush.config import AppConfig
from coinrush.hotkeys import HotkeyListener
from coinrush.window import (
    Win32WindowBackend,
    WindowBackend,
    WindowInfo,
    check_elevation,
    find_game_window,
)


MANUAL_ROUNDS = range(1, 3)


@dataclass(frozen=True)
class WindowStatus:
    target: WindowInfo | None
    foreground: bool = False
    permission_ready: bool = False
    error: str | None = None


@dataclass(frozen=True)
class RunRequest:
    auto_start: bool
    rounds: int
    save: bool
    expected_window: WindowInfo | None = None
    lamp_planning: LampPlanningMode | None = None
    rush_planning: RushPlanningMode | None = None


class GuiServices:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def history(self, *, recheck_ocr: bool, cancelled: Callable[[], bool]) -> dict:
        return summarize_runs(
            Path(self.cfg.recording.dir), recheck_ocr=recheck_ocr, include_lamp_counts=True, cancelled=cancelled,
        )

    def inspect(self) -> WindowStatus:
        return self._inspect(Win32WindowBackend())

    def _inspect(self, backend: WindowBackend) -> WindowStatus:
        target = find_game_window(self.cfg.window, backend)
        if target is None:
            return WindowStatus(None, error="未找到可用的游戏窗口。请打开 NIKKE 并取消最小化。")
        foreground = backend.foreground_hwnd() == target.hwnd
        permission_ready, error = check_elevation(target, backend, require_known=True)
        if (self.cfg.capture.out_w, self.cfg.capture.out_h) != (1280, 720):
            error = "识别配置须使用 1280 × 720。请检查配置文件的 capture.out_w 与 capture.out_h。"
        return WindowStatus(target, foreground, permission_ready, error)

    def create_controls(self, request: RunRequest) -> HotkeyListener:
        return HotkeyListener(
            toggle_key=self.cfg.hotkeys.toggle,
            stop_key=self.cfg.hotkeys.stop,
            initially_active=request.auto_start,
        )

    def run(self, request: RunRequest, controls: HotkeyListener, report: Callable[[str], None]) -> None:
        if controls.stop_event.is_set():
            return
        allowed_rounds = AUTO_START_ROUNDS if request.auto_start else MANUAL_ROUNDS
        if type(request.rounds) is not int or request.rounds not in allowed_rounds:
            limit = f"1～{AUTO_START_ROUNDS[-1]}" if request.auto_start else "1 或 2"
            raise ValueError(f"局数仅支持 {limit}。")
        backend = Win32WindowBackend()
        window = self._inspect(backend)
        if window.target is None or window.error:
            raise RuntimeError(window.error or "游戏窗口不可用。")
        expected = request.expected_window
        if expected is not None and (window.target.hwnd, window.target.pid) != (expected.hwnd, expected.pid):
            raise RuntimeError("游戏窗口已变化，请重新点击开始。")
        if controls.stop_event.is_set():
            return

        bot = replace(
            self.cfg.bot,
            auto_restart=request.auto_start,
            max_runs=request.rounds,
            save_run_logs=request.save,
            save_death_clip=request.save and self.cfg.bot.save_death_clip,
            save_event_clips=request.save and self.cfg.bot.save_event_clips,
            lamp_planning=(
                self.cfg.bot.lamp_planning if request.lamp_planning is None else lamp_planning_mode(request.lamp_planning)
            ),
            rush_planning=(
                self.cfg.bot.rush_planning if request.rush_planning is None else rush_planning_mode(request.rush_planning)
            ),
        )
        result = run_live(
            self.cfg, bot, backend, window.target, controls,
            auto_start=request.auto_start,
            manual_limit=None if request.auto_start else request.rounds,
            pin_window=True,
            report=report,
        )
        if result != 0:
            raise RuntimeError(f"跑局结束，退出码 {result}。")
