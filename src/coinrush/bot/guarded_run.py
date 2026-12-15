"""Fail-closed lifecycle for one explicitly armed live round."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from coinrush.bot.auto_start import COUNTDOWN_MAX_GAP_S, update_countdown_evidence
from coinrush.config import AppConfig
from coinrush.input import MouseBackend
from coinrush.vision.types import FramePerception, GameState
from coinrush.window import GuardedTargetError, Rect, WindowInfo

PREPARE_SECONDS = range(15, 301)


def guarded_config_sha256(cfg: AppConfig) -> str:
    data = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def guarded_build_sha256() -> str:
    """Fingerprint the startup entry, package source, and optional local layout input."""
    repo = Path(__file__).resolve().parents[3]
    package = repo / "src" / "coinrush"
    paths = [repo / "run.py", repo / "pyproject.toml", *package.rglob("*.py")]
    library = repo / "build" / "lamp-layouts.json"
    if library.is_file():
        paths.append(library)
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(repo).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def verify_guarded_build(cfg: AppConfig, build_sha256: str, config_sha256: str) -> None:
    """Compare the local code and effective configuration with explicitly supplied pins."""
    if guarded_config_sha256(cfg) != config_sha256.lower():
        raise ValueError("当前配置摘要与已核验值不同")
    try:
        current = guarded_build_sha256()
    except OSError as exc:
        raise ValueError("无法读取单局保护入口的本地版本文件") from exc
    if current != build_sha256.lower():
        raise ValueError("当前源码、入口或布局库与已核验版本不同")


class GuardedSingleRun:
    max_runs = 1
    ROUND_S = 300.0
    OPENING_S = 8.0
    SETTLEMENT_S = 2.5
    MAX_FRAME_GAP_S = COUNTDOWN_MAX_GAP_S

    def __init__(
        self, wait_s: int, t: float, inspect_window: Callable[[], WindowInfo | None],
        *, verify_before_click: Callable[[], None] | None = None,
    ) -> None:
        if type(wait_s) is not int or wait_s not in PREPARE_SECONDS:
            raise ValueError("单局预备时限须为 15～300 秒的整数")
        self._inspect_window = inspect_window
        self._verify_before_click = verify_before_click
        self._prepare_until = t + wait_s
        self._clicked_at: float | None = None
        self._terminal_since: float | None = None
        self._countdown_t: float | None = None
        self._saw_countdown = False
        self._last_frame_t: float | None = None
        self._input_t: float | None = None
        self._ready_since: float | None = None
        self._ready_frames = 0
        self._ready_rect: Rect | None = None
        self._armed_rect: Rect | None = None
        self._finished: str | None = None
        self.playing = False
        self.completed_runs = 0

    @property
    def armed(self) -> bool:
        return self._armed_rect is not None

    def abort(self, reason: str) -> None:
        if self._finished is None:
            self._finished = reason
        self._input_t = None

    def stop_reason(self, t: float) -> str | None:
        if self._finished is not None:
            return self._finished
        if self._clicked_at is None:
            if t >= self._prepare_until:
                self.abort("等待就绪超时")
        elif t - self._clicked_at >= self.ROUND_S:
            self.abort("已达到本局 5 分钟上限")
        elif not self.playing and t - self._clicked_at >= self.OPENING_S:
            self.abort("未在 8 秒内确认本次开局")
        elif self._terminal_since is not None and t - self._terminal_since >= self.SETTLEMENT_S:
            self.abort("等待可读结算页超时")
        if (
            self.armed and self._last_frame_t is not None
            and t - self._last_frame_t > self.MAX_FRAME_GAP_S
        ):
            self.abort("连续画面采样中断")
        return self._finished

    def interrupt(self, _t: float, reason: str = "画面观察中断") -> None:
        if self.armed:
            self.abort(reason)
        self._ready_since = None
        self._ready_frames = 0
        self._ready_rect = None

    def window(self, t: float, expected_rect: Rect | None = None) -> WindowInfo | None:
        if self.stop_reason(t) is not None:
            return None
        try:
            window = self._inspect_window()
        except GuardedTargetError as exc:
            self.abort(str(exc))
            return None
        if window is None:
            self.interrupt(t, "游戏失焦、不可交互或屏幕已锁定")
        elif (
            (self._armed_rect is None or window.client_rect_screen == self._armed_rect)
            and (expected_rect is None or window.client_rect_screen == expected_rect)
        ):
            return window
        else:
            self.interrupt(t, "游戏窗口位置或尺寸发生变化")
        return None

    def can_send_input(self, t: float) -> bool:
        return (
            self._input_t is not None
            and t - self._input_t <= self.MAX_FRAME_GAP_S
            and self.window(t) is not None
        )

    def can_click(self, t: float, ready: bool, delay_s: float, rect: Rect) -> bool:
        if self._clicked_at is not None or self.stop_reason(t) is not None:
            return False
        if not ready:
            self.interrupt(t, "就绪结算页已消失")
            return False
        if rect != self._ready_rect or self._ready_since is None:
            self._ready_rect = rect
            self._ready_since = t
            self._ready_frames = 0
        self._ready_frames += 1
        if self._ready_frames < 3:
            return False
        self._armed_rect = rect
        if t - self._ready_since < max(0.2, delay_s):
            return False
        if self._verify_before_click is not None:
            try:
                self._verify_before_click()
            except ValueError as exc:
                self.abort(str(exc))
                return False
        self._input_t = t
        return True


    def record_click(self, t: float, sent: bool) -> None:
        self._clicked_at = t
        self._input_t = None
        if not sent:
            self.abort("重新开始点击失败")

    def observe(self, t: float, perc: FramePerception, ready: bool) -> bool:
        self._input_t = None
        if self.stop_reason(t) is not None:
            return False
        if self._last_frame_t is not None and t - self._last_frame_t > self.MAX_FRAME_GAP_S:
            self.interrupt(t)
        self._last_frame_t = t
        if self._clicked_at is None:
            return False

        state = perc.state
        visible_play = state == GameState.PLAYING and perc.player.detected and not perc.is_transition
        if not self.playing:
            if state == GameState.COUNTDOWN:
                self._saw_countdown = True
            self._countdown_t = update_countdown_evidence(self._countdown_t, t, perc)
            if visible_play and self._countdown_t is not None and (perc.hp_ratio or 0.0) >= 0.80:
                self.playing = True
            elif (
                state == GameState.COUNTDOWN
                or (perc.is_transition and self._countdown_t is not None)
                or (not self._saw_countdown and (ready or state == GameState.LOADING))
            ):
                return False
            else:
                self.abort("点击后画面异常或缺少连续开局证据")
                return False

        if not perc.is_transition and state in (GameState.GAME_OVER_PENDING, GameState.SETTLEMENT):
            if self._terminal_since is None:
                self._terminal_since = t
            if ready:
                self.completed_runs = 1
                self.abort("本局已结算")
            return True
        if not visible_play or self._terminal_since is not None:
            self.abort("检测到异常画面或本局已离开连续游戏状态")
            return False
        self._input_t = t
        return True


class GuardedRestartMouse:
    """Recheck the guarded target and actual cursor immediately before button-down."""

    def __init__(
        self,
        mouse: MouseBackend,
        can_send_input: Callable[[], bool],
        owns_point: Callable[[int, int], bool],
        cursor_at_point: Callable[[int, int], bool],
        abort: Callable[[str], None],
    ) -> None:
        self._mouse = mouse
        self._can_send_input = can_send_input
        self._owns_point = owns_point
        self._cursor_at_point = cursor_at_point
        self._abort = abort
        self._point: tuple[int, int] | None = None

    def move(self, x: int, y: int) -> bool:
        self._point = None
        if self._owns_point(x, y) and self._mouse.move(x, y):
            self._point = (x, y)
            return True
        return False

    def left_button(self, up: bool) -> bool:
        if up:
            released = self._mouse.left_button(up=True)
            if not released:
                self._abort("鼠标按键释放失败")
            return released
        return (
            self._point is not None and self._cursor_at_point(*self._point) and self._can_send_input()
            and self._mouse.left_button(up=False)
        )
