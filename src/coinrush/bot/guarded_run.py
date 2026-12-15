"""Fail-closed lifecycle for one explicitly armed live round."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from queue import Full, Queue
from threading import Event, Lock, Thread
import time
from typing import TypeVar

from coinrush.bot.auto_start import COUNTDOWN_MAX_GAP_S, update_countdown_evidence
from coinrush.bot.guarded_grapple import GrappleContact
from coinrush.bot.guarded_vision import GuardedSceneEvidence
from coinrush.config import AppConfig
from coinrush.input import MouseBackend
from coinrush.vision.types import FramePerception, GameState
from coinrush.window import GuardedTargetError, Rect, WindowInfo

PREPARE_SECONDS = range(15, 301)
_Result = TypeVar("_Result")


def guarded_config_sha256(cfg: AppConfig) -> str:
    data = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def guarded_build_sha256() -> str:
    """Fingerprint the startup entry, package source and optional strategy inputs."""
    repo = Path(__file__).resolve().parents[3]
    package = repo / "src" / "coinrush"
    paths = [repo / "run.py", repo / "pyproject.toml", *package.rglob("*.py")]
    for name in ("lamp-layouts.json", "success-routes.json"):
        library = repo / "build" / name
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
        raise ValueError("当前源码、入口或策略数据与已核验版本不同")


class GuardedSingleRun:
    max_runs = 1
    ROUND_S = 300.0
    OPENING_S = 8.0
    SETTLEMENT_S = 2.5
    RUSH_TRANSITION_S = 0.75
    RUSH_FLASH_TRANSITION_S = 1.20
    MAX_FRAME_GAP_S = COUNTDOWN_MAX_GAP_S
    GRAPPLE_BRIDGE_S = 0.15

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
        self._finish_lock = Lock()
        self._rush_phase = False
        self._rush_transition_at: float | None = None
        self._rush_recovery_phase: bool | None = None
        self._rush_recovery_frames = 0
        self._last_rush_exit_t: float | None = None
        self._last_verified_flash_t: float | None = None
        self._verifying_rush_exit = False
        self._last_visible_play: tuple[float, FramePerception] | None = None
        self._earlier_visible_play: tuple[float, FramePerception] | None = None
        self._grapple_trusted_at: float | None = None
        self._last_grapple_contact: tuple[float, GrappleContact] | None = None
        self.keep_grapple = False
        self.has_fallen = False
        self.monitor_join_failed = False
        self.playing = False
        self.completed_runs = 0

    @property
    def armed(self) -> bool:
        return self._armed_rect is not None

    @property
    def armed_rect(self) -> Rect | None:
        return self._armed_rect

    @property
    def in_rush_transition(self) -> bool:
        return self._rush_transition_at is not None

    def recent_visible_play(self, t: float) -> FramePerception | None:
        last = self._last_visible_play
        if last is not None and t - last[0] <= self.MAX_FRAME_GAP_S:
            return last[1]
        return None

    def earlier_visible_play(self, t: float) -> FramePerception | None:
        earlier = self._earlier_visible_play
        if earlier is not None and t - earlier[0] <= self.MAX_FRAME_GAP_S:
            return earlier[1]
        return None

    def recent_grapple_contact(self, t: float) -> GrappleContact | None:
        with self._finish_lock:
            trusted_at = self._grapple_trusted_at
            last = self._last_grapple_contact
        if (
            trusted_at is not None and t - trusted_at < self.GRAPPLE_BRIDGE_S
            and last is not None and t - last[0] < self.GRAPPLE_BRIDGE_S
        ):
            return last[1]
        return None

    def recent_grapple_input(self, t: float) -> bool:
        trusted_at = self._grapple_trusted_at
        return trusted_at is not None and t - trusted_at < self.GRAPPLE_BRIDGE_S

    def record_space_dispatch(self, t: float, *, grappling: bool, down: bool, pressed: bool) -> None:
        with self._finish_lock:
            if pressed or not down or not grappling:
                self._clear_grapple()
            if pressed and down and grappling and self._finished is None:
                last = self._last_visible_play
                if last is not None and last[1].is_rush:
                    return
                if last is not None and t - last[0] < self.GRAPPLE_BRIDGE_S:
                    self._grapple_trusted_at = last[0]
                else:
                    self._finish("发出抓钩后画面凭据已失效")

    def _clear_grapple(self) -> None:
        self._grapple_trusted_at = None
        self._last_grapple_contact = None
        self.keep_grapple = False

    def _finish(self, reason: str) -> None:
        if self._finished is None:
            self._finished = reason
        self._input_t = None
        self._clear_grapple()

    def _expire_grapple(self, t: float) -> bool:
        trusted_at = self._grapple_trusted_at
        if trusted_at is not None and t - trusted_at >= self.GRAPPLE_BRIDGE_S:
            self._finish("挂钩画面凭据已超时")
            return True
        return False

    def confirm_grapple_hold(self, t: float, *, space_down: bool) -> bool:
        if self.stop_reason(t) is None and self.keep_grapple and space_down:
            return True
        self.abort("无法维持已核验的挂钩")
        return False

    def can_verify_rush_exit(self, t: float) -> bool:
        last = self._last_rush_exit_t
        return self._rush_phase or (last is not None and t - last <= self.MAX_FRAME_GAP_S) or (
            self.in_rush_transition and self._verifying_rush_exit
        )

    def needs_rush_confirmation(self, perc: FramePerception) -> bool:
        return self.in_rush_transition or perc.is_rush != self._rush_phase or perc.is_rush_transition

    def abort(self, reason: str) -> None:
        with self._finish_lock:
            self._finish(reason)

    def stop_reason(self, t: float) -> str | None:
        with self._finish_lock:
            if self._finished is not None:
                return self._finished
            if self._expire_grapple(t):
                return self._finished
        clicked_at = self._clicked_at
        terminal_since = self._terminal_since
        rush_transition_at = self._rush_transition_at
        last_verified_flash_t = self._last_verified_flash_t
        last_frame_t = self._last_frame_t
        rush_limit = self.RUSH_TRANSITION_S
        if last_verified_flash_t is not None and t - last_verified_flash_t <= self.MAX_FRAME_GAP_S:
            rush_limit = self.RUSH_FLASH_TRANSITION_S
        if clicked_at is None:
            if t >= self._prepare_until:
                self.abort("等待就绪超时")
        elif t - clicked_at >= self.ROUND_S:
            self.abort("已达到本局 5 分钟上限")
        elif not self.playing and t - clicked_at >= self.OPENING_S:
            self.abort("未在 8 秒内确认本次开局")
        elif terminal_since is not None and t - terminal_since >= self.SETTLEMENT_S:
            self.abort("等待可读结算页超时")
        elif rush_transition_at is not None and t - rush_transition_at >= rush_limit:
            self.abort("RUSH 转场后未能连续确认本局画面")
        if self.armed and last_frame_t is not None and t - last_frame_t > self.MAX_FRAME_GAP_S:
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
        if self._finished is not None:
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

    def input_fresh(self, t: float) -> bool:
        input_t = self._input_t
        return (
            input_t is not None and t - input_t <= self.MAX_FRAME_GAP_S
            and self.stop_reason(t) is None
        )

    def can_send_input(self, t: float) -> bool:
        return self.input_fresh(t) and self.window(t) is not None

    def authorize_press(
        self, point: tuple[int, int] | None, *, clock: Callable[[], float],
        cursor_at_point: Callable[[int, int], bool],
    ) -> bool:
        if not self.input_fresh(clock()):
            self.abort("输入租约已失效")
            return False
        window = self.window(clock())
        if window is None:
            return False
        if point is not None:
            x, y = point
            rect = window.client_rect_screen
            if not (rect.left <= x < rect.right and rect.top <= y < rect.bottom and cursor_at_point(x, y)):
                self.abort("按下鼠标前点击位置已变化")
                return False
        if not self.input_fresh(clock()):
            self.abort("输入前复核已超时或运行已停止")
            return False
        return True

    @contextmanager
    def watch_input(
        self, clock: Callable[[], float], controls_active: Callable[[], bool],
        foreground_ready: Callable[[], bool], release: Callable[[], bool],
    ) -> Iterator[None]:
        """Expire the input lease even if the runner is stuck in capture or inference."""
        closed = Event()

        def watch() -> None:
            while not closed.wait(0.01):
                try:
                    if self.stop_reason(clock()) is None:
                        if not controls_active():
                            self.abort("收到暂停或急停指令")
                        elif self.armed and not foreground_ready():
                            self.abort("游戏失焦、不可交互或屏幕已锁定")
                    if self.stop_reason(clock()) is None:
                        continue
                except Exception:
                    self.abort("输入监护检查失败")
                # Retry transient release failures while the main loop may still be blocked.
                for _ in range(4):
                    if closed.is_set() or release() or closed.wait(0.01):
                        break
                return

        worker = Thread(target=watch, name="coinrush-input-lease", daemon=True)
        worker.start()
        try:
            yield
        finally:
            closed.set()
            self.abort("收到急停或运行中断")
            release()
            worker.join(timeout=0.5)
            if worker.is_alive():
                self.monitor_join_failed = True
                self.abort("输入监护线程未能及时退出")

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
        return True

    def authorize_click(self, t: float, ready: bool) -> bool:
        if not ready:
            self.abort("点击前结算画面或重新开始按钮已变化")
            return False
        if self.stop_reason(t) is not None:
            return False
        self._last_frame_t = t
        self._input_t = t
        return True

    def record_click(self, t: float, sent: bool) -> None:
        self._clicked_at = t
        self._input_t = None
        if not sent:
            self.abort("重新开始点击失败")

    def observe(
        self, t: float, perc: FramePerception, ready: bool, evidence: GuardedSceneEvidence | None = None,
        *, space_down: bool = False, clock: Callable[[], float] | None = None,
    ) -> bool:
        self._input_t = None
        self.keep_grapple = False
        if self.stop_reason(t if clock is None else clock()) is not None:
            return False
        if self._last_frame_t is not None and t - self._last_frame_t > self.MAX_FRAME_GAP_S:
            self.interrupt(t)
        self._last_frame_t = t
        if self._clicked_at is None:
            return False

        state = perc.state
        visible_play = state == GameState.PLAYING and perc.player.detected and not perc.is_transition
        if self.playing and state == GameState.PLAYING and evidence is not None and evidence.full_hud and (
            self.has_fallen or evidence.confirmed_fall
        ):
            if self._terminal_since is None:
                self._terminal_since = t
            self.has_fallen = True
            self._rush_transition_at = None
            self._last_verified_flash_t = None
            self._verifying_rush_exit = False
            with self._finish_lock:
                self._clear_grapple()
            return False
        if (
            self.playing and self._terminal_since is None and state == GameState.PLAYING
            and not perc.is_rush and not perc.is_transition and not self.in_rush_transition
            and evidence is not None and evidence.full_hud and evidence.grapple_contact is not None
        ):
            grapple = evidence.grapple_contact
            if grapple.alternate_player:
                last = self._last_visible_play
                prior_contact = self.recent_grapple_contact(t)
                if (
                    space_down and self.recent_grapple_input(t)
                    and prior_contact is not None and grapple.follows(prior_contact) and last is not None
                ):
                    with self._finish_lock:
                        if self._grapple_trusted_at is not None and self._finished is None:
                            self._last_grapple_contact = (t, grapple)
                            self.keep_grapple = True
                else:
                    self.abort("无法连续确认同一次挂钩")
                return False
        if visible_play and self._terminal_since is None:
            self._earlier_visible_play = self._last_visible_play
            self._last_visible_play = (t, perc)
            if space_down and not perc.is_rush and not self.in_rush_transition:
                with self._finish_lock:
                    if self._grapple_trusted_at is not None and self._finished is None:
                        if self._expire_grapple(t if clock is None else clock()):
                            return False
                        self._grapple_trusted_at = max(self._grapple_trusted_at, t)
                        if evidence is not None and evidence.full_hud and evidence.grapple_contact is not None:
                            self._last_grapple_contact = (t, evidence.grapple_contact)
        if not self.playing:
            if state == GameState.COUNTDOWN:
                self._saw_countdown = True
            self._countdown_t = update_countdown_evidence(self._countdown_t, t, perc)
            if visible_play and self._countdown_t is not None and (perc.hp_ratio or 0.0) >= 0.80:
                self.playing = True
                self._rush_phase = perc.is_rush
            elif (
                state == GameState.COUNTDOWN
                or (not self._saw_countdown and (ready or state == GameState.LOADING))
            ):
                return False
            else:
                self.abort("点击后画面异常或缺少连续开局证据")
                return False

        if not perc.is_transition and state in (GameState.GAME_OVER_PENDING, GameState.SETTLEMENT):
            if self._terminal_since is None:
                self._terminal_since = t
            self._rush_transition_at = None
            self._last_verified_flash_t = None
            self._verifying_rush_exit = False
            with self._finish_lock:
                self._clear_grapple()
                if ready and self._finished is None:
                    self.completed_runs = 1
                    self._finish("本局已结算")
            return True

        phase_confirmed = evidence is not None and evidence.full_hud and evidence.phase_confirmed
        exit_flash = (
            evidence is not None and evidence.full_hud and evidence.rush_exit_flash and self.can_verify_rush_exit(t)
        )
        rush_flash = evidence is not None and evidence.full_hud and evidence.rush_flash
        rush_roll = evidence is not None and evidence.full_hud and evidence.rush_roll
        if self._terminal_since is None and (
            rush_flash or exit_flash or rush_roll or self.in_rush_transition
            or (visible_play and perc.is_rush != self._rush_phase)
        ):
            if self._rush_transition_at is None:
                self._rush_transition_at = t
                self._rush_recovery_phase = perc.is_rush
            if rush_flash and self._verifying_rush_exit:
                self.abort("RUSH 退出时出现冲突的阶段证据")
                return False
            if exit_flash or rush_flash:
                self._last_verified_flash_t = t
                if exit_flash:
                    self._verifying_rush_exit = True
                    self._rush_recovery_phase = False
                else:
                    self._rush_recovery_phase = True
                self._rush_recovery_frames = 0
                return False
            if rush_roll:
                self._rush_recovery_frames = 0
                return False
            if not visible_play or not phase_confirmed:
                self.abort("RUSH 转场期间出现无法识别的画面")
                return False
            if perc.is_rush != self._rush_recovery_phase:
                self._rush_recovery_frames = 0
                return False
            self._rush_recovery_frames += 1
            if self._rush_recovery_frames < 3:
                return False
            if self._rush_phase and not perc.is_rush:
                self._last_rush_exit_t = t
            self._rush_phase = perc.is_rush
            self._rush_transition_at = None
            self._last_verified_flash_t = None
            self._verifying_rush_exit = False
            self._rush_recovery_phase = None
            self._rush_recovery_frames = 0
        if not visible_play or self._terminal_since is not None:
            self.abort("检测到异常画面或本局已离开连续游戏状态")
            return False
        self._input_t = t
        return True


class GuardedRestartMouse:
    """Keep mouse movement on the target and latch release failures."""

    def __init__(
        self,
        mouse: MouseBackend,
        owns_point: Callable[[int, int], bool],
        abort: Callable[[str], None],
    ) -> None:
        self._mouse = mouse
        self._owns_point = owns_point
        self._abort = abort

    def move(self, x: int, y: int) -> bool:
        return self._owns_point(x, y) and self._mouse.move(x, y)

    def left_button(self, up: bool) -> bool:
        sent = self._mouse.left_button(up=up)
        if up and not sent:
            self._abort("鼠标按键释放失败")
        return sent


class GuardedWorkStopped(RuntimeError):
    """The current strict task expired or lost permission to continue."""


class GuardedWork:
    """Run capture, inference and policy on one worker with a bounded wait."""

    _TIMEOUT_S = 0.25
    _POLL_S = 0.01

    def __init__(
        self, close_source: Callable[[], None], stop_requested: Callable[[], bool],
        abort: Callable[[str], None],
    ) -> None:
        self._close_source = close_source
        self._stop_requested = stop_requested
        self._abort = abort
        self._closed = Event()
        self._requests: Queue[Callable[[], None] | None] = Queue(maxsize=1)
        self._worker = Thread(target=self._work_loop, name="coinrush-guarded-work", daemon=True)
        self._worker.start()

    def _work_loop(self) -> None:
        try:
            while not self._closed.is_set():
                request = self._requests.get()
                if request is None or self._closed.is_set():
                    break
                request()
        finally:
            self._close_source()

    def call(self, operation: Callable[[], _Result], description: str) -> _Result:
        if self._closed.is_set() or self._stop_requested():
            raise GuardedWorkStopped

        finished = Event()
        results: list[_Result] = []
        errors: list[BaseException] = []

        def run_operation() -> None:
            try:
                results.append(operation())
            except BaseException as exc:
                errors.append(exc)
            finally:
                finished.set()

        deadline = time.monotonic() + self._TIMEOUT_S
        self._requests.put_nowait(run_operation)
        while not self._stop_requested():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self._abort(f"{description}超时")
                break
            if not finished.wait(min(self._POLL_S, remaining)):
                continue
            if time.monotonic() >= deadline:
                self._abort(f"{description}超时")
                break
            if self._stop_requested():
                break
            if errors:
                raise errors[0]
            return results[0]
        self._request_close()
        raise GuardedWorkStopped

    def _request_close(self) -> None:
        self._closed.set()
        try:
            self._requests.put_nowait(None)
        except Full:
            pass

    def close(self) -> None:
        self._request_close()
        # A blocked native call may outlive the runner. The worker owns no input paths.
        self._worker.join(timeout=0.05)
