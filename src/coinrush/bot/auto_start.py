"""Time and round limits for the explicit live auto-start mode."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from coinrush.vision.types import FramePerception, GameState

_BEIJING = timezone(timedelta(hours=8))


def _beijing_now() -> datetime:
    return datetime.now(_BEIJING)


COUNTDOWN_MAX_GAP_S = 0.25


def update_countdown_evidence(
    last_t: float | None, t: float, perc: FramePerception,
) -> float | None:
    """Carry countdown evidence through a short gameplay transition only."""
    if perc.state == GameState.COUNTDOWN:
        return t
    if perc.state == GameState.PLAYING and last_t is not None and t - last_t <= COUNTDOWN_MAX_GAP_S:
        return last_t
    return None


class AutoStartBatch:
    WAIT_S = 90.0
    ROUND_S = 300.0
    _FRESH_PLAY_FRAMES = 3
    _FRESH_PLAY_MAX_GAP_S = 0.25

    def __init__(self, max_runs: int, t: float) -> None:
        if max_runs not in (1, 2):
            raise ValueError("auto-start requires one or two rounds")
        self.cutoff = _beijing_now().replace(hour=4, minute=0, second=0, microsecond=0)
        self.max_runs = max_runs
        self.completed_runs = 0
        self.playing = False
        self._countdown_t: float | None = None
        self._continuous_launch = False
        self._fresh_play_frames = 0
        self._last_fresh_play_t: float | None = None
        self._interrupted = False
        self._ready_since: float | None = None
        self._wait_until: float | None = t + self.WAIT_S
        self._round_until: float | None = None
        self._finished: str | None = None

    def stop_reason(self, t: float) -> str | None:
        remaining = (self.cutoff - _beijing_now()).total_seconds()
        if remaining <= 0:
            return "已到北京时间 04:00"
        if self._finished is not None:
            return self._finished
        if self._round_until is None and remaining < self.ROUND_S:
            return "距北京时间 04:00 不足 5 分钟"
        if self._round_until is not None and t >= self._round_until:
            return "本局从点击起已达 5 分钟上限"
        if self._wait_until is not None and t >= self._wait_until:
            return "等待结算页、开局确认或恢复已超时（90 秒）"
        return None

    def interrupt(self, t: float) -> None:
        self._ready_since = None
        self._countdown_t = None
        self._continuous_launch = False
        self._fresh_play_frames = 0
        self._last_fresh_play_t = None
        if self.playing:
            self._interrupted = True
            if self._wait_until is None:
                self._wait_until = t + self.WAIT_S
        elif self._round_until is None and self.completed_runs:
            self._finished = "两局之间观察中断，停止后续开局"

    def can_click(self, t: float, ready: bool, delay_s: float) -> bool:
        if self._round_until is not None or not ready:
            self._ready_since = None
            return False
        if self._ready_since is None:
            self._ready_since = t
            return False
        return t - self._ready_since >= delay_s

    def record_click(self, t: float, sent: bool) -> None:
        self._ready_since = None
        if sent:
            self._round_until = t + self.ROUND_S
            self._wait_until = t + self.WAIT_S
            self._continuous_launch = True
            self._countdown_t = None
            self._fresh_play_frames = 0
            self._last_fresh_play_t = None
        else:
            self._finished = "重新开始点击失败"

    def observe(self, t: float, perc: FramePerception, ready: bool) -> bool:
        """Return whether this frame belongs in the runner's normal gameplay path."""
        if self._round_until is None:
            return False
        if self.playing:
            if perc.state == GameState.COUNTDOWN:
                self._finished = "本局结算前检测到新的倒计时"
                return False
            if ready:
                self.playing = False
                self.completed_runs += 1
                self._countdown_t = None
                self._round_until = None
                self._wait_until = t + self.WAIT_S
                if self.completed_runs >= self.max_runs:
                    self._finished = "已达到预设局数"
                elif self._interrupted:
                    self._finished = "本局观察曾中断，停止后续开局"
                self._interrupted = False
            elif perc.state == GameState.PLAYING and perc.player.detected and not perc.is_transition:
                self._wait_until = None
            return True

        self._countdown_t = update_countdown_evidence(self._countdown_t, t, perc)
        if perc.state == GameState.COUNTDOWN:
            # A new countdown also ends any countdown-free confirmation streak.
            self._fresh_play_frames = 0
            self._last_fresh_play_t = None
            return True

        normal_play = perc.state == GameState.PLAYING and not perc.is_transition
        visible_play = normal_play and perc.player.detected
        countdown_start = visible_play and self._countdown_t is not None
        if normal_play:
            self._countdown_t = None
        hp = perc.hp_ratio or 0.0
        if self._continuous_launch and visible_play and perc.player.on_ground and hp >= 0.95:
            last_t = self._last_fresh_play_t
            if last_t is None or t - last_t > self._FRESH_PLAY_MAX_GAP_S:
                self._fresh_play_frames = 0
            self._fresh_play_frames += 1
            self._last_fresh_play_t = t
        else:
            self._fresh_play_frames = 0
            self._last_fresh_play_t = None
        if (countdown_start and hp >= 0.80) or self._fresh_play_frames >= self._FRESH_PLAY_FRAMES:
            self.playing = True
            self._wait_until = None
            return True
        return False
