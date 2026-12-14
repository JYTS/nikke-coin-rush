"""Per-round gameplay statistics and bounded event clips."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
import logging
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np

from coinrush.bot.config import BotConfig
from coinrush.bot.flight_log import FlightRecorder, RecordedEvent, TraceEntry
from coinrush.bot.frame_timing import RunTiming
from coinrush.bot.pickup_stats import PickupStats
from coinrush.bot.policy import ActionDecision
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import FramePerception, PlayerState

if TYPE_CHECKING:
    from coinrush.bot.lamp_layout import LampObserver

logger = logging.getLogger(__name__)

_EVENT_CLIP_FRAMES = 60
_EVENT_POST_FRAMES = 15
_MAX_GAME_OVER_PENDING_FRAMES = 6
RUSH_HP_CONFIRM_S = 0.15
_LOW_HP_FILL_MAX_GAP_S = 0.06
_LOW_HP_FILL_HIGH = 0.70


@dataclass
class RushHPFill:
    baseline: float
    candidate_t: float
    candidate_hp: float
    low_hp: bool
    previous_t: float
    previous_hp: float

    def observe(
        self, t: float, hp: float | None, *, rush: bool, transition: bool,
    ) -> Literal["pending", "confirmed", "rejected"]:
        if t - self.candidate_t > RUSH_HP_CONFIRM_S:
            return "rejected"
        if self.low_hp:
            # The blue bar reaches near-full while the badge is still appearing.
            # Missing observations, a plateau at low HP, or a new drop leave the hit intact.
            if (
                transition or not 0 < t - self.previous_t <= _LOW_HP_FILL_MAX_GAP_S
                or hp is None or not _LOW_HP_FILL_HIGH <= hp <= 1
                or hp < self.previous_hp - 0.01
                or (rush and self.previous_hp < _LOW_HP_FILL_HIGH)
            ):
                return "rejected"
            self.previous_t = t
            self.previous_hp = hp
        if (
            rush and hp is not None
            and hp >= self.baseline - 0.05 and hp - self.candidate_hp >= 0.02
        ):
            return "confirmed"
        return "pending" if hp is None or hp >= self.candidate_hp - 0.02 else "rejected"


def recent_hp_trough(history: deque[tuple[float, float]]) -> float:
    t = history[-1][0]
    return min(value for seen, value in history if t - seen <= RUSH_HP_CONFIRM_S)


def find_rush_hp_fill(
    history: deque[tuple[float, float]], baseline: float, trough: float, gap_t: float,
) -> RushHPFill | None:
    t, hp = history[-1]
    previous = history[-2][1]
    if baseline - trough >= 0.50 and hp - previous >= 0.02:
        return RushHPFill(baseline, t, hp, low_hp=False, previous_t=t, previous_hp=hp)
    if not (baseline <= 0.50 and len(history) >= 5 and previous <= min(0.06, baseline * 0.18)):
        return None
    if hp - previous < 0.20:
        return None
    # Three readings near the normal baseline must be followed immediately by
    # the near-empty sample and the first large step back up.
    recent = list(history)[-5:]
    if recent[0][0] <= gap_t or any(baseline - value > 0.02 for _, value in recent[:3]):
        return None
    if any(not 0 < after[0] - before[0] <= _LOW_HP_FILL_MAX_GAP_S for before, after in pairwise(recent)):
        return None
    return RushHPFill(baseline, t, hp, low_hp=True, previous_t=t, previous_hp=hp)


@dataclass
class _PendingEvent:
    kind: str
    run_t: float
    detail: dict
    frames_left: int = _EVENT_POST_FRAMES

    def with_clip(self, tail: list[TraceEntry]) -> RecordedEvent:
        return RecordedEvent(self.kind, self.run_t, self.detail, list(tail))


@dataclass(frozen=True)
class _DamageCandidate:
    t: float
    elapsed: float
    baseline: float
    hp: float
    save_clip: bool
    fill: RushHPFill | None

    def event(self) -> _PendingEvent:
        return _PendingEvent("damage_hit", self.elapsed, {
            "hp_before": round(self.baseline, 4),
            "hp_after": round(self.hp, 4),
            "delta": round(self.baseline - self.hp, 4),
        })


class RunStats:
    """Own one round's observations until the runner submits or discards it."""

    def __init__(
        self, bot: BotConfig, vision: VisionConfig, *,
        lamp_factory: Callable[[], LampObserver] | None = None,
        lamp_library_status: str | None = None,
    ) -> None:
        self._lamp_factory = lamp_factory
        self._lamp_library_status = lamp_library_status
        self._lamp_observer: LampObserver | None = None
        self._lamp_segment_open = False
        self._lamp_failed = False
        self._lamp_frames = 0
        self._lamp_total_ms = 0.0
        self._lamp_max_ms = 0.0

        self._playfield = slice(vision.playfield_x1, vision.playfield_x2)
        save_enabled = bot.save_run_logs or bot.save_death_clip
        self.timing = RunTiming(bot.target_fps) if save_enabled else None
        self.pickups = PickupStats(bot, vision.ref_player_x) if save_enabled else None
        self._trace = FlightRecorder(round(bot.clip_seconds * bot.target_fps)) if save_enabled else None
        self._event_limit = bot.max_events_per_run if bot.save_death_clip and bot.save_event_clips else 0
        self._events: list[RecordedEvent] = []
        self._pending: list[_PendingEvent] = []

        self._start_t: float | None = None
        self.start_observed: bool | None = None
        self._last_playing_t: float | None = None
        self.frames = 0
        self._terminal_frames = 0
        self._grab_ms = 0.0
        self._infer_ms = 0.0
        self._max_vx = bot.default_vx_px_s

        self._jumps = 0
        self._grapples = 0
        self._previous_action = "IDLE"
        self._grapple_started_at: float | None = None
        self._grapple_started_in_rush = False
        self._whiff_consecutive = 0
        self._grapple_whiffs = 0
        self._last_whiff_t = float("-inf")

        self._hp_window: deque[tuple[float, float]] = deque()
        self._hp_gap_t = float("-inf")
        self._damage_consecutive = 0
        self._damage_hits = 0
        self._pending_damage: _DamageCandidate | None = None
        self._last_damage_t = float("-inf")
        self._last_non_normal_t = float("-inf")

        self._was_in_rush = False
        self._rush_entries = 0
        self._last_rush_entry_t = float("-inf")

    @property
    def active(self) -> bool:
        return self._start_t is not None

    def start(self, t: float, observed: bool | None) -> None:
        self._start_t = t
        self.start_observed = observed
        if self._lamp_factory is not None:
            try:
                self._lamp_observer = self._lamp_factory()
            except Exception:
                self._disable_lamps()

    def _disable_lamps(self) -> None:
        logger.exception("吊灯观察失败，本局采样已停用")
        self._lamp_observer = None
        self._lamp_segment_open = False
        self._lamp_failed = True

    def interrupt_lamps(self, reason: str) -> None:
        if self._lamp_observer is None or not self._lamp_segment_open:
            return
        self._lamp_segment_open = False
        try:
            self._lamp_observer.interrupt(reason)
        except Exception:
            self._disable_lamps()

    def _observe_lamps(self, tracked: TrackedState, reason: str, space_pressed: bool) -> None:
        observer = self._lamp_observer
        assert observer is not None
        self._lamp_segment_open = True
        started = perf_counter()
        try:
            observer.observe(tracked, reason, space_pressed)
        except Exception:
            self._disable_lamps()
        finally:
            elapsed_ms = (perf_counter() - started) * 1000.0
            self._lamp_frames += 1
            self._lamp_total_ms += elapsed_ms
            self._lamp_max_ms = max(self._lamp_max_ms, elapsed_ms)

    def lamp_summary(self) -> dict | None:
        if self._lamp_factory is None:
            return None
        evidence = {"schema_version": 1, "encounters": []}
        if self._lamp_observer is not None:
            try:
                evidence = self._lamp_observer.summary()
            except Exception:
                self._disable_lamps()
        return {
            **evidence,
            "library_status": self._lamp_library_status,
            "observer_failed": self._lamp_failed,
            "observation_timing": {
                "frames": self._lamp_frames,
                "avg_ms": self._lamp_total_ms / self._lamp_frames if self._lamp_frames else None,
                "max_ms": self._lamp_max_ms if self._lamp_frames else None,
            },
        }

    def break_observation(self, reason: str) -> None:
        self.interrupt_lamps(reason)
        if self._hp_window:
            self._hp_gap_t = max(self._hp_gap_t, self._hp_window[-1][0])
        if self._pending_damage is not None:
            self._record_damage(self._pending_damage)
            self._hp_window.clear()
            self._damage_consecutive = 0
        if self.timing is not None:
            self.timing.intervals.break_sequence()
        if self.pickups is not None:
            self.pickups.interrupt(reason)

    def observe_playing(
        self,
        canvas: np.ndarray,
        tracked: TrackedState,
        decision: ActionDecision,
        *,
        grab_ms: float,
        space_down: bool,
        space_pressed: bool,
        input_interrupted: bool,
        raw_player: PlayerState | None = None,
    ) -> None:
        t = tracked.t
        perc = tracked.perception
        assert self._start_t is not None, "Start the round before recording gameplay"
        elapsed = t - self._start_t
        self._last_playing_t = t
        self.frames += 1
        self._grab_ms += grab_ms
        self._infer_ms += perc.infer_ms
        self._max_vx = max(self._max_vx, tracked.vx_px_s)
        if not perc.is_transition:
            self._terminal_frames = 0

        if self._lamp_observer is not None:
            if input_interrupted:
                self.interrupt_lamps(decision.reason)
            elif perc.is_transition or perc.is_rush:
                self.interrupt_lamps("transition" if perc.is_transition else "rush_entered")
            else:
                self._observe_lamps(tracked, decision.reason, space_pressed)
        self._append_trace(canvas, tracked, decision, grab_ms, space_down, raw_player)
        if self.pickups is not None and not input_interrupted:
            self.pickups.observe(
                elapsed, tracked, decision.reason, space_pressed, canvas, pickup_target=decision.pickup_target,
            )

        self._observe_damage(t, elapsed, perc)
        self._observe_action(t, elapsed, tracked, decision)
        self._observe_rush(t, elapsed, perc)
        self._advance_event_clips()

    def observe_game_over(
        self, canvas: np.ndarray, tracked: TrackedState, decision: ActionDecision, grab_ms: float, space_down: bool,
        *, raw_player: PlayerState | None = None,
    ) -> None:
        self._previous_action = "IDLE"
        self._grapple_started_at = None
        self._whiff_consecutive = 0
        if self._pending_damage is not None:
            self._record_damage(self._pending_damage)
        self._reset_damage_window(tracked.t)
        if self._trace is not None and self._terminal_frames < _MAX_GAME_OVER_PENDING_FRAMES:
            self._terminal_frames += 1
            self._append_trace(canvas, tracked, decision, grab_ms, space_down, raw_player)

    def _append_trace(
        self, canvas: np.ndarray, tracked: TrackedState, decision: ActionDecision, grab_ms: float, space_down: bool,
        raw_player: PlayerState | None,
    ) -> None:
        if self._trace is not None:
            self._trace.append(TraceEntry(
                t=tracked.t,
                pf_bgr=canvas[:, self._playfield].copy(),
                perception=tracked.perception,
                ts=tracked,
                decision=decision,
                space_down=space_down,
                grab_ms=grab_ms,
                raw_player=raw_player,
            ))

    def _reset_damage_window(self, t: float) -> None:
        self._hp_window.clear()
        self._damage_consecutive = 0
        self._last_non_normal_t = t

    def _observe_damage(self, t: float, elapsed: float, perc: FramePerception) -> None:
        hp = perc.hp_ratio
        candidate = self._pending_damage
        if candidate is not None:
            assert candidate.fill is not None
            result = candidate.fill.observe(t, hp, rush=perc.is_rush, transition=perc.is_transition)
            if result == "confirmed":
                self._pending_damage = None
                self._reset_damage_window(t)
                return
            if result == "pending":
                return
            self._record_damage(candidate)
        if perc.is_rush or perc.is_transition:
            self._reset_damage_window(t)
            return
        if hp is None:
            self._hp_gap_t = t
            return

        while self._hp_window and t - self._hp_window[0][0] > 0.25:
            self._hp_window.popleft()
        baseline = max((value for _, value in self._hp_window), default=None)
        self._hp_window.append((t, hp))
        if t - self._last_non_normal_t < 0.5 or baseline is None or not 0.08 <= baseline - hp <= 0.45:
            self._damage_consecutive = 0
            return
        self._damage_consecutive += 1
        if self._damage_consecutive >= 2 and t - self._last_damage_t >= 1.0:
            trough = recent_hp_trough(self._hp_window)
            fill = find_rush_hp_fill(self._hp_window, baseline, trough, self._hp_gap_t)
            candidate = _DamageCandidate(t, elapsed, baseline, hp, self._clip_slot_available(), fill)
            if fill is not None:
                self._pending_damage = candidate
            else:
                self._record_damage(candidate)
            self._hp_window.clear()
            self._damage_consecutive = 0

    def _record_damage(self, candidate: _DamageCandidate) -> None:
        self._pending_damage = None
        self._damage_hits += 1
        self._last_damage_t = candidate.t
        if candidate.save_clip:
            self._pending.append(candidate.event())

    def _observe_action(self, t: float, elapsed: float, tracked: TrackedState, decision: ActionDecision) -> None:
        previous_action = self._previous_action
        previous_grapple_t = self._grapple_started_at
        self._previous_action = decision.state
        if decision.state == "JUMP_TAP" and previous_action != "JUMP_TAP":
            self._jumps += 1
        if decision.state == "GRAPPLING":
            if previous_action != "GRAPPLING":
                self._grapples += 1
                self._grapple_started_at = t
                self._grapple_started_in_rush = tracked.perception.is_rush
        else:
            self._grapple_started_at = None

        p = tracked.perception
        feet_y = tracked.eff_feet_y
        if (
            p.is_transition or self._grapple_started_in_rush != p.is_rush
            or feet_y is None or feet_y < 520.0
        ):
            self._whiff_consecutive = 0
            return
        entered_t = self._grapple_started_at
        if decision.state == "GRAPPLING" and entered_t is not None and t - entered_t >= 0.25:
            self._whiff_consecutive += 1
            if self._whiff_consecutive >= 3 and t - self._last_whiff_t >= 1.2:
                self._record_whiff(t, elapsed, t - entered_t, feet_y)
        elif (
            previous_action == "GRAPPLING"
            and decision.reason == "grapple_release"
            and tracked.grounded
            and previous_grapple_t is not None
            and t - previous_grapple_t >= 0.25
            and self._whiff_consecutive >= 1
            and t - self._last_whiff_t >= 1.2
        ):
            self._record_whiff(t, elapsed, t - previous_grapple_t, feet_y)
        else:
            self._whiff_consecutive = 0

    def _record_whiff(self, t: float, elapsed: float, hold_s: float, feet_y: float) -> None:
        self._grapple_whiffs += 1
        self._last_whiff_t = t
        self._whiff_consecutive = 0
        self._queue_event("grapple_whiff", elapsed, {"hold_s": round(hold_s, 3), "feet_y": round(feet_y, 1)})

    def _observe_rush(self, t: float, elapsed: float, perc: FramePerception) -> None:
        if perc.is_transition:
            return
        if perc.is_rush and not self._was_in_rush and t - self._last_rush_entry_t >= 3.0:
            self._rush_entries += 1
            self._last_rush_entry_t = t
            hp = perc.hp_ratio
            self._queue_event("rush_entry", elapsed, {"hp_ratio": round(hp, 4) if hp is not None else None})
        self._was_in_rush = perc.is_rush

    def _queue_event(self, kind: str, elapsed: float, detail: dict) -> None:
        if self._clip_slot_available():
            self._pending.append(_PendingEvent(kind, elapsed, detail))

    def _clip_slot_available(self) -> bool:
        return len(self._events) + len(self._pending) < self._event_limit

    def _advance_event_clips(self) -> None:
        if not self._pending:
            return
        assert self._trace is not None
        tail: list[TraceEntry] | None = None
        still_pending = []
        for event in self._pending:
            event.frames_left -= 1
            if event.frames_left > 0:
                still_pending.append(event)
            else:
                if tail is None:
                    tail = self._trace.snapshot()[-_EVENT_CLIP_FRAMES:]
                self._events.append(event.with_clip(tail))
        self._pending = still_pending

    def snapshot_trace(self) -> tuple[list[TraceEntry], list[RecordedEvent]]:
        """Finish pending clips with the available tail and detach the worker's lists."""
        if self._trace is None:
            return [], []
        entries = self._trace.snapshot()
        tail = entries[-_EVENT_CLIP_FRAMES:]
        events = list(self._events)
        events.extend(event.with_clip(tail) for event in self._pending)
        if self._pending_damage is not None and self._pending_damage.save_clip:
            events.append(self._pending_damage.event().with_clip(tail))
        # A later event can provisionally use the last slot while damage is
        # being checked. Keep the earliest recorded events if both survive.
        return entries, sorted(events, key=lambda event: event.run_t)[:self._event_limit]

    def summary(self) -> dict:
        duration_s = (
            max(0.0, self._last_playing_t - self._start_t)
            if self._start_t is not None and self._last_playing_t is not None
            else 0.0
        )
        stats = {
            "duration_s": duration_s,
            "start_observed": self.start_observed,
            "frames": self.frames,
            "jumps": self._jumps,
            "grapples": self._grapples,
            "damage_hits": self._damage_hits + int(self._pending_damage is not None),
            "grapple_whiffs": self._grapple_whiffs,
            "rush_entries": self._rush_entries,
            "max_vx": self._max_vx,
            "avg_grab_ms": self._grab_ms / max(1, self.frames),
            "avg_infer_ms": self._infer_ms / max(1, self.frames),
        }
        if self.timing is not None:
            stats["frame_timing"] = self.timing.summary()
        if (lamps := self.lamp_summary()) is not None:
            stats["lamp_evidence"] = lamps
        return stats
