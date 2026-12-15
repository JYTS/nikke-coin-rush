"""Per-round gameplay statistics and bounded event clips."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
import logging
import math
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from coinrush.bot.config import (
    BotConfig,
    LAMP_EXAMPLES_PER_ACTION,
    LAMP_EXAMPLE_TEXT_LIMIT,
    LampPlanningMode,
    RushPlanningMode,
)
from coinrush.bot.flight_log import (
    CLIFF_ACTIONS,
    CLIFF_EXAMPLES_PER_KIND,
    FlightRecorder,
    RecordedEvent,
    TraceEntry,
    cliff_landing_fields,
)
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


class LampPlanObservation(Protocol):
    @property
    def action(self) -> str: ...

    @property
    def route(self) -> str: ...

    @property
    def reason(self) -> str: ...

    @property
    def applied(self) -> bool: ...

    @property
    def target_px(self) -> float | None: ...


class CliffPlanObservation(LampPlanObservation, Protocol):
    @property
    def speed_px_s(self) -> float: ...

    @property
    def speed_trusted(self) -> bool: ...

    @property
    def window_start_s(self) -> float | None: ...

    @property
    def window_end_s(self) -> float | None: ...


LampPlanningStatus = Literal["off", "ready", "unavailable", "failed"]


class LampPlanningStats:
    """Count the first proposal per grapple and the early releases actually sent."""

    def __init__(
        self, mode: LampPlanningMode, status: LampPlanningStatus, *, failure_reason: str | None = None,
    ) -> None:
        self.mode = mode
        self.status = status
        self._failure_reason = failure_reason
        self._round_t: float | None = None
        self._hold_t: float | None = None
        self._seen_actions: set[str] = set()
        self._release_example: dict | None = None
        self._examples: dict[str, list[dict]] = {"baseline": [], "release": []}
        self._omitted = 0
        self._suggested = 0
        self._sent = 0
        self._error_frames = 0

    def fail(self, reason: str) -> None:
        self.status = "failed"
        self._failure_reason = reason

    def interrupt(self) -> None:
        self._hold_t = None
        self._seen_actions.clear()
        self._release_example = None

    def observe(
        self, t: float, plan: LampPlanObservation | None, reason: str, *,
        space_down: bool, space_released: bool,
    ) -> None:
        if self.status != "ready":
            return
        if plan is not None and plan.reason == "planner_error":
            self._error_frames += 1
        if self._round_t is None:
            self._round_t = t
        if space_down and reason == "grapple_chandelier":
            self.interrupt()
            self._hold_t = t
        sent = (
            self.mode == "active" and plan is not None and plan.action == "release"
            and plan.applied and reason == "grapple_release" and space_released
        )
        if self._hold_t is None and space_down and reason == "grapple_hold":
            self._hold_t = t
        if self._hold_t is None and not sent:
            return

        if plan is not None and plan.action in self._examples:
            action = plan.action
            at_ms = round((t - self._round_t) * 1000, 1)
            hold_ms = round((t - self._hold_t) * 1000, 1) if self._hold_t is not None else None
            if action not in self._seen_actions:
                self._seen_actions.add(action)
                if action == "release":
                    self._suggested += 1
                examples = self._examples[action]
                if len(examples) < LAMP_EXAMPLES_PER_ACTION:
                    target = plan.target_px
                    example = {
                        "action": action,
                        "reason": plan.reason[:LAMP_EXAMPLE_TEXT_LIMIT],
                        "route": plan.route[:LAMP_EXAMPLE_TEXT_LIMIT],
                        "target_px": round(target, 1) if target is not None and math.isfinite(target) else None,
                        "at_ms": at_ms,
                        "hold_ms": hold_ms,
                    }
                    examples.append(example)
                    if action == "release":
                        self._release_example = example
                else:
                    self._omitted += 1
            if sent:
                self._sent += 1
                if self._release_example is not None:
                    self._release_example.update(sent_at_ms=at_ms, sent_hold_ms=hold_ms)
        if reason not in ("grapple_chandelier", "grapple_hold"):
            self.interrupt()

    def summary(self) -> dict:
        return {
            "schema_version": 1,
            "mode": self.mode,
            "status": self.status,
            "failure_reason": self._failure_reason,
            "suggested_releases": self._suggested if self.status != "unavailable" else None,
            "sent_releases": self._sent if self.status != "unavailable" else None,
            "error_frames": self._error_frames if self.status != "unavailable" else None,
            "examples": sorted(
                [row.copy() for entries in self._examples.values() for row in entries], key=lambda row: row["at_ms"],
            ),
            "omitted_examples": self._omitted,
        }


def _rounded(value: float | None, scale: float = 1.0) -> float | None:
    return round(value * scale, 1) if value is not None and math.isfinite(value * scale) else None


class CliffPlanningStats:
    """Keep frame and episode counts separate from verified input dispatch."""

    def __init__(self, mode: LampPlanningMode, started_at: float) -> None:
        self._mode = mode
        self._started_at = started_at
        self._observed = False
        self._read_error_frames = 0
        self._planner_error_frames = 0
        self._previous: tuple[str, str] | None = None
        self._waiting = False
        self._actions = {
            action: {"suggested_frames": 0, "suggested_episodes": 0, "executed": 0}
            for action in CLIFF_ACTIONS
        }
        self._baseline_inputs = {"jump": 0, "hook": 0}
        self._blocked = dict.fromkeys(CLIFF_ACTIONS, 0)
        self._blocked_reasons: Counter[str] = Counter()
        self._examples: dict[tuple[str, str], list[dict]] = {}
        self._omitted = 0

    def interrupt(self) -> None:
        self._previous = None
        self._waiting = False

    def read_failed(self) -> None:
        self._read_error_frames += 1
        self.interrupt()

    def observe(
        self, t: float, plan: CliffPlanObservation | None, decision: ActionDecision, *,
        space_down: bool, space_pressed: bool, interruption: str | None, space_released: bool = False,
    ) -> None:
        if plan is None:
            self.interrupt()
            return

        self._observed = True
        self._planner_error_frames += int(plan.reason == "planner_error")
        action = plan.action
        current = (action, plan.route)
        new_episode = current != self._previous
        self._previous = current
        counts = self._actions.get(action)
        if counts is not None:
            counts["suggested_frames"] += 1
            counts["suggested_episodes"] += int(new_episode)
        if new_episode and (counts is not None or action == "baseline"):
            self._record(t, plan, "suggested")

        input_action = None
        if decision.state == "JUMP_TAP" and decision.reason.startswith("jump_"):
            input_action = "jump"
        elif decision.reason == "grapple_chandelier":
            input_action = "hook"
        applied = self._mode == "active" and plan.applied
        if not applied and space_pressed and input_action is not None and interruption is None:
            self._baseline_inputs[input_action] += 1
            self._record(t, plan, "baseline_input", input_action=input_action)

        blocked_by = interruption
        if applied and blocked_by is None:
            if action == "wait" and not decision.desired_space_down and space_down:
                blocked_by = "release_failed"
            elif action == "release" and (not space_released or decision.reason != "grapple_release"):
                blocked_by = "release_failed"
            elif action == input_action and not space_pressed:
                blocked_by = "space_held" if space_down else "input_failed"
        if applied and counts is not None and blocked_by is not None:
            self._blocked[action] += 1
            self._blocked_reasons[blocked_by] += 1
            self._record(t, plan, "blocked", blocked_by=blocked_by)

        waiting = applied and blocked_by is None and action == "wait" and not decision.desired_space_down
        sent = applied and blocked_by is None and (
            (space_pressed and action == input_action) or (action == "release" and space_released)
        )
        if counts is not None and (sent or (waiting and not self._waiting)):
            counts["executed"] += 1
            self._record(t, plan, "executed")
        self._waiting = waiting
        if interruption is not None:
            self.interrupt()

    def _record(
        self, t: float, plan: CliffPlanObservation, outcome: str, *,
        blocked_by: str | None = None, input_action: str | None = None,
    ) -> None:
        examples = self._examples.setdefault((input_action or plan.action, outcome), [])
        landing = cliff_landing_fields(
            getattr(plan, "landing_bank_px", None), getattr(plan, "landing_margin_px", None),
            getattr(plan, "flight_samples", None),
        )
        if len(examples) >= CLIFF_EXAMPLES_PER_KIND:
            self._omitted += 1
            if outcome != "executed" or plan.action != "hook" or landing["landing_bank_px"] is None:
                return
            # Prefer a verified terminal intervention over an ordinary hook
            # example when the executed hook group has already filled up.
            replace_at = next((i for i in reversed(range(len(examples)))
                               if examples[i]["landing_bank_px"] is None), None)
            if replace_at is None:
                return
            del examples[replace_at]
        examples.append({
            "action": plan.action,
            "executed": outcome == "executed",
            "blocked_by": blocked_by,
            "baseline_input": input_action,
            "at_ms": round((t - self._started_at) * 1000, 1),
            "route": plan.route[:LAMP_EXAMPLE_TEXT_LIMIT],
            "reason": plan.reason[:LAMP_EXAMPLE_TEXT_LIMIT],
            "target_px": _rounded(plan.target_px),
            "speed_px_s": _rounded(plan.speed_px_s),
            "speed_trusted": plan.speed_trusted,
            "window_start_ms": _rounded(plan.window_start_s, 1000),
            "window_end_ms": _rounded(plan.window_end_s, 1000),
            "launch_delay_ms": _rounded(getattr(plan, "launch_delay_s", None), 1000),
            "observed_lamps": getattr(plan, "observed_lamps", None),
            "template_support": getattr(plan, "template_support", None),
            **landing,
        })

    def summary(self) -> dict | None:
        if not self._observed and not self._read_error_frames:
            return None
        actions = tuple(action for action in CLIFF_ACTIONS
                        if action != "release" or self._actions[action]["suggested_frames"])
        return {
            "actions": {action: self._actions[action].copy() for action in actions} if self._observed else None,
            "baseline_inputs": self._baseline_inputs.copy() if self._observed else None,
            "blocked": {action: self._blocked[action] for action in actions} if self._observed else None,
            "blocked_reasons": dict(self._blocked_reasons) if self._observed else None,
            "planner_error_frames": self._planner_error_frames,
            "read_error_frames": self._read_error_frames,
            "examples": sorted(
                (entry for group in self._examples.values() for entry in group), key=lambda row: row["at_ms"],
            ),
            "omitted_examples": self._omitted,
        }


class LampRunStats:
    """Keep lamp observations for a round even if the control session is interrupted."""

    def __init__(
        self, factory: Callable[[], LampObserver] | None, library_status: str,
        planning: LampPlanningStats, on_failure: Callable[[], None], *, started_at: float,
    ) -> None:
        self._library_status = library_status
        self.planning = planning
        self._cliff = CliffPlanningStats(planning.mode, started_at)
        self._on_failure = on_failure
        self._observer: LampObserver | None = None
        self._segment_open = False
        self._failed = False
        self._frames = 0
        self._total_ms = 0.0
        self._max_ms = 0.0
        try:
            self._observer = factory() if factory is not None else None
        except Exception:
            self._disable()

    def _disable(self) -> None:
        logger.exception("吊灯观察失败，本局采样已停用")
        self._observer = None
        self._segment_open = False
        self._failed = True
        self._on_failure()

    def interrupt(self, reason: str) -> None:
        self.planning.interrupt()
        self._cliff.interrupt()
        if self._observer is None or not self._segment_open:
            return
        self._segment_open = False
        try:
            self._observer.interrupt(reason)
        except Exception:
            self._disable()

    def cliff_interrupted(
        self, t: float, plan: CliffPlanObservation | None, decision: ActionDecision, reason: str,
    ) -> None:
        if plan is not None and plan.applied:
            self._cliff.observe(
                t, plan, decision, space_down=False, space_pressed=False, interruption=reason,
            )

    def observe(
        self, tracked: TrackedState, decision: ActionDecision, space_pressed: bool, *,
        input_interrupted: bool, space_released: bool, space_down: bool, plan: LampPlanObservation | None,
        cliff_plan: CliffPlanObservation | None, cliff_read_failed: bool,
    ) -> None:
        perc = tracked.perception
        if not (perc.is_transition or perc.is_rush):
            if cliff_read_failed:
                self._cliff.read_failed()
            else:
                self._cliff.observe(
                    tracked.t, cliff_plan, decision, space_down=space_down,
                    space_pressed=space_pressed, space_released=space_released,
                    interruption=decision.reason if input_interrupted else None,
                )
        reason = decision.reason
        if input_interrupted:
            self.interrupt(reason)
            return
        if perc.is_transition or perc.is_rush:
            self.interrupt("transition" if perc.is_transition else "rush_entered")
            return
        self.planning.observe(tracked.t, plan, reason, space_down=space_down, space_released=space_released)
        observer = self._observer
        if observer is None:
            return
        self._segment_open = True
        started = perf_counter()
        try:
            observer.observe(tracked, reason, space_pressed, space_released=space_released)
        except Exception:
            self._disable()
        finally:
            elapsed_ms = (perf_counter() - started) * 1000.0
            self._frames += 1
            self._total_ms += elapsed_ms
            self._max_ms = max(self._max_ms, elapsed_ms)

    def summary(self) -> dict:
        evidence = {"schema_version": 1, "encounters": []}
        if self._observer is not None:
            try:
                evidence = self._observer.summary()
            except Exception:
                self._disable()
        planning = self.planning.summary()
        if (cliff := self._cliff.summary()) is not None:
            planning["cliff"] = cliff
        return {
            **evidence,
            "planning": planning,
            "library_status": self._library_status,
            "observer_failed": self._failed,
            "observation_timing": {
                "frames": self._frames,
                "avg_ms": self._total_ms / self._frames if self._frames else None,
                "max_ms": self._max_ms if self._frames else None,
            },
        }


class RushPlanObservation(Protocol):
    @property
    def action(self) -> str: ...

    @property
    def reason(self) -> str: ...

    @property
    def applied(self) -> bool: ...


RushPlanningStatus = Literal["off", "ready", "unavailable", "failed"]
_RUSH_JUMP_SAMPLE_LIMIT = 8


class RushPlanningStats:
    """Observe dispatched RUSH jumps and count continuous waits once."""

    def __init__(self, mode: RushPlanningMode, status: RushPlanningStatus, reason: str | None) -> None:
        self.mode = mode
        self.status = status
        self.failure_reason = reason
        self.observed = False
        self._recommendation: str | None = None
        self._waiting = self._intervened_in_wait = False
        self._recommended_jumps = self._recommended_waits = 0
        self._jump_inputs = self._waits = 0
        self._jump_interventions = self._wait_interventions = 0
        self._planner_error_frames = 0
        self._jump_samples: list[dict] = []

    def interrupt(self) -> None:
        self._recommendation = None
        self._waiting = self._intervened_in_wait = False

    def observe(
        self, elapsed: float, plan: RushPlanObservation | None, decision: ActionDecision, *,
        space_down: bool, space_pressed: bool, input_interrupted: bool,
    ) -> None:
        self.observed = True
        action = plan.action if plan is not None else None
        applied = self.mode == "active" and plan is not None and plan.applied
        if plan is not None and plan.reason == "planner_error":
            self._planner_error_frames += 1
        if action != self._recommendation:
            self._recommended_jumps += int(action == "jump")
            self._recommended_waits += int(action == "wait")
            self._recommendation = action
        if input_interrupted:
            self.interrupt()
            return

        if space_pressed and decision.state == "JUMP_TAP":
            intervened = applied and action == "jump"
            self._jump_inputs += 1
            self._jump_interventions += int(intervened)
            if len(self._jump_samples) < _RUSH_JUMP_SAMPLE_LIMIT:
                self._jump_samples.append({
                    "at_ms": round(elapsed * 1000, 1),
                    "reason": decision.reason,
                    "recommended": action,
                    "intervened": intervened,
                })

        waiting = action in ("jump", "wait") and not decision.desired_space_down and not space_down
        if not waiting:
            self._intervened_in_wait = False
        else:
            self._waits += int(not self._waiting)
            if applied and action == "wait" and not self._intervened_in_wait:
                self._wait_interventions += 1
                self._intervened_in_wait = True
        self._waiting = waiting

    def summary(self) -> dict:
        return {
            "schema_version": 1,
            "mode": self.mode,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "recommended_jumps": self._recommended_jumps,
            "recommended_waits": self._recommended_waits,
            "jump_inputs": self._jump_inputs,
            "waits": self._waits,
            "jump_interventions": self._jump_interventions,
            "wait_interventions": self._wait_interventions,
            "planner_error_frames": self._planner_error_frames,
            "jump_samples": list(self._jump_samples),
            "omitted_jump_samples": self._jump_inputs - len(self._jump_samples),
        }


class RunStats:
    """Own one round's observations until the runner submits or discards it."""

    def __init__(
        self, bot: BotConfig, vision: VisionConfig, *, rush_planning: RushPlanningStats | None = None,
    ) -> None:
        self.rush_planning = rush_planning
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

    def break_observation(self, reason: str) -> None:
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
        if self.rush_planning is not None:
            self.rush_planning.interrupt()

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
        rush_plan: RushPlanObservation | None = None,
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

        self._append_trace(canvas, tracked, decision, grab_ms, space_down, raw_player)
        if self.pickups is not None and not input_interrupted:
            self.pickups.observe(
                elapsed, tracked, decision.reason, space_pressed, canvas, pickup_target=decision.pickup_target,
            )

        self._observe_damage(t, elapsed, perc)
        self._observe_action(t, elapsed, tracked, decision)
        self._observe_rush(t, elapsed, perc)
        if self.rush_planning is not None:
            if perc.is_rush and not perc.is_transition:
                self.rush_planning.observe(
                    elapsed, rush_plan, decision, space_down=space_down, space_pressed=space_pressed,
                    input_interrupted=input_interrupted,
                )
            else:
                self.rush_planning.interrupt()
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
        if self.rush_planning is not None:
            stats["rush_planning"] = self.rush_planning.summary()
        return stats
