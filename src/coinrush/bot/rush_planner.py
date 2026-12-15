"""Ground launch timing and live lamp selection for the fixed RUSH word."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from coinrush.bot.rush_phase import RushPhase, RushPhaseTracker, _MAX_FRAME_GAP_S, _PERIOD, _match_coins
from coinrush.bot.tracker import TrackedState

_LAUNCH_EARLY_S = 0.56
_LAUNCH_LATE_S = 0.45
_MAX_WAIT_LEAD_S = 0.90
_MAX_PLAN_AGE_S = 0.08
_ENTRY_CALIBRATION_S = 0.08
_ENTRY_SPEED_PX_S = 970.0


@dataclass(frozen=True)
class RushPlan:
    action: Literal["baseline", "jump", "wait"]
    reason: str
    target_px: float
    applied: bool
    support: int
    speed_px_s: float

    @classmethod
    def from_phase(
        cls, phase: RushPhase, action: Literal["baseline", "jump", "wait"], reason: str,
        *, applied: bool = False,
    ) -> RushPlan:
        return cls(action, reason, phase.target_px, applied, phase.support, phase.speed_px_s)


class RushPlanner:
    def __init__(self, ref_player_x: int) -> None:
        self._ref_x = ref_player_x
        self._tracker = RushPhaseTracker(ref_player_x)
        self.reset()

    def reset(self) -> None:
        self._tracker.reset()
        self._has_locked = False
        self._calibrate_until: float | None = None
        self._last_t: float | None = None

    def observe(self, ts: TrackedState) -> RushPhase | None:
        p = ts.perception
        if self._last_t is not None and not 0 < ts.t - self._last_t <= _MAX_FRAME_GAP_S:
            self._calibrate_until = -math.inf
        self._last_t = ts.t
        if (
            p.rush_ending or not p.player.detected or not p.has_ground_under_player
            or p.obstacles or p.cliffs or not math.isfinite(ts.t)
        ):
            self._tracker.reset()
            return None

        phase = self._tracker.update(ts)
        if phase is None:
            return None
        self._has_locked = True
        return phase if phase.age_s <= _MAX_PLAN_AGE_S else None

    def _entry_target(self, ts: TrackedState, target_px: float, speed_px_s: float, period_px: float) -> float:
        # An initial H just beyond one period can wrap to a fictitious H near the
        # player. Keep the provisional wait only in the short entry window and
        # only while a real lamp near that wrapped center is absent.
        if target_px <= speed_px_s * _ENTRY_CALIBRATION_S and not any(
            abs(lamp.anchor_x - self._ref_x - target_px) <= 35.0 for lamp in ts.valid_chandeliers
        ):
            return target_px + period_px
        return target_px

    def ground_plan(
        self, ts: TrackedState, phase: RushPhase | None, *, first_jump: bool,
    ) -> RushPlan | None:
        if phase is not None:
            if first_jump and self._calibrate_until is not None and ts.t < self._calibrate_until:
                target_px = self._entry_target(ts, phase.target_px, phase.speed_px_s, phase.period_px)
                if target_px != phase.target_px:
                    phase = replace(phase, target_px=target_px)
            lead_s = phase.target_px / phase.speed_px_s
            if _LAUNCH_LATE_S <= lead_s <= _LAUNCH_EARLY_S:
                return RushPlan.from_phase(phase, "jump", "phase_launch_window")
            if _LAUNCH_EARLY_S < lead_s <= _MAX_WAIT_LEAD_S:
                return RushPlan.from_phase(phase, "wait", "phase_approaching")
            return RushPlan.from_phase(phase, "baseline", "phase_outside_window")

        p = ts.perception
        if (
            self._has_locked or not first_jump or p.rush_ending or p.obstacles or p.cliffs
            or not math.isfinite(ts.t)
        ):
            return None
        if self._calibrate_until is not None and ts.t >= self._calibrate_until:
            return None
        match = _match_coins(p.collectibles)
        if match is None:
            return None
        if self._calibrate_until is None:
            self._calibrate_until = ts.t + _ENTRY_CALIBRATION_S
        target_px = self._entry_target(ts, (match[0] - self._ref_x) % _PERIOD, _ENTRY_SPEED_PX_S, _PERIOD)
        if _LAUNCH_EARLY_S < target_px / _ENTRY_SPEED_PX_S <= _MAX_WAIT_LEAD_S:
            # A single frame can justify a short wait, never a new key press.
            return RushPlan("wait", "phase_calibrating", target_px, False, 0, _ENTRY_SPEED_PX_S)
        return None
