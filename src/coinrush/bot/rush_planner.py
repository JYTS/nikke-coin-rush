"""Ground launch timing and live lamp selection for the fixed RUSH word."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from coinrush.bot.rush_phase import (
    RushPhase,
    RushPhaseTracker,
    _MAX_FRAME_GAP_S,
    _PERIOD,
    _PITCH,
    _coin_grids,
    _match_coins,
)
from coinrush.bot.tracker import TrackedState
from coinrush.vision.types import Chandelier

_LAUNCH_EARLY_S = 0.56
_LAUNCH_LATE_S = 0.45
_MAX_WAIT_LEAD_S = 0.90
_MAX_PLAN_AGE_S = 0.08
_ENTRY_CALIBRATION_S = 0.10
_ENTRY_SPEED_PX_S = 970.0
_MAX_ALIAS_LEAD_S = 0.08
_MAX_LAMP_FILTER_AGE_S = 0.04
_FIRST_LOCK_GRACE_S = 0.12
_PLAYABLE_LAMP_COUNT = 7
_MIN_UPPER_GOLD = 3
_MIN_FORMATION_GOLD = 6
_UPPER_COIN_Y = 312.0  # The letter top row at y=322 permits 10 px of vision error.
_FORMATION_BOTTOM_Y = 486.0
_UPPER_APPROACH_S = 0.32

RushStrategy = Literal["coins", "cadence"]
RushCoinBand = Literal["upper", "letters"]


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
    def __init__(self, ref_player_x: int, *, strategy: RushStrategy = "coins") -> None:
        if strategy not in ("coins", "cadence"):
            raise ValueError(f"unknown RUSH planning strategy: {strategy}")
        self._ref_x = ref_player_x
        self._strategy = strategy
        self._tracker = RushPhaseTracker(ref_player_x)
        self.reset()

    def reset(self) -> None:
        self._tracker.reset()
        self._has_locked = False
        self._calibrate_until: float | None = None
        self._last_t: float | None = None
        self._unwrapped_h: tuple[float, float] | None = None

    def begin(self, t: float) -> None:
        self._calibrate_until = t + _ENTRY_CALIBRATION_S if math.isfinite(t) else -math.inf

    def observe(self, ts: TrackedState) -> RushPhase | None:
        p = ts.perception
        if self._calibrate_until is None:
            self.begin(ts.t)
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
        if phase is None or phase.age_s > _MAX_PLAN_AGE_S:
            return None
        chaseable = self._before_final_wave(ts, phase)
        self._has_locked = True
        return phase if chaseable else None

    def _before_final_wave(self, ts: TrackedState, phase: RushPhase) -> bool:
        if not self._has_locked and self._calibrate_until is not None:
            if ts.t <= self._calibrate_until + _FIRST_LOCK_GRACE_S:
                first_px = self._entry_target(ts, phase.target_px, phase.speed_px_s, phase.period_px)
                if _LAUNCH_LATE_S <= first_px / phase.speed_px_s <= _MAX_WAIT_LEAD_S:
                    self._unwrapped_h = ts.t, first_px
            return True

        if self._unwrapped_h is None:
            return True
        last_t, last_px = self._unwrapped_h
        dt = ts.t - last_t
        if not 0.0 < dt <= _MAX_FRAME_GAP_S:
            self._unwrapped_h = None
            return True

        # Follow the first H's signed distance through wraps. The nearest
        # modulo-consistent distance yields the current H's ordinal.
        expected_px = last_px - phase.speed_px_s * dt
        cycles = round((phase.target_px - expected_px) / phase.period_px)
        center_px = phase.target_px - cycles * phase.period_px
        if abs(center_px - expected_px) > phase.period_px * 0.15:
            self._unwrapped_h = None
            return True
        self._unwrapped_h = ts.t, center_px
        return cycles < _PLAYABLE_LAMP_COUNT

    def _entry_target(self, ts: TrackedState, target_px: float, speed_px_s: float, period_px: float) -> float:
        # An initial H just beyond one period can wrap to a fictitious H near the
        # player. Keep the provisional wait only in the short entry window and
        # only while a real lamp near that wrapped center is absent.
        if target_px <= speed_px_s * _MAX_ALIAS_LEAD_S and not any(
            abs(lamp.anchor_x - self._ref_x - target_px) <= 35.0 for lamp in ts.valid_chandeliers
        ):
            return target_px + period_px
        return target_px

    def allows_lamp(self, phase: RushPhase, lamp: Chandelier, coin_band: RushCoinBand | None) -> bool:
        if self._strategy == "coins" and coin_band is None:
            return True
        if lamp == phase.visible_lamp or phase.age_s > _MAX_LAMP_FILTER_AGE_S:
            return True
        # The strict lamp recognizer may reject a clipped or occluded box. Only
        # veto an existing ray when even the box's nearest edge contradicts H.
        target_x = self._ref_x + phase.target_px
        uncertainty_px = 16.0 + phase.speed_px_s * phase.age_s
        return lamp.bbox.x1 - uncertainty_px <= target_x <= lamp.bbox.x2 + uncertainty_px

    def coin_band(self, ts: TrackedState, phase: RushPhase | None) -> RushCoinBand | None:
        if self._strategy != "coins" or phase is None:
            return None
        upper_min_x = self._ref_x
        if ts.grounded:
            # A grounded player still needs to approach the lamp and get
            # airborne. High gold already close by will scroll away first.
            upper_min_x += max(0.0, phase.target_px - phase.speed_px_s * _UPPER_APPROACH_S)
        upper = letters = 0
        for coin in ts.perception.collectibles:
            if coin.kind != "gold_coin" or coin.bbox.cx <= self._ref_x:
                continue
            if coin.bbox.cy < _UPPER_COIN_Y and coin.bbox.cx >= upper_min_x:
                upper += 1
            elif _UPPER_COIN_Y <= coin.bbox.cy <= _FORMATION_BOTTOM_Y:
                letters += 1
        if upper >= _MIN_UPPER_GOLD:
            return "upper"
        if letters >= _MIN_FORMATION_GOLD:
            return "letters"
        return None

    def ground_plan(
        self, ts: TrackedState, phase: RushPhase | None, *,
        first_jump: bool, coin_band: RushCoinBand | None = None,
    ) -> RushPlan | None:
        if self._strategy == "coins" and (phase is None or coin_band != "upper"):
            return None
        if phase is not None:
            if first_jump and self._calibrate_until is not None and ts.t < self._calibrate_until:
                target_px = self._entry_target(ts, phase.target_px, phase.speed_px_s, phase.period_px)
                if target_px != phase.target_px:
                    phase = replace(phase, target_px=target_px)
            lead_s = phase.target_px / phase.speed_px_s
            if _LAUNCH_LATE_S <= lead_s <= _LAUNCH_EARLY_S:
                reason = "phase_upper_coins" if self._strategy == "coins" else "phase_launch_window"
                return RushPlan.from_phase(phase, "jump", reason)
            if self._strategy == "cadence" and _LAUNCH_EARLY_S < lead_s <= _MAX_WAIT_LEAD_S:
                return RushPlan.from_phase(phase, "wait", "phase_approaching")
            return RushPlan.from_phase(phase, "baseline", "phase_outside_window")

        p = ts.perception
        if (
            self._has_locked or not first_jump or p.rush_ending or p.obstacles or p.cliffs
            or not math.isfinite(ts.t)
        ):
            return None
        if self._calibrate_until is None or ts.t >= self._calibrate_until:
            return None
        match = _match_coins(p.collectibles)
        if match is None:
            for origin, columns in _coin_grids(p.collectibles):
                if sum(mask.bit_count() >= 2 for mask in columns.values()) >= 2:
                    # Report the forward edge of the visible grid until the word
                    # is resolved and a target H can be identified.
                    target_px = origin + max(columns) * _PITCH - self._ref_x
                    return RushPlan("wait", "phase_grid_calibrating", target_px, False, 0, _ENTRY_SPEED_PX_S)
            return None
        target_px = self._entry_target(ts, (match[0] - self._ref_x) % _PERIOD, _ENTRY_SPEED_PX_S, _PERIOD)
        if _LAUNCH_EARLY_S < target_px / _ENTRY_SPEED_PX_S <= _MAX_WAIT_LEAD_S:
            # A single frame can justify a short wait, never a new key press.
            return RushPlan("wait", "phase_calibrating", target_px, False, 0, _ENTRY_SPEED_PX_S)
        return None
