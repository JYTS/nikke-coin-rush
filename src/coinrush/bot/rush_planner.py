"""Ground launch timing and live lamp selection for the fixed RUSH word."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from coinrush.bot.config import BotConfig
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
_TOUCHDOWN_MARGIN_PX = 6.0
_TOUCHDOWN_FALL_MARGIN_PX_S = 60.0
_TOUCHDOWN_CLAW_SLOPE = 1.19  # Upper estimate from the visible claw calibration.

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
        self._last_air_sample: TrackedState | None = None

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

    def touchdown_deadline(
        self, ts: TrackedState, phase: RushPhase | None, coin_band: RushCoinBand | None, cfg: BotConfig,
    ) -> float | None:
        """Estimate the latest plausible time before this descent reaches flat ground."""
        previous = self._last_air_sample
        self._last_air_sample = None
        p = ts.perception
        player, feet_y = p.player, ts.eff_feet_y
        box = player.bbox
        if (
            self._strategy != "coins" or not p.is_rush or p.rush_ending
            or not p.has_ground_under_player or p.cliffs or p.obstacles or p.next_cliff_dist_px is not None
            or ts.grounded or player.on_ground or not player.detected or box is None
            or player.feet_y is None or feet_y is None
            or not all(math.isfinite(v) for v in (ts.t, feet_y, player.feet_y, ts.vy_px_s, ts.floor_y))
            or not (16 <= box.w <= 85 and 22 <= box.h <= 90 and abs(box.cx - self._ref_x) <= 45)
            or abs(feet_y - player.feet_y) > 3.0 or abs(feet_y - box.y2) > 6.0 or feet_y >= ts.floor_y
        ):
            return None
        self._last_air_sample = ts
        if previous is None or coin_band != "letters" or phase is None or not phase.source.startswith("coins:"):
            return None

        dt = ts.t - previous.t
        if not 0.008 <= dt <= 0.070 or previous.vy_px_s < 400.0 or previous.floor_y != ts.floor_y:
            return None
        # These observations were validated before retaining the previous sample.
        assert previous.perception.player.bbox is not None and previous.eff_feet_y is not None
        center_delta = box.cy - previous.perception.player.bbox.cy
        center_vy = center_delta / dt
        if (
            center_vy < 400.0 or abs(center_vy - ts.vy_px_s) > 250.0
            or abs(center_vy - previous.vy_px_s) > 250.0 + cfg.gravity_px_s2 * dt
            or abs(feet_y - previous.eff_feet_y - center_delta) > 12.0
        ):
            return None

        # Favor a higher initial pose, slower descent and lower floor to give
        # the existing emergency shot more time. The descent caps at terminal speed.
        start_y = min(feet_y, box.cy + 27.5) - _TOUCHDOWN_MARGIN_PX
        distance = ts.floor_y + _TOUCHDOWN_MARGIN_PX - start_y
        gravity, terminal = cfg.gravity_px_s2, cfg.max_fall_vy_px_s
        if not (gravity > 0.0 and terminal > 0.0):
            return None
        vy = min(terminal, min(center_vy, ts.vy_px_s) - _TOUCHDOWN_FALL_MARGIN_PX_S)
        until_terminal_s = (terminal - vy) / gravity
        distance_to_terminal = 0.5 * (vy + terminal) * until_terminal_s
        if distance >= distance_to_terminal:
            return until_terminal_s + (distance - distance_to_terminal) / terminal
        return 2.0 * distance / (vy + math.sqrt(vy * vy + 2.0 * gravity * distance))

    def lamp_after_touchdown(
        self, ts: TrackedState, phase: RushPhase, lamp: Chandelier, cfg: BotConfig, deadline_s: float, frame_s: float,
    ) -> bool:
        """Reject only when a confirmed lamp lies beyond the best-case claw travel."""
        if lamp != phase.visible_lamp:
            return False
        lag_s = max(0.0, cfg.grapple_input_lag_s - min(0.008, frame_s / 4.0))
        if deadline_s <= lag_s:
            return True

        travel_px = cfg.grapple_claw_vx_px_s * (deadline_s - lag_s)
        margin = _TOUCHDOWN_MARGIN_PX
        # The lamp and claw move towards each other. Use the near edge of the
        # whole box, and the faster of the two available scroll estimates.
        scroll = max(ts.vx_px_s, phase.speed_px_s)
        hand_x = self._ref_x + cfg.grapple_hand_dx_px
        if hand_x + travel_px + scroll * deadline_s < lamp.bbox.x1 - margin:
            return True

        # Claw rise is faster than terminal fall, so the tip reaches its
        # highest point relative to the lamp just before landing.
        rise_px_s = _TOUCHDOWN_CLAW_SLOPE * cfg.grapple_claw_vx_px_s
        if rise_px_s <= cfg.max_fall_vy_px_s:
            return False
        tip_y = ts.floor_y - margin - cfg.grapple_hand_dy_px - _TOUCHDOWN_CLAW_SLOPE * travel_px
        catch_bottom_y = lamp.bbox.y1 + 0.65 * lamp.bbox.h + margin
        return tip_y > catch_bottom_y

    def needs_ground_confirmation(self, ts: TrackedState) -> bool:
        """Distinguish a RUSH ground latch from feet at the floor."""
        p = ts.perception
        return (
            self._strategy == "coins" and p.is_rush and not p.rush_ending
            and p.has_ground_under_player and not p.obstacles and not p.cliffs and p.next_cliff_dist_px is None
            and ts.grounded and p.player.detected and not ts.floor_contact
            and ts.eff_feet_y is not None and ts.eff_feet_y < ts.floor_y - 2.0
        )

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
