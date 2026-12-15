"""Non-blocking rule-based decision state machine for MADE IN RUSH."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from coinrush.bot.cliff_actions import CliffActionLookup, CliffActionPlan, CliffActionPlanner
from coinrush.bot.cliff_route import CliffPlan, CliffRoutePlanner, _LandingFrame, _RouteFrame
from coinrush.bot.config import BotConfig
from coinrush.bot.falling_relay import FallingRelay
from coinrush.bot.lamp_planner import LampPlan, LampPlanner, _ray_intercepts_chandelier
from coinrush.bot.laser_handoff import LaserHandoff
from coinrush.bot.rush_planner import RushPlan, RushPlanner, RushStrategy
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.bot.wide_relay import WideRelay
from coinrush.scoring import total_score
from coinrush.vision.types import Chandelier, Collectible, FramePerception, GameState, Obstacle

if TYPE_CHECKING:
    from coinrush.bot.cliff_forecast import CliffForecaster
    from coinrush.bot.lamp_horizon import LampHorizon, LampHorizonTracker
    from coinrush.bot.lamp_layout import LampSample
    from coinrush.vision.config import VisionConfig


# Nominal ground impulse from the closed-loop model. Both interception and
# readiness use the same arc, with extra observation frames reserved for safety.
_GROUND_JUMP_VY_PX_S = -1080.0
# The visible claw rises about 1.19 px per forward pixel, from a line
# passing 32 px below the shield center at the player's reference x.
_SHIELD_CLAW_SLOPE = 1.19
_SHIELD_CLAW_REF_Y_OFFSET_PX = 32.0
_COIN_SCORE = {"gold_coin": total_score(0, 1, 0), "silver_coin": total_score(0, 0, 1)}
_PICKUP_LOOKAHEAD_S = 0.16


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _overlaps_rel(x1: int, x2: int, ref_x: int, lo: float, hi: float) -> bool:
    return x2 >= (ref_x + lo) and x1 <= (ref_x + hi)


@dataclass(frozen=True)
class ActionDecision:
    desired_space_down: bool
    state: str
    reason: str
    pickup_target: Collectible | None = None  # Unique direct blueprint or chocolate attempt.


@dataclass(frozen=True)
class _FlatPickupWait:
    takeoff_t: float
    expires_t: float
    sample_t: float
    baseline_coin_values: tuple[tuple[int, int], ...]


class BotPolicy:
    """Tick-driven state machine outputting desired SPACE state with latched jitter."""

    def __init__(
        self,
        bot_cfg: BotConfig | None = None,
        ref_player_x: int = 445,
        rng: random.Random | None = None,
        *,
        experimental_rush_routing: bool = False,
    ) -> None:
        self._cfg = bot_cfg if bot_cfg is not None else BotConfig()
        self._ref_x = int(ref_player_x)
        self._rng = rng if rng is not None else random.Random()
        self._experimental_rush_routing = experimental_rush_routing
        self._lamp_horizon: LampHorizonTracker | None = None
        self._lamp_planner: LampPlanner | None = None
        self._lamp_planning_active = False
        self._experimental_rolling_shore_release = False
        self._lamp_horizon_failed = False
        self._last_lamp_plan: LampPlan | None = None
        self._cliff_forecaster: CliffForecaster | None = None
        self._cliff_route: CliffRoutePlanner | None = None
        self._cliff_actions: CliffActionPlanner | None = None
        self._falling_relay: FallingRelay | None = None
        self._wide_relay: WideRelay | None = None
        self._laser_handoff: LaserHandoff | None = None
        self._last_cliff_plan: CliffPlan | None = None
        self._last_cliff_action_plan: CliffActionPlan | None = None
        self._rush_planner: RushPlanner | None = None
        self._rush_planning_active = False
        self._last_rush_plan: RushPlan | None = None
        self.reset()

    def enable_lamp_planning(
        self,
        vision: VisionConfig,
        library: tuple[LampSample, ...] | None = None,
        *,
        active: bool = False,
        strategy: str = "route",
        action_lookup: CliffActionLookup | None = None,
        experimental_rolling_shore_release: bool = False,
    ) -> None:
        """Evaluate lamp routes with an optional rolling action forecast.

        The rolling strategy accepts a causal lookup to rank verified
        windows. Active mode can rescue a short landing with a close visible
        relay. Early shore release is available as an explicit offline experiment.
        """
        from coinrush.bot.lamp_horizon import LampHorizonTracker

        if strategy not in ("route", "release", "rolling"):
            raise ValueError(f"Unknown lamp planning strategy: {strategy!r}")
        forecaster = None
        if strategy != "release":
            from coinrush.bot.cliff_forecast import CliffForecaster

            forecaster = CliffForecaster(self._ref_x, playfield_x1=vision.playfield_x1)

        self._lamp_horizon = LampHorizonTracker(vision, library)
        self._lamp_planner = LampPlanner(self._cfg, self._ref_x) if forecaster is None else None
        self._cliff_forecaster = forecaster
        self._cliff_route = (CliffRoutePlanner(self._cfg, self._ref_x, _GROUND_JUMP_VY_PX_S)
                             if forecaster is not None else None)
        self._cliff_actions = (CliffActionPlanner(self._cliff_route, action_lookup)
                               if strategy == "rolling" else None)
        self._falling_relay = FallingRelay(self._cfg, self._ref_x) if forecaster is not None else None
        self._wide_relay = WideRelay(self._cfg, self._ref_x) if strategy == "rolling" and active else None
        self._laser_handoff = (LaserHandoff(self._cfg, self._ref_x, _GROUND_JUMP_VY_PX_S)
                               if forecaster is not None else None)
        self._lamp_planning_active = active
        self._experimental_rolling_shore_release = experimental_rolling_shore_release
        self._lamp_horizon_failed = False
        self._last_lamp_plan = None
        self._last_cliff_plan = None
        self._last_cliff_action_plan = None

    @property
    def lamp_horizon_failed(self) -> bool:
        """Whether a failed update disabled lamp planning since the last enable."""
        return self._lamp_horizon_failed

    @property
    def last_lamp_plan(self) -> LampPlan | None:
        return self._last_lamp_plan

    @property
    def last_cliff_plan(self) -> CliffPlan | None:
        return self._last_cliff_plan

    @property
    def last_cliff_action_plan(self) -> CliffActionPlan | None:
        return self._last_cliff_action_plan

    def enable_rush_planning(self, *, active: bool = False, strategy: RushStrategy = "coins") -> None:
        """Observe fixed-wave RUSH decisions and optionally use them."""
        self._rush_planner = RushPlanner(self._ref_x, strategy=strategy)
        self._rush_planning_active = active
        self._last_rush_plan = None

    @property
    def last_rush_plan(self) -> RushPlan | None:
        return self._last_rush_plan

    def reset(self) -> None:
        if self._lamp_horizon is not None:
            try:
                self._lamp_horizon.reset()
            except Exception:
                # An optional observer must not interrupt safety resets.
                pass
        if self._lamp_planner is not None:
            self._lamp_planner.reset()
        self._last_lamp_plan = None
        self._last_cliff_plan = None
        self._last_cliff_action_plan = None
        self._reset_cliff_route()
        self._reset_laser_handoff()
        if self._rush_planner is not None:
            self._rush_planner.reset()
        self._last_rush_plan = None
        self._state = "IDLE"
        self._last_jump_start_t = -math.inf
        self._last_jump_was_cliff = False
        self._jump_towards_cliff_lamp = False
        self._tap_release_t = -math.inf
        self._jump_release_t = -math.inf
        self._grapple_start_t = -math.inf
        self._swing_waits_for_contact = False
        self._measured_floor_release_t = -math.inf
        self._close_cliff_shot_dist: float | None = None
        self._grapple_release_t = -math.inf
        self._last_land_t = -math.inf
        self._hook_wait_flight_t = -math.inf
        self._last_pickup_obstacle_t = -math.inf
        self._flat_pickup_wait: _FlatPickupWait | None = None
        self._prev_ts_t: float | None = None
        self._was_in_rush: bool | None = None
        self._prev_rush_air: tuple[float, float] | None = None
        self._prev_shield_y: float | None = None
        self._prev_shield_vy: float | None = None
        self._latched_hold_jitter_s = 0.0
        self._latched_dist_jitter_px = self._sample_dist_jitter()

    def _reset_cliff_route(self, *, report_error: bool = False) -> None:
        try:
            if self._cliff_actions is not None:
                self._cliff_actions.reset()
            if self._falling_relay is not None:
                self._falling_relay.reset()
            if self._wide_relay is not None:
                self._wide_relay.reset()
            if self._cliff_route is not None:
                self._cliff_route.reset()
            if self._cliff_forecaster is not None:
                self._cliff_forecaster.reset()
        except Exception:
            # Stop using the optional components if their state cannot be cleared.
            self._falling_relay = None
            self._wide_relay = None
            self._cliff_route = None
            self._cliff_forecaster = None
            self._cliff_actions = None
            report_error = True
        if report_error:
            self._last_cliff_plan = CliffPlan("baseline", "unknown", "planner_error")

    def _disable_laser_handoff(self) -> None:
        self._laser_handoff = None
        if self._last_cliff_plan is None or not self._last_cliff_plan.applied:
            self._last_cliff_plan = CliffPlan("baseline", "laser_relay", "planner_error")

    def _reset_laser_handoff(self) -> bool:
        if self._laser_handoff is None:
            return False
        try:
            self._laser_handoff.reset()
        except Exception:
            self._disable_laser_handoff()
            return False
        return True

    def _observe_laser_handoff(
        self, ts: TrackedState, *, holding: bool,
    ) -> tuple[CliffPlan, Chandelier] | None:
        if self._laser_handoff is not None:
            try:
                if holding:
                    self._laser_handoff.observe_hold(ts)
                else:
                    return self._laser_handoff.observe(ts)
            except Exception:
                self._disable_laser_handoff()
        return None

    def _observe_cliff_route(
        self, ts: TrackedState, horizon: LampHorizon | None, eff_vy: float,
    ) -> tuple[_RouteFrame | None, _LandingFrame | None]:
        if self._cliff_route is None or self._cliff_forecaster is None or horizon is None:
            return None, None
        try:
            forecast = self._cliff_forecaster.update(ts, horizon)
            holding = self._state == "GRAPPLING"
            route_frame = self._cliff_route.observe(
                ts, forecast, eff_vy, holding_for_actions=holding and self._cliff_actions is not None,
            )
            after_release = self._grapple_release_t > max(self._last_jump_start_t, self._last_land_t)
            landing_frame = (self._cliff_route.observe_landing(ts, forecast, holding=holding)
                             if holding or after_release else None)
            if self._falling_relay is not None:
                self._falling_relay.observe(
                    ts, after_release=after_release and not holding,
                    bank_visible=horizon.bank_px is not None or (forecast is not None and forecast.bank_px is not None),
                )
            if self._wide_relay is not None:
                self._wide_relay.observe(ts, holding=holding)
            return route_frame, landing_frame
        except Exception:
            self._reset_cliff_route(report_error=True)
            return None, None

    def _sample_dist_jitter(self) -> float:
        if not self._cfg.enable_human_jitter or self._cfg.dist_jitter_px <= 0.0:
            return 0.0
        return self._rng.uniform(-self._cfg.dist_jitter_px, self._cfg.dist_jitter_px)

    def _sample_tap_duration(self) -> float:
        cfg = self._cfg
        if not cfg.enable_human_jitter:
            return cfg.tap_mean_ms / 1000.0
        ms = self._rng.gauss(cfg.tap_mean_ms, cfg.tap_sd_ms)
        return _clamp(ms, cfg.tap_min_ms, cfg.tap_max_ms) / 1000.0

    def _sample_hold_jitter(self) -> float:
        if not self._cfg.enable_human_jitter or self._cfg.hold_jitter_s <= 0.0:
            return 0.0
        return self._rng.uniform(-self._cfg.hold_jitter_s, self._cfg.hold_jitter_s)

    def _shield_velocity(
        self, dt: float | None, shield_y: float | None,
    ) -> tuple[float | None, float | None]:
        """Return the observed shield speed and a conservative speed for aiming."""
        prev_y, prev_vy = self._prev_shield_y, self._prev_shield_vy
        self._prev_shield_y, self._prev_shield_vy = shield_y, None
        if shield_y is None or prev_y is None or dt is None:
            return None, None
        g = self._cfg.gravity_px_s2
        observed_vy = (shield_y - prev_y) / dt + 0.5 * g * dt
        self._prev_shield_vy = observed_vy
        if prev_vy is None:
            return observed_vy, observed_vy
        # One noisy circle fit cannot accelerate the jump arc faster than gravity.
        return observed_vy, min(observed_vy, prev_vy + g * dt)

    def _shield_claw_origin_y(self, shield_y: float) -> float:
        cfg = self._cfg
        return (
            shield_y + cfg.grapple_hand_dy_px + _SHIELD_CLAW_REF_Y_OFFSET_PX
            - _SHIELD_CLAW_SLOPE * cfg.grapple_hand_dx_px
        )

    def _has_laser_in(self, p: FramePerception, lo: float, hi: float) -> bool:
        return any(
            o.kind == "laser" and _overlaps_rel(o.bbox.x1, o.bbox.x2, self._ref_x, lo, hi)
            for o in p.obstacles
        )

    def _has_obstacle_in(self, p: FramePerception, lo: float, hi: float) -> bool:
        return any(
            _overlaps_rel(o.bbox.x1, o.bbox.x2, self._ref_x, lo, hi)
            for o in p.obstacles
        )

    def _has_cliff_in(self, p: FramePerception, lo: float, hi: float) -> bool:
        return any(
            _overlaps_rel(c.x1, c.x2, self._ref_x, lo, hi)
            for c in p.cliffs
        )

    def _safe_below(self, p: FramePerception) -> bool:
        return (
            p.has_ground_under_player
            and not self._has_obstacle_in(p, -25.0, 110.0)
            and not self._has_cliff_in(p, -10.0, 110.0)
        )

    def _pickup_clear(
        self,
        ts: TrackedState,
        ready_s: float,
        obstacle_lead_px: float,
        cliff_lead_px: float,
        min_clear_px: float,
    ) -> bool:
        p = ts.perception
        travel_px = ts.vx_px_s * ready_s
        obstacle_clear_px = max(min_clear_px, travel_px + obstacle_lead_px)
        cliff_clear_px = max(min_clear_px, travel_px + cliff_lead_px)
        return (
            (p.next_cliff_dist_px is None or p.next_cliff_dist_px > cliff_clear_px)
            and not self._has_cliff_in(p, -10.0, cliff_clear_px)
            and not self._has_obstacle_in(p, -10.0, obstacle_clear_px)
        )

    def _swing_landing_obstacle(self, p: FramePerception) -> Obstacle | None:
        if self._has_obstacle_in(p, -25.0, 16.0):
            return None
        return min(
            (ob for ob in p.obstacles if 16.0 < ob.bbox.x1 - self._ref_x <= 110.0),
            key=lambda ob: ob.bbox.x1,
            default=None,
        )

    def _swing_jump_clears_tail(self, ts: TrackedState, obstacle: Obstacle, delay_s: float = 0.0) -> bool:
        # A clipped edge gives no evidence that the beam ends there.
        if obstacle.bbox.x2 >= ts.obstacle_right_limit_x:
            return False
        leave_s = (obstacle.bbox.x2 - self._ref_x + 16.0) / ts.vx_px_s - delay_s
        cfg = self._cfg
        feet_at_tail, _ = predict_ballistic_y(
            ts.floor_y, _GROUND_JUMP_VY_PX_S, leave_s,
            cfg.gravity_px_s2, cfg.max_fall_vy_px_s,
        )
        return feet_at_tail <= obstacle.bbox.y1 + 2.0

    def _tap_arc_times(self) -> tuple[float, float]:
        cfg = self._cfg
        launch_speed = -_GROUND_JUMP_VY_PX_S
        apex_s = launch_speed / cfg.gravity_px_s2
        # If terminal velocity is below the launch speed, descent takes longer.
        speed_deficit = max(0.0, launch_speed - cfg.max_fall_vy_px_s)
        extra_fall_s = speed_deficit**2 / (2.0 * cfg.gravity_px_s2 * cfg.max_fall_vy_px_s)
        return apex_s, 2.0 * apex_s + extra_fall_s

    def _pickup_contacts(
        self,
        item: Collectible,
        feet_y: float,
        vx: float,
        apex_s: float,
        flight_s: float,
        *,
        scroll_px: float = 0.0,
        vertical_margin_px: float = 0.0,
    ) -> tuple[bool, bool]:
        # Sweep the character's pickup band across the horizontal contact
        # interval. The arc reaches its highest point at or nearest the apex.
        box = item.bbox
        enter_s = max(0.0, (box.x1 - self._ref_x - 24.0 - scroll_px) / vx)
        leave_s = min(flight_s, (box.x2 - self._ref_x + 24.0 - scroll_px) / vx)
        if enter_s >= leave_s:
            return False, False

        cfg = self._cfg
        high_feet_y, _ = predict_ballistic_y(
            feet_y, _GROUND_JUMP_VY_PX_S, _clamp(apex_s, enter_s, leave_s),
            cfg.gravity_px_s2, cfg.max_fall_vy_px_s,
        )
        enter_y, _ = predict_ballistic_y(
            feet_y, _GROUND_JUMP_VY_PX_S, enter_s, cfg.gravity_px_s2, cfg.max_fall_vy_px_s
        )
        leave_y, _ = predict_ballistic_y(
            feet_y, _GROUND_JUMP_VY_PX_S, leave_s, cfg.gravity_px_s2, cfg.max_fall_vy_px_s
        )
        return (
            box.y1 + vertical_margin_px <= max(enter_y, leave_y) + 8.0
            and box.y2 - vertical_margin_px >= high_feet_y - 55.0,
            box.y1 <= feet_y + 8.0 and box.y2 >= feet_y - 55.0,
        )

    def _tap_coin_gain(self, ts: TrackedState, feet_y: float, apex_s: float, flight_s: float) -> int:
        gain = 0
        has_early_gain = False
        for item in ts.perception.collectibles:
            value = _COIN_SCORE.get(item.kind, 0)
            if not value:
                continue
            in_air, on_ground = self._pickup_contacts(item, feet_y, ts.vx_px_s, apex_s, flight_s)
            if in_air and not on_ground:
                gain += value
                dx = item.bbox.cx - self._ref_x
                if 0.0 < dx <= ts.vx_px_s * apex_s:
                    has_early_gain = True
            elif on_ground and not in_air:
                gain -= value
        return gain if has_early_gain else 0

    def _plan_flat_pickup(
        self,
        ts: TrackedState,
        dt: float,
        apex_s: float,
        flight_s: float,
        ready_s: float,
        obs_trigger: float,
        cliff_trigger: float,
        pickup_max: float,
        pending: _FlatPickupWait | None = None,
    ) -> _FlatPickupWait | None:
        cfg = self._cfg
        p = ts.perception
        if (
            not cfg.jump_for_pickups
            or ts.t - self._last_pickup_obstacle_t <= _PICKUP_LOOKAHEAD_S
            or any(ch.bbox.x2 >= self._ref_x for ch in p.chandeliers)
        ):
            return None

        vx = ts.vx_px_s
        # A later launch needs observable ground through its landing window.
        visible_s = (ts.obstacle_right_limit_x - self._ref_x) / vx
        max_wait_s = min(_PICKUP_LOOKAHEAD_S, visible_s - ready_s)
        if pending is not None:
            max_wait_s = min(max_wait_s, pending.expires_t - ts.t)
        if max_wait_s < 0.0 or (pending is None and max_wait_s < dt):
            return None
        targets = [
            item for item in p.collectibles
            if item.kind in ("blueprint", "chocolate")
            and item.bbox.cy < cfg.pickup_max_cy and item.bbox.y2 < ts.floor_y - 55.0
            and cfg.pickup_min_px <= item.bbox.cx - self._ref_x <= pickup_max + vx * max_wait_s
        ]
        if not targets:
            return None

        def reaches(item: Collectible, delay_s: float) -> bool:
            # Require a margin to start waiting. During revalidation the
            # original margin absorbs frame-to-frame box rounding.
            return self._pickup_contacts(
                item, ts.floor_y, vx, apex_s, flight_s,
                scroll_px=vx * delay_s, vertical_margin_px=2.0 if pending is None else 0.0,
            )[0]

        # Keep a coin hop that reaches a vital target both immediately and
        # with one frame of input delay.
        input_delays = (0.0, dt)
        if pending is None and any(all(reaches(item, lag) for lag in input_delays) for item in targets):
            return None

        coins = [(item, _COIN_SCORE[item.kind]) for item in p.collectibles if item.kind in _COIN_SCORE]

        def coin_values(delay_s: float) -> tuple[int, int]:
            gained = lost = 0
            scroll_px = vx * delay_s
            for item, value in coins:
                in_air, on_ground = self._pickup_contacts(
                    item, ts.floor_y, vx, apex_s, flight_s, scroll_px=scroll_px,
                )
                if in_air and not on_ground:
                    gained += value
                elif on_ground and not in_air and item.bbox.x1 - self._ref_x - 24.0 >= scroll_px:
                    lost += value
            return gained - lost, lost

        if pending is None:
            candidate_waits = tuple(n * dt for n in range(1, int(max_wait_s / dt) + 1))
            required_values = tuple(coin_values(lag) for lag in input_delays)
        else:
            wait_s = pending.takeoff_t - ts.t
            if wait_s > max_wait_s + 1e-6:
                return None
            if wait_s > 1e-6:
                candidate_waits = (wait_s,)
            else:
                # The observed launch frame can differ from the original
                # projection. Compare it with the remaining safe alternatives.
                candidate_waits = tuple(n * dt for n in range(int(max_wait_s / dt) + 1))
            required_values = pending.baseline_coin_values

        for wait_s in candidate_waits:
            if not self._pickup_clear(
                ts, ready_s + wait_s, obs_trigger, cliff_trigger, cfg.coin_jump_clear_ahead_px,
            ):
                break
            if not any(
                cfg.pickup_min_px <= item.bbox.cx - self._ref_x - vx * wait_s <= pickup_max
                and all(reaches(item, wait_s + lag) for lag in input_delays)
                for item in targets
            ):
                continue
            later_values = tuple(coin_values(wait_s + lag) for lag in input_delays)
            # Preserve both net coin value and the coins reachable on foot.
            if all(
                later_net >= now_net and later_loss <= now_loss
                for (now_net, now_loss), (later_net, later_loss) in zip(required_values, later_values)
            ):
                if pending is not None:
                    return replace(pending, takeoff_t=ts.t + wait_s, sample_t=ts.t)
                return _FlatPickupWait(ts.t + wait_s, ts.t + max_wait_s, ts.t, required_values)
        return None

    def _pickup_jump(
        self, ts: TrackedState, dt: float, obs_trigger: float, cliff_trigger: float
    ) -> tuple[str | None, Collectible | None]:
        cfg = self._cfg
        p = ts.perception
        pending = self._flat_pickup_wait
        self._flat_pickup_wait = None
        # Preserve the original timing through brief obstacle detection gaps.
        if self._has_obstacle_in(p, -10.0, math.inf):
            self._last_pickup_obstacle_t = ts.t
        feet_y = ts.eff_feet_y
        since_land = ts.t - self._last_land_t
        if (
            not ts.grounded or not p.has_ground_under_player or feet_y is None
            or not p.player.detected or not p.collectibles or since_land < 0.08
        ):
            return None, None

        # Once grounded, the floor defines the launch and standing pickup bands.
        # Retain the existing launch choices near lamps, where another jump
        # could open an optional airborne grapple.
        if not any(ch.bbox.x2 >= self._ref_x for ch in p.chandeliers):
            feet_y = ts.floor_y
        apex_s, flight_s = self._tap_arc_times()
        # Keep the normal hazard approach clear until landing can be confirmed
        # and another tap is available, allowing two observed frame intervals.
        ready_s = max(flight_s, cfg.jump_cooldown_s) + 2.0 * dt
        pickup_max = cfg.pickup_max_px + max(0.0, ts.vx_px_s - cfg.default_vx_px_s) * 0.16
        if (
            pending is not None and ts.t <= pending.expires_t
            and 0.0 < ts.t - pending.sample_t <= 0.05 + 1e-6
        ):
            verified = self._plan_flat_pickup(
                ts, dt, apex_s, flight_s, ready_s, obs_trigger, cliff_trigger, pickup_max, pending,
            )
            if verified is not None and verified.takeoff_t > ts.t + 1e-6:
                self._flat_pickup_wait = verified
                return None, None
            # A due plan does not press Space. The ordinary pickup checks
            # below independently decide whether the visible item is worth a hop.

        if cfg.jump_for_pickups and self._pickup_clear(
            ts, ready_s, obs_trigger, cliff_trigger, cfg.pickup_clear_ahead_px
        ):
            vital_target: Collectible | None = None
            has_support_target = False
            for item in p.collectibles:
                is_vital = item.kind in ("chocolate", "blueprint")
                is_support = since_land >= 0.22 and item.kind in ("shield", "magnet")
                if (
                    (is_vital or is_support)
                    and item.bbox.cy < cfg.pickup_max_cy
                    and cfg.pickup_min_px <= item.bbox.cx - self._ref_x <= pickup_max
                ):
                    in_air, on_ground = self._pickup_contacts(item, feet_y, ts.vx_px_s, apex_s, flight_s)
                    if not in_air or on_ground:
                        continue
                    if is_vital:
                        if vital_target is not None:
                            return "jump_pickup", None
                        vital_target = item
                    else:
                        has_support_target = True
            if vital_target is not None or has_support_target:
                return "jump_pickup", vital_target

        if (
            cfg.jump_for_safe_coins and since_land >= 0.22
            and not any(120.0 <= ch.dist_px <= 480.0 for ch in ts.valid_chandeliers)
            and self._pickup_clear(ts, ready_s, obs_trigger, cliff_trigger, cfg.coin_jump_clear_ahead_px)
            and self._tap_coin_gain(ts, feet_y, apex_s, flight_s) >= _COIN_SCORE["gold_coin"]
        ):
            if pending is None:
                self._flat_pickup_wait = self._plan_flat_pickup(
                    ts, dt, apex_s, flight_s, ready_s, obs_trigger, cliff_trigger, pickup_max,
                )
                if self._flat_pickup_wait is not None:
                    return None, None
            return "jump_safe_coins", None
        return None, None

    def _rush_coin_jump(self, ts: TrackedState, lamps: tuple[Chandelier, ...]) -> bool:
        feet_y = ts.eff_feet_y
        if (
            not ts.grounded or not ts.perception.has_ground_under_player or feet_y is None
            or not ts.perception.player.detected or ts.t - self._last_land_t < 0.10
        ):
            return False

        apex_s, flight_s = self._tap_arc_times()
        gain = self._tap_coin_gain(ts, feet_y, apex_s, flight_s)
        if gain <= 0:
            return False

        cfg = self._cfg
        top_y, _ = predict_ballistic_y(
            feet_y, _GROUND_JUMP_VY_PX_S, apex_s, cfg.gravity_px_s2, cfg.max_fall_vy_px_s,
        )
        # Estimate the largest visible overhead coin opportunity from one light.
        # The airborne grapple and its safety checks still decide whether it can be caught.
        overhead_score = max(
            (
                sum(
                    _COIN_SCORE.get(item.kind, 0)
                    for item in ts.perception.collectibles
                    if item.bbox.y2 < top_y - 55.0
                    and item.bbox.y2 >= ch.bbox.y1
                    and ch.bbox.x1 <= item.bbox.cx <= ch.bbox.x2 + 0.18 * ts.vx_px_s
                )
                for ch in lamps
                if 120.0 <= ch.dist_px <= 420.0
            ),
            default=0,
        )
        return gain > overhead_score

    def _close_cliff_handoff(self, ts: TrackedState, hold_s: float, frame_s: float) -> bool:
        cfg = self._cfg
        p = ts.perception
        if (
            self._close_cliff_shot_dist is None
            or p.is_rush
            or p.has_ground_under_player
            or ts.grounded
            or hold_s < cfg.grapple_min_hold_s
            or self._has_laser_in(p, -50.0, 280.0)
        ):
            return False

        # Measure travel from the lamp we aimed at. A close shot passes its
        # lamp well before the usual 350 px handoff, even if the lamp is clipped.
        if hold_s * ts.vx_px_s < self._close_cliff_shot_dist + 130.0:
            return False
        if any(ch.bbox.x1 <= self._ref_x <= ch.bbox.x2 for ch in ts.valid_chandeliers):
            return False

        # Wait until the next lamp will be near the close-shot range after
        # SPACE cooldown. Include half a frame for the sampling interval.
        approach_px = ts.vx_px_s * (cfg.grapple_release_cooldown_s + 0.5 * frame_s)
        return any(
            cfg.grapple_min_dist_px <= ch.dist_px <= cfg.grapple_min_dist_px + approach_px
            and any(cl.x1 <= self._ref_x <= ch.anchor_x <= cl.x2 for cl in p.cliffs)
            for ch in ts.valid_chandeliers
        )

    def _observe_cliff_actions(
        self, frame: _RouteFrame, ready_s: float, *, cliff_trigger: float | None = None,
        baseline_hold_s: float | None = None, since_release_s: float | None = None,
        first_cliff_jump_t: float | None = None,
    ) -> None:
        planner = self._cliff_actions
        if planner is None:
            return
        try:
            if baseline_hold_s is not None:
                self._last_cliff_action_plan = planner.hold_plan(frame, baseline_hold_s, ready_s)
            else:
                if (first_cliff_jump_t is not None
                        and self._cliff_route.first_hook_ascent_conflict(frame, first_cliff_jump_t)):
                    ready_s = max(ready_s, frame.frame_s)
                self._last_cliff_action_plan = planner.free_plan(
                    frame, ready_s, cliff_trigger=cliff_trigger, since_release_s=since_release_s,
                )
        except Exception:
            # A diagnostic failure must leave the active route and key state intact.
            self._cliff_actions = None

    def step(self, ts: TrackedState) -> ActionDecision:
        self._last_lamp_plan = None
        self._last_cliff_plan = None
        self._last_cliff_action_plan = None
        self._last_rush_plan = None
        horizon = None
        if self._lamp_horizon is not None:
            try:
                horizon = self._lamp_horizon.update(ts)
            except Exception:
                # A failed update can leave incomplete geometry. Keep the ordinary
                # action state and cooldowns, and discard the optional analysis.
                self._lamp_horizon_failed = True
                self._lamp_horizon = None
                self._lamp_planner = None
                self._reset_cliff_route()
        cfg = self._cfg
        p = ts.perception
        prev_t = self._prev_ts_t
        self._prev_ts_t = ts.t
        dt_step = _clamp(ts.t - prev_t, 0.008, 0.05) if prev_t is not None else (1.0 / max(20.0, float(cfg.target_fps)))
        eff_vy = (
            min(cfg.max_fall_vy_px_s, ts.vy_px_s + 0.5 * cfg.gravity_px_s2 * min(dt_step, 0.04))
            if (self._state != "GRAPPLING" and not ts.grounded and ts.vy_px_s != 0.0)
            else ts.vy_px_s
        )

        if p.state != GameState.PLAYING:
            self.reset()
            return ActionDecision(False, "IDLE", "not_playing")

        if p.is_transition:
            self.reset()
            return ActionDecision(False, "IDLE", "transition_wait")

        if self._was_in_rush is not None and p.is_rush != self._was_in_rush:
            self.reset()
            self._was_in_rush = p.is_rush
            if p.is_rush and self._rush_planner is not None:
                self._rush_planner.begin(ts.t)
            return ActionDecision(False, "IDLE", "rush_boundary_wait")
        self._was_in_rush = p.is_rush
        route_frame, landing_frame = self._observe_cliff_route(ts, horizon, eff_vy)

        dt = ts.t - prev_t if prev_t is not None else 0.0
        rush_planner = self._rush_planner if p.is_rush else None
        rush_phase = None
        rush_coin_band = None
        rush_touchdown_s = None
        rush_aim_ok = True
        verified_rush_fall = False
        if p.is_rush:
            if rush_planner is not None:
                try:
                    rush_phase = rush_planner.observe(ts)
                    rush_coin_band = rush_planner.coin_band(ts, rush_phase)
                except Exception:
                    # Optional perception must not interrupt tap or grapple release.
                    rush_planner.reset()
                    rush_planner = None
                    rush_phase = None
                    rush_coin_band = None
                else:
                    try:
                        rush_touchdown_s = rush_planner.touchdown_deadline(ts, rush_phase, rush_coin_band, cfg)
                    except Exception:
                        # Keep the accepted phase and coin route if only the descent estimate fails.
                        rush_touchdown_s = None
            feet_y = ts.eff_feet_y
            prev_rush_air = self._prev_rush_air
            self._prev_rush_air = None
            rush_aim_ok = False
            if p.player.detected and not ts.grounded and feet_y is not None:
                self._prev_rush_air = (feet_y, eff_vy)
                rush_aim_ok = not p.rush_ending
                if prev_rush_air is not None and 0.0 < dt <= 0.07 and eff_vy > 600.0:
                    expected_y, _ = predict_ballistic_y(
                        *prev_rush_air, dt, cfg.gravity_px_s2, cfg.max_fall_vy_px_s,
                    )
                    # A somersault can move the detected feet well below the
                    # ballistic arc for one frame, before the claw changes pose.
                    rush_aim_ok = rush_aim_ok and feet_y <= expected_y + 40.0
                    verified_rush_fall = prev_rush_air[1] >= 400.0

        shield_y = p.player.shield_center_y
        if shield_y is None and self._jump_towards_cliff_lamp:
            shield_y = p.player.unboxed_shield_center_y
        shield_dt = dt if 0.008 <= dt <= 0.070 else None
        prev_shield_y = self._prev_shield_y
        prev_shield_vy = self._prev_shield_vy
        shield_vy, shield_aim_vy = self._shield_velocity(shield_dt, shield_y)

        base_grapple_max = min(
            max(cfg.grapple_max_dist_px, 345.0),
            cfg.grapple_max_dist_px + max(0.0, ts.vx_px_s - cfg.default_vx_px_s) * cfg.grapple_vx_lead_s,
        )
        fall_lead_px = max(0.0, eff_vy - 400.0) * cfg.grapple_vy_lead_s
        air_grapple_max = min(max(base_grapple_max, 345.0), base_grapple_max + fall_lead_px)

        # 1. Active jump tap hold
        if self._state == "JUMP_TAP":
            if ts.t < self._tap_release_t:
                return ActionDecision(True, "JUMP_TAP", "tap_hold")
            self._state = "AIRBORNE"
            self._jump_release_t = ts.t
            self._latched_dist_jitter_px = self._sample_dist_jitter()
            return ActionDecision(False, "AIRBORNE", "tap_release")

        following_grapple = self._grapple_release_t > max(self._last_jump_start_t, self._last_land_t)
        swing_platform = (
            (self._state == "GRAPPLING" or following_grapple)
            and not p.is_rush
            and p.has_ground_under_player
            and (p.next_cliff_dist_px is None or p.next_cliff_dist_px > 140.0)
            and not self._has_cliff_in(p, -20.0, 140.0)
        )
        landing_obstacle = self._swing_landing_obstacle(p) if swing_platform else None
        if not swing_platform or self._has_obstacle_in(p, -25.0, 16.0):
            self._measured_floor_release_t = -math.inf

        # 2. Active chandelier grapple hold
        if self._state == "GRAPPLING":
            if horizon is not None:
                self._observe_laser_handoff(ts, holding=True)
            hold_elapsed = ts.t - self._grapple_start_t
            target_hold_s = _clamp(
                cfg.grapple_travel_px / ts.vx_px_s + self._latched_hold_jitter_s,
                cfg.grapple_min_hold_s,
                cfg.grapple_max_hold_s,
            )
            safe_below = self._safe_below(p)
            hit_max = hold_elapsed >= cfg.grapple_max_hold_s
            hit_uncond_cap = hold_elapsed >= (target_hold_s + 0.12)
            hit_target_safe = hold_elapsed >= target_hold_s and safe_below
            hit_passed_safe = (
                hold_elapsed >= 0.14
                and safe_below
                and any(-110.0 <= ch.dist_px <= -15.0 for ch in ts.valid_chandeliers)
                and not any(-15.0 < ch.dist_px <= 220.0 for ch in ts.valid_chandeliers)
            )
            has_high_collectible_ahead = any(
                c.bbox.cy < 380.0 and 0.0 <= (c.bbox.cx - self._ref_x) <= 160.0
                for c in p.collectibles
            )
            hit_ceiling_safe = (
                hold_elapsed >= max(cfg.grapple_min_hold_s, 0.45)
                and ts.eff_feet_y is not None
                and ts.eff_feet_y < cfg.grapple_ceiling_y
                and safe_below
                and (p.is_rush or not has_high_collectible_ahead)
            )
            no_ch_under = not any(-25.0 <= ch.dist_px <= 140.0 for ch in ts.valid_chandeliers)
            hit_launched = (
                hold_elapsed >= 0.48
                and ts.eff_feet_y is not None
                and (
                    ts.eff_feet_y < 290.0
                    or (ts.eff_feet_y < 305.0 and ts.vy_px_s < -250.0)
                )
                and no_ch_under
            )
            hit_post_apex_fall = (
                hold_elapsed >= cfg.grapple_min_hold_s
                and ts.eff_feet_y is not None
                and ts.eff_feet_y <= 360.0
                and ts.vy_px_s >= 350.0
            )
            hit_ground_abort = (
                hold_elapsed >= 0.06
                and ts.grounded
                and ts.eff_feet_y is not None
                and ts.eff_feet_y >= 520.0
                and (
                    (p.player.detected and ts.eff_feet_y >= 560.0)
                    or not self._has_cliff_in(p, -20.0, 140.0)
                )
            )
            if landing_obstacle is not None and ts.grounded and not ts.floor_contact:
                self._swing_waits_for_contact = True
            if landing_obstacle is not None or (
                self._swing_waits_for_contact
                and swing_platform
                and self._has_laser_in(p, -25.0, 16.0)
            ):
                hit_ground_abort = hold_elapsed >= 0.06 and ts.floor_contact
            release_for_landing = False
            if landing_obstacle is not None:
                # Release a shot still falling fast enough to touch down by the
                # next sample. Only a measured contact can consume the next tap.
                release_for_landing = (
                    hold_elapsed >= 0.12
                    and (ts.fast_fall_near_floor or ts.measured_floor_approach)
                    and landing_obstacle.bbox.x1 - self._ref_x > 16.0 + ts.vx_px_s * dt_step
                    and self._swing_jump_clears_tail(ts, landing_obstacle, dt_step)
                )
            handoff_hi = air_grapple_max + ts.vx_px_s * max(cfg.grapple_release_cooldown_s, 0.12) + 40.0
            chain_min_hold_s = min(target_hold_s, max(cfg.grapple_min_hold_s, 350.0 / ts.vx_px_s))
            hit_chain_handoff = (
                hold_elapsed >= chain_min_hold_s
                and any(cfg.grapple_min_dist_px <= ch.dist_px <= handoff_hi for ch in ts.valid_chandeliers)
                and not any(0.0 <= ch.dist_px < cfg.grapple_min_dist_px for ch in ts.valid_chandeliers)
            )
            baseline_release = (
                hit_max
                or hit_uncond_cap
                or hit_target_safe
                or hit_passed_safe
                or hit_ceiling_safe
                or hit_launched
                or hit_post_apex_fall
                or hit_ground_abort
                or release_for_landing
                or hit_chain_handoff
                or self._close_cliff_handoff(ts, hold_elapsed, dt_step)
            )
            if route_frame is not None and self._cliff_actions is not None:
                jump_ready_s = cfg.grapple_after_jump_min_s - (ts.t - self._jump_release_t)
                self._observe_cliff_actions(
                    route_frame, jump_ready_s,
                    baseline_hold_s=0.0 if baseline_release else chain_min_hold_s - hold_elapsed,
                )
            if not baseline_release and horizon is not None and self._lamp_planner is not None:
                try:
                    plan = self._lamp_planner.suggest(
                        ts, horizon, frame_s=dt_step, hold_s=hold_elapsed,
                        baseline_wait_s=chain_min_hold_s - hold_elapsed,
                        jump_ready_s=self._jump_release_t + cfg.grapple_after_jump_min_s - ts.t,
                    )
                except Exception:
                    self._lamp_planner.reset()
                    plan = LampPlan("baseline", "unknown", "planner_error")
                if plan is not None and plan.action == "release" and self._lamp_planning_active:
                    plan = replace(plan, applied=True)
                self._last_lamp_plan = plan
            rolling = self._last_cliff_action_plan
            rolling_shore = (
                not baseline_release and rolling is not None
                and rolling.actions[0].kind == "release" and rolling.actions[0].earliest_s == 0.0
                and rolling.actions[-1].kind == "land"
            )
            rolling_release = rolling_shore and self._lamp_planning_active and self._experimental_rolling_shore_release
            if rolling_shore:
                self._last_cliff_action_plan = replace(rolling, applied=rolling_release)
                self._last_cliff_plan = CliffPlan(
                    "release", "shore", "rolling_shore_release", applied=rolling_release,
                    target_px=rolling.actions[-1].target_px,
                )
            if baseline_release or rolling_release or (self._last_lamp_plan is not None and self._last_lamp_plan.applied):
                self._grapple_release_t = ts.t
                self._swing_waits_for_contact |= release_for_landing
                if release_for_landing and ts.measured_floor_approach:
                    self._measured_floor_release_t = ts.t
                self._latched_dist_jitter_px = self._sample_dist_jitter()
                if hit_ground_abort and landing_obstacle is None and not self._has_laser_in(p, -30.0, 50.0):
                    self._state = "IDLE"
                    self._last_land_t = ts.t
                    return ActionDecision(False, "IDLE", "grapple_release")
                self._state = "AIRBORNE"
                return ActionDecision(False, "AIRBORNE", "grapple_release")
            return ActionDecision(True, "GRAPPLING", "grapple_hold")

        # 3. Landed transition (keep AIRBORNE when directly over a laser)
        over_laser = self._has_laser_in(p, -30.0, 50.0)
        # After releasing on a measured descent, two coherent short
        # frames can confirm landing even if neither outline reaches the line.
        floor_contact = ts.floor_contact or (
            self._swing_waits_for_contact
            and 0.040 <= ts.t - self._measured_floor_release_t <= 0.115
            and 0.016 <= ts.floor_pose_age_s <= ts.t - self._measured_floor_release_t
        )
        swing_landing = (
            swing_platform and self._swing_waits_for_contact
            and (landing_obstacle is not None or not floor_contact)
        )
        dj = self._latched_dist_jitter_px
        obs_trigger = _clamp(
            ts.vx_px_s * cfg.obs_jump_ttc_s, cfg.obs_jump_min_px, cfg.obs_jump_max_px,
        ) + dj
        swing_jump_ready = False
        if landing_obstacle is not None and floor_contact:
            # Keep the usual launch timing when there is still room to confirm
            # landing. Take the first contact only if one more frame costs it.
            enter_s = (landing_obstacle.bbox.x1 - self._ref_x - 16.0) / ts.vx_px_s
            clearance_y = landing_obstacle.bbox.y1 + 2.0
            feet_at_entry, _ = predict_ballistic_y(
                ts.floor_y, _GROUND_JUMP_VY_PX_S, enter_s,
                cfg.gravity_px_s2, cfg.max_fall_vy_px_s,
            )
            feet_if_wait, _ = predict_ballistic_y(
                ts.floor_y, _GROUND_JUMP_VY_PX_S, enter_s - dt_step,
                cfg.gravity_px_s2, cfg.max_fall_vy_px_s,
            )
            normal_jump_due = (
                swing_landing and ts.grounded and not over_laser
                and landing_obstacle.bbox.x1 - self._ref_x <= obs_trigger
            )
            swing_jump_ready = (
                feet_at_entry <= clearance_y
                and (normal_jump_due or clearance_y < feet_if_wait)
                and self._swing_jump_clears_tail(ts, landing_obstacle)
            )
        if (
            self._state == "AIRBORNE"
            and ts.grounded
            and not over_laser
            and not swing_landing
            and (ts.t - self._last_jump_start_t) >= cfg.jump_cooldown_s
        ):
            self._state = "IDLE"
            self._last_land_t = ts.t
        elif (
            self._state == "IDLE"
            and not ts.grounded
            and ts.eff_feet_y is not None
            and ts.eff_feet_y < 470.0
        ):
            self._state = "AIRBORNE"

        # A follow-up shot over a laser must connect before the pull-up limit.
        laser_handoff = (
            not p.is_rush
            and not ts.grounded
            and over_laser
            and self._grapple_release_t > max(self._last_jump_start_t, self._last_land_t)
        )

        laser_window = (
            self._observe_laser_handoff(ts, holding=False)
            if horizon is not None and following_grapple else None
        )

        # 4. Airborne grapple check
        hook_ready_s = max(
            cfg.grapple_after_jump_min_s - (ts.t - self._jump_release_t),
            cfg.grapple_release_cooldown_s - (ts.t - self._grapple_release_t),
        )
        first_cliff_jump_t = (
            self._last_jump_start_t
            if self._state == "AIRBORNE" and self._last_jump_was_cliff and self._last_jump_start_t > self._last_land_t
            and not following_grapple and not over_laser
            else None
        )
        if route_frame is not None and self._cliff_actions is not None and not ts.grounded:
            self._observe_cliff_actions(
                route_frame, hook_ready_s, first_cliff_jump_t=first_cliff_jump_t,
                since_release_s=ts.t - self._grapple_release_t if following_grapple else None,
            )
        landing_plan = landing_target = None
        try:
            if landing_frame is not None and following_grapple and not swing_jump_ready:
                landing_plan, landing_target = self._cliff_route.landing_plan(landing_frame, hook_ready_s)
            if route_frame is not None and hook_ready_s > 0.0 and not ts.grounded:
                self._last_cliff_plan, _ = self._cliff_route.air_plan(route_frame, None, hook_ready_s)
            if landing_plan is not None:
                self._last_cliff_plan = landing_plan
        except Exception:
            self._reset_cliff_route(report_error=True)
            route_frame = landing_plan = landing_target = None
        terminal_relay = None
        if (
            self._cliff_actions is not None and landing_frame is not None
            and landing_plan is not None and landing_target is None
        ):
            try:
                terminal_relay = self._cliff_actions.terminal_relay(landing_frame, landing_plan, hook_ready_s)
            except Exception:
                self._cliff_actions = None
        if (
            not swing_jump_ready
            and (self._state == "AIRBORNE" or not ts.grounded)
            and (ts.t - self._jump_release_t) >= cfg.grapple_after_jump_min_s
            and (ts.t - self._grapple_release_t) >= cfg.grapple_release_cooldown_s
            and rush_aim_ok
        ):
            eff_min_player_y = (
                min(cfg.grapple_min_player_y, 270.0)
                if (not p.has_ground_under_player and eff_vy > 200.0)
                else cfg.grapple_min_player_y
            )
            eff_max_player_y = (
                max(cfg.grapple_max_player_y, 555.0)
                if not p.has_ground_under_player
                else cfg.grapple_max_player_y
            )
            height_ok = ts.eff_feet_y is None or (
                eff_min_player_y <= ts.eff_feet_y <= eff_max_player_y
            )
            if height_ok or (self._lamp_planning_active and (landing_target is not None or terminal_relay is not None)):
                emergency_catch = eff_vy > 600.0 or not p.has_ground_under_player
                eff_lo_jitter = min(0.0, dj) if emergency_catch else dj
                eff_hi_jitter = max(0.0, dj) if emergency_catch else dj
                lo_ch = cfg.grapple_min_dist_px + eff_lo_jitter
                hi_ch = air_grapple_max + eff_hi_jitter
                aimed_lamp = None
                if ts.eff_feet_y is None:
                    has_target_ch = not laser_handoff and any(
                        lo_ch <= ch.dist_px <= hi_ch for ch in ts.valid_chandeliers
                    )
                elif height_ok:
                    max_catch_y = (
                        max(cfg.grapple_safe_catch_y, 560.0)
                        if (
                            not p.has_ground_under_player
                            or self._has_cliff_in(p, -40.0, 260.0)
                            or self._has_laser_in(p, -30.0, 180.0)
                        )
                        else cfg.grapple_safe_catch_y
                    )
                    ray_hi = (
                        cfg.grapple_ray_max_dist_px
                        + max(0.0, ts.vx_px_s - cfg.default_vx_px_s) * 0.16
                        + eff_hi_jitter
                    )
                    ray_lo = (
                        min(lo_ch, max(35.0, 35.0 + eff_lo_jitter))
                        if (ts.eff_feet_y < 430.0 or not p.has_ground_under_player)
                        else lo_ch
                    )
                    in_window_emergency = (
                        (eff_vy > 600.0 and (ts.eff_feet_y + 0.12 * eff_vy) >= 510.0)
                        or (not p.has_ground_under_player and ts.eff_feet_y >= 450.0)
                    )
                    allow_ray_extend = (
                        eff_vy >= 300.0
                        and (ts.t - self._jump_release_t) >= 0.14
                    )
                    fast_fall_near_cliff = (
                        eff_vy >= 600.0
                        and not ts.grounded
                        and not p.is_rush
                        and (
                            not p.has_ground_under_player
                            or self._has_cliff_in(p, -40.0, min(260.0, ts.vx_px_s * 0.30))
                        )
                    )
                    # A fast fall can enter the hitbox after release even from high up.
                    # Check the moving hitbox for the entire claw flight and require room to pull up.
                    high_cap = 335.0 if ts.eff_feet_y < 355.0 else (385.0 if ts.eff_feet_y < 378.0 else math.inf)
                    eff_ray_hi = math.inf if fast_fall_near_cliff else min(ray_hi, high_cap)
                    eff_air_hi = min(hi_ch, high_cap)
                    emergency_hi = min(eff_air_hi, 325.0 + eff_hi_jitter)
                    ray_y = ts.eff_feet_y
                    if fast_fall_near_cliff and p.player.bbox is not None:
                        # The bbox center is steadier than its bottom during a somersault.
                        upright_feet_y = p.player.bbox.cy + 27.5
                        ray_y += _clamp(upright_feet_y - ray_y, -20.0, 20.0)

                    ray_max_catch_y = (
                        cfg.grapple_safe_catch_y if fast_fall_near_cliff or laser_handoff else max_catch_y
                    )
                    # The shield calibration also gives the visible claw's steeper angle.
                    # In a fast roll over a laser, use the player center to estimate the
                    # origin when the shallow ray passes below the lamp.
                    steep_ray_y = None
                    if laser_handoff and eff_vy >= 600.0 and p.player.bbox is not None:
                        steep_ray_y = ray_y + _clamp(p.player.bbox.cy + 27.5 - ray_y, -20.0, 20.0)
                    catch_top_ratio = 0.12 if fast_fall_near_cliff else 0.22
                    tap_near_apex = (
                        _GROUND_JUMP_VY_PX_S + cfg.gravity_px_s2 * (ts.t - self._last_jump_start_t) <= 400.0
                    )
                    near_cliff_apex = (
                        self._last_jump_was_cliff
                        and not p.is_rush
                        and not p.has_ground_under_player
                        and shield_dt is not None
                        and -700.0 <= (eff_vy if shield_vy is None else shield_vy) < 600.0
                        and tap_near_apex
                    )
                    # At the first lamp over the pit, a curled body box can
                    # put the ordinary ray on the wrong side of the lamp.
                    # Require three consecutive shield fits and the start of descent.
                    near_lamp_shield_aim = None
                    if (
                        self._jump_towards_cliff_lamp
                        and self._last_jump_start_t > self._last_land_t
                        and not following_grapple
                        and tap_near_apex
                        and not (p.is_rush or p.has_ground_under_player or ts.grounded or over_laser)
                        and shield_y is not None
                        and (p.player.bbox is None or abs(p.player.bbox.cy - shield_y) >= 24.0)
                        and shield_dt is not None
                        and prev_shield_vy is not None
                        and shield_aim_vy is not None
                        and shield_vy is not None
                        and 0.0 <= shield_aim_vy <= shield_vy < 600.0
                        and (prev_shield_vy < 0.0 or (prev_shield_y is not None and shield_y > prev_shield_y))
                        and abs(shield_vy - prev_shield_vy - cfg.gravity_px_s2 * shield_dt) * shield_dt <= 8.0
                    ):
                        near_lamp_shield_aim = self._shield_claw_origin_y(shield_y), (shield_aim_vy, shield_vy)
                    shield_ray_hi = (
                        max(base_grapple_max, ray_hi)
                        if shield_aim_vy is not None and shield_aim_vy >= 300.0
                        and (ts.t - self._jump_release_t) >= 0.14
                        else base_grapple_max
                    )
                    baseline_lamp = None
                    stayed_with_coins = False
                    lamp_after_touchdown = False
                    for ch in ts.valid_chandeliers:
                        if ts.eff_feet_y <= ch.anchor_y - 30.0 and ch.dist_px < 65.0 and eff_vy < 600.0:
                            continue
                        emergency_target = (
                            not laser_handoff and in_window_emergency and lo_ch <= ch.dist_px <= emergency_hi
                            and (not p.is_rush or verified_rush_fall)
                        )
                        if (
                            near_lamp_shield_aim is not None
                            and ray_lo <= ch.dist_px <= 0.85 * base_grapple_max
                            and ch.bbox.x1 > self._ref_x
                            and any(cl.x1 <= self._ref_x <= ch.anchor_x < cl.x2 for cl in p.cliffs)
                        ):
                            # With a sound shield track, use its ray even when
                            # the ordinary ray would authorize a late shot.
                            origin_y, vy_bounds = near_lamp_shield_aim
                            has_target_ch = all(
                                _ray_intercepts_chandelier(
                                    origin_y, vy, ts.vx_px_s, self._ref_x, ch, cfg,
                                    cfg.grapple_safe_catch_y, catch_top_ratio=0.30, claw_slope=_SHIELD_CLAW_SLOPE,
                                )
                                for vy in vy_bounds
                            )
                        elif near_cliff_apex and shield_y is not None and ch.dist_px > 0.85 * base_grapple_max:
                            # Use the independently observed arc for distant lamps. Give
                            # a newly observed shield one frame to establish its velocity.
                            shield_ray_y = self._shield_claw_origin_y(shield_y)
                            has_target_ch = (
                                shield_aim_vy is not None
                                and ch.dist_px <= shield_ray_hi
                                and _ray_intercepts_chandelier(
                                    shield_ray_y, shield_aim_vy, ts.vx_px_s, self._ref_x, ch, cfg,
                                    cfg.grapple_safe_catch_y, catch_top_ratio=0.30, claw_slope=_SHIELD_CLAW_SLOPE,
                                )
                            )
                        else:
                            has_target_ch = (
                                emergency_target
                                or (
                                    (
                                        ray_lo <= ch.dist_px <= eff_air_hi
                                        or (allow_ray_extend and eff_air_hi < ch.dist_px <= eff_ray_hi)
                                    )
                                    and _ray_intercepts_chandelier(
                                        ray_y,
                                        eff_vy,
                                        ts.vx_px_s,
                                        self._ref_x,
                                        ch,
                                        cfg,
                                        ray_max_catch_y,
                                        catch_top_ratio=catch_top_ratio,
                                    )
                                )
                                or (
                                    steep_ray_y is not None
                                    and cfg.grapple_min_dist_px <= ch.dist_px <= eff_air_hi
                                    and _ray_intercepts_chandelier(
                                        steep_ray_y, eff_vy, ts.vx_px_s, self._ref_x, ch, cfg,
                                        ray_max_catch_y, claw_slope=_SHIELD_CLAW_SLOPE,
                                    )
                                )
                            )
                        if has_target_ch:
                            if baseline_lamp is None:
                                baseline_lamp = ch
                            if rush_phase is not None and not rush_planner.allows_lamp(rush_phase, ch, rush_coin_band):
                                continue
                            if rush_coin_band == "letters" and not emergency_target:
                                stayed_with_coins = True
                                continue
                            if emergency_target and rush_touchdown_s is not None and rush_phase is not None:
                                try:
                                    too_late = rush_planner.lamp_after_touchdown(
                                        ts, rush_phase, ch, cfg, rush_touchdown_s, dt,
                                    )
                                except Exception:
                                    # Keep the existing aim if the optional lamp estimate fails.
                                    rush_touchdown_s = None
                                else:
                                    if too_late:
                                        lamp_after_touchdown = True
                                        continue
                            aimed_lamp = ch
                            break
                    if rush_phase is not None and baseline_lamp is not None and aimed_lamp is None:
                        reason = "phase_stay_with_coins" if stayed_with_coins else "phase_lamp_conflict"
                        if lamp_after_touchdown:
                            reason = "phase_lamp_after_touchdown"
                        self._last_rush_plan = RushPlan.from_phase(
                            rush_phase, "wait", reason, applied=self._rush_planning_active,
                        )
                    if not self._rush_planning_active:
                        aimed_lamp = baseline_lamp
                    has_target_ch = aimed_lamp is not None
                else:
                    has_target_ch = False
                route_wait_suggested = False
                relay_wait = None
                route_target = None
                if route_frame is not None and height_ok:
                    try:
                        plan, target = self._cliff_route.air_plan(route_frame, aimed_lamp, hook_ready_s)
                        if (
                            target is not None and not has_target_ch
                            and first_cliff_jump_t is not None
                            and self._cliff_route.first_hook_ascent_conflict(route_frame, first_cliff_jump_t)
                        ):
                            plan = replace(
                                plan, action="wait", reason="first_hook_ascent_conflict",
                                window_start_s=None, window_end_s=None,
                            )
                            target = None
                    except Exception:
                        self._reset_cliff_route(report_error=True)
                        route_frame = landing_plan = landing_target = None
                    else:
                        self._last_cliff_plan = plan
                        route_wait_suggested = plan is not None and plan.action == "wait" and has_target_ch
                        if not has_target_ch:
                            route_target = target

                # Select the same recommendation in both modes before
                # deciding whether it may affect the key on this frame.
                if landing_plan is not None and route_target is None and not route_wait_suggested:
                    self._last_cliff_plan = landing_plan
                    if not has_target_ch:
                        route_target = landing_target

                if (
                    route_target is None and landing_plan is None and not route_wait_suggested
                    and not laser_handoff and not over_laser and height_ok
                    and self._state == "AIRBORNE" and self._falling_relay is not None
                    and (self._last_cliff_plan is None or self._last_cliff_plan.reason != "planner_error")
                ):
                    try:
                        descent = None
                        if ts.eff_feet_y is not None and (
                            self._last_cliff_plan is None or self._last_cliff_plan.action == "baseline"
                        ):
                            descent = self._falling_relay.recheck_descent(
                                ts, aimed_lamp, emergency_hi, can_defer=fast_fall_near_cliff,
                            )
                        if descent is not None:
                            self._last_cliff_plan, route_target, relay_wait = descent
                            route_wait_suggested = relay_wait is not None
                        elif not has_target_ch:
                            relay = self._falling_relay.rechecked_hook(ts) or self._falling_relay.plan(ts)
                            if relay is not None:
                                self._last_cliff_plan, route_target = relay
                        elif (
                            aimed_lamp is not None and fast_fall_near_cliff and aimed_lamp.dist_px > emergency_hi
                            and (self._last_cliff_plan is None or self._last_cliff_plan.action == "baseline")
                        ):
                            wait = self._falling_relay.recheck_drop(ts, aimed_lamp)
                            if wait is not None:
                                self._last_cliff_plan, relay_wait = wait
                                route_wait_suggested = True
                    except Exception:
                        self._reset_cliff_route(report_error=True)

                if (
                    terminal_relay is not None and landing_plan is not None
                    and route_target is None and not has_target_ch and not route_wait_suggested
                ):
                    action_plan, target, relay_reason = terminal_relay
                    self._last_cliff_action_plan = action_plan
                    self._last_cliff_plan = replace(
                        landing_plan, action="hook", route="relay", reason=relay_reason,
                        target_px=target.dist_px, window_start_s=0.0, window_end_s=0.0,
                    )
                    route_target = target

                history_wait = None
                wide_relay_wait = False
                flight_t = max(self._last_jump_start_t, self._grapple_release_t)
                can_defer_hook = flight_t > max(self._last_land_t, self._hook_wait_flight_t)
                ordinary_hook = self._last_cliff_plan
                if (
                    self._cliff_actions is not None and route_frame is not None and aimed_lamp is not None
                    and self._state == "AIRBORNE" and not over_laser and not laser_handoff
                    and terminal_relay is None and landing_plan is None
                    and route_target is None and not route_wait_suggested
                    and can_defer_hook
                    and ordinary_hook is not None and ordinary_hook.reason == "hook_window_open"
                    and (first_cliff_jump_t is None
                         or not self._cliff_route.first_hook_ascent_conflict(route_frame, first_cliff_jump_t))
                ):
                    try:
                        history_wait = self._cliff_actions.historical_hook_wait(
                            route_frame, aimed_lamp, ts.t - self._grapple_release_t if following_grapple else None,
                        )
                    except Exception:
                        self._cliff_actions = None
                    if history_wait is not None:
                        self._last_cliff_plan = history_wait
                        route_wait_suggested = True

                if (
                    self._wide_relay is not None and route_frame is not None and height_ok
                    and self._state == "AIRBORNE" and following_grapple and not laser_handoff and not over_laser
                    and not (ts.grounded or p.player.on_ground or p.has_ground_under_player or p.obstacles)
                    and terminal_relay is None and landing_plan is None
                    and route_target is None and not route_wait_suggested
                    and (
                        self._last_cliff_plan is None
                        or self._last_cliff_plan.route != "shore"
                        and self._last_cliff_plan.reason not in (
                            "planner_error", "keep_ordinary_hook", "ordinary_hook_available",
                            "hook_window_open",
                        )
                    )
                    and (self._last_cliff_action_plan is None or self._last_cliff_action_plan.actions[-1].kind != "land")
                    and not (aimed_lamp is not None and in_window_emergency and lo_ch <= aimed_lamp.dist_px <= emergency_hi)
                ):
                    proposed = self._wide_relay.consider(
                        ts, aimed_lamp, self._grapple_release_t,
                        can_defer=can_defer_hook,
                    )
                    if proposed is not None:
                        action, lamp, wait_s = proposed
                        self._last_cliff_plan = CliffPlan(
                            action, "relay", "wide_relay_wait" if action == "wait" else "wide_relay_rechecked_hook",
                            target_px=lamp.dist_px, speed_px_s=route_frame.forecast.speed_px_s, speed_trusted=True,
                            window_start_s=wait_s, window_end_s=wait_s, observed_lamps=route_frame.forecast.observed_lamps,
                        )
                        if action == "wait":
                            wide_relay_wait = True
                            route_wait_suggested = True
                        elif not has_target_ch:
                            route_target = lamp

                route_wait = self._lamp_planning_active and route_wait_suggested
                added_hook = self._lamp_planning_active and route_target is not None and not has_target_ch
                if added_hook:
                    aimed_lamp, has_target_ch = route_target, True
                added_laser_hook = False
                if laser_handoff and laser_window is not None and not has_target_ch and self._last_cliff_plan is None:
                    self._last_cliff_plan, target = laser_window
                    if self._lamp_planning_active and self._reset_laser_handoff():
                        aimed_lamp, has_target_ch = target, True
                        added_laser_hook = added_hook = True
                if has_target_ch or route_wait:
                    worth = (
                        p.is_rush
                        or self._has_laser_in(p, -50.0, 280.0)
                        or self._has_cliff_in(p, -50.0, 280.0)
                        or any(
                            c.kind in ("blueprint", "chocolate") and (c.bbox.cx - self._ref_x) >= -20.0
                            for c in p.collectibles
                        )
                        or sum(1 for c in p.collectibles if (c.bbox.cx - self._ref_x) >= -20.0) >= 3
                    )
                    if worth and route_wait:
                        if history_wait is not None or wide_relay_wait:
                            self._hook_wait_flight_t = flight_t
                        if has_target_ch:
                            self._last_cliff_plan = replace(self._last_cliff_plan, applied=True)
                        if relay_wait is not None:
                            self._falling_relay.arm_recheck(relay_wait)
                    if worth and has_target_ch and not route_wait:
                        if added_hook:
                            self._last_cliff_plan = replace(self._last_cliff_plan, applied=True)
                            if terminal_relay is not None and self._last_cliff_action_plan is terminal_relay[0]:
                                self._last_cliff_action_plan = replace(terminal_relay[0], applied=True)
                        self._state = "GRAPPLING"
                        self._grapple_start_t = ts.t
                        self._swing_waits_for_contact = False
                        self._measured_floor_release_t = -math.inf
                        self._close_cliff_shot_dist = (
                            aimed_lamp.dist_px
                            if aimed_lamp is not None
                            and not p.is_rush
                            and not p.has_ground_under_player
                            and aimed_lamp.dist_px < cfg.grapple_min_dist_px
                            and self._grapple_release_t > max(self._last_jump_start_t, self._last_land_t)
                            else None
                        )
                        self._latched_hold_jitter_s = self._sample_hold_jitter()
                        if horizon is not None and self._laser_handoff is not None and not added_laser_hook:
                            try:
                                self._laser_handoff.record_hook(
                                    ts, aimed_lamp, jump_t=self._last_jump_start_t, after_grapple=following_grapple,
                                )
                            except Exception:
                                self._disable_laser_handoff()
                        if self._wide_relay is not None:
                            self._wide_relay.record_hook(ts, aimed_lamp, eff_vy, following=following_grapple)
                        if self._cliff_actions is not None:
                            self._cliff_actions.start_hold(ts, aimed_lamp, eff_vy)
                        if self._lamp_planner is not None:
                            self._lamp_planner.start_hold(ts, aimed_lamp, eff_vy)
                        return ActionDecision(True, "GRAPPLING", "grapple_chandelier")

        # 5. Ground / edge jump check (never override AIRBORNE over a laser)
        urgent_cliff_edge = bool(
            p.player.detected
            and p.has_ground_under_player
            and p.next_cliff_dist_px is not None
            and 0.0 <= p.next_cliff_dist_px <= 45.0
            and ts.eff_feet_y is not None
            and (
                ts.eff_feet_y >= 555.0
                or (ts.eff_feet_y >= 520.0 and abs(ts.vy_px_s) <= 250.0)
            )
        )
        if (
            (self._state == "IDLE" or ts.grounded or urgent_cliff_edge or swing_jump_ready)
            and (swing_jump_ready or not (self._state == "AIRBORNE" and over_laser))
            and (ts.t - self._last_jump_start_t) >= cfg.jump_cooldown_s
        ):
            cliff_trigger = _clamp(
                ts.vx_px_s * cfg.cliff_jump_ttc_s,
                cfg.cliff_jump_min_px,
                cfg.cliff_jump_max_px,
            ) + dj
            ch_lead = ts.vx_px_s * cfg.grapple_approach_lead_s

            post_land_ok = (ts.t - self._last_land_t) >= 0.22
            rush_post_land_ok = (ts.t - self._last_land_t) >= 0.10
            reason: str | None = None
            pickup_target: Collectible | None = None
            if p.is_rush:
                feet_y = ts.eff_feet_y
                if not ts.grounded or feet_y is None or not p.player.detected:
                    return ActionDecision(False, self._state, "hold_none")
                lamps = () if p.rush_ending else ts.valid_chandeliers
                if self._experimental_rush_routing and self._rush_coin_jump(ts, lamps):
                    reason = "jump_rush_coins"
                elif any(
                    (cfg.grapple_min_dist_px + ch_lead + dj)
                    <= ch.dist_px
                    <= (base_grapple_max + ch_lead + dj)
                    for ch in lamps
                ):
                    reason = "jump_rush_chandelier"
                elif (
                    not self._experimental_rush_routing
                    and rush_post_land_ok
                    and not any(120.0 <= ch.dist_px <= 420.0 for ch in lamps)
                    and any(
                        c.kind in ("gold_coin", "silver_coin")
                        and 345.0 <= c.bbox.cy < 495.0
                        and 30.0 <= (c.bbox.cx - self._ref_x) <= 200.0
                        for c in p.collectibles
                    )
                ):
                    reason = "jump_rush_coins"
                if (
                    reason == "jump_rush_chandelier" and not rush_post_land_ok
                    and self._last_jump_start_t != -math.inf
                    and rush_planner is not None and rush_phase is not None
                    and rush_planner.needs_ground_confirmation(ts)
                ):
                    self._last_rush_plan = RushPlan.from_phase(
                        rush_phase, "wait", "phase_confirm_touchdown", applied=self._rush_planning_active,
                    )
                    if self._rush_planning_active:
                        reason = None
                elif rush_planner is not None and p.has_ground_under_player and rush_post_land_ok:
                    plan = rush_planner.ground_plan(
                        ts, rush_phase, first_jump=self._last_jump_start_t == -math.inf,
                        coin_band=rush_coin_band,
                    )
                    if plan is not None:
                        planned_reason = reason
                        if plan.action == "wait":
                            planned_reason = None
                        elif plan.action == "jump" and reason is None:
                            # Use the existing RUSH lamp approach event for offline consumers.
                            planned_reason = "jump_rush_chandelier"
                        if self._rush_planning_active and planned_reason != reason:
                            self._last_rush_plan = replace(plan, applied=True)
                            reason = planned_reason
                        else:
                            self._last_rush_plan = plan
            elif swing_landing or swing_jump_ready or self._has_obstacle_in(p, -10.0, obs_trigger):
                if not swing_landing or swing_jump_ready:
                    reason = "jump_obstacle"
            elif p.next_cliff_dist_px is not None and 0.0 <= p.next_cliff_dist_px <= cliff_trigger:
                reason = "jump_cliff"
            elif not p.has_ground_under_player and ts.eff_feet_y is not None and ts.eff_feet_y >= 485.0:
                reason = "jump_edge"
            elif (
                any(
                    (cfg.grapple_min_dist_px + ch_lead + dj)
                    <= ch.dist_px
                    <= (base_grapple_max + ch_lead + dj)
                    for ch in ts.valid_chandeliers
                )
                and (
                    self._has_laser_in(p, 0.0, 380.0)
                    or self._has_cliff_in(p, 0.0, 380.0)
                    or (
                        post_land_ok
                        and (
                            any(
                                c.kind in ("blueprint", "chocolate")
                                and c.bbox.cy < 365.0
                                and 0.0 <= (c.bbox.cx - self._ref_x) <= 460.0
                                for c in p.collectibles
                            )
                            or sum(
                                1
                                for c in p.collectibles
                                if c.kind == "gold_coin"
                                and c.bbox.cy < 320.0
                                and 0.0 <= (c.bbox.cx - self._ref_x) <= 460.0
                            )
                            >= 4
                        )
                    )
                )
                and not self._has_obstacle_in(p, -10.0, 60.0)
            ):
                reason = "jump_for_chandelier"

            if reason is None and not p.is_rush and not swing_landing:
                reason, pickup_target = self._pickup_jump(ts, dt_step, obs_trigger, cliff_trigger)

            if route_frame is not None and self._cliff_actions is not None and reason in (
                None, "jump_cliff", "jump_for_chandelier",
            ):
                self._observe_cliff_actions(
                    route_frame, hook_ready_s, cliff_trigger=cliff_trigger,
                )
            if route_frame is not None and not urgent_cliff_edge and not swing_landing and not swing_jump_ready:
                try:
                    plan = self._cliff_route.ground_plan(route_frame, reason, cliff_trigger, hook_ready_s)
                except Exception:
                    self._reset_cliff_route(report_error=True)
                else:
                    if plan is not None:
                        self._last_cliff_plan = plan
                        if self._lamp_planning_active and plan.action == "jump" and reason is None:
                            reason = "jump_cliff" if plan.route == "skip" else "jump_for_chandelier"
                            self._last_cliff_plan = replace(plan, applied=True)
                        elif self._lamp_planning_active and plan.action == "wait" and reason == "jump_for_chandelier":
                            reason = None
                            self._last_cliff_plan = replace(plan, applied=True)

            if reason is not None:
                self._flat_pickup_wait = None
                tap_dur = self._sample_tap_duration()
                self._state = "JUMP_TAP"
                self._last_jump_start_t = ts.t
                self._measured_floor_release_t = -math.inf
                self._last_jump_was_cliff = reason == "jump_cliff"
                apex_s, _ = self._tap_arc_times()
                self._jump_towards_cliff_lamp = (
                    reason == "jump_for_chandelier"
                    and p.has_ground_under_player
                    and any(self._ref_x < cl.x1 <= self._ref_x + ts.vx_px_s * apex_s for cl in p.cliffs)
                )
                self._tap_release_t = ts.t + tap_dur
                return ActionDecision(True, "JUMP_TAP", reason, pickup_target=pickup_target)

        return ActionDecision(False, self._state, "hold_none")
