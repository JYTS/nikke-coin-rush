"""Non-blocking rule-based decision state machine for MADE IN RUSH."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from coinrush.bot.config import BotConfig
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.vision.types import Chandelier, FramePerception, GameState


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _overlaps_rel(x1: int, x2: int, ref_x: int, lo: float, hi: float) -> bool:
    return x2 >= (ref_x + lo) and x1 <= (ref_x + hi)


def _ray_intercepts_chandelier(
    y0: float,
    vy0: float,
    vx: float,
    ref_x: float,
    ch: Chandelier,
    cfg: BotConfig,
    max_catch_y: float,
    *,
    catch_top_ratio: float = 0.22,
) -> bool:
    """Simulate the 45-degree claw trajectory and return True on safe chandelier intercept."""
    x_hand = float(ref_x) + cfg.grapple_hand_dx_px
    ch_w = max(40.0, float(ch.bbox.x2 - ch.bbox.x1))
    ch_h = max(40.0, float(ch.bbox.y2 - ch.bbox.y1))
    y_catch_lo = float(ch.bbox.y1) + catch_top_ratio * ch_h
    y_catch_hi = float(ch.bbox.y1) + 0.64 * ch_h
    x_pad_l = 0.10 * ch_w
    x_pad_r = 0.12 * ch_w
    step_s = 0.005
    t = cfg.grapple_input_lag_s + step_s
    while t <= 0.170001:
        y_feet, _ = predict_ballistic_y(
            y0,
            vy0,
            t,
            cfg.gravity_px_s2,
            cfg.max_fall_vy_px_s,
        )
        if y_feet > max_catch_y:
            return False
        x_claw = x_hand + cfg.grapple_claw_vx_px_s * (t - cfg.grapple_input_lag_s)
        y_claw = (y_feet - cfg.grapple_hand_dy_px) - (x_claw - x_hand)
        if y_catch_lo <= y_claw <= y_catch_hi:
            cx1 = float(ch.bbox.x1) - vx * t
            cx2 = float(ch.bbox.x2) - vx * t
            if (cx1 + x_pad_l) <= x_claw <= (cx2 - x_pad_r):
                return True
        t += step_s
    return False


@dataclass(frozen=True)
class ActionDecision:
    desired_space_down: bool
    state: str
    reason: str


class BotPolicy:
    """Tick-driven state machine outputting desired SPACE state with latched jitter."""

    def __init__(
        self,
        bot_cfg: BotConfig | None = None,
        ref_player_x: int = 445,
        rng: random.Random | None = None,
    ) -> None:
        self._cfg = bot_cfg if bot_cfg is not None else BotConfig()
        self._ref_x = int(ref_player_x)
        self._rng = rng if rng is not None else random.Random()
        self.reset()

    def reset(self) -> None:
        self._state = "IDLE"
        self._last_jump_start_t = -math.inf
        self._tap_release_t = -math.inf
        self._jump_release_t = -math.inf
        self._grapple_start_t = -math.inf
        self._grapple_release_t = -math.inf
        self._last_land_t = -math.inf
        self._prev_ts_t: float | None = None
        self._latched_hold_jitter_s = 0.0
        self._latched_dist_jitter_px = self._sample_dist_jitter()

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

    def step(self, ts: TrackedState) -> ActionDecision:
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

        # 2. Active chandelier grapple hold
        if self._state == "GRAPPLING":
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
            handoff_hi = air_grapple_max + ts.vx_px_s * max(cfg.grapple_release_cooldown_s, 0.12) + 40.0
            chain_min_hold_s = min(target_hold_s, max(cfg.grapple_min_hold_s, 350.0 / ts.vx_px_s))
            hit_chain_handoff = (
                hold_elapsed >= chain_min_hold_s
                and any(cfg.grapple_min_dist_px <= ch.dist_px <= handoff_hi for ch in ts.valid_chandeliers)
                and not any(0.0 <= ch.dist_px < cfg.grapple_min_dist_px for ch in ts.valid_chandeliers)
            )
            if (
                hit_max
                or hit_uncond_cap
                or hit_target_safe
                or hit_passed_safe
                or hit_ceiling_safe
                or hit_launched
                or hit_post_apex_fall
                or hit_ground_abort
                or hit_chain_handoff
            ):
                self._grapple_release_t = ts.t
                self._latched_dist_jitter_px = self._sample_dist_jitter()
                if hit_ground_abort and not self._has_laser_in(p, -30.0, 50.0):
                    self._state = "IDLE"
                    self._last_land_t = ts.t
                    return ActionDecision(False, "IDLE", "grapple_release")
                self._state = "AIRBORNE"
                return ActionDecision(False, "AIRBORNE", "grapple_release")
            return ActionDecision(True, "GRAPPLING", "grapple_hold")

        # 3. Landed transition (keep AIRBORNE when directly over a laser)
        over_laser = self._has_laser_in(p, -30.0, 50.0)
        if (
            self._state == "AIRBORNE"
            and ts.grounded
            and not over_laser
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

        dj = self._latched_dist_jitter_px

        # 4. Airborne grapple check
        if (
            (self._state == "AIRBORNE" or not ts.grounded)
            and (ts.t - self._jump_release_t) >= cfg.grapple_after_jump_min_s
            and (ts.t - self._grapple_release_t) >= cfg.grapple_release_cooldown_s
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
            if height_ok:
                emergency_catch = eff_vy > 600.0 or not p.has_ground_under_player
                eff_lo_jitter = min(0.0, dj) if emergency_catch else dj
                eff_hi_jitter = max(0.0, dj) if emergency_catch else dj
                lo_ch = cfg.grapple_min_dist_px + eff_lo_jitter
                hi_ch = air_grapple_max + eff_hi_jitter
                if ts.eff_feet_y is None:
                    has_target_ch = any(lo_ch <= ch.dist_px <= hi_ch for ch in ts.valid_chandeliers)
                else:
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

                    ray_max_catch_y = cfg.grapple_safe_catch_y if fast_fall_near_cliff else max_catch_y
                    catch_top_ratio = 0.12 if fast_fall_near_cliff else 0.22
                    has_target_ch = any(
                        not (ts.eff_feet_y <= ch.anchor_y - 30.0 and ch.dist_px < 65.0 and eff_vy < 600.0)
                        and (
                            (in_window_emergency and lo_ch <= ch.dist_px <= emergency_hi)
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
                        )
                        for ch in ts.valid_chandeliers
                    )
                if has_target_ch:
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
                    if worth:
                        self._state = "GRAPPLING"
                        self._grapple_start_t = ts.t
                        self._latched_hold_jitter_s = self._sample_hold_jitter()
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
            (self._state == "IDLE" or ts.grounded or urgent_cliff_edge)
            and not (self._state == "AIRBORNE" and over_laser)
            and (ts.t - self._last_jump_start_t) >= cfg.jump_cooldown_s
        ):
            obs_trigger = _clamp(
                ts.vx_px_s * cfg.obs_jump_ttc_s,
                cfg.obs_jump_min_px,
                cfg.obs_jump_max_px,
            ) + dj
            cliff_trigger = _clamp(
                ts.vx_px_s * cfg.cliff_jump_ttc_s,
                cfg.cliff_jump_min_px,
                cfg.cliff_jump_max_px,
            ) + dj
            ch_lead = ts.vx_px_s * cfg.grapple_approach_lead_s

            post_land_ok = (ts.t - self._last_land_t) >= 0.22
            vital_post_land_ok = (ts.t - self._last_land_t) >= 0.08
            rush_post_land_ok = (ts.t - self._last_land_t) >= 0.10
            reason: str | None = None
            if p.is_rush:
                if any(
                    (cfg.grapple_min_dist_px + ch_lead + dj)
                    <= ch.dist_px
                    <= (base_grapple_max + ch_lead + dj)
                    for ch in ts.valid_chandeliers
                ):
                    reason = "jump_rush_chandelier"
                elif (
                    ts.grounded
                    and rush_post_land_ok
                    and not any(120.0 <= ch.dist_px <= 420.0 for ch in ts.valid_chandeliers)
                    and any(
                        c.kind in ("gold_coin", "silver_coin")
                        and 345.0 <= c.bbox.cy < 495.0
                        and 30.0 <= (c.bbox.cx - self._ref_x) <= 200.0
                        for c in p.collectibles
                    )
                ):
                    reason = "jump_rush_coins"
            elif self._has_obstacle_in(p, -10.0, obs_trigger):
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

            if reason is None and not p.is_rush and cfg.jump_for_pickups and ts.grounded:
                eff_pickup_max = cfg.pickup_max_px + max(0.0, ts.vx_px_s - cfg.default_vx_px_s) * 0.16
                has_vital_pickup = vital_post_land_ok and any(
                    c.kind in ("chocolate", "blueprint")
                    and 345.0 <= c.bbox.cy < cfg.pickup_max_cy
                    and cfg.pickup_min_px <= (c.bbox.cx - self._ref_x) <= eff_pickup_max
                    for c in p.collectibles
                )
                if (
                    has_vital_pickup
                    and not self._has_obstacle_in(p, -10.0, 190.0)
                    and not self._has_cliff_in(p, 0.0, 190.0)
                ):
                    reason = "jump_pickup"
                elif post_land_ok:
                    has_safe_pickup = any(
                        c.kind in ("shield", "magnet")
                        and 345.0 <= c.bbox.cy < cfg.pickup_max_cy
                        and cfg.pickup_min_px <= (c.bbox.cx - self._ref_x) <= eff_pickup_max
                        for c in p.collectibles
                    )
                    if (
                        has_safe_pickup
                        and not self._has_obstacle_in(p, 0.0, cfg.pickup_clear_ahead_px)
                        and not self._has_cliff_in(p, 0.0, cfg.pickup_clear_ahead_px)
                    ):
                        reason = "jump_pickup"

            if (
                reason is None
                and not p.is_rush
                and cfg.jump_for_safe_coins
                and p.has_ground_under_player
                and ts.grounded
                and post_land_ok
            ):
                elev_coins = sum(
                    1
                    for c in p.collectibles
                    if c.kind in ("gold_coin", "silver_coin")
                    and 345.0 <= c.bbox.cy < 485.0
                    and 50.0 <= (c.bbox.cx - self._ref_x) <= 155.0
                )
                if (
                    elev_coins >= 2
                    and not self._has_obstacle_in(p, -10.0, cfg.coin_jump_clear_ahead_px)
                    and not self._has_cliff_in(p, -10.0, cfg.coin_jump_clear_ahead_px)
                    and not any(120.0 <= ch.dist_px <= 480.0 for ch in ts.valid_chandeliers)
                ):
                    reason = "jump_safe_coins"

            if reason is not None:
                tap_dur = self._sample_tap_duration()
                self._state = "JUMP_TAP"
                self._last_jump_start_t = ts.t
                self._tap_release_t = ts.t + tap_dur
                return ActionDecision(True, "JUMP_TAP", reason)

        return ActionDecision(False, self._state, "hold_none")
