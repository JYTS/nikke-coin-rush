"""Conservative release timing from observed swing motion and cliff geometry."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from coinrush.bot.config import BotConfig
from coinrush.bot.lamp_layout import _LAMP_WIDTH
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.vision.types import Chandelier, GameState

if TYPE_CHECKING:
    from coinrush.bot.lamp_horizon import LampHorizon


_CENTER_TO_FEET_PX = 27.5
_RELEASE_HORIZON_S = 0.310
_FAR_RELEASE_HORIZON_S = 0.425
_HELD_LAMP_TAIL_PX = 100.0
_POSE_PAD_PX = 6.0
_SCROLL_PAD_RATIO = 0.035
_MIN_LAMP_SEPARATION_PX = 105.0
_TEMPLATE_MEMORY_S = 0.18
_TEMPLATE_POSITION_PAD_PX = 35.0


@dataclass(frozen=True)
class LampPlan:
    action: str
    route: str
    reason: str
    applied: bool = False
    target_px: float | None = None
    wait_s: float | None = None
    expected_px: tuple[float, float] | None = None
    template_support: int = 0


@dataclass(frozen=True)
class _Pose:
    t: float
    center_y: float
    center_x: float
    scroll: float


@dataclass(frozen=True)
class _TemplateHint:
    spacing: tuple[float, float]
    support: int
    first_px: float
    hint_t: float
    last_t: float
    edge_x: int
    lamp_count: int


@dataclass(frozen=True)
class _Window:
    possible: bool = False
    reliable: bool = False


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
    claw_slope: float = 1.0,
) -> bool:
    """Project the claw against the moving chandelier and the safe catch height."""
    return _ray_chandelier_contact(
        y0, vy0, vx, ref_x, ch, cfg, max_catch_y,
        catch_top_ratio=catch_top_ratio, claw_slope=claw_slope,
    ) is not None


def _ray_chandelier_contact(
    y0: float,
    vy0: float,
    vx: float,
    ref_x: float,
    ch: Chandelier,
    cfg: BotConfig,
    max_catch_y: float,
    *,
    catch_top_ratio: float = 0.22,
    claw_slope: float = 1.0,
    inset_px: float = 0.0,
) -> float | None:
    """Return the first sampled contact with the requested clearance."""
    x_hand = float(ref_x) + cfg.grapple_hand_dx_px
    ch_w = max(40.0, float(ch.bbox.x2 - ch.bbox.x1))
    ch_h = max(40.0, float(ch.bbox.y2 - ch.bbox.y1))
    y_catch_lo = float(ch.bbox.y1) + catch_top_ratio * ch_h + inset_px
    y_catch_hi = float(ch.bbox.y1) + 0.64 * ch_h - inset_px
    x_pad_l = 0.10 * ch_w + inset_px
    x_pad_r = 0.12 * ch_w + inset_px
    step_s = 0.005
    t = cfg.grapple_input_lag_s + step_s
    while t <= 0.170001:
        y_feet, _ = predict_ballistic_y(y0, vy0, t, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
        if y_feet > max_catch_y:
            return None
        x_claw = x_hand + cfg.grapple_claw_vx_px_s * (t - cfg.grapple_input_lag_s)
        cx1 = float(ch.bbox.x1) - vx * t
        cx2 = float(ch.bbox.x2) - vx * t
        if x_claw > cx2 - x_pad_r and vx + cfg.grapple_claw_vx_px_s > 0.0:
            # The claw and lamp only move farther apart after passing this edge.
            return None
        if cx1 + x_pad_l <= x_claw <= cx2 - x_pad_r:
            y_claw = (y_feet - cfg.grapple_hand_dy_px) - claw_slope * (x_claw - x_hand)
            if y_catch_lo <= y_claw <= y_catch_hi:
                return t
        t += step_s
    return None


def _release_pose(center_y: float, t: float, height_based: bool) -> tuple[float, float]:
    # Short-term fits from docs/LAMP_LAYOUTS.md. The center-to-feet offset
    # matches the upright estimate in the ordinary post-grapple aim.
    if height_based:
        launch = math.sqrt(7000.0 * max(0.0, center_y - 235.0))
        gravity = 3500.0
    else:
        launch, gravity = 680.0, 5000.0
    y = center_y - launch * t + 0.5 * gravity * t * t
    return max(210.0, y) + _CENTER_TO_FEET_PX, -launch + gravity * t


def _trusted_pose(ts: TrackedState, ref_x: int) -> _Pose | None:
    p = ts.perception
    box = p.player.bbox
    if (
        not p.player.detected or box is None or ts.eff_feet_y is None
        or not 16 <= box.w <= 84 or not 23 <= box.h <= 89
        or abs(box.cx - ref_x) > 60.0 or not 205.0 <= box.cy <= 480.0
        or not abs(box.cy + _CENTER_TO_FEET_PX - ts.eff_feet_y) < 36.0
    ):
        return None
    return _Pose(ts.t, box.cy, box.cx, ts.vx_px_s)


class LampPlanner:
    """Track evidence for one hold and compare its release options."""

    def __init__(self, cfg: BotConfig, ref_x: int) -> None:
        self._cfg = cfg
        self._ref_x = ref_x
        self._poses: deque[_Pose] = deque(maxlen=16)
        self.reset()

    def reset(self) -> None:
        self._clear_hold_samples()
        self._shot: tuple[float, float, float, float] | None = None

    def _clear_hold_samples(self) -> None:
        self._poses.clear()
        self._template_hint: _TemplateHint | None = None

    def start_hold(self, ts: TrackedState, aimed_lamp: Chandelier | None, aim_vy: float) -> None:
        self.reset()
        if aimed_lamp is not None and ts.eff_feet_y is not None:
            self._shot = ts.eff_feet_y, aim_vy, ts.vx_px_s, aimed_lamp.dist_px

    def suggest(
        self,
        ts: TrackedState,
        horizon: LampHorizon,
        *,
        frame_s: float,
        hold_s: float,
        baseline_wait_s: float,
        jump_ready_s: float,
    ) -> LampPlan | None:
        cfg = self._cfg
        p = ts.perception
        if (
            p.state != GameState.PLAYING or p.is_transition or p.is_rush or p.rush_ending
            or p.has_ground_under_player or ts.grounded or p.obstacles
            or not (horizon.open_cliff or horizon.bank_px is not None) or self._shot is None
        ):
            self._clear_hold_samples()
            return None

        pose = _trusted_pose(ts, self._ref_x)
        if pose is None:
            self._clear_hold_samples()
            return LampPlan("baseline", "unknown", "untrusted_player")
        if self._poses:
            dt = pose.t - self._poses[-1].t
            previous = self._poses[-1]
            # A real player may overlap the held lamp. Abrupt motion into the
            # lamp or a contour traveling horizontally with it breaks the track.
            if (
                not 0.004 <= dt <= 0.060
                or abs(pose.center_y - previous.center_y) > 8.0 + 1100.0 * dt
                or abs(pose.center_x - previous.center_x) > 10.0 + 310.0 * dt
            ):
                self._clear_hold_samples()
        self._poses.append(pose)
        hint = self._observe_template(ts, horizon)
        if hold_s < cfg.grapple_min_hold_s:
            return None

        shot_feet_y, shot_vy, shot_vx, shot_dist = self._shot
        if (
            not math.isfinite(ts.vy_px_s) or ts.vy_px_s > 120.0
            or not 690.0 <= pose.scroll <= cfg.max_vx_px_s
        ):
            return LampPlan("baseline", "unknown", "unstable_or_slow_swing")
        prior = next(
            (sample for sample in self._poses if 0.039 <= pose.t - sample.t <= 0.115),
            None,
        )
        if prior is None or len(self._poses) < 3:
            return LampPlan("baseline", "unknown", "insufficient_hold_observations")
        rise = prior.center_y - pose.center_y
        observed_vy = -rise / (pose.t - prior.t)
        if rise < 6.0 or abs(prior.scroll - pose.scroll) > 65.0 or abs(prior.center_x - pose.center_x) > 20.0:
            return LampPlan("baseline", "unknown", "no_reliable_recent_rise")

        # A missed hook can still rise briefly on its incoming arc. Require
        # sustained lift relative to that arc as well as three current poses.
        unhooked_y, unhooked_vy = predict_ballistic_y(
            shot_feet_y, shot_vy, hold_s, cfg.gravity_px_s2, cfg.max_fall_vy_px_s,
        )
        if pose.center_y + _CENTER_TO_FEET_PX > unhooked_y - 18.0 or observed_vy > unhooked_vy - 180.0:
            return LampPlan("baseline", "unknown", "no_confirmed_pull_up")

        attached_px = shot_dist - 0.5 * (shot_vx + pose.scroll) * hold_s
        if attached_px <= -_HELD_LAMP_TAIL_PX:
            return LampPlan("baseline", "unknown", "held_lamp_past_release_window")
        if self._shore_clear(ts, horizon, pose.center_y):
            return LampPlan("baseline", "shore", "confirmed_bank_with_clearance", target_px=horizon.bank_px)
        if not horizon.open_cliff:
            return LampPlan("baseline", "unknown", "bank_outside_safe_window")

        lamps = tuple(
            lamp for lamp in horizon.visible
            if lamp.dist_px >= max(60.0, attached_px + _MIN_LAMP_SEPARATION_PX)
            and lamp.bbox.x2 > self._ref_x + 55
        )
        if not lamps:
            if horizon.support >= 3 and horizon.first_px is not None and horizon.observed_lamps == 1:
                spacing = horizon.spacing_px
                if spacing is not None and attached_px + spacing[0] > 0.0:
                    expected = (attached_px + spacing[0], attached_px + spacing[1])
                    return LampPlan("baseline", "relay", "await_visible_template_lamp",
                                    expected_px=expected, template_support=horizon.support)
            return LampPlan("baseline", "unknown", "no_visible_relay")

        frame_s = max(0.016, frame_s)
        # The comparison need not assume the hold survives past the visible
        # lamp's approximate detachment boundary.
        hold_room = (_HELD_LAMP_TAIL_PX + attached_px) / pose.scroll
        baseline_wait_s = min(baseline_wait_s, hold_room)
        baseline_delay = max(frame_s, math.ceil((baseline_wait_s - 1e-9) / frame_s) * frame_s)
        if baseline_delay > 0.18:
            return LampPlan("baseline", "relay", "baseline_release_outside_comparison", target_px=lamps[0].dist_px)

        delays = tuple(dict.fromkeys(
            (0.0, min(baseline_delay, frame_s), min(baseline_delay, 2 * frame_s), baseline_delay)
        ))
        near = lamps[0]
        near_windows = tuple(
            self._window(ts, near, pose.center_y, observed_vy, delay, frame_s, jump_ready_s)
            for delay in delays
        )
        if near_windows[-1].reliable:
            return LampPlan("baseline", "relay", "baseline_relay_window", target_px=near.dist_px)
        for delay, window in zip(delays[1:-1], near_windows[1:-1]):
            if window.reliable:
                return LampPlan("baseline", "relay", "recheck_after_more_hold", target_px=near.dist_px, wait_s=delay)
        # A safe farther window on the ordinary timing can preserve more
        # progress when the ordinary timing has no near shot. Evaluate it
        # before committing to the near relay. Actual aiming stays unchanged.
        if not near_windows[-1].possible:
            for far in lamps[1:]:
                if self._window(ts, far, pose.center_y, observed_vy, baseline_delay, frame_s, jump_ready_s).reliable:
                    return LampPlan("baseline", "skip", "far_window_without_near_window", target_px=far.dist_px)

        if not near_windows[0].reliable:
            return LampPlan("baseline", "relay", "no_robust_improvement", target_px=near.dist_px)
        if hint is None:
            return LampPlan("release", "relay", "relay_window_better_now", target_px=near.dist_px)

        expected = (attached_px + hint.spacing[0], attached_px + hint.spacing[1])
        real_dist = near.dist_px
        if near.bbox.x2 >= ts.obstacle_right_limit_x - 3:
            # A cut box shifts its reported center left. Use the edge to
            # compare spacing, and leave the actual seen box as the ray target.
            real_dist = near.bbox.x1 + _LAMP_WIDTH / 2 - self._ref_x
        if not expected[0] - _TEMPLATE_POSITION_PAD_PX <= real_dist <= expected[1] + _TEMPLATE_POSITION_PAD_PX:
            return LampPlan("baseline", "relay", "visible_spacing_conflicts_with_template",
                            target_px=near.dist_px, expected_px=expected, template_support=hint.support)
        return LampPlan("release", "relay", "relay_window_better_now", target_px=near.dist_px,
                        expected_px=expected, template_support=hint.support)

    def _observe_template(self, ts: TrackedState, horizon: LampHorizon) -> _TemplateHint | None:
        count = horizon.observed_lamps
        first = horizon.first_px
        if not horizon.open_cliff or first is None or count not in (1, 2):
            self._template_hint = None
            return None
        has_support = count == 1 and horizon.spacing_px is not None and horizon.support >= 3
        if self._template_hint is None and not has_support:
            return None

        gap = next(
            (gap for gap in ts.perception.cliffs
             if gap.x1 <= self._ref_x < gap.x2 and gap.x2 >= ts.obstacle_right_limit_x),
            None,
        )
        if gap is None:
            self._template_hint = None
            return None

        previous = self._template_hint
        if previous is not None:
            dt = ts.t - previous.last_t
            if (
                not 0.0 < dt <= 0.060 or ts.t - previous.hint_t > _TEMPLATE_MEMORY_S
                or abs(first - previous.first_px) > _TEMPLATE_POSITION_PAD_PX
                or not -6.0 <= previous.edge_x - gap.x1 <= ts.vx_px_s * dt + 20.0
                or count < previous.lamp_count
            ):
                previous = self._template_hint = None

        if has_support and horizon.spacing_px is not None:
            self._template_hint = _TemplateHint(
                horizon.spacing_px, horizon.support, first, ts.t, ts.t, gap.x1, count,
            )
            return None
        if previous is None:
            return None

        self._template_hint = replace(previous, last_t=ts.t, edge_x=gap.x1, lamp_count=count)
        return self._template_hint if count == 2 else None

    def _shore_clear(self, ts: TrackedState, horizon: LampHorizon, y: float) -> bool:
        bank = horizon.bank_px
        ref_x = self._ref_x
        if bank is None or bank <= 0.0:
            return False
        shore_x = ref_x + bank
        if ts.obstacle_right_limit_x - shore_x < 80.0:
            return False
        if not any(cl.x1 <= ref_x < cl.x2 and abs(cl.x2 - shore_x) <= 20.0 for cl in ts.perception.cliffs):
            return False
        if any(shore_x + 20 < cl.x1 < shore_x + 80 for cl in ts.perception.cliffs):
            return False
        arrival = (bank + 26.0) / (ts.vx_px_s * (1.0 - _SCROLL_PAD_RATIO))
        return arrival <= _RELEASE_HORIZON_S and all(
            _release_pose(y + _POSE_PAD_PX, arrival, height_based)[0] <= ts.floor_y - 20.0
            for height_based in (False, True)
        )

    def _window(
        self,
        ts: TrackedState,
        lamp: Chandelier,
        center_y: float,
        observed_vy: float,
        delay: float,
        frame_s: float,
        jump_ready_s: float,
    ) -> _Window:
        cfg = self._cfg
        vx = ts.vx_px_s
        y_release = max(235.0, center_y + max(-550.0, observed_vy) * delay)
        cooldown = max(cfg.grapple_release_cooldown_s, jump_ready_s - delay, frame_s)
        first_tick = math.ceil((cooldown - 1e-9) / frame_s)
        horizon_s = _FAR_RELEASE_HORIZON_S if lamp.dist_px >= 340.0 else _RELEASE_HORIZON_S
        last_tick = math.floor(horizon_s / frame_s)
        possible = False
        reliable_models = 0
        # Each flight can reach its shooting window at different ticks. The
        # airborne policy observes the actual pose before choosing when to fire.
        for model in (False, True):
            previous_hit = previous_robust = False
            had_hit = False
            for tick in range(first_tick, last_tick + 1):
                after_release = tick * frame_s
                wait = delay + after_release
                if lamp.dist_px - vx * (1.0 - _SCROLL_PAD_RATIO) * wait < 35.0:
                    break
                hit, emergency = self._aim(lamp, y_release, vx, wait, after_release, model)
                possible |= hit or emergency
                if emergency and not hit and not had_hit:
                    # The normal fallback may fire before a later, cleaner ray.
                    break
                had_hit |= hit
                long_projection = after_release > _RELEASE_HORIZON_S
                y_pad = _POSE_PAD_PX + (4.0 if long_projection else 0.0)
                scroll_pad = 0.05 if long_projection else _SCROLL_PAD_RATIO
                robust = hit and all(
                    self._aim(lamp, y_release + direction * y_pad,
                              vx * (1.0 + direction * scroll_pad), wait, after_release, model)[0]
                    for direction in (-1, 1)
                )
                if hit and previous_hit and (robust or previous_robust):
                    reliable_models += 1
                    break
                previous_hit, previous_robust = hit, robust
        return _Window(possible, reliable_models == 2)

    def _aim(
        self,
        lamp: Chandelier,
        release_y: float,
        vx: float,
        wait: float,
        after_release: float,
        height_based: bool,
    ) -> tuple[bool, bool]:
        cfg = self._cfg
        feet, vy = _release_pose(release_y, after_release, height_based)
        minimum_y = min(cfg.grapple_min_player_y, 270.0) if vy > 200.0 else cfg.grapple_min_player_y
        if not minimum_y <= feet <= max(cfg.grapple_max_player_y, 555.0):
            return False, False
        shift = vx * wait
        dist = lamp.dist_px - shift
        ray_lo = min(cfg.grapple_min_dist_px, 35.0)
        if dist < ray_lo or (feet <= lamp.anchor_y - 30.0 and dist < 65.0 and vy < 600.0):
            return False, False
        hi = min(max(cfg.grapple_max_dist_px, 345.0),
                 cfg.grapple_max_dist_px + max(0.0, vx - cfg.default_vx_px_s) * cfg.grapple_vx_lead_s)
        hi = min(max(hi, 345.0), hi + max(0.0, vy - 400.0) * cfg.grapple_vy_lead_s)
        fast_fall = vy >= 600.0
        cap = 335.0 if feet < 355.0 else (385.0 if feet < 378.0 else math.inf)
        dist_pad = cfg.dist_jitter_px if cfg.enable_human_jitter else 0.0
        emergency = (
            feet >= 450.0 or (vy > 600.0 and feet + 0.12 * vy >= 510.0)
        ) and cfg.grapple_min_dist_px - dist_pad <= dist <= min(hi + dist_pad, cap, 325.0 + dist_pad)
        if vy >= 300.0:
            ray_hi = cfg.grapple_ray_max_dist_px + max(0.0, vx - cfg.default_vx_px_s) * 0.16
            hi = math.inf if fast_fall else max(hi, ray_hi)
        if dist > (hi if fast_fall else min(hi, cap)):
            return False, emergency
        # Match the normal cliff shot gates, then require an actual ray even
        # where the emergency branch would accept distance alone.
        box = lamp.bbox
        moved = replace(lamp, bbox=replace(box, x1=round(box.x1 - shift), x2=round(box.x2 - shift)))
        catch_y = cfg.grapple_safe_catch_y if fast_fall else max(cfg.grapple_safe_catch_y, 560.0)
        hit = _ray_intercepts_chandelier(
            feet, vy, vx, self._ref_x, moved, cfg, catch_y,
            catch_top_ratio=0.12 if fast_fall else 0.22,
        )
        return hit, emergency
