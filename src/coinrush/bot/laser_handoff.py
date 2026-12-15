"""Bounded second-hook prediction over a continuous ground laser."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from coinrush.bot.cliff_route import CliffPlan
from coinrush.bot.config import BotConfig
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.vision.types import BBox, Chandelier

_DELAYS_S = (0.012, 0.022, 0.032, 0.042)
_FOLLOWUP_LAG_REDUCTION_S = 0.012
_LAG_FIT_RESERVE_S = 0.002
_MIN_LAG_S = 0.004
_STEEP_CLAW = (45.0, 31.0, 1.19)
_CLAW_RANGE_PX = 320.0
_BRAKE_RESERVE_PX = 12.0
_INSET_PX = 3.0
_MIN_DROP_VY = 520.0
_FIT_START_S = 0.105
_FIT_END_S = 0.205
_MAX_FIT_ERROR_PX = 1.5
_FIT_TOLERANCE_PX = 1.6


@dataclass(frozen=True)
class _Sample:
    t: float
    feet: float | None
    lamp: Chandelier | None


def _contact_time(
    cfg: BotConfig, lamp: BBox, x: float, feet: float, vy: float, scroll: float,
    hand: tuple[float, float, float], lag: float, inset: float,
) -> float | None:
    """Return the first contact with the inset lamp, independent of laser height."""
    hand_dx, hand_dy, slope = hand
    claw_vx = cfg.grapple_claw_vx_px_s
    tip_vy = slope * claw_vx
    if claw_vx <= 0.0 or tip_vy <= cfg.max_fall_vy_px_s or claw_vx + scroll <= 0.0:
        return None

    # In screen coordinates the lamp moves toward the player while the tip extends.
    x_at_launch = x + hand_dx + scroll * lag
    enter = max(0.0, (lamp.x1 + 0.10 * lamp.w + inset - x_at_launch) / (claw_vx + scroll))
    leave = min(
        _CLAW_RANGE_PX / claw_vx, 0.170 - lag,
        (lamp.x2 - 0.12 * lamp.w - inset - x_at_launch) / (claw_vx + scroll),
    )
    top = lamp.y1 + 0.12 * lamp.h + inset
    bottom = lamp.y1 + 0.65 * lamp.h - inset

    def tip_y(t: float) -> float:
        y, _ = predict_ballistic_y(feet, vy, lag + t, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
        return y - hand_dy - tip_vy * t

    if enter > leave or top > bottom or tip_y(enter) < top or tip_y(leave) > bottom:
        return None
    if tip_y(enter) <= bottom:
        return lag + enter

    # The tip moves up even at terminal fall speed. Find its exact vertical entry
    # within the interval when it overlaps the lamp horizontally.
    for _ in range(10):
        mid = (enter + leave) * 0.5
        if tip_y(mid) > bottom:
            enter = mid
        else:
            leave = mid
    return lag + leave


@dataclass(frozen=True)
class _Shot:
    t: float
    feet: float
    vy: float
    scroll: float
    lamp: Chandelier


@dataclass(frozen=True)
class _Claw:
    hand: tuple[float, float, float]
    delay: float


def _whole_lamp(lamp: Chandelier, right_limit: int) -> bool:
    box = lamp.bbox
    return 120 <= box.w <= 200 and 40 <= box.h <= 115 and box.x2 < right_limit - 3


def _center_feet(ts: TrackedState, ref_x: float) -> float | None:
    player = ts.perception.player
    box = player.bbox
    if (
        not player.detected or player.shielded or player.shield_center_y is not None
        or player.unboxed_shield_center_y is not None or box is None
        or not 16 <= box.w <= 84 or not 23 <= box.h <= 89 or abs(box.cx - ref_x) > 45
    ):
        return None
    return box.cy + 27.5


class LaserHandoff:
    """Infer the claw model from the first shot and forecast the follow-up."""

    def __init__(self, cfg: BotConfig, ref_x: int, jump_vy: float) -> None:
        self._cfg = cfg
        self._x = ref_x
        self._jump_vy = jump_vy
        self.reset()

    def reset(self) -> None:
        self._first_hook: _Shot | None = None
        self._laser: tuple[float, float, BBox] | None = None
        self._hold_poses: list[tuple[float, float]] = []
        self._samples: deque[_Sample] = deque(maxlen=3)
        self._possible_claws: tuple[_Claw, ...] | None = None

    def record_hook(
        self, ts: TrackedState, target: Chandelier | None, *, jump_t: float, after_grapple: bool,
    ) -> None:
        self.reset()
        p = ts.perception
        if (after_grapple or target is None or not p.has_ground_under_player or ts.grounded
                or p.is_rush or p.cliffs or not math.isfinite(jump_t)):
            return
        feet = _center_feet(ts, self._x)
        elapsed = ts.t - jump_t
        vy = self._jump_vy + self._cfg.gravity_px_s2 * elapsed
        scroll = ts.vx_px_s
        if (
            feet is None or elapsed <= 0.0 or abs(vy) > 500.0 or not math.isfinite(scroll) or scroll <= 0.0
            or not _whole_lamp(target, ts.obstacle_right_limit_x) or target.bbox.x1 < self._x + 30.0
        ):
            return
        beam = self._track_laser(ts)
        if beam is not None and target.anchor_x <= beam.x2:
            self._first_hook = _Shot(ts.t, feet, vy, scroll, target)

    def _track_laser(self, ts: TrackedState) -> BBox | None:
        """Follow the same ground contour from the first shot through the handoff."""
        x, scroll = self._x, ts.vx_px_s
        if not math.isfinite(scroll) or scroll <= 0.0:
            return None
        previous = self._laser
        if previous is not None:
            last_t, last_scroll, last_box = previous
            dt = ts.t - last_t
            if not 0.008 <= dt <= 0.050 or abs(scroll - last_scroll) > max(40.0, 0.10 * scroll):
                return None
            advance = scroll * dt

        for obstacle in ts.perception.obstacles:
            box = obstacle.bbox
            if (
                obstacle.kind != "laser" or box.x1 > x + 125.0 or box.x2 < x + 125.0
                or not ts.floor_y - 40.0 <= box.y1 <= ts.floor_y - 8.0
                or not box.y1 < box.y2 <= ts.floor_y + 5.0
            ):
                continue
            if previous is not None and (
                abs(box.y1 - last_box.y1) > 4
                or not last_box.x1 - advance - 16 <= box.x1 <= last_box.x1 + 5
                or not last_box.x2 - advance - 16 <= box.x2 <= last_box.x2 + 5
            ):
                continue
            self._laser = (ts.t, scroll, box)
            return box
        return None

    def observe_hold(self, ts: TrackedState) -> None:
        shot = self._first_hook
        if shot is None:
            return
        if (ts.grounded or ts.floor_contact or ts.perception.cliffs or not ts.perception.has_ground_under_player
                or self._track_laser(ts) is None):
            self.reset()
            return
        elapsed = ts.t - shot.t
        if _FIT_START_S <= elapsed <= _FIT_END_S and (feet := _center_feet(ts, self._x)) is not None:
            self._hold_poses.append((elapsed, feet))

    def _fit_claws(self, shot: _Shot) -> tuple[_Claw, ...]:
        poses = self._hold_poses
        if len(poses) < 2 or poses[-1][0] - poses[0][0] < 0.030:
            return ()

        cfg = self._cfg
        nominal_y = [
            predict_ballistic_y(shot.feet, shot.vy, t, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)[0]
            for t, _ in poses
        ]
        free_error = sum(abs(y - seen_y) for y, (_, seen_y) in zip(nominal_y, poses)) / len(poses)
        scored = []
        for hand in ((cfg.grapple_hand_dx_px, cfg.grapple_hand_dy_px, 1.0), _STEEP_CLAW):
            for lag in _DELAYS_S:
                contact = _contact_time(cfg, shot.lamp.bbox, self._x, shot.feet, shot.vy, shot.scroll, hand, lag, 0.0)
                if contact is None:
                    continue
                # The pull shifts the center above its free-flight arc after contact.
                # The short fit ends before the swing's automatic release.
                catch = contact + 0.0017
                error = 0.0
                for free_y, (t, seen_y) in zip(nominal_y, poses):
                    pulled_s = max(0.0, t - catch)
                    expected = free_y - 2750.0 * pulled_s ** 2 - min(3.0 * pulled_s, 1.0)
                    error += abs(expected - seen_y)
                scored.append((error / len(poses), _Claw(hand, lag)))

        best = min((error for error, _ in scored), default=math.inf)
        if best > _MAX_FIT_ERROR_PX or free_error - best < 2.0:
            return ()
        return tuple(claw for error, claw in scored if error - best <= _FIT_TOLERANCE_PX)

    def observe(self, ts: TrackedState) -> tuple[CliffPlan, Chandelier] | None:
        shot = self._first_hook
        if shot is None:
            return None
        if self._possible_claws is None:
            self._possible_claws = self._fit_claws(shot)
        if not self._possible_claws:
            self.reset()
            return None

        p = ts.perception
        x, scroll = self._x, ts.vx_px_s
        if (
            p.is_rush or not p.has_ground_under_player or ts.grounded or ts.floor_contact or p.player.on_ground
            or p.cliffs or (p.next_cliff_dist_px is not None and p.next_cliff_dist_px <= 450.0)
            or not math.isfinite(scroll) or scroll <= 0.0
        ):
            self.reset()
            return None
        beam = self._track_laser(ts)
        if beam is None or beam.x1 > x - 20.0:
            self.reset()
            return None
        feet = _center_feet(ts, x)
        if feet is None:
            # A missing or distorted pose breaks the adjacent velocity sample.
            self._samples.append(_Sample(ts.t, None, None))
            return None

        # Even a deliberately slow scroll estimate must put the first lamp well
        # behind the prospective target. Require a whole, currently visible lamp.
        first_limit = shot.lamp.anchor_x - 0.75 * scroll * (ts.t - shot.t) + 100.0
        lamp = min((
            ch for ch in ts.valid_chandeliers
            if ch.bbox.x1 > x + 35.0 and _whole_lamp(ch, ts.obstacle_right_limit_x)
            and first_limit < ch.anchor_x <= beam.x2
        ), key=lambda ch: ch.bbox.x1, default=None)
        self._samples.append(_Sample(ts.t, feet, lamp))
        if len(self._samples) < 3 or lamp is None:
            return None
        oldest, previous, _ = self._samples
        if previous.lamp is None or oldest.feet is None or previous.feet is None:
            return None
        dt = ts.t - previous.t
        last = previous.lamp.bbox
        if (
            abs(lamp.bbox.x1 - last.x1 + scroll * dt) > 8
            or abs(lamp.bbox.x2 - last.x2 + scroll * dt) > 8
            or abs(lamp.bbox.y1 - last.y1) > 5 or abs(lamp.bbox.y2 - last.y2) > 5
            or ts.eff_feet_y is None or abs(feet - ts.eff_feet_y) > 20.0
        ):
            return None

        cfg = self._cfg
        old_dt = previous.t - oldest.t
        measured_vy = (feet - oldest.feet) / (old_dt + dt)
        if (
            not _MIN_DROP_VY <= measured_vy <= cfg.max_fall_vy_px_s + 50.0
            or abs((feet - previous.feet) / dt - measured_vy) * dt > 5.0
            or not math.isfinite(ts.vy_px_s) or abs(measured_vy - ts.vy_px_s) > 185.0
        ):
            return None
        # A center fit across three consecutive frames avoids amplifying leg curl.
        # The middle sample must agree with the accelerating fall over the span.
        prior_vy = min(cfg.max_fall_vy_px_s, (previous.feet - oldest.feet) / old_dt + 0.5 * cfg.gravity_px_s2 * old_dt)
        expected_y, _ = predict_ballistic_y(previous.feet, prior_vy, dt, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
        if abs(expected_y - feet) > 5.0:
            return None
        vy = min(cfg.max_fall_vy_px_s, (feet - previous.feet) / dt + 0.5 * cfg.gravity_px_s2 * dt)
        brake_y = beam.y1 - _BRAKE_RESERVE_PX

        def can_brake(claw: _Claw, wait: float) -> bool:
            later_y, later_vy = predict_ballistic_y(feet, vy, wait, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
            contact = _contact_time(
                cfg, lamp.bbox, x + scroll * wait, later_y, later_vy, scroll, claw.hand, claw.delay, _INSET_PX,
            )
            if contact is None:
                return False
            contact_y, _ = predict_ballistic_y(later_y, later_vy, contact, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
            return contact_y <= brake_y

        # A faster second input can send the claw above the lamp before it reaches it.
        # Check the shorter delay with a small reserve for the contact-time fit.
        delay_reductions = (0.0, _FOLLOWUP_LAG_REDUCTION_S, _FOLLOWUP_LAG_REDUCTION_S + _LAG_FIT_RESERVE_S)
        if not all(
            can_brake(_Claw(claw.hand, max(_MIN_LAG_S, claw.delay - earlier)), 0.0)
            for claw in self._possible_claws
            for earlier in delay_reductions
        ):
            return None
        if any(can_brake(claw, wait) for wait in (dt, 2.0 * dt) for claw in self._possible_claws):
            return None

        return CliffPlan(
            "hook", "laser_relay", "laser_catch_window", target_px=lamp.dist_px,
            speed_px_s=scroll, speed_trusted=True, window_start_s=0.0, window_end_s=0.0,
            observed_lamps=1, launch_delay_s=0.0,
        ), lamp
