"""Check catch windows during a fast fall over an open cliff."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from coinrush.bot.cliff_route import CliffPlan
from coinrush.bot.config import BotConfig
from coinrush.bot.lamp_layout import _has_lamp_shape
from coinrush.bot.laser_handoff import _contact_time
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.vision.types import Chandelier

_CLAW_DELAY_OFFSETS_S = (-0.010, 0.0, 0.010, 0.020)
_MAX_INPUT_LAG_S = 0.160  # Same exclusive bound as BotConfig validation.
_STEEP_CLAW = (45.0, 31.0, 1.19)
_LAMP_INSET_PX = 2.0
_DROP_MEASUREMENT_TOLERANCE_PX = 2.0
_RECHECK_MAX_FRAME_S = 1.0 / 30.0
_RECHECK_ABOVE_PAD_PX = 20.0
_RECHECK_BELOW_PAD_PX = 8.0
_NEAR_TERMINAL_FRACTION = 0.85
_SCROLL_RENDER_STEP_S = 1.0 / 60.0


@dataclass(frozen=True)
class _Sample:
    t: float
    y: float
    lamps: tuple[Chandelier, ...]


@dataclass(frozen=True)
class _Recheck:
    sample: _Sample
    lamp: Chandelier
    velocities: tuple[float, float]
    pre_jump_y: float


@dataclass(frozen=True)
class _DescentRecheck:
    start: _Sample
    sample: _Sample
    lamp: Chandelier
    initial_velocities: tuple[float, float]
    track_start_t: float
    track_start_x: int
    frames_left: int


def _matches_lamp(
    lamp: Chandelier, previous: Chandelier, shift: float, *,
    right_limit: int | None = None, tolerance: float = 8.0,
) -> bool:
    box, prior = lamp.bbox, previous.bbox
    return (
        prior.x1 > box.x1 and abs(prior.x1 - box.x1 - shift) <= tolerance
        and abs(prior.y1 - box.y1) <= 6 and abs(prior.y2 - box.y2) <= 6
        and (
            right_limit is None or max(prior.x2, box.x2) >= right_limit - 3
            or (prior.x2 > box.x2 and abs(prior.x2 - box.x2 - shift) <= tolerance)
        )
    )


def _matches_descent_lamp(
    lamp: Chandelier, prior: Chandelier, shift: float, right: int, tolerance: float,
) -> bool:
    box, previous = lamp.bbox, prior.bbox
    return (
        _matches_lamp(lamp, prior, shift, right_limit=right, tolerance=tolerance)
        and (max(box.x2, previous.x2) >= right - 3 or abs(box.w - previous.w) <= 8)
    )


def _supports_terminal_pair(
    drops: tuple[float, float], durations: tuple[float, float], lamp_span: float, terminal: float,
) -> bool:
    # Frame timestamps can straddle a render step. Each drop still needs
    # plausible near-terminal motion, with a shared duration supported by
    # capture timestamps or the measured lamp displacement.
    phase = 0.5 * _SCROLL_RENDER_STEP_S
    tolerance = _DROP_MEASUREMENT_TOLERANCE_PX
    minimum_vy = _NEAR_TERMINAL_FRACTION * terminal
    clock_span = sum(durations)
    if (
        min(drops) <= tolerance or sum(drops) + tolerance < minimum_vy * clock_span
        or abs(lamp_span - clock_span) > _SCROLL_RENDER_STEP_S
    ):
        return False
    min_durations = tuple(max(dt - phase, (drop - tolerance) / terminal) for drop, dt in zip(drops, durations))
    max_durations = tuple(min(dt + phase, (drop + tolerance) / minimum_vy) for drop, dt in zip(drops, durations))
    return (
        all(lo <= hi for lo, hi in zip(min_durations, max_durations))
        and sum(min_durations) <= max(clock_span, lamp_span)
        and sum(max_durations) >= min(clock_span, lamp_span)
    )


class FallingRelay:
    """Keep consecutive visible poses and predict without changing any input state."""

    def __init__(self, cfg: BotConfig, ref_x: int) -> None:
        self._cfg = cfg
        self._ref_x = ref_x
        self._samples: deque[_Sample] = deque(maxlen=5)
        self._recheck: _Recheck | _DescentRecheck | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._recheck = None

    def observe(self, ts: TrackedState, *, after_release: bool, bank_visible: bool) -> None:
        p, x, right = ts.perception, self._ref_x, ts.obstacle_right_limit_x
        player = p.player
        box = player.bbox
        if (
            not after_release or bank_visible or p.is_rush or p.rush_ending or p.obstacles
            or p.has_ground_under_player or ts.grounded or ts.floor_contact or player.on_ground
            or not any(gap.x1 <= x and gap.x2 >= right - 3 for gap in p.cliffs)
            or not player.detected or player.shielded or player.shield_center_y is not None
            or player.unboxed_shield_center_y is not None or box is None
            or not (16 <= box.w <= 91 and 20 <= box.h <= 95 and abs(box.cx - x) <= 45)
            or ts.eff_feet_y is None or not math.isfinite(ts.t)
        ):
            self.reset()
            return
        y = box.cy + 27.5
        if not abs(y - ts.eff_feet_y) <= 24.0:
            self.reset()
            return
        if self._samples and not 0.008 <= ts.t - self._samples[-1].t <= 0.050:
            self.reset()
        if self._recheck is not None and self._samples[-1] is not self._recheck.sample:
            self._recheck = None
        seen = {id(lamp) for lamp in p.chandeliers}
        lamps = tuple(
            lamp for lamp in ts.valid_chandeliers
            if id(lamp) in seen and x < lamp.bbox.x1 < lamp.bbox.x2 <= right
            and _has_lamp_shape(lamp.bbox, full=False)
        )
        self._samples.append(_Sample(ts.t, y, lamps))

    def plan(self, ts: TrackedState) -> tuple[CliffPlan, Chandelier | None] | None:
        scroll = ts.vx_px_s
        if len(self._samples) < 3 or not 635.0 <= scroll <= 1200.0:
            return None
        oldest, previous, current = tuple(self._samples)[-3:]
        y = current.y
        if current.t != ts.t or not 286.0 <= y <= 466.0:
            return None

        cfg = self._cfg
        dt, previous_dt = current.t - previous.t, previous.t - oldest.t
        terminal_vy = cfg.max_fall_vy_px_s
        recent_drop = y - previous.y
        # Check each raw segment before capping either velocity fit. The small
        # pixel allowance covers quantized box centers at terminal speed.
        if not (
            0.0 < terminal_vy < math.inf
            and previous.y - oldest.y <= terminal_vy * previous_dt + _DROP_MEASUREMENT_TOLERANCE_PX
            and recent_drop <= terminal_vy * dt + _DROP_MEASUREMENT_TOLERANCE_PX
        ):
            return None

        span = current.t - oldest.t
        half_gravity = 0.5 * cfg.gravity_px_s2
        vy = min(terminal_vy, (y - oldest.y) / span + half_gravity * span)
        last_vy = min(terminal_vy, recent_drop / dt + half_gravity * dt)
        if not (vy >= 600.0 and abs(vy - last_vy) <= 140.0 and abs(vy - ts.vy_px_s) <= 245.0):
            return None

        for lamp in sorted(current.lamps, key=lambda item: item.dist_px):
            box = lamp.bbox
            if not (235.0 <= lamp.dist_px <= 442.0 and box.w >= 78):
                continue
            if not any(_matches_lamp(lamp, other, scroll * dt) for other in previous.lamps):
                continue
            if (plan := self._last_window(ts, lamp, y, vy, dt)) is not None:
                return plan, lamp if plan.action == "hook" else None
        return None

    def recheck_drop(self, ts: TrackedState, lamp: Chandelier) -> tuple[CliffPlan, _Recheck] | None:
        """Defer a distant ordinary shot that relies on an impossible single-frame drop."""
        cfg, scroll = self._cfg, ts.vx_px_s
        if len(self._samples) < 5 or not 635.0 <= scroll <= 1200.0:
            return None
        oldest, older, earlier, previous, current = self._samples
        dt = current.t - previous.t
        terminal = cfg.max_fall_vy_px_s
        # An over-limit segment cannot trigger another wait on the next
        # frame, where it belongs to the comparison history.
        if (
            current.t != ts.t or dt > _RECHECK_MAX_FRAME_S
            or not 0.0 < terminal < math.inf
            or current.y - previous.y <= terminal * dt + _DROP_MEASUREMENT_TOLERANCE_PX
            or any(b.y - a.y > terminal * (b.t - a.t) + _DROP_MEASUREMENT_TOLERANCE_PX
                   for a, b in ((oldest, older), (older, earlier), (earlier, previous)))
        ):
            return None

        # An apparent drop may be caused by a rolling silhouette. Compare two
        # longer velocity spans and only wait on a fully visible, scrolling lamp.
        box = lamp.bbox
        right = ts.obstacle_right_limit_x
        if (
            not any(seen is lamp for seen in current.lamps)
            or box.x2 >= right - 3 or not _has_lamp_shape(box, full=True)
            or not all(any(
                _matches_lamp(lamp, other, scroll * (current.t - sample.t), right_limit=right)
                for other in sample.lamps
            ) for sample in (earlier, previous))
        ):
            return None

        delays = self._input_delays()
        if len(delays) < 3:
            return None
        brake_y = min(cfg.grapple_safe_catch_y, ts.floor_y - 13.0)
        nominal = cfg.grapple_input_lag_s

        def fitted_vy(sample: _Sample) -> float:
            span = current.t - sample.t
            return (current.y - sample.y) / span + 0.5 * cfg.gravity_px_s2 * span

        velocities = fitted_vy(oldest), fitted_vy(older)
        # One fit can justify waiting. A hook requires both on the next frame.
        steep_at_nominal = False
        for vy in velocities:
            if not 600.0 <= vy <= terminal:
                return None
            _, steep_now = self._contact_support(ts, lamp, current.y, vy, 0.0, delays, brake_y)
            if any(lag <= nominal for lag in steep_now):
                return None
            ordinary, steep = self._contact_support(ts, lamp, current.y, vy, dt, delays, brake_y)
            if not self._supports_recheck(ordinary, steep):
                return None
            steep_at_nominal |= nominal in steep
        if not steep_at_nominal:
            return None

        plan = CliffPlan(
            "wait", "falling_relay", "falling_relay_recheck_drop",
            target_px=lamp.dist_px, speed_px_s=scroll, speed_trusted=True,
            window_start_s=dt, window_end_s=dt, observed_lamps=len(current.lamps),
        )
        return plan, _Recheck(current, lamp, velocities, previous.y)

    def recheck_descent(
        self, ts: TrackedState, aimed_lamp: Chandelier | None, rescue_px: float, *, can_defer: bool,
    ) -> tuple[CliffPlan, Chandelier | None, _DescentRecheck | None] | None:
        pending = self._recheck
        if isinstance(pending, _DescentRecheck):
            self._recheck = None

        scroll = ts.vx_px_s
        if (
            not self._samples or self._samples[-1].t != ts.t or not 635.0 <= scroll <= 1200.0
            or (aimed_lamp is not None and aimed_lamp.dist_px <= rescue_px)
        ):
            return None
        if isinstance(pending, _DescentRecheck):
            return self._continue_descent(ts, pending, aimed_lamp, rescue_px)
        if not can_defer or aimed_lamp is None or len(self._samples) < 5:
            return None

        samples = tuple(self._samples)
        current = samples[-1]
        terminal = self._cfg.max_fall_vy_px_s
        if not 0.0 < terminal < math.inf:
            return None
        durations = tuple(b.t - a.t for a, b in zip(samples, samples[1:]))
        drops = tuple(b.y - a.y for a, b in zip(samples, samples[1:]))
        # Require a slower approach before considering a fast pair. The
        # isolated-drop path still uses its original per-frame limits.
        if any(dt > _RECHECK_MAX_FRAME_S for dt in durations) or any(
            drop >= _NEAR_TERMINAL_FRACTION * terminal * dt
            for drop, dt in zip(drops[:2], durations[:2])
        ):
            return None

        right = ts.obstacle_right_limit_x
        box = aimed_lamp.bbox
        if (
            not any(lamp is aimed_lamp for lamp in current.lamps)
            or box.x2 >= right - 3 or not _has_lamp_shape(box, full=True)
        ):
            return None

        # Capture can land on either side of one game render step. Validate
        # the two edges when visible and bound cumulative drift against the
        # tracker so several ambiguous shifts cannot add up unnoticed.
        tolerance = scroll * _SCROLL_RENDER_STEP_S + _DROP_MEASUREMENT_TOLERANCE_PX
        later, lamp = current, aimed_lamp
        lamp_lefts = [box.x1]
        for sample in reversed(samples[:-1]):
            matches = tuple(
                prior for prior in sample.lamps
                if _matches_descent_lamp(lamp, prior, scroll * (later.t - sample.t), right, tolerance)
                and abs(prior.bbox.x1 - box.x1 - scroll * (current.t - sample.t)) <= tolerance
            )
            if len(matches) != 1:
                return None
            later, lamp = sample, matches[0]
            lamp_lefts.append(lamp.bbox.x1)

        oldest, older = samples[:2]
        span, shorter_span = current.t - oldest.t, current.t - older.t
        half_gravity = 0.5 * self._cfg.gravity_px_s2
        velocities = (
            (current.y - oldest.y) / span + half_gravity * span,
            (current.y - older.y) / shorter_span + half_gravity * shorter_span,
        )
        if not all(600.0 <= vy <= terminal for vy in velocities):
            return None
        measured_scroll = (lamp_lefts[-1] - box.x1) / span
        if not 635.0 <= measured_scroll <= 1200.0:
            return None
        lamp_span = (lamp_lefts[2] - box.x1) / measured_scroll
        if not _supports_terminal_pair((drops[2], drops[3]), (durations[2], durations[3]), lamp_span, terminal):
            return None

        speeds = scroll, measured_scroll
        delays = self._input_delays()
        if len(delays) < 3:
            return None
        brake_y = min(self._cfg.grapple_safe_catch_y, ts.floor_y - 13.0)
        nominal = self._cfg.grapple_input_lag_s
        now = tuple(
            self._contact_support(ts, aimed_lamp, current.y, vy, 0.0, delays, brake_y, scroll=speed)
            for vy in velocities for speed in speeds
        )
        if any(lag <= nominal for _, steep in now for lag in steep) or all(
            nominal in ordinary and len(ordinary) >= 3 for ordinary, _ in now
        ):
            return None

        dt = durations[-1]
        windows = tuple(
            wait for wait in (dt, 2.0 * dt)
            if self._descent_contact(ts, aimed_lamp, current.y, velocities, speeds, wait)
        )
        if not windows:
            return None
        recheck = _DescentRecheck(current, current, aimed_lamp, velocities, oldest.t, lamp_lefts[-1], frames_left=2)
        return self._descent_plan(ts, aimed_lamp, "wait", windows[0], windows[-1]), None, recheck

    def _continue_descent(
        self, ts: TrackedState, pending: _DescentRecheck, aimed_lamp: Chandelier | None, rescue_px: float,
    ) -> tuple[CliffPlan, Chandelier | None, _DescentRecheck | None] | None:
        current, scroll = self._samples[-1], ts.vx_px_s
        cfg = self._cfg
        dt = current.t - pending.sample.t
        drop = current.y - pending.sample.y
        tolerance = _DROP_MEASUREMENT_TOLERANCE_PX
        final_check = pending.frames_left == 1
        # A slight upward correction in the second sample can come from
        # measurement errors at both endpoints. Keep the original pose as
        # the projection anchor and require a real net drop by that check.
        upward_tolerance = 2.0 * tolerance if final_check else tolerance
        if (
            not 0.008 <= dt <= _RECHECK_MAX_FRAME_S
            or not -upward_tolerance <= drop <= cfg.max_fall_vy_px_s * dt + tolerance
            or not 0.0 < ts.vy_px_s < math.inf
            or (final_check and current.y <= pending.start.y + tolerance)
        ):
            return None
        elapsed = current.t - pending.start.t
        (lo_y, lo_vy), (hi_y, hi_vy) = sorted(
            predict_ballistic_y(pending.start.y, vy, elapsed, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
            for vy in pending.initial_velocities
        )
        above_pad = _RECHECK_ABOVE_PAD_PX + (upward_tolerance if final_check else 0.0)
        if not lo_y - above_pad <= current.y <= hi_y + _RECHECK_BELOW_PAD_PX:
            return None

        right = ts.obstacle_right_limit_x
        span = current.t - pending.track_start_t
        shift_tolerance = scroll * _SCROLL_RENDER_STEP_S + tolerance
        matches = tuple(
            lamp for lamp in current.lamps
            if lamp.bbox.x2 < right - 3 and _has_lamp_shape(lamp.bbox, full=True)
            and _matches_descent_lamp(lamp, pending.lamp, scroll * dt, right, shift_tolerance)
            and abs(pending.track_start_x - lamp.bbox.x1 - scroll * span) <= shift_tolerance
        )
        if len(matches) != 1 or (aimed_lamp is not None and aimed_lamp is not matches[0]):
            return None
        lamp = matches[0]
        speeds = scroll, (pending.track_start_x - lamp.bbox.x1) / span
        if not 635.0 <= speeds[1] <= 1200.0:
            return None
        velocities = lo_vy, hi_vy
        if self._descent_contact(ts, lamp, current.y, velocities, speeds, 0.0):
            return self._descent_plan(ts, lamp, "hook", 0.0, 0.0), lamp, None
        if final_check or lamp.dist_px <= rescue_px:
            return None
        if aimed_lamp is not None:
            # One fit supporting the ordinary hook with the steep claw at
            # both speeds is sufficient to leave its timing alone.
            nominal = cfg.grapple_input_lag_s
            timely_delays = tuple(lag for lag in self._input_delays() if lag <= nominal)
            brake_y = min(cfg.grapple_safe_catch_y, ts.floor_y - 13.0)
            if any(
                all(
                    self._contact_support(ts, lamp, current.y, vy, 0.0, timely_delays, brake_y, scroll=speed)[1]
                    for speed in speeds
                )
                for vy in velocities
            ):
                return None
        if not self._descent_contact(ts, lamp, current.y, velocities, speeds, dt):
            return None
        recheck = replace(pending, sample=current, lamp=lamp, frames_left=1)
        return self._descent_plan(ts, lamp, "wait", dt, dt), None, recheck

    def _descent_contact(
        self, ts: TrackedState, lamp: Chandelier, y: float, velocities: tuple[float, float],
        speeds: tuple[float, float], wait: float,
    ) -> bool:
        delays = self._input_delays()
        brake_y = min(self._cfg.grapple_safe_catch_y, ts.floor_y - 13.0)
        nominal = self._cfg.grapple_input_lag_s
        steep_at_nominal = False
        for vy in velocities:
            steep_at_both_speeds = True
            for speed in speeds:
                ordinary, steep = self._contact_support(ts, lamp, y, vy, wait, delays, brake_y, scroll=speed)
                if not self._supports_recheck(ordinary, steep):
                    return False
                steep_at_both_speeds &= nominal in steep
            steep_at_nominal |= steep_at_both_speeds
        return steep_at_nominal

    def _descent_plan(
        self, ts: TrackedState, lamp: Chandelier, action: str, start: float, end: float,
    ) -> CliffPlan:
        return CliffPlan(
            action, "falling_relay", f"falling_relay_descent_{action}",
            target_px=lamp.dist_px, speed_px_s=ts.vx_px_s, speed_trusted=True,
            window_start_s=start, window_end_s=end, observed_lamps=len(self._samples[-1].lamps),
        )

    def arm_recheck(self, recheck: _Recheck | _DescentRecheck) -> None:
        self._recheck = recheck

    def rechecked_hook(self, ts: TrackedState) -> tuple[CliffPlan, Chandelier] | None:
        recheck = self._recheck
        if not isinstance(recheck, _Recheck):
            return None
        self._recheck = None
        scroll = ts.vx_px_s
        if not self._samples or not 635.0 <= scroll <= 1200.0:
            return None
        current = self._samples[-1]
        cfg, previous = self._cfg, recheck.sample
        dt = current.t - previous.t
        drop = current.y - previous.y
        tolerance = _DROP_MEASUREMENT_TOLERANCE_PX
        if (
            current.t != ts.t or not 0.008 <= dt <= _RECHECK_MAX_FRAME_S
            or not -tolerance <= drop <= cfg.max_fall_vy_px_s * dt + tolerance
        ):
            return None
        # A small upward box correction still needs a net drop across the
        # jump and downward motion from the tracker.
        if drop <= 0.0 and not (current.y > recheck.pre_jump_y and ts.vy_px_s > 0.0):
            return None
        projections = tuple(
            predict_ballistic_y(previous.y, vy, dt, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
            for vy in recheck.velocities
        )
        expected_y = [y for y, _ in projections]
        # The wait started from a suspicious downward jump in the rolling
        # box. Allow the same 20 px upward correction as the ordinary aim,
        # with a tighter bound when the new observation loses clearance.
        if not min(expected_y) - _RECHECK_ABOVE_PAD_PX <= current.y <= max(expected_y) + _RECHECK_BELOW_PAD_PX:
            return None

        # Use the new body center and lamp, retaining the speeds established
        # before the wait only while both still support a safe catch.
        right = ts.obstacle_right_limit_x
        lamp = next(
            (item for item in current.lamps if item.bbox.x2 < right - 3
             and _has_lamp_shape(item.bbox, full=True)
             and _matches_lamp(item, recheck.lamp, scroll * dt, right_limit=right)),
            None,
        )
        if lamp is None:
            return None
        delays = self._input_delays()
        brake_y = min(cfg.grapple_safe_catch_y, ts.floor_y - 13.0)
        if len(delays) < 3:
            return None
        for _, vy in projections:
            ordinary, steep = self._contact_support(ts, lamp, current.y, vy, 0.0, delays, brake_y)
            if cfg.grapple_input_lag_s not in steep or not self._supports_recheck(ordinary, steep):
                return None
        return CliffPlan(
            "hook", "falling_relay", "falling_relay_rechecked_hook",
            target_px=lamp.dist_px, speed_px_s=scroll, speed_trusted=True,
            window_start_s=0.0, window_end_s=0.0, observed_lamps=len(current.lamps),
        ), lamp

    def _supports_recheck(self, ordinary: tuple[float, ...], steep: tuple[float, ...]) -> bool:
        supported = set(ordinary).union(steep)
        return self._cfg.grapple_input_lag_s in supported and len(supported) >= 3 and len(steep) >= 2

    def _input_delays(self) -> tuple[float, ...]:
        nominal = self._cfg.grapple_input_lag_s
        if not 0.0 <= nominal < _MAX_INPUT_LAG_S:
            return ()
        # Omit offsets outside the supported range so a boundary delay can
        # contribute at most once per angle.
        return tuple(lag for offset in _CLAW_DELAY_OFFSETS_S
                     if 0.0 <= (lag := nominal + offset) < _MAX_INPUT_LAG_S)

    def _contact_support(
        self, ts: TrackedState, lamp: Chandelier, y: float, vy: float, wait: float,
        delays: tuple[float, ...], brake_y: float, *, scroll: float | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        cfg = self._cfg
        if scroll is None:
            scroll = ts.vx_px_s
        gravity, terminal_vy = cfg.gravity_px_s2, cfg.max_fall_vy_px_s
        later_y, later_vy = predict_ballistic_y(y, vy, wait, gravity, terminal_vy)
        # Use the same visible pixels after scrolling; don't reconstruct
        # the part of a lamp that lies beyond the screen.
        x = self._ref_x + scroll * wait

        def catches(hand: tuple[float, float, float], lag: float) -> bool:
            contact = _contact_time(cfg, lamp.bbox, x, later_y, later_vy, scroll, hand, lag, _LAMP_INSET_PX)
            if contact is None:
                return False
            contact_y, _ = predict_ballistic_y(later_y, later_vy, contact, gravity, terminal_vy)
            return contact_y <= brake_y

        ordinary = (cfg.grapple_hand_dx_px, cfg.grapple_hand_dy_px, 1.0)
        return (tuple(lag for lag in delays if catches(ordinary, lag)),
                tuple(lag for lag in delays if catches(_STEEP_CLAW, lag)))

    def _last_window(self, ts: TrackedState, lamp: Chandelier, y: float, vy: float, dt: float) -> CliffPlan | None:
        delays = self._input_delays()
        if not delays:
            return None
        brake_y = min(549.0, ts.floor_y - 13.0)
        nominal_lag = self._cfg.grapple_input_lag_s
        ordinary, steep = self._contact_support(ts, lamp, y, vy, 0.0, delays, brake_y)
        if nominal_lag not in ordinary and nominal_lag not in steep:
            return None
        if len(ordinary) + len(steep) < 3 or any(
            sum(map(len, self._contact_support(ts, lamp, y, vy, wait, delays, brake_y))) >= 2
            for wait in (dt, 2.0 * dt)
        ):
            return None

        # A steep claw can overshoot an exposed sliver from above. At the
        # crop edge, an intersection that needs the longest delay alone
        # leaves too much uncertainty to send the input.
        clipped = lamp.bbox.x2 >= ts.obstacle_right_limit_x - 3
        verified = not clipped or any(lag < delays[-1] for lag in steep)
        return CliffPlan(
            "hook" if verified else "baseline", "falling_relay",
            "falling_relay_last_window" if verified else "falling_relay_uncertain",
            target_px=lamp.dist_px, speed_px_s=ts.vx_px_s, speed_trusted=True,
            window_start_s=0.0, window_end_s=0.0, observed_lamps=len(self._samples[-1].lamps),
        )
