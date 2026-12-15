"""Bounded action forecasts from observed cliff and player geometry."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from coinrush.bot.cliff_route import _MIN_FRAME_S, _Window
from coinrush.bot.lamp_planner import _CENTER_TO_FEET_PX, _release_pose
from coinrush.bot.laser_handoff import _STEEP_CLAW, _contact_time
from coinrush.bot.tracker import TrackedState, predict_ballistic_y

if TYPE_CHECKING:
    from coinrush.bot.cliff_route import CliffPlan, CliffRoutePlanner, _LandingFrame, _RouteFrame
    from coinrush.bot.flight_estimate import FlightEstimate
    from coinrush.vision.types import Chandelier


_HORIZON_S = 0.8
_SAMPLE_S = 0.040
_MAX_SHOT_S = _HORIZON_S - 0.170  # Reserve the full claw simulation after a predicted input.
_LANDING_CLEARANCE_PX = 18.0
_MAX_RELEASE_PROJECTION_S = 0.425
# A fast current frame does not bound the next frame's capture and inference.
# Cover the 31 ms measured tail and a 50 ms stall before deferring a safe shot.
_HOOK_WAIT_RESERVE_S = 0.050
_HOOK_WAIT_SAMPLE_S = 0.008
_MANUAL_BOOST_VY_PX_S = -150.0
_RELEASE_VY_PAD_PX_S = 75.0
# Manual release bounds from the fixed and height-based swing studies.
_FIXED_BOOST_PX_S = (0.85 * 520.0, 0.85 * 810.0)
_HEIGHT_BOOSTS = ((3500.0, 235.0), (4400.0, 225.0))
_TERMINAL_LAG_OFFSETS_S = (-0.010, 0.0, 0.010, 0.020)
_TERMINAL_CONTACT_LIMIT_S = 0.085
_TERMINAL_LAMP_INSET_PX = 2.0
_TERMINAL_FRAME_PROBE_S = 0.004
_TERMINAL_MIN_DIST_PX = 12.0
_TERMINAL_MAX_DIST_PX = 112.0
_ACTION = Literal["jump", "hook", "release", "land"]
_TerminalRelayReason = Literal["rolling_terminal_relay", "rolling_terminal_last_chance"]
CliffActionPhase = Literal["approach", "first_hook", "relay"]


def _terminal_pose_in_range(y: float, vy: float) -> bool:
    return 250.0 <= y <= 365.0 and 155.0 <= vy <= 850.0


@dataclass(frozen=True)
class CliffActionHint:
    """Optional retrieval evidence in this frame's relative coordinates."""

    target_px: float
    window_start_s: float
    window_end_s: float
    support: int
    shot_times_s: tuple[float, ...] = field(default=(), kw_only=True)
    target_lamp: Chandelier | None = field(default=None, kw_only=True)

    def matches(self, action: CliffAction) -> bool:
        return (
            self.support >= 3 and action.kind == "hook" and action.target_px is not None
            and abs(self.target_px - action.target_px) <= 30.0
            and 0.0 <= self.window_start_s <= action.latest_s
            and action.earliest_s <= self.window_end_s <= _HORIZON_S
            and self.window_start_s <= self.window_end_s
        )

    def prefers_delay(self, lamp: Chandelier, delay: float) -> bool:
        return (
            self.target_lamp is lamp and self.matches(CliffAction("hook", delay, delay, lamp.dist_px))
            and len(self.shot_times_s) >= 3
            and all(0.5 * delay < t <= 1.5 * delay for t in self.shot_times_s)
        )


CliffActionLookup = Callable[[TrackedState, CliffActionPhase, float | None], CliffActionHint | None]


@dataclass(frozen=True)
class CliffAction:
    kind: _ACTION
    earliest_s: float
    latest_s: float
    target_px: float | None = None


@dataclass(frozen=True)
class CliffActionPlan:
    """An ordered prefix to re-evaluate with the next observation."""

    actions: tuple[CliffAction, ...]
    horizon_s: float = _HORIZON_S
    applied: bool = False


@dataclass(frozen=True)
class _Shot:
    t: float
    feet_y: float
    vy: float
    target_px: float
    scroll: float


class CliffActionPlanner:
    """Look ahead through free flight and one measured swing release."""

    def __init__(self, route: CliffRoutePlanner, lookup: CliffActionLookup | None = None) -> None:
        self._route = route
        self._lookup = lookup
        self.reset()

    def reset(self) -> None:
        self._shot: _Shot | None = None
        self._lookup_at: float | None = None
        self._lookup_phase: CliffActionPhase | None = None
        self._hint: CliffActionHint | None = None

    def start_hold(self, ts: TrackedState, lamp: Chandelier | None, vy: float) -> None:
        self.reset()
        self._shot = (
            _Shot(ts.t, ts.eff_feet_y, vy, lamp.dist_px, ts.vx_px_s)
            if lamp is not None and ts.eff_feet_y is not None else None
        )

    def free_plan(
        self,
        frame: _RouteFrame,
        ready_s: float,
        *,
        cliff_trigger: float | None = None,
        since_release_s: float | None = None,
    ) -> CliffActionPlan | None:
        if frame.wait_only:
            return None
        route, ts = self._route, frame.ts
        step = max(frame.frame_s, _SAMPLE_S)
        frame = replace(frame, lamps=frame.lamps[:2])
        if cliff_trigger is not None:
            edge = ts.perception.next_cliff_dist_px
            if not (ts.grounded and ts.perception.player.on_ground and ts.perception.has_ground_under_player):
                return None
            speed = frame.forecast.speed_px_s
            if edge is None or not max(45.0, cliff_trigger) <= edge <= 0.26 * speed:
                return None
            last = (edge - max(45.0, cliff_trigger)) / route._fast_speed(speed)
            candidates = tuple(dict.fromkeys((0.0, min(step, last), last)))
            options = []
            for launch in candidates:
                jump = CliffAction("jump", launch, launch, edge)
                land = self._landing(
                    frame, launch, lambda t: route._fall(ts.floor_y, route._jump_vy, t)[0] + 8.0,
                )
                if land is not None:
                    return CliffActionPlan((jump, land))
                window = route._ground_window(frame, launch, ready_s, sample_s=step, max_shot_s=_MAX_SHOT_S)
                if window is not None:
                    hook = CliffAction("hook", window.start, window.end, window.lamp.dist_px)
                    options.append(CliffActionPlan((jump, hook)))
            return self._select(frame, options, "approach", None)

        if ts.grounded or ts.perception.player.on_ground or ts.perception.has_ground_under_player:
            return None
        land = self._landing(frame, 0.0, lambda t: route._fall(frame.y + 8.0, frame.vy + 70.0, t)[0])
        if land is not None:
            return CliffActionPlan((land,))
        if math.isnan(ready_s) or ready_s > _HORIZON_S:
            return None
        first = math.ceil(max(0.0, ready_s - 1e-9) / step)
        last = math.floor(_MAX_SHOT_S / step)
        windows = route._windows(
            frame, frame.y, frame.vy, 0.0, tuple(i * step for i in range(first, last + 1)),
            first_only=self._lookup is None,
        )
        options = [
            CliffActionPlan((CliffAction("hook", window.start, window.end, window.lamp.dist_px),))
            for window in windows
        ]
        phase = "first_hook" if since_release_s is None else "relay"
        return self._select(frame, options, phase, since_release_s)

    def terminal_relay(
        self, frame: _LandingFrame, landing: CliffPlan, ready_s: float,
    ) -> tuple[CliffActionPlan, Chandelier, _TerminalRelayReason] | None:
        """Check whether the last visible lamp can still rescue a short landing."""
        ts, flight = frame.ts, frame.flight
        bank, speed = frame.forecast.bank_px, frame.forecast.speed_px_s
        if (
            not ready_s <= 0.0 or landing.reason != "landing_margin_short"
            or bank is None or not frame.lamps or flight is None or not flight.trusted or flight.samples < 5
            or flight.phase != "free_flight" or flight.observation_age_s > frame.frame_s + 1e-9
            or ts.eff_feet_y is None or abs(ts.eff_feet_y - flight.feet_y) > 22.0
        ):
            return None
        fast_speed = self._route._fast_speed(speed)
        # Favor the unassisted flight when even the fast scroll estimate
        # could reach the bank within the body's vertical measurement error.
        if flight.predict_y(bank / fast_speed) < ts.floor_y + _LANDING_CLEARANCE_PX:
            return None
        visible = tuple(lamp for lamp in frame.lamps if any(raw is lamp for raw in ts.perception.chandeliers))
        for lamp in visible:
            if any(lamp.dist_px + 40.0 < other.dist_px < bank for other in ts.valid_chandeliers):
                continue
            support = min(self._terminal_support(frame, flight, lamp, fast_speed))
            reason: _TerminalRelayReason
            if support == 4:
                reason = "rolling_terminal_relay"
            elif support >= 2 and all(
                self._terminal_window_closes(frame, flight, near, fast_speed)
                for near in visible if _TERMINAL_MIN_DIST_PX <= near.dist_px <= _TERMINAL_MAX_DIST_PX
            ):
                reason = "rolling_terminal_last_chance"
            else:
                continue
            hook = CliffAction("hook", 0.0, 0.0, lamp.dist_px)
            return CliffActionPlan((hook,)), lamp, reason
        return None

    def _terminal_support(
        self, frame: _LandingFrame, flight: FlightEstimate, lamp: Chandelier, fast_speed: float, wait_s: float = 0.0,
    ) -> tuple[int, ...]:
        """Count pose and scroll trajectories spanning every delay for each claw shape."""
        route = self._route
        slow_speed = route._slow_speed(frame.forecast.speed_px_s)
        y, vy = predict_ballistic_y(
            flight.feet_y, flight.vy_px_s, wait_s, flight.gravity_px_s2, flight.max_fall_vy_px_s,
        )
        if not (
            _terminal_pose_in_range(y, vy)
            and _TERMINAL_MIN_DIST_PX <= lamp.dist_px - fast_speed * wait_s
            and lamp.dist_px - slow_speed * wait_s <= _TERMINAL_MAX_DIST_PX
        ):
            return 0, 0
        cfg = replace(route._cfg, gravity_px_s2=flight.gravity_px_s2)
        ordinary = (cfg.grapple_hand_dx_px, cfg.grapple_hand_dy_px, 1.0)
        delays = tuple(max(0.0, cfg.grapple_input_lag_s + offset) for offset in _TERMINAL_LAG_OFFSETS_S)
        height_pad = 4.0 if wait_s or flight.observation_age_s == 0.0 else 6.0

        def covers_delays(hand: tuple[float, float, float], scroll: float, sign: int) -> bool:
            return all(
                (contact := _contact_time(
                    cfg, lamp.bbox, route._ref_x + scroll * wait_s, y + sign * height_pad,
                    vy + sign * 60.0, scroll, hand, lag, _TERMINAL_LAMP_INSET_PX,
                )) is not None and contact <= _TERMINAL_CONTACT_LIMIT_S
                for lag in delays
            )

        return tuple(
            sum(covers_delays(hand, scroll, sign) for scroll in (slow_speed, fast_speed) for sign in (-1, 1))
            for hand in (ordinary, _STEEP_CLAW)
        )

    def _terminal_window_closes(
        self, frame: _LandingFrame, flight: FlightEstimate, lamp: Chandelier, fast_speed: float,
    ) -> bool:
        route = self._route
        cfg = route._cfg
        slow_scroll = route._slow_speed(frame.forecast.speed_px_s)
        late_input_s = max(0.0, cfg.grapple_input_lag_s + _TERMINAL_LAG_OFFSETS_S[-1])
        forward_hand_x = route._ref_x + max(cfg.grapple_hand_dx_px, _STEEP_CLAW[0])
        visible_right_x = lamp.bbox.x2 - 0.12 * lamp.bbox.w - _TERMINAL_LAMP_INSET_PX
        closes_s = min(
            (visible_right_x - forward_hand_x) / slow_scroll - late_input_s,
            (lamp.dist_px - _TERMINAL_MIN_DIST_PX) / slow_scroll,
        )
        frame_s = 0.75 * frame.frame_s
        if closes_s >= frame_s:
            y, vy = predict_ballistic_y(
                flight.feet_y, flight.vy_px_s, frame_s, flight.gravity_px_s2, flight.max_fall_vy_px_s,
            )
            if _terminal_pose_in_range(y, vy):
                return False
            closes_s = frame_s
        # Allow a shorter capture after a stall, using the same early
        # allowance against the configured loop period as the last frame.
        earliest_frame_s = max(_MIN_FRAME_S, min(frame_s, 0.75 / cfg.target_fps))
        if closes_s < earliest_frame_s:
            return True
        # A slow capture can be followed by a frame at the usual cadence.
        # Only defer for a window that could qualify on its own, without
        # borrowing the last-chance exception from this frame.
        span_s = closes_s - earliest_frame_s
        probes = max(1, math.ceil(span_s / _TERMINAL_FRAME_PROBE_S))
        return all(
            min(self._terminal_support(frame, flight, lamp, fast_speed, earliest_frame_s + i * span_s / probes)) < 4
            for i in range(probes + 1)
        )

    def hold_plan(
        self, frame: _RouteFrame, baseline_wait_s: float, jump_ready_s: float,
    ) -> CliffActionPlan | None:
        route, ts = self._route, frame.ts
        cfg = route._cfg
        shot = self._shot
        if (shot is None or frame.wait_only or ts.grounded or ts.perception.player.on_ground
                or ts.perception.has_ground_under_player):
            return None
        held_s = ts.t - shot.t
        if not cfg.grapple_min_hold_s <= held_s < cfg.grapple_max_hold_s or frame.vy >= -100.0:
            return None
        unhooked_y, unhooked_vy = route._fall(shot.feet_y, shot.vy, held_s)
        if frame.y > unhooked_y - 18.0 or frame.vy > unhooked_vy - 180.0:
            return None
        # A rising current pose by itself also occurs during a missed claw.
        # Confirm coherent recent pull-up before planning a release.
        observed_vy = route.observed_pull_up_vy(shot.t)
        if observed_vy is None:
            return None
        rise_samples = (observed_vy, frame.vy, ts.vy_px_s)
        fastest_rise = min(rise_samples) - _RELEASE_VY_PAD_PX_S
        slowest_rise = max(rise_samples) + _RELEASE_VY_PAD_PX_S

        speed = frame.forecast.speed_px_s
        attached_px = shot.target_px - 0.5 * (shot.scroll + speed) * held_s
        if attached_px <= -100.0:
            return None
        step = max(frame.frame_s, _SAMPLE_S)
        wait = min(max(0.0, baseline_wait_s), (attached_px + 100.0) / speed, 0.16)
        delays = tuple(dict.fromkeys((0.0, min(step, wait), wait)))
        lamps = tuple(lamp for lamp in frame.lamps if lamp.dist_px >= max(60.0, attached_px + 105.0))[:2]
        relay_frame = replace(frame, lamps=lamps)
        options = []
        for delay in delays:
            center_y = max(235.0, ts.perception.player.bbox.cy + max(-550.0, frame.vy) * delay)
            release = CliffAction("release", delay, delay)
            land = self._release_landing(frame, center_y, delay, fastest_rise, slowest_rise)
            if land is not None:
                return CliffActionPlan((release, land))
            earliest = max(cfg.grapple_release_cooldown_s, jump_ready_s - delay, frame.frame_s)
            relay = self._relay(relay_frame, center_y, delay, earliest, step)
            if relay is not None:
                options.append(CliffActionPlan((release, relay)))
        return self._select(frame, options, "relay", None)

    def historical_hook_wait(
        self, frame: _RouteFrame, lamp: Chandelier, since_release_s: float | None,
    ) -> CliffPlan | None:
        """Choose a single-frame delay within a stable window for the ordinary target."""
        p = frame.ts.perception
        dt = frame.frame_s
        if (self._lookup is None or frame.wait_only or not frame.forecast.speed_trusted
                or frame.forecast.evidence_source != "observed" or frame.forecast.observed_lamps < 2
                or not 0.0 < dt <= 0.034 or p.is_rush or p.obstacles or p.player.shielded
                or lamp not in p.chandeliers or lamp not in frame.ts.valid_chandeliers):
            return None
        phase = "first_hook" if since_release_s is None else "relay"
        hint = self._hint_for(frame, phase, since_release_s)
        if hint is None or not hint.prefers_delay(lamp, dt):
            return None
        route = self._route
        reserve = max(2 * dt, _HOOK_WAIT_RESERVE_S)
        samples = math.ceil(reserve / _HOOK_WAIT_SAMPLE_S)
        step = reserve / samples
        grid = (i * step for i in range(samples))
        delays = tuple(sorted({*grid, dt, reserve}))
        for delay in delays:
            y, vy = route._fall(frame.y, frame.vy, delay)
            if route._verified_contact(frame, y, vy, delay, speed=None) is not lamp:
                return None
        if not route._safe_to_wait(frame, lamp, _Window(lamp, reserve, reserve)):
            return None
        return route._window_plan(frame, "wait", "historical_hook_wait", _Window(lamp, dt, reserve))

    def _relay(
        self, frame: _RouteFrame, center_y: float, delay: float, earliest: float, step: float,
    ) -> CliffAction | None:
        if not frame.lamps or earliest > _MAX_RELEASE_PROJECTION_S:
            return None
        first = math.ceil((earliest - 1e-9) / step)
        last = math.floor(min(_MAX_RELEASE_PROJECTION_S, _MAX_SHOT_S - delay) / step)
        # Allow different shot times in the two release models. Their
        # shared lamp is advisory until the controller sees the real arc.
        windows = []
        for height_based in (False, True):
            previous = None
            for sample in range(first, last + 1):
                elapsed = sample * step
                shot_time = delay + elapsed
                y, vy = _release_pose(center_y, elapsed, height_based)
                contact = self._route._verified_contact(frame, y, vy, shot_time, speed=None)
                if contact is not None and contact is previous:
                    windows.append((contact, shot_time - step, shot_time))
                    break
                previous = contact
            else:
                return None
        fixed, fitted = windows
        if fixed[0] is not fitted[0]:
            return None
        return CliffAction("hook", min(fixed[1], fitted[1]), max(fixed[2], fitted[2]), fixed[0].dist_px)

    def _release_landing(
        self, frame: _RouteFrame, center_y: float, delay: float, fastest_rise: float, slowest_rise: float,
    ) -> CliffAction | None:
        route, ts = self._route, frame.ts
        cfg = route._cfg
        bank = frame.forecast.bank_px
        ref_x = route._ref_x
        if not (
            bank is not None and 0.0 < bank < ts.obstacle_right_limit_x - ref_x
            and any(gap.x1 <= ref_x and abs(gap.x2 - ref_x - bank) <= 4.0 for gap in ts.perception.cliffs)
            and (bank + _LANDING_CLEARANCE_PX) / route._slow_speed(frame.forecast.speed_px_s)
            <= delay + _MAX_RELEASE_PROJECTION_S
        ):
            return None

        landings = []
        # If the latest plausible rise cannot guarantee the manual boost,
        # both ends of the unboosted arc must fit the visible landing strip.
        # A delayed release can cross the threshold as the rise slows.
        boost_cutoff_now = _MANUAL_BOOST_VY_PX_S - cfg.gravity_px_s2 * delay
        upper_feet = min(frame.y, ts.eff_feet_y) - 6.0
        lower_feet = max(frame.y, ts.eff_feet_y) + 6.0
        if slowest_rise >= boost_cutoff_now:
            for feet, vy in ((upper_feet, max(fastest_rise, boost_cutoff_now)), (lower_feet, slowest_rise)):
                land = self._landing(frame, delay, lambda t: route._fall(feet, vy, delay + t)[0])
                if land is None:
                    return None
                landings.append(land)

        if fastest_rise < boost_cutoff_now:
            offset = center_y - ts.perception.player.bbox.cy
            # Bound start height and launch speed independently. With a
            # height-based launch the slower rise depends on the higher feet.
            high = min(upper_feet + offset, center_y + _CENTER_TO_FEET_PX - 6.0)
            low = max(lower_feet + offset, center_y + _CENTER_TO_FEET_PX + 6.0)
            slow_boost, fast_boost = _FIXED_BOOST_PX_S
            profiles = [
                (cfg.gravity_px_s2, slow_boost, fast_boost),
                (5000.0, 680.0, 680.0),  # Existing short-term empirical model.
            ]
            for gravity, apex in _HEIGHT_BOOSTS:
                apex_feet = apex + _CENTER_TO_FEET_PX
                profiles.append((
                    gravity, math.sqrt(2.0 * gravity * max(0.0, high - apex_feet)),
                    math.sqrt(2.0 * gravity * max(0.0, low - apex_feet)),
                ))
            for gravity, weak_boost, strong_boost in profiles:
                fastest = min(fastest_rise, -strong_boost)
                slowest = min(slowest_rise + cfg.gravity_px_s2 * delay, _MANUAL_BOOST_VY_PX_S, -weak_boost)
                for feet, vy in ((high, fastest), (low, slowest)):
                    land = self._landing(frame, delay, lambda t: predict_ballistic_y(
                        feet, vy, t, gravity, cfg.max_fall_vy_px_s,
                    )[0])
                    if land is None:
                        return None
                    landings.append(land)
        return replace(landings[0], earliest_s=min(land.earliest_s for land in landings),
                       latest_s=max(land.latest_s for land in landings))

    def _landing(
        self, frame: _RouteFrame, delay: float, height: Callable[[float], float],
    ) -> CliffAction | None:
        bank = frame.forecast.bank_px
        ts = frame.ts
        if bank is None or not math.isfinite(bank) or bank <= 0.0:
            return None
        right_px = ts.obstacle_right_limit_x - self._route._ref_x
        end_px = min(
            (gap.x1 - self._route._ref_x for gap in ts.perception.cliffs
             if bank < gap.x1 - self._route._ref_x < right_px),
            default=right_px,
        )
        speed = frame.forecast.speed_px_s
        slow, fast = self._route._slow_speed(speed), self._route._fast_speed(speed)
        bank_s = (bank + _LANDING_CLEARANCE_PX) / slow - delay
        end_s = min(_HORIZON_S, (end_px - _LANDING_CLEARANCE_PX) / fast) - delay
        if not 0.0 < bank_s < end_s:
            return None
        if height(bank_s) > ts.floor_y - _LANDING_CLEARANCE_PX or height(end_s) < ts.floor_y:
            return None
        lo, hi = bank_s, end_s
        for _ in range(10):
            mid = (lo + hi) * 0.5
            if height(mid) < ts.floor_y:
                lo = mid
            else:
                hi = mid
        return CliffAction("land", delay + lo, delay + hi, bank)

    def _select(
        self, frame: _RouteFrame, options: list[CliffActionPlan], phase: CliffActionPhase,
        since_release_s: float | None,
    ) -> CliffActionPlan | None:
        if len(options) < 2 or self._lookup is None:
            return options[0] if options else None
        hint = self._hint_for(frame, phase, since_release_s)
        if hint is not None:
            for plan in options:
                if hint.matches(plan.actions[-1]):
                    return plan
        return options[0]

    def _hint_for(
        self, frame: _RouteFrame, phase: CliffActionPhase, since_release_s: float | None,
    ) -> CliffActionHint | None:
        now = frame.ts.t
        if self._lookup_phase != phase or self._lookup_at is None or not 0.0 <= now - self._lookup_at < 0.1:
            self._lookup_phase, self._lookup_at = phase, now
            try:
                self._hint = self._lookup(frame.ts, phase, since_release_s)
            except Exception:
                self._hint = None
        hint = self._hint
        if not isinstance(hint, CliffActionHint):
            return None
        age = now - self._lookup_at
        return replace(
            hint, target_px=hint.target_px - frame.forecast.speed_px_s * age,
            window_start_s=max(0.0, hint.window_start_s - age), window_end_s=hint.window_end_s - age,
            shot_times_s=tuple(t - age for t in hint.shot_times_s),
        )
