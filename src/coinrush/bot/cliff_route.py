"""Choose jump and hook windows from current cliff observations."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from coinrush.bot.config import BotConfig
from coinrush.bot.flight_estimate import FlightEstimate, FlightEstimator
from coinrush.bot.lamp_layout import _LAMP_WIDTH, _has_lamp_shape
from coinrush.bot.lamp_planner import _ray_chandelier_contact
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.vision.types import Chandelier, GameState

if TYPE_CHECKING:
    from coinrush.bot.cliff_forecast import CliffForecast


_MIN_FRAME_S = 0.008
_MAX_FRAME_S = 0.050
_EDGE_RESERVE_PX = 45.0
_MIN_LONG_GAP_PX = 330.0
_MIN_WIDE_LAMP_SPACING_PX = 375.0
_RECHECK_FRAMES = 2
_HIT_INSET_PX = 5.0
_MAX_CONTACT_S = 0.145
_BODY_CENTER_TO_FEET_PX = 27.5
_MIN_PARTIAL_LAMP_PX = 85
_MIN_TEMPLATE_SUPPORT = 3
_PROBE_MAX_S = 0.070
_ENTRY_MEMORY_S = 0.095
_ENTRY_SAMPLE_S = 0.008
_MIN_ENTRY_WINDOW_S = 0.012
_SHORT_HOOK_MIN_PX = 12.0
_SHORT_HOOK_MAX_PX = 112.0
_SHORT_HOOK_CONTACT_S = 0.074
_SHORT_HOOK_LAG_PAD_S = 0.007
_SHORT_HOOK_EXTENSION_RESERVE_S = 0.004
_SHORT_HOOK_FORWARD_HAND_PX = 45.0
_SHORT_HOOK_INSET_PX = 2.0
_LANDING_HEIGHT_RESERVE_PX = 12.0
_MIN_LAMP_BANK_PX = 118.0


@dataclass(frozen=True)
class CliffPlan:
    """One frame's recommendation. Window times are offsets from this frame."""

    action: str
    route: str
    reason: str
    applied: bool = False
    target_px: float | None = None
    speed_px_s: float = 0.0
    speed_trusted: bool = False
    window_start_s: float | None = None
    window_end_s: float | None = None
    observed_lamps: int = 0
    template_support: int = 0
    launch_delay_s: float | None = None
    landing_bank_px: float | None = None
    landing_margin_px: float | None = None
    flight_samples: int = 0


@dataclass(frozen=True)
class _Pose:
    t: float
    x: float
    center_y: float
    y: float
    vy: float
    grounded: bool


@dataclass(frozen=True)
class _Window:
    lamp: Chandelier
    start: float
    end: float


@dataclass(frozen=True)
class _RouteFrame:
    ts: TrackedState
    forecast: CliffForecast
    frame_s: float
    y: float
    vy: float
    lamps: tuple[Chandelier, ...]
    carried_entry_lamp: Chandelier | None = None
    wait_only: bool = False


@dataclass(frozen=True)
class _LandingFrame:
    ts: TrackedState
    forecast: CliffForecast
    flight: FlightEstimate | None
    measured_descent: tuple[float, float] | None
    lamps: tuple[Chandelier, ...]
    frame_s: float


@dataclass(frozen=True)
class _EntryEvidence:
    t: float
    edge: float
    forecast: CliffForecast
    lamp: Chandelier
    launch_edge: float
    latest_edge: float
    plan: CliffPlan


def _move_lamp(lamp: Chandelier, travel: float) -> Chandelier:
    if travel == 0.0:
        return lamp
    dx = round(travel)
    box = lamp.bbox
    return replace(lamp, bbox=replace(box, x1=box.x1 - dx, x2=box.x2 - dx),
                   anchor_x=lamp.anchor_x - travel, dist_px=lamp.dist_px - travel)


class CliffRoutePlanner:
    """Assess near-term actions without owning the input or cooldown state."""

    def __init__(self, cfg: BotConfig, ref_x: int, jump_vy: float) -> None:
        self._cfg = cfg
        self._ref_x = ref_x
        self._jump_vy = jump_vy
        self._recent_poses: deque[_Pose] = deque(maxlen=4)
        self._recent_lamps: deque[tuple[float, tuple[Chandelier, ...]]] = deque(maxlen=2)
        self._landing_frames: deque[TrackedState] = deque(maxlen=2)
        self._flight = FlightEstimator(cfg, ref_x)
        self.reset()

    def reset(self) -> None:
        self._reset_route_geometry()
        self._landing_frames.clear()
        self._flight.reset()

    def _reset_route_geometry(self) -> None:
        self._recent_poses.clear()
        self._recent_lamps.clear()
        self._entry_probe: tuple[float, float, int] | None = None
        self._entry_evidence: _EntryEvidence | None = None
        self._missing_ground_t: float | None = None

    def observe(
        self, ts: TrackedState, forecast: CliffForecast | None, eff_vy: float, *, holding_for_actions: bool = False,
    ) -> _RouteFrame | None:
        prev = self._recent_poses[-1] if self._recent_poses else None
        pose = self._pose(ts, eff_vy)
        if pose is None:
            bridge = self._bridge_ground(ts, forecast, prev)
            if bridge is not None:
                self._missing_ground_t = ts.t
                self._recent_lamps.clear()
                return bridge
            self._reset_route_geometry()
            return None

        sample_t = self._missing_ground_t
        self._missing_ground_t = None
        dt = pose.t - (prev.t if sample_t is None else sample_t) if prev is not None else 0.0
        contiguous = _MIN_FRAME_S <= dt <= _MAX_FRAME_S
        if not contiguous or prev.grounded != pose.grounded:
            self._recent_poses.clear()
            self._recent_lamps.clear()
            self._entry_probe = None
            self._entry_evidence = None
        self._recent_poses.append(pose)
        recent_lamps = tuple(self._recent_lamps)
        self._recent_lamps.append((pose.t, ts.valid_chandeliers))
        if not contiguous or prev.grounded != pose.grounded:
            return None

        # Reject boxes that jump to a lamp or disagree with the vertical
        # motion. The center tolerates a changing bottom during a roll.
        expected_y, _ = self._fall(prev.y, prev.vy, pose.t - prev.t)
        if abs(pose.x - prev.x) > 10.0 + 240.0 * dt or abs(pose.y - expected_y) > 12.0:
            return None
        measured_vy = (pose.y - prev.y) / dt + 0.5 * self._cfg.gravity_px_s2 * dt
        if not pose.grounded and abs(measured_vy - pose.vy) > 360.0:
            return None

        forecast, carried = self._continue_entry(ts, forecast)
        if forecast is None:
            return None

        # Forecast distances describe the same moving screen as the
        # current gap. Verify that an entry is still ahead or the player is over it.
        p = ts.perception
        edge = forecast.edge_px
        speed = forecast.speed_px_s
        if not forecast.speed_trusted or not math.isfinite(speed) or speed <= 0.0:
            return None
        gap = next((gap for gap in p.cliffs if gap.x2 > self._ref_x
                    and ((gap.x1 > self._ref_x and p.has_ground_under_player and edge is not None
                          and abs(gap.x1 - self._ref_x - edge) <= 24.0)
                         or (gap.x1 <= self._ref_x and not p.has_ground_under_player))), None)
        if gap is None:
            return None

        bank = forecast.bank_px
        known_edge = gap.x1 - self._ref_x if edge is None else edge
        long_known_gap = bank is not None and bank - known_edge >= _MIN_LONG_GAP_PX
        open_entry = (p.has_ground_under_player and gap.x2 >= ts.obstacle_right_limit_x - 3
                      and gap.x2 - gap.x1 >= _MIN_LONG_GAP_PX)
        template_entry = (p.has_ground_under_player and gap.x2 >= ts.obstacle_right_limit_x - 3
                          and (self._entry_spacing(forecast) is not None
                               or self._provisional_entry(forecast) is not None))
        observed_shore = (
            holding_for_actions and bank is not None and 0.0 < bank < ts.obstacle_right_limit_x - self._ref_x
            and gap.x1 <= self._ref_x and abs(gap.x2 - self._ref_x - bank) <= 4.0
        )
        if not (forecast.open_cliff or long_known_gap or open_entry or template_entry or observed_shore):
            return None

        confirmed_ids = {id(lamp) for lamp in forecast.visible}
        lamps = tuple(lamp for lamp in sorted(ts.valid_chandeliers, key=lambda item: item.dist_px)
                      if lamp.anchor_x < gap.x2 and lamp.bbox.x1 >= gap.x1
                      and lamp.bbox.w >= (70 if ts.grounded else _MIN_PARTIAL_LAMP_PX)
                      and (id(lamp) in confirmed_ids or self._moving_lamp(lamp, ts.t, speed, recent_lamps)))
        vy = pose.vy if pose.grounded else 0.75 * pose.vy + 0.25 * measured_vy
        return _RouteFrame(ts, forecast, dt, pose.y, vy, lamps, carried)

    def _bridge_ground(
        self, ts: TrackedState, forecast: CliffForecast | None, previous: _Pose | None,
    ) -> _RouteFrame | None:
        p = ts.perception
        player = p.player
        if (self._missing_ground_t is not None or previous is None or not previous.grounded
                or p.state != GameState.PLAYING or p.is_transition or p.is_rush or p.rush_ending or p.obstacles
                or player.detected or player.shielded or player.shield_center_y is not None
                or player.unboxed_shield_center_y is not None or ts.eff_feet_y is None
                or abs(ts.eff_feet_y - ts.floor_y) > 18.0):
            return None
        dt = ts.t - previous.t
        if not _MIN_FRAME_S <= dt <= _MAX_FRAME_S:
            return None
        forecast, carried = self._continue_entry(ts, forecast, bridged_player=True)
        if forecast is None or carried is None:
            return None
        return _RouteFrame(ts, forecast, dt, previous.y, 0.0, (), carried, wait_only=True)

    def _continue_entry(
        self, ts: TrackedState, forecast: CliffForecast | None, *, bridged_player: bool = False,
    ) -> tuple[CliffForecast | None, Chandelier | None]:
        previous = self._entry_evidence
        if previous is None:
            return forecast, None

        p = ts.perception
        edge = p.next_cliff_dist_px
        age = ts.t - previous.t
        speed = previous.forecast.speed_px_s
        if (not (0.0 < age <= _ENTRY_MEMORY_S and ts.grounded and p.has_ground_under_player
                 and (p.player.on_ground or bridged_player))
                or edge is None or abs((previous.edge - edge) - speed * age) > 12.0
                or not any(abs(gap.x1 - self._ref_x - edge) <= 8.0 and gap.x2 >= ts.obstacle_right_limit_x - 3
                           for gap in p.cliffs)):
            self._entry_evidence = None
            return forecast, None

        if forecast is not None:
            spacing = forecast.spacing_px
            previous_spacing = previous.forecast.spacing_px
            incompatible = (
                forecast.bank_px is not None
                or (forecast.first_px is not None and abs(forecast.first_px - previous.forecast.first_px) > 24.0)
                or (forecast.speed_trusted and abs(forecast.speed_px_s - speed) > 100.0)
                or (spacing is not None and (spacing[0] > previous_spacing[1] + 18.0
                                             or spacing[1] < previous_spacing[0] - 18.0))
            )
            if incompatible:
                self._entry_evidence = None
                return forecast, None
            if forecast.speed_trusted and self._entry_spacing(forecast) is not None:
                return forecast, _move_lamp(previous.lamp, previous.edge - edge)

        # Revalidate the entry geometry on this frame. This copy can extend
        # launch preparation for two or three frames, never authorize a hook.
        measured = replace(previous.forecast, edge_px=edge, visible=(), observed_lamps=0,
                           upcoming_px=tuple(px - previous.edge + edge for px in previous.forecast.upcoming_px))
        return measured, _move_lamp(previous.lamp, previous.edge - edge)

    @staticmethod
    def _moving_lamp(
        lamp: Chandelier, now: float, speed: float,
        recent: tuple[tuple[float, tuple[Chandelier, ...]], ...],
    ) -> bool:
        box = lamp.bbox
        # An independently confirmed current outline helps when a cropped
        # view failed to accumulate scene-level lamp evidence. No invisible
        # portion of the outline is used to cast the ray.
        return len(recent) == 2 and _has_lamp_shape(box, full=False) and all(
            any(abs(other.bbox.x1 - box.x1 - speed * (now - t)) <= 7.0
                and abs(other.bbox.y1 - box.y1) <= 9 and abs(other.bbox.y2 - box.y2) <= 9
                and other.bbox.w >= 55 and _has_lamp_shape(other.bbox, full=False)
                for other in prior)
            for t, prior in recent
        )

    def ground_plan(
        self, frame: _RouteFrame, baseline_reason: str | None, cliff_trigger: float, ready_s: float,
    ) -> CliffPlan | None:
        ts, forecast = frame.ts, frame.forecast
        p = ts.perception
        edge = p.next_cliff_dist_px
        if frame.wait_only:
            entry = self._entry_evidence
            if (entry is not None and edge is not None and baseline_reason == "jump_for_chandelier"
                    and edge > max(entry.launch_edge, cliff_trigger) + self._fast_speed(forecast.speed_px_s) * frame.frame_s):
                return self._keep_entry(frame, entry, edge, "wait")
            return None
        if (not (ts.grounded and p.has_ground_under_player and p.player.on_ground) or edge is None
                or edge <= max(cliff_trigger, _EDGE_RESERVE_PX)
                or baseline_reason not in (None, "jump_for_chandelier")):
            return None

        dt = frame.frame_s
        vx = forecast.speed_px_s
        last_safe_launch = (edge - max(cliff_trigger, _EDGE_RESERVE_PX)) / self._fast_speed(vx)
        if self._shore_reachable(frame, ts.floor_y, self._jump_vy):
            return self._plan(frame, "baseline", "shore", "shore_on_jump_arc", forecast.bank_px)
        deferred = self._later_entry(frame, edge, cliff_trigger, ready_s)
        if deferred is not None:
            return deferred
        if baseline_reason == "jump_for_chandelier":
            probe = self._probe_entry(frame, edge, cliff_trigger)
            if probe is not None:
                return probe

        # A distant cliff without a verified alternate launch calls for
        # the ordinary approach.
        if edge > 0.26 * vx:
            return None

        start = self._ground_window(frame, 0.0, ready_s)
        future = next((window for i in range(1, _RECHECK_FRAMES + 1) if i * dt <= last_safe_launch
                       if (window := self._ground_window(frame, i * dt, ready_s)) is not None), None)
        if start is not None:
            if baseline_reason is not None or (future is None and last_safe_launch >= dt):
                return self._window_plan(frame, "jump", "entry_window_open", start)
            return self._window_plan(frame, "baseline", "entry_window_still_ahead", future or start)
        if future is not None:
            return self._window_plan(frame, "wait", "entry_window_opens_after_wait", future)
        if forecast.upcoming_px:
            return self._plan(frame, "baseline", "relay", "await_visible_lamp", forecast.upcoming_px[0])
        return self._plan(frame, "baseline", "unknown", "no_verified_launch_window")

    @staticmethod
    def _provisional_entry(forecast: CliffForecast) -> float | None:
        first = getattr(forecast, "provisional_first_px", None)
        support = getattr(forecast, "provisional_support", 0)
        if (forecast.first_px is None and first is not None and support >= _MIN_TEMPLATE_SUPPORT
                and 60.0 <= first <= min(125.0, 0.16 * forecast.speed_px_s)):
            return first
        return None

    def _probe_entry(self, frame: _RouteFrame, edge: float, cliff_trigger: float) -> CliffPlan | None:
        forecast = frame.forecast
        ts = frame.ts
        first = self._provisional_entry(forecast)
        dt = frame.frame_s
        speed = self._fast_speed(forecast.speed_px_s)
        if first is None or edge - max(cliff_trigger, _EDGE_RESERVE_PX) < 0.16 * speed:
            return None
        target = next((lamp for lamp in ts.valid_chandeliers
                       if lamp.bbox.x2 >= ts.obstacle_right_limit_x - 3 and lamp.bbox.w >= 70
                       and _has_lamp_shape(lamp.bbox, full=False)
                       and abs(lamp.bbox.x1 + 0.5 * _LAMP_WIDTH - self._ref_x - edge - first) <= 24.0), None)
        if target is None:
            return None

        # Expiring a probe restores the current approach. Leave enough
        # distance for that approach to remain eligible after two samples.
        minimum = self._cfg.grapple_min_dist_px + ts.vx_px_s * self._cfg.grapple_approach_lead_s
        jitter = self._cfg.dist_jitter_px if self._cfg.enable_human_jitter else 0.0
        if target.dist_px < minimum + jitter + 2 * dt * speed:
            return None

        probe = self._entry_probe
        if probe is None or edge > probe[1] + 35.0:
            probe = ts.t, edge, 0
        start, start_edge, frames = probe
        self._entry_probe = start, start_edge, frames + 1
        if frames >= _RECHECK_FRAMES or ts.t - start + dt > _PROBE_MAX_S:
            return None
        return self._plan(frame, "wait", "unknown", "confirm_entry_lamp", target.dist_px)

    @staticmethod
    def _entry_spacing(forecast: CliffForecast) -> tuple[float, float] | None:
        first = forecast.first_px
        spacing = forecast.spacing_px
        if (forecast.support < _MIN_TEMPLATE_SUPPORT or first is None
                or not 60.0 <= first <= min(125.0, 0.16 * forecast.speed_px_s)
                or spacing is None):
            return None
        lo, hi = spacing
        if not 235.0 <= lo <= hi <= lo + min(75.0, lo * 0.20):
            return None
        return spacing

    def _later_entry(self, frame: _RouteFrame, edge: float, cliff_trigger: float, ready_s: float) -> CliffPlan | None:
        forecast = frame.forecast
        spacing = self._entry_spacing(forecast)
        if spacing is None:
            return None
        lo, hi = spacing
        first_px = edge + forecast.first_px
        entry_lamp = next((lamp for lamp in frame.lamps if abs(self._entry_center(frame, lamp) - first_px) <= 28.0),
                          None)
        entry_observed = entry_lamp is not None and forecast.observed_lamps > 0
        if entry_lamp is None:
            entry_lamp = frame.carried_entry_lamp
        if entry_lamp is None:
            return None
        speed = forecast.speed_px_s
        dt = frame.frame_s
        # Once selected, keep the launch position in scene coordinates.
        # Re-estimating it from each frame interval would move the decision
        # even when the cliff and confirmed first lamp are consistent.
        entry = self._entry_evidence
        reserve = max(cliff_trigger, _EDGE_RESERVE_PX)
        launch_edge = entry.launch_edge if entry is not None else reserve + self._fast_speed(speed) * dt
        latest_edge = entry.latest_edge if entry is not None else max(reserve, launch_edge - speed * dt)
        launch = max(0.0, (edge - launch_edge) / speed) if edge > latest_edge else 0.0
        if launch > 0.38:
            return None

        observed_first = first_px
        next_lo = observed_first + lo
        next_hi = observed_first + hi
        next_lamp = next((lamp for lamp in frame.lamps if next_lo - 18.0 <= lamp.dist_px <= next_hi + 18.0
                          and lamp is not entry_lamp), None)
        if next_lamp is not None:
            candidates = (next_lamp,)
            target_px = next_lamp.dist_px
        else:
            if not any(next_lo - 30.0 <= px <= next_hi + 30.0 for px in forecast.upcoming_px):
                return None
            if forecast.bank_px is not None and forecast.bank_px <= next_hi + 50.0:
                return None
            # These are two geometric bounds for launch preparation only.
            # The air planner still requires a current confirmed outline.
            width = max(120, entry_lamp.bbox.w)
            candidates = tuple(
                replace(_move_lamp(entry_lamp, entry_lamp.dist_px - px),
                        bbox=replace(entry_lamp.bbox, x1=round(self._ref_x + px - width / 2),
                                     x2=round(self._ref_x + px + width / 2)))
                for px in (next_lo - 10.0, next_hi + 10.0)
            )
            target_px = (next_lo + next_hi) * 0.5

        primary = self._shared_entry_window(frame, candidates, launch, ready_s)
        later = (self._shared_entry_window(frame, candidates, launch + dt, ready_s)
                 if primary is not None and launch > 0.0 else primary)
        if primary is None or later is None:
            if entry is not None and frame.carried_entry_lamp is not None:
                # A short numerical wobble is compatible with the earlier
                # verified window when the player and same edge agree.
                if launch > 0.0:
                    return self._keep_entry(frame, entry, edge, "wait")
                age = frame.ts.t - entry.t
                if edge >= latest_edge and abs(age - entry.plan.launch_delay_s) <= dt:
                    return self._keep_entry(frame, entry, edge, "jump")
            self._entry_evidence = None
            return None
        start, end, narrowest = primary
        if entry is None:
            first_window = self._ground_window(
                replace(frame, lamps=(entry_lamp,)), 0.0, ready_s, sample_s=min(_ENTRY_SAMPLE_S, 0.5 * dt),
            )
            if first_window is not None:
                first_width = first_window.end - first_window.start
                if first_width >= 0.075 and narrowest * 3 < first_width:
                    return None

        action = "jump" if launch == 0.0 else "wait"
        plan = replace(self._plan(frame, action, "skip", "next_lamp_from_edge_jump", target_px, start, end),
                       launch_delay_s=launch)
        if entry_observed:
            self._entry_evidence = _EntryEvidence(frame.ts.t, edge, forecast, entry_lamp, launch_edge, latest_edge, plan)
        return plan

    @staticmethod
    def _keep_entry(frame: _RouteFrame, entry: _EntryEvidence, edge: float, action: str) -> CliffPlan:
        before = entry.plan
        age = frame.ts.t - entry.t
        return replace(
            before, action=action, reason="keep_confirmed_entry", applied=False,
            target_px=before.target_px - entry.edge + edge,
            observed_lamps=frame.forecast.observed_lamps,
            launch_delay_s=max(0.0, (edge - entry.launch_edge) / frame.forecast.speed_px_s),
            window_start_s=max(0.0, before.window_start_s - age),
            window_end_s=max(0.0, before.window_end_s - age),
        )

    def _entry_center(self, frame: _RouteFrame, lamp: Chandelier) -> float:
        if lamp.bbox.x2 >= frame.ts.obstacle_right_limit_x - 3:
            return lamp.bbox.x1 + 0.5 * _LAMP_WIDTH - self._ref_x
        return lamp.dist_px

    def _shared_entry_window(
        self, frame: _RouteFrame, lamps: tuple[Chandelier, ...], launch: float, ready_s: float,
    ) -> tuple[float, float, float] | None:
        speed = frame.forecast.speed_px_s
        step = min(_ENTRY_SAMPLE_S, 0.5 * frame.frame_s)
        windows = []
        for lamp in lamps:
            for roll in (self._slow_speed(speed), self._fast_speed(speed)):
                window = self._ground_window(replace(frame, lamps=(lamp,)), launch, ready_s,
                                             speed=roll, sample_s=step)
                if window is None or window.end - window.start + 1e-8 < _MIN_ENTRY_WINDOW_S:
                    return None
                windows.append(window)
        # Different plausible trajectories have different windows. Report a
        # real sample interval, with the narrowest span used for comparison.
        by_start = sorted(windows, key=lambda window: window.start)
        representative = by_start[len(by_start) // 2]
        width = min(window.end - window.start for window in windows)
        return representative.start, representative.end, width

    def first_hook_ascent_conflict(self, frame: _RouteFrame, jump_t: float) -> bool:
        """Identify a one-frame downward pose correction during a confirmed rise."""
        ts = frame.ts
        if (len(self._recent_poses) != self._recent_poses.maxlen
                or not 0.0 < ts.vy_px_s <= 240.0 or ts.eff_feet_y is None or ts.eff_feet_y >= 450.0):
            return False
        oldest, rising, previous, current = self._recent_poses
        clock_vy = self._jump_vy + self._cfg.gravity_px_s2 * (ts.t - jump_t)
        # A small reversal near the real apex is plausible. Require both
        # the jump clock and several successive silhouettes to support ascent.
        if not (
            jump_t <= oldest.t
            and clock_vy <= -180.0
            and previous.vy < 0.0
            and oldest.center_y > rising.center_y > previous.center_y
            and oldest.center_y - current.center_y >= 8.0
            and 0.0 < current.center_y - previous.center_y <= 8.0
        ):
            return False

        # The ray fit uses the tracked instantaneous velocity. During a
        # roll it can briefly disagree with the change in body center.
        # Check these segments against the jump clock instead.
        for before, after in ((oldest, rising), (rising, previous), (previous, current)):
            dt = after.t - before.t
            mid_jump_s = (before.t - jump_t) + 0.5 * dt
            expected_dy = (self._jump_vy + self._cfg.gravity_px_s2 * mid_jump_s) * dt
            if (abs(after.x - before.x) > 10.0 + 240.0 * dt
                    or abs(after.center_y - before.center_y - expected_dy) > 15.0):
                return False
        return True

    def observed_pull_up_vy(self, shot_t: float) -> float | None:
        if len(self._recent_poses) < 3:
            return None
        oldest, previous, current = tuple(self._recent_poses)[-3:]
        if not (
            oldest.t > shot_t and oldest.center_y - current.center_y >= 6.0
            and all(
                -1100.0 * (after.t - before.t) - 8.0 <= after.center_y - before.center_y < 0.0
                and abs(after.x - before.x) <= 10.0 + 240.0 * (after.t - before.t)
                for before, after in ((oldest, previous), (previous, current))
            )
        ):
            return None
        return (current.center_y - previous.center_y) / (current.t - previous.t)

    def air_plan(
        self, frame: _RouteFrame, baseline_lamp: Chandelier | None, ready_s: float,
    ) -> tuple[CliffPlan | None, Chandelier | None]:
        ts, forecast = frame.ts, frame.forecast
        if (ts.grounded or ts.perception.player.on_ground or ts.perception.has_ground_under_player
                or not math.isfinite(max(0.0, ready_s))):
            return None, None

        if self._shore_reachable(frame, frame.y, frame.vy):
            return self._plan(frame, "baseline", "shore", "shore_on_current_arc", forecast.bank_px), None

        dt = frame.frame_s
        # No prediction can advance either cooldown. Show its prospective
        # window only if it fits in the short lookahead.
        first = math.ceil(max(0.0, ready_s - 1e-9) / dt)
        windows = self._windows(frame, frame.y, frame.vy, 0.0,
                                tuple(i * dt for i in range(first, _RECHECK_FRAMES + 1)))
        if not windows:
            if forecast.upcoming_px:
                return self._plan(frame, "baseline", "relay", "await_visible_lamp", forecast.upcoming_px[0]), None
            return self._plan(frame, "baseline", "unknown", "no_verified_hook_window"), None

        window = windows[0]
        if ready_s > 0.0:
            return self._window_plan(frame, "wait", "hook_cooldown", window), None
        if window.start == 0.0:
            if baseline_lamp is not None:
                # There is only one key. Pressing it cannot choose a different
                # target when the ordinary controller would press it too.
                if baseline_lamp is window.lamp:
                    return self._window_plan(frame, "hook", "hook_window_open", window), None
                return self._plan(frame, "baseline", "unknown", "ordinary_hook_available"), None
            return self._window_plan(frame, "hook", "hook_window_open", window), window.lamp

        if baseline_lamp is not None and not self._safe_to_wait(frame, baseline_lamp, window):
            return self._plan(frame, "baseline", "unknown", "keep_ordinary_hook"), None
        return self._window_plan(frame, "wait", "hook_window_opens_after_wait", window), None

    def observe_landing(
        self, ts: TrackedState, forecast: CliffForecast | None, *, holding: bool,
    ) -> _LandingFrame | None:
        flight = self._flight.update(ts, holding=holding)
        p, player = ts.perception, ts.perception.player
        if (holding or p.state != GameState.PLAYING or p.is_transition or p.is_rush or p.rush_ending or p.obstacles
                or player.shielded or player.shield_center_y is not None or player.unboxed_shield_center_y is not None
                or p.has_ground_under_player or ts.grounded or player.on_ground or not math.isfinite(ts.t)):
            self._landing_frames.clear()
            return None

        recent = tuple(self._landing_frames)
        self._landing_frames.append(ts)
        if (forecast is None or not forecast.speed_trusted or not math.isfinite(forecast.speed_px_s)
                or forecast.speed_px_s <= 0.0 or forecast.bank_px is None):
            return None
        speed, bank = forecast.speed_px_s, forecast.bank_px
        if not (0.0 < bank < ts.obstacle_right_limit_x - self._ref_x and any(
            gap.x1 <= self._ref_x < gap.x2 and abs(gap.x2 - self._ref_x - bank) <= 4.0 for gap in p.cliffs
        )):
            return None
        dt = ts.t - recent[-1].t if recent else 0.0
        if not _MIN_FRAME_S <= dt <= _MAX_FRAME_S:
            return None

        # The older geometry filter rejects a player box if its center
        # overlaps a lamp. Near the shore, the fitted body trajectory and
        # the lamp's separately scrolling right edge can corroborate both.
        confirmed = {id(lamp) for lamp in forecast.visible}
        lamps = tuple(
            lamp for lamp in sorted(ts.valid_chandeliers, key=lambda item: item.dist_px)
            if 0.0 < lamp.dist_px <= bank - _MIN_LAMP_BANK_PX
            and lamp.bbox.x2 < ts.obstacle_right_limit_x - 3
            and lamp.bbox.w >= 96 and _has_lamp_shape(lamp.bbox, full=False)
            and (id(lamp) in confirmed or self._moving_short_lamp(lamp, ts.t, speed, recent))
        )
        measured = self._measured_short_descent(ts, recent) if lamps else None
        return _LandingFrame(ts, forecast, flight, measured, lamps, dt)

    def _measured_short_descent(
        self, ts: TrackedState, recent: tuple[TrackedState, ...],
    ) -> tuple[float, float] | None:
        # A short ray needs much less history than a trusted floor-crossing
        # estimate. Check a fresh descent independently of the longer fit.
        if len(recent) != 2:
            return None
        oldest, previous, current = (self._short_body_center(sample) for sample in (*recent, ts))
        if oldest is None or previous is None or current is None:
            return None
        dt, span = ts.t - recent[-1].t, ts.t - recent[0].t
        if not (_MIN_FRAME_S <= dt <= _MAX_FRAME_S and _MIN_FRAME_S <= span - dt <= _MAX_FRAME_S):
            return None
        gravity = self._cfg.gravity_px_s2
        vy = (current - previous) / dt + 0.5 * gravity * dt
        if not (155.0 <= vy <= 800.0 and abs(vy - ts.vy_px_s) <= 300.0
                and abs(oldest - (current - vy * span + 0.5 * gravity * span**2)) <= 9.0):
            return None
        return current, vy

    def _short_body_center(self, ts: TrackedState) -> float | None:
        player = ts.perception.player
        box, feet = player.bbox, ts.eff_feet_y
        if (not player.detected or box is None or feet is None or not 16 <= box.w <= 84 or not 23 <= box.h <= 89
                or abs(box.cx - self._ref_x) > 38.0):
            return None
        center_feet = box.cy + _BODY_CENTER_TO_FEET_PX
        if not abs(center_feet - feet) <= 25.0 or any(
            lamp.bbox.x1 - 3 <= box.x1 <= box.x2 <= lamp.bbox.x2 + 3
            and lamp.bbox.y1 - 3 <= box.y1 <= box.y2 <= lamp.bbox.y2 + 3
            for lamp in (*ts.perception.chandeliers, *ts.valid_chandeliers)
        ):
            return None
        return center_feet

    @staticmethod
    def _moving_short_lamp(
        lamp: Chandelier, now: float, speed: float,
        recent: tuple[TrackedState, ...],
    ) -> bool:
        return len(recent) == 2 and all(
            _MIN_FRAME_S <= now - sample.t <= 2.0 * _MAX_FRAME_S
            and any(other.bbox.x2 > lamp.bbox.x2
                    and abs(other.bbox.x2 - lamp.bbox.x2 - speed * (now - sample.t)) <= 7.0
                    and abs(other.bbox.y1 - lamp.bbox.y1) <= 6 and abs(other.bbox.y2 - lamp.bbox.y2) <= 6
                    and other.bbox.w >= 96 and _has_lamp_shape(other.bbox, full=False)
                    for other in sample.valid_chandeliers)
            for sample in recent
        )

    def landing_plan(
        self, frame: _LandingFrame, ready_s: float,
    ) -> tuple[CliffPlan | None, Chandelier | None]:
        """Compare the current free-flight arc with visible terminal hook windows."""
        forecast, flight = frame.forecast, frame.flight
        bank, speed = forecast.bank_px, forecast.speed_px_s
        if bank is None or math.isnan(ready_s):
            return None, None
        margin = flight.landing_margin_px(bank, speed) if flight is not None else None
        measured = frame.measured_descent
        bank_eta = bank / self._fast_speed(speed)
        if margin is None:
            # Only use the short descent fit when the visible bank is late
            # even at the fast end of the measured scroll speed.
            if measured is None:
                return None, None
            y_at_bank, _ = self._fall(*measured, bank_eta)
            if y_at_bank < frame.ts.floor_y + _LANDING_HEIGHT_RESERVE_PX:
                return None, None

        def plan(
            action: str, route: str, reason: str, target: float,
            start: float | None = None, end: float | None = None,
        ) -> CliffPlan:
            return CliffPlan(
                action, route, reason, target_px=target, speed_px_s=speed, speed_trusted=True,
                window_start_s=start, window_end_s=end, observed_lamps=forecast.observed_lamps,
                template_support=forecast.support, landing_bank_px=bank, landing_margin_px=margin,
                flight_samples=flight.samples if margin is not None else 0,
            )

        if margin is not None:
            if margin >= 0.0:
                return plan("baseline", "shore", "landing_margin_sufficient", bank), None
            if flight.predict_y(bank_eta) < frame.ts.floor_y + _LANDING_HEIGHT_RESERVE_PX:
                return plan("baseline", "shore", "landing_margin_uncertain", bank), None

        # Probe the second input frame as an advisory window, including when
        # the release cooldown prevents any shot on this frame.
        dt = frame.frame_s
        delays = tuple(i * dt for i in range(_RECHECK_FRAMES + 1) if i * dt >= ready_s - 1e-9)
        for delay in delays:
            lamp = self._short_hook(frame, delay, fitted=margin is not None)
            if lamp is None:
                continue
            if delay == 0.0 and ready_s <= 0.0:
                return plan("hook", "relay", "landing_short_hook", lamp.dist_px, 0.0, 0.0), lamp
            return plan("wait", "relay", "landing_short_window_ahead", lamp.dist_px, delay, delay), None

        later = next((target for target in forecast.upcoming_px if _SHORT_HOOK_MAX_PX < target < bank), None)
        if later is not None:
            return plan("baseline", "relay", "landing_await_visible_lamp", later), None
        return plan("baseline", "unknown", "landing_margin_short", bank), None

    def _short_hook(self, frame: _LandingFrame, delay: float, *, fitted: bool) -> Chandelier | None:
        speed = frame.forecast.speed_px_s
        flight = frame.flight
        cfg = self._cfg
        if fitted and flight is not None and flight.observation_age_s <= frame.frame_s:
            y, vy = predict_ballistic_y(
                flight.feet_y, flight.vy_px_s, delay, flight.gravity_px_s2, flight.max_fall_vy_px_s,
            )
            lo, hi = _SHORT_HOOK_MIN_PX, _SHORT_HOOK_MAX_PX
        elif not fitted and frame.measured_descent is not None:
            y, vy = self._fall(*frame.measured_descent, delay)
            lo, hi = 21.0, 90.0
        else:
            return None
        if not 267.0 <= y <= 348.0 or not 155.0 <= vy <= 800.0:
            return None

        lags = (
            replace(cfg, grapple_input_lag_s=max(0.0, cfg.grapple_input_lag_s - _SHORT_HOOK_LAG_PAD_S)),
            replace(cfg, grapple_input_lag_s=cfg.grapple_input_lag_s + _SHORT_HOOK_LAG_PAD_S),
        )
        fast_speed = self._fast_speed(speed)
        extension_s = _SHORT_HOOK_EXTENSION_RESERVE_S
        first_reach_s = delay + lags[-1].grapple_input_lag_s + extension_s
        # The more forward hand seen with a steep claw leaves less room on
        # the right of the lamp. Reserve extension time after the late input,
        # moving the lamp at the fast end of the measured scroll.
        claw_x = (self._ref_x + max(cfg.grapple_hand_dx_px, _SHORT_HOOK_FORWARD_HAND_PX)
                  + cfg.grapple_claw_vx_px_s * extension_s)
        for lamp in frame.lamps:
            distance = lamp.dist_px - speed * delay
            width = max(_LAMP_WIDTH, lamp.bbox.w)
            right = lamp.bbox.x2 - 0.12 * width - _SHORT_HOOK_INSET_PX
            if not lo <= distance <= hi or right - fast_speed * first_reach_s < claw_x:
                continue
            # These are short casts across the still-visible right half of a
            # lamp. A left crop cannot extend the hitbox towards the claw.
            if all(
                (hit := _ray_chandelier_contact(
                    y + sign * (5.0 + 45.0 * delay), vy + sign * 75.0, scroll, self._ref_x,
                    _move_lamp(lamp, scroll * delay), config, 420.0,
                    catch_top_ratio=0.12, inset_px=_SHORT_HOOK_INSET_PX,
                )) is not None and hit <= _SHORT_HOOK_CONTACT_S
                for config in lags
                for scroll in (self._slow_speed(speed), fast_speed)
                for sign in (-1, 1)
            ):
                return lamp
        return None

    def _pose(self, ts: TrackedState, vy: float) -> _Pose | None:
        p = ts.perception
        player = p.player
        box = player.bbox
        feet = ts.eff_feet_y
        if (
            p.state != GameState.PLAYING or p.is_transition or p.is_rush or p.rush_ending or p.obstacles
            or not player.detected or player.shielded or player.shield_center_y is not None
            or player.unboxed_shield_center_y is not None or box is None or feet is None
            or not all(math.isfinite(v) for v in (ts.t, feet, vy, ts.vx_px_s))
            or not 16 <= box.w <= 84 or not 23 <= box.h <= 89 or abs(box.cx - self._ref_x) > 45.0
            or abs(box.cy + _BODY_CENTER_TO_FEET_PX - feet) > 20.0
            or any(lamp.bbox.x1 <= box.cx <= lamp.bbox.x2 and lamp.bbox.y1 - 5 <= box.cy <= lamp.bbox.y2
                   for lamp in ts.valid_chandeliers)
        ):
            return None
        y = ts.floor_y if ts.grounded else 0.5 * (feet + box.cy + _BODY_CENTER_TO_FEET_PX)
        return _Pose(ts.t, box.cx, box.cy, y, vy, ts.grounded)

    def _fall(self, y: float, vy: float, t: float) -> tuple[float, float]:
        cfg = self._cfg
        return predict_ballistic_y(y, vy, t, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)

    def _fast_speed(self, speed: float) -> float:
        return speed + max(20.0, 0.035 * speed)

    def _slow_speed(self, speed: float) -> float:
        return max(1.0, 2.0 * speed - self._fast_speed(speed))

    def _shore_reachable(self, frame: _RouteFrame, y: float, vy: float) -> bool:
        bank = frame.forecast.bank_px
        if bank is None or not math.isfinite(bank) or bank < 0.0:
            return False
        t = (bank + 18.0) / self._slow_speed(frame.forecast.speed_px_s) + frame.frame_s
        bank_y, _ = self._fall(y + 8.0, vy + 70.0, t)
        return bank_y <= frame.ts.floor_y - 18.0

    def _ground_window(
        self, frame: _RouteFrame, launch: float, ready_s: float, *, speed: float | None = None,
        sample_s: float | None = None, max_shot_s: float = math.inf,
    ) -> _Window | None:
        cfg = self._cfg
        dt = frame.frame_s
        if not frame.lamps:
            return None
        # Leave room for the tap release frame, the full two-sigma hold
        # duration, and the same post-tap and post-grapple cooldowns.
        tap_s = (min(cfg.tap_max_ms, cfg.tap_mean_ms + 2 * cfg.tap_sd_ms)
                 if cfg.enable_human_jitter else cfg.tap_mean_ms) / 1000.0
        tap_frames = math.ceil(tap_s / dt)
        ready_after_launch = max(ready_s - launch, (tap_frames + 1) * dt + cfg.grapple_after_jump_min_s)
        step = dt if sample_s is None else sample_s
        first = math.ceil((ready_after_launch - 1e-9) / step)
        last = math.floor(min(0.53, max_shot_s - launch) / step)
        windows = self._windows(frame, frame.ts.floor_y, self._jump_vy, launch,
                                tuple(i * step for i in range(first, last + 1)),
                                first_only=True, speed=speed, sample_s=step)
        return windows[0] if windows else None

    def _windows(
        self, frame: _RouteFrame, start_y: float, start_vy: float, launch_s: float,
        delays: tuple[float, ...], *, first_only: bool = False, speed: float | None = None,
        sample_s: float | None = None,
    ) -> tuple[_Window, ...]:
        windows: list[_Window] = []
        step = frame.frame_s if sample_s is None else sample_s
        # Group only adjacent samples for the same lamp. Gaps and a change
        # in first contact produce distinct windows.
        for delay in delays:
            shot_t = launch_s + delay
            y, vy = self._fall(start_y, start_vy, delay)
            lamp = self._verified_contact(frame, y, vy, shot_t, speed=speed)
            if lamp is not None:
                if (windows and windows[-1].lamp is lamp
                        and shot_t - windows[-1].end <= step + 1e-8):
                    windows[-1] = replace(windows[-1], end=shot_t)
                elif first_only and windows:
                    break
                else:
                    windows.append(_Window(lamp, shot_t, shot_t))
            elif first_only and windows:
                break
        return tuple(windows)

    def _verified_contact(
        self, frame: _RouteFrame, y: float, vy: float, wait: float, *, speed: float | None,
    ) -> Chandelier | None:
        if not frame.lamps or y < self._cfg.grapple_min_player_y - 10 or y > self._cfg.grapple_safe_catch_y:
            return None
        cfg = self._cfg
        vx = frame.forecast.speed_px_s if speed is None else speed
        low, high = self._slow_speed(vx), self._fast_speed(vx)
        fast_fall = not frame.ts.grounded and frame.vy >= 620.0
        catch_top_ratio = 0.12 if fast_fall else 0.22
        max_catch_y = cfg.grapple_safe_catch_y - (5.0 if fast_fall else 10.0)
        pose_pad = 4.0 if fast_fall else 6.0
        vy_pad = 50.0 if fast_fall else 70.0
        for lamp in frame.lamps:
            target = _move_lamp(lamp, vx * wait)
            if not 35.0 <= target.dist_px <= cfg.grapple_ray_max_dist_px + max(0.0, vx - cfg.default_vx_px_s) * 0.16:
                continue
            contact = _ray_chandelier_contact(
                y, vy, vx, self._ref_x, target, cfg, max_catch_y,
                catch_top_ratio=catch_top_ratio, inset_px=_HIT_INSET_PX,
            )
            if contact is None or contact > _MAX_CONTACT_S:
                continue
            # Sweep opposing scroll and pose errors, keeping the ray inside
            # the catch band with room for the swing to arrest the fall.
            if not frame.ts.grounded and not all(
                (hit := _ray_chandelier_contact(
                    y + sign * (pose_pad + 45.0 * wait), vy + sign * vy_pad, scroll, self._ref_x,
                    _move_lamp(lamp, scroll * wait), cfg, max_catch_y,
                    catch_top_ratio=catch_top_ratio, inset_px=_HIT_INSET_PX,
                )) is not None and hit <= _MAX_CONTACT_S
                for scroll in (low, high) for sign in (-1, 1)
            ):
                continue

            # A nearer raw lamp may intercept the same key press. If the
            # first contact is ambiguous, keep the ordinary action.
            if any(other is not lamp and other.dist_px < lamp.dist_px
                   and (hit := _ray_chandelier_contact(
                       y, vy, vx, self._ref_x, _move_lamp(other, vx * wait), cfg, max_catch_y,
                       catch_top_ratio=0.12,
                   )) is not None and hit <= contact + 0.010 for other in frame.ts.valid_chandeliers):
                continue
            return lamp
        return None

    def _safe_to_wait(self, frame: _RouteFrame, baseline: Chandelier, window: _Window) -> bool:
        cfg = self._cfg
        # Preserve all low/fast rescue attempts and keep a useful current
        # near shot when the next proposal involves a different lamp.
        if (baseline is not window.lamp or frame.ts.eff_feet_y >= 450.0
                or max(frame.vy, frame.ts.vy_px_s) >= 500.0):
            return False
        # A later ray alone is insufficient to delay an available hook.
        forecast = frame.forecast
        if not forecast.open_cliff or forecast.bank_px is not None:
            return False
        spacing = forecast.spacing_px
        wide_observed_spacing = (
            forecast.evidence_source == "observed"
            and spacing is not None and spacing[0] > _MIN_WIDE_LAMP_SPACING_PX
        )
        if not wide_observed_spacing and self._entry_spacing(forecast) is None:
            return False

        y, _ = self._fall(frame.y + 12.0, frame.vy + 100.0, window.start + _MAX_CONTACT_S)
        return y <= min(460.0, cfg.grapple_safe_catch_y - 55.0)

    def _plan(
        self, frame: _RouteFrame, action: str, route: str, reason: str, target: float | None = None,
        start: float | None = None, end: float | None = None,
    ) -> CliffPlan:
        forecast = frame.forecast
        return CliffPlan(action, route, reason, target_px=target, speed_px_s=forecast.speed_px_s,
                         speed_trusted=forecast.speed_trusted, window_start_s=start, window_end_s=end,
                         observed_lamps=forecast.observed_lamps, template_support=forecast.support)

    def _window_plan(self, frame: _RouteFrame, action: str, reason: str, window: _Window) -> CliffPlan:
        earlier = any(-100.0 <= lamp.dist_px < window.lamp.dist_px for lamp in frame.lamps)
        route = "skip" if earlier else "relay"
        return self._plan(frame, action, route, reason, window.lamp.dist_px, window.start, window.end)
