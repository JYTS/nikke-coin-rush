"""Choose jump and hook windows from current cliff observations."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from coinrush.bot.config import BotConfig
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
_RECHECK_FRAMES = 2
_HIT_INSET_PX = 5.0
_MAX_CONTACT_S = 0.145
_BODY_CENTER_TO_FEET_PX = 27.5
_MIN_PARTIAL_LAMP_PX = 85
_MIN_TEMPLATE_SUPPORT = 3
_PROBE_MAX_S = 0.070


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


@dataclass(frozen=True)
class _Pose:
    t: float
    x: float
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
        self._recent_lamps: deque[tuple[float, tuple[Chandelier, ...]]] = deque(maxlen=2)
        self.reset()

    def reset(self) -> None:
        self._prev_pose: _Pose | None = None
        self._recent_lamps.clear()
        self._entry_probe: tuple[float, float, int] | None = None

    def observe(self, ts: TrackedState, forecast: CliffForecast | None, eff_vy: float) -> _RouteFrame | None:
        prev = self._prev_pose
        self._prev_pose = self._pose(ts, eff_vy)
        pose = self._prev_pose
        if pose is None:
            self.reset()
            return None
        dt = pose.t - prev.t if prev is not None else 0.0
        contiguous = _MIN_FRAME_S <= dt <= _MAX_FRAME_S
        if not contiguous or prev.grounded != pose.grounded:
            self._recent_lamps.clear()
            self._entry_probe = None
        recent_lamps = tuple(self._recent_lamps)
        self._recent_lamps.append((pose.t, ts.valid_chandeliers))
        if not contiguous or prev.grounded != pose.grounded or forecast is None:
            return None

        # Reject boxes that jump to a lamp or disagree with the vertical
        # motion. The center tolerates a changing bottom during a roll.
        expected_y, _ = self._fall(prev.y, prev.vy, dt)
        if abs(pose.x - prev.x) > 10.0 + 240.0 * dt or abs(pose.y - expected_y) > 12.0:
            return None
        measured_vy = (pose.y - prev.y) / dt + 0.5 * self._cfg.gravity_px_s2 * dt
        if not pose.grounded and abs(measured_vy - pose.vy) > 360.0:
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
        if not (forecast.open_cliff or long_known_gap or open_entry or template_entry):
            return None

        confirmed_ids = {id(lamp) for lamp in forecast.visible}
        lamps = tuple(lamp for lamp in sorted(ts.valid_chandeliers, key=lambda item: item.dist_px)
                      if lamp.anchor_x < gap.x2 and lamp.bbox.x1 >= gap.x1
                      and lamp.bbox.w >= (70 if ts.grounded else _MIN_PARTIAL_LAMP_PX)
                      and (id(lamp) in confirmed_ids or self._moving_lamp(lamp, ts.t, speed, recent_lamps)))
        vy = pose.vy if pose.grounded else 0.75 * pose.vy + 0.25 * measured_vy
        return _RouteFrame(ts, forecast, dt, pose.y, vy, lamps)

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
        if entry_lamp is None:
            return None
        speed = forecast.speed_px_s
        dt = frame.frame_s
        # Aim a frame ahead of the normal cliff trigger. Include the
        # first possible launch and the next sample in the comparison.
        launch_edge = max(cliff_trigger, _EDGE_RESERVE_PX) + self._fast_speed(speed) * dt
        launch = max(0, math.ceil((edge - launch_edge) / (speed * dt) - 1e-9)) * dt
        if launch > 0.38:
            return None

        observed_first = self._entry_center(frame, entry_lamp)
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
        if primary is None:
            return None
        if launch > 0.0 and self._shared_entry_window(frame, candidates, launch + dt, ready_s) is None:
            return None
        action = "jump" if launch == 0.0 else "wait"
        return replace(
            self._plan(frame, action, "skip", "next_lamp_from_edge_jump", target_px, *primary),
            launch_delay_s=launch,
        )

    def _entry_center(self, frame: _RouteFrame, lamp: Chandelier) -> float:
        if lamp.bbox.x2 >= frame.ts.obstacle_right_limit_x - 3:
            return lamp.bbox.x1 + 0.5 * _LAMP_WIDTH - self._ref_x
        return lamp.dist_px

    def _shared_entry_window(
        self, frame: _RouteFrame, lamps: tuple[Chandelier, ...], launch: float, ready_s: float,
    ) -> tuple[float, float] | None:
        speed = frame.forecast.speed_px_s
        windows = tuple(
            self._ground_window(replace(frame, lamps=(lamp,)), launch, ready_s, speed=roll)
            for lamp in lamps for roll in (self._slow_speed(speed), self._fast_speed(speed))
        )
        if any(window is None for window in windows):
            return None
        # We will measure the flight again before pressing. Different
        # credible trajectories can get their best shot on different frames.
        if any(window.end - window.start < frame.frame_s - 1e-8 for window in windows):
            return None
        return min(window.start for window in windows), max(window.end for window in windows)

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
        return _Pose(ts.t, box.cx, y, vy, ts.grounded)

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
        first = math.ceil((ready_after_launch - 1e-9) / dt)
        last = math.floor(0.53 / dt)
        windows = self._windows(frame, frame.ts.floor_y, self._jump_vy, launch,
                                tuple(i * dt for i in range(first, last + 1)),
                                first_only=True, speed=speed)
        return windows[0] if windows else None

    def _windows(
        self, frame: _RouteFrame, start_y: float, start_vy: float, launch_s: float,
        delays: tuple[float, ...], *, first_only: bool = False, speed: float | None = None,
    ) -> tuple[_Window, ...]:
        windows: list[_Window] = []
        # Group only adjacent samples for the same lamp. Gaps and a change
        # in first contact produce distinct windows.
        for delay in delays:
            shot_t = launch_s + delay
            y, vy = self._fall(start_y, start_vy, delay)
            lamp = self._verified_contact(frame, y, vy, shot_t, speed=speed)
            if lamp is not None:
                if (windows and windows[-1].lamp is lamp
                        and shot_t - windows[-1].end <= frame.frame_s + 1e-8):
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
        if baseline is not window.lamp or max(frame.vy, frame.ts.vy_px_s) >= 500.0:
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
