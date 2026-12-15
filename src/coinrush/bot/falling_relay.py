"""Check catch windows during a fast fall over an open cliff."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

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


def _matches_lamp(
    lamp: Chandelier, previous: Chandelier, shift: float, *, right_limit: int | None = None,
) -> bool:
    box, prior = lamp.bbox, previous.bbox
    return (
        prior.x1 > box.x1 and abs(prior.x1 - box.x1 - shift) <= 8.0
        and abs(prior.y1 - box.y1) <= 6 and abs(prior.y2 - box.y2) <= 6
        and (
            right_limit is None or max(prior.x2, box.x2) >= right_limit - 3
            or (prior.x2 > box.x2 and abs(prior.x2 - box.x2 - shift) <= 8.0)
        )
    )


class FallingRelay:
    """Keep consecutive visible poses and predict without changing any input state."""

    def __init__(self, cfg: BotConfig, ref_x: int) -> None:
        self._cfg = cfg
        self._ref_x = ref_x
        self._samples: deque[_Sample] = deque(maxlen=5)
        self._recheck: _Recheck | None = None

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

    def arm_recheck(self, recheck: _Recheck) -> None:
        self._recheck = recheck

    def rechecked_hook(self, ts: TrackedState) -> tuple[CliffPlan, Chandelier] | None:
        recheck, self._recheck = self._recheck, None
        scroll = ts.vx_px_s
        if recheck is None or not self._samples or not 635.0 <= scroll <= 1200.0:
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
        delays: tuple[float, ...], brake_y: float,
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        cfg, scroll = self._cfg, ts.vx_px_s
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
