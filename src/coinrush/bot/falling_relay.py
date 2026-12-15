"""Find the last observed catch window during a fast fall over an open cliff."""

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


@dataclass(frozen=True)
class _Sample:
    t: float
    y: float
    lamps: tuple[Chandelier, ...]


class FallingRelay:
    """Keep consecutive visible poses and predict without changing any input state."""

    def __init__(self, cfg: BotConfig, ref_x: int) -> None:
        self._cfg = cfg
        self._ref_x = ref_x
        self._samples: deque[_Sample] = deque(maxlen=3)

    def reset(self) -> None:
        self._samples.clear()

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
        seen = {id(lamp) for lamp in p.chandeliers}
        lamps = tuple(
            lamp for lamp in ts.valid_chandeliers
            if id(lamp) in seen and x < lamp.bbox.x1 < lamp.bbox.x2 <= right
            and _has_lamp_shape(lamp.bbox, full=False)
        )
        self._samples.append(_Sample(ts.t, y, lamps))

    def plan(self, ts: TrackedState) -> tuple[CliffPlan, Chandelier | None] | None:
        scroll = ts.vx_px_s
        if len(self._samples) != 3 or not 635.0 <= scroll <= 1200.0:
            return None
        oldest, previous, current = self._samples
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
            if not any(
                other.bbox.x1 > box.x1 and abs(other.bbox.x1 - box.x1 - scroll * dt) <= 8.0
                and abs(other.bbox.y1 - box.y1) <= 6 and abs(other.bbox.y2 - box.y2) <= 6
                for other in previous.lamps
            ):
                continue
            if (plan := self._last_window(ts, lamp, y, vy, dt)) is not None:
                return plan, lamp if plan.action == "hook" else None
        return None

    def _last_window(self, ts: TrackedState, lamp: Chandelier, y: float, vy: float, dt: float) -> CliffPlan | None:
        cfg, scroll = self._cfg, ts.vx_px_s
        nominal_lag = cfg.grapple_input_lag_s
        if not 0.0 <= nominal_lag < _MAX_INPUT_LAG_S:
            return None

        # Omit offsets outside the supported range so a boundary delay can
        # contribute at most once per angle.
        delays = tuple(lag for offset in _CLAW_DELAY_OFFSETS_S
                       if 0.0 <= (lag := nominal_lag + offset) < _MAX_INPUT_LAG_S)
        gravity, terminal_vy = cfg.gravity_px_s2, cfg.max_fall_vy_px_s
        brake_y = min(549.0, ts.floor_y - 13.0)
        hands = ((cfg.grapple_hand_dx_px, cfg.grapple_hand_dy_px, 1.0), _STEEP_CLAW)

        def support(wait: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
            later_y, later_vy = predict_ballistic_y(y, vy, wait, gravity, terminal_vy)
            # Evaluate future inputs against the same visible pixels after scrolling.
            # Do not reconstruct the portion of a lamp beyond the screen.
            x = self._ref_x + scroll * wait

            def catches(hand: tuple[float, float, float], lag: float) -> bool:
                contact = _contact_time(cfg, lamp.bbox, x, later_y, later_vy, scroll, hand, lag, _LAMP_INSET_PX)
                if contact is None:
                    return False
                contact_y, _ = predict_ballistic_y(later_y, later_vy, contact, gravity, terminal_vy)
                return contact_y <= brake_y

            ordinary, steep = hands
            return (tuple(lag for lag in delays if catches(ordinary, lag)),
                    tuple(lag for lag in delays if catches(steep, lag)))

        ordinary, steep = support(0.0)
        if nominal_lag not in ordinary and nominal_lag not in steep:
            return None
        if len(ordinary) + len(steep) < 3 or any(sum(map(len, support(wait))) >= 2 for wait in (dt, 2.0 * dt)):
            return None

        # A steep claw can overshoot an exposed sliver from above. At the
        # crop edge, an intersection that needs the longest delay alone
        # leaves too much uncertainty to send the input.
        clipped = lamp.bbox.x2 >= ts.obstacle_right_limit_x - 3
        verified = not clipped or any(lag < delays[-1] for lag in steep)
        return CliffPlan(
            "hook" if verified else "baseline", "falling_relay",
            "falling_relay_last_window" if verified else "falling_relay_uncertain",
            target_px=lamp.dist_px, speed_px_s=scroll, speed_trusted=True,
            window_start_s=0.0, window_end_s=0.0, observed_lamps=len(self._samples[-1].lamps),
        )
