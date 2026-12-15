"""One-frame recheck for a distant, visible lamp after the first cliff swing.

The live decision uses visible outlines and body motion. The offline
compare_relay_frames probe verifies the actual catch in paired physics branches.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from statistics import median

from coinrush.bot.config import BotConfig
from coinrush.bot.laser_handoff import _center_feet, _contact_time
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.vision.types import Chandelier

# Offline claw-tip and moving-lamp measurements bound the visible extension.
# These are an ensemble for the second ray, never a global input delay.
_SPEEDS = (2250.0, 2274.0, 2300.0)
_LAGS = (0.014, 0.022, 0.028, 0.034, 0.040)
_DISTANT_MIN_PX = 200.0
_WIDE_SPACING_MIN_PX = 610.0
_HAND = (45.0, 31.0, 1.19)


@dataclass(frozen=True)
class _Shot:
    t: float
    target_px: float
    feet: float
    vy: float


@dataclass(frozen=True)
class _Fit:
    lamp: Chandelier
    feet: float
    vy: float
    scroll: float
    frame_s: float


@dataclass(frozen=True)
class _Wait:
    t: float
    fit: _Fit


class WideRelay:
    """Defer one otherwise available shot, then use the freshly verified ray."""

    def __init__(self, cfg: BotConfig, ref_x: int) -> None:
        self._cfg = cfg
        self._x = ref_x
        self._models = tuple(replace(cfg, grapple_claw_vx_px_s=speed) for speed in _SPEEDS)
        self._samples: deque[TrackedState] = deque(maxlen=3)
        self.reset()

    def reset(self) -> None:
        self._samples.clear()
        self._shot: _Shot | None = None
        self._travel = 0.0
        self._pulled_up = False
        self._wait: _Wait | None = None
        self._deferred = False

    def record_hook(self, ts: TrackedState, target: Chandelier | None, vy: float, *, following: bool) -> None:
        self.reset()
        feet = _center_feet(ts, self._x)
        if not following and target is not None and feet is not None and not ts.perception.obstacles:
            self._shot = _Shot(ts.t, target.dist_px, feet, vy)
            self._samples.append(ts)

    def observe(self, ts: TrackedState, *, holding: bool) -> None:
        shot = self._shot
        if shot is None:
            return
        if ts.grounded or ts.perception.is_rush or ts.perception.rush_ending or ts.perception.obstacles:
            self.reset()
            return
        dt = ts.t - self._samples[-1].t
        if not 0.008 <= dt <= 0.050 or not 550.0 <= ts.vx_px_s <= 1200.0:
            self.reset()
            return
        self._travel += ts.vx_px_s * dt
        self._samples.append(ts)
        if holding and not self._pulled_up and (feet := _center_feet(ts, self._x)) is not None:
            free_y, free_vy = self._fall(shot.feet, shot.vy, ts.t - shot.t)
            self._pulled_up = feet <= free_y - 18.0 and ts.vy_px_s <= free_vy - 200.0

    def consider(
        self, ts: TrackedState, ordinary: Chandelier | None, release_t: float, *, can_defer: bool = True,
    ) -> tuple[str, Chandelier, float] | None:
        wait, self._wait = self._wait, None
        shot = self._shot
        if (not self._pulled_up or shot is None or not 0.14 <= ts.t - release_t <= 0.70
                or ts.perception.has_ground_under_player or ts.floor_contact
                or (wait is None and (not can_defer or self._deferred or ordinary is None))):
            return None
        fit = self._fit(ts, shot)
        if fit is None:
            return None
        if wait is not None:
            if ordinary is not None and ordinary is not fit.lamp:
                return None
            if (wait.t == self._samples[-2].t
                    and 0.78 * wait.fit.frame_s <= fit.frame_s <= 1.28 * wait.fit.frame_s
                    and self._matches(fit.lamp, wait.fit.lamp, fit.scroll * fit.frame_s, ts.obstacle_right_limit_x)
                    and min(self._support(fit, 0.0)) >= 3):
                return "hook", fit.lamp, 0.0
            return None
        if ordinary is not fit.lamp or not self._worth_waiting(fit):
            return None
        self._wait = _Wait(ts.t, fit)
        self._deferred = True
        return "wait", fit.lamp, fit.frame_s

    @staticmethod
    def _matches(lamp: Chandelier, earlier: Chandelier, travel: float, right: int) -> bool:
        box, old = lamp.bbox, earlier.bbox
        return (
            old.x1 > box.x1 and abs(old.x1 - box.x1 - travel) <= 9
            and abs(old.y1 - box.y1) <= 5 and abs(old.y2 - box.y2) <= 5
            and (old.x2 >= right - 3 or abs(old.x2 - box.x2 - travel) <= 9)
        )

    def _fit(self, ts: TrackedState, shot: _Shot) -> _Fit | None:
        if len(self._samples) < 3 or self._samples[-1] is not ts or len(ts.valid_chandeliers) != 1:
            return None
        lamp = ts.valid_chandeliers[0]
        box, right = lamp.bbox, ts.obstacle_right_limit_x
        if (not any(lamp is current for current in ts.perception.chandeliers)
                or not (120 <= box.w <= 175 and 40 <= box.h <= 115 and box.x2 < right - 3)
                or not (_DISTANT_MIN_PX <= lamp.dist_px <= 435.0)
                or lamp.dist_px + self._travel - shot.target_px < _WIDE_SPACING_MIN_PX):
            return None
        pts = []
        for sample in self._samples:
            feet = _center_feet(sample, self._x)
            if feet is None:
                return None
            if sample is ts:
                pts.append((feet, box.x1))
                continue
            travel = ts.vx_px_s * (ts.t - sample.t)
            matches = [other for other in sample.valid_chandeliers if self._matches(lamp, other, travel, right)]
            if len(matches) != 1:
                return None
            pts.append((feet, matches[0].bbox.x1))
        (y0, x0), (y1, x1), (y, x) = pts
        oldest, previous, _ = self._samples
        first_dt, last_dt = previous.t - oldest.t, ts.t - previous.t
        if max(first_dt, last_dt) > 1.35 * min(first_dt, last_dt) or last_dt > 0.042:
            return None
        gravity = self._cfg.gravity_px_s2
        first_vy = (y1 - y0) / first_dt + gravity * (0.5 * first_dt + last_dt)
        last_vy = (y - y1) / last_dt + 0.5 * gravity * last_dt
        if (not 380.0 <= last_vy <= 1200.0 or abs(first_vy - last_vy) > 145.0
                or abs(last_vy - ts.vy_px_s) > 215.0):
            return None
        span = first_dt + last_dt
        scroll = (x0 - x) / span
        if abs((x0 - x1) / first_dt - (x1 - x) / last_dt) > 130.0 or abs(scroll - ts.vx_px_s) > 100.0:
            return None
        fitted_vy = median((first_vy, last_vy, (y - y0) / span + 0.5 * gravity * span))
        return _Fit(lamp, y, fitted_vy, scroll, last_dt)

    def _fall(self, feet: float, vy: float, dt: float) -> tuple[float, float]:
        return predict_ballistic_y(feet, vy, dt, self._cfg.gravity_px_s2, self._cfg.max_fall_vy_px_s)

    def _support(self, fit: _Fit, wait: float) -> tuple[int, ...]:
        feet, vy = self._fall(fit.feet, fit.vy, wait)
        return tuple(
            sum(self._catches(model, fit, wait, lag, feet, vy, fit.scroll, inset=2.0, brake=550.0) for lag in _LAGS)
            for model in self._models
        )

    def _catches(
        self, model: BotConfig, fit: _Fit, wait: float, lag: float,
        feet: float, vy: float, scroll: float, *, inset: float, brake: float,
        hand: tuple[float, float, float] = _HAND,
    ) -> bool:
        contact = _contact_time(model, fit.lamp.bbox, self._x + scroll * wait, feet, vy, scroll, hand, lag, inset)
        return contact is not None and self._fall(feet, vy, contact)[0] < brake

    def _worth_waiting(self, fit: _Fit) -> bool:
        # Protect a contact near the longest plausible delay before waiting.
        # The following frame itself must still show the same moving outline.
        if any(
            self._catches(model, fit, 0.0, 0.041, fit.feet + 2.0, fit.vy + 25.0, scroll, inset=0.0, brake=555.0)
            for model in self._models for scroll in (fit.scroll - 20.0, fit.scroll + 20.0)
        ):
            return False
        return (
            sum(self._support(fit, 0.0)) <= 2
            and min(self._support(fit, fit.frame_s)) >= 3
            and not self._ordinary_window_closes(fit)
        )

    def _ordinary_window_closes(self, fit: _Fit) -> bool:
        # Keep a verified ordinary window when even a favorable projection
        # misses its safe height on the following frame. Weak ordinary
        # support alone cannot overrule the distant claw's evidence.
        cfg = self._cfg
        lag = cfg.grapple_input_lag_s
        hand = (cfg.grapple_hand_dx_px, cfg.grapple_hand_dy_px, 1.0)
        speeds = (fit.scroll - 15.0, fit.scroll + 15.0)
        brake = cfg.grapple_safe_catch_y
        if not all(
            self._catches(
                cfg, fit, 0.0, lag, fit.feet + 2.0, fit.vy + 25.0, speed, inset=2.0, brake=brake, hand=hand,
            )
            for speed in speeds
        ):
            return False
        wait = 0.90 * fit.frame_s
        feet, vy = self._fall(fit.feet - 2.0, fit.vy - 25.0, wait)
        return not any(
            self._catches(cfg, fit, wait, lag, feet, vy, speed, inset=0.0, brake=brake + 8.0, hand=hand)
            for speed in speeds
        )
