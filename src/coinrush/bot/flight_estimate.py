"""Short-horizon vertical estimates from measured player contours."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

from coinrush.bot.config import BotConfig
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.vision.types import GameState


_CENTER_TO_FEET_PX = 27.5
_WINDOW_S = 0.175
_MIN_TWO_SAMPLE_SPAN_S = 0.016
_MIN_UNCONFIRMED_LAMP_WIDTH_PX = 110
_MAX_GAP_S = 0.085
_MAX_BRIDGE_S = 0.050
_MIN_SPAN_S = 0.090
_HELD_MIN_SPAN_S = 0.125
_MAX_RMS_PX = 4.0
_MAX_LATEST_ERROR_PX = 6.0
_ISOLATED_ERROR_PX = 8.0
_RECOVERY_LATEST_ERROR_PX = 4.0
_RECOVERY_CENTER_ERROR_PX = 3.0
_RECOVERY_MIN_DESCENT_PX_S = 740.0
_RECOVERY_FLOOR_LOOKAHEAD_S = 0.090
_MAX_RISE_VY_PX_S = 1800.0
_MAX_LANDING_S = 0.85
_WEAK_ACCEL_PX_S2 = 1800.0


@dataclass(frozen=True)
class FlightEstimate:
    """Snapshot for one frame, in screen pixels with positive y downwards."""

    feet_y: float
    vy_px_s: float
    trusted: bool
    samples: int
    phase: str
    gravity_px_s2: float
    max_fall_vy_px_s: float
    floor_y: float
    observation_age_s: float
    fit_error_px: float | None

    def predict_y(self, dt_s: float) -> float:
        """Project the fitted curve. Callers must check trust before acting."""
        if not math.isfinite(dt_s) or dt_s < 0.0:
            raise ValueError("prediction time must be finite and nonnegative")
        y, _ = predict_ballistic_y(
            self.feet_y, self.vy_px_s, dt_s, self.gravity_px_s2, self.max_fall_vy_px_s,
        )
        if not math.isfinite(y):
            raise ValueError("predicted height must be finite")
        return y

    def landing_margin_px(self, bank_px: float, speed_px_s: float) -> float | None:
        """Signed reach at the first descending floor crossing, at constant scroll."""
        if (
            not self.trusted or self.phase != "free_flight"
            or not math.isfinite(bank_px) or not math.isfinite(speed_px_s) or speed_px_s <= 0.0
            or self.feet_y > self.floor_y or self.predict_y(_MAX_LANDING_S) < self.floor_y
        ):
            return None
        if self.feet_y == self.floor_y and self.vy_px_s >= 0.0:
            return -bank_px
        lo, hi = 0.0, _MAX_LANDING_S
        for _ in range(24):
            mid = (lo + hi) * 0.5
            if self.predict_y(mid) < self.floor_y:
                lo = mid
            else:
                hi = mid
        margin = speed_px_s * ((lo + hi) * 0.5) - bank_px
        return margin if math.isfinite(margin) else None


@dataclass(frozen=True)
class _Fit:
    feet_y: float
    vy: float
    gravity: float
    rms: float
    initial_y: float
    initial_vy: float


def _fit_curve(samples: Sequence[tuple[float, float]], gravity: float, cap: float) -> _Fit:
    """Least squares in position with a fitted intercept and capped vertical speed."""
    t0 = samples[0][0]
    points = [(t - t0, y) for t, y in samples]
    duration = points[-1][0]
    mean_t = sum(t for t, _ in points) / len(points)
    variance = sum((t - mean_t) ** 2 for t, _ in points)
    # Capping removes downward displacement from the late samples. The
    # optimal start velocity can be greater than the uncapped value.
    uncapped_vy = sum((t - mean_t) * (y - 0.5 * gravity * t * t) for t, y in points) / variance

    def intercept_and_loss(vy: float) -> tuple[float, float]:
        offsets = [y - predict_ballistic_y(0.0, vy, t, gravity, cap)[0] for t, y in points]
        y0 = sum(offsets) / len(offsets)
        return y0, sum((offset - y0) ** 2 for offset in offsets)

    vy = max(-_MAX_RISE_VY_PX_S, min(cap, uncapped_vy))
    if vy < cap < vy + gravity * duration:
        lo, hi = vy, cap
        ratio = (math.sqrt(5.0) - 1.0) * 0.5
        left = hi - ratio * (hi - lo)
        right = lo + ratio * (hi - lo)
        left_loss = intercept_and_loss(left)[1]
        right_loss = intercept_and_loss(right)[1]
        for _ in range(14):
            if left_loss > right_loss:
                lo, left, left_loss = left, right, right_loss
                right = lo + ratio * (hi - lo)
                right_loss = intercept_and_loss(right)[1]
            else:
                hi, right, right_loss = right, left, left_loss
                left = hi - ratio * (hi - lo)
                left_loss = intercept_and_loss(left)[1]
        vy = (lo + hi) * 0.5
    y0, loss = intercept_and_loss(vy)
    feet, end_vy = predict_ballistic_y(y0, vy, duration, gravity, cap)
    return _Fit(feet, end_vy, gravity, math.sqrt(loss / len(points)), y0, vy)


def _without_isolated_outlier(
    samples: list[tuple[float, float]], max_gravity: float,
) -> list[tuple[float, float]] | None:
    # Constant gravity puts y above the straight line between neighboring
    # positions by g * dt_left * dt_right / 2. The fall cap reduces that offset.
    worst_error = _ISOLATED_ERROR_PX
    worst_index = None
    for i in range(2, len(samples) - 2):
        (left_t, left_y), (t, y), (right_t, right_y) = samples[i - 1 : i + 2]
        if (
            right_t - left_t > _MAX_GAP_S
            or t - samples[0][0] < 0.025 or samples[-1][0] - t < 0.035
        ):
            continue
        dt_left, dt_right = t - left_t, right_t - t
        chord = (left_y * dt_right + right_y * dt_left) / (dt_left + dt_right)
        bend = 0.5 * max_gravity * dt_left * dt_right
        error = max(y - chord, chord - bend - y)
        if error > worst_error:
            worst_error, worst_index = error, i
    if worst_index is None:
        return None
    return samples[:worst_index] + samples[worst_index + 1 :]


def _strong_curvature(samples: Sequence[tuple[float, float]], weak_gravity: float) -> bool:
    first_t, first_y = samples[0]
    last_t, last_y = samples[-1]
    span = last_t - first_t
    # A bounded error at both the interior sample and the interpolated
    # endpoints can shift the chord deviation by twice the center error.
    # Require two real interior observations beyond that weak-motion band.
    first_witness = None
    for t, y in samples[1:-1]:
        elapsed = t - first_t
        weak_bend = 0.5 * weak_gravity * elapsed * (last_t - t)
        chord = first_y + (last_y - first_y) * elapsed / span
        if chord - y > weak_bend + 2.0 * _RECOVERY_CENTER_ERROR_PX:
            if first_witness is None:
                first_witness = t
            elif t - first_witness >= _MIN_TWO_SAMPLE_SPAN_S:
                return True
    return False


class FlightEstimator:
    """Consume exactly one tracked state per frame in chronological order."""

    def __init__(self, cfg: BotConfig, ref_x: int = 445) -> None:
        if not all(
            math.isfinite(x) and x > 0.0
            for x in (cfg.gravity_px_s2, cfg.max_fall_vy_px_s, ref_x)
        ):
            raise ValueError("flight physics and reference x must be finite and positive")
        self._gravities = tuple(dict.fromkeys((cfg.gravity_px_s2, 3500.0, 4400.0)))
        self._weak_gravity = min(_WEAK_ACCEL_PX_S2, min(self._gravities) * 0.55)
        self._cap = cfg.max_fall_vy_px_s
        self._ref_x = ref_x
        self._samples: deque[tuple[float, float]] = deque()
        self.reset()

    def reset(self) -> None:
        self._t: float | None = None
        self._floor: float | None = None
        self._holding = False
        self._clear_segment()

    def _clear_segment(self) -> None:
        self._samples.clear()
        self._fit: FlightEstimate | None = None
        self._rejected = False

    def _measured_feet(self, ts: TrackedState) -> float | None:
        player = ts.perception.player
        box = player.bbox
        if not player.detected or box is None:
            return None
        if (
            not all(math.isfinite(x) for x in (box.x1, box.y1, box.x2, box.y2))
            or not 16 <= box.w <= 90 or not 20 <= box.h <= 100
            or abs(box.cx - self._ref_x) > 45 or not 160 <= box.cy <= ts.floor_y + 40
        ):
            return None
        # A crop inside a lamp could be part of the lamp. An unconfirmed
        # narrow lamp can also be the player's own somersault contour.
        lamps = (
            *ts.valid_chandeliers,
            *(lamp for lamp in ts.perception.chandeliers if lamp.bbox.w >= _MIN_UNCONFIRMED_LAMP_WIDTH_PX),
        )
        if any(
            lamp.bbox.x1 - 3 <= box.x1 <= box.x2 <= lamp.bbox.x2 + 3
            and lamp.bbox.y1 - 3 <= box.y1 <= box.y2 <= lamp.bbox.y2 + 3
            for lamp in lamps
        ):
            return None
        return box.cy + _CENTER_TO_FEET_PX

    def _bridge(self, t: float) -> FlightEstimate | None:
        fit = self._fit
        if fit is None or not fit.trusted or self._holding or self._rejected:
            return None
        age = t - self._samples[-1][0]
        if age > _MAX_BRIDGE_S:
            return None
        y, vy = predict_ballistic_y(fit.feet_y, fit.vy_px_s, age, fit.gravity_px_s2, self._cap)
        return replace(fit, feet_y=y, vy_px_s=vy, observation_age_s=age)

    def _fit_ballistic(self, samples: Sequence[tuple[float, float]]) -> _Fit:
        candidates = [_fit_curve(samples, g, self._cap) for g in self._gravities]
        best = min(candidates, key=lambda f: f.rms)
        # Similar residuals cannot identify gravity over a short or noisy
        # window. Blend the plausible curves instead of jumping between them.
        noise_var = max(0.5**2, best.rms**2)
        weights = [
            math.exp(-0.5 * len(samples) * (curve.rms**2 - best.rms**2) / noise_var)
            for curve in candidates
        ]
        gravity = sum(w * curve.gravity for w, curve in zip(weights, candidates)) / sum(weights)
        return _fit_curve(samples, gravity, self._cap)

    def _recover(self, positions: list[tuple[float, float]], floor: float) -> FlightEstimate | None:
        inliers = _without_isolated_outlier(positions, max(self._gravities))
        if inliers is None or not _strong_curvature(inliers, self._weak_gravity):
            return None
        first_t, first_y = inliers[0]
        last_t, last_y = inliers[-1]
        fit = self._fit_ballistic(inliers)
        if (
            fit.rms > _MAX_RMS_PX or abs(last_y - fit.feet_y) > _RECOVERY_LATEST_ERROR_PX
            or fit.vy < _RECOVERY_MIN_DESCENT_PX_S
            or predict_ballistic_y(
                fit.feet_y, fit.vy, _RECOVERY_FLOOR_LOOKAHEAD_S, fit.gravity, self._cap,
            )[0] >= floor
            or any(
                abs(y - predict_ballistic_y(
                    fit.initial_y, fit.initial_vy, t - first_t, fit.gravity, self._cap,
                )[0]) > _MAX_LATEST_ERROR_PX
                for t, y in inliers
            )
        ):
            return None
        weak = _fit_curve(inliers, self._weak_gravity, self._cap)
        mean_vy = (last_y - first_y) / (last_t - first_t)
        if mean_vy < self._cap * 0.92 and weak.rms - fit.rms < 0.32:
            return None
        return FlightEstimate(
            fit.feet_y, fit.vy, True, len(inliers), "free_flight", fit.gravity, self._cap,
            floor, 0.0, fit.rms,
        )

    def update(self, ts: TrackedState, *, holding: bool = False) -> FlightEstimate | None:
        p = ts.perception
        if (
            p.state != GameState.PLAYING or p.is_transition or p.is_rush
            or not math.isfinite(ts.t) or not math.isfinite(ts.floor_y) or ts.floor_y <= 0.0
            or (self._t is not None and ts.t <= self._t)
        ):
            self.reset()
            return None

        if holding != self._holding or ts.floor_y != self._floor:
            self._clear_segment()
        self._t, self._floor, self._holding = ts.t, ts.floor_y, holding
        if ts.floor_contact or (
            p.has_ground_under_player and ts.grounded and p.player.detected and p.player.on_ground
        ):
            self._clear_segment()
            return None

        samples = self._samples
        if samples and ts.t - samples[-1][0] > _MAX_GAP_S:
            self._clear_segment()
        feet = self._measured_feet(ts)
        if feet is None:
            return self._bridge(ts.t)

        prior = self._fit
        if samples:
            last_t, last_feet = samples[-1]
            age = ts.t - last_t
            if prior is not None and prior.trusted:
                contradicts = abs(feet - prior.predict_y(age)) > 9.0 + 55.0 * age
            else:
                dy = feet - last_feet
                contradicts = not -_MAX_RISE_VY_PX_S * age - 10.0 <= dy <= self._cap * age + 10.0
            if contradicts:
                # A false contour and a catch/release can both cause a
                # large innovation. Withhold trust until the next pose.
                if not self._rejected:
                    self._rejected = True
                    return None
                self._clear_segment()
                prior = None
        self._rejected = False

        # Keep the newest observation without letting dense capture fill
        # the time window with nearly coincident samples.
        if len(samples) >= 2 and ts.t - samples[-2][0] < _MIN_TWO_SAMPLE_SPAN_S:
            samples.pop()
        samples.append((ts.t, feet))
        while ts.t - samples[0][0] > _WINDOW_S:
            samples.popleft()

        span = ts.t - samples[0][0]
        if span < 0.025:
            return FlightEstimate(
                feet, 0.0, False, len(samples), "holding" if holding else "uncertain",
                self._gravities[0], self._cap, ts.floor_y, 0.0, None,
            )

        positions = list(samples)
        fit = self._fit_ballistic(positions)
        min_span = _HELD_MIN_SPAN_S if holding else _MIN_SPAN_S
        trusted = False
        if (
            len(positions) >= (5 if holding else 4) and span >= min_span
            and fit.rms <= _MAX_RMS_PX and abs(feet - fit.feet_y) <= _MAX_LATEST_ERROR_PX
        ):
            # The weak curve represents motion that can be explained by a
            # stalled contour, ceiling glide or a pull with modest curvature.
            weak = _fit_curve(positions, self._weak_gravity, self._cap)
            average_vy = (feet - samples[0][1]) / span
            near_terminal = average_vy >= self._cap * 0.92 and (not holding or average_vy >= 850.0)
            separates_curvature = weak.rms - fit.rms >= (0.55 if holding else 0.32)
            continuous = prior is not None and prior.trusted and not holding and fit.rms <= weak.rms
            trusted = near_terminal or separates_curvature or continuous

        phase = "free_flight" if trusted else "holding" if holding else "uncertain"
        self._fit = FlightEstimate(
            fit.feet_y, fit.vy, trusted, len(positions), phase, fit.gravity, self._cap,
            ts.floor_y, 0.0, fit.rms,
        )
        if (
            not holding and len(positions) >= 6 and span >= _MIN_SPAN_S
            and (fit.rms > _MAX_RMS_PX or abs(feet - fit.feet_y) > _MAX_LATEST_ERROR_PX)
        ):
            # A recovered estimate is evidence for this measured frame
            # only. Keep the original fit for bridging and mode changes.
            recovered = self._recover(positions, ts.floor_y)
            if recovered is not None:
                return recovered
        return self._fit
