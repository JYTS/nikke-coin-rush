"""Track the scrolling RUSH coin word from visual detections."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from statistics import median

from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import Chandelier, Collectible, GameState

_PITCH = 38.65
_PERIOD_COLUMNS = 20
_PERIOD = _PITCH * _PERIOD_COLUMNS
_ROWS = (322, 360, 399, 437, 476)
_SCAN_X1, _SCAN_X2 = 490, 895
_GRID_TOLERANCE = 6.0
_PHASE_BINS = round(_PITCH)
_LAMP_X1 = VisionConfig().playfield_x1 + 4

# Four columns per letter, then a blank. The outside top coins of H
# overlap the chandelier and can be absent from the detections.
_LETTERS = (
    ("R", 0, (31, 20, 22, 9)),
    ("U", 5, (30, 1, 1, 30)),
    ("S", 10, (9, 21, 21, 18)),
    ("H", 15, (15, 4, 4, 15)),
)
_H_CENTER_COLUMN = 16.5

_MIN_SPEED, _MAX_SPEED = 450.0, 1550.0
_SPEED_PRIOR = 980.0
_MIN_SPEED_SAMPLE_S = 0.024
_SPEED_WINDOW_S = 0.68
_RECENT_SPEED_WINDOW_S = 0.22
_MAX_BRIDGE_S = 0.12
_MAX_FRAME_GAP_S = 0.15
_MIN_SUPPORT = 3


@dataclass(frozen=True)
class RushPhase:
    """Observation of the nearest H center at or ahead of the player."""

    target_px: float
    speed_px_s: float
    period_px: float
    support: int
    age_s: float
    visible_lamp: Chandelier | None
    source: str


def _coin_grids(coins: tuple[Collectible, ...]) -> Iterator[tuple[float, dict[int, int]]]:
    """Find distinct horizontal lattices and their observed five-bit columns."""
    points: list[tuple[float, int]] = []
    votes = [0] * _PHASE_BINS
    for coin in coins:
        if coin.kind != "gold_coin":
            continue
        x = coin.bbox.cx
        if not _SCAN_X1 <= x <= _SCAN_X2:
            continue
        y = coin.bbox.cy
        row = round((y - _ROWS[0]) / _PITCH)
        if 0 <= row < len(_ROWS) and abs(y - _ROWS[row]) <= 10:
            points.append((x, 16 >> row))
            votes[round((x - _SCAN_X1) * _PHASE_BINS / _PITCH) % _PHASE_BINS] += 1
    if len(points) < 6:
        return

    scores = [4 * count for count in votes]
    for shift, weight in ((1, 3), (2, 2), (3, 1), (4, 1)):
        for i, score in enumerate(votes):
            scores[(i + shift) % _PHASE_BINS] += weight * score
            scores[(i - shift) % _PHASE_BINS] += weight * score
    excluded: set[int] = set()
    for peak in sorted(range(_PHASE_BINS), key=scores.__getitem__, reverse=True):
        if scores[peak] == 0:
            break
        if peak in excluded:
            continue
        # Suppress neighboring peaks from the same jittered grid. A separate
        # dense overlay may have more coins than the usable letter lattice.
        excluded.update((peak + shift) % _PHASE_BINS for shift in range(-9, 10))
        origin = _SCAN_X1 + peak * _PITCH / _PHASE_BINS
        grid = _fit_grid(points, origin)
        if grid is not None:
            yield grid


def _fit_grid(
    points: list[tuple[float, int]], origin: float,
) -> tuple[float, dict[int, int]] | None:
    offsets = []
    for x, bit in points:
        column = round((x - origin) / _PITCH)
        offset = x - (origin + column * _PITCH)
        if abs(offset) <= _GRID_TOLERANCE:
            offsets.append((column, offset, bit))
    if len(offsets) < 6:
        return None

    adjustment = median(offset for _, offset, _ in offsets)
    masks: dict[int, int] = {}
    for column, offset, bit in offsets:
        if abs(offset - adjustment) <= _GRID_TOLERANCE:
            masks[column] = masks.get(column, 0) | bit
    return origin + adjustment, masks


def _letter_score(
    letter: str, observed: tuple[int, ...], expected: tuple[int, ...],
) -> int:
    if letter == "H":
        left, middle1, middle2, right = observed
        left, right = left & 15, right & 15
        if min(left.bit_count(), right.bit_count()) < 3 or not ((middle1 | middle2) & 4):
            return 0
        observed = (left, middle1, middle2, right)
    missing = sum((need & ~seen).bit_count() for seen, need in zip(observed, expected))
    extra = sum((seen & ~need).bit_count() for seen, need in zip(observed, expected))
    if missing > 4 or extra > 2:
        return 0
    return 12 - 2 * missing - 3 * extra


def _word_votes(origin: float, masks: dict[int, int]) -> dict[int, list[tuple[str, int]]]:
    first = math.ceil((_SCAN_X1 - origin) / _PITCH)
    last = math.floor((_SCAN_X2 - origin) / _PITCH)
    votes: dict[int, list[tuple[str, int]]] = {}
    for column in range(first, last - 2):
        observed = tuple(masks.get(column + i, 0) for i in range(4))
        if sum(bool(mask) for mask in observed) < 3:
            continue
        for letter, offset, expected in _LETTERS:
            score = _letter_score(letter, observed, expected)
            if score >= 4:
                phase = (column - offset) % _PERIOD_COLUMNS
                votes.setdefault(phase, []).append((letter, score))
    return votes


def _match_coins(coins: tuple[Collectible, ...]) -> tuple[float, str] | None:
    candidates: list[tuple[int, float, str]] = []
    for origin, masks in _coin_grids(coins):
        for phase, votes in _word_votes(origin, masks).items():
            score = sum(score for _, score in votes)
            center = origin + (phase + _H_CENTER_COLUMN) * _PITCH
            candidates.append((score, center, "".join(letter for letter, _ in votes)))
    if not candidates:
        return None

    best_score, best_center, letters = max(candidates, key=lambda entry: entry[0])
    if best_score < 8:
        return None
    for score, center, _ in candidates:
        if best_score - score < 3:
            separation = abs((center - best_center + _PERIOD / 2) % _PERIOD - _PERIOD / 2)
            if separation > 2 * _GRID_TOLERANCE:
                return None
    return best_center, "coins:" + letters


def _front_lamp(
    lamps: tuple[Chandelier, ...], target_x: float, player_x: int, right_limit_x: int,
) -> Chandelier | None:
    best = None
    error = 16.0
    for lamp in lamps:
        box = lamp.bbox
        if not (
            _LAMP_X1 < box.x1 < box.x2 < right_limit_x
            and box.cx >= player_x
            and 105 <= box.w <= 165
            and 50 <= box.h <= 125
            and 195 <= box.y1 <= 290
            and 290 <= box.y2 <= 355
            and abs(lamp.anchor_x - box.cx) <= 4
            and abs(lamp.anchor_y - box.y2) <= 4
        ):
            continue
        distance = abs(box.cx - target_x)
        if distance < error:
            best, error = lamp, distance
    return best


def _fit_speed(samples: list[tuple[float, float]]) -> float:
    """Fit position against capture time over distinct observed phases."""
    last_t, last_x = samples[-1]
    sum_t = sum_x = sum_tt = sum_tx = 0.0
    for t, x in samples:
        dt, dx = last_t - t, x - last_x
        sum_t += dt
        sum_x += dx
        sum_tt += dt * dt
        sum_tx += dt * dx
    count = len(samples)
    return (sum_tx - sum_t * sum_x / count) / (sum_tt - sum_t * sum_t / count)


def _regularized_speed(measured: float, span: float) -> float:
    # A short window can differ from the nominal rate by one rendered step.
    # As the window grows, smaller but sustained travel differences matter.
    uncertainty_px = max(5.0, 18.0 - 30.0 * max(0.0, span - _RECENT_SPEED_WINDOW_S))
    drift_px = abs(measured - _SPEED_PRIOR) * span
    confidence = min(1.0, max(0.0, drift_px / uncertainty_px - 1.0))
    return _SPEED_PRIOR + (0.2 + 0.8 * confidence) * (measured - _SPEED_PRIOR)


class RushPhaseTracker:
    """Register the coin word over time and bridge brief visual dropouts."""

    def __init__(self, ref_player_x: int = 445) -> None:
        self._ref_player_x = ref_player_x
        self._samples: deque[tuple[float, float]] = deque()
        self.reset()

    def reset(self) -> None:
        """Discard phase history, including on capture restart or focus loss."""
        self._frame_t: float | None = None
        self._clear_motion()

    def _clear_motion(self) -> None:
        self._samples.clear()
        self._support = 0
        self._speed: float | None = None
        self._motion_speed: float | None = None
        self._pending_step: tuple[float, float] | None = None

    def _is_repeated_phase(self, center: float) -> bool:
        if not self._samples:
            return False
        distance = (center - self._samples[-1][1] + _PERIOD / 2) % _PERIOD - _PERIOD / 2
        return abs(distance) <= 2.0

    def _update_speed(self, t: float) -> bool:
        samples = list(self._samples)
        span = t - samples[0][0]
        if span < _MIN_SPEED_SAMPLE_S:
            return True
        measured = _fit_speed(samples)
        if not _MIN_SPEED <= measured <= _MAX_SPEED:
            # Permit a brief acquisition window for unevenly spaced rendered
            # positions. There is no phase output until a valid rate is measured.
            return self._speed is None and span < 0.10
        if span >= 0.33:
            recent = [sample for sample in samples if t - sample[0] <= _RECENT_SPEED_WINDOW_S]
            recent_span = t - recent[0][0]
            if len(recent) >= 3 and recent_span >= 0.16:
                recent_speed = _fit_speed(recent)
                if (
                    _MIN_SPEED <= recent_speed <= _MAX_SPEED
                    and abs(recent_speed - measured) * recent_span > 20.0
                ):
                    # A persistent change across several rendered steps warrants
                    # starting the speed fit again from the recent motion.
                    self._samples = deque(recent)
                    span, measured = recent_span, recent_speed
        self._motion_speed = measured
        self._speed = _regularized_speed(measured, span)
        return True

    def _matches_render_step(self, displacement: float, prediction_error: float) -> bool:
        if len(self._samples) < 2:
            return False
        step = self._samples[-2][1] - self._samples[-1][1]
        # A capture may skip one rendered position. Admit a double step when
        # both the observed jump and its prediction error fit that cadence.
        return (
            8.0 <= step <= 60.0
            and abs(displacement - 2 * step) <= 6.0
            and prediction_error <= step + 6.0
        )

    def _confirm_render_step(self, t: float, center: float) -> None:
        pending = self._pending_step
        self._pending_step = None
        if pending is None:
            return

        pending_t, pending_x = pending
        last_t, last_x = self._samples[-1]
        speed = self._motion_speed or _SPEED_PRIOR
        dt = t - pending_t
        expected_x = pending_x - speed * dt
        center += round((expected_x - center) / _PERIOD) * _PERIOD
        displacement = pending_x - center
        error = abs(center - expected_x)
        original_error = abs(center - (last_x - speed * (t - last_t)))
        # A one-column phase error can resemble a double step. Retain the
        # skipped position only when the next observation favors that motion.
        if (
            _MIN_SPEED * dt - 6 <= displacement <= _MAX_SPEED * dt + 14
            and error <= 18 + 220 * dt
            and error + 6.0 < original_error
        ):
            self._accept_sample(pending_t, pending_x)

    def _observe(self, t: float, center: float) -> bool:
        if not self._samples:
            self._samples.append((t, center))
            self._support = 1
            return True

        self._confirm_render_step(t, center)
        last_t, last_x = self._samples[-1]
        dt = t - last_t
        expected_x = last_x - (self._motion_speed or _SPEED_PRIOR) * dt
        center += round((expected_x - center) / _PERIOD) * _PERIOD
        displacement = last_x - center
        prediction_error = abs(center - expected_x)
        physically_plausible = _MIN_SPEED * dt - 6 <= displacement <= _MAX_SPEED * dt + 14
        agrees_with_motion = self._motion_speed is None or prediction_error <= 18 + 220 * dt
        if not (physically_plausible and agrees_with_motion):
            if self._matches_render_step(displacement, prediction_error):
                self._pending_step = (t, center)
            return False
        return self._accept_sample(t, center)

    def _accept_sample(self, t: float, center: float) -> bool:
        while len(self._samples) > 1 and t - self._samples[0][0] > _SPEED_WINDOW_S:
            self._samples.popleft()
        self._samples.append((t, center))
        if not self._update_speed(t):
            self._samples.pop()
            return False
        self._support += 1
        return True

    def update(self, ts: TrackedState) -> RushPhase | None:
        perception = ts.perception
        if (
            not perception.is_rush
            or perception.state != GameState.PLAYING
            or perception.is_transition
            or perception.rush_ending
            or not math.isfinite(ts.t)
        ):
            if self._frame_t is not None:
                self.reset()
            return None

        t = ts.t
        if self._frame_t is not None and not 0 < t - self._frame_t <= _MAX_FRAME_GAP_S:
            self.reset()
        self._frame_t = t
        if self._samples and t - self._samples[-1][0] > _MAX_BRIDGE_S:
            self._clear_motion()

        match = _match_coins(perception.collectibles)
        source = "coast"
        repeated = match is not None and self._is_repeated_phase(match[0])
        if not repeated:
            if match is not None and self._observe(t, match[0]):
                source = match[1]
            elif self._pending_step is None and (self._speed is None or self._support < _MIN_SUPPORT):
                # Only a locked phase may bridge missing or inconsistent frames.
                self._clear_motion()
                if match is not None:
                    self._observe(t, match[0])
        if self._speed is None or self._support < _MIN_SUPPORT:
            return None

        last_t, last_x = self._samples[-1]
        age = t - last_t
        target_px = (last_x - self._speed * age - self._ref_player_x) % _PERIOD
        return RushPhase(
            target_px=target_px,
            speed_px_s=self._speed,
            period_px=_PERIOD,
            support=self._support,
            age_s=age,
            visible_lamp=_front_lamp(
                ts.valid_chandeliers,
                self._ref_player_x + target_px,
                self._ref_player_x,
                ts.obstacle_right_limit_x,
            ),
            source=source,
        )
