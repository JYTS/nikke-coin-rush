"""Track the scrolling RUSH coin word from visual detections."""

from __future__ import annotations

import math
from collections import deque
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
_LAMP_X2 = VisionConfig().playfield_x2 - 4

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
_SPEED_WINDOW_S = 0.14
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


def _coin_grid(coins: tuple[Collectible, ...]) -> tuple[float, dict[int, int]] | None:
    """Recover the shared horizontal lattice and the observed five-bit columns."""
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
        return None

    scores = [4 * count for count in votes]
    for shift, weight in ((1, 3), (2, 2), (3, 1), (4, 1)):
        for i, score in enumerate(votes):
            scores[(i + shift) % _PHASE_BINS] += weight * score
            scores[(i - shift) % _PHASE_BINS] += weight * score
    peak = max(range(_PHASE_BINS), key=scores.__getitem__)
    origin = _SCAN_X1 + peak * _PITCH / _PHASE_BINS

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


def _match_coins(coins: tuple[Collectible, ...]) -> tuple[float, str] | None:
    grid = _coin_grid(coins)
    if grid is None:
        return None
    origin, masks = grid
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
    if not votes:
        return None

    ranked = sorted(votes, key=lambda phase: sum(score for _, score in votes[phase]), reverse=True)
    best = votes[ranked[0]]
    best_score = sum(score for _, score in best)
    if best_score < 8:
        return None
    if len(ranked) > 1 and best_score - sum(score for _, score in votes[ranked[1]]) < 3:
        return None

    center = origin + (ranked[0] + _H_CENTER_COLUMN) * _PITCH
    return center, "coins:" + "".join(letter for letter, _ in best)


def _front_lamp(lamps: tuple[Chandelier, ...], target_x: float) -> Chandelier | None:
    best = None
    error = 16.0
    for lamp in lamps:
        box = lamp.bbox
        if not (
            _LAMP_X1 < box.x1 < box.x2 < _LAMP_X2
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

    def _observe(self, t: float, center: float) -> bool:
        if not self._samples:
            self._samples.append((t, center))
            self._support = 1
            return True

        last_t, last_x = self._samples[-1]
        dt = t - last_t
        expected_x = last_x - (self._speed or _SPEED_PRIOR) * dt
        center += round((expected_x - center) / _PERIOD) * _PERIOD
        displacement = last_x - center
        if not _MIN_SPEED * dt - 4 <= displacement <= _MAX_SPEED * dt + 4:
            return False
        if self._speed is not None and abs(center - expected_x) > 12 + 220 * dt:
            return False

        while len(self._samples) > 1 and t - self._samples[0][0] > _SPEED_WINDOW_S:
            self._samples.popleft()
        first_t, first_x = self._samples[0]
        span = t - first_t
        if span >= _MIN_SPEED_SAMPLE_S:
            speed = (first_x - center) / span
            if not _MIN_SPEED <= speed <= _MAX_SPEED:
                return False
            self._speed = speed
        self._samples.append((t, center))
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
        if match is not None and self._observe(t, match[0]):
            source = match[1]
        elif self._speed is None or self._support < _MIN_SUPPORT:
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
            visible_lamp=_front_lamp(ts.valid_chandeliers, self._ref_player_x + target_px),
            source=source,
        )
