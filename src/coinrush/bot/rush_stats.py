"""Observe RUSH boundaries and read samples from the gameplay HUD in the log worker."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import re

import cv2
import numpy as np

from coinrush.scoring import coin_points


FRAME_GAP_S = 0.20
_BOUNDARY_GAP_S = 1.25
_SAMPLES = 3
_MAX_ROUNDS = 12
_TILE_H = 76
_HUD_COLUMNS = (slice(603, 644), slice(687, 725))
_DIGITS = re.compile(r"[0-9]{1,5}")
ReadRows = Callable[[bytes], list[tuple[int, str]]]


@dataclass(eq=False)
class _Sample:
    t: float
    roi: tuple[np.ndarray, ...] = ()


@dataclass
class _Boundary:
    before: tuple[_Sample, ...]
    after: list[_Sample] = field(default_factory=list)

    @property
    def window(self) -> list[float]:
        return [round(self.before[-1].t, 3), round(self.after[0].t, 3)]


@dataclass
class _Round:
    first_seen: float
    last_seen: float
    entry: _Boundary | None
    exit: _Boundary | None = None
    interrupted_by: str | None = None

    def samples(self) -> list[_Sample]:
        return [s for b in (self.entry, self.exit) if b for s in (*b.before, *b.after)]


def _sample_hud(t: float, canvas: np.ndarray) -> _Sample:
    # The light card under each number anchors reading to the gameplay HUD.
    if canvas.shape == (720, 1280, 3) and np.count_nonzero(canvas[26:40, (643, 721)] > 210) > 70:
        return _Sample(t, tuple(cv2.cvtColor(canvas[25:42, x], cv2.COLOR_BGR2GRAY) for x in _HUD_COLUMNS))
    return _Sample(t)


def _ocr_samples(samples: list[_Sample], read_rows: ReadRows) -> dict[_Sample, tuple[int, int]]:
    samples = [sample for sample in dict.fromkeys(samples) if sample.roi]
    if not samples:
        return {}
    tiles = np.full((len(samples) * 4 * _TILE_H, 220), 255, np.uint8)
    for i, sample in enumerate(samples):
        for j, roi in enumerate(sample.roi):
            for k, scale in enumerate((2, 3)):
                row = (i * 4 + j * 2 + k) * _TILE_H
                enlarged = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                tiles[row + 10 : row + 10 + enlarged.shape[0], 95 : 95 + enlarged.shape[1]] = enlarged
                # A synthetic label helps WinRT segment isolated short digit strings.
                cv2.putText(tiles[row : row + _TILE_H], "COIN", (6, 10 + 14 * scale),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38 * scale, 0, 2)
    ok, png = cv2.imencode(".png", tiles)
    if not ok:
        return {}

    reads: list[set[int]] = [set() for _ in range(len(samples) * 2)]
    for y, line in read_rows(png.tobytes()):
        tile, offset = divmod(y, _TILE_H)
        token = line.strip().removeprefix("COIN ").strip()
        if 0 <= tile < len(samples) * 4 and 15 <= offset <= 55 and _DIGITS.fullmatch(token):
            reads[tile // 2].add(int(token))
    return {
        sample: (next(iter(gold)), next(iter(silver)))
        for sample, gold, silver in zip(samples, reads[::2], reads[1::2])
        if len(gold) == len(silver) == 1
    }


def _counts(boundary: _Boundary, reads: dict[_Sample, tuple[int, int]]) -> tuple[tuple[int, int] | None, str | None]:
    before, after = boundary.before, boundary.after
    if after[0].t - before[-1].t > _BOUNDARY_GAP_S:
        return None, "boundary_gap"
    a, b = reads.get(before[-1]), reads.get(after[0])
    if a is None or b is None:
        return None, "boundary_hud_unreadable"
    if a != b:
        return None, "boundary_counts_changed"
    neighbors = [reads[s] for s in (*before, *after) if s in reads]
    if any(g > h or s > t for (g, s), (h, t) in zip(neighbors, neighbors[1:])):
        return None, "non_monotonic_hud"
    if neighbors.count(a) < 3:
        return None, "boundary_hud_unconfirmed"
    return a, None


class RushStats:
    """Two distinct stable frames confirm a mode change. Flash frames can bridge it."""

    def __init__(self) -> None:
        self.entry_count = 0
        self.omitted_rounds = 0
        self._rounds: list[_Round] = []
        self._active: _Round | None = None
        self._mode: bool | None = None
        self._candidate: tuple[bool, _Sample] | None = None
        self._recent: deque[_Sample] = deque(maxlen=_SAMPLES)
        self._after: _Boundary | None = None
        self._stable_t: float | None = None
        self._images_discarded = False

    def interrupt(self, reason: str) -> None:
        if self._active is not None:
            self._active.interrupted_by = reason
        self._mode = None
        self._active = None
        self._candidate = None
        self._recent.clear()
        self._after = None
        self._stable_t = None

    def observe(self, t: float, rush: bool, transition: bool, canvas: np.ndarray) -> float | None:
        if self._stable_t is not None and t - self._stable_t > _BOUNDARY_GAP_S:
            self.interrupt("transition_gap")
        if transition:
            return None

        self._stable_t = t
        sample = _sample_hud(t, canvas)
        if rush == self._mode:
            self._candidate = None
            self._append(sample)
            return None
        if self._candidate is None or self._candidate[0] != rush:
            self._candidate = (rush, sample)
            return None

        first = self._candidate[1]
        self._candidate = None
        boundary = _Boundary(tuple(self._recent)) if self._mode is not None else None
        self._recent.clear()
        self._after = None
        entered = rush and self._mode is False
        if rush:
            self.entry_count += int(entered)
            if len(self._rounds) < _MAX_ROUNDS:
                self._active = _Round(first.t, sample.t, boundary)
                self._rounds.append(self._active)
                self._after = boundary
            else:
                self.omitted_rounds += 1
        elif self._active is not None:
            self._active.exit = boundary
            self._after = boundary
            self._active = None
        self._mode = rush
        self._append(first)
        self._append(sample)
        return first.t if entered else None

    def _append(self, sample: _Sample) -> None:
        self._recent.append(sample)
        if self._after is not None:
            self._after.after.append(sample)
            if len(self._after.after) == _SAMPLES:
                self._after = None
        if self._active is not None:
            self._active.last_seen = sample.t

    @property
    def has_rounds(self) -> bool:
        return bool(self._rounds or self.omitted_rounds)

    @property
    def needs_ocr(self) -> bool:
        return any(r.entry and r.exit for r in self._rounds)

    def discard_images(self) -> None:
        self._images_discarded = True
        for round_ in self._rounds:
            for sample in round_.samples():
                sample.roi = ()

    def summary(self, read_rows: ReadRows | None) -> dict:
        return {
            "observed_entry_count": self.entry_count,
            "omitted_rounds": self.omitted_rounds,
            "rounds": [self._summarize_round(r, read_rows) for r in self._rounds],
        }

    def _summarize_round(self, round_: _Round, read_rows: ReadRows | None) -> dict:
        entry, exit_ = round_.entry, round_.exit
        start = entry.window if entry else None
        end = exit_.window if exit_ else None
        entry_counts = exit_counts = None
        if entry is None or exit_ is None:
            reason = "entry_unobserved" if entry is None else (round_.interrupted_by or "exit_unobserved")
        elif self._images_discarded:
            reason = "hud_worker_busy"
        elif read_rows is None:
            reason = "hud_ocr_unavailable"
        else:
            try:
                reads = _ocr_samples(round_.samples(), read_rows)
                entry_counts, entry_reason = _counts(entry, reads)
                exit_counts, exit_reason = _counts(exit_, reads)
                reason = entry_reason or exit_reason
            except (OSError, RuntimeError, ValueError, cv2.error):
                reason = "hud_ocr_failed"

        delta = None
        if entry_counts is not None and exit_counts is not None:
            gold, silver = (b - a for a, b in zip(entry_counts, exit_counts))
            if min(gold, silver) < 0:
                reason = "non_monotonic_hud"
            else:
                delta = {"gold": gold, "silver": silver, "coin_point": coin_points(gold, silver)}
        return {
            "start_s": start[1] if start else None,
            "end_s": end[1] if end else None,
            "duration_s": round(end[1] - start[1], 3) if start and end else None,
            "first_seen_s": round(round_.first_seen, 3),
            "last_seen_s": round(round_.last_seen, 3),
            "entry_window_s": start,
            "exit_window_s": end,
            "entry_hud": dict(zip(("gold", "silver"), entry_counts)) if entry_counts is not None else None,
            "exit_hud": dict(zip(("gold", "silver"), exit_counts)) if exit_counts is not None else None,
            "delta": delta,
            "unknown_reason": reason,
            "interrupted_by": round_.interrupted_by,
        }
