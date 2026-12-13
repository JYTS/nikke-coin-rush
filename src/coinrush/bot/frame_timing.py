"""Bounded timing samples for observed gameplay and legacy trace intervals."""

from __future__ import annotations

import random

import numpy as np

_MAX_SAMPLES_PER_METRIC = 32_768


class _Samples:
    def __init__(self) -> None:
        self.values: list[float] = []
        self.count = 0
        self._rng = random.Random(0)

    def add(self, value: float) -> None:
        self.count += 1
        if self.count <= _MAX_SAMPLES_PER_METRIC:
            self.values.append(value)
        else:
            # Uniform reservoir sampling keeps long-run percentiles representative.
            index = self._rng.randrange(self.count)
            if index < _MAX_SAMPLES_PER_METRIC:
                self.values[index] = value

    def summary(self) -> dict | None:
        if not self.values:
            return None
        p50, p95 = np.percentile(self.values, (50, 95))
        return {
            "count": self.count,
            "sample_count": len(self.values),
            "p50_ms": float(p50),
            "p95_ms": float(p95),
        }


class FrameIntervals:
    def __init__(self, target_fps: float | None) -> None:
        # Allow a half-period of scheduling jitter before counting a slow frame.
        self._slow_ms = 1500.0 / target_fps if target_fps else None
        self._samples = _Samples()
        self._last_start: float | None = None
        self._total_ms = 0.0
        self._slow_count = 0

    def break_sequence(self) -> None:
        self._last_start = None

    def observe(self, timestamp: float) -> None:
        if self._last_start is not None:
            if timestamp <= self._last_start:
                self.break_sequence()
                return
            gap_ms = (timestamp - self._last_start) * 1000.0
            self._samples.add(gap_ms)
            self._total_ms += gap_ms
            if self._slow_ms is not None and gap_ms > self._slow_ms:
                self._slow_count += 1
        self._last_start = timestamp

    def summary(self) -> dict:
        return {
            "frame_interval_ms": self._samples.summary(),
            "effective_fps": self._samples.count * 1000.0 / self._total_ms if self._total_ms else None,
            "slow_frame_count": self._slow_count if self._total_ms and self._slow_ms is not None else None,
            "slow_frame_threshold_ms": self._slow_ms,
        }


class RunTiming:
    def __init__(self, target_fps: int) -> None:
        self.intervals = FrameIntervals(target_fps)
        self._grabs = _Samples()
        self._inferences = _Samples()
        self._decision_to_input = _Samples()

    def observe(
        self, grab_start: float, grab_ms: float, infer_ms: float, decision_to_input_ms: float | None,
    ) -> None:
        self.intervals.observe(grab_start)
        self._grabs.add(grab_ms)
        self._inferences.add(infer_ms)
        if decision_to_input_ms is not None:
            self._decision_to_input.add(decision_to_input_ms)

    def summary(self) -> dict:
        return {
            "source": "gameplay_samples",
            **self.intervals.summary(),
            "grab_ms": self._grabs.summary(),
            "infer_ms": self._inferences.summary(),
            "decision_to_input_ms": self._decision_to_input.summary(),
        }
