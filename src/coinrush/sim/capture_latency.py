"""Compare capture handoff latency using synthetic BGRA frames and a fake consumer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Condition, Event
from time import perf_counter, sleep

import cv2
import numpy as np

_PERIOD = 1 / 60
_TIMEOUT = 0.025
_MAX_AGE = 0.035


@dataclass(frozen=True)
class _Frame:
    sequence: int
    presentation: int
    started: float
    finished: float
    pixels: np.ndarray

    def exceeds_age(self, consumed: float, max_age: float) -> bool:
        return consumed - self.started > max_age


class _Latest:
    """Hand off each captured frame at most once within the active generation."""

    def __init__(self) -> None:
        self._condition = Condition()
        self._frame: _Frame | None = None
        self._generation = 0
        self._active = True
        self.age_rejected = 0
        self.timeouts = 0

    def begin(self) -> int | None:
        with self._condition:
            return self._generation if self._active else None

    def set_active(self, active: bool) -> None:
        with self._condition:
            self._generation += 1
            self._active = active
            self._frame = None
            self._condition.notify_all()

    def publish(self, generation: int, frame: _Frame) -> None:
        # The fake source reuses its canvas. A handoff owns a distinct array.
        pixels = frame.pixels.copy()
        pixels.flags.writeable = False
        with self._condition:
            if self._active and generation == self._generation:
                self._frame = replace(frame, pixels=pixels)
                self._condition.notify()

    def take(self, timeout: float, max_age: float) -> tuple[_Frame, float] | None:
        deadline = perf_counter() + timeout
        with self._condition:
            generation = self._generation
            while self._active and generation == self._generation:
                now = perf_counter()
                if now >= deadline:
                    self.timeouts += 1
                    self._generation += 1
                    self._frame = None
                    self._condition.notify_all()
                    break
                if self._frame is not None:
                    frame, self._frame = self._frame, None
                    if not frame.exceeds_age(now, max_age):
                        return frame, now
                    self.age_rejected += 1
                self._condition.wait(deadline - now)
        return None


class _FakeCapture:
    def __init__(self, origin: float, render_fps: int) -> None:
        self._origin = origin
        self._render_fps = render_fps
        self._bgra = np.zeros((1041, 787, 4), dtype=np.uint8)
        self._bgr = np.empty((1041, 787, 3), dtype=np.uint8)
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        self._playfield = canvas[:, 368:912]

    def grab(self, sequence: int, delay: float) -> _Frame:
        start = perf_counter()
        # MSS cannot report the moment the visible contents were presented.
        # This model samples midway through the simulated acquisition wait.
        presentation = int((start + delay / 2 - self._origin) * self._render_fps)
        self._bgra[..., 0].fill(presentation % 251)
        self._bgra[..., 1].fill(sequence % 251)
        _sleep_until(start + delay)
        cv2.cvtColor(self._bgra, cv2.COLOR_BGRA2BGR, dst=self._bgr)
        cv2.resize(self._bgr, (544, 720), dst=self._playfield, interpolation=cv2.INTER_LINEAR)
        return _Frame(sequence, presentation, start, perf_counter(), self._playfield)


def _sleep_until(deadline: float) -> None:
    remaining = deadline - perf_counter()
    if remaining > 0:
        sleep(remaining)


@dataclass(frozen=True)
class _Observation:
    sequence: int
    presentation: int
    started: float
    finished: float
    consumed: float
    decided: float


def _compare(mode: str, capture_ms: float, render_fps: int) -> None:
    capture_rng = np.random.default_rng(601)
    decision_rng = np.random.default_rng(602)
    origin = perf_counter()
    source = _FakeCapture(origin, render_fps)
    latest = _Latest()
    stop = Event()
    observations = []
    sync_age_rejected = 0

    def grab(sequence: int) -> _Frame:
        delay_ms = max(4.0, capture_rng.normal(capture_ms, 2.0))
        return source.grab(sequence, delay_ms / 1000)

    def produce() -> None:
        sequence = 0
        while not stop.is_set():
            generation = latest.begin()
            if generation is None:
                return
            frame = grab(sequence)
            latest.publish(generation, frame)
            sequence += 1
            if mode == "capture-paced":
                _sleep_until(frame.started + _PERIOD)

    with ThreadPoolExecutor(max_workers=1) as executor:
        producer = None if mode == "sync" else executor.submit(produce)
        try:
            while perf_counter() < origin + 3:
                tick = perf_counter()
                if producer is None:
                    frame = grab(len(observations) + sync_age_rejected)
                    consumed = perf_counter()
                    if frame.exceeds_age(consumed, _MAX_AGE):
                        sync_age_rejected += 1
                        continue
                else:
                    received = latest.take(_TIMEOUT, _MAX_AGE)
                    if received is None:
                        continue
                    frame, consumed = received
                work_ms = max(3.0, decision_rng.normal(8.5, 1.4))
                _sleep_until(consumed + work_ms / 1000)
                decided = perf_counter()
                if not (
                    frame.started <= frame.finished <= consumed <= decided
                    and np.all(frame.pixels[..., 0] == frame.presentation % 251)
                    and np.all(frame.pixels[..., 1] == frame.sequence % 251)
                ):
                    raise RuntimeError("Capture timestamps or pixels changed during consumption")
                observations.append(_Observation(
                    frame.sequence, frame.presentation, frame.started, frame.finished, consumed, decided,
                ))
                if mode != "capture-paced":
                    _sleep_until(tick + _PERIOD)
        finally:
            elapsed = perf_counter() - origin
            stop.set()
            latest.set_active(False)
            if producer is not None:
                producer.result()

    _summarize(
        mode, observations, origin, render_fps, elapsed,
        sync_age_rejected + latest.age_rejected, latest.timeouts,
    )


def _percentiles(seconds: list[float] | np.ndarray) -> str:
    p50, p95 = np.percentile(seconds, (50, 95)) * 1000
    return f"{p50:.2f}/{p95:.2f}"


def _summarize(
    mode: str,
    observations: list[_Observation],
    origin: float,
    render_fps: int,
    elapsed: float,
    age_rejected: int,
    timeouts: int,
) -> None:
    totals = (
        f"{mode} fps={len(observations) / elapsed:.1f} accepted={len(observations)} "
        f"age_rejected={age_rejected} wait_timeouts={timeouts}"
    )
    if not observations:
        print(f"{totals} no accepted decisions")
        return
    first, last = observations[0], observations[-1]
    decisions = [sample.decided for sample in observations]
    capture_ids = {sample.sequence for sample in observations}
    first_by_presentation: dict[int, float] = {}
    for sample in observations:
        first_by_presentation.setdefault(
            sample.presentation, sample.decided - origin - sample.presentation / render_fps,
        )
    interval = _percentiles(np.diff(decisions)) if len(decisions) > 1 else "n/a"
    print(
        f"{totals} decision_interval={interval} "
        f"start_to_consume={_percentiles([row.consumed - row.started for row in observations])} "
        f"end_to_consume={_percentiles([row.consumed - row.finished for row in observations])} "
        f"start_to_decision={_percentiles([row.decided - row.started for row in observations])} "
        f"present_to_first_decision={_percentiles(list(first_by_presentation.values()))} "
        f"capture_repeat={len(observations) - len(capture_ids)} "
        f"capture_skip={last.sequence - first.sequence + 1 - len(capture_ids)} "
        f"present_repeat={len(observations) - len(first_by_presentation)} "
        f"present_skip={last.presentation - first.presentation + 1 - len(first_by_presentation)}"
    )


def main() -> None:
    print("Synthetic timings in ms (P50/P95 of accepted decisions)")
    for capture_ms, render_fps in ((10.7, 60), (13.5, 60), (13.5, 42)):
        print(f"capture={capture_ms:.1f} ms, source={render_fps} fps")
        for mode in ("sync", "consumer-paced", "capture-paced"):
            _compare(mode, capture_ms, render_fps)


if __name__ == "__main__":
    main()
