from time import perf_counter

import numpy as np
import pytest

import coinrush.sim.capture_latency as latency
from coinrush.sim.capture_latency import _Frame, _Latest


def test_take_latest_owns_pixels_and_does_not_repeat() -> None:
    latest = _Latest()
    generation = latest.begin()
    assert generation is not None
    pixels = np.full((2, 2, 3), 11, dtype=np.uint8)
    now = perf_counter()
    latest.publish(generation, _Frame(1, 1, now, now, pixels))
    pixels.fill(66)
    latest.publish(generation, _Frame(2, 2, now, now, pixels))
    result = latest.take(timeout=0.1, max_age=1.0)
    assert result is not None
    frame, consumed = result
    assert frame.started <= frame.finished <= consumed
    assert frame.sequence == 2
    assert not frame.pixels.flags.writeable
    pixels.fill(99)
    latest.publish(generation, _Frame(3, 3, now, now, pixels))
    np.testing.assert_array_equal(frame.pixels, np.full_like(pixels, 66))
    next_result = latest.take(timeout=0.1, max_age=1.0)
    assert next_result is not None and next_result[0].sequence == 3
    assert latest.take(timeout=0.001, max_age=1.0) is None


def test_focus_loss_discards_pending_and_inflight_frames() -> None:
    latest = _Latest()
    old_generation = latest.begin()
    assert old_generation is not None
    pixels = np.zeros((1, 1, 3), dtype=np.uint8)
    now = perf_counter()
    old = _Frame(1, 1, now, now, pixels)
    latest.publish(old_generation, old)
    latest.set_active(False)
    assert latest.begin() is None
    assert latest.take(timeout=0.1, max_age=1.0) is None
    assert latest.timeouts == 0
    latest.set_active(True)
    latest.publish(old_generation, old)
    assert latest.take(timeout=0.001, max_age=1.0) is None
    generation = latest.begin()
    assert generation is not None
    latest.publish(generation, _Frame(2, 2, now, now, pixels))
    result = latest.take(timeout=0.1, max_age=1.0)
    assert result is not None and result[0].sequence == 2


def test_timeout_and_expiration_do_not_return_stale_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    latest = _Latest()
    generation = latest.begin()
    assert generation is not None
    pixels = np.zeros((1, 1, 3), dtype=np.uint8)
    now = 10.0
    monkeypatch.setattr(latency, "perf_counter", lambda: now)

    def advance_past_deadline(timeout: float) -> None:
        nonlocal now
        now += timeout + 0.001

    monkeypatch.setattr(latest._condition, "wait", advance_past_deadline)
    latest.publish(generation, _Frame(1, 1, now - 5, now - 4, pixels))
    assert latest.take(timeout=0.001, max_age=1.0) is None
    assert (latest.age_rejected, latest.timeouts) == (1, 1)
    latest.publish(generation, _Frame(2, 2, now, now, pixels))
    assert latest.take(timeout=0.001, max_age=1.0) is None
    assert (latest.age_rejected, latest.timeouts) == (1, 2)
    new_generation = latest.begin()
    assert new_generation is not None and new_generation != generation
    latest.publish(new_generation, _Frame(3, 3, now, now, pixels))
    result = latest.take(timeout=0.1, max_age=1.0)
    assert result is not None and result[0].sequence == 3


def test_age_rejection_can_still_deliver_fresh_frame_without_wait_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    latest = _Latest()
    generation = latest.begin()
    assert generation is not None
    now = 1.0
    monkeypatch.setattr(latency, "perf_counter", lambda: now)
    pixels = np.zeros((1, 1, 3), dtype=np.uint8)
    latest.publish(generation, _Frame(1, 1, 0.960, 0.990, pixels))

    def publish_while_waiting(timeout: float) -> None:
        nonlocal now
        assert timeout > 0
        now = 1.010
        latest.publish(generation, _Frame(2, 2, 0.980, now, pixels))

    monkeypatch.setattr(latest._condition, "wait", publish_while_waiting)
    result = latest.take(timeout=latency._TIMEOUT, max_age=latency._MAX_AGE)
    assert result is not None and result[0].sequence == 2
    assert (latest.age_rejected, latest.timeouts) == (1, 0)


def test_sync_counts_overage_and_skips_it_in_latency_distribution(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    now = 1.0
    ids = []

    def grab(_source, sequence: int, _delay: float) -> _Frame:
        nonlocal now
        ids.append(sequence)
        start = now
        now += 0.080 if sequence == 1 else 0.010
        return _Frame(sequence, 0, start, now, np.array([[[0, sequence, 0]]], dtype=np.uint8))

    def sleep_until(deadline: float) -> None:
        nonlocal now
        now = max(now, deadline)
        if len(ids) == 3:
            now = 4.0

    monkeypatch.setattr(latency, "perf_counter", lambda: now)
    monkeypatch.setattr(latency._FakeCapture, "grab", grab)
    monkeypatch.setattr(latency, "_sleep_until", sleep_until)
    latency._compare("sync", capture_ms=13.5, render_fps=60)
    assert ids == [0, 1, 2]
    output = capsys.readouterr().out
    assert "accepted=2 age_rejected=1 wait_timeouts=0" in output
    assert "start_to_consume=10.00/10.00" in output
    assert "capture_skip=1" in output
