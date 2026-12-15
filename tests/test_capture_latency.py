from time import perf_counter

import numpy as np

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
    latest.set_active(True)
    latest.publish(old_generation, old)
    assert latest.take(timeout=0.001, max_age=1.0) is None
    generation = latest.begin()
    assert generation is not None
    latest.publish(generation, _Frame(2, 2, now, now, pixels))
    result = latest.take(timeout=0.1, max_age=1.0)
    assert result is not None and result[0].sequence == 2


def test_timeout_and_expiration_do_not_return_stale_frames() -> None:
    latest = _Latest()
    generation = latest.begin()
    assert generation is not None
    pixels = np.zeros((1, 1, 3), dtype=np.uint8)
    now = perf_counter()
    latest.publish(generation, _Frame(1, 1, now - 5, now - 4, pixels))
    assert latest.take(timeout=0.001, max_age=1.0) is None
    latest.publish(generation, _Frame(2, 2, now, now, pixels))
    assert latest.take(timeout=0.1, max_age=1.0) is None
    new_generation = latest.begin()
    assert new_generation is not None and new_generation != generation
    latest.publish(new_generation, _Frame(3, 3, now, now, pixels))
    result = latest.take(timeout=0.1, max_age=1.0)
    assert result is not None and result[0].sequence == 3
