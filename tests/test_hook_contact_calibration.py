import cv2
import numpy as np
import pytest

from coinrush.sim.hook_contact_calibration import (
    RopeFrame,
    RopeSegment,
    first_visible_extension,
    measure_rope,
)


@pytest.mark.parametrize("rise", [1.0, 1.19, 1.53])
def test_measures_different_slopes_from_the_same_visual_signature(rise):
    frame = np.full((720, 1280, 3), 66, dtype=np.uint8)
    start = (478, 428)
    end = (640, round(428 - rise * (640 - 478)))
    cv2.line(frame, (start[0], start[1] - 4), (end[0], end[1] - 4), (135,) * 3, 2)
    cv2.line(frame, start, end, (3,) * 3, 3)
    ok, compressed = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok

    segment = measure_rope(cv2.imdecode(compressed, cv2.IMREAD_COLOR))

    assert segment is not None
    assert segment.rise_per_pixel == pytest.approx(rise, abs=0.04)
    assert segment.right[0] - segment.left[0] >= 110
    for x, y in (segment.left, segment.right):
        assert start[0] - 2 <= x <= end[0] + 2
        assert y == pytest.approx(start[1] - rise * (x - start[0]), abs=4)


def test_unpaired_edge_and_rope_far_from_player_are_ignored():
    frame = np.full((720, 1280, 3), 66, dtype=np.uint8)
    cv2.line(frame, (470, 425), (640, 255), (3,) * 3, 3)
    cv2.line(frame, (565, 430), (715, 280), (3,) * 3, 3)
    cv2.line(frame, (565, 426), (715, 276), (135,) * 3, 2)
    assert measure_rope(frame) is None


def test_visibility_uses_capture_bracket_before_first_confirmed_segment():
    a = RopeSegment((490, 405), (560, 322))
    b = RopeSegment((487, 420), (610, 274))
    samples = (
        RopeFrame(10, 1.000, None),
        RopeFrame(11, 1.026, None),
        RopeFrame(12, 1.050, a),
        RopeFrame(13, 1.079, b),
    )

    result = first_visible_extension(samples)

    assert result is not None
    assert result.last_unconfirmed == samples[1]
    assert result.first_visible == samples[2]
    assert result.confirmed == samples[3]
    assert first_visible_extension(samples[:3]) is None
    assert first_visible_extension((samples[0], *samples[2:])) is None
    assert first_visible_extension((RopeFrame(10, 1.000, a), *samples[1:])) is None


@pytest.mark.parametrize(
    ("extension_px", "confirmed"),
    [(-27, False), (0, False), (1, False), (9, False), (10, True)],
)
def test_visible_extension_requires_ten_pixels(extension_px, confirmed):
    a = RopeSegment((490, 405), (560, 321))
    b = RopeSegment((490, 405), (560 + extension_px, 321 - round(1.2 * extension_px)))
    result = first_visible_extension((
        RopeFrame(10, 1.000, None),
        RopeFrame(11, 1.029, a),
        RopeFrame(12, 1.055, b),
    ))
    assert (result is not None) is confirmed


@pytest.mark.parametrize(
    ("action_s", "first_s", "second_s", "confirmed"),
    [
        (0.0, 0.030, 0.060, True),
        (0.0, 0.450, 0.480, False),
        (0.0, 0.030, 0.450, False),
        (1.0, 1.060000, 1.090, True),
        (1.0, 1.060001, 1.090, False),
    ],
)
def test_visibility_requires_short_capture_gaps(action_s, first_s, second_s, confirmed):
    a = RopeSegment((490, 405), (560, 321))
    b = RopeSegment((490, 405), (610, 261))
    result = first_visible_extension((
        RopeFrame(10, action_s, None),
        RopeFrame(11, first_s, a),
        RopeFrame(12, second_s, b),
    ))
    assert (result is not None) is confirmed
