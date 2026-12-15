"""Measure visible hook rope in normalized historical frames.

The JPEG signature is a dark core with a bright rim. It may disappear behind
the player, lamp, or other effects, so a segment measures visible support only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

_MAX_FRAME_GAP_S = 0.060 + 1e-9  # Allow subtraction roundoff on microsecond capture timestamps.


@dataclass(frozen=True)
class RopeSegment:
    left: tuple[int, int]
    right: tuple[int, int]

    @property
    def rise_per_pixel(self) -> float:
        """Positive for a line rising to the right in screen coordinates."""
        return (self.left[1] - self.right[1]) / (self.right[0] - self.left[0])


@dataclass(frozen=True)
class RopeFrame:
    idx: int
    capture_s: float
    segment: RopeSegment | None


@dataclass(frozen=True)
class VisibilityWindow:
    last_unconfirmed: RopeFrame
    first_visible: RopeFrame
    confirmed: RopeFrame


def measure_rope(frame: np.ndarray) -> RopeSegment | None:
    """Return the best visible segment near the player, or None if unconfirmed.

    Accepts one normalized 1280x720 BGR frame. The right endpoint is a point on
    the visible rope and can stop short of the claw itself.
    """
    if frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
        raise ValueError("expected a normalized 1280x720 uint8 BGR frame")

    x0, y0 = 460, 155
    gray = cv2.cvtColor(frame[y0:660, x0:890], cv2.COLOR_BGR2GRAY)
    core = (gray[6:-6] <= 18) & (gray[5:-7] <= 25)
    bright_rim = np.maximum.reduce([gray[6 - d:-6 - d] for d in range(2, 6)]) >= 83
    lower_background = np.maximum(gray[10:-2], gray[11:-1]) >= 26
    signature = (core & bright_rim & lower_background).astype(np.uint8)

    lines = cv2.HoughLinesP(signature, 1, np.pi / 360, 20, minLineLength=33, maxLineGap=9)
    if lines is None:
        return None

    candidates = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4).tolist():
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        width = x2 - x1
        if width < 30 or x1 + x0 > 545:
            continue
        rise = (y1 - y2) / width
        if not 0.65 <= rise <= 2.50:
            continue
        x = np.arange(x1, x2 + 1)
        y = np.rint(y1 - rise * (x - x1)).astype(int)
        support = np.any(
            [signature[np.clip(y + d, 0, signature.shape[0] - 1), x] for d in (-1, 0, 1)],
            axis=0,
        ).mean()
        if support >= 0.72:
            segment = RopeSegment((x1 + x0, y1 + y0 + 6), (x2 + x0, y2 + y0 + 6))
            candidates.append((width, support, segment))

    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate[:2])[2]


def first_visible_extension(samples: Sequence[RopeFrame]) -> VisibilityWindow | None:
    """Find the first two consistent, extending segments after an action frame.

    The caller supplies the action frame followed by its immediately subsequent
    frames while the same action is held. Omit skipped or unreadable images.
    Confirmation needs at least 10 px of visible rightward extension and frame
    gaps of at most 60 ms.
    The interval brackets detection in the supplied images on the capture
    clock. A missing detection can also mean occlusion.
    """
    if not samples or samples[0].segment is not None:
        return None
    # Stop at the first candidate or gap so a lost early segment cannot be
    # replaced by a later attachment or a second extension.
    for before, first, after in zip(samples, samples[1:], samples[2:]):
        if not (
            before.idx + 1 == first.idx == after.idx - 1
            and 0 < first.capture_s - before.capture_s <= _MAX_FRAME_GAP_S
            and 0 < after.capture_s - first.capture_s <= _MAX_FRAME_GAP_S
        ):
            return None
        a, b = first.segment, after.segment
        if a is None:
            continue
        if (
            b is None
            or abs(a.rise_per_pixel - b.rise_per_pixel) > 0.08
            or b.right[0] - a.right[0] < 10
        ):
            return None
        return VisibilityWindow(before, first, after)
    return None
