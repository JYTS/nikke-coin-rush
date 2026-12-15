"""Offline contact geometry for a visibly extending rope and a tracked lamp."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from coinrush.sim.hook_contact_calibration import RopeSegment
from coinrush.vision.types import BBox

ANCHOR_Y_PX = 269.0
MAX_PROJECTION_S = 1 / 60
_MAX_CAPTURE_GAP_S = 0.060 + 1e-9
_CLAW_ALIGNMENT_PX = 8.0
_MAX_LAMP_SCROLL_PX_S = 1500.0
_LAMP_EDGE_JITTER_PX = 8.0
_MAX_LAMP_WIDTH_CHANGE_PX = 12.0


@dataclass(frozen=True)
class ExtensionSample:
    """One pre-attachment capture with a visible rope and a single lamp."""

    capture_s: float
    rope: RopeSegment
    lamp: BBox
    claw: tuple[float, float] | None = None
    frame_idx: int | None = None
    shot_id: str | int | None = None
    lamp_id: str | int | None = None


@dataclass(frozen=True)
class ContactMargins:
    """Signed bottleneck clearances in px. Nonnegative means geometric overlap."""

    tip_px: float | None
    rope_px: float


@dataclass(frozen=True)
class ContactWindows:
    """Intervals relative to the last capture, conditional on continued extension."""

    tip_s: tuple[float, float] | None
    rope_s: tuple[float, float] | None


def _tip_edges(sample: ExtensionSample) -> tuple[float, ...] | None:
    if sample.claw is None:
        return None
    x, y = sample.claw
    lamp = sample.lamp
    return x - lamp.x1, lamp.x2 - x, y - lamp.y1, lamp.y2 - y


def _rope_edges(sample: ExtensionSample, anchor_y_px: float) -> tuple[float, ...]:
    x0, y0 = sample.rope.left
    end_x = sample.rope.right[0]
    if sample.claw is not None:
        end_x = max(end_x, sample.claw[0])
    cross_x = x0 + (y0 - anchor_y_px) / sample.rope.rise_per_pixel
    return cross_x - sample.lamp.x1, sample.lamp.x2 - cross_x, cross_x - x0, end_x - cross_x


def _valid_sample(sample: ExtensionSample) -> bool:
    x0, y0 = sample.rope.left
    x1, y1 = sample.rope.right
    if not (
        isfinite(sample.capture_s)
        and x1 > x0 and y0 > y1
        and sample.lamp.w > 0 and sample.lamp.h > 0
    ):
        return False
    if sample.claw is None:
        return True
    claw_x, claw_y = sample.claw
    rope_y = y0 - sample.rope.rise_per_pixel * (claw_x - x0)
    return claw_x >= x1 - _CLAW_ALIGNMENT_PX and abs(claw_y - rope_y) <= _CLAW_ALIGNMENT_PX


def observed_contact(
    sample: ExtensionSample, *, anchor_y_px: float = ANCHOR_Y_PX,
) -> ContactMargins | None:
    """Compare the claw center with the lamp box and the rope with its x span.

    Without a corroborated claw, the rope's visible end bounds the segment and
    tip evidence is unavailable. The caller supplies only free-extension frames.
    """
    if not isfinite(anchor_y_px) or not _valid_sample(sample):
        return None
    tip = _tip_edges(sample)
    return ContactMargins(min(tip) if tip is not None else None, min(_rope_edges(sample, anchor_y_px)))


def _continuous_track(previous: ExtensionSample, current: ExtensionSample, gap_s: float) -> bool:
    if not (
        previous.frame_idx is not None and current.frame_idx == previous.frame_idx + 1
        and previous.shot_id is not None and current.shot_id == previous.shot_id
        and previous.lamp_id is not None and current.lamp_id == previous.lamp_id
    ):
        return False
    left_shift = current.lamp.x1 - previous.lamp.x1
    right_shift = current.lamp.x2 - previous.lamp.x2
    max_leftward = _MAX_LAMP_SCROLL_PX_S * gap_s + _LAMP_EDGE_JITTER_PX
    return (
        -max_leftward <= left_shift <= _LAMP_EDGE_JITTER_PX
        and -max_leftward <= right_shift <= _LAMP_EDGE_JITTER_PX
        and abs(left_shift - right_shift) <= _MAX_LAMP_WIDTH_CHANGE_PX
    )


def _window(
    previous: tuple[float, ...],
    current: tuple[float, ...],
    gap_s: float,
    horizon_s: float,
    clearance_px: float,
) -> tuple[float, float] | None:
    start, end = 0.0, horizon_s
    for before, now in zip(previous, current):
        speed = (now - before) / gap_s
        margin = now - clearance_px
        if speed > 0:
            start = max(start, -margin / speed)
        elif speed < 0:
            end = min(end, -margin / speed)
        elif margin < 0:
            return None
    return (start, end) if start <= end else None


def project_contact(
    previous: ExtensionSample,
    current: ExtensionSample,
    *,
    horizon_s: float = MAX_PROJECTION_S,
    clearance_px: float = 0.0,
    anchor_y_px: float = ANCHOR_Y_PX,
) -> ContactWindows | None:
    """Linearly continue both geometries for at most one hypothesized game tick.

    Supply frame indices and stable shot and lamp track IDs. Missing or
    inconsistent identities and implausible lamp motion abstain. Each interval
    is the intersection of time bounds for the constituent edges.
    Positive clearance insets the geometry and negative clearance expands it.
    A missing projection signals insufficient evidence. An empty interval
    rules out overlap only for this conditional projection within its horizon.
    """
    gap_s = current.capture_s - previous.capture_s
    if not (
        isfinite(anchor_y_px) and isfinite(clearance_px)
        and 0.0 < horizon_s <= MAX_PROJECTION_S
        and 0.0 < gap_s <= _MAX_CAPTURE_GAP_S
        and _valid_sample(previous) and _valid_sample(current)
        and _continuous_track(previous, current, gap_s)
        and previous.claw is not None and current.claw is not None
        and current.claw[0] >= previous.claw[0] + 10
        and current.claw[1] < previous.claw[1]
        and 1.16 <= previous.rope.rise_per_pixel <= 1.23
        and 1.16 <= current.rope.rise_per_pixel <= 1.23
    ):
        return None
    previous_tip, current_tip = _tip_edges(previous), _tip_edges(current)
    assert previous_tip is not None and current_tip is not None
    return ContactWindows(
        _window(previous_tip, current_tip, gap_s, horizon_s, clearance_px),
        _window(_rope_edges(previous, anchor_y_px), _rope_edges(current, anchor_y_px),
                gap_s, horizon_s, clearance_px),
    )
