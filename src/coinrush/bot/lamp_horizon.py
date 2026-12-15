"""Causal chandelier and landing geometry for the current cliff."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from coinrush.bot.lamp_layout import (
    LampFeature,
    LampObserver,
    LampSample,
    _GROUND_MAX_GAP_S,
    _LAMP_WIDTH,
    _MAX_FRAME_GAP,
    _MIN_CLIPPED_WIDTH,
    _MIN_LAMP_SPACING,
    _PREDICTION_DISTANCE,
    _CliffTimeline,
    _LampCoverage,
    _has_lamp_shape,
    recommend,
)
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, GameState

_LAMP_POSITION_TOLERANCE = 24
_LAMP_TRACK_TOLERANCE = 55
_LAMP_HEIGHT_TOLERANCE = 12
_MIN_CLIPPED_REVEAL = 16


@dataclass(frozen=True)
class LampHorizon:
    visible: tuple[Chandelier, ...] = ()
    open_cliff: bool = False
    bank_px: float | None = None
    first_px: float | None = None
    spacing_px: tuple[float, float] | None = None
    support: int = 0
    observed_lamps: int = 0
    early_spacing_px: tuple[float, float] | None = None
    early_support: int = 0
    early_first_px: float | None = None


@dataclass
class _LampTrack:
    offset: float
    box: BBox
    t: float
    streak: int
    full_hits: int
    start_width: int
    confirmed_offset: float | None = None

    def matches(self, offset: float) -> bool:
        tolerance = _LAMP_TRACK_TOLERANCE if self.confirmed_offset is not None else _LAMP_POSITION_TOLERANCE
        return abs(self.offset - offset) <= tolerance

    def add(self, offset: float, box: BBox, t: float, previous_t: float | None, full: bool) -> None:
        consecutive = (
            self.t == previous_t and t - self.t <= _GROUND_MAX_GAP_S
            and abs(self.offset - offset) <= _LAMP_POSITION_TOLERANCE
            and abs(self.box.y1 - box.y1) <= _LAMP_HEIGHT_TOLERANCE
            and abs(self.box.y2 - box.y2) <= _LAMP_HEIGHT_TOLERANCE
        )
        if not consecutive:
            self.start_width = box.w
            self.streak = self.full_hits = 0
        self.streak += 1
        self.full_hits += int(full)
        self.offset, self.box, self.t = offset, box, t


@dataclass
class _Cliff:
    edge: float
    start: float
    saw_entry: bool
    right_hits: int = 0
    lamps: list[_LampTrack] = field(default_factory=list)
    coverage: _LampCoverage = field(default_factory=_LampCoverage)

    def hide_floor(self) -> None:
        self.right_hits = 0
        self.coverage.last = None

    def has_confirmed_lamp_near(self, offset: float) -> bool:
        return any(track.confirmed_offset is not None and abs(track.offset - offset) < _MIN_LAMP_SPACING
                   for track in self.lamps)


class LampHorizonTracker:
    """Read one stream of tracked frames. Reset when the caller interrupts it."""

    def __init__(self, vision: VisionConfig, library: tuple[LampSample, ...] | None = None):
        self._ref = vision.ref_player_x
        self._left = vision.playfield_x1 + 4
        self._right = vision.playfield_x2 - 4
        self._library = library
        self._template = LampObserver(vision, library, record=False) if library else None
        self._cliffs = _CliffTimeline(vision)
        self.reset()

    def reset(self) -> None:
        self._cliff: _Cliff | None = None
        self._cliffs.reset()
        if self._template is not None:
            self._template.interrupt("horizon_reset")
        self._last_t: float | None = None
        self._last_vx = 0.0

    def update(self, ts: TrackedState) -> LampHorizon:
        p = ts.perception
        if (p.state != GameState.PLAYING or p.is_transition or p.is_rush
                or not math.isfinite(ts.t) or not math.isfinite(ts.vx_px_s)):
            self.reset()
            return LampHorizon()

        previous_t = self._last_t
        dt = 0.0 if previous_t is None else ts.t - previous_t
        if previous_t is not None and dt <= 0.0:
            self._cliff = None
            self._cliffs.reset()
            if self._template is not None:
                self._template.observe(ts, "", False)
            return LampHorizon()
        if dt > _MAX_FRAME_GAP:
            self.reset()
            previous_t, dt = None, 0.0
        vx = max(0.0, ts.vx_px_s)
        if self._template is None:
            view = self._cliffs.update(ts, dt * (vx + self._last_vx) / 2, dt)
        else:
            self._template.observe(ts, "", False)
            view = self._template.cliff_view
        self._last_t, self._last_vx = ts.t, vx
        if view is None:
            if self._cliff is not None:
                self._cliff.hide_floor()
            return LampHorizon()

        gap, bank_px = view.gap, view.bank_px
        scene = self._cliff
        if scene is None or scene.start != view.start:
            scene = self._cliff = _Cliff(view.edge, view.start, view.saw_entry)
        else:
            scene.edge = view.edge
        underfoot = gap.x1 <= self._ref
        if dt > _GROUND_MAX_GAP_S:
            scene.hide_floor()
        scene.right_hits = scene.right_hits + 1 if gap.x2 >= self._right else 0
        visible = self._observe_lamps(scene, gap, ts, previous_t)
        confirmed = [lamp.confirmed_offset for lamp in scene.lamps if lamp.confirmed_offset is not None
                     and (bank_px is None or lamp.confirmed_offset < gap.x2 - scene.edge)]
        first_px = None
        if scene.saw_entry:
            scene.coverage.observe(ts, scene.edge, self._ref, self._right)
            first = min(confirmed, default=None)
            if (first is not None and scene.coverage.covers(0, first - _MIN_LAMP_SPACING)
                    and not any(lamp.confirmed_offset is None and lamp.offset < first - _LAMP_POSITION_TOLERANCE
                                for lamp in scene.lamps)):
                first_px = first

        spacing_px, support = None, 0
        if self._template is not None:
            recommendation = self._template.cliff_spacing()
            if recommendation is not None and len(confirmed) == 1 and first_px is not None:
                template_first, spacing, runs = recommendation
                if (abs(template_first - first_px) <= _LAMP_POSITION_TOLERANCE
                        and (bank_px is None or first_px + spacing[1] < gap.x2 - scene.edge)):
                    spacing_px, support = spacing, runs

        early = (self._early_geometry(scene, gap, ts)
                 if len(confirmed) <= 1 and self._template is not None and self._template.layout_available
                 else None)

        return LampHorizon(
            visible=visible,
            open_cliff=underfoot and scene.right_hits >= 2 and not (ts.grounded or p.obstacles),
            bank_px=bank_px,
            first_px=first_px,
            spacing_px=spacing_px,
            support=support,
            observed_lamps=len(confirmed),
            early_spacing_px=early[1] if early else None,
            early_support=early[2] if early else 0,
            early_first_px=early[0] if early else None,
        )

    def _early_geometry(
        self, scene: _Cliff, gap: CliffSegment, ts: TrackedState,
    ) -> tuple[float, tuple[float, float], int] | None:
        # The forecast independently verifies the first lamp before using this
        # library lookup, including when the horizon has fewer confirming frames.
        if not self._library or not scene.saw_entry or gap.x1 <= self._ref:
            return None
        candidates = []
        for lamp in ts.valid_chandeliers:
            box = lamp.bbox
            clipped = box.x2 >= self._right - 3
            if box.x1 <= self._left + 3 or box.w < _MIN_CLIPPED_WIDTH or not _has_lamp_shape(box, full=not clipped):
                continue
            x = box.x1 + _LAMP_WIDTH / 2 if clipped else box.cx
            if gap.x1 <= x < gap.x2:
                candidates.append((x, lamp.anchor_y))
        first = min(candidates, default=None)
        if first is None or first[0] - self._ref <= _PREDICTION_DISTANCE:
            return None
        offset = first[0] - gap.x1
        lead = LampFeature(offset, first[1], frozenset(), frozenset())
        early = recommend(lead, self._library)
        if early["prediction"] != "multi" or early["match_basis"] != "geometry":
            return None
        low, high = early["expected_next_px_range"]
        if gap.x2 < self._right - 3 and first[0] + high >= gap.x2:
            return None
        return offset, (low, high), early["support"]

    def _observe_lamps(
        self, scene: _Cliff, gap: CliffSegment, ts: TrackedState, previous_t: float | None,
    ) -> tuple[Chandelier, ...]:
        scene.lamps[:] = [track for track in scene.lamps if track.confirmed_offset is not None
                          or (track.t == previous_t and ts.t - track.t <= _GROUND_MAX_GAP_S)]
        visible = []
        for lamp in sorted(ts.valid_chandeliers, key=lambda item: item.dist_px):
            box = lamp.bbox
            clipped = box.x2 >= self._right - 3
            if (box.x1 <= self._left + 3 or not _has_lamp_shape(box, full=not clipped)
                    or (clipped and box.w < _MIN_CLIPPED_WIDTH)):
                continue
            x = box.x1 + _LAMP_WIDTH / 2 if clipped else box.cx
            in_gap = gap.x1 <= x < gap.x2
            if not in_gap and not (clipped and x >= self._right and gap.x2 >= self._right):
                continue
            offset = x - scene.edge
            matches = (track for track in scene.lamps if track.matches(offset))
            track = min(matches, key=lambda item: (item.confirmed_offset is None, abs(item.offset - offset)),
                        default=None)
            if track is None:
                if not scene.has_confirmed_lamp_near(offset):
                    scene.lamps.append(_LampTrack(offset, box, ts.t, 1, int(not clipped), box.w))
                continue
            if track.t == ts.t:
                continue
            track.add(offset, box, ts.t, previous_t, full=not clipped)
            enough_shape = (box.w - track.start_width >= _MIN_CLIPPED_REVEAL if clipped
                            else track.full_hits >= 2)
            if (in_gap and track.confirmed_offset is None and track.streak >= 3 and enough_shape
                    and not scene.has_confirmed_lamp_near(offset)):
                track.confirmed_offset = offset
            if in_gap and track.confirmed_offset is not None and track.streak >= 2 and lamp.dist_px > 0:
                visible.append(lamp)
        scene.lamps[:] = [track for track in scene.lamps if track.confirmed_offset is not None or track.t == ts.t]
        return tuple(visible)
