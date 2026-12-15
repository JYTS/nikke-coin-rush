"""Causal chandelier and landing geometry for the current cliff."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from coinrush.bot.lamp_layout import (
    MAX_SCENE_MS,
    LampFeature,
    LampObserver,
    LampSample,
    _GROUND_CONFIRM_S,
    _GROUND_MAX_GAP_S,
    _LAMP_WIDTH,
    _MAX_FRAME_GAP,
    _MIN_LAMP_SPACING,
    _PREDICTION_DISTANCE,
    _LampCoverage,
    _has_lamp_shape,
    _matches_cliff_edge,
    recommend,
)
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, GameState

_MIN_BANK_WIDTH = 55
_BANK_POSITION_TOLERANCE = 24
_LAMP_POSITION_TOLERANCE = 24
_LAMP_TRACK_TOLERANCE = 55
_LAMP_HEIGHT_TOLERANCE = 12
_MIN_CLIPPED_WIDTH = 55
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
class _BankTrack:
    offset: float
    since: float
    hits: int = 1

    def confirmed(self, t: float) -> bool:
        return self.hits >= 3 and t - self.since >= _GROUND_CONFIRM_S


@dataclass
class _Cliff:
    edge: float
    start: float
    last_seen: float
    saw_entry: bool
    left_clipped: bool
    right_hits: int = 0
    bank: _BankTrack | None = None
    lamps: list[_LampTrack] = field(default_factory=list)
    coverage: _LampCoverage = field(default_factory=_LampCoverage)

    def hide_floor(self) -> None:
        self.right_hits = 0
        self.bank = None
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
        self.reset()

    def reset(self) -> None:
        self._end_cliff()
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
            self.reset()
            return LampHorizon()
        if dt > _MAX_FRAME_GAP:
            self.reset()
            previous_t, dt = None, 0.0
        vx = max(0.0, ts.vx_px_s)
        scene, gap = self._observe_cliff(ts, dt * (vx + self._last_vx) / 2)
        self._last_t, self._last_vx = ts.t, vx
        if scene is None or gap is None:
            if self._template is not None:
                self._template.invalidate_open_cliff()
            return LampHorizon()

        underfoot = gap.x1 <= self._ref < gap.x2
        if underfoot == p.has_ground_under_player:
            # Suppress the entire reading while the two floor measurements disagree.
            scene.hide_floor()
            if self._template is not None:
                self._template.invalidate_open_cliff()
            return LampHorizon()

        if dt > _GROUND_MAX_GAP_S:
            scene.hide_floor()
        scene.right_hits = scene.right_hits + 1 if gap.x2 >= self._right else 0
        bank_px = self._observe_bank(scene, gap, ts)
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
            self._template.observe(ts, "", False)
            recommendation = self._template.cliff_spacing()
            if recommendation is not None and len(confirmed) == 1 and first_px is not None:
                template_first, spacing, runs = recommendation
                if (abs(template_first - first_px) <= _LAMP_POSITION_TOLERANCE
                        and (bank_px is None or first_px + spacing[1] < gap.x2 - scene.edge)):
                    spacing_px, support = spacing, runs

        early = self._early_geometry(scene, gap, ts) if len(confirmed) <= 1 else None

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

    def _end_cliff(self) -> None:
        self._cliff: _Cliff | None = None
        if self._template is not None:
            self._template.interrupt("horizon_reset")

    def _observe_cliff(self, ts: TrackedState, travel: float) -> tuple[_Cliff | None, CliffSegment | None]:
        p = ts.perception
        scene = self._cliff
        if scene is not None:
            scene.edge -= travel
            gaps = (gap for gap in p.cliffs if _matches_cliff_edge(gap, scene.edge, self._left))
            gap = min(gaps, key=lambda g: abs(g.x1 - max(scene.edge, self._left)), default=None)
            bank = scene.bank
            crossed = False
            if bank is not None and bank.confirmed(scene.last_seen):
                bank_x = scene.edge + bank.offset
                if gap is not None and gap.x2 <= self._ref:
                    crossed = abs(bank_x - gap.x2) <= _BANK_POSITION_TOLERANCE
                elif gap is None or gap.x2 >= self._right:
                    crossed = bank_x <= self._ref
            if (crossed or ts.t - scene.last_seen > _GROUND_CONFIRM_S
                    or (ts.t - scene.start) * 1000 > MAX_SCENE_MS):
                self._end_cliff()
            elif gap is not None and gap.x2 > self._ref and gap.x2 - gap.x1 >= 55:
                if gap.x1 <= self._left + 3:
                    scene.left_clipped = True
                elif not scene.left_clipped:
                    scene.edge = float(gap.x1)
                scene.last_seen = ts.t
                return scene, gap
            else:
                # A floor fragment can split an open cliff in a single frame.
                scene.hide_floor()
                return None, None

        gap = min((g for g in p.cliffs if g.x2 > self._ref and g.x2 - g.x1 >= 75),
                  key=lambda g: g.x1, default=None)
        if gap is None or (gap.x1 <= self._ref) == p.has_ground_under_player:
            return None, None

        scene = self._cliff = _Cliff(
            float(gap.x1), ts.t, ts.t, saw_entry=p.has_ground_under_player and gap.x1 > self._left + 3,
            left_clipped=gap.x1 <= self._left + 3,
        )
        return scene, gap

    def _observe_bank(self, scene: _Cliff, gap: CliffSegment, ts: TrackedState) -> float | None:
        p = ts.perception
        end = min((other.x1 for other in p.cliffs if other.x1 >= gap.x2), default=self._right)
        if (end - gap.x2 < _MIN_BANK_WIDTH
                or any(ob.bbox.x1 < gap.x2 + _MIN_BANK_WIDTH and ob.bbox.x2 > gap.x2
                       for ob in p.obstacles)):
            scene.bank = None
            return None

        offset = gap.x2 - scene.edge
        bank = scene.bank
        if bank is None or abs(bank.offset - offset) > _BANK_POSITION_TOLERANCE:
            scene.bank = _BankTrack(offset, ts.t)
            return None
        bank.hits += 1
        return float(gap.x2 - self._ref) if bank.confirmed(ts.t) else None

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
