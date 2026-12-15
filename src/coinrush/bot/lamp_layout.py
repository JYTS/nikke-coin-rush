"""Causal, per-run observation of chandelier layouts. No action selection."""

from __future__ import annotations

import json
import math
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from coinrush.bot.lamp_flight import ReleaseFlightObserver
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, CliffSegment, GameState

DEFAULT_LIBRARY_PATH = Path(__file__).resolve().parents[3] / "build" / "lamp-layouts.json"
SCHEMA_VERSION = 1
MAX_LIBRARY_SAMPLES = 2048
MAX_LIBRARY_BYTES = 4 * 1024 * 1024
MAX_SCENE_MS = 8000
_MAX_COIN_COMPARISONS = 160
_MAX_ENCOUNTERS = 256
_MAX_PRESSES = 64
_GEOMETRY_TOLERANCE = 35.0
_CLIFF_EDGE_TOLERANCE = 38.0
_CLIFF_ENTRY_LEAD = 150
_GROUND_CONFIRM_S = 0.10
_GROUND_MAX_GAP_S = 0.085
_LAMP_WIDTH = 146.0
_MIN_LAMP_SPACING = 105.0
_PREDICTION_DISTANCE = 275.0
_MAX_FRAME_GAP = 0.15
_CELL_X, _CELL_Y = 19.35, 38.65
_COIN_GRID_Y0 = 206
_COIN_GRID_Y_ROWS = 10
_COIN_GRID_X_RADIUS = 9
_COIN_GRID_CELLS = (2 * _COIN_GRID_X_RADIUS + 1) * _COIN_GRID_Y_ROWS
_COIN_KINDS = ("gold_coin", "silver_coin")

Cell = tuple[int, int]
Coin = tuple[str, int, int]


def _matches_cliff_edge(gap: CliffSegment, edge: float, left: int) -> bool:
    return (
        abs(gap.x1 - max(edge, left)) <= _CLIFF_EDGE_TOLERANCE
        and (gap.x1 <= left + 3 or edge >= left - _CLIFF_EDGE_TOLERANCE)
    )


def _has_lamp_shape(box: BBox, *, full: bool) -> bool:
    return 220 <= box.y1 <= 270 and 302 <= box.y2 <= 356 and (not full or box.w >= 120)


def _number(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError("invalid lamp layout number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("lamp layout number out of range") from exc
    if not math.isfinite(result):
        raise ValueError("non-finite lamp layout number")
    return result


@dataclass(frozen=True)
class LampFeature:
    first_px: float
    first_y: float
    visible: frozenset[Cell]
    coins: frozenset[Coin]

    @classmethod
    def from_record(cls, record: dict) -> LampFeature:
        def cells(rows: list, prefix: bool) -> frozenset:
            if not isinstance(rows, list) or len(rows) > _COIN_GRID_CELLS * (1 + prefix):
                raise ValueError("invalid lamp layout cells")
            for row in rows:
                if not isinstance(row, list) or len(row) != 2 + prefix or (
                    prefix and row[0] not in _COIN_KINDS
                ) or any(type(i) is not int or abs(i) > 100 for i in row[prefix:]):
                    raise ValueError("invalid lamp layout cell")
            return frozenset(tuple(row) for row in rows)

        visible = cells(record["visible"], False)
        coins = cells(record["coins"], True)
        if any((x, y) not in visible for _, x, y in coins):
            raise ValueError("coin outside observed cells")
        return cls(_number(record["first_px"]), _number(record["first_y"]), visible, coins)

    def record(self) -> dict:
        return {
            "first_px": round(self.first_px, 2),
            "first_y": round(self.first_y, 2),
            "visible": [list(cell) for cell in sorted(self.visible)],
            "coins": [list(coin) for coin in sorted(self.coins)],
        }


@dataclass(frozen=True)
class LampSample:
    run_id: str
    feature: LampFeature
    observed: str
    next_ms: float | None
    next_px: float | None

    @classmethod
    def from_record(cls, record: dict) -> LampSample:
        run_id, observed = record["run_id"], record["observed"]
        next_ms, next_px = record["next_ms"], record["next_px"]
        if not isinstance(run_id, str) or not run_id or observed not in ("single", "multi"):
            raise ValueError("invalid lamp sample")
        if observed == "multi":
            next_ms, next_px = _number(next_ms), _number(next_px)
            if not 0 < next_ms <= MAX_SCENE_MS or not _MIN_LAMP_SPACING <= next_px <= 10_000:
                raise ValueError("invalid next lamp geometry or timing")
        elif next_ms is not None or next_px is not None:
            raise ValueError("single lamp sample has next lamp evidence")
        return cls(run_id, LampFeature.from_record(record["feature"]), observed, next_ms, next_px)

    def record(self) -> dict:
        return {
            "run_id": self.run_id, "feature": self.feature.record(),
            "observed": self.observed, "next_ms": self.next_ms, "next_px": self.next_px,
        }


def load_library(path: Path) -> tuple[LampSample, ...] | None:
    """Read the versioned cliff sample library. A missing library is optional."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_LIBRARY_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(raw) > MAX_LIBRARY_BYTES:
        raise ValueError("lamp layout library exceeds byte limit")
    try:
        data = json.loads(raw, parse_float=lambda value: _number(float(value)),
                          parse_constant=lambda value: _number(float(value)))
        if not isinstance(data, dict) or data.keys() != {"schema_version", "samples"}:
            raise ValueError("invalid lamp layout library structure")
        if type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported lamp layout library version")
        if not isinstance(data["samples"], list) or len(data["samples"]) > MAX_LIBRARY_SAMPLES:
            raise ValueError("invalid lamp layout library samples")
        return tuple(LampSample.from_record(row) for row in data["samples"])
    except (TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid lamp layout library") from exc


def _similar_coins(a: LampFeature, b: LampFeature) -> bool | None:
    shared = a.visible & b.visible
    if len(shared) < 24 or len(shared) * 2 < max(len(a.visible), len(b.visible)):
        return None
    coins_a = {coin for coin in a.coins if coin[1:] in shared}
    coins_b = {coin for coin in b.coins if coin[1:] in shared}
    union = coins_a | coins_b
    return len(coins_a & coins_b) / len(union) >= 0.60 if union else None


def recommend(feature: LampFeature, library: tuple[LampSample, ...] | None) -> dict:
    """Classify a frozen cliff feature against independent earlier runs."""
    result = {
        "prediction": "unknown", "support": 0, "expected_next_ms": None,
        "expected_next_ms_range": None, "expected_next_px_range": None,
        "match_basis": None, "refusal": "no_library",
    }
    if not library:
        return result
    if len(library) > MAX_LIBRARY_SAMPLES:
        return {**result, "refusal": "library_too_large"}
    nearby = [sample for sample in library
              if abs(feature.first_px - sample.feature.first_px) <= _GEOMETRY_TOLERANCE]
    labels = {sample.observed for sample in nearby}
    basis = "geometry"
    unknown_labels: set[str] = set()
    if len(labels) > 1:
        if len(nearby) > _MAX_COIN_COMPARISONS:
            return {**result, "refusal": "too_many_competing_samples"}
        comparable = []
        for sample in nearby:
            similar = _similar_coins(feature, sample.feature)
            if similar is None:
                unknown_labels.add(sample.observed)
            elif similar:
                comparable.append(sample)
        nearby = comparable
        labels = {sample.observed for sample in nearby}
        basis = "coin_grid"
    by_run: dict[str, list[LampSample]] = {}
    for sample in nearby:
        by_run.setdefault(sample.run_id, []).append(sample)
    result.update(support=len(by_run), match_basis=basis)
    if len(labels) > 1:
        result["refusal"] = "conflicting_samples"
    elif unknown_labels - labels:
        result["refusal"] = "coin_grid_unobserved"
    elif len(by_run) < 3:
        result["refusal"] = "insufficient_runs"
    elif labels == {"single"}:
        result["refusal"] = "single_candidate"
    else:
        run_times = [median(sample.next_ms for sample in group) for group in by_run.values()]
        times = [sample.next_ms for sample in nearby]
        offsets = [sample.next_px for sample in nearby]
        result.update(
            prediction="multi", expected_next_ms=round(median(run_times), 2),
            expected_next_ms_range=[min(times), max(times)],
            expected_next_px_range=[min(offsets), max(offsets)], refusal=None,
        )
    return result


@dataclass
class _Lamp:
    offset: float
    y: float
    first_t: float
    last_t: float
    hits: int = 1
    anchor_hits: int = 1
    full_hits: int = 0
    anchor_streak: int = 1
    seen_before_cutoff: bool = False
    confirmed: bool = False
    last_anchor_t: float = 0.0
    last_anchor_x: float = 0.0
    last_anchor_y: float = 0.0

    def anchor(self, t: float, offset: float, y: float, full: bool, before_cutoff: bool) -> None:
        continuous = (t - self.last_anchor_t <= 0.085 and abs(offset - self.last_anchor_x) <= 24
                      and abs(y - self.last_anchor_y) <= 16)
        if not continuous and not self.confirmed:
            self.anchor_streak = self.full_hits = 0
            self.first_t = t
            self.seen_before_cutoff = False
        self.anchor_streak += 1
        self.anchor_hits += 1
        self.full_hits += int(full)
        self.last_anchor_t, self.last_anchor_x, self.last_anchor_y = t, offset, y
        if full or not self.full_hits:
            self.offset = (self.offset + offset) / 2 if self.full_hits > 1 else offset
            self.y = y
        self.seen_before_cutoff |= before_cutoff
        self.confirmed |= self.anchor_streak >= 3 and self.full_hits >= 2


@dataclass
class _LampCoverage:
    last: tuple[float, float] | None = None
    spans: list[tuple[float, float]] = field(default_factory=list)

    def observe(self, ts: TrackedState, edge: float, ref: int, right: int) -> None:
        player = ts.perception.player
        previous, self.last = self.last, None
        if player.bbox is None or player.shielded:
            return
        lo = max(ref, player.bbox.x2 + 20) + _LAMP_WIDTH / 2 - edge
        hi = right - _LAMP_WIDTH / 2 - edge
        if lo >= hi:
            return
        self.last = (lo, hi)
        if previous is None:
            return
        lo, hi = max(lo, previous[0]), min(hi, previous[1])
        if lo > hi:
            return
        if self.spans and lo <= self.spans[-1][1] and hi >= self.spans[-1][0]:
            old_lo, old_hi = self.spans.pop()
            lo, hi = min(lo, old_lo), max(hi, old_hi)
        self.spans.append((lo, hi))

    def covers(self, lo: float, hi: float) -> bool:
        return hi <= lo or any(start <= lo and end >= hi for start, end in self.spans)


@dataclass
class _Scene:
    kind: str
    start_t: float
    origin: float
    origin_known: bool
    entry_visible: bool = False
    travel: float = 0.0
    bank: float | None = None
    bank_candidate: float | None = None
    bank_hits: int = 0
    saw_void: bool = False
    ground_since: float | None = None
    floor_contact_since: float | None = None
    lamps: list[_Lamp] = field(default_factory=list)
    coin_lamp: _Lamp | None = None
    coin_frames: deque = field(default_factory=lambda: deque(maxlen=6))
    coverage: _LampCoverage = field(default_factory=_LampCoverage)
    feature: LampFeature | None = None
    prediction_t: float | None = None
    recommendation: dict = field(default_factory=dict)
    presses: list[dict] = field(default_factory=list)
    omitted_presses: int = 0


class LampObserver:
    """Observe one run from live tracked frames or offline replay."""

    def __init__(
        self, vision: VisionConfig, library: tuple[LampSample, ...] | None = None, *, record: bool = True,
    ):
        self._vision = vision
        self._library = library
        self._left = vision.playfield_x1 + 4
        self._right = vision.playfield_x2 - 4
        self._scene: _Scene | None = None
        self._records: list[dict] = []
        self._omitted_encounters = 0
        self._last_t: float | None = None
        self._last_vx = 0.0
        self._release_flight = ReleaseFlightObserver(vision) if record else None

    def observe(
        self, ts: TrackedState, reason: str, space_pressed: bool, *, space_released: bool = False,
    ) -> None:
        p = ts.perception
        if p.state != GameState.PLAYING or p.is_transition or p.is_rush:
            self.interrupt("transition" if p.is_transition else "rush" if p.is_rush else p.state.value)
            return
        if not math.isfinite(ts.t) or not math.isfinite(ts.vx_px_s):
            self.interrupt("invalid_frame")
            return
        dt = 0.0 if self._last_t is None else ts.t - self._last_t
        if self._last_t is not None and dt <= 0:
            return
        if dt > _MAX_FRAME_GAP:
            self.interrupt("frame_gap")
            dt = 0.0
        scene = self._scene
        vx = max(0.0, ts.vx_px_s)
        if scene is not None and scene.kind == "laser" and not p.has_ground_under_player:
            self._finish("interrupted", "ground_lost")
            scene = None
        if scene is None:
            scene = self._scene = self._start(ts)
        else:
            scene.travel += dt * (self._last_vx + vx) / 2
        self._last_t = ts.t
        self._last_vx = vx
        if scene is not None and self._ms(ts.t - scene.start_t) > MAX_SCENE_MS:
            self._finish("interrupted", "scene_timeout")
            return
        if scene is not None:
            crossed = self._terrain(scene, ts)
            if not crossed and scene.kind == "cliff":
                interrupted_by = self._cliff_interruption(scene, ts, dt)
                if interrupted_by is not None:
                    self._finish("interrupted", interrupted_by)
                    scene = self._scene = self._start(ts)
                    if scene is None:
                        return
                    crossed = self._terrain(scene, ts)
            if space_pressed and self._release_flight is not None:
                if len(scene.presses) < _MAX_PRESSES:
                    scene.presses.append({"ms": self._ms(ts.t - scene.start_t), "reason": reason})
                else:
                    scene.omitted_presses += 1
            self._lamps(scene, ts)
            if scene.kind == "cliff" and (self._release_flight is not None or scene.prediction_t is None):
                scene.coverage.observe(ts, scene.origin - scene.travel, self._vision.ref_player_x, self._right)
            self._freeze(scene, ts)
        if self._release_flight is not None:
            self._release_flight.observe(
                ts, reason, space_pressed=space_pressed, space_released=space_released,
                over_cliff=(scene is not None and scene.kind == "cliff" and scene.saw_void
                            and not p.has_ground_under_player),
            )
        if scene is not None and crossed:
            self._finish("crossed", None)

    def interrupt(self, reason: str) -> None:
        if self._release_flight is not None:
            self._release_flight.interrupt(reason)
        self._finish("interrupted", reason)
        self._last_t = None
        self._last_vx = 0.0

    def cliff_spacing(self) -> tuple[float, tuple[float, float], int] | None:
        """Read an active first-to-second match as first offset, spacing interval and run count."""
        scene = self._scene
        if scene is None or scene.feature is None or scene.recommendation.get("prediction") != "multi":
            return None
        first = min(scene.lamps, key=lambda lamp: lamp.offset)
        if first is not scene.coin_lamp:
            return None
        lo, hi = scene.recommendation["expected_next_px_range"]
        return scene.feature.first_px, (lo, hi), scene.recommendation["support"]

    def summary(self) -> dict:
        records = list(self._records)
        omitted = self._omitted_encounters
        if self._scene is not None and self._release_flight is not None:
            pending = self._record(self._scene, "unknown", "in_progress")
            if pending is not None:
                if len(records) < _MAX_ENCOUNTERS:
                    records.append(pending)
                else:
                    omitted += 1
        return {
            "schema_version": SCHEMA_VERSION, "encounters": deepcopy(records),
            "omitted_encounters": omitted,
            "release_flight": (deepcopy(self._release_flight.summary())
                               if self._release_flight is not None else None),
        }

    def _start(self, ts: TrackedState) -> _Scene | None:
        p = ts.perception
        ref = self._vision.ref_player_x
        gap = min((gap for gap in p.cliffs if gap.x2 > ref and gap.x2 - gap.x1 >= 75),
                  key=lambda gap: gap.x1, default=None)
        if p.has_ground_under_player:
            laser = min((ob.bbox for ob in p.obstacles if ob.kind == "laser" and ob.bbox.x2 > ref),
                        key=lambda box: box.x1, default=None)
            if laser is not None and (gap is None or laser.x1 < gap.x1):
                return _Scene("laser", ts.t, laser.x1, laser.x1 > self._left + 3)
        if gap is not None:
            return _Scene("cliff", ts.t, gap.x1, gap.x1 > self._left + 3,
                          entry_visible=p.has_ground_under_player and gap.x1 >= ref + _CLIFF_ENTRY_LEAD)
        return None

    def _cliff_interruption(self, scene: _Scene, ts: TrackedState, dt: float) -> str | None:
        """Retire an unconfirmed cliff once solid terrain separates it from what follows."""
        p = ts.perception
        ref = self._vision.ref_player_x
        edge = scene.origin - scene.travel
        clear_ground = (
            edge < ref - 50 and p.has_ground_under_player
            and not any(gap.x1 < ref + 50 and gap.x2 > ref - 18 for gap in p.cliffs)
        )
        if not clear_ground:
            scene.ground_since = None
            scene.floor_contact_since = None
            return None

        if scene.ground_since is None or dt > _GROUND_MAX_GAP_S:
            scene.ground_since = ts.t
        measured_contact = p.player.detected and (ts.floor_contact or (ts.grounded and p.player.on_ground))
        if not measured_contact:
            scene.floor_contact_since = None
        elif scene.floor_contact_since is None or dt > _GROUND_MAX_GAP_S:
            scene.floor_contact_since = ts.t
        elif ts.t - scene.floor_contact_since >= _GROUND_CONFIRM_S:
            return "ground_reacquired"

        if (ts.t - scene.ground_since >= _GROUND_CONFIRM_S
                and edge < self._left - _CLIFF_EDGE_TOLERANCE
                and any(gap.x1 >= ref + _CLIFF_ENTRY_LEAD and gap.x2 - gap.x1 >= 75 for gap in p.cliffs)):
            return "separate_cliff"
        return None

    def _terrain(self, scene: _Scene, ts: TrackedState) -> bool:
        p = ts.perception
        edge = scene.origin - scene.travel
        ref = self._vision.ref_player_x
        if scene.kind == "laser":
            for ob in p.obstacles:
                if ob.kind == "laser" and abs(ob.bbox.x1 - max(edge, self._left)) <= 30:
                    if ob.bbox.x2 < self._right - 3:
                        scene.bank = ob.bbox.x2 - edge
                    break
        else:
            bank_reading = None
            for gap in p.cliffs:
                # A far-offscreen left edge can only match a gap clipped by the viewport.
                if gap.x2 - gap.x1 < 55 or not _matches_cliff_edge(gap, edge, self._left):
                    continue
                if scene.bank is not None and edge + scene.bank < self._left:
                    continue
                if gap.x1 > self._left + 3 and scene.origin_known:
                    scene.travel = scene.origin - gap.x1
                    edge = gap.x1
                if gap.x1 <= ref < gap.x2 and not p.has_ground_under_player:
                    scene.saw_void = True
                if gap.x2 < self._right - 3:
                    bank_reading = gap.x2 - edge
                if scene.bank is not None and abs(gap.x2 - min(edge + scene.bank, self._right)) > 38:
                    scene.bank = None
                break
            if bank_reading is None:
                scene.bank_candidate = None
                scene.bank_hits = 0
            elif scene.bank_candidate is not None and abs(scene.bank_candidate - bank_reading) <= 30:
                scene.bank_hits += 1
                scene.bank = (scene.bank_candidate + bank_reading) / 2
                scene.bank_candidate = bank_reading
            else:
                scene.bank_hits = 1
                scene.bank_candidate = bank_reading
        bank_x = None if scene.bank is None else edge + scene.bank
        if bank_x is None:
            return False
        if scene.kind == "laser":
            return p.has_ground_under_player and bank_x < ref - 20
        return (scene.saw_void and bank_x < ref - 6
                and p.has_ground_under_player and p.player.detected
                and (ts.floor_contact or (ts.grounded and p.player.on_ground)))

    def _lamps(self, scene: _Scene, ts: TrackedState) -> None:
        edge = scene.origin - scene.travel
        cutoff_x = self._vision.ref_player_x + _PREDICTION_DISTANCE
        for ch in ts.valid_chandeliers:
            b = ch.bbox
            full = b.x1 > self._left + 3 and b.x2 < self._right - 3
            if full and b.w < 100:
                continue
            # The detector also returns groups of coins touching dark lines.
            # A new track needs the normal chandelier band and silhouette.
            # A swinging character may distort an already anchored lamp.
            has_shape = _has_lamp_shape(b, full=full)
            x = b.cx
            if b.x2 >= self._right - 3:
                x = b.x1 + _LAMP_WIDTH / 2
            elif b.x1 <= self._left + 3:
                x = b.x2 - _LAMP_WIDTH / 2
            offset = x - edge
            if offset < -25:
                continue
            match = min(scene.lamps, key=lambda lamp: abs(lamp.offset - offset), default=None)
            if match is not None and abs(match.offset - offset) < _MIN_LAMP_SPACING:
                if (match.last_t < ts.t and abs(match.offset - offset) <= 55
                        and abs(match.y - b.y2) <= 35 and (has_shape or match.confirmed)):
                    match.hits += 1
                    match.last_t = ts.t
                    if has_shape:
                        match.anchor(ts.t, offset, b.y2, full, x > cutoff_x)
            elif has_shape and b.x1 > self._left + 3:
                scene.lamps.append(_Lamp(offset, b.y2, ts.t, ts.t, full_hits=int(full),
                                         seen_before_cutoff=x > cutoff_x, last_anchor_t=ts.t,
                                         last_anchor_x=offset, last_anchor_y=b.y2))

    def _coins(self, ts: TrackedState, first_x: float) -> tuple[set[Cell], set[Coin]]:
        p = ts.perception
        obstacles: list[BBox] = [ch.bbox for ch in p.chandeliers]
        if p.player.bbox is not None:
            b = p.player.bbox
            obstacles.append(BBox(b.x1 - 22, b.y1 - 22, b.x2 + 22, b.y2 + 22))
        elif p.player.shielded or ts.eff_feet_y is None:
            return set(), set()
        else:
            ref = self._vision.ref_player_x
            y = int(ts.eff_feet_y)
            obstacles.append(BBox(ref - 50, y - 90, ref + 50, y + 30))
        visible = set()
        for ix in range(-_COIN_GRID_X_RADIUS, _COIN_GRID_X_RADIUS + 1):
            x = round(first_x + ix * _CELL_X)
            if not max(self._left, self._vision.ref_player_x) + 20 <= x <= self._right - 20:
                continue
            for iy in range(_COIN_GRID_Y_ROWS):
                y = round(_COIN_GRID_Y0 + iy * _CELL_Y)
                if any(b.x1 - 12 <= x <= b.x2 + 12 and b.y1 - 18 <= y <= b.y2 + 18
                       for b in obstacles):
                    continue
                visible.add((ix, iy))
        coins = set()
        for item in p.collectibles:
            if item.kind in _COIN_KINDS:
                cell = (round((item.bbox.cx - first_x) / _CELL_X),
                        round((item.bbox.cy - _COIN_GRID_Y0) / _CELL_Y))
                if cell in visible:
                    coins.add((item.kind, *cell))
        return visible, coins

    def _freeze(self, scene: _Scene, ts: TrackedState) -> None:
        if scene.kind != "cliff" or not scene.entry_visible or scene.prediction_t is not None:
            return
        first = min(scene.lamps, key=lambda lamp: lamp.offset, default=None)
        if scene.coin_lamp is not first:
            scene.coin_frames.clear()
            scene.coin_lamp = first
        scene.coin_frames.append((set(), set()))
        if first is None or first.last_t != ts.t:
            return
        x = scene.origin - scene.travel + first.offset
        scene.coin_frames[-1] = self._coins(ts, x)
        distance = x - self._vision.ref_player_x
        if (not first.confirmed or not first.seen_before_cutoff
                or not _PREDICTION_DISTANCE - 55 <= distance <= _PREDICTION_DISTANCE):
            return
        visible_hits = Counter(cell for visible, _ in scene.coin_frames for cell in visible)
        coin_hits = Counter(coin for _, coins in scene.coin_frames for coin in coins)
        visible = frozenset(cell for cell, count in visible_hits.items() if count >= 2)
        # One hit is ambiguous. Compare only cells with repeatable presence or
        # repeatable visibility and no detections.
        visible -= {(x, y) for (_, x, y), count in coin_hits.items() if count == 1}
        coins = frozenset(coin for coin, count in coin_hits.items() if count >= 2 and coin[1:] in visible)
        scene.feature = LampFeature(round(first.offset, 2), round(first.y, 2), visible, coins)
        scene.prediction_t = ts.t
        other_lamp_visible = any(
            lamp.offset > first.offset and (scene.bank is None or lamp.offset < scene.bank + 15)
            for lamp in scene.lamps if lamp is not first
        )
        if other_lamp_visible:
            scene.recommendation = {"refusal": "next_already_visible"}
        elif not scene.coverage.covers(-25, first.offset - _MIN_LAMP_SPACING):
            scene.recommendation = {"refusal": "leading_lamp_unobserved"}
        else:
            scene.recommendation = recommend(scene.feature, self._library)

    def _finish(self, outcome: str, reason: str | None) -> None:
        if self._scene is not None and self._release_flight is not None:
            if self._scene.kind == "cliff":
                self._release_flight.interrupt(reason or "scene_end")
            record = self._record(self._scene, outcome, reason)
            if record is not None:
                if len(self._records) < _MAX_ENCOUNTERS:
                    self._records.append(record)
                else:
                    self._omitted_encounters += 1
        self._scene = None

    @staticmethod
    def _ms(seconds: float) -> float:
        return round(seconds * 1000, 2)

    def _record(self, scene: _Scene, outcome: str, reason: str | None) -> dict | None:
        candidates = [lamp for lamp in scene.lamps if scene.bank is None or lamp.offset < scene.bank + 15]
        if not candidates:
            return None
        lamps = sorted((lamp for lamp in candidates if lamp.confirmed
                        and (scene.bank is None or lamp.offset < scene.bank)),
                       key=lambda lamp: lamp.offset)
        first = lamps[0] if lamps else None
        complete_scan = (first is not None and scene.bank is not None
                         and scene.coverage.covers(-25, first.offset - _MIN_LAMP_SPACING)
                         and scene.coverage.covers(first.offset + _MIN_LAMP_SPACING, scene.bank + 15)
        )
        observed = "unknown"
        if len(lamps) >= 2:
            observed = "multi"
        elif (len(lamps) == 1 and outcome == "crossed" and complete_scan
              and scene.kind == "cliff" and scene.feature is not None
              and first is scene.coin_lamp and len(candidates) == 1):
            observed = "single"
        cutoff = scene.prediction_t
        first_lamp_conflict = cutoff is not None and first is not scene.coin_lamp
        later = lamps[1] if len(lamps) >= 2 and not first_lamp_conflict else None
        actual_next_ms = None
        if cutoff is not None and later is not None and later.first_t > cutoff:
            actual_next_ms = self._ms(later.first_t - cutoff)
        return {
            "kind": scene.kind, "prediction": "unknown", "support": 0, "expected_next_ms": None,
            "expected_next_ms_range": None, "expected_next_px_range": None, "match_basis": None,
            "refusal": "terrain_unsupported" if scene.kind == "laser" else
                       "cutoff_unobserved" if scene.entry_visible else "entry_truncated",
            **scene.recommendation,
            "actual_next_ms": actual_next_ms, "observed": observed, "outcome": outcome,
            "end_reason": reason, "origin_known": scene.origin_known, "entry_visible": scene.entry_visible,
            "complete_scan": complete_scan,
            "first_lamp_conflict": first_lamp_conflict,
            "feature": None if scene.feature is None else scene.feature.record(),
            "cutoff_ms": None if cutoff is None else self._ms(cutoff - scene.start_t),
            "next_offset_px": None if later is None else round(later.offset - first.offset, 2),
            "far_edge_px": None if scene.bank is None else round(scene.bank, 2),
            "lamps": [{"offset_px": round(lamp.offset, 2), "y": round(lamp.y, 2),
                       "first_ms": self._ms(lamp.first_t - scene.start_t), "frames": lamp.hits,
                       "anchor_frames": lamp.anchor_hits}
                      for lamp in lamps],
            "presses": scene.presses, "omitted_presses": scene.omitted_presses,
        }
