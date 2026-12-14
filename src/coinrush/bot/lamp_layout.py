"""Causal, per-run observation of chandelier layouts. No action selection."""

from __future__ import annotations

import json
import math
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, GameState

DEFAULT_LIBRARY_PATH = Path(__file__).resolve().parents[3] / "build" / "lamp-layouts.json"
SCHEMA_VERSION = 1
_GEOMETRY_TOLERANCE = 35.0
_LAMP_WIDTH = 146.0
_MIN_LAMP_SPACING = 105.0
_PREDICTION_DISTANCE = 275.0
_MAX_FRAME_GAP = 0.15
_CELL_X, _CELL_Y = 19.35, 38.65
_COIN_KINDS = ("gold_coin", "silver_coin")

Cell = tuple[int, int]
Coin = tuple[str, int, int]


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
            if not isinstance(rows, list):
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
            if next_ms <= 0 or next_px < _MIN_LAMP_SPACING:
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
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data = json.loads(raw, parse_float=lambda value: _number(float(value)),
                          parse_constant=lambda value: _number(float(value)))
        if type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported lamp layout library version")
        if not isinstance(data["samples"], list):
            raise ValueError("invalid lamp layout library samples")
        return tuple(LampSample.from_record(row) for row in data["samples"])
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("invalid lamp layout library") from exc


def _similar_coins(a: LampFeature, b: LampFeature) -> bool:
    shared = a.visible & b.visible
    if len(shared) < 24 or len(shared) * 2 < max(len(a.visible), len(b.visible)):
        return False
    coins_a = {coin for coin in a.coins if coin[1:] in shared}
    coins_b = {coin for coin in b.coins if coin[1:] in shared}
    union = coins_a | coins_b
    return not union or len(coins_a & coins_b) / len(union) >= 0.60


def recommend(feature: LampFeature, library: tuple[LampSample, ...] | None) -> dict:
    """Classify a frozen cliff feature against independent earlier runs."""
    result = {
        "prediction": "unknown", "support": 0, "expected_next_ms": None,
        "expected_next_ms_range": None, "expected_next_px_range": None,
        "match_basis": None, "refusal": "no_library",
    }
    if not library:
        return result
    nearby = [sample for sample in library
              if abs(feature.first_px - sample.feature.first_px) <= _GEOMETRY_TOLERANCE]
    labels = {sample.observed for sample in nearby}
    basis = "geometry"
    if len(labels) > 1:
        nearby = [sample for sample in nearby if _similar_coins(feature, sample.feature)]
        labels = {sample.observed for sample in nearby}
        basis = "coin_grid"
    by_run: dict[str, list[LampSample]] = {}
    for sample in nearby:
        by_run.setdefault(sample.run_id, []).append(sample)
    result.update(support=len(by_run), match_basis=basis)
    if len(labels) > 1:
        result["refusal"] = "conflicting_samples"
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
    seen_full: bool = False


@dataclass
class _Scene:
    kind: str
    start_t: float
    origin: float
    origin_known: bool
    travel: float = 0.0
    bank: float | None = None
    bank_hits: int = 0
    saw_void: bool = False
    lamps: list[_Lamp] = field(default_factory=list)
    coin_frames: deque = field(default_factory=lambda: deque(maxlen=6))
    feature: LampFeature | None = None
    prediction_t: float | None = None
    recommendation: dict = field(default_factory=dict)
    presses: list[dict] = field(default_factory=list)


class LampObserver:
    """Observe one run from live tracked frames or offline replay."""

    def __init__(self, vision: VisionConfig, library: tuple[LampSample, ...] | None = None):
        self._vision = vision
        self._library = library
        self._left = vision.playfield_x1 + 4
        self._right = vision.playfield_x2 - 4
        self._scene: _Scene | None = None
        self._records: list[dict] = []
        self._last_t: float | None = None
        self._last_vx = 0.0

    def observe(self, ts: TrackedState, reason: str, space_pressed: bool) -> None:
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
        if self._scene is None:
            self._scene = self._start(ts)
        scene = self._scene
        self._last_t = ts.t
        vx = max(0.0, ts.vx_px_s)
        if scene is not None:
            scene.travel += dt * (self._last_vx + vx) / 2
            if space_pressed:
                scene.presses.append({"ms": self._ms(ts.t - scene.start_t), "reason": reason})
            crossed = self._terrain(scene, ts)
            self._lamps(scene, ts)
            self._freeze(scene, ts)
            if crossed:
                self._finish("crossed", None)
            elif ts.t - scene.start_t > 8.0:
                self._finish("interrupted", "scene_timeout")
        self._last_vx = vx

    def interrupt(self, reason: str) -> None:
        self._finish("interrupted", reason)
        self._last_t = None
        self._last_vx = 0.0

    def summary(self) -> dict:
        records = list(self._records)
        if self._scene is not None:
            pending = self._record(self._scene, "unknown", "in_progress")
            if pending is not None:
                records.append(pending)
        return {"schema_version": SCHEMA_VERSION, "encounters": deepcopy(records)}

    def _start(self, ts: TrackedState) -> _Scene | None:
        p = ts.perception
        ref = self._vision.ref_player_x
        for gap in p.cliffs:
            if gap.x2 > ref and gap.x2 - gap.x1 >= 75:
                return _Scene("cliff", ts.t, gap.x1, gap.x1 > self._left + 3)
        if p.has_ground_under_player:
            for ob in p.obstacles:
                if ob.kind == "laser" and ob.bbox.x2 > ref:
                    return _Scene("laser", ts.t, ob.bbox.x1, ob.bbox.x1 > self._left + 3)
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
            for gap in p.cliffs:
                if gap.x2 - gap.x1 < 55 or abs(gap.x1 - max(edge, self._left)) > 38:
                    continue
                if scene.bank is not None and abs(gap.x2 - min(edge + scene.bank, self._right)) > 45:
                    continue
                if gap.x1 > self._left + 3 and scene.origin_known:
                    scene.travel = scene.origin - gap.x1
                    edge = gap.x1
                if gap.x1 <= ref < gap.x2 and not p.has_ground_under_player:
                    scene.saw_void = True
                if gap.x2 < self._right - 3:
                    scene.bank = gap.x2 - edge
                    scene.bank_hits += 1
                break
        bank_x = None if scene.bank is None else edge + scene.bank
        if bank_x is None:
            return False
        if scene.kind == "laser":
            return p.has_ground_under_player and bank_x < ref - 20
        return (scene.saw_void and scene.bank_hits >= 2 and bank_x < ref - 6
                and p.has_ground_under_player and p.player.detected
                and (ts.floor_contact or (ts.grounded and p.player.on_ground)))

    def _lamps(self, scene: _Scene, ts: TrackedState) -> None:
        edge = scene.origin - scene.travel
        for ch in ts.valid_chandeliers:
            b = ch.bbox
            full = b.x1 > self._left + 3 and b.x2 < self._right - 3
            if full and b.w < 100:
                continue
            x = b.cx
            if b.x2 >= self._right - 3:
                x = b.x1 + _LAMP_WIDTH / 2
            elif b.x1 <= self._left + 3:
                x = b.x2 - _LAMP_WIDTH / 2
            offset = x - edge
            if offset < -25 or (scene.bank is not None and offset >= scene.bank + 15):
                continue
            match = min(scene.lamps, key=lambda lamp: abs(lamp.offset - offset), default=None)
            if match is not None and abs(match.offset - offset) < _MIN_LAMP_SPACING:
                if (match.last_t < ts.t and abs(match.offset - offset) <= 55
                        and abs(match.y - b.y2) <= 35):
                    match.hits += 1
                    match.last_t = ts.t
                    if full or not match.seen_full:
                        match.offset = (match.offset + offset) / 2 if match.seen_full else offset
                        match.y = b.y2
                    match.seen_full |= full
            elif b.x1 > self._left + 3:
                scene.lamps.append(_Lamp(offset, b.y2, ts.t, ts.t, seen_full=full))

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
        for ix in range(-9, 10):
            x = round(first_x + ix * _CELL_X)
            if not max(self._left, self._vision.ref_player_x) + 20 <= x <= self._right - 20:
                continue
            for iy in range(1, 10):
                y = round(185 + iy * _CELL_Y)
                if any(b.x1 - 12 <= x <= b.x2 + 12 and b.y1 - 18 <= y <= b.y2 + 18
                       for b in obstacles):
                    continue
                visible.add((ix, iy))
        coins = set()
        for item in p.collectibles:
            if item.kind in _COIN_KINDS:
                cell = (round((item.bbox.cx - first_x) / _CELL_X),
                        round((item.bbox.cy - 185) / _CELL_Y))
                if cell in visible:
                    coins.add((item.kind, *cell))
        return visible, coins

    def _freeze(self, scene: _Scene, ts: TrackedState) -> None:
        if scene.kind != "cliff" or not scene.origin_known or scene.prediction_t is not None:
            return
        scene.coin_frames.append((set(), set()))
        first = min(scene.lamps, key=lambda lamp: lamp.offset, default=None)
        if first is None or first.last_t != ts.t:
            return
        x = scene.origin - scene.travel + first.offset
        scene.coin_frames[-1] = self._coins(ts, x)
        if first.hits < 2 or not first.seen_full or x > self._vision.ref_player_x + _PREDICTION_DISTANCE:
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
        scene.recommendation = (
            {"refusal": "next_already_visible"}
            if any(lamp is not first for lamp in scene.lamps)
            else recommend(scene.feature, self._library)
        )

    def _finish(self, outcome: str, reason: str | None) -> None:
        if self._scene is not None:
            record = self._record(self._scene, outcome, reason)
            if record is not None:
                self._records.append(record)
            self._scene = None

    @staticmethod
    def _ms(seconds: float) -> float:
        return round(seconds * 1000, 2)

    def _record(self, scene: _Scene, outcome: str, reason: str | None) -> dict | None:
        if not scene.lamps:
            return None
        lamps = sorted((lamp for lamp in scene.lamps if lamp.hits >= 2
                        and (scene.bank is None or lamp.offset < scene.bank + 15)),
                       key=lambda lamp: lamp.offset)
        observed = "unknown"
        if len(lamps) >= 2:
            observed = "multi"
        elif (len(lamps) == len(scene.lamps) == 1 and outcome == "crossed"
              and scene.origin_known and scene.kind == "cliff"
              and scene.feature is not None):
            observed = "single"
        cutoff = scene.prediction_t
        actual_next_ms = None
        if cutoff is not None and len(lamps) >= 2 and lamps[1].first_t > cutoff:
            actual_next_ms = self._ms(lamps[1].first_t - cutoff)
        return {
            "kind": scene.kind, "prediction": "unknown", "support": 0, "expected_next_ms": None,
            "expected_next_ms_range": None, "expected_next_px_range": None, "match_basis": None,
            "refusal": "terrain_unsupported" if scene.kind == "laser" else
                       "cutoff_unobserved" if scene.origin_known else "entry_truncated",
            **scene.recommendation,
            "actual_next_ms": actual_next_ms, "observed": observed, "outcome": outcome,
            "end_reason": reason, "origin_known": scene.origin_known,
            "feature": None if scene.feature is None else scene.feature.record(),
            "cutoff_ms": None if cutoff is None else self._ms(cutoff - scene.start_t),
            "next_offset_px": round(lamps[1].offset - lamps[0].offset, 2) if len(lamps) >= 2 else None,
            "far_edge_px": None if scene.bank is None else round(scene.bank, 2),
            "lamps": [{"offset_px": round(lamp.offset, 2), "y": round(lamp.y, 2),
                       "first_ms": self._ms(lamp.first_t - scene.start_t), "frames": lamp.hits}
                      for lamp in lamps],
            "presses": scene.presses,
        }
