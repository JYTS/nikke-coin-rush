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
_MIN_BANK_WIDTH = 55
_BANK_POSITION_TOLERANCE = 24
_MAX_COIN_COMPARISONS = 160
_MAX_ENCOUNTERS = 256
_MAX_PRESSES = 64
_GEOMETRY_TOLERANCE = 35.0
_CLIFF_EDGE_TOLERANCE = 38.0
_CLIFF_ENTRY_LEAD = 150
_GROUND_CONFIRM_S = 0.10
_GROUND_MAX_GAP_S = 0.085
_HANDOFF_BANK_MAX_AGE_S = _GROUND_CONFIRM_S + _GROUND_MAX_GAP_S
_LAMP_WIDTH = 146.0
_MIN_CLIPPED_WIDTH = 55
_MIN_FULL_LAMP_WIDTH = 120
_MAX_FULL_LAMP_WIDTH = 165
_MIN_LAMP_SPACING = 105.0
_LAMP_ANCHOR_TOLERANCE = 24.0
_CLIPPED_EDGE_ERROR_PX = _LAMP_ANCHOR_TOLERANCE
_OPEN_CLIFF_BOUNDS_VERSION = 2
_PREDICTION_DISTANCE = 275.0
_MAX_FRAME_GAP = 0.15
_MAX_OPEN_CHECK_S = 0.70
_MAX_OPEN_CHECKS = 24
_OPEN_CHECK_STEP_PX = 24
_BANK_TAIL_TOLERANCE = 35.0
_MIN_COIN_MATCH = 0.60
_COIN_SHIFTS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_CELL_X, _CELL_Y = 19.35, 38.65
_COIN_GRID_Y0 = 206
_COIN_GRID_Y_ROWS = 10
_COIN_GRID_X_MIN, _COIN_GRID_X_MAX = -13, 9
_COIN_GRID_CELLS = (_COIN_GRID_X_MAX - _COIN_GRID_X_MIN + 1) * _COIN_GRID_Y_ROWS
_COIN_KINDS = ("gold_coin", "silver_coin")

Cell = tuple[int, int]
Coin = tuple[str, int, int]


def _matches_cliff_edge(gap: CliffSegment, edge: float, left: int) -> bool:
    return (
        abs(gap.x1 - max(edge, left)) <= _CLIFF_EDGE_TOLERANCE
        and (gap.x1 <= left + 3 or edge >= left - _CLIFF_EDGE_TOLERANCE)
    )


def _cliff_floor_agrees(gap: CliffSegment, ref: int, has_ground: bool) -> bool:
    return gap.x2 > ref and (gap.x1 <= ref) != has_ground


def _has_lamp_shape(box: BBox, *, full: bool) -> bool:
    return 220 <= box.y1 <= 270 and 302 <= box.y2 <= 356 and (not full or box.w >= _MIN_FULL_LAMP_WIDTH)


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


@dataclass
class _BankTrack:
    offset: float
    since: float
    first_full_gap: CliffSegment | None
    last_full_gap: CliffSegment | None
    hits: int = 1

    def confirmed(self, t: float) -> bool:
        return self.hits >= 3 and t - self.since >= _GROUND_CONFIRM_S

    def add(self, full_gap: CliffSegment | None) -> None:
        self.hits += 1
        first, previous = self.first_full_gap, self.last_full_gap
        if first is None or previous is None:
            return
        if full_gap is not None:
            entry_shift = previous.x1 - full_gap.x1
            bank_shift = previous.x2 - full_gap.x2
            width_change = abs((full_gap.x2 - full_gap.x1) - (first.x2 - first.x1))
            if (entry_shift > 0 and bank_shift > 0
                    and abs(entry_shift - bank_shift) <= _BANK_POSITION_TOLERANCE / 2
                    and width_change <= _BANK_POSITION_TOLERANCE / 2):
                self.last_full_gap = full_gap
                return
        self.first_full_gap = self.last_full_gap = None

    def corroborated(self, t: float) -> bool:
        if self.confirmed(t):
            return True
        first, last = self.first_full_gap, self.last_full_gap
        return (self.hits >= 3 and first is not None and last is not None
                and min(first.x1 - last.x1, first.x2 - last.x2) >= _BANK_POSITION_TOLERANCE)


@dataclass(frozen=True)
class _BankEvidence:
    cliff_start: float
    edge: float
    bank_x: float
    t: float


@dataclass
class _VisibleEntry:
    first_x: int
    last_x: int
    hits: int = 1


@dataclass
class _CliffTrack:
    edge: float
    start: float
    last_seen: float
    saw_entry: bool
    left_clipped: bool
    bank: _BankTrack | None = None
    entry: _VisibleEntry | None = None


@dataclass(frozen=True)
class _CliffView:
    start: float
    edge: float
    gap: CliffSegment
    saw_entry: bool
    left_clipped: bool
    entry_confirmed: bool
    bank_px: float | None


class _CliffTimeline:
    """One causal registration of each usable cliff across missing frames."""

    def __init__(self, vision: VisionConfig):
        self._left = vision.playfield_x1 + 4
        self._right = vision.playfield_x2 - 4
        self._ref = vision.ref_player_x
        self.reset()

    def reset(self) -> None:
        self._cliff: _CliffTrack | None = None
        self._bank_evidence: _BankEvidence | None = None
        self._travel = 0.0

    def verified_bank(self, cliff_start: float | None, edge: float) -> float | None:
        evidence = self._bank_evidence
        if (evidence is None or evidence.cliff_start != cliff_start
                or abs(evidence.edge - self._travel - edge) > _CLIFF_EDGE_TOLERANCE):
            return None
        return evidence.bank_x - self._travel

    def _forget_bank(self, scene: _CliffTrack) -> None:
        if self._bank_evidence is not None and self._bank_evidence.cliff_start == scene.start:
            self._bank_evidence = None

    def _bank_floor_agrees(self, gap: CliffSegment, ts: TrackedState) -> bool:
        p = ts.perception
        if gap.x2 > self._ref:
            return _cliff_floor_agrees(gap, self._ref, p.has_ground_under_player)
        # The player can be above a distinct gap after passing this bank.
        return p.has_ground_under_player or any(
            other.x1 >= gap.x2 and other.x1 <= self._ref < other.x2 and other.x2 - other.x1 >= 55
            for other in p.cliffs
        )

    def _revalidate_bank(self, ts: TrackedState) -> None:
        evidence = self._bank_evidence
        if evidence is None:
            return
        if ts.t - evidence.t > _HANDOFF_BANK_MAX_AGE_S:
            self._bank_evidence = None
            return

        # Ignore floating-point travel noise when two endpoints just touch.
        edge = round(evidence.edge - self._travel, 9)
        bank_x = round(evidence.bank_x - self._travel, 9)
        # A nearby clipped contour can refute the bank only if it overlaps
        # the projected old gap with positive width.
        for gap in ts.perception.cliffs:
            if gap.x2 <= edge or gap.x1 >= bank_x or not _matches_cliff_edge(gap, edge, self._left):
                continue
            if (gap.x2 >= self._right or abs(bank_x - gap.x2) > _BANK_POSITION_TOLERANCE
                    or not self._bank_floor_agrees(gap, ts)):
                self._bank_evidence = None
                if self._cliff is not None and self._cliff.start == evidence.cliff_start:
                    self._cliff.bank = None
                return

    def update(self, ts: TrackedState, travel: float, dt: float) -> _CliffView | None:
        p = ts.perception
        self._travel += travel
        self._revalidate_bank(ts)
        scene = self._cliff
        if scene is not None:
            scene.edge -= travel
            gap = min(
                (item for item in p.cliffs if _matches_cliff_edge(item, scene.edge, self._left)),
                key=lambda item: abs(item.x1 - max(scene.edge, self._left)), default=None,
            )
            bank_x = self.verified_bank(scene.start, scene.edge)
            usable = (gap is not None and gap.x2 - gap.x1 >= 55
                      and _cliff_floor_agrees(gap, self._ref, p.has_ground_under_player))
            bank_behind = (bank_x is not None and gap is not None and gap.x2 <= self._ref
                           and abs(bank_x - gap.x2) <= _BANK_POSITION_TOLERANCE
                           and self._bank_floor_agrees(gap, ts))
            crossed = bank_behind or (bank_x is not None and gap is None and bank_x <= self._ref)
            timed_out = (ts.t - scene.start) * 1000 > MAX_SCENE_MS
            if timed_out:
                self._forget_bank(scene)
            if crossed or ts.t - scene.last_seen > _GROUND_CONFIRM_S or timed_out:
                self._cliff = scene = None
            elif not usable:
                scene.bank = None
                scene.entry = None
                return None
            else:
                if gap.x1 <= self._left + 3:
                    scene.left_clipped = True
                elif not scene.left_clipped:
                    scene.edge = float(gap.x1)
                scene.last_seen = ts.t

        if scene is None:
            gap = min((item for item in p.cliffs if item.x2 > self._ref and item.x2 - item.x1 >= 75),
                      key=lambda item: item.x1, default=None)
            if gap is None or not _cliff_floor_agrees(gap, self._ref, p.has_ground_under_player):
                return None
            clipped = gap.x1 <= self._left + 3
            scene = self._cliff = _CliffTrack(
                float(gap.x1), ts.t, ts.t, p.has_ground_under_player and not clipped, clipped,
            )
        if dt > _GROUND_MAX_GAP_S:
            scene.bank = None
            scene.entry = None
        return _CliffView(scene.start, scene.edge, gap, scene.saw_entry, scene.left_clipped,
                          self._observe_entry(scene, gap), self._observe_bank(scene, gap, ts))

    def _observe_entry(self, scene: _CliffTrack, gap: CliffSegment) -> bool:
        if not scene.saw_entry or scene.left_clipped or gap.x1 < self._ref + 50:
            scene.entry = None
            return False
        entry = scene.entry
        if entry is None or gap.x1 >= entry.last_x:
            scene.entry = _VisibleEntry(gap.x1, gap.x1)
            return False
        entry.last_x = gap.x1
        entry.hits += 1
        return entry.hits >= 3 and entry.first_x - gap.x1 >= _CLIFF_EDGE_TOLERANCE

    def _observe_bank(self, scene: _CliffTrack, gap: CliffSegment, ts: TrackedState) -> float | None:
        p = ts.perception
        end = min((other.x1 for other in p.cliffs if other.x1 >= gap.x2), default=self._right)
        if (end - gap.x2 < _MIN_BANK_WIDTH
                or any(ob.bbox.x1 < gap.x2 + _MIN_BANK_WIDTH and ob.bbox.x2 > gap.x2
                       for ob in p.obstacles)):
            scene.bank = None
            self._forget_bank(scene)
            return None

        evidence = self._bank_evidence
        if evidence is not None and evidence.cliff_start == scene.start:
            known_x = self.verified_bank(scene.start, scene.edge)
            if known_x is None or abs(known_x - gap.x2) > _BANK_POSITION_TOLERANCE:
                self._forget_bank(scene)
                scene.bank = None
        offset = gap.x2 - scene.edge
        bank = scene.bank
        full_gap = None if scene.left_clipped else gap
        if bank is None or abs(bank.offset - offset) > _BANK_POSITION_TOLERANCE:
            if bank is not None:
                self._forget_bank(scene)
            scene.bank = _BankTrack(offset, ts.t, full_gap, full_gap)
            return None
        bank.add(full_gap)
        if bank.corroborated(ts.t):
            self._bank_evidence = _BankEvidence(scene.start, scene.edge + self._travel,
                                               gap.x2 + self._travel, ts.t)
        else:
            self._forget_bank(scene)
        return float(gap.x2 - self._ref) if bank.confirmed(ts.t) else None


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
    bank_tail_px: float | None = None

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
        bank_tail = record.get("bank_tail_px")
        if bank_tail is not None:
            bank_tail = _number(bank_tail)
            if observed != "single" or not 0 < bank_tail <= 10_000:
                raise ValueError("invalid single lamp bank distance")
        return cls(run_id, LampFeature.from_record(record["feature"]), observed, next_ms, next_px, bank_tail)

    def record(self) -> dict:
        return {
            "run_id": self.run_id, "feature": self.feature.record(),
            "observed": self.observed, "next_ms": self.next_ms, "next_px": self.next_px,
            **({"bank_tail_px": self.bank_tail_px} if self.bank_tail_px is not None else {}),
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


def _coin_score(a: LampFeature, b: LampFeature) -> float | None:
    shared = a.visible & b.visible
    min_shared = max(24, (max(len(a.visible), len(b.visible)) + 1) // 2)
    if len(shared) < min_shared:
        return None

    coins_a = {coin for coin in a.coins if coin[1:] in shared}
    coins_b = {coin for coin in b.coins if coin[1:] in shared}
    union = coins_a | coins_b
    if not union:
        # A blank signature needs substantial visibility and a terrain check.
        return 1.0 if len(shared) >= 60 and not a.coins and not b.coins else None
    score = len(coins_a & coins_b) / len(union)
    if score == 1 or min(len(a.coins), len(b.coins)) < 3:
        return score

    for dx, dy in _COIN_SHIFTS:
        shifted = {(kind, x + dx, y + dy) for kind, x, y in b.coins}
        matches = a.coins & shifted
        if len(matches) < 3:
            continue
        mask = a.visible & {(x + dx, y + dy) for x, y in b.visible}
        if len(mask) < min_shared:
            continue
        union = {coin for coin in a.coins | shifted if coin[1:] in mask}
        score = max(score, len(matches) / len(union))
    return score


_UNKNOWN = {
    "prediction": "unknown", "support": 0, "expected_next_ms": None,
    "expected_next_ms_range": None, "expected_next_px_range": None,
    "match_basis": None, "refusal": "no_library",
}


@dataclass(frozen=True)
class _OpenCliffSpan:
    min_px: float
    visible_px: float


@dataclass(frozen=True)
class _LayoutMatches:
    basis: str | None = None
    rows: tuple[tuple[LampSample, float | None], ...] = ()
    blank: bool = False
    unavailable: str = "no_library"

    def predict(self, span: _OpenCliffSpan | None = None) -> dict:
        if self.basis is None:
            return {**_UNKNOWN, "refusal": self.unavailable}

        rows = self.rows
        if span is not None:
            rows = tuple((sample, score) for sample, score in rows
                         if sample.bank_tail_px is None
                         or span.min_px <= sample.bank_tail_px + _BANK_TAIL_TOLERANCE)
        used_terrain = len(rows) < len(self.rows)
        by_run: dict[str, tuple[float, set[LampSample]]] = {}
        labels: set[str] = set()
        unknown_labels: set[str] = set()
        for sample, score in rows:
            if score is None or (self.blank and not sample.feature.coins and not used_terrain):
                unknown_labels.add(sample.observed)
            elif score >= _MIN_COIN_MATCH:
                labels.add(sample.observed)
                best, matches = by_run.get(sample.run_id, (-1.0, set()))
                if score > best:
                    by_run[sample.run_id] = (score, {sample})
                elif score == best:
                    matches.add(sample)
        result = {**_UNKNOWN, "support": len(by_run), "match_basis": self.basis}
        if len(labels) > 1:
            result["refusal"] = "conflicting_samples"
        elif unknown_labels - labels:
            result["refusal"] = "coin_grid_unobserved"
        elif len(by_run) < 3:
            result["refusal"] = "insufficient_runs"
        elif labels == {"single"}:
            result["refusal"] = "single_candidate"
        else:
            groups = [group for _, group in by_run.values()]
            prediction = _multi_prediction(groups, "coin_grid_open_cliff" if used_terrain else self.basis)
            lo, hi = prediction["expected_next_px_range"]
            if not used_terrain or (
                span is not None and lo > span.visible_px and (not self.blank or hi - lo <= _LAMP_WIDTH)
            ):
                return prediction
            result["refusal"] = "spacing_not_supported"

        if span is not None and used_terrain and not any(sample.observed == "single" for sample, _ in rows):
            # An unfamiliar coin decoration can leave too few comparable
            # templates. Use the full multi-lamp spacing range only after the
            # visible cliff exceeds every independently measured single layout.
            single_runs = {sample.run_id for sample, _ in self.rows if sample.observed == "single"}
            groups_by_run: dict[str, set[LampSample]] = {}
            for sample, _ in rows:
                groups_by_run.setdefault(sample.run_id, set()).add(sample)
            if len(single_runs) >= 3 and len(groups_by_run) >= 3:
                prediction = _multi_prediction(list(groups_by_run.values()), "open_cliff_span")
                lo, hi = prediction["expected_next_px_range"]
                if lo > span.visible_px and hi - lo <= _LAMP_WIDTH:
                    return prediction
        return result


def _multi_prediction(groups: list[set[LampSample]], basis: str) -> dict:
    run_times = [median({sample.next_ms for sample in group}) for group in groups]
    times = [sample.next_ms for group in groups for sample in group]
    offsets = [sample.next_px for group in groups for sample in group]
    return {
        "prediction": "multi", "support": len(groups), "match_basis": basis, "refusal": None,
        "expected_next_ms": round(median(run_times), 2),
        "expected_next_ms_range": [min(times), max(times)],
        "expected_next_px_range": [min(offsets), max(offsets)],
    }


def _match_layout(feature: LampFeature, library: tuple[LampSample, ...] | None) -> _LayoutMatches:
    if not library:
        return _LayoutMatches()
    if len(library) > MAX_LIBRARY_SAMPLES:
        return _LayoutMatches(unavailable="library_too_large")
    nearby = tuple(sample for sample in library
                   if abs(feature.first_px - sample.feature.first_px) <= _GEOMETRY_TOLERANCE)
    labels = {sample.observed for sample in nearby}
    if len(labels) <= 1:
        return _LayoutMatches("geometry", tuple((sample, 1.0) for sample in nearby))
    if len(nearby) > _MAX_COIN_COMPARISONS:
        return _LayoutMatches(unavailable="too_many_competing_samples")
    scores = {template: _coin_score(feature, template) if feature.visible else None
              for template in {sample.feature for sample in nearby}}
    return _LayoutMatches("coin_grid", tuple((sample, scores[sample.feature]) for sample in nearby),
                          blank=not feature.coins)


def recommend(feature: LampFeature, library: tuple[LampSample, ...] | None) -> dict:
    """Classify a frozen cliff feature against independent earlier runs."""
    return _match_layout(feature, library).predict()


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
    anchor_box: BBox | None = None
    anchor_continued: bool = False
    clipped_exit_speed: float = 0.0
    bounded_full_hits: int = 0
    full_width_confirmed: bool = False

    def anchor(self, t: float, offset: float, box: BBox, full: bool, before_cutoff: bool) -> None:
        y = box.y2
        dt = t - self.last_anchor_t
        continuous = (0 < dt <= _GROUND_MAX_GAP_S
                      and abs(offset - self.last_anchor_x) <= _LAMP_ANCHOR_TOLERANCE
                      and abs(y - self.last_anchor_y) <= 16)
        if not continuous:
            self.bounded_full_hits = 0
        if full:
            if box.w <= _MAX_FULL_LAMP_WIDTH:
                self.bounded_full_hits += 1
                self.full_width_confirmed |= self.bounded_full_hits >= 2
            else:
                self.bounded_full_hits = 0
                self.full_width_confirmed = False
        previous_box = self.anchor_box
        self.clipped_exit_speed = 0.0
        if (continuous and previous_box is not None and box.x1 == previous_box.x1
                and box.x2 < previous_box.x2):
            self.clipped_exit_speed = (previous_box.x2 - box.x2) / dt
        self.anchor_box, self.anchor_continued = box, continuous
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
    earlier_lamps: list[_Lamp] = field(default_factory=list)
    coin_lamp: _Lamp | None = None
    coin_frames: deque[tuple[TrackedState, float]] = field(default_factory=lambda: deque(maxlen=6))
    coverage: _LampCoverage = field(default_factory=_LampCoverage)
    feature: LampFeature | None = None
    cutoff_t: float | None = None
    matches: _LayoutMatches | None = None
    layout_start: float | None = None
    archive_only: bool = False
    record_unlit_inputs: bool = False
    scanning_cliff: bool = False
    open_right_x: int | None = None
    last_open_anchor_t: float | None = None
    last_open_reading: tuple[float, _OpenCliffSpan] | None = None
    live_open_reading: tuple[float, float] | None = None
    open_checks: list[tuple[float, _OpenCliffSpan]] = field(default_factory=list)
    recommendation: dict = field(default_factory=dict)
    prediction_t: float | None = None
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
        self._cliffs = _CliffTimeline(vision)
        self.cliff_view: _CliffView | None = None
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
            self._cliffs.reset()
            self.cliff_view = None
            if self._scene is not None:
                self._scene.last_open_reading = None
                self._scene.live_open_reading = None
            return
        if dt > _MAX_FRAME_GAP:
            self.interrupt("frame_gap")
            dt = 0.0
        scene = self._scene
        vx = max(0.0, ts.vx_px_s)
        travel = dt * (self._last_vx + vx) / 2
        self.cliff_view = self._cliffs.update(ts, travel, dt)
        if scene is not None and scene.kind == "laser" and not p.has_ground_under_player:
            self._finish("interrupted", "ground_lost")
            scene = None
        if scene is None:
            scene = self._scene = self._start(ts)
        else:
            scene.travel += travel
        self._last_t = ts.t
        self._last_vx = vx
        if scene is not None and self._ms(ts.t - scene.start_t) > MAX_SCENE_MS:
            self._finish("interrupted", "scene_timeout")
            return
        if scene is not None:
            handoff = self._separate_visible_cliff(scene, ts)
            crossed = self._terrain(scene, ts)
            if scene.kind == "cliff":
                interrupted_by = "separate_cliff" if handoff else None
                if interrupted_by is None and not crossed:
                    interrupted_by = self._cliff_interruption(scene, ts, dt)
                archive_only = interrupted_by is None and not crossed and self._separate_for_history(scene, ts)
                if archive_only:
                    interrupted_by = "separate_cliff"
                if interrupted_by is not None:
                    self._finish("crossed" if crossed else "interrupted", None if crossed else interrupted_by)
                    scene = self._scene = self._start(
                        ts, archive_only=archive_only, record_unlit_inputs=interrupted_by == "separate_cliff",
                    )
                    if scene is None:
                        return
                    crossed = self._terrain(scene, ts)
                elif not crossed and self._reopen_unfrozen_layout(scene):
                    crossed = self._terrain(scene, ts)
            if space_pressed and self._release_flight is not None:
                if len(scene.presses) < _MAX_PRESSES:
                    scene.presses.append({"ms": self._ms(ts.t - scene.start_t), "reason": reason})
                else:
                    scene.omitted_presses += 1
            # A fresh timeline registration can be too close for layout
            # prediction while still corroborating the old encounter's scan.
            historical_scan = (self._release_flight is not None
                               and (not scene.entry_visible or self.cliff_view is not None))
            scanning = scene.scanning_cliff and (self._layout_current(scene) or historical_scan)
            if (scene.kind != "cliff" or scanning
                    or (self._release_flight is not None and not scene.entry_visible)):
                self._lamps(scene, ts)
            if scene.kind == "cliff" and (self._release_flight is not None or scene.cutoff_t is None):
                if scanning:
                    scene.coverage.observe(ts, scene.origin - scene.travel, self._vision.ref_player_x, self._right)
                else:
                    scene.coverage.last = None
            self._freeze(scene, ts)
            self._recheck_open_cliff(scene, ts)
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
        self._cliffs.reset()
        self.cliff_view = None

    def _layout_current(self, scene: _Scene) -> bool:
        return self.cliff_view is not None and scene.layout_start == self.cliff_view.start

    @property
    def layout_available(self) -> bool:
        return self._scene is not None and not self._scene.archive_only and self._layout_current(self._scene)

    def _separate_visible_cliff(self, scene: _Scene, ts: TrackedState) -> bool:
        view = self.cliff_view
        if (scene.kind != "cliff" or view is None or self._layout_current(scene) or view.left_clipped):
            return False
        edge = scene.origin - scene.travel
        bank_x = self._cliffs.verified_bank(scene.layout_start, edge)
        if (bank_x is None or _matches_cliff_edge(view.gap, edge, self._left)
                or view.gap.x1 - bank_x < _MIN_BANK_WIDTH):
            return False
        # Require a previously verified bank between the two entries, and
        # never replace a cliff that is still visible and ahead of the player.
        return not any(
            gap.x2 - gap.x1 >= 55 and _matches_cliff_edge(gap, edge, self._left)
            and _cliff_floor_agrees(gap, self._vision.ref_player_x, ts.perception.has_ground_under_player)
            for gap in ts.perception.cliffs
        )

    def _separate_for_history(self, scene: _Scene, ts: TrackedState) -> bool:
        view = self.cliff_view
        edge = scene.origin - scene.travel
        # Without a fresh bank, only a sustained, independently visible
        # entrance after persistent ground can reassign the current input.
        return (
            view is not None and not self._layout_current(scene) and view.entry_confirmed
            and scene.origin_known and edge < self._left - _CLIFF_EDGE_TOLERANCE
            and scene.ground_since is not None
            and round(ts.t - scene.ground_since, 9) >= _GROUND_CONFIRM_S
        )

    def _reopen_unfrozen_layout(self, scene: _Scene) -> bool:
        view = self.cliff_view
        if (scene.kind != "cliff" or scene.archive_only or scene.cutoff_t is not None
                or view is None or self._layout_current(scene)
                or not view.saw_entry or view.gap.x1 < self._vision.ref_player_x + _CLIFF_ENTRY_LEAD
                or not _matches_cliff_edge(view.gap, scene.origin - scene.travel, self._left)):
            return False
        # Keep the encounter and its inputs, but measurements from before the
        # loss cannot participate in the new first-lamp decision.
        scene.earlier_lamps.extend(lamp for lamp in scene.lamps if lamp.confirmed)
        scene.layout_start = view.start
        scene.origin, scene.travel = view.edge, 0.0
        scene.origin_known = scene.entry_visible = True
        scene.lamps.clear()
        scene.coin_lamp = None
        scene.coin_frames.clear()
        scene.coverage = _LampCoverage()
        scene.bank = scene.bank_candidate = None
        scene.bank_hits = 0
        scene.saw_void = False
        return True

    def cliff_spacing(self) -> tuple[float, tuple[float, float], int] | None:
        """Read an active first-to-second match as first offset, spacing interval and run count."""
        scene = self._scene
        if (scene is None or self._last_t is None or scene.feature is None
                or not self._layout_current(scene)
                or scene.recommendation.get("prediction") != "multi"):
            return None
        if scene.prediction_t != scene.cutoff_t and scene.live_open_reading is None:
            return None
        first = min(scene.lamps, key=lambda lamp: lamp.offset)
        if first is not scene.coin_lamp or self._has_later_lamp(scene, first, self._last_t):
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

    def _start(
        self, ts: TrackedState, *, archive_only: bool = False, record_unlit_inputs: bool = False,
    ) -> _Scene | None:
        p = ts.perception
        ref = self._vision.ref_player_x
        view = self.cliff_view
        gap = view.gap if view is not None else min(
            (gap for gap in p.cliffs if gap.x2 > ref and gap.x2 - gap.x1 >= 75),
            key=lambda gap: gap.x1, default=None,
        )
        if p.has_ground_under_player:
            laser = min((ob.bbox for ob in p.obstacles if ob.kind == "laser" and ob.bbox.x2 > ref),
                        key=lambda box: box.x1, default=None)
            if laser is not None and (gap is None or laser.x1 < gap.x1):
                return _Scene("laser", ts.t, laser.x1, laser.x1 > self._left + 3)
        if gap is not None:
            return _Scene("cliff", ts.t, gap.x1, gap.x1 > self._left + 3,
                          entry_visible=(not archive_only and view is not None and view.saw_entry
                                         and gap.x1 >= ref + _CLIFF_ENTRY_LEAD),
                          layout_start=view.start if view is not None else None, archive_only=archive_only,
                          record_unlit_inputs=record_unlit_inputs)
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
            bank_reading = scene.open_right_x = None
            scene.scanning_cliff = False
            view = self.cliff_view if self._layout_current(scene) else None
            gaps = (view.gap,) if view is not None else p.cliffs
            for gap in gaps:
                # A far-offscreen left edge can only match a gap clipped by the viewport.
                if view is None and (gap.x2 - gap.x1 < 55 or not _matches_cliff_edge(gap, edge, self._left)):
                    continue
                if scene.bank is not None and edge + scene.bank < self._left:
                    continue
                if view is not None:
                    edge = view.edge
                    scene.travel = scene.origin - edge
                elif gap.x1 > self._left + 3 and scene.origin_known:
                    scene.travel = scene.origin - gap.x1
                    edge = gap.x1
                floor_agrees = _cliff_floor_agrees(gap, ref, p.has_ground_under_player)
                scene.scanning_cliff = floor_agrees
                if gap.x1 <= ref < gap.x2 and not p.has_ground_under_player:
                    scene.saw_void = True
                if gap.x2 < self._right - 3:
                    bank_reading = gap.x2 - edge
                elif gap.x2 >= self._right and view is not None:
                    scene.open_right_x = self._right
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
                        match.anchor(ts.t, offset, b, full, x > cutoff_x)
            elif has_shape and b.x1 > self._left + 3:
                scene.lamps.append(_Lamp(offset, b.y2, ts.t, ts.t, full_hits=int(full),
                                         seen_before_cutoff=x > cutoff_x, last_anchor_t=ts.t,
                                         last_anchor_x=offset, last_anchor_y=b.y2, anchor_box=b,
                                         bounded_full_hits=int(full and b.w <= _MAX_FULL_LAMP_WIDTH)))

    def _coins(self, ts: TrackedState, first_x: float) -> tuple[set[Cell], set[Coin]]:
        p = ts.perception
        obstacles: list[BBox] = [ch.bbox for ch in p.chandeliers]
        if not any(box.x1 <= first_x <= box.x2 and _has_lamp_shape(box, full=False)
                   for box in obstacles):
            # Preserve the occlusion mask through an intermittent contour loss.
            obstacles.append(BBox(round(first_x - _LAMP_WIDTH / 2), 220,
                                  round(first_x + _LAMP_WIDTH / 2), 356))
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
        for ix in range(_COIN_GRID_X_MIN, _COIN_GRID_X_MAX + 1):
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
        if (scene.kind != "cliff" or not scene.entry_visible or scene.cutoff_t is not None
                or not self._layout_current(scene)):
            return
        first = min(scene.lamps, key=lambda lamp: lamp.offset, default=None)
        if scene.coin_lamp is not first:
            scene.coin_frames.clear()
            scene.coin_lamp = first
        if first is None:
            return
        edge = scene.origin - scene.travel
        scene.coin_frames.append((ts, edge))
        x = edge + first.offset
        distance = x - self._vision.ref_player_x
        if (first.last_anchor_t != ts.t or not first.confirmed or not first.seen_before_cutoff
                or not _PREDICTION_DISTANCE - 55 <= distance <= _PREDICTION_DISTANCE):
            return

        # Reproject the recent frames using one anchor. A missed lamp detection
        # can still yield coins while the same cliff edge remains tracked.
        visible_hits: Counter[Cell] = Counter()
        coin_hits: Counter[Coin] = Counter()
        for frame, frame_edge in scene.coin_frames:
            if ts.t - frame.t > 0.24 or not any(
                _matches_cliff_edge(gap, frame_edge, self._left) for gap in frame.perception.cliffs
            ):
                continue
            visible, coins = self._coins(frame, frame_edge + first.offset)
            visible_hits.update(visible)
            coin_hits.update(coins)
        visible = frozenset(cell for cell, count in visible_hits.items() if count >= 2)
        # One hit is ambiguous. Compare only cells with repeatable presence or
        # repeatable visibility and no detections.
        visible -= {(x, y) for (_, x, y), count in coin_hits.items() if count == 1}
        coins = frozenset(coin for coin, count in coin_hits.items() if count >= 2 and coin[1:] in visible)
        scene.feature = LampFeature(round(first.offset, 2), round(first.y, 2), visible, coins)
        scene.cutoff_t = ts.t
        scene.last_open_anchor_t = first.last_anchor_t
        if self._has_later_lamp(scene, first):
            scene.recommendation = {"refusal": "next_already_visible"}
        elif (not scene.coverage.covers(-25, first.offset - _MIN_LAMP_SPACING)
              or any(lamp.offset <= first.offset - _MIN_LAMP_SPACING for lamp in scene.earlier_lamps)):
            scene.recommendation = {"refusal": "leading_lamp_unobserved"}
        else:
            scene.matches = _match_layout(scene.feature, self._library)
            scene.recommendation = scene.matches.predict()
            if scene.recommendation["prediction"] == "multi":
                scene.prediction_t = ts.t

    @staticmethod
    def _has_later_lamp(scene: _Scene, first: _Lamp, t: float | None = None) -> bool:
        # The cutoff excludes any earlier possible sighting. After that point,
        # keep blocking only confirmed or still-fresh later tracks.
        return (
            any(lamp.offset > first.offset and (scene.bank is None or lamp.offset < scene.bank + 15)
                and (t is None or lamp.confirmed or t - lamp.last_t <= _GROUND_MAX_GAP_S)
                for lamp in scene.lamps)
            or any(lamp.offset >= first.offset + _MIN_LAMP_SPACING
                   and (scene.bank is None or lamp.offset < scene.bank + 15)
                   for lamp in scene.earlier_lamps)
        )

    def _open_cliff_span(self, first: _Lamp, right: int) -> _OpenCliffSpan | None:
        box = first.anchor_box
        if box is None or not first.anchor_continued or box.x2 >= self._right - 3:
            return None
        if box.x1 > self._left + 3:
            distance = right - box.cx
            return _OpenCliffSpan(distance, distance)
        if (not first.full_width_confirmed
                or abs(first.last_anchor_x - first.offset) > _LAMP_ANCHOR_TOLERANCE
                or not _LAMP_WIDTH / 2 <= box.w <= _MAX_FULL_LAMP_WIDTH):
            return None
        # The same track previously verified the full-width interval. A
        # reacquired contour must establish continuity before its edge counts.
        distance_to_edge = right - box.x2
        return _OpenCliffSpan(
            distance_to_edge + max(box.w, _MIN_FULL_LAMP_WIDTH) / 2 - _CLIPPED_EDGE_ERROR_PX,
            distance_to_edge + _MAX_FULL_LAMP_WIDTH / 2 + _CLIPPED_EDGE_ERROR_PX,
        )

    def _recheck_open_cliff(self, scene: _Scene, ts: TrackedState) -> None:
        first = scene.coin_lamp
        if scene.matches is None or scene.cutoff_t is None or first is None:
            return
        late = scene.prediction_t is not None and scene.prediction_t != scene.cutoff_t
        if not late and (ts.t - scene.cutoff_t > _MAX_OPEN_CHECK_S
                         or (self._release_flight is None
                             and (scene.prediction_t is not None or scene.matches.basis != "coin_grid"))):
            return

        active, scene.live_open_reading = scene.live_open_reading, None
        previous, scene.last_open_reading = scene.last_open_reading, None
        if (self._has_later_lamp(scene, first, ts.t) or any(lamp.offset < first.offset for lamp in scene.lamps)
                or scene.open_right_x is None or ts.perception.player.shielded):
            return
        current = None
        if first.last_anchor_t == ts.t:
            last_anchor, scene.last_open_anchor_t = scene.last_open_anchor_t, ts.t
            if last_anchor is None or ts.t - last_anchor > _GROUND_MAX_GAP_S or not first.anchor_continued:
                return
            current = self._open_cliff_span(first, scene.open_right_x)
        if current is None:
            self._carry_open_cliff(scene, first, ts, active)
            return

        scene.last_open_reading = (ts.t, current)
        if previous is None or ts.t - previous[0] > _GROUND_MAX_GAP_S:
            return
        last = previous[1]
        dt = ts.t - previous[0]
        shift = (current.min_px + current.visible_px - last.min_px - last.visible_px) / 2
        if not 0 < shift <= max(ts.vx_px_s, 0) * dt + _GEOMETRY_TOLERANCE:
            return

        # Reject short banks with both sightings and use the current visibility
        # ceiling for the candidate second lamp.
        span = _OpenCliffSpan(min(last.min_px, current.min_px), current.visible_px)
        capture = (
            (not late or self._release_flight is not None)
            and ts.t - scene.cutoff_t <= _MAX_OPEN_CHECK_S
            and len(scene.open_checks) < _MAX_OPEN_CHECKS
            and (not scene.open_checks or span.min_px >= scene.open_checks[-1][1].min_px + _OPEN_CHECK_STEP_PX)
        )
        if capture:
            scene.open_checks.append((self._ms(ts.t - scene.start_t), span))
        if late:
            lo, hi = scene.recommendation["expected_next_px_range"]
            if lo <= span.visible_px:
                return
            candidate = scene.matches.predict(span)
            if candidate["prediction"] == "multi":
                new_lo, new_hi = candidate["expected_next_px_range"]
                if lo <= new_lo <= new_hi <= hi:
                    scene.live_open_reading = (ts.t, span.visible_px)
            return

        if capture and scene.prediction_t is None:
            result = scene.matches.predict(span)
            if result["prediction"] == "multi":
                scene.recommendation = result
                scene.prediction_t = ts.t
                scene.live_open_reading = (ts.t, span.visible_px)

    def _carry_open_cliff(
        self, scene: _Scene, first: _Lamp, ts: TrackedState, active: tuple[float, float] | None,
    ) -> None:
        # A narrowing contour can reaffirm visibility with its measured edge.
        # Once it vanishes there is no reliable bound from a sampled scroll speed.
        box = first.anchor_box
        if (active is None or box is None or box.x1 > self._left + 3 or box.w >= _LAMP_WIDTH / 2
                or first.last_anchor_t != ts.t or first.clipped_exit_speed <= 0
                or ts.t - active[0] > _GROUND_MAX_GAP_S):
            return
        upper = max(active[1], self._right - box.x2 + _MAX_FULL_LAMP_WIDTH / 2 + _CLIPPED_EDGE_ERROR_PX)
        if upper < scene.recommendation["expected_next_px_range"][0]:
            scene.live_open_reading = (ts.t, upper)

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
        current = [lamp for lamp in candidates if lamp.confirmed
                   and (scene.bank is None or lamp.offset < scene.bank)]
        lamps = list(current)
        for lamp in scene.earlier_lamps:
            if scene.bank is not None and lamp.offset >= scene.bank:
                continue
            if not any(abs(lamp.offset - existing.offset) < _MIN_LAMP_SPACING for existing in lamps):
                lamps.append(lamp)
                candidates.append(lamp)
        if not candidates and not (scene.record_unlit_inputs and (scene.presses or scene.omitted_presses)):
            return None
        lamps.sort(key=lambda lamp: lamp.offset)

        def first_seen(lamp: _Lamp) -> float:
            earlier_t = min((earlier.first_t for earlier in scene.earlier_lamps
                             if abs(lamp.offset - earlier.offset) < _MIN_LAMP_SPACING), default=lamp.first_t)
            return min(lamp.first_t, earlier_t)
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
        cutoff = scene.cutoff_t if candidates else None
        prediction_t = scene.prediction_t if candidates else None
        first_lamp_conflict = cutoff is not None and first is not scene.coin_lamp
        later = lamps[1] if len(lamps) >= 2 and not first_lamp_conflict else None
        actual_next_ms = None
        if cutoff is not None and later is not None and first_seen(later) > cutoff:
            actual_next_ms = self._ms(first_seen(later) - cutoff)
        return {
            "kind": scene.kind, "prediction": "unknown", "support": 0, "expected_next_ms": None,
            "expected_next_ms_range": None, "expected_next_px_range": None, "match_basis": None,
            "refusal": "terrain_unsupported" if scene.kind == "laser" else
                       "cutoff_unobserved" if scene.entry_visible else "entry_truncated",
            **(scene.recommendation if candidates else {}),
            "actual_next_ms": actual_next_ms, "observed": observed, "outcome": outcome,
            "end_reason": reason, "origin_known": scene.origin_known, "entry_visible": scene.entry_visible,
            "complete_scan": complete_scan,
            "first_lamp_conflict": first_lamp_conflict,
            "feature": scene.feature.record() if candidates and scene.feature is not None else None,
            "cutoff_ms": None if cutoff is None else self._ms(cutoff - scene.start_t),
            "prediction_ms": None if prediction_t is None else self._ms(prediction_t - scene.start_t),
            "open_cliff_bounds_version": _OPEN_CLIFF_BOUNDS_VERSION,
            "open_cliff_checks": ([[ms, span.min_px, span.visible_px] for ms, span in scene.open_checks]
                                  if candidates else []),
            "next_offset_px": None if later is None else round(later.offset - first.offset, 2),
            "far_edge_px": None if scene.bank is None else round(scene.bank, 2),
            "lamps": [{"offset_px": round(lamp.offset, 2), "y": round(lamp.y, 2),
                       "first_ms": self._ms(first_seen(lamp) - scene.start_t), "frames": lamp.hits,
                       "anchor_frames": lamp.anchor_hits}
                      for lamp in lamps],
            "presses": scene.presses, "omitted_presses": scene.omitted_presses,
        }
