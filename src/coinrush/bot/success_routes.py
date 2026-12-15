"""Causal retrieval of observed cliff trajectories, with a read-only offline extractor."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, deque
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Literal

from coinrush.bot.config import BotConfig
from coinrush.bot.fault_eval import _read_bgr_image, discover_run_dirs
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.sim.cliff_rebuild import _Capture, _number, _read_clip, _timelines
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import CliffSegment, FramePerception, GameState

Phase = Literal["approach", "first_hook", "relay"]
Outcome = Literal["landed", "fell", "incomplete"]
_SCHEMA_VERSION = 1
_MAX_ROUTES = 2048
_MAX_LIBRARY_BYTES = 12 * 1024 * 1024
_MAX_SCENE_S = 8.0
_MAX_FRAME_GAP_S = 0.12
_MIN_LAND_FOLLOW_S = 0.12
_MAX_ACTIONS = 24
_MAX_NEIGHBORS = 3
_RUN_GROUP = re.compile(r"run-(\d{8}-\d{6})(?:-\d+)?")
_FALL_REASONS = {"fell_in_cliff", "fell_in_cliff_after_grapple"}
_ACTION_PAIRS = {"jump": "jump_release", "hook": "release"}
_ACTION_KINDS = {*_ACTION_PAIRS, *_ACTION_PAIRS.values()}
_JUMP_REASONS = {"jump_cliff", "jump_for_chandelier", "jump_edge", "jump_obstacle"}
_TERMINAL_STATES = {"game_over_pending", "settlement"}


@dataclass(frozen=True)
class RouteQuery:
    """Only the state visible before a decision. Distances use 1280×720 pixels."""

    phase: Phase
    speed_px_s: float
    feet_y: float
    vy_px_s: float
    entry_px: float
    lamp_px: float | None
    lamp_spacing_px: float | None
    bank_px: float | None
    coins: tuple[tuple[str, int, int], ...]
    obstacles: tuple[tuple[str, int], ...]
    since_release_s: float | None = None

    @classmethod
    def from_tracked(
        cls, ts: TrackedState, phase: Phase, *, since_release_s: float | None = None,
        vision: VisionConfig | None = None,
    ) -> RouteQuery | None:
        """Project a live snapshot using the same geometry as the extractor."""
        cfg = vision or VisionConfig()
        p = ts.perception
        if (p.state != GameState.PLAYING or p.is_transition or p.is_rush
                or ts.eff_feet_y is None or not p.player.detected
                or ts.grounded != (phase == "approach")
                or (phase == "approach" and not p.has_ground_under_player)):
            return None
        gap = _approaching_gap(p, cfg.ref_player_x)
        if gap is None or (phase == "approach" and not 0 <= gap.x1 - cfg.ref_player_x <= 220):
            return None
        return _query(
            p, gap, cfg, phase, ts.vx_px_s, ts.eff_feet_y, ts.vy_px_s, since_release_s,
            min((ch.dist_px for ch in ts.valid_chandeliers if ch.dist_px >= 0), default=None),
        )


@dataclass(frozen=True)
class RouteAction:
    kind: Literal["jump", "jump_release", "hook", "release"]
    at_s: float
    feet_y: float
    vy_px_s: float
    lamp_px: float | None
    unique_visible_target: bool = False


@dataclass(frozen=True)
class RouteCheckpoint:
    at_s: float
    query: RouteQuery


@dataclass(frozen=True)
class RouteEvidence:
    clips: tuple[str, ...]
    bank_seen: bool
    bank_crossed: bool
    landed_at_s: float | None
    confirmed_at_s: float
    lift_at_s: tuple[float, ...]
    min_hp: float | None
    obstacle_kinds: tuple[str, ...]
    end: str
    reconstructed: bool = False


@dataclass(frozen=True)
class ObservedRoute:
    run_id: str
    route_id: str
    outcome: Outcome
    checkpoints: tuple[RouteCheckpoint, ...]
    actions: tuple[RouteAction, ...]
    evidence: RouteEvidence


@dataclass(frozen=True)
class RouteCandidate:
    run_id: str
    route_id: str
    distance: float
    actions: tuple[RouteAction, ...]
    landing_in_s: float
    relay: bool
    reconstructed: bool = False
    checkpoint_speed_px_s: float | None = None


@dataclass(frozen=True)
class RouteMatches:
    status: Literal["advisory", "uncertain", "fallback"]
    reason: str
    success_support: int = 0
    failure_support: int = 0
    candidates: tuple[RouteCandidate, ...] = ()


def _group(run_id: str) -> str:
    match = _RUN_GROUP.fullmatch(run_id)
    return match[1] if match else ""


def _valid_stamp(stamp: str) -> bool:
    try:
        return datetime.strptime(stamp, "%Y%m%d-%H%M%S").strftime("%Y%m%d-%H%M%S") == stamp
    except ValueError:
        return False


def _approaching_gap(p: FramePerception, ref: int) -> CliffSegment | None:
    return next((gap for gap in p.cliffs if gap.x2 > ref and gap.x2 - gap.x1 >= 75), None)


def _query(
    p: FramePerception, gap: CliffSegment, cfg: VisionConfig, phase: Phase,
    speed: float, feet: float, vy: float, since_release: float | None, lamp_px: float | None,
) -> RouteQuery:
    ref = cfg.ref_player_x
    lamps = sorted(
        ch.anchor_x for ch in p.chandeliers
        if ref <= ch.anchor_x and gap.x1 <= ch.anchor_x < gap.x2 and ch.bbox.w >= 105
    )
    spacing = lamps[1] - lamps[0] if len(lamps) >= 2 else None
    # Coins fall into coarse bins so small detector or frame-time offsets still overlap.
    coins = {
        (coin.kind, int((coin.bbox.cx - ref) // 60), int(coin.bbox.cy // 55))
        for coin in p.collectibles
        if coin.kind in {"gold_coin", "silver_coin"} and ref <= coin.bbox.cx <= ref + 420
    }
    obstacles = {
        (o.kind, int(o.dist_px // 80)) for o in p.obstacles if 0 <= o.dist_px <= 420
    }
    return RouteQuery(
        phase, speed, feet, vy, max(0, gap.x1 - ref), lamp_px, spacing,
        gap.x2 - ref if gap.x2 < cfg.playfield_x2 - 8 else None,
        tuple(sorted(coins)), tuple(sorted(obstacles)), since_release,
    )


def _valid_query(q: RouteQuery) -> bool:
    present = (q.speed_px_s, q.feet_y, q.vy_px_s, q.entry_px)
    optional = (q.lamp_px, q.lamp_spacing_px, q.bank_px, q.since_release_s)
    return (
        q.phase in ("approach", "first_hook", "relay")
        and all(math.isfinite(x) for x in present)
        and all(x is None or (math.isfinite(x) and x >= 0) for x in optional)
        and 160 <= q.speed_px_s <= 1550 and 180 <= q.feet_y <= 620
        and abs(q.vy_px_s) <= 2500 and 0 <= q.entry_px <= 260
        and (q.phase != "relay" or q.since_release_s is not None)
        and len(q.coins) <= 128 and len(q.obstacles) <= 24
    )


def _distance(query: RouteQuery, other: RouteQuery) -> float | None:
    if (query.phase != other.phase or bool(query.obstacles) != bool(other.obstacles)
            or (query.lamp_px is None) != (other.lamp_px is None)):
        return None
    components = [(query.speed_px_s, other.speed_px_s, 115),
                  (query.feet_y, other.feet_y, 65), (query.vy_px_s, other.vy_px_s, 500),
                  (query.entry_px, other.entry_px, 90)]
    components.extend((a, b, scale) for a, b, scale in (
        (query.lamp_px, other.lamp_px, 85), (query.lamp_spacing_px, other.lamp_spacing_px, 100),
        (query.bank_px, other.bank_px, 100), (query.since_release_s, other.since_release_s, 0.16),
    ) if a is not None and b is not None)
    terms = [abs(a - b) / scale for a, b, scale in components]
    coins, historical_coins = set(query.coins), set(other.coins)
    coin_difference = len(coins ^ historical_coins) / max(1, len(coins | historical_coins))
    if max(terms) > 1 or coin_difference > 0.78:
        return None
    return (sum(terms) + coin_difference + 0.5 * (query.obstacles != other.obstacles)
            + 0.25 * ((query.bank_px is None) != (other.bank_px is None))) / (len(terms) + 1)


def _finite_value(value: object, low: float, high: float) -> bool:
    return type(value) in (int, float) and (number := _number(value)) is not None and low <= number <= high


def _valid_actions(actions: tuple[RouteAction, ...]) -> bool:
    return len(actions) <= _MAX_ACTIONS and all(
        a.kind in _ACTION_KINDS and _finite_value(a.at_s, 0, _MAX_SCENE_S)
        and (i == 0 or actions[i - 1].at_s < a.at_s)
        and _finite_value(a.feet_y, 0, 720) and _finite_value(a.vy_px_s, -5000, 5000)
        and (a.lamp_px is None or _finite_value(a.lamp_px, 0, 1000))
        and type(a.unique_visible_target) is bool
        and (not a.unique_visible_target or (a.kind == "hook" and a.lamp_px is not None))
        for i, a in enumerate(actions)
    )


def _before_landing(action: RouteAction, landing: float) -> bool:
    return action.at_s < landing or (action.at_s == landing and action.kind == "release")


def _eligible_checkpoints(route: ObservedRoute) -> tuple[RouteCheckpoint, ...]:
    evidence = route.evidence
    landing = evidence.landed_at_s
    if not _valid_actions(route.actions):
        return ()
    if route.outcome == "fell":
        return route.checkpoints
    if route.outcome != "landed" or not evidence.bank_crossed or landing is None:
        return ()
    verified = set(evidence.lift_at_s)
    points = []
    for point in route.checkpoints:
        if point.at_s >= landing:
            continue
        suffix = [a for a in route.actions if point.at_s <= a.at_s and _before_landing(a, landing)]
        if not suffix:
            continue
        if point.query.phase == "approach":
            if suffix[0].kind != "jump":
                continue
        elif suffix[0].kind != "hook" or suffix[0].at_s != point.at_s:
            continue
        if len(suffix) % 2 == 0 and all(
            _ACTION_PAIRS.get(press.kind) == release.kind
            and (press.kind != "hook" or press.at_s in verified)
            for press, release in zip(suffix[::2], suffix[1::2], strict=True)
        ):
            points.append(point)
    return tuple(points)


class SuccessRouteIndex:
    """A bounded, pure lookup. Support counts are independent recording seconds."""

    def __init__(self, routes: tuple[ObservedRoute, ...]) -> None:
        self._by_phase: dict[str, list[tuple[str, ObservedRoute, RouteCheckpoint]]] = {
            "approach": [], "first_hook": [], "relay": [],
        }
        seen = set()
        for route in routes:
            key = route.run_id, route.route_id
            group = _group(route.run_id)
            points = _eligible_checkpoints(route)
            if key in seen or not _valid_stamp(group) or not points:
                continue
            seen.add(key)
            if len(seen) > _MAX_ROUTES:
                raise ValueError("too many routes in index")
            for point in points:
                if _valid_query(point.query):
                    self._by_phase[point.query.phase].append((group, route, point))

    def query(self, query: RouteQuery, *, before_group: str, limit: int = _MAX_NEIGHBORS) -> RouteMatches:
        """Lookup only runs strictly before YYYYMMDD-HHMMSS in the recording clock."""
        if not _valid_stamp(before_group) or not 1 <= limit <= _MAX_NEIGHBORS:
            raise ValueError("expected a valid cutoff and a candidate limit between 1 and 3")
        if not _valid_query(query):
            return RouteMatches("fallback", "insufficient_current_observations")
        # A second can vote once per outcome even if several overlapping checkpoints match.
        matches: dict[tuple[str, Outcome], tuple[float, ObservedRoute, RouteCheckpoint]] = {}
        for group, route, point in self._by_phase[query.phase]:
            if group >= before_group or (distance := _distance(query, point.query)) is None:
                continue
            key = group, route.outcome
            if key not in matches or distance < matches[key][0]:
                matches[key] = distance, route, point
        successes = sorted(
            (match for (_, outcome), match in matches.items() if outcome == "landed"),
            key=lambda match: (match[0], match[1].run_id, match[1].route_id),
        )
        failures = sum(outcome == "fell" for _, outcome in matches)
        if not successes:
            reason = "only_failure_neighbors" if failures else "no_similar_history"
            return RouteMatches("fallback", reason, failure_support=failures)
        candidates = []
        for distance, route, point in successes[:limit]:
            landing = route.evidence.landed_at_s
            assert landing is not None
            candidates.append(RouteCandidate(
                route.run_id, route.route_id, round(distance, 3), tuple(
                    replace(a, at_s=round(a.at_s - point.at_s, 4))
                    for a in route.actions if point.at_s <= a.at_s and _before_landing(a, landing)
                ), round(landing - point.at_s, 4),
                point.query.phase == "relay" or sum(a.kind == "hook" and a.at_s < landing for a in route.actions) >= 2,
                route.evidence.reconstructed, point.query.speed_px_s,
            ))
        if failures:
            status, reason = "uncertain", "nearby_failure"
        elif len(successes) == 1:
            status, reason = "uncertain", "single_success_group"
        else:
            status, reason = "advisory", "multiple_success_groups"
        return RouteMatches(status, reason, len(successes), failures, tuple(candidates))


@dataclass(frozen=True)
class _Observation:
    t: float
    p: FramePerception
    row: dict[str, str]
    clips: frozenset[str]
    replayed: TrackedState | None = None

    @property
    def playing(self) -> bool:
        return (self.p.state == GameState.PLAYING and self.row.get("game_state") == "playing"
                and not self.p.is_rush and not self.p.is_transition
                and self.row.get("is_rush") != "1" and self.row.get("is_transition") != "1")

    @property
    def y(self) -> float | None:
        return self.p.player.feet_y if self.p.player.detected else None

    @property
    def down(self) -> str | None:
        return self.row.get("space_down")

    @property
    def vy(self) -> float | None:
        if "vy" not in self.row and self.replayed is not None:
            return self.replayed.vy_px_s
        return _number(self.row.get("vy"))

    @property
    def lamp(self) -> float | None:
        if "next_ch_dist" not in self.row and self.replayed is not None:
            return min((ch.dist_px for ch in self.replayed.valid_chandeliers if ch.dist_px >= 0), default=None)
        return _number(self.row.get("next_ch_dist"))

    @property
    def floor(self) -> bool:
        return self.p.has_ground_under_player and self.row.get("has_ground") == "1"


def _input_edge(frame: _Observation, prev: _Observation | None) -> Literal["press", "release"] | None:
    if prev is not None:
        if prev.down == "0" and frame.down == "1":
            return "press"
        if prev.down == "1" and frame.down == "0":
            return "release"
    return None


@dataclass
class _FlightInput:
    """Keep launch and release evidence across terrain boundaries, within a continuous flight."""

    launch_observed: bool = False
    last_release_t: float | None = None

    def observe(self, frame: _Observation, jump: bool, release: bool) -> None:
        if jump or (frame.floor and frame.row.get("grounded") == "1"):
            self.launch_observed = True
            self.last_release_t = None
        elif release:
            self.last_release_t = frame.t

    def hook_phase(self, now: float) -> tuple[Phase | None, float | None]:
        if self.last_release_t is not None:
            return "relay", now - self.last_release_t
        return ("first_hook" if self.launch_observed else None), None


class _Shore:
    """Consecutive terrain and contact observations shared by both offline readers."""

    def __init__(self) -> None:
        self.bank: deque[tuple[float, int]] = deque(maxlen=5)
        self.bank_seen = False
        self.bank_crossed = False
        self.lost_bank = False
        self.next_edge: tuple[float, float] | None = None
        self.on_gap = False
        self.landed: float | None = None
        self.contact_frames = 0

    def observe(
        self, t: float, p: FramePerception, y: float | None, floor: bool, grounded: bool, cfg: VisionConfig,
        speed: float | None = None,
    ) -> None:
        if self.lost_bank:
            return
        ref = cfg.ref_player_x
        crossing_gap = next((g for g in p.cliffs if g.x1 < ref - 12 and g.x2 - g.x1 >= 30), None)
        if not floor and any(g.x1 < ref < g.x2 for g in p.cliffs):
            self.on_gap = True
        if self.bank_crossed or (self.on_gap and (crossing_gap is not None or self.next_edge is not None)):
            # Watch the next gap before crossing the current bank. Both gaps may pass in one sample gap.
            ahead = min(
                (g.x1 - ref for g in p.cliffs if g.x1 > ref + 3
                 and (self.bank_crossed or crossing_gap is None or g.x1 > crossing_gap.x2)),
                default=None,
            )
            if not self._follow_next_edge(t, ahead, speed):
                self._lose_bank()
                return
        if self.on_gap and not self.bank_crossed and crossing_gap is not None and (
            crossing_gap.x2 < cfg.playfield_x2 - 8
        ):
            edge = crossing_gap.x2
            if self.bank:
                previous_t, x = self.bank[-1]
                dt = t - previous_t
                travel_limit = 1550 * dt + 16
                min_travel = max(-3.0, (speed or 0) * 0.55 * dt - 14)
                if dt > _MAX_FRAME_GAP_S or not min_travel <= x - edge <= travel_limit:
                    if self.bank_seen and x - ref <= travel_limit:
                        self._lose_bank()
                        return
                    self.bank.clear()
            self.bank.append((t, edge))
            if len(self.bank) >= 3 and self.bank[0][1] - edge >= 20:
                self.bank_seen = True
                if edge <= ref + 2 and floor and self.bank[0][1] > ref + 5:
                    self.bank_crossed = True
        if not self.bank_crossed:
            return
        if not floor or any(g.x1 <= ref + 3 and g.x2 > ref + 5 for g in p.cliffs):
            self._lose_bank()
            return
        contact = (
            y is not None and grounded and cfg.floor_surface_y - 24 <= y <= cfg.floor_surface_y + 12
        )
        if contact:
            self.contact_frames += 1
            if self.landed is None:
                self.landed = t
        if y is not None and y < cfg.floor_surface_y - 65:
            self.landed = None
            self.contact_frames = 0

    def _lose_bank(self) -> None:
        self.lost_bank = True
        self.landed = None
        self.contact_frames = 0

    def _follow_next_edge(self, t: float, ahead: float | None, speed: float | None) -> bool:
        if self.next_edge is None:
            if ahead is not None:
                self.next_edge = t, ahead
            return True
        previous_t, previous_edge = self.next_edge
        # A short gap can pass the player entirely between two floor-positive frames.
        dt = t - previous_t
        max_travel = 1550 * dt + 12
        min_travel = max(-8.0, (speed or 0) * 0.55 * dt - 12)
        if ahead is not None and min_travel <= previous_edge - ahead <= max_travel:
            self.next_edge = t, ahead
            return True
        earliest_edge = previous_edge - max_travel
        if earliest_edge <= 0:
            return False
        # Keep the last measurement so later observations can match across a short dropout.
        return True

    def confirmed(self, t: float) -> bool:
        return (self.landed is not None and self.contact_frames >= 2
                and t - self.landed >= _MIN_LAND_FOLLOW_S)


class _Scene:
    def __init__(self, start: float) -> None:
        self.start = start
        self.clips: set[str] = set()
        self.obstacles: set[str] = set()
        self.actions: list[RouteAction] = []
        self.checkpoints: list[RouteCheckpoint] = []
        self.shore = _Shore()
        self.hook_motion: deque[float] = deque(maxlen=3)
        self.hook_lowest: float | None = None
        self.active_hook: float | None = None
        self.lift_at_s: list[float] = []
        self.min_hp: float | None = None
        self.reconstructed = False

    def observe_motion(self, frame: _Observation) -> None:
        if self.active_hook is None:
            return
        if frame.y is None:
            self.hook_motion.clear()
            return
        self.hook_motion.append(frame.y)
        # Exclude ascent already underway when the claw was fired.
        if len(self.hook_motion) < 3 or frame.t - self.start - self.active_hook < 0.115:
            return
        current = median(self.hook_motion)
        self.hook_lowest = max(current, self.hook_lowest or current)
        if (self.hook_lowest - current >= 65 and self.hook_motion[0] - self.hook_motion[-1] >= 12
                and not frame.floor):
            self.lift_at_s.append(self.active_hook)
            self.active_hook = None

    def observe_shore(self, frame: _Observation, cfg: VisionConfig) -> None:
        self.shore.observe(frame.t, frame.p, frame.y, frame.floor, frame.row.get("grounded") == "1", cfg,
                           _number(frame.row.get("vx")))

    def observe(
        self, frame: _Observation, gap: CliffSegment | None, cfg: VisionConfig, flight: _FlightInput,
        edge: Literal["press", "release"] | None, jump: bool, just_released: bool,
    ) -> None:
        self.clips.update(frame.clips)
        self.reconstructed |= frame.replayed is not None
        self.obstacles.update(o.kind for o in frame.p.obstacles)
        hp = _number(frame.row.get("hp_ratio"))
        if hp is not None:
            self.min_hp = hp if self.min_hp is None else min(self.min_hp, hp)
        self.observe_motion(frame)
        t = frame.t - self.start
        speed = _number(frame.row.get("vx"))
        feet = _number(frame.row.get("eff_y"))
        vy, lamp = frame.vy, frame.lamp
        reason = frame.row.get("reason")
        hook = edge == "press" and reason == "grapple_chandelier"
        phase: Phase | None = None
        since_release_s = None
        if (not self.checkpoints and gap is not None and 0 <= gap.x1 - cfg.ref_player_x <= 220
                and frame.floor and frame.row.get("grounded") == "1"):
            phase = "approach"
        elif hook and frame.row.get("grounded") == "0":
            phase, since_release_s = flight.hook_phase(frame.t)
        if (phase is not None and gap is not None and frame.y is not None
                and speed is not None and feet is not None and vy is not None):
            query = _query(frame.p, gap, cfg, phase, speed, feet, vy, since_release_s, lamp)
            if _valid_query(query):
                self.checkpoints.append(RouteCheckpoint(round(t, 4), query))
        if feet is not None and vy is not None:
            kind = ("hook" if hook else "release" if just_released else
                    "jump" if jump else "jump_release" if edge == "release" and reason == "tap_release" else None)
            if kind is not None:
                targets = [ch for ch in frame.p.chandeliers if ch.bbox.x2 > cfg.ref_player_x] if hook else []
                unique_visible_target = (
                    gap is not None and lamp is not None and len(targets) == 1
                    and gap.x1 <= targets[0].anchor_x < gap.x2 and targets[0].bbox.w >= 105
                    and targets[0].bbox.x2 < cfg.playfield_x2 - 8
                    and abs(targets[0].dist_px - lamp) <= 1.0
                )
                self.actions.append(RouteAction(kind, round(t, 4), feet, vy, lamp, unique_visible_target))
        if hook:
            self.active_hook = round(t, 4) if lamp is not None and feet is not None and vy is not None else None
            self.hook_motion.clear()
            self.hook_lowest = None
        if just_released:
            self.active_hook = None

    def result(self, run_id: str, index: int, outcome: Outcome, end: str, t: float) -> ObservedRoute:
        return ObservedRoute(
            run_id, f"cliff-{index:03}", outcome, tuple(self.checkpoints), tuple(self.actions),
            RouteEvidence(
                tuple(sorted(self.clips)), self.shore.bank_seen, self.shore.bank_crossed,
                round(self.shore.landed - self.start, 4) if self.shore.landed is not None else None,
                round(t - self.start, 4), tuple(self.lift_at_s), self.min_hp, tuple(sorted(self.obstacles)), end,
                self.reconstructed,
            ),
        )


def _extract_timeline(
    frames: Iterable[_Observation], run_id: str, cfg: VisionConfig, terminal_cause: str, start_index: int = 0,
) -> list[ObservedRoute]:
    results = []
    scene = None
    prev = None
    flight = _FlightInput()
    recent_fall: deque[_Observation] = deque(maxlen=6)

    for frame in frames:
        gap = _approaching_gap(frame.p, cfg.ref_player_x)
        missing = prev is not None and not 0 < frame.t - prev.t <= _MAX_FRAME_GAP_S
        if scene is not None and (missing or not frame.playing or frame.t - scene.start > _MAX_SCENE_S):
            fell = (
                not missing and not frame.playing and "tail" in frame.clips and scene.shore.on_gap
                and not scene.shore.bank_crossed and frame.row.get("game_state") in _TERMINAL_STATES
                and terminal_cause in _FALL_REASONS
                and recent_fall and prev is not None and prev.t - recent_fall[-1].t <= 0.09
                and any(f.y is not None and f.y >= cfg.floor_surface_y + 22 and prev.t - f.t <= 0.18
                        for f in recent_fall)
            )
            end = "terminal_fall" if fell else "frame_gap" if missing else "interrupted"
            results.append(scene.result(run_id, start_index + len(results), "fell" if fell else "incomplete",
                                        end, prev.t))
            scene = None
            recent_fall.clear()
        if missing or not frame.playing:
            flight = _FlightInput()
        if not frame.playing:
            prev = None
            continue
        edge = _input_edge(frame, prev if not missing else None)
        reason = frame.row.get("reason")
        jump = edge == "press" and (reason in _JUMP_REASONS or frame.row.get("bot_state") == "JUMP_TAP")
        just_released = edge == "release" and reason == "grapple_release"
        flight.observe(frame, jump, just_released)
        if scene is not None:
            scene.observe_shore(frame, cfg)
            if scene.shore.lost_bank:
                assert prev is not None
                results.append(scene.result(run_id, start_index + len(results), "incomplete",
                                            "bank_contact_lost", prev.t))
                scene = None
                recent_fall.clear()
        if scene is None and gap is not None and gap.x1 <= cfg.ref_player_x + 300:
            scene = _Scene(frame.t)
            scene.observe_shore(frame, cfg)
        if scene is not None:
            scene.observe(frame, gap, cfg, flight, edge, jump, just_released)
            if not frame.floor and any(g.x1 < cfg.ref_player_x < g.x2 for g in frame.p.cliffs):
                if frame.y is not None and (frame.vy or 0) > 100:
                    recent_fall.append(frame)
            else:
                recent_fall.clear()
            landed = scene.shore.confirmed(frame.t)
            if landed or len(scene.actions) >= _MAX_ACTIONS:
                outcome = "landed" if landed else "incomplete"
                end = "sustained_landing" if landed else "action_limit"
                results.append(scene.result(run_id, start_index + len(results), outcome, end, frame.t))
                scene = None
                recent_fall.clear()
            elif not scene.shore.on_gap:
                # Reject approach glimpses that disappear before a crossing starts.
                if gap is None and frame.floor:
                    scene = None
        prev = frame
    if scene is not None and prev is not None:
        results.append(scene.result(run_id, start_index + len(results), "incomplete", "clip_end", prev.t))
    return results


def _observations(
    timeline: list[tuple[_Capture, set[str]]], detector: VisionDetector, cfg: VisionConfig, counters: Counter,
) -> Iterator[_Observation]:
    tracker = PerceptionTracker(BotConfig(), cfg)
    prev_t = None
    for capture, clips in timeline:
        image = _read_bgr_image(capture.path)
        if image is None or capture.trace.get("alignment_conflict"):
            counters["unusable_frames"] += 1
            tracker.reset()
            prev_t = None
            continue
        t = capture.us / 1e6
        p = detector.analyze(image)
        legacy = "vy" not in capture.trace or "next_ch_dist" not in capture.trace
        if prev_t is not None and t - prev_t > _MAX_FRAME_GAP_S:
            tracker.reset()
        replayed = tracker.update(t, p) if legacy else None
        if not legacy and prev_t is not None:
            tracker.reset()
        prev_t = t if legacy else None
        counters["decoded_frames"] += 1
        counters["legacy_frames_replayed"] += legacy
        yield _Observation(t, p, capture.trace, frozenset(clips), replayed)


def _whole_runs(root: Path) -> tuple[int, dict[str, str]]:
    path = root / "runs.csv"
    if not path.is_file():
        return 0, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return len(rows), {
        Path((row.get("run_dir") or "").replace("\\", "/")).name: row.get("death_cause", "")
        for row in rows if row.get("run_dir")
    }


def extract_routes(
    recording_root: Path, run_dirs: list[Path], vision: VisionConfig | None = None,
) -> tuple[tuple[ObservedRoute, ...], dict]:
    """Read whole-run summaries and retained captures. All outputs are in memory."""
    cfg = vision or VisionConfig()
    detector = VisionDetector(cfg)
    present, whole = _whole_runs(recording_root)
    counters = Counter(whole_run_csv_rows=present)
    routes = []
    seen = set()
    for run in sorted({p.resolve(strict=True) for p in run_dirs}):
        if not _valid_stamp(_group(run.name)) or run.name in seen:
            counters["unrecognized_or_duplicate_run"] += 1
            continue
        seen.add(run.name)
        counters["runs"] += 1
        counters["runs_linked_to_csv"] += run.name in whole
        meta_path = run / "meta.json"
        terminal = ""
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                if not isinstance(meta, dict) or not isinstance(meta.get("death_cause", ""), str):
                    raise ValueError("invalid run metadata")
                terminal = meta.get("death_cause", "")
            except (OSError, ValueError):
                counters["invalid_run_metadata"] += 1
        if whole.get(run.name, terminal) != terminal:
            terminal = ""
            counters["terminal_summary_disagreement"] += 1
        clips = {
            name: frames for name, path in (
                [("tail", run)] + [(p.name, p) for p in sorted((run / "events").glob("[0-9]*")) if p.is_dir()]
            ) if (frames := _read_clip(path, counters))
        }
        counters["clips"] += len(clips)
        extracted = []
        for timeline in _timelines(clips, counters):
            extracted.extend(_extract_timeline(_observations(timeline, detector, cfg, counters),
                                               run.name, cfg, terminal, len(extracted)))
        routes.extend(extracted)
    counters.update(route.outcome for route in routes)
    counters["landed_with_index_evidence"] = sum(r.outcome == "landed" and bool(_eligible_checkpoints(r)) for r in routes)
    counters["incomplete_with_lift"] = sum(r.outcome == "incomplete" and bool(r.evidence.lift_at_s) for r in routes)
    return tuple(routes), dict(sorted(counters.items()))


def walk_forward(routes: tuple[ObservedRoute, ...], holdout_from: str) -> dict:
    """Evaluate on whole encounter groups at and after the fixed test cutoff."""
    if not _valid_stamp(holdout_from):
        raise ValueError("expected YYYYMMDD-HHMMSS")
    train = tuple(route for route in routes if _group(route.run_id) < holdout_from)
    test = tuple(route for route in routes if _group(route.run_id) >= holdout_from)
    index = SuccessRouteIndex(train)
    rows = []
    metrics = Counter()
    for route in test:
        metrics[f"encounters_{route.outcome}"] += 1
        if route.outcome == "incomplete":
            continue
        for point in route.checkpoints:
            result = index.query(point.query, before_group=holdout_from)
            metrics[f"{point.query.phase}_{route.outcome}_{result.status}"] += 1
            rows.append({"run_id": route.run_id, "route_id": route.route_id, "phase": point.query.phase,
                         "outcome": route.outcome, "match": asdict(result)})
    return {
        "holdout_from": holdout_from, "train_groups": len({_group(r.run_id) for r in train}),
        "train_landed": sum(r.outcome == "landed" and bool(_eligible_checkpoints(r)) for r in train),
        "train_fell": sum(r.outcome == "fell" for r in train),
        "test_groups": len({_group(r.run_id) for r in test}), "metrics": dict(sorted(metrics.items())),
        "queries": rows,
    }


def _valid_library_evidence(outcome: str, evidence: RouteEvidence) -> bool:
    end = evidence.confirmed_at_s
    landed = evidence.landed_at_s
    return (
        outcome in ("landed", "fell") and _finite_value(end, 0, _MAX_SCENE_S)
        and (landed is None or _finite_value(landed, 0, end))
        and (outcome != "landed" or (evidence.bank_crossed is True and landed is not None))
        and len(evidence.lift_at_s) <= _MAX_ACTIONS
        and all(_finite_value(t, 0, end) for t in evidence.lift_at_s)
    )


def load_index(path: Path) -> SuccessRouteIndex:
    """Load the bounded JSON library produced by this module."""
    with path.open("rb") as f:
        data = f.read(_MAX_LIBRARY_BYTES + 1)
    if len(data) > _MAX_LIBRARY_BYTES:
        raise ValueError("route library is too large")
    try:
        doc = json.loads(data)
        rows = doc["routes"]
        if doc["schema_version"] != _SCHEMA_VERSION or not isinstance(rows, list) or len(rows) > _MAX_ROUTES:
            raise ValueError("unsupported route library schema or size")
        routes = []
        for row in rows:
            if len(row["checkpoints"]) > _MAX_ACTIONS or len(row["actions"]) > _MAX_ACTIONS:
                raise ValueError("too many route checkpoints or actions")
            points = []
            for point in row["checkpoints"]:
                query = dict(point["query"])
                for key in ("coins", "obstacles"):
                    query[key] = tuple(tuple(cell) for cell in query[key])
                at_s = point["at_s"]
                feature = RouteQuery(**query)
                if (not _finite_value(at_s, 0, _MAX_SCENE_S)
                        or (points and points[-1].at_s >= at_s) or not _valid_query(feature)):
                    raise ValueError("invalid route checkpoint")
                points.append(RouteCheckpoint(at_s, feature))
            actions = tuple(RouteAction(**a) for a in row["actions"])
            evidence = RouteEvidence(**row["evidence"])
            if not _valid_actions(actions) or not _valid_library_evidence(row["outcome"], evidence):
                raise ValueError("invalid recorded route actions or evidence")
            routes.append(ObservedRoute(
                row["run_id"], row["route_id"], row["outcome"], tuple(points), actions, evidence,
            ))
        return SuccessRouteIndex(tuple(routes))
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("malformed route library") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings-dir", type=Path, default=Path("recordings"))
    parser.add_argument("--holdout-from", help="strict YYYYMMDD-HHMMSS temporal split")
    parser.add_argument("--through", help="include recording groups through YYYYMMDD-HHMMSS")
    parser.add_argument("--library", type=Path, help="write the indexable historical routes to a new JSON file")
    parser.add_argument("runs", type=Path, nargs="*", help="specific run directories")
    args = parser.parse_args()
    for stamp in (args.holdout_from, args.through):
        if stamp is not None and not _valid_stamp(stamp):
            parser.error("timestamps must be YYYYMMDD-HHMMSS")
    if args.runs and args.through:
        parser.error("--through applies only when discovering run directories")
    output = args.library.resolve() if args.library else None
    input_dirs = [args.recordings_dir.resolve(), *(run.resolve() for run in args.runs)]
    if output is not None and any(output.is_relative_to(directory) for directory in input_dirs):
        parser.error("the library must be outside the recordings root and input run directories")
    runs = args.runs or discover_run_dirs(args.recordings_dir / "runs", through=args.through)
    routes, coverage = extract_routes(args.recordings_dir, runs)
    if output is not None:
        library = {"schema_version": _SCHEMA_VERSION, "routes": [
            asdict(route) for route in routes if _eligible_checkpoints(route)
            and (args.holdout_from is None or _group(route.run_id) < args.holdout_from)
        ]}
        if len(library["routes"]) > _MAX_ROUTES:
            parser.error("too many routes for one library")
        encoded = json.dumps(library, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > _MAX_LIBRARY_BYTES:
            parser.error("route library is too large")
        try:
            with output.open("x", encoding="utf-8") as handle:
                handle.write(encoded + "\n")
        except OSError as exc:
            parser.error(str(exc))
    report = {"schema_version": _SCHEMA_VERSION, "coverage": coverage, "routes": [asdict(r) for r in routes]}
    if args.holdout_from:
        report["holdout"] = walk_forward(routes, args.holdout_from)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
