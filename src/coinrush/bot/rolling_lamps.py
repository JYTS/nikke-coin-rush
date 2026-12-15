"""Causal historical hints for the existing rolling cliff planner."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from coinrush.bot.cliff_actions import CliffAction, CliffActionHint, CliffActionPhase
from coinrush.bot.config import LampPlanningMode, LampStrategy
from coinrush.bot.success_routes import (
    RouteMatches,
    RouteQuery,
    SuccessRouteIndex,
    _approaching_gap,
    _valid_stamp,
    load_index,
)
from coinrush.vision.types import Chandelier, CliffSegment, GameState

if TYPE_CHECKING:
    from coinrush.bot.lamp_layout import LampSample
    from coinrush.bot.policy import ActionDecision, BotPolicy
    from coinrush.bot.tracker import TrackedState
    from coinrush.vision.config import VisionConfig


DEFAULT_ROUTE_INDEX = Path(__file__).resolve().parents[3] / "build" / "success-routes.json"
_QUERY_INTERVAL_S = 0.080
_MIN_QUERY_SPACING_S = 0.040
_FRAME_GAP_S = 0.120
_APPROACH_TTL_S = 0.36
_AIR_TTL_S = 0.12
_TAKEOFF_GRACE_S = 0.18
_HORIZON_S = 0.8
_TARGET_TOLERANCE_PX = 30.0
_MAX_SPREAD_S = 0.120
_WINDOW_PAD_S = 0.030


def load_rolling_history(vision: VisionConfig, path: Path | None = None) -> HistoricalHooks:
    """Load the numeric index once. Call only for the selected rolling strategy."""
    return HistoricalHooks(vision, load_index(path if path is not None else DEFAULT_ROUTE_INDEX))


def configure_lamp_policy(
    policy: BotPolicy, vision: VisionConfig, library: tuple[LampSample, ...] | None, *,
    mode: LampPlanningMode, strategy: LampStrategy, history: HistoricalHooks | None = None,
) -> bool:
    if mode == "off":
        return False
    enable = getattr(policy, "enable_lamp_planning", None)
    if not callable(enable):
        return False
    if strategy == "rolling":
        enable(vision, library, active=mode == "active", strategy=strategy, action_lookup=history)
    else:
        # Keep the existing initializer contract for injected route policies.
        enable(vision, library, active=mode == "active")
    return True


@dataclass(frozen=True)
class _Recommendation:
    phase: CliffActionPhase
    t: float
    scroll: float
    target_px: float
    anchor_y: float
    historical_shot_px: tuple[float, ...]


@dataclass(frozen=True)
class _CurrentHookHint(CliffActionHint):
    # The rolling planner caches the lookup's return value across frames.
    # Validate against the current frame each time it compares a candidate.
    current: Callable[[], CliffActionHint | None] = field(compare=False, repr=False)
    space_is_up: Callable[[], bool] = field(compare=False, repr=False)

    def matches(self, action: CliffAction) -> bool:
        hint = self.current()
        return hint is not None and hint.matches(action)

    def prefers_delay(self, lamp: Chandelier, delay: float) -> bool:
        hint = self.current()
        return hint is not None and self.space_is_up() and hint.prefers_delay(lamp, delay)


class HistoricalHooks:
    """Observe current frames before policy selection, and actual edges after dispatch."""

    def __init__(self, vision: VisionConfig, index: SuccessRouteIndex) -> None:
        self._vision = vision
        self._index = index
        self.queries: Counter[CliffActionPhase] = Counter()
        self.trusted: Counter[CliffActionPhase] = Counter()
        self.start_run(None)

    def start_run(self, before_group: str | None) -> None:
        self._cutoff = before_group if isinstance(before_group, str) and _valid_stamp(before_group) else None
        self._last_query_t = -math.inf
        self.interrupt()

    def new_session(self) -> HistoricalHooks:
        return HistoricalHooks(self._vision, self._index)

    def interrupt(self) -> None:
        self._last_t: float | None = None
        self._gap: CliffSegment | None = None
        self._scroll = 0.0
        self._speed = 0.0
        self._approach: _Recommendation | None = None
        self._air: _Recommendation | None = None
        self._query_at: dict[CliffActionPhase, float] = {}
        self._phase: CliffActionPhase | None = None
        self._current: CliffActionHint | None = None
        self._jump_at: float | None = None
        self._holding = False
        self._space_held = False
        self._released_at: float | None = None

    def note_dispatch(
        self, t: float, decision: ActionDecision, *, space_pressed: bool, space_released: bool,
    ) -> None:
        if self._cutoff is None:
            return
        if space_pressed or space_released:
            self._space_held = space_pressed
        if space_pressed and decision.state == "JUMP_TAP" and decision.reason.startswith("jump_"):
            self._jump_at = t
            self._released_at = None
        elif space_pressed and decision.reason == "grapple_chandelier":
            self._holding = True
            self._approach = self._air = self._current = None
        elif space_released and decision.reason == "grapple_release":
            self._holding = False
            self._released_at = t

    def observe(self, ts: TrackedState) -> None:
        self._current = None
        if self._cutoff is None:
            return
        p = ts.perception
        if (p.state != GameState.PLAYING or p.is_transition or p.is_rush
                or not p.player.detected or not math.isfinite(ts.t)
                or not math.isfinite(ts.vx_px_s) or not 160 <= ts.vx_px_s <= 1550):
            self.interrupt()
            return
        if self._last_t is not None:
            if ts.t <= self._last_t:
                self.start_run(None)
                return
            if ts.t - self._last_t > _FRAME_GAP_S:
                self.interrupt()

        gap = _approaching_gap(p, self._vision.ref_player_x)
        if gap is None:
            self.interrupt()
            return
        scroll = 0.0 if self._last_t is None else (ts.t - self._last_t) * (self._speed + ts.vx_px_s) / 2
        if self._gap is not None and not self._same_gap(self._gap, gap, scroll):
            self.interrupt()
            scroll = 0.0
        self._last_t, self._gap, self._speed = ts.t, gap, ts.vx_px_s
        self._scroll += scroll

        if ts.grounded and p.player.on_ground and p.has_ground_under_player:
            if self._phase not in (None, "approach"):
                self._approach = self._air = None
                self._query_at.clear()
            if self._jump_at is not None and ts.t - self._jump_at > _TAKEOFF_GRACE_S:
                self._jump_at = None
            self._holding = False
            self._released_at = None
            phase, since_release = "approach", None
        elif not (ts.grounded or p.player.on_ground or p.has_ground_under_player or self._holding):
            if self._released_at is not None:
                phase, since_release = "relay", ts.t - self._released_at
            elif self._jump_at is not None:
                phase, since_release = "first_hook", None
            else:
                return
        else:
            return
        self._phase = phase

        lamps = tuple(
            ch for ch in ts.valid_chandeliers
            if ch in p.chandeliers and ch.dist_px > 0 and gap.x1 <= ch.anchor_x < gap.x2
        )
        due = (
            ts.t - self._last_query_t >= _MIN_QUERY_SPACING_S
            and ts.t - self._query_at.get(phase, -math.inf) >= _QUERY_INTERVAL_S
        )
        if due and (phase == "approach" or lamps):
            query = RouteQuery.from_tracked(ts, phase, since_release_s=since_release, vision=self._vision)
            if query is not None:
                self._query_at[phase] = ts.t
                self._last_query_t = ts.t
                self.queries[phase] += 1
                try:
                    matches = self._index.query(query, before_group=self._cutoff)
                except (ValueError, TypeError, OverflowError):
                    self.start_run(None)
                    return
                proposal = self._agreement(ts, query, matches, lamps)
                if proposal is not None:
                    self.trusted[phase] += 1
                if phase == "approach":
                    self._approach = proposal
                else:
                    self._air = proposal
                    if proposal is None and (matches.success_support or matches.failure_support):
                        self._approach = None

        recommendation = self._approach if phase == "approach" else self._air
        if recommendation is None and phase == "first_hook":
            recommendation = self._approach
        if recommendation is not None:
            self._current = self._project(ts, recommendation, lamps)

    def confirmed(self, action: CliffAction) -> bool:
        """Measure agreement even when the physics planner has one candidate."""
        return self._current is not None and self._current.matches(action)

    def __call__(
        self, ts: TrackedState, phase: CliffActionPhase, since_release_s: float | None,
    ) -> CliffActionHint:
        # Match only during the corresponding fresh observation. In particular,
        # a relay forecast made while still holding has no post-release snapshot.
        def current() -> CliffActionHint | None:
            return self._current if self._phase == phase else None

        return _CurrentHookHint(0.0, 0.0, 0.0, 0, current, lambda: not self._space_held)

    def _same_gap(self, previous: CliffSegment, current: CliffSegment, scroll: float) -> bool:
        left = self._vision.playfield_x1
        right = self._vision.playfield_x2
        return (
            abs(max(left, previous.x1 - scroll) - current.x1) <= 32.0
            and (previous.x2 >= right - 8 or abs(previous.x2 - scroll - current.x2) <= 42.0)
        )

    def _agreement(
        self, ts: TrackedState, query: RouteQuery, matches: RouteMatches, lamps: tuple[Chandelier, ...],
    ) -> _Recommendation | None:
        if (matches.status != "advisory" or matches.failure_support or matches.success_support < 3
                or len(matches.candidates) != 3 or not lamps):
            return None
        projected, shot_distances = [], []
        for candidate in matches.candidates:
            shot = next((action for action in candidate.actions if action.kind == "hook"), None)
            speed = candidate.checkpoint_speed_px_s
            if (shot is None or not shot.unique_visible_target or shot.lamp_px is None or speed is None
                    or candidate.distance > 0.60 or not 0 <= shot.at_s <= _HORIZON_S):
                return None
            projected.append(shot.lamp_px + shot.at_s * speed)
            shot_distances.append(shot.lamp_px)
        targets = [lamp for lamp in lamps if all(
            abs(lamp.dist_px - distance) <= _TARGET_TOLERANCE_PX for distance in projected
        )]
        if len(targets) != 1 or (max(shot_distances) - min(shot_distances)) / ts.vx_px_s > _MAX_SPREAD_S:
            return None
        target = targets[0]
        recommendation = _Recommendation(
            query.phase, ts.t, self._scroll, target.dist_px, target.anchor_y, tuple(shot_distances),
        )
        return recommendation if self._project(ts, recommendation, lamps) is not None else None

    def _project(
        self, ts: TrackedState, hint: _Recommendation, lamps: tuple[Chandelier, ...],
    ) -> CliffActionHint | None:
        ttl = _APPROACH_TTL_S if hint.phase == "approach" else _AIR_TTL_S
        if not 0 <= ts.t - hint.t <= ttl:
            return None
        expected = hint.target_px - (self._scroll - hint.scroll)
        targets = [lamp for lamp in lamps if abs(lamp.dist_px - expected) <= _TARGET_TOLERANCE_PX
                   and abs(lamp.anchor_y - hint.anchor_y) <= 12.0]
        if len(targets) != 1:
            return None
        target = targets[0]
        target_px = target.dist_px
        times = [(target_px - shot_px) / ts.vx_px_s for shot_px in hint.historical_shot_px]
        if min(times) < -_WINDOW_PAD_S or max(times) > _HORIZON_S:
            return None
        center = median(times)
        return CliffActionHint(target_px, max(0.0, center - _WINDOW_PAD_S),
                               min(_HORIZON_S, center + _WINDOW_PAD_S), len(times),
                               shot_times_s=tuple(times), target_lamp=target)
