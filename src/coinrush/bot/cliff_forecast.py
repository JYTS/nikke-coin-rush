"""Causal scroll and chandelier forecasts from the current perception stream."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from statistics import median

from coinrush.bot.lamp_horizon import LampHorizon
from coinrush.bot.lamp_layout import (
    MAX_SCENE_MS, _GROUND_CONFIRM_S, _GROUND_MAX_GAP_S, _LAMP_WIDTH,
    _MAX_FRAME_GAP, _MIN_LAMP_SPACING, _has_lamp_shape,
)
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, GameState

_MIN_FRAME_S = 0.008
_MIN_FIT_S = 0.024
_MAX_FIT_S = 0.215
_MOTION_MEMORY_S = 0.25
_MIN_SPEED, _MAX_SPEED = 160.0, 1550.0
_POSITION_ERROR = 4.0
_TRACK_ERROR = 23.0
_MIN_LONG_GAP = 150
_MIN_BANK_WIDTH = 55


@dataclass(frozen=True)
class CliffForecast:
    speed_px_s: float = 0.0
    speed_trusted: bool = False
    speed_samples: int = 0
    edge_px: float | None = None
    bank_px: float | None = None
    first_px: float | None = None
    spacing_px: tuple[float, float] | None = None
    support: int = 0
    observed_lamps: int = 0
    visible: tuple[Chandelier, ...] = ()
    upcoming_px: tuple[float, ...] = ()
    open_cliff: bool = False
    upcoming_eta_s: tuple[tuple[float, float], ...] = ()
    evidence_source: str | None = None
    provisional_first_px: float | None = None
    provisional_support: int = 0


@dataclass(frozen=True)
class _Lamp:
    item: Chandelier
    x: float
    left_clipped: bool
    right_clipped: bool

    @property
    def full(self) -> bool:
        return not (self.left_clipped or self.right_clipped)


@dataclass(frozen=True)
class _Frame:
    t: float
    floors: tuple[tuple[int, int], ...]
    lamps: tuple[_Lamp, ...]
    coins: tuple[tuple[str, float, float], ...]

    def same_image(self, other: _Frame) -> bool:
        return (self.floors, self.lamps, self.coins) == (other.floors, other.lamps, other.coins)


@dataclass(frozen=True)
class _Fit:
    speed: float
    samples: int
    spread: float
    renew_prior: bool = True


@dataclass(frozen=True)
class _LampSpacing:
    interval: tuple[float, float]
    anchor: float
    count: int
    source: str
    support: int = 0


def _same_height(a: BBox, b: BBox) -> bool:
    return abs(a.y1 - b.y1) <= 10 and abs(a.y2 - b.y2) <= 10


def _landmark_shifts(before: _Frame, now: _Frame, low: float, high: float) -> list[tuple[float, str]]:
    shifts = [(a - b, "floor") for side, a in before.floors for other, b in now.floors if side == other]
    for earlier in before.lamps:
        a = earlier.item.bbox
        for later in now.lamps:
            b = later.item.bbox
            if not _same_height(a, b):
                continue
            sides = []
            if not (earlier.left_clipped or later.left_clipped):
                sides.append(a.x1 - b.x1)
            if not (earlier.right_clipped or later.right_clipped):
                sides.append(a.x2 - b.x2)
            if sides and max(sides) - min(sides) <= 8:
                shifts.append((median(sides), "lamp"))
    return [(shift, source) for shift, source in shifts if low <= shift <= high]


def _coin_shifts(before: _Frame, now: _Frame, low: float, high: float) -> dict[int, int]:
    votes = Counter(
        round(a - b)
        for kind, a, ay in before.coins
        for other, b, by in now.coins
        if kind == other and abs(ay - by) <= 4 and low <= a - b <= high
    )
    if not votes:
        return {}
    counts = {shift: sum(votes[shift + offset] for offset in range(-2, 3)) for shift in votes}
    best = max(counts.values())
    peaks = {}
    for shift, count in sorted(counts.items(), key=lambda entry: (-entry[1], entry[0])):
        # Larger shifts have less common image area and can lose several
        # votes at the clip boundary. Keep plausible aliases for the time fit.
        periodic = any(
            abs(abs(shift - other) - round(abs(shift - other) / 38.65) * 38.65) <= 3
            and abs(shift - other) >= 30 for other in peaks
        )
        cutoff = max(4, math.ceil(best * (0.53 if periodic else 0.78)))
        if count >= cutoff and all(abs(shift - other) > 4 for other in peaks):
            peaks[shift] = count
    return peaks


def _pair_shifts(before: _Frame, now: _Frame) -> list[tuple[float, frozenset[str]]]:
    dt = now.t - before.t
    low, high = max(3.0, _MIN_SPEED * dt - 2), _MAX_SPEED * dt + 2
    votes = _landmark_shifts(before, now, low, high)
    coins = _coin_shifts(before, now, low, high)
    votes.extend((shift, "coin") for shift in coins)
    grouped = []
    for shift in sorted({shift for shift, _ in votes}):
        nearby = [(other, source) for other, source in votes if abs(other - shift) <= _POSITION_ERROR]
        sources = frozenset(source for _, source in nearby)
        reference = "floor" if "floor" in sources else "lamp" if "lamp" in sources else "coin"
        center = median(other for other, source in nearby if source == reference)
        if len(coins) == 1 and "coin" in sources:
            sources |= {"coin_unique"}
        vote = (center, sources)
        if vote not in grouped:
            grouped.append(vote)
    return grouped


def _fit_motion(frames: deque[_Frame], now: _Frame, prior: float | None) -> tuple[_Fit | None, bool]:
    # A shift by one ~38.6 px coin column gives a different false speed
    # against each time baseline.
    baselines = []
    for before in reversed(frames):
        dt = now.t - before.t
        if _MIN_FIT_S <= dt <= _MAX_FIT_S:
            shifts = _pair_shifts(before, now)
            if shifts:
                baselines.append((dt, shifts))
    if len(baselines) < 2 or baselines[0][0] > _GROUND_MAX_GAP_S:
        return None, False

    def inliers_for(speed: float, error: float):
        inliers = []
        for age, matches in baselines:
            match = min(matches, key=lambda item: (abs(item[0] - speed * age), -len(item[1])))
            if abs(match[0] - speed * age) <= error:
                inliers.append((age, match[0], match[1]))
        return inliers

    fits = []
    seeds = dict.fromkeys(round(shift / dt) for dt, shifts in baselines for shift, _ in shifts)
    for speed in seeds:
        inliers = inliers_for(speed, _POSITION_ERROR)
        if (len(inliers) < 2 or inliers[0][0] > _GROUND_MAX_GAP_S
                or inliers[-1][0] - inliers[0][0] < 0.012):
            continue
        fit = median(shift / age for age, shift, _ in inliers)
        spread = max(abs(shift / age - fit) for age, shift, _ in inliers)
        sources = Counter(source for _, _, modes in inliers for source in modes)
        shared = sum("floor" in modes and ("lamp" in modes or "coin" in modes)
                     or "lamp" in modes and "coin_unique" in modes for _, _, modes in inliers)
        landmark = max(sources["floor"], sources["lamp"])
        rank = (landmark >= 2, len(inliers), shared, sources["floor"],
                sources["lamp"] + sources["floor"] + sources["coin"])
        residual = median(abs(shift - fit * age) for age, shift, _ in inliers)
        fits.append((rank, residual, sources, _Fit(fit, len(inliers), spread)))

    raw = None
    ambiguous = False
    conflict = False
    landmark_contradiction = False
    if fits:
        rank, _, sources, best = max(fits, key=lambda item: (item[0], -item[1]))
        for other_rank, _, other_sources, other in fits:
            if abs(other.speed - best.speed) <= 100:
                continue
            # Repeated false columns can agree with a lamp at harmonic
            # intervals. Only distinct coin matches count as cross-evidence.
            if max(rank[2], other_rank[2]) == 0 and not (sources["floor"] or other_sources["floor"]):
                if ((sources["lamp"] >= 2 and other_sources["coin"] >= 2 and other_sources["coin_unique"])
                        or (sources["coin"] >= 2 and sources["coin_unique"] and other_sources["lamp"] >= 2)):
                    conflict = True
            ambiguous |= other_rank == rank
        if not (ambiguous or conflict) and (rank[0] or best.samples >= 3):
            raw = _Fit(best.speed, best.samples, best.spread,
                       renew_prior=rank[0] or bool(sources["coin_unique"]))
            landmark_contradiction = (prior is not None and abs(raw.speed - prior) > 140
                                      and (sources["floor"] >= 2 or rank[2] > 0))

    if prior is not None:
        # A render step can shift the newest sample for every time baseline.
        # Hold a recent rate through that noise only while fresh long lags
        # still support it. Ambiguous coin peaks cannot renew that memory.
        aligned = [item for item in inliers_for(prior, 10.0)
                   if item[0] >= 0.055 and (not conflict or item[2] & {"floor", "coin"})]
        if (len(aligned) >= 2 and aligned[-1][0] >= 0.095
                and aligned[-1][0] - aligned[0][0] >= 0.015
                and not landmark_contradiction):
            latest = median([prior, prior, *(shift / age for age, shift, _ in aligned[-2:])])
            spread = max(abs(shift / age - latest) for age, shift, _ in aligned)
            valid_sources = {"floor", "coin_unique"} if conflict else {"floor", "lamp", "coin_unique"}
            distinct = sum(bool(modes & valid_sources) for _, _, modes in aligned)
            renew = distinct >= 2 or (raw is not None and abs(raw.speed - prior) <= 140 and raw.renew_prior)
            return _Fit(latest, len(aligned), spread, renew_prior=renew), conflict
        if raw is not None and abs(raw.speed - prior) > 140:
            return None, False
    return raw, conflict or (ambiguous and any(sources["lamp"] for _, _, sources, _ in fits))


@dataclass
class _LampTrack:
    position: float
    lamp: _Lamp
    t: float
    streak: int = 1
    full_hits: int = 0
    width_at_start: int = 0
    x_at_start: float = 0.0
    confirmed_position: float | None = None
    confirmed_epoch: int = 0

    @property
    def confirmed(self) -> bool:
        return self.confirmed_position is not None

    def observe(self, lamp: _Lamp, position: float, t: float, continuous: bool) -> None:
        b = lamp.item.bbox
        if not continuous:
            self.streak, self.full_hits = 0, 0
            self.width_at_start, self.x_at_start = b.w, lamp.x
        self.streak += 1
        self.full_hits += int(lamp.full)
        self.position, self.lamp, self.t = position, lamp, t

    def enough_shape(self) -> bool:
        return (self.full_hits >= 2
                or (self.width_at_start < 120 and self.lamp.item.bbox.w - self.width_at_start >= 16))


@dataclass
class _Cliff:
    gap: CliffSegment
    t: float
    start: float
    edge: float | None
    travel: float = 0.0
    epoch: int = 0
    right_hits: int = 0
    bank_since: float | None = None
    first: float | None = None
    motion: _Fit | None = None
    motion_t: float = 0.0
    edge_fresh: bool = True
    edge_hits: int = 0
    qualified: bool = False
    lamps: list[_LampTrack] = field(default_factory=list)


class CliffForecaster:
    """Observe the prefix of one run. Reset when its capture is interrupted."""

    def __init__(self, ref_x: int = 445, *, playfield_x1: int = VisionConfig().playfield_x1) -> None:
        self._ref = ref_x
        self._left = playfield_x1 + 4
        self.reset()

    def reset(self) -> None:
        self._scene: _Cliff | None = None
        self._frames: deque[_Frame] = deque(maxlen=12)
        self._rates: deque[tuple[float, float]] = deque(maxlen=8)
        self._last_t: float | None = None

    def update(self, ts: TrackedState, horizon: LampHorizon) -> CliffForecast | None:
        p = ts.perception
        if (p.state != GameState.PLAYING or p.is_transition or p.is_rush or p.rush_ending
                or not math.isfinite(ts.t)):
            self.reset()
            return None
        if self._last_t is not None:
            dt = ts.t - self._last_t
            if dt <= 0.0 or dt > _MAX_FRAME_GAP:
                self.reset()
                if dt <= 0.0:
                    return None
            elif dt < _MIN_FRAME_S:
                return None
        self._last_t = ts.t

        right = ts.obstacle_right_limit_x
        gap = self._candidate_gap(ts)
        now = self._observe_frame(ts, right)
        if self._frames and now.same_image(self._frames[-1]) and (
            now.floors or now.lamps or now.coins
        ):
            return None
        while self._frames and ts.t - self._frames[0].t > _MAX_FIT_S:
            self._frames.popleft()
        while self._rates and ts.t - self._rates[0][0] > _MOTION_MEMORY_S:
            self._rates.popleft()
        recent_rate = None
        if len(self._rates) >= 2:
            center = median(rate for _, rate in self._rates)
            consistent = [(t, rate) for t, rate in self._rates if abs(rate - center) <= 90]
            if len(consistent) >= 2 and consistent[-1][0] - consistent[0][0] >= 0.023:
                recent_rate = median(rate for _, rate in consistent)
        fit, motion_conflict = _fit_motion(self._frames, now, recent_rate)
        if fit and fit.renew_prior:
            self._rates.append((ts.t, fit.speed))
        self._frames.append(now)

        if gap is None:
            if self._scene is not None:
                self._scene.bank_since, self._scene.right_hits = None, 0
                if ts.t - self._scene.t > _GROUND_CONFIRM_S:
                    self._scene = None
            return None

        fallback = max(0.0, ts.vx_px_s) if math.isfinite(ts.vx_px_s) else 0.0
        scene, continued = self._follow_gap(gap, ts.t, right, fit, fallback)
        if scene is None:
            return None
        scene.right_hits = scene.right_hits + 1 if gap.x2 >= right - 3 else 0
        bank = self._observe_bank(scene, ts, horizon, right, continued)
        visible = self._observe_lamps(scene, now, horizon, right, continued, fit, motion_conflict)
        provisional, provisional_support = self._provisional_first(scene, now, horizon)
        scene.qualified |= gap.x2 - gap.x1 >= _MIN_LONG_GAP or bool(visible) or bank is not None
        if not scene.qualified and provisional is None:
            return None
        spacing = self._lamp_spacing(scene, horizon)
        upcoming, windows = self._forecast_lamps(scene, spacing, now, right, fit)
        return CliffForecast(
            speed_px_s=fit.speed if fit else fallback,
            speed_trusted=fit is not None,
            speed_samples=fit.samples if fit else 0,
            edge_px=scene.edge - self._ref if scene.edge is not None and scene.edge_fresh else None,
            bank_px=bank,
            first_px=scene.first,
            spacing_px=spacing.interval if spacing else None,
            support=spacing.support if spacing else 0,
            observed_lamps=sum(lamp.confirmed for lamp in scene.lamps),
            visible=visible,
            upcoming_px=upcoming,
            open_cliff=(gap.x1 <= self._ref and scene.right_hits >= 2
                        and not (ts.grounded or p.obstacles)),
            upcoming_eta_s=windows,
            evidence_source=spacing.source if spacing else None,
            provisional_first_px=provisional,
            provisional_support=provisional_support,
        )

    def _candidate_gap(self, ts: TrackedState) -> CliffSegment | None:
        p = ts.perception
        underfoot = any(gap.x1 <= self._ref < gap.x2 for gap in p.cliffs)
        if underfoot == p.has_ground_under_player:
            return None
        return min((gap for gap in p.cliffs if gap.x2 > self._ref
                    and gap.x2 - gap.x1 >= 55 and (not underfoot or gap.x1 <= self._ref)),
                   key=lambda gap: gap.x1, default=None)

    def _observe_frame(self, ts: TrackedState, right: int) -> _Frame:
        p = ts.perception
        underfoot = any(gap.x1 <= self._ref < gap.x2 for gap in p.cliffs)
        floors = []
        if underfoot != p.has_ground_under_player:
            for gap in p.cliffs:
                if gap.x2 - gap.x1 >= 55:
                    if gap.x1 > self._left + 3:
                        floors.append((0, gap.x1))
                    if gap.x2 < right - 3:
                        floors.append((1, gap.x2))
        player = p.player.bbox
        if player is not None and p.player.shielded:
            player = BBox(player.x1 - 24, player.y1 - 24, player.x2 + 24, player.y2 + 24)

        lamps = []
        for item in ts.valid_chandeliers:
            b = item.bbox
            lclip, rclip = b.x1 <= self._left + 3, b.x2 >= right - 3
            full = not (lclip or rclip)
            overlaps = (player is not None and b.x1 < player.x2 + 8 and b.x2 > player.x1 - 8
                        and b.y1 < player.y2 + 8 and b.y2 > player.y1 - 8)
            if b.w < 55 or b.w > 165 or overlaps or not _has_lamp_shape(b, full=full):
                continue
            x = b.cx if full else b.x1 + _LAMP_WIDTH / 2 if rclip else b.x2 - _LAMP_WIDTH / 2
            lamps.append(_Lamp(item, x, lclip, rclip))
        coins = sorted({
            (item.kind, item.bbox.cx, item.bbox.cy)
            for item in p.collectibles
            if item.kind in ("gold_coin", "silver_coin") and 22 <= item.bbox.w <= 48
            and 22 <= item.bbox.h <= 48 and item.bbox.x1 > self._left + 3 and item.bbox.x2 < right - 3
            and (player is None or item.bbox.x2 < player.x1 - 8 or item.bbox.x1 > player.x2 + 8
                 or item.bbox.y2 < player.y1 - 8 or item.bbox.y1 > player.y2 + 8)
        })
        return _Frame(ts.t, tuple(sorted(floors)), tuple(sorted(lamps, key=lambda lamp: lamp.x)), tuple(coins))

    def _follow_gap(
        self, gap: CliffSegment, t: float, right: int, fit: _Fit | None, fallback: float,
    ) -> tuple[_Cliff | None, bool]:
        scene = self._scene
        measured = gap.x1 > self._left + 3
        if scene is not None:
            age = t - scene.t
            previous = scene.gap
            left_shift = previous.x1 - gap.x1
            right_shift = previous.x2 - gap.x2
            max_shift = _MAX_SPEED * age + 8
            floor_returned = previous.x1 <= self._ref < previous.x2 and gap.x1 > self._ref
            entry_matches = (-8 <= left_shift <= max_shift if previous.x1 > self._left + 3
                             else not measured)
            end_matches = -8 <= right_shift <= max_shift and (
                previous.x2 >= right - 3 or gap.x2 < right - 3
            )
            if (age <= _GROUND_CONFIRM_S and (t - scene.start) * 1000 <= MAX_SCENE_MS
                    and not floor_returned and entry_matches and end_matches):
                if age > _GROUND_MAX_GAP_S:
                    scene.bank_since, scene.right_hits = None, 0
                if fit:
                    scene.motion, scene.motion_t = fit, t
                scene.edge_fresh = True
                if measured:
                    shift = max(0, left_shift)
                elif previous.x2 < right - 3:
                    shift = max(0, right_shift)
                elif fit:
                    shift = fit.speed * age
                elif scene.motion is not None and t - scene.motion_t <= _GROUND_MAX_GAP_S:
                    # Keep lamp registration through brief contour loss. The
                    # bridged edge and speed carry no current confidence.
                    shift = scene.motion.speed * age
                    scene.edge_fresh = False
                else:
                    shift = None
                if shift is None:
                    scene.epoch += 1
                    scene.travel += fallback * age
                    scene.edge = None
                else:
                    scene.travel += shift
                    if scene.edge is not None:
                        scene.edge -= shift
                if measured:
                    scene.edge = float(gap.x1)
                    scene.edge_hits = (scene.edge_hits + 1 if 2 <= left_shift <= max_shift
                                       and age <= _GROUND_MAX_GAP_S else 1)
                else:
                    scene.edge_hits = 0
                scene.gap, scene.t = gap, t
                return scene, True
            # An inconsistent floor fragment inside the same visible entrance
            # can disappear on the next frame. It supplies no current geometry.
            if (age <= _GROUND_CONFIRM_S and entry_matches and not floor_returned
                    and gap.x2 < previous.x2 - max_shift):
                scene.bank_since, scene.right_hits = None, 0
                return None, False
        self._scene = None
        if gap.x2 - gap.x1 >= _MIN_LONG_GAP or gap.x2 >= right - 3:
            self._scene = _Cliff(gap, t, t, float(gap.x1) if measured else None,
                                 motion=fit, motion_t=t, edge_hits=int(measured))
        return self._scene, False

    def _observe_bank(
        self, scene: _Cliff, ts: TrackedState, horizon: LampHorizon, right: int, continued: bool,
    ) -> float | None:
        end = scene.gap.x2
        p = ts.perception
        next_edge = min((gap.x1 for gap in p.cliffs if gap.x1 >= end), default=right)
        if (next_edge - end < _MIN_BANK_WIDTH or any(
            obstacle.bbox.x1 < end + _MIN_BANK_WIDTH and obstacle.bbox.x2 > end
            for obstacle in p.obstacles
        )):
            scene.bank_since = None
            return None
        bank_px = float(end - self._ref)
        if continued and horizon.bank_px is not None and abs(horizon.bank_px - bank_px) <= 4:
            return bank_px
        if scene.bank_since is None:
            scene.bank_since = ts.t
        return bank_px if ts.t - scene.bank_since >= _GROUND_CONFIRM_S else None

    def _observe_lamps(
        self, scene: _Cliff, now: _Frame, horizon: LampHorizon, right: int,
        continued: bool, fit: _Fit | None, motion_conflict: bool,
    ) -> tuple[Chandelier, ...]:
        tracks = scene.lamps
        tracks[:] = [track for track in tracks if track.confirmed or now.t - track.t <= _GROUND_MAX_GAP_S]
        horizon_ids = {id(lamp) for lamp in horizon.visible} if continued else set()
        visible = []
        for lamp in now.lamps:
            if lamp.left_clipped or lamp.x < scene.gap.x1 or (
                lamp.x >= scene.gap.x2 and not (lamp.right_clipped and scene.gap.x2 >= right - 3)
            ):
                continue
            position = scene.travel + lamp.x
            track = min((item for item in tracks if item.t < now.t
                         and abs(position - item.position) <= _TRACK_ERROR
                         and _same_height(lamp.item.bbox, item.lamp.item.bbox)),
                        key=lambda item: abs(position - item.position), default=None)
            if track is None:
                if any(abs(position - item.position) < _MIN_LAMP_SPACING for item in tracks):
                    continue
                track = _LampTrack(position, lamp, now.t, streak=0)
                tracks.append(track)
            dt = now.t - track.t
            shift = track.lamp.x - lamp.x
            same_entrance = scene.edge_hits >= 2 and abs(position - track.position) <= 8
            moving = (not motion_conflict and _MIN_FRAME_S <= dt <= _GROUND_MAX_GAP_S
                      and 0 < shift <= _MAX_SPEED * dt + _POSITION_ERROR
                      and (fit is None or same_entrance or abs(shift - fit.speed * dt) <= 8))
            was_confirmed = track.confirmed
            track.observe(lamp, position, now.t, moving)
            corroborated = track.streak >= 2 and id(lamp.item) in horizon_ids
            live_confirmed = (track.streak >= 3 and track.enough_shape()
                              and track.x_at_start - lamp.x >= 12)
            accepted = lamp.x < scene.gap.x2 and (
                corroborated or live_confirmed or (was_confirmed and track.streak >= 2)
            )
            if not accepted:
                continue
            track.confirmed_position = position
            track.confirmed_epoch = scene.epoch
            if scene.edge is not None and scene.edge_fresh and scene.first is None:
                offset = lamp.x - scene.edge
                if 0 <= offset < _MIN_LAMP_SPACING or (
                    horizon.first_px is not None and abs(offset - horizon.first_px) <= 16
                ):
                    scene.first = offset
            if lamp.item.dist_px > 0:
                visible.append(lamp.item)
        return tuple(sorted(visible, key=lambda lamp: lamp.dist_px))

    def _provisional_first(
        self, scene: _Cliff, now: _Frame, horizon: LampHorizon,
    ) -> tuple[float | None, int]:
        if (scene.first is not None or any(track.confirmed for track in scene.lamps)
                or scene.edge_hits < 2 or scene.gap.x1 <= self._ref
                or horizon.early_first_px is None or horizon.early_support < 3):
            return None, 0
        for lamp in now.lamps:
            offset = lamp.x - scene.gap.x1
            if (lamp.right_clipped and not lamp.left_clipped and lamp.item.bbox.w >= 70
                    and lamp.x < scene.gap.x2 and 0 <= offset < _MIN_LAMP_SPACING
                    and abs(offset - horizon.early_first_px) <= 10):
                return offset, horizon.early_support
        return None, 0

    def _lamp_spacing(self, scene: _Cliff, horizon: LampHorizon) -> _LampSpacing | None:
        confirmed = sorted(track.confirmed_position for track in scene.lamps if track.confirmed_position is not None)
        current = sorted(track.confirmed_position for track in scene.lamps
                         if track.confirmed_position is not None and track.confirmed_epoch == scene.epoch)
        gaps = [b - a for a, b in zip(current, current[1:])]
        if (gaps and current[-1] == confirmed[-1] and 280 <= gaps[-1] <= 620
                and (len(gaps) == 1 or abs(gaps[-1] - gaps[-2]) <= 65)):
            recent = gaps[-2:]
            interval = (min(recent) - 12, max(recent) + 12)
            return _LampSpacing(interval, current[-1] - scene.travel, min(2, len(recent)), "observed")

        if len(confirmed) != 1 or len(current) != 1 or scene.first is None:
            return None
        if (horizon.spacing_px is not None and horizon.support >= 3 and horizon.first_px is not None
                and abs(horizon.first_px - scene.first) <= 16):
            interval, support, source = horizon.spacing_px, horizon.support, "template"
        elif (horizon.early_spacing_px is not None and horizon.early_support >= 3
              and horizon.early_first_px is not None and abs(horizon.early_first_px - scene.first) <= 16):
            interval, support, source = horizon.early_spacing_px, horizon.early_support, "early_geometry"
        else:
            return None
        low, high = interval
        if not _MIN_LAMP_SPACING <= low <= high <= 1000:
            return None
        return _LampSpacing(interval, current[-1] - scene.travel, 1, source, support)

    def _forecast_lamps(
        self, scene: _Cliff, spacing: _LampSpacing | None, now: _Frame, right: int, fit: _Fit | None,
    ) -> tuple[tuple[float, ...], tuple[tuple[float, float], ...]]:
        if spacing is None or fit is None:
            return (), ()
        upcoming, windows = [], []
        low, high = spacing.interval
        for step in range(1, spacing.count + 1):
            start, end = spacing.anchor + step * low, spacing.anchor + step * high
            x = (start + end) / 2
            if (start <= self._ref or (scene.gap.x2 < right - 3 and end >= scene.gap.x2)
                    or (end < right - _LAMP_WIDTH / 2 - 16
                        and not any(start - 16 <= lamp.x <= end + 16 for lamp in now.lamps))):
                break
            upcoming.append(x - self._ref)
            margin = max(35.0, fit.spread)
            windows.append(((start - self._ref) / (fit.speed + margin),
                            (end - self._ref) / max(_MIN_SPEED, fit.speed - margin)))
        return tuple(upcoming), tuple(windows)
