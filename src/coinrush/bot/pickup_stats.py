"""Bounded, observational pickup tracking. This module never makes control decisions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from coinrush.bot.config import BotConfig
from coinrush.bot.rush_stats import FRAME_GAP_S, ReadRows, RushStats
from coinrush.bot.tracker import TrackedState
from coinrush.vision.types import BBox, Collectible, GameState


KINDS = ("chocolate", "blueprint")
OUTCOMES = ("possible", "confirmed", "missed", "unknown")
_OCCLUSION_S = 0.18
_HEAL_WINDOW_S = 0.24
_BLUEPRINT_WINDOW_S = 0.5
_MAX_TRACKS = 32
_MAX_DETAILS = 128


@dataclass(eq=False)
class _Track:
    id: int
    kind: str
    box: BBox
    first_t: float
    last_t: float
    sightings: int = 1
    reachable: bool = False
    attempt_t: float | None = None
    ahead: bool = False
    passed: bool = False
    contact_t: float | None = None
    contact_hp: float | None = None
    competing: bool = False
    heal_frames: int = 0
    missing: bool = False


class PickupStats:
    def __init__(self, config: BotConfig, ref_x: int) -> None:
        self.rush = RushStats()
        self._config = config
        self._ref_x = ref_x
        self._tracks: list[_Track] = []
        self._waiting_blueprint: _Track | None = None
        self._frame_signature: np.ndarray | None = None
        self._last_t: float | None = None
        self._last_hp: float | None = None
        self._next_id = 1
        self._counts = {kind: Counter() for kind in KINDS}
        self._uncollected = {kind: Counter() for kind in KINDS}
        self._details: list[dict] = []
        self._omitted_details = 0
        self._dropped_detections = 0
        self._single_sightings = 0
        self._duplicate_frames = 0

    @property
    def has_evidence(self) -> bool:
        return bool(self._details or self.rush.has_rounds)

    def interrupt(self, reason: str) -> None:
        self._flush(reason)
        self._resolve_blueprint(reason)
        self.rush.interrupt(reason)
        self._frame_signature = None
        self._last_t = None

    def observe(
        self,
        t: float,
        ts: TrackedState,
        reason: str,
        pressed: bool,
        canvas: np.ndarray,
        *,
        pickup_target: Collectible | None = None,
    ) -> None:
        p = ts.perception
        if p.state != GameState.PLAYING:
            self.interrupt(p.state.value)
            return

        signature = canvas[24:562:12, 368:912:12]
        if self._last_t is not None and (
            t <= self._last_t or np.array_equal(signature, self._frame_signature)
        ):
            self._duplicate_frames += 1
            return
        if self._last_t is not None and t - self._last_t > FRAME_GAP_S:
            self.interrupt("frame_gap")
        self._last_t = t
        self._frame_signature = signature.copy()

        entry = self.rush.observe(t, p.is_rush, p.is_transition, canvas)
        if p.is_rush or p.is_transition:
            if self._tracks:
                candidates = [
                    track for track in self._tracks
                    if track.kind == "blueprint" and track.sightings >= 2 and not track.passed
                    and not track.competing and track.contact_t is not None
                    and 0 <= t - track.contact_t <= _BLUEPRINT_WINDOW_S
                ]
                if len(candidates) == 1:
                    self._waiting_blueprint = candidates[0]
                    self._tracks.remove(candidates[0])
                self._flush("mode_change")
            waiting = self._waiting_blueprint
            if waiting is not None and waiting.contact_t is not None:
                if entry is not None and 0 <= entry - waiting.contact_t <= _BLUEPRINT_WINDOW_S:
                    self._record(waiting, "confirmed", "rush_after_unique_blueprint_contact")
                    self._waiting_blueprint = None
                elif t - waiting.contact_t > _BLUEPRINT_WINDOW_S:
                    self._resolve_blueprint("mode_change")
            return

        self._resolve_blueprint("mode_change")
        attempted_pickup = pickup_target if pressed and reason == "jump_pickup" else None
        self._observe_items(t, ts, attempted_pickup)
        self._last_hp = p.hp_ratio

    def _observe_items(self, t: float, ts: TrackedState, attempted_pickup: Collectible | None) -> None:
        p = ts.perception
        player = p.player.bbox if p.player.detected else None
        detections: list[Collectible] = []
        for item in p.collectibles:
            if item.kind in KINDS:
                if len(detections) < _MAX_TRACKS:
                    detections.append(item)
                else:
                    self._dropped_detections += 1

        old_tracks = self._tracks
        self._tracks = []
        edges = []
        for i, track in enumerate(old_tracks):
            dt = t - track.last_t
            if dt > _OCCLUSION_S:
                continue
            scroll = ts.vx_px_s * dt
            for j, item in enumerate(detections):
                dx = abs(item.bbox.cx - (track.box.cx - scroll))
                dy = abs(item.bbox.cy - track.box.cy)
                if (
                    item.kind == track.kind and item.bbox.cx <= track.box.cx + 10
                    and dx <= 17 + 0.35 * scroll and dy <= 19
                ):
                    edges.append((dx + 2 * dy, i, j))

        matched: dict[int, _Track] = {}
        used = set()
        for _, i, j in sorted(edges):
            if i not in used and j not in matched:
                matched[j] = old_tracks[i]
                used.add(i)

        attempt_targets = []
        contacts = []
        for j, item in enumerate(detections):
            track = matched.get(j)
            if track is None:
                track = _Track(self._next_id, item.kind, item.bbox, t, t)
                self._next_id += 1
            else:
                track.sightings += 1
                track.box = item.bbox
                track.last_t = t
            track.missing = False
            track.heal_frames = 0
            self._tracks.append(track)
            track.reachable |= self._direct_window(ts, item.bbox) or self._high_window(ts, item.bbox)
            if item == attempted_pickup:
                attempt_targets.append(track)
            if player is not None:
                track.ahead |= item.bbox.x1 > player.x2
                track.passed |= track.ahead and item.bbox.x2 < player.x1 - 8
                if self._overlaps(player, item.bbox):
                    contacts.append(track)
                    track.reachable = True
                    if track.contact_t is None or t - track.contact_t > _OCCLUSION_S:
                        track.contact_t = t
                        track.contact_hp = self._last_hp

        for track in contacts:
            for other in (*old_tracks, *self._tracks):
                if (
                    other is not track and other.kind == track.kind and other.contact_t is not None
                    and t - other.contact_t <= _BLUEPRINT_WINDOW_S
                ):
                    track.competing = other.competing = True

        if len(attempt_targets) == 1:
            target = attempt_targets[0]
            target.reachable = True
            if target.attempt_t is None:
                target.attempt_t = t

        for i, track in enumerate(old_tracks):
            if i not in used:
                self._observe_missing(track, t, p.hp_ratio)

    def _observe_missing(self, track: _Track, t: float, hp: float | None) -> None:
        track.missing = True
        recently_contacted = track.contact_t is not None and t - track.contact_t <= _HEAL_WINDOW_S
        if track.kind == "chocolate" and recently_contacted and not (track.competing or track.passed):
            if hp is not None and track.contact_hp is not None and hp - track.contact_hp >= 0.055:
                track.heal_frames += 1
            elif track.heal_frames < 2:
                track.heal_frames = 0
        if t - track.last_t > _OCCLUSION_S:
            self._close(track, "lost_or_occluded")
        elif len(self._tracks) < _MAX_TRACKS:
            self._tracks.append(track)
        else:
            self._close(track, "tracking_capacity")

    def _direct_window(self, ts: TrackedState, box: BBox) -> bool:
        cfg, p = self._config, ts.perception
        limit = cfg.pickup_max_px + max(0.0, ts.vx_px_s - cfg.default_vx_px_s) * 0.16
        return (
            ts.grounded and 345 <= box.cy < cfg.pickup_max_cy
            and cfg.pickup_min_px <= box.cx - self._ref_x <= limit
            and not any(c.x2 >= self._ref_x and c.x1 <= self._ref_x + 190 for c in p.cliffs)
            and not any(o.bbox.x2 >= self._ref_x - 10 and o.bbox.x1 <= self._ref_x + 190 for o in p.obstacles)
        )

    def _high_window(self, ts: TrackedState, box: BBox) -> bool:
        return bool(ts.valid_chandeliers and box.cy < 365 and 0 <= box.cx - self._ref_x <= 460)

    @staticmethod
    def _overlaps(a: BBox, b: BBox) -> bool:
        return a.x1 < b.x2 and b.x1 < a.x2 and a.y1 < b.y2 and b.y1 < a.y2

    def _flush(self, reason: str) -> None:
        for track in self._tracks:
            self._close(track, reason)
        self._tracks.clear()
        self._last_hp = None

    def _resolve_blueprint(self, reason: str) -> None:
        if self._waiting_blueprint is not None:
            self._close(self._waiting_blueprint, reason)
            self._waiting_blueprint = None

    def _close(self, track: _Track, reason: str) -> None:
        if track.passed:
            if track.attempt_t is not None:
                reason = "passed_after_attempt"
            else:
                reason = "passed_unattempted_reachable" if track.reachable else "passed_outside_estimated_window"
            self._record(track, "missed", reason)
        elif track.contact_t is not None and track.missing and not track.competing:
            if track.heal_frames >= 2:
                self._record(track, "confirmed", "sustained_hp_gain_after_unique_contact")
            else:
                self._record(track, "possible", "contact_then_lost")
        else:
            self._record(track, "unknown", "competing_contacts" if track.competing else reason)

    def _record(self, track: _Track, outcome: str, reason: str) -> None:
        if track.sightings < 2:
            self._single_sightings += 1
            return
        count = self._counts[track.kind]
        count["visible"] += 1
        count["reachable_estimate"] += int(track.reachable)
        count["attempted"] += int(track.attempt_t is not None)
        count[outcome] += 1
        if outcome in ("missed", "unknown"):
            self._uncollected[track.kind][reason] += 1
        if len(self._details) == _MAX_DETAILS:
            self._omitted_details += 1
        else:
            self._details.append({
                "id": track.id, "kind": track.kind,
                "first_seen_s": round(track.first_t, 3), "last_seen_s": round(track.last_t, 3),
                "sightings": track.sightings, "reachable_estimate": track.reachable,
                "attempt_s": round(track.attempt_t, 3) if track.attempt_t is not None else None,
                "contact_s": round(track.contact_t, 3) if track.contact_t is not None else None,
                "outcome": outcome, "reason": reason,
            })

    def summary(self, read_rows: ReadRows | None) -> dict:
        keys = ("visible", "reachable_estimate", "attempted", *OUTCOMES)
        return {
            "source": "live_observation",
            "items": {
                kind: {**{key: self._counts[kind][key] for key in keys},
                       "uncollected_reasons": dict(self._uncollected[kind])}
                for kind in KINDS
            },
            "tracks": self._details,
            "omitted_tracks": self._omitted_details,
            "single_sightings": self._single_sightings,
            "dropped_detections": self._dropped_detections,
            "duplicate_frames": self._duplicate_frames,
            "rush": self.rush.summary(read_rows),
        }
