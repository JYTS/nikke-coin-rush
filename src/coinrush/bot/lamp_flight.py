"""Causal, diagnostic-only height forecasts after a confirmed grapple release."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from statistics import mean
from typing import Iterable

from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig

_WINDOW_START = 0.045
_WINDOW_END = 0.310
_CHECKPOINT = 0.200
_SAMPLE_GAP = 0.085
_HOLD_MIN_SPAN = 0.040
_HOLD_LOOKBACK = 0.115
_MIN_RISE_PX = 5.0
_MAX_DESCENT_PX_S = 350
_MIN_SAMPLES = 3
_MAX_SAMPLES = 256
_MAX_EVENTS = 256
_MAX_RELEASE_MS = 14_400_000
_HOLDS = ("grapple_chandelier", "grapple_hold")
_REFUSALS = ("hold_unobserved", "release_pose_untrusted", "hold_pose_untrusted",
             "descending", "no_recent_rise")
_STOP_REASONS = (
    "window_complete", "next_action", "landed", "frame_gap", "missing_frame", "detection_timeout",
    "sample_limit", "paused", "focus_lost", "rush", "rush_entered", "transition", "settlement",
    "loading", "countdown", "new_countdown", "game_over_pending", "unknown", "stopped",
    "batch_stopped", "tail_end", "capture_failed", "input_failed", "invalid_frame",
    "scene_timeout", "separate_cliff", "ground_reacquired", "scene_end", "interrupted",
)


def _center_y(ts: TrackedState) -> float | None:
    player = ts.perception.player
    box = player.bbox
    if (player.detected and box is not None and ts.eff_feet_y is not None
            and 16 <= box.w <= 84 and 23 <= box.h <= 89
            and 388 <= box.cx <= 515 and 190 <= box.cy <= 560
            and abs(box.cy - (ts.eff_feet_y - 27.5)) < 36):
        return box.cy
    return None


@dataclass
class _Flight:
    t: float
    y0: float
    height_speed: float
    last_seen_t: float
    record: dict
    samples: int = 0
    fixed_error: float = 0.0
    height_error: float = 0.0

    def predict(self, dt: float) -> tuple[float, float]:
        return (
            max(210.0, self.y0 - 680.0 * dt + 2500.0 * dt ** 2),
            max(210.0, self.y0 - self.height_speed * dt + 1750.0 * dt ** 2),
        )

    def sample(self, dt: float, y: float) -> None:
        fixed, height = self.predict(dt)
        self.samples += 1
        self.fixed_error += abs(y - fixed)
        self.height_error += abs(y - height)

    def result(self, reason: str | None) -> dict:
        scored = reason is not None and self.samples >= _MIN_SAMPLES
        status = "pending" if reason is None else "scored" if scored else "insufficient_samples"
        return {
            **self.record, "status": status, "reason": reason, "samples": self.samples,
            "fixed_mae_px": round(self.fixed_error / self.samples, 4) if scored else None,
            "height_mae_px": round(self.height_error / self.samples, 4) if scored else None,
        }


class ReleaseFlightObserver:
    def __init__(self, vision: VisionConfig) -> None:
        self._right = vision.playfield_x2 - 4
        self._ref_x = vision.ref_player_x
        self._start_t: float | None = None
        self._previous_reason = ""
        self._hold_poses: deque[tuple[float, float]] = deque(maxlen=128)
        self._active: _Flight | None = None
        self._events: list[dict] = []
        self._omitted = 0

    def observe(
        self, ts: TrackedState, reason: str, *, space_pressed: bool, space_released: bool, over_cliff: bool,
    ) -> None:
        if self._start_t is None:
            self._start_t = ts.t
        if self._active is not None:
            self._track(ts, space_pressed or space_released)
        if over_cliff and reason == "grapple_release" and space_released:
            self._release(ts)
        if reason in _HOLDS:
            y = _center_y(ts)
            if y is not None:
                self._hold_poses.append((ts.t, y))
        else:
            self._hold_poses.clear()
        self._previous_reason = reason

    def _release(self, ts: TrackedState) -> None:
        release_ms = round((ts.t - self._start_t) * 1000, 2)
        if len(self._events) >= _MAX_EVENTS or release_ms > _MAX_RELEASE_MS:
            self._omitted += 1
            return
        y = _center_y(ts)
        vx = ts.vx_px_s
        # Only a visible silhouette from this frame can supply distance.
        next_lamp = min(
            (ch.dist_px for ch in ts.valid_chandeliers
             if 0 < ch.dist_px <= 1280 and ch.bbox.x1 > self._ref_x and ch.bbox.x2 < self._right - 3
             and 120 <= ch.bbox.w <= 200 and 220 <= ch.bbox.y1 <= 270 and 302 <= ch.bbox.y2 <= 356),
            default=None,
        )
        row = {
            "release_ms": release_ms, "y0_px": y,
            "vx_px_s": round(vx, 2) if 0 < vx <= 3000 else None,
            "next_visible_lamp_px": None if next_lamp is None else round(next_lamp, 2),
            "fixed_y_at_200ms_px": None, "height_y_at_200ms_px": None,
        }
        prior_y = next((center for t, center in self._hold_poses
                        if _HOLD_MIN_SPAN <= round(ts.t - t, 9) <= _HOLD_LOOKBACK), None)
        refusal = None
        if self._previous_reason not in _HOLDS:
            refusal = "hold_unobserved"
        elif y is None or not 205 <= y <= 480 or row["vx_px_s"] is None or row["vx_px_s"] <= 0:
            refusal = "release_pose_untrusted"
        elif prior_y is None:
            refusal = "hold_pose_untrusted"
        elif not math.isfinite(ts.vy_px_s) or ts.vy_px_s > _MAX_DESCENT_PX_S:
            refusal = "descending"
        elif prior_y - y < _MIN_RISE_PX:
            refusal = "no_recent_rise"
        if refusal is not None:
            self._events.append({
                **row, "status": "refused", "reason": refusal, "samples": 0,
                "fixed_mae_px": None, "height_mae_px": None,
            })
            return
        self._active = _Flight(ts.t, y, math.sqrt(7000.0 * max(0.0, y - 235.0)), ts.t, row)
        fixed, height = self._active.predict(_CHECKPOINT)
        row.update(fixed_y_at_200ms_px=round(fixed, 2), height_y_at_200ms_px=round(height, 2))

    def _track(self, ts: TrackedState, next_action: bool) -> None:
        flight = self._active
        dt = round(ts.t - flight.t, 9)
        unseen_s = round(min(ts.t, flight.t + _WINDOW_END) - flight.last_seen_t, 9)
        p = ts.perception
        if unseen_s > _SAMPLE_GAP:
            self._finish("detection_timeout")
        elif dt > _WINDOW_END:
            self._finish("window_complete")
        elif next_action:
            self._finish("next_action")
        elif ts.floor_contact or (p.has_ground_under_player and p.player.detected
                                  and ts.grounded and p.player.on_ground):
            self._finish("landed")
        else:
            y = _center_y(ts)
            if y is not None:
                flight.last_seen_t = ts.t
                if dt > _WINDOW_START:
                    flight.sample(dt, y)
            if dt == _WINDOW_END:
                self._finish("window_complete")
            elif flight.samples == _MAX_SAMPLES:
                self._finish("sample_limit")

    def _finish(self, reason: str) -> None:
        if self._active is not None:
            self._events.append(self._active.result(reason if reason in _STOP_REASONS else "interrupted"))
            self._active = None

    def interrupt(self, reason: str) -> None:
        self._finish(reason)
        self._previous_reason = ""
        self._hold_poses.clear()

    def summary(self) -> dict:
        events = self._events.copy()
        if self._active is not None:
            events.append(self._active.result(None))
        return {"events": events, "omitted_events": self._omitted}


_BOUNDS = {
    "release_ms": (0, _MAX_RELEASE_MS), "y0_px": (190, 560), "vx_px_s": (0.01, 3000),
    "next_visible_lamp_px": (0, 1280), "fixed_y_at_200ms_px": (210, 560),
    "height_y_at_200ms_px": (210, 560), "fixed_mae_px": (0, 560), "height_mae_px": (0, 560),
}


def _read_event(raw: object) -> dict | None:
    if not isinstance(raw, dict):
        return None
    status, reason, samples = raw.get("status"), raw.get("reason"), raw.get("samples")
    if type(samples) is not int or not 0 <= samples <= _MAX_SAMPLES:
        return None
    if status == "refused":
        if reason not in _REFUSALS or samples != 0:
            return None
    elif status == "pending":
        if reason is not None:
            return None
    elif status in ("scored", "insufficient_samples"):
        if reason not in _STOP_REASONS or (status == "scored") != (samples >= _MIN_SAMPLES):
            return None
    else:
        return None
    row = {"status": status, "reason": reason, "samples": samples}
    required = {"release_ms"}
    if status != "refused":
        required.update(("y0_px", "vx_px_s", "fixed_y_at_200ms_px", "height_y_at_200ms_px"))
    if status == "scored":
        required.update(("fixed_mae_px", "height_mae_px"))
    for key, (lo, hi) in _BOUNDS.items():
        value = raw.get(key)
        if value is None:
            if key in required:
                return None
        elif type(value) not in (float, int) or not lo <= value <= hi:
            return None
        elif key not in required and key not in ("y0_px", "vx_px_s", "next_visible_lamp_px"):
            return None
        row[key] = value
    return row


def read_release_flight(raw: object) -> dict:
    """Normalize the optional field independently of layout data."""
    events = raw.get("events") if isinstance(raw, dict) else None
    if not isinstance(events, list) or len(events) > _MAX_EVENTS:
        return {"events": [], "omitted_events": 0, "invalid_entries": 1}
    valid = [entry for item in events if (entry := _read_event(item)) is not None]
    invalid = len(events) - len(valid)
    omitted = raw.get("omitted_events", 0)
    if type(omitted) is not int or not 0 <= omitted <= 1_000_000:
        invalid += 1
        omitted = 0
    return {"events": valid, "omitted_events": omitted, "invalid_entries": invalid}


def release_flight_metrics(groups: Iterable[dict | None]) -> dict:
    available = missing = omitted = invalid = scored = scored_samples = 0
    statuses: Counter[str] = Counter()
    stops: Counter[str] = Counter()
    refusals: Counter[str] = Counter()
    wins = {"fixed": 0, "height": 0, "tie": 0}
    fixed_errors, height_errors = [], []
    for group in groups:
        if group is None:
            missing += 1
            continue
        available += 1
        omitted += group["omitted_events"]
        invalid += group.get("invalid_entries", 0)
        for event in group["events"]:
            status = event["status"]
            statuses[status] += 1
            if status == "refused":
                refusals[event["reason"]] += 1
            elif status != "pending":
                stops[event["reason"]] += 1
            if status == "scored":
                scored += 1
                scored_samples += event["samples"]
                fixed, height = event["fixed_mae_px"], event["height_mae_px"]
                fixed_errors.append(fixed)
                height_errors.append(height)
                wins["tie" if fixed == height else "fixed" if fixed < height else "height"] += 1
    return {
        "available_records": available, "missing_records": missing,
        "scored_events": scored, "scored_samples": scored_samples,
        "insufficient_samples": statuses["insufficient_samples"], "refused_events": statuses["refused"],
        "pending_events": statuses["pending"], "omitted_events": omitted, "invalid_entries": invalid,
        "fixed_mae_px": round(mean(fixed_errors), 4) if fixed_errors else None,
        "height_mae_px": round(mean(height_errors), 4) if height_errors else None,
        "wins": wins, "refusals": dict(refusals), "stop_reasons": dict(stops),
    }
