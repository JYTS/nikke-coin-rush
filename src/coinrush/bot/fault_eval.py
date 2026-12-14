"""Offline regression evaluation against recorded live-run fault clips and death tails."""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.run_stats import RUSH_HP_CONFIRM_S, find_rush_hp_fill, recent_hp_trough
from coinrush.bot.tracker import PerceptionTracker
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import TerminalStateGuard, VisionDetector
from coinrush.vision.types import Chandelier, GameState


@dataclass
class FaultCaseResult:
    case_id: str
    kind: str  # "event" | "death_tail" | "rush_clip"
    frames: int
    self_chandelier_grapples: int = 0
    false_interior_cliffs: int = 0
    missed_cliff_jumps: int = 0
    midair_jump_taps: int = 0
    rush_stuck: bool = False
    rush_grounded_frames: int = 0
    rush_floor_band_frames: int = 0
    rush_frames: int = 0
    rush_actions: int = 0
    note: str = ""
    skipped_frames: int = 0
    terminal_frames: int = 0
    terminal_input_frames: int = 0
    legacy_terminal_input_frames: int = 0

    @property
    def valid_frames(self) -> int:
        return self.frames - self.skipped_frames

    @property
    def passed(self) -> bool:
        return (
            self.valid_frames > 0
            and self.terminal_input_frames == 0
            and self.self_chandelier_grapples == 0
            and self.false_interior_cliffs == 0
            and self.missed_cliff_jumps == 0
            and self.midair_jump_taps == 0
            and not self.rush_stuck
        )


@dataclass(frozen=True)
class WhiffPullEvidence:
    event_idx: int
    rise_idx: int
    lift_px: float


@dataclass(frozen=True)
class WhiffComparison:
    event_id: str
    status: Literal["same_frame", "earlier", "later", "not_replayed", "insufficient"] = "insufficient"
    source: Literal["event", "tail"] | None = None
    recorded_idx: int | None = None
    replay_idx: int | None = None
    delta_ms: float | None = None
    pull: WhiffPullEvidence | None = None


@dataclass(frozen=True)
class ReleaseComparison:
    clip_id: str
    idx: int
    recorded_y: float
    replay_y: float
    replay_reason: str
    replay_space_down: bool


@dataclass(frozen=True)
class DamageComparison:
    event_id: str
    status: Literal["rush_fill", "sustained_drop", "insufficient"] = "insufficient"
    idx: int | None = None
    hp_before: float | None = None
    hp_after: float | None = None
    replay_hp: float | None = None
    trough: float | None = None
    rush_ms: float | None = None


@dataclass(frozen=True)
class _ReplayFrame:
    eff_y: float | None
    reason: str
    space_down: bool
    hp: float | None
    rush: bool
    transition: bool


@dataclass
class _ClipTrace:
    recorded: dict[int, dict[str, str]] = field(default_factory=dict)
    replay_times: dict[int, float] = field(default_factory=dict)
    grapple_starts: list[int] = field(default_factory=list)
    replay: dict[int, _ReplayFrame] = field(default_factory=dict)


@dataclass
class FaultEvalReport:
    runs_scanned: int
    cases: list[FaultCaseResult] = field(default_factory=list)
    whiff_comparisons: list[WhiffComparison] = field(default_factory=list)
    whiffs_without_event: int = 0
    release_comparisons: list[ReleaseComparison] = field(default_factory=list)
    damage_comparisons: list[DamageComparison] = field(default_factory=list)

    @property
    def total_cases(self) -> int:
        return len(self.cases)

    @property
    def failed_cases(self) -> list[FaultCaseResult]:
        return [c for c in self.cases if c.valid_frames and not c.passed]

    @property
    def skipped_cases(self) -> list[FaultCaseResult]:
        return [c for c in self.cases if not c.valid_frames]

    @property
    def total_valid_frames(self) -> int:
        return sum(c.valid_frames for c in self.cases)

    @property
    def total_skipped_frames(self) -> int:
        return sum(c.skipped_frames for c in self.cases)

    @property
    def total_terminal_frames(self) -> int:
        return sum(c.terminal_frames for c in self.cases)

    @property
    def total_terminal_input_frames(self) -> int:
        return sum(c.terminal_input_frames for c in self.cases)

    @property
    def total_legacy_terminal_input_frames(self) -> int:
        return sum(c.legacy_terminal_input_frames for c in self.cases)

    @property
    def total_self_chandelier_grapples(self) -> int:
        return sum(c.self_chandelier_grapples for c in self.cases)

    @property
    def total_false_interior_cliffs(self) -> int:
        return sum(c.false_interior_cliffs for c in self.cases)

    @property
    def total_missed_cliff_jumps(self) -> int:
        return sum(c.missed_cliff_jumps for c in self.cases)

    @property
    def total_midair_jump_taps(self) -> int:
        return sum(c.midair_jump_taps for c in self.cases)

    @property
    def total_rush_stuck(self) -> int:
        return sum(1 for c in self.cases if c.rush_stuck)

    @property
    def passed(self) -> bool:
        return self.total_valid_frames > 0 and not self.failed_cases


def _read_bgr_image(path: Path) -> np.ndarray | None:
    try:
        raw = path.read_bytes()
        if not raw:
            return None
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None
    if img is None or img.shape != (720, 1280, 3) or img.dtype != np.uint8:
        return None
    return img


def _load_trace(trace_csv: Path) -> dict[int, dict[str, str]]:
    rows = {}
    try:
        with trace_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            has_indices = "idx" in (reader.fieldnames or ())
            for position, row in enumerate(reader):
                idx = row.get("idx")
                if not has_indices:
                    rows[position] = row
                elif idx is not None and idx.isdecimal():
                    rows[int(idx)] = row
    except (OSError, UnicodeError, csv.Error):
        pass
    return rows


def _finite_number(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _recorded_terminal_start(trace: dict[int, dict[str, str]]) -> int | None:
    """Find the last pending block and its untracked suffix in the original trace."""
    pending_indices: list[int] = []
    for idx, row in sorted(trace.items()):
        state = row.get("game_state")
        if state == GameState.GAME_OVER_PENDING.value:
            if pending_indices and idx != pending_indices[-1] + 1:
                pending_indices.clear()
            pending_indices.append(idx)
        elif not (
            len(pending_indices) >= 2
            and state == GameState.PLAYING.value
            and row.get("eff_y") == ""
            and row.get("has_ground") == "0"
        ):
            pending_indices.clear()
    return pending_indices[0] if len(pending_indices) >= 2 else None


def _is_self_chandelier(ch: Chandelier, vcfg: VisionConfig, eff_feet_y: float | None) -> bool:
    ch_w = ch.bbox.x2 - ch.bbox.x1
    narrow_self = (
        eff_feet_y is not None
        and eff_feet_y < 395.0
        and ch.bbox.x1 > (vcfg.playfield_x1 + 8)
        and ch_w < 110
        and abs(ch.dist_px) < 50.0
    )
    return (0.0 <= ch.dist_px < 35.0) or narrow_self


def _replay_clip(
    clip_dir: Path,
    case_id: str,
    kind: str,
    detector: VisionDetector,
    bot_cfg: BotConfig,
    vision_cfg: VisionConfig,
    seed: int,
    *,
    death_cause: str = "",
    clip_trace: _ClipTrace | None = None,
) -> FaultCaseResult:
    frames_dir = clip_dir / "frames"
    paths = sorted(p for p in frames_dir.glob("*") if p.suffix.lower() in (".jpg", ".png"))
    indexed_frames = all(p.stem.isdecimal() for p in paths)
    if indexed_frames:
        frame_paths = {int(p.stem): p for p in reversed(paths)}
    else:
        frame_paths = dict(enumerate(paths))
    trace = _load_trace(clip_dir / "bot_trace.csv")
    if clip_trace is not None:
        clip_trace.recorded = trace
    indices = sorted(frame_paths.keys() | trace.keys())
    terminal_start = _recorded_terminal_start(trace) if kind != "event" else None
    confirmed_terminal_tail = False

    dt_default = 1.0 / max(20.0, float(bot_cfg.target_fps))
    guard = TerminalStateGuard(bot_cfg.target_fps)
    tracker = PerceptionTracker(bot_cfg, vision_cfg)
    policy = BotPolicy(bot_cfg, ref_player_x=vision_cfg.ref_player_x, rng=random.Random(seed))

    result = FaultCaseResult(case_id=case_id, kind=kind, frames=len(indices))
    prev_state = "IDLE"
    prev_down = False
    prev_t = -dt_default
    prev_idx = -1
    last_evade_t: float | None = None
    latest_cliff_edge_t: float | None = None
    evade_at_cliff_edge = False
    last_playing_t: float | None = None
    notes: list[str] = []

    for idx in indices:
        row = trace.get(idx, {})
        recorded_t = _finite_number(row.get("t"))
        use_recorded_t = recorded_t > prev_t
        t = recorded_t if use_recorded_t else prev_t + (idx - prev_idx) * dt_default
        if idx != prev_idx + 1:
            guard.interrupt()
        prev_t, prev_idx = t, idx

        img_path = frame_paths.get(idx)
        bgr = _read_bgr_image(img_path) if img_path is not None else None
        if bgr is None:
            result.skipped_frames += 1
            guard.interrupt()
            continue
        if (
            clip_trace is not None and indexed_frames and use_recorded_t and recorded_t >= 0
            and row.get("bot_state") and row.get("space_down") in ("0", "1")
        ):
            clip_trace.replay_times[idx] = recorded_t
        raw = detector.analyze(bgr)
        perc = guard.update(t, raw)
        ts = tracker.update(t, perc)
        dec = policy.step(ts)
        if clip_trace is not None and indexed_frames and use_recorded_t and recorded_t >= 0:
            clip_trace.replay[idx] = _ReplayFrame(
                ts.eff_feet_y, dec.reason, dec.desired_space_down, perc.hp_ratio, perc.is_rush, perc.is_transition,
            )

        # Old detectors sometimes labeled visible low HP as zero. Require a visual
        # terminal frame before using the original trace to label its slide-in suffix.
        visual_terminal = raw.state in (GameState.GAME_OVER_PENDING, GameState.SETTLEMENT)
        if visual_terminal and terminal_start is not None and idx >= terminal_start:
            confirmed_terminal_tail = True
        is_terminal = visual_terminal or confirmed_terminal_tail
        if is_terminal:
            result.terminal_frames += 1
            result.terminal_input_frames += int(dec.desired_space_down)
            result.legacy_terminal_input_frames += int(row.get("space_down") == "1")
        if is_terminal or perc.state != GameState.PLAYING or perc.is_transition:
            prev_state, prev_down = dec.state, dec.desired_space_down
            continue

        last_playing_t = t
        if dec.desired_space_down and not prev_down and dec.state in ("JUMP_TAP", "GRAPPLING"):
            last_evade_t = t

        # 1. Check narrow interior false cliffs in normal mode
        if not perc.is_rush:
            for c in perc.cliffs:
                if (
                    c.x1 > (vision_cfg.playfield_x1 + 4)
                    and c.x2 < (vision_cfg.playfield_x2 - 4)
                    and (c.x2 - c.x1) < 75
                ):
                    result.false_interior_cliffs += 1

        # 2. Check grappling when a leaked self-bleed chandelier is present or no valid >=35px target exists
        if dec.state == "GRAPPLING" and prev_state != "GRAPPLING":
            if clip_trace is not None and dec.desired_space_down and not prev_down:
                clip_trace.grapple_starts.append(idx)
            leaked_self = (
                ts.eff_feet_y is not None
                and ts.eff_feet_y < 395.0
                and any(
                    ch.bbox.x1 > (vision_cfg.playfield_x1 + 8)
                    and (ch.bbox.x2 - ch.bbox.x1) < 110
                    and abs(ch.dist_px) < 50.0
                    for ch in ts.valid_chandeliers
                )
            )
            has_real_target = any(
                not _is_self_chandelier(ch, vision_cfg, ts.eff_feet_y) and ch.dist_px >= 35.0
                for ch in ts.valid_chandeliers
            )
            if leaked_self or not has_real_target:
                result.self_chandelier_grapples += 1

        # 3. Track approaching real cliff on ground (for fell_in_cliff runs)
        if (
            not perc.is_rush
            and perc.player.detected
            and perc.has_ground_under_player
            and ts.eff_feet_y is not None
            and ts.eff_feet_y >= (vision_cfg.floor_surface_y - 67.0)
            and perc.next_cliff_dist_px is not None
            and 0.0 <= perc.next_cliff_dist_px <= 55.0
        ):
            latest_cliff_edge_t = t
            evade_at_cliff_edge = last_evade_t is not None and (t - last_evade_t) <= 0.25

        # 4. Catch ground-jump commands emitted while clearly airborne (burns mid-air grapple charge)
        if (
            dec.state == "JUMP_TAP"
            and prev_state == "IDLE"
            and dec.reason in ("jump_rush_chandelier", "jump_rush_coins", "jump_for_chandelier", "jump_obstacle", "jump_cliff")
            and not ts.grounded
            and ts.eff_feet_y is not None
            and ts.eff_feet_y < 470.0
        ):
            result.midair_jump_taps += 1

        # 5. Track RUSH floor-band groundedness & action count (detect running in place on RUSH floor)
        if perc.is_rush:
            result.rush_frames += 1
            if ts.eff_feet_y is not None and ts.eff_feet_y >= (vision_cfg.floor_surface_y - 67.0):
                result.rush_floor_band_frames += 1
                if ts.grounded:
                    result.rush_grounded_frames += 1
            if dec.reason in ("jump_rush_chandelier", "jump_rush_coins", "grapple_chandelier"):
                result.rush_actions += 1

        prev_state, prev_down = dec.state, dec.desired_space_down

    if (
        kind == "death_tail"
        and death_cause.startswith("fell_in_cliff")
        and latest_cliff_edge_t is not None
        and last_playing_t is not None
        and (last_playing_t - latest_cliff_edge_t) <= 0.75
        and not evade_at_cliff_edge
    ):
        result.missed_cliff_jumps += 1
        notes.append(f"missed_cliff_jump(edge={latest_cliff_edge_t:.3f}s)")

    if result.rush_floor_band_frames >= 15:
        grounded_rate = result.rush_grounded_frames / result.rush_floor_band_frames
        if grounded_rate < 0.5 or (result.rush_floor_band_frames >= 30 and result.rush_actions == 0):
            result.rush_stuck = True
            notes.append(f"rush_stuck(grounded={grounded_rate:.0%},acts={result.rush_actions})")

    if result.self_chandelier_grapples > 0:
        notes.append(f"self_ch={result.self_chandelier_grapples}")
    if result.false_interior_cliffs > 0:
        notes.append(f"false_cliff={result.false_interior_cliffs}")
    if result.midair_jump_taps > 0:
        notes.append(f"midair_jump={result.midair_jump_taps}")
    if result.terminal_input_frames:
        notes.append(f"terminal_input={result.terminal_input_frames}")
    if not result.valid_frames:
        notes.append("no_valid_frames")
    if result.skipped_frames:
        notes.append(f"skipped_frames={result.skipped_frames}")
    result.note = ", ".join(notes) if notes else "ok"
    return result


def _read_meta(path: Path) -> dict:
    try:
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _recorded_events(meta: dict, kind: str) -> dict[str, dict]:
    events = meta.get("events")
    if not isinstance(events, list):
        return {}
    found = {}
    for entry in events:
        if not isinstance(entry, dict) or entry.get("kind") != kind:
            continue
        path = entry.get("dir")
        if isinstance(path, str) and re.fullmatch(rf"events/\d+-{kind}", path):
            found[path.split("/")[-1]] = entry
    return found


def _recorded_grapple_start(trace: dict[int, dict[str, str]], idx: int) -> bool:
    row = trace[idx]
    return (
        row.get("bot_state") == "GRAPPLING"
        and row.get("reason") == "grapple_chandelier"
        and row.get("space_down") == "1"
        and trace.get(idx - 1, {}).get("space_down") == "0"
    )


def _recorded_whiff_span(trace: dict[int, dict[str, str]], detail: object) -> tuple[int, int] | None:
    if not isinstance(detail, dict):
        return None
    hold_s = _finite_number(detail.get("hold_s"))
    if math.isnan(hold_s) or hold_s <= 0:
        return None
    feet_y = _finite_number(detail.get("feet_y"))
    prev_idx, prev_t = -1, -math.inf
    start_idx, start_t = None, math.nan
    matches = []
    for idx, row in sorted(trace.items()):
        t = _finite_number(row.get("t"))
        if idx != prev_idx + 1 or not t > prev_t:
            start_idx = None
        prev_idx, prev_t = idx, t
        held = row.get("bot_state") == "GRAPPLING" and row.get("space_down") == "1"
        released = row.get("reason") == "grapple_release" and row.get("space_down") == "0"
        if t >= 0 and _recorded_grapple_start(trace, idx):
            start_idx, start_t = idx, t
        # Event metadata holds millisecond-rounded durations. CSV times are recorded to microseconds.
        if (
            start_idx is not None and idx > start_idx and (held or released)
            and abs((t - start_t) - hold_s) <= 0.000501
            and (math.isnan(feet_y) or _finite_number(row.get("eff_y")) == feet_y)
        ):
            matches.append((start_idx, idx))
        if not held:
            start_idx = None
    return matches[0] if len(matches) == 1 else None


def _overlapping_start(event: _ClipTrace, tail: _ClipTrace, start: int, stop: int) -> int | None:
    # Each clip has its own time origin. Match the attempt's input trace and capture intervals.
    def attempt(trace: _ClipTrace, first: int) -> list[tuple]:
        rows = [trace.recorded.get(idx, {}) for idx in range(first, first + stop - start + 1)]
        origin = _finite_number(rows[0].get("t"))
        return [
            (_finite_number(row.get("t")) - origin, row.get("bot_state"), row.get("reason"), row.get("space_down"))
            for row in rows
        ]

    event_attempt = attempt(event, start)
    matches = [
        idx for idx in tail.recorded if _recorded_grapple_start(tail.recorded, idx) and all(
            abs(a[0] - b[0]) <= 0.000003 and a[1:] == b[1:]
            for a, b in zip(event_attempt, attempt(tail, idx))
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _compare_whiff(
    event_id: str, trace: _ClipTrace, source: Literal["event", "tail"], start: int, hold_frames: int
) -> WhiffComparison:
    # Use the observed hold span on either side of the original press.
    window = range(start - hold_frames, start + hold_frames + 1)
    launches = [idx for idx in trace.grapple_starts if idx in window]
    if not all(idx in trace.replay_times for idx in window) or len(launches) > 1:
        return WhiffComparison(event_id, "insufficient", source, start)
    if not launches:
        return WhiffComparison(event_id, "not_replayed", source, start)
    idx = launches[0]
    status = "earlier" if idx < start else "later" if idx > start else "same_frame"
    delta_ms = (trace.replay_times[idx] - trace.replay_times[start]) * 1000
    return WhiffComparison(event_id, status, source, start, idx, delta_ms)


def _recorded_whiff_pull(
    trace: dict[int, dict[str, str]], start: int, stop: int,
) -> WhiffPullEvidence | None:
    # Require a closing target and measured lift during one continuous hold.
    end = stop + 3
    if stop - start < 2:
        return None
    positions = []
    previous_t = None
    for idx in range(start, end + 1):
        row = trace.get(idx, {})
        t = _finite_number(row.get("t"))
        y = _finite_number(row.get("raw_y"))
        eff_y = _finite_number(row.get("eff_y"))
        if (
            not t >= 0 or (previous_t is not None and not 0 < t - previous_t <= 0.065)
            or row.get("game_state") != GameState.PLAYING.value
            or row.get("bot_state") != "GRAPPLING" or row.get("space_down") != "1"
            or row.get("is_rush") != "0" or row.get("is_transition") != "0"
            or row.get("player_detected") != "1" or not abs(y - eff_y) <= 5
            or row.get("grounded") != "0" or row.get("has_ground") != "0"
            or _finite_number(row.get("next_cliff")) != 0
        ):
            return None
        positions.append(y)
        previous_t = t

    if any(trace[idx].get("ch_count") != "1" for idx in range(stop - 2, end + 1)):
        return None
    before, closing, near = (_finite_number(trace[idx].get("next_ch_dist")) for idx in range(stop - 2, stop + 1))
    if not (before >= 60 and before > closing > near and 0 <= near <= 35):
        return None
    if any(trace[idx].get("next_ch_dist") != "" for idx in range(stop + 1, end + 1)):
        return None
    ascent = positions[-4:]
    lift_px = ascent[0] - ascent[-1]
    if lift_px < 60 or any(before - after < 5 for before, after in pairwise(ascent)):
        return None
    return WhiffPullEvidence(stop, end, lift_px)


def _diagnose_whiff(
    event_id: str, event: _ClipTrace, detail: object, tail: _ClipTrace | None
) -> WhiffComparison:
    span = _recorded_whiff_span(event.recorded, detail)
    if span is None:
        return WhiffComparison(event_id)
    start, stop = span
    pull = _recorded_whiff_pull(event.recorded, start, stop)
    event_comparison = _compare_whiff(event_id, event, "event", start, stop - start)
    if tail is not None and (tail_idx := _overlapping_start(event, tail, start, stop)) is not None:
        tail_comparison = _compare_whiff(event_id, tail, "tail", tail_idx, stop - start)
        if tail_comparison.status != "insufficient" or event_comparison.status == "insufficient":
            return replace(tail_comparison, pull=pull)
    return replace(event_comparison, pull=pull)


_ReleaseSignature = dict[int, tuple[float, tuple[str | None, ...]]]


def _release_comparisons(clips: list[tuple[str, _ClipTrace]]) -> list[ReleaseComparison]:
    # Clip indices and time origins differ. The relative capture times and live
    # observations around the same input edge survive copying into another clip.
    signatures: list[_ReleaseSignature] = []
    results = []
    for clip_id, clip in clips:
        for idx, row in sorted(clip.recorded.items()):
            if (
                row.get("reason") != "grapple_release" or row.get("space_down") != "0"
                or clip.recorded.get(idx - 1, {}).get("space_down") != "1"
            ):
                continue
            original_y = _finite_number(row.get("eff_y"))
            replay = clip.replay.get(idx)
            if not math.isfinite(original_y) or replay is None or replay.eff_y is None:
                continue
            if abs(replay.eff_y - original_y) < 100.0:
                continue
            origin = _finite_number(row.get("t"))
            signature = {}
            for offset in range(-2, 3):
                neighbor = clip.recorded.get(idx + offset, {})
                delta = _finite_number(neighbor.get("t")) - origin
                if math.isfinite(delta):
                    signature[offset] = delta, tuple(
                        neighbor.get(field) for field in ("reason", "space_down", "eff_y", "hp_ratio")
                    )
            if any(_same_release(signature, earlier) for earlier in signatures):
                continue
            signatures.append(signature)
            results.append(ReleaseComparison(clip_id, idx, original_y, replay.eff_y, replay.reason, replay.space_down))
    return results


def _same_release(first: _ReleaseSignature, second: _ReleaseSignature) -> bool:
    common = first.keys() & second.keys()
    return len(common) >= 3 and all(
        abs(first[offset][0] - second[offset][0]) <= 0.000003 and first[offset][1] == second[offset][1]
        for offset in common
    )


def _damage_mode(clip: _ClipTrace, idx: int) -> tuple[bool | None, bool | None]:
    row = clip.recorded[idx]
    replay = clip.replay.get(idx)
    rush = row.get("is_rush")
    transition = row.get("is_transition")
    return (
        rush == "1" if rush in ("0", "1") else replay.rush if replay is not None else None,
        transition == "1" if transition in ("0", "1") else replay.transition if replay is not None else None,
    )


def _diagnose_damage(event_id: str, clip: _ClipTrace, detail: object) -> DamageComparison:
    insufficient = DamageComparison(event_id)
    if not isinstance(detail, dict):
        return insufficient
    expected_before = _finite_number(detail.get("hp_before"))
    expected_after = _finite_number(detail.get("hp_after"))
    history: deque[tuple[float, float]] = deque()
    matches = []
    drops = 0
    prev_idx, prev_t = -1, -math.inf
    gap_t = -math.inf
    for idx, row in sorted(clip.recorded.items()):
        t = _finite_number(row.get("t"))
        hp = _finite_number(row.get("hp_ratio"))
        if idx != prev_idx + 1 or not 0 < t - prev_t <= RUSH_HP_CONFIRM_S:
            history.clear()
            drops = 0
        prev_idx, prev_t = idx, t
        rush, transition = _damage_mode(clip, idx)
        if math.isfinite(t) and (rush is None or transition is None):
            gap_t = t
        if (
            not math.isfinite(t) or not 0 <= hp <= 1 or rush or transition
            or row.get("game_state") not in (None, "", GameState.PLAYING.value)
        ):
            history.clear()
            drops = 0
            continue
        while history and t - history[0][0] > 0.25:
            history.popleft()
        baseline = max((value for _, value in history), default=hp)
        drops = drops + 1 if 0.08 <= baseline - hp <= 0.45 else 0
        history.append((t, hp))
        if drops == 2 and abs(baseline - expected_before) <= 0.0001 and abs(hp - expected_after) <= 0.0001:
            trough = recent_hp_trough(history)
            fill = find_rush_hp_fill(history, baseline, trough, gap_t)
            matches.append((idx, t, baseline, hp, trough, fill))
    if len(matches) != 1:
        return insufficient

    idx, start, baseline, hp, trough, fill = matches[0]
    frame = clip.replay.get(idx)
    evidence = DamageComparison(
        event_id, idx=idx, hp_before=baseline, hp_after=hp, replay_hp=frame.hp if frame else None,
        trough=trough,
    )
    stable = True
    prev_t = start
    for following in range(idx + 1, max(clip.recorded) + 1):
        row = clip.recorded.get(following)
        if row is None:
            break
        t = _finite_number(row.get("t"))
        current = _finite_number(row.get("hp_ratio"))
        if (
            not 0 < t - prev_t <= RUSH_HP_CONFIRM_S or not 0 <= current <= 1
            or row.get("game_state") not in (None, "", GameState.PLAYING.value)
        ):
            break
        prev_t = t
        rush, transition = _damage_mode(clip, following)
        if rush is None or transition is None:
            break
        elapsed = t - start
        if fill is not None:
            result = fill.observe(t, current, rush=rush, transition=transition)
            if result == "confirmed":
                return replace(evidence, status="rush_fill", rush_ms=elapsed * 1000)
            if result == "rejected":
                fill = None
        stable &= not rush and not transition and current <= hp + 0.03
        if stable and elapsed >= 0.12:
            return replace(evidence, status="sustained_drop")
        if fill is None and not stable:
            break
    return evidence


def evaluate_fault_bank(
    run_dirs: list[Path],
    bot_cfg: BotConfig,
    vision_cfg: VisionConfig,
    seed: int = 42,
) -> FaultEvalReport:
    """Evaluate current detector + tracker + policy across captured fault runs."""
    detector = VisionDetector(vision_cfg)
    report = FaultEvalReport(runs_scanned=len(run_dirs))

    for rdir in run_dirs:
        if not rdir.is_dir():
            report.cases.append(FaultCaseResult(rdir.name, "run", 0, note="missing_run_dir"))
            continue
        meta = _read_meta(rdir / "meta.json")
        death_cause = str(meta.get("death_cause") or "")
        whiff_events = _recorded_events(meta, "grapple_whiff")
        damage_events = _recorded_events(meta, "damage_hit")
        whiff_traces: dict[str, _ClipTrace] = {}
        release_traces: list[tuple[str, _ClipTrace]] = []

        before = len(report.cases)
        events_dir = rdir / "events"
        if events_dir.is_dir():
            for ev_dir in sorted(events_dir.iterdir()):
                if not ev_dir.is_dir() or ev_dir.name.partition("-")[2] not in (
                    "damage_hit", "grapple_whiff", "rush_entry",
                ):
                    continue
                event_id = f"{rdir.name}/{ev_dir.name}"
                trace = _ClipTrace()
                if ev_dir.name.endswith("-grapple_whiff"):
                    clip_meta = _read_meta(ev_dir / "meta.json")
                    whiff_events.setdefault(ev_dir.name, {}).update(clip_meta)
                    whiff_traces[ev_dir.name] = trace
                report.cases.append(_replay_clip(
                    ev_dir,
                    case_id=event_id,
                    kind="event",
                    detector=detector,
                    bot_cfg=bot_cfg,
                    vision_cfg=vision_cfg,
                    seed=seed,
                    clip_trace=trace,
                ))
                release_traces.append((event_id, trace))
                if ev_dir.name.endswith("-damage_hit"):
                    event = damage_events.pop(ev_dir.name, {})
                    event.update(_read_meta(ev_dir / "meta.json"))
                    detail = event.get("detail")
                    report.damage_comparisons.append(_diagnose_damage(event_id, trace, detail))
        report.damage_comparisons.extend(DamageComparison(f"{rdir.name}/{name}") for name in sorted(damage_events))

        tail = None
        if (rdir / "frames").is_dir() or (rdir / "bot_trace.csv").is_file():
            tail = _ClipTrace()
            tail_id = f"{rdir.name}/tail({death_cause or 'frames'})"
            report.cases.append(_replay_clip(
                rdir,
                case_id=tail_id,
                kind="death_tail" if death_cause else "rush_clip",
                detector=detector,
                bot_cfg=bot_cfg,
                vision_cfg=vision_cfg,
                seed=seed,
                death_cause=death_cause,
                clip_trace=tail,
            ))
            release_traces.insert(0, (tail_id, tail))
        report.release_comparisons.extend(_release_comparisons(release_traces))

        for name, event_meta in sorted(whiff_events.items()):
            event_id = f"{rdir.name}/{name}"
            event = whiff_traces.get(name)
            report.whiff_comparisons.append(
                _diagnose_whiff(event_id, event, event_meta.get("detail"), tail)
                if event is not None else WhiffComparison(event_id)
            )
        stats = meta.get("run_stats")
        if isinstance(stats, dict):
            count = stats.get("grapple_whiffs")
            if isinstance(count, int):
                report.whiffs_without_event += max(0, count - len(whiff_events))

        if len(report.cases) == before:
            report.cases.append(FaultCaseResult(rdir.name, "run", 0, note="no_clips"))

    return report


def discover_run_dirs(
    runs_root: Path, last_n: int | None = None, *, through: str | None = None
) -> list[Path]:
    """Select run directories through an inclusive run timestamp, then take the newest N."""
    if not runs_root.is_dir():
        return []
    dirs = sorted(p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith("run-"))
    if through is not None:
        dirs = [
            path for path in dirs
            if (match := re.fullmatch(r"run-(\d{8}-\d{6})(?:-\d+)?", path.name))
            and match[1] <= through
        ]
    if last_n is not None and last_n > 0:
        dirs = dirs[-last_n:]
    return dirs
