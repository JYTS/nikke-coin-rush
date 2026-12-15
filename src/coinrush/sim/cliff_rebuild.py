"""Read-only reconstruction of cliff geometry from retained capture frames."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import median

from coinrush.bot.cliff_forecast import CliffForecaster, _Frame, _pair_shifts
from coinrush.bot.config import BotConfig
from coinrush.bot.fault_eval import _load_trace, _read_bgr_image, discover_run_dirs
from coinrush.bot.lamp_layout import _LAMP_WIDTH, _MIN_LAMP_SPACING
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import CliffSegment, GameState

_MAX_FRAME_GAP = 0.12
_MAX_UNREGISTERED_S = 0.40
_POSITION_TOLERANCE = 22
_MIN_GAP_WIDTH = 75
_MIN_BANK_WIDTH = 55
_MAX_LAMPS = 8
_ASSUMED_SPACING = 455
_ASSUMED_LANDING_GAP = 220
_MARGIN = _LAMP_WIDTH / 2 + 8
_REASON_LABELS = {
    "no_clips": "缺少录制片段",
    "no_cliff": "未识别到可跟踪的崖段",
    "entry_truncated": "入崖沿在片段开头已裁切",
    "entry_motion_unconfirmed": "入崖沿缺少持续的位移和帧时间",
    "no_confirmed_lamp": "缺少完整形状和连续位移支持的灯心",
    "unverified_lamp_prefix": "首灯之前或实测灯之间有未核定的区域",
    "bank_geometry_conflict": "对岸与无地面观测或灯心冲突",
    "unsupported_lamp_count": "实测灯位已经超过八盏",
    "single_lamp_or_no_supported_ending": "已核定单灯或证据不足以补出至少两盏",
}


@dataclass(frozen=True)
class _Capture:
    path: Path
    us: int
    digest: bytes
    trace: dict[str, str]


def _number(value: str | None) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _read_clip(clip: Path, counters: Counter) -> list[_Capture]:
    paths = sorted(p for p in (clip / "frames").glob("*") if p.suffix.lower() in (".jpg", ".png"))
    if not paths:
        return []
    trace = _load_trace(clip / "bot_trace.csv")
    timing = _load_trace(clip / "frames.csv")
    by_index = ({int(p.stem): p for p in reversed(paths)} if all(p.stem.isdecimal() for p in paths)
                else dict(enumerate(paths)))
    captures = []
    for index in sorted(by_index.keys() | trace.keys() | timing.keys()):
        path = by_index.get(index)
        row = trace.get(index, {})
        frame_row = timing.get(index, {})
        t = _number(frame_row.get("t") or row.get("t"))
        if path is None or frame_row.get("skipped") or frame_row.get("foreground") == "0":
            counters["missing_or_skipped_frames"] += 1
            continue
        us = t * 1e6 if t is not None else math.nan
        if not math.isfinite(us) or us < 0 or (captures and us <= captures[-1].us + 2):
            counters["untimed_frames"] += 1
            continue
        try:
            digest = hashlib.blake2b(path.read_bytes(), digest_size=16).digest()
        except OSError:
            counters["missing_or_skipped_frames"] += 1
            continue
        captures.append(_Capture(path, round(us), digest, row))
    return captures


def _alignment(
    left: dict[bytes, int], right: dict[bytes, int],
) -> int | None:
    shifts = Counter(left[digest] - right[digest] for digest in left.keys() & right.keys())
    if not shifts:
        return None
    # Rebased six-decimal CSV clocks can disagree by a microsecond for the same image.
    by_support = [(sum(shifts[shift + delta] for delta in range(-2, 3)), count, shift)
                  for shift, count in shifts.items()]
    support, _, shift = max(by_support)
    if support < 2 or any(count >= support and abs(other - shift) > 2 for count, _, other in by_support):
        return None
    return shift


def _unique_hashes(captures: list[_Capture]) -> dict[bytes, int]:
    counts = Counter(frame.digest for frame in captures)
    return {frame.digest: frame.us for frame in captures if counts[frame.digest] == 1}


def _timelines(clips: dict[str, list[_Capture]], counters: Counter) -> list[list[tuple[_Capture, set[str]]]]:
    hashes = {name: _unique_hashes(frames) for name, frames in clips.items()}
    unplaced = dict.fromkeys(clips)
    timelines = []
    while unplaced:
        start = next(iter(unplaced))
        unplaced.pop(start)
        positions = {start: 0}
        pending = deque([start])
        while pending:
            anchor = pending.popleft()
            for name in list(unplaced):
                shift = _alignment(hashes[anchor], hashes[name])
                if shift is not None:
                    positions[name] = positions[anchor] + shift
                    pending.append(name)
                    unplaced.pop(name)
                    counters["overlapping_clips"] += 1
        ordered = sorted(
            ((offset + frame.us, name, frame) for name, offset in positions.items() for frame in clips[name]),
            key=lambda item: (item[0], item[1]),
        )
        merged: list[tuple[_Capture, set[str]]] = []
        for us, name, frame in ordered:
            if merged and us - merged[-1][0].us <= 8:
                old, sources = merged[-1]
                if old.digest == frame.digest:
                    sources.add(name)
                    counters["duplicate_frames"] += 1
                    if (name == "tail" and len(frame.trace) >= len(old.trace)) or not old.trace:
                        merged[-1] = (replace(frame, us=old.us), sources)
                else:
                    # Different images with near-identical aligned timestamps have no ordering.
                    counters["conflicting_frame_times"] += 1
                    merged[-1] = (replace(old, trace={**old.trace, "alignment_conflict": "1"}), sources)
                continue
            merged.append((replace(frame, us=us), {name}))
        timelines.append(merged)
    return timelines


@dataclass
class _Registration:
    history: deque[tuple[_Frame, float]] = field(default_factory=lambda: deque(maxlen=12))
    last_visual_t: float | None = None
    rate: float | None = None

    def place(self, now: _Frame, trace_rate: float | None) -> float | None:
        if not self.history:
            self.history.append((now, 0.0))
            self.last_visual_t = now.t
            return 0.0
        before, at = self.history[-1]
        dt = now.t - before.t
        rate = self.rate or trace_rate
        candidates = []
        for old, position in self.history:
            age = now.t - old.t
            if not 0.024 <= age <= 0.17:
                continue
            target = (at - position) + (rate * dt if rate else 0)
            for shift, sources in _pair_shifts(old, now):
                weight = 3 if "floor" in sources else 2 if "lamp" in sources else 1
                if ((rate is None and "floor" in sources)
                        or (rate is not None and abs(shift - target) <= 9 + 150 * dt)):
                    candidates.append((position + shift, weight, (shift / age), old.t))
        chosen = None
        if candidates:
            # Count each temporal baseline once, even when a coin grid has aliases.
            def rank(candidate):
                x, weight, _, _ = candidate
                peers = {old_t for pos, _, _, old_t in candidates if abs(pos - x) <= 5}
                return (weight >= 2, len(peers), weight, -abs(x - at - (rate or 0) * dt))

            chosen = max(candidates, key=rank)
            if chosen[1] == 1 and rank(chosen)[1] < 2:
                chosen = None
        if chosen is not None:
            x, _, speed, _ = chosen
            if x > at - 8:
                self.rate = speed if rate is None else 0.7 * rate + 0.3 * speed
                self.last_visual_t = now.t
                self.history.append((now, x))
                return x
        # At high capture rates the first usable temporal baseline takes
        # several frames. Keep those frames while the entrance is still visible.
        if rate is None and now.t - self.history[0][0].t < 0.065:
            self.history.append((now, at))
            return at
        if (rate is None or self.last_visual_t is None
                or now.t - self.last_visual_t > _MAX_UNREGISTERED_S):
            return None
        x = at + (trace_rate or rate) * dt
        self.history.append((now, x))
        return x


@dataclass
class _Track:
    points: list[tuple[float, float, float, bool]] = field(default_factory=list)

    @property
    def full_points(self) -> list[float]:
        return [x for _, x, _, full in self.points if full]

    @property
    def position(self) -> float:
        return median(self.full_points or [x for _, x, _, _ in self.points])

    @property
    def confirmed(self) -> bool:
        return (len(self.points) >= 3 and len(self.full_points) >= 2
                and self.points[0][2] - self.points[-1][2] >= 18
                and self.points[-1][0] - self.points[0][0] >= 0.04)


def _union(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    joined: list[tuple[float, float]] = []
    for lo, hi in sorted(spans):
        if joined and lo <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(hi, joined[-1][1]))
        else:
            joined.append((lo, hi))
    return joined


@dataclass
class _Scene:
    start_t: float
    origin: float
    entry_visible: bool
    clips: set[str] = field(default_factory=set)
    entry: list[tuple[float, float]] = field(default_factory=list)
    intervals: list[float] = field(default_factory=list)
    tracks: list[_Track] = field(default_factory=list)
    coverage: list[tuple[float, float]] = field(default_factory=list)
    previous_view: list[tuple[float, float]] = field(default_factory=list)
    bank_points: list[float] = field(default_factory=list)
    bank_candidate: list[tuple[float, int, float]] = field(default_factory=list)
    bank_conflict: bool = False
    void_to: float = 0.0
    edge_adjustment: float = 0.0
    cropped_bank_frames: int = 0
    character_occlusion_frames: int = 0
    cropped_lamp_candidates: int = 0
    last_t: float | None = None

    def observe(
        self, ts: TrackedState, geom: _Frame, gap: CliffSegment, travel: float,
        left: int, right: int, ref: int, clips: set[str],
    ) -> None:
        t = ts.t
        self.clips.update(clips)
        if self.last_t is not None:
            self.intervals.append(t - self.last_t)
        self.last_t = t
        if self.entry_visible and gap.x1 > left + 3:
            self.entry.append((t, gap.x1))
            self.edge_adjustment = self.origin - gap.x1 - travel
        travel += self.edge_adjustment
        bank_x = None
        if gap.x2 >= right - 3:
            self.cropped_bank_frames += 1
            self.void_to = max(self.void_to, gap.x2 + travel)
        else:
            p = ts.perception
            floor_end = min((other.x1 for other in p.cliffs if other.x1 >= gap.x2), default=right)
            if floor_end - gap.x2 >= _MIN_BANK_WIDTH and not any(
                ob.bbox.x1 < gap.x2 + _MIN_BANK_WIDTH and ob.bbox.x2 > gap.x2 for ob in p.obstacles
            ):
                bank_x = gap.x2
        self.observe_bank(t, bank_x, travel)
        for lamp in geom.lamps:
            self.cropped_lamp_candidates += not lamp.full
            if lamp.left_clipped or not gap.x1 <= lamp.x < gap.x2:
                continue
            box = lamp.item.bbox
            x = lamp.x + travel
            found = min(self.tracks, key=lambda item: abs(item.position - x), default=None)
            if found is None or abs(found.position - x) > _POSITION_TOLERANCE:
                found = _Track()
                self.tracks.append(found)
            if found.points and found.points[-1][0] >= t:
                continue
            found.points.append((t, x, lamp.x, lamp.full))

        # Require consecutive views in which the entire lamp could be seen.
        # Regions obscured by the character or shield do not prove absence.
        player = ts.perception.player
        box = player.bbox
        a, b = left + _MARGIN, right - _MARGIN
        blockers = []
        if box is None:
            blockers.append((ref - 65 - _MARGIN, ref + 65 + _MARGIN))
        elif box.y1 < 356 + (24 if player.shielded else 8):
            pad = 24 if player.shielded else 8
            blockers.append((box.x1 - pad - _MARGIN, box.x2 + pad + _MARGIN))
        self.character_occlusion_frames += bool(blockers)
        view = []
        for low, high in blockers:
            if a < low:
                view.append((a + travel, min(b, low) + travel))
            a = max(a, high)
        if a < b:
            view.append((a + travel, b + travel))
        self.coverage = _union(self.coverage + [
            (max(lo, old_lo), min(hi, old_hi)) for lo, hi in view for old_lo, old_hi in self.previous_view
            if max(lo, old_lo) <= min(hi, old_hi)
        ])
        self.previous_view = view

    def observe_bank(self, t: float, x: int | None, travel: float) -> None:
        candidate = self.bank_candidate
        if x is None:
            candidate.clear()
            return
        position = x + travel
        if candidate:
            previous_t, previous_x, previous_position = candidate[-1]
            dt = t - previous_t
            if x == previous_x and 0 < dt <= 0.085:
                # Capture can outpace rendering. A repeated position supplies
                # no observation, but a short repeat does not break the track.
                return
            if not (0 < dt <= 0.085 and 0 < previous_x - x <= 1550 * dt + 8
                    and abs(previous_position - position) <= _POSITION_TOLERANCE):
                candidate.clear()
        candidate.append((t, x, position))
        if len(candidate) < 3 or candidate[0][1] - x < 18 or t - candidate[0][0] < 0.032:
            return
        current = median(value for _, _, value in candidate)
        if self.bank_points and abs(current - median(self.bank_points)) > _POSITION_TOLERANCE:
            self.bank_conflict = True
        elif not self.bank_points:
            self.bank_points.extend(value for _, _, value in candidate)
        else:
            self.bank_points.append(position)


def _approach_speed(entry: list[tuple[float, float]]) -> int | None:
    samples = [(x - other) / (bt - at) for i, (at, x) in enumerate(entry)
               for bt, other in entry[i + 1:] if 0.065 <= bt - at <= 0.25 and x > other]
    if len(entry) < 3 or len(samples) < 3:
        return None
    rate = median(samples)
    supported = [value for value in samples if abs(value - rate) <= 120]
    if len(supported) * 3 < len(samples) * 2 or not 160 <= rate <= 1550:
        return None
    return round(median(supported))


def _covers(spans: list[tuple[float, float]], lo: float, hi: float) -> bool:
    return hi < lo or any(start <= lo and end >= hi for start, end in spans)


def _next_unseen(position: int, spacing: int, coverage: list[tuple[float, float]]) -> int:
    candidate = position + spacing
    for lo, hi in coverage:
        if lo - _POSITION_TOLERANCE <= candidate <= hi + _POSITION_TOLERANCE:
            candidate = math.ceil(hi + _POSITION_TOLERANCE + 1)
    return candidate


def _estimate(scene: _Scene, identity: str, run_id: str, end_reason: str) -> tuple[list[dict], str | None]:
    if not scene.entry_visible:
        return [], "entry_truncated"
    speed = _approach_speed(scene.entry)
    if speed is None or len(scene.intervals) < 3:
        return [], "entry_motion_unconfirmed"
    fps = round(1 / median(scene.intervals))
    tracks = sorted(scene.tracks, key=lambda track: track.position)
    lamps = [track.position for track in tracks if track.confirmed and track.position > scene.origin]
    if not lamps:
        return [], "no_confirmed_lamp"
    if len(lamps) > _MAX_LAMPS:
        return [], "unsupported_lamp_count"
    if any(b - a < _MIN_LAMP_SPACING for a, b in pairwise(lamps)):
        return [], "unverified_lamp_prefix"
    coverage = scene.coverage
    uncertain = [track.position for track in tracks if not track.confirmed and len(track.points) >= 2
                 and all(abs(track.position - lamp) >= _MIN_LAMP_SPACING for lamp in lamps)]
    prefix_checks = [(scene.origin, lamps[0] - _MIN_LAMP_SPACING)] + [
        (a + _MIN_LAMP_SPACING, b - _MIN_LAMP_SPACING) for a, b in pairwise(lamps)]
    if any(not _covers(coverage, a, b) or any(a <= x <= b for x in uncertain) for a, b in prefix_checks):
        return [], "unverified_lamp_prefix"

    bank = round(median(scene.bank_points)) if len(scene.bank_points) >= 3 else None
    if bank is not None and (
        scene.bank_conflict or bank < scene.void_to - _POSITION_TOLERANCE or bank <= lamps[-1]
    ):
        return [], "bank_geometry_conflict"
    # A tight bank can prove the scene is complete even without a view for a
    # second center. Otherwise require coverage of all the remaining centers.
    last = lamps[-1]
    complete = (bank is not None and _covers(coverage, last + _MIN_LAMP_SPACING, bank)
                and not any(last < x < bank for x in uncertain))
    counts = [len(lamps)] if complete else sorted({
        max(2, len(lamps)), min(_MAX_LAMPS, len(lamps) + 1),
        min(_MAX_LAMPS, max(4, len(lamps) + 1)),
    })
    # A recurrent but unconfirmed later track is evidence against inventing a
    # different lamp beyond it. No search input can encode that unknown slot.
    if any(last < x and (bank is None or x < bank) for x in uncertain):
        return [], "unverified_lamp_prefix"
    measured = [round(x - lamps[0]) for x in lamps]
    spacing_samples = [b - a for a, b in pairwise(measured) if 280 <= b - a <= 620]
    spacing = round(median(spacing_samples)) if spacing_samples else _ASSUMED_SPACING
    results = []
    for count in counts:
        if count < 2:
            continue
        extended = measured.copy()
        while len(extended) < count:
            x = _next_unseen(round(lamps[0]) + extended[-1], spacing, coverage)
            extended.append(x - round(lamps[0]))
        last_x = round(lamps[0]) + extended[-1]
        if bank is not None and last_x >= bank:
            continue
        shore = bank if bank is not None else max(last_x + _ASSUMED_LANDING_GAP, math.ceil(scene.void_to) + 1)
        assumptions = {}
        if not complete:
            assumptions["additional_lamps"] = len(extended) - len(measured)
        if len(extended) > len(measured):
            assumptions["extension_spacing_px"] = spacing
            assumptions["spacing_basis"] = "observed_intervals" if spacing_samples else "synthetic_route_reference"
        if bank is None:
            assumptions["landing_gap_reference_px"] = _ASSUMED_LANDING_GAP
        results.append({
            "name": f"{identity}-{count}lamps", "first_lead_px": max(1, round(lamps[0] - scene.origin)),
            "offsets_px": extended, "fps": fps, "speed_px_s": speed, "landing_gap_px": shore - last_x,
            "observed_count": len(measured), "bank_observed": bank is not None,
            "run_id": run_id, "clip": "tail" if "tail" in scene.clips else min(scene.clips),
            "clips": sorted(scene.clips), "geometry": "complete" if complete else "partial",
            "assumptions": assumptions, "end_reason": end_reason,
            "observed_void_to_px": max(0, round(scene.void_to - lamps[0])),
            "evidence": {
                "entry_edge_frames": len(scene.entry),
                "bank_frames": len(scene.bank_points),
                "cropped_bank_frames": scene.cropped_bank_frames,
                "cropped_lamp_candidates": scene.cropped_lamp_candidates,
                "possible_character_occlusion_frames": scene.character_occlusion_frames,
            },
        })
    return results, None if results else "single_lamp_or_no_supported_ending"


def _identifier(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)[:64] or "recording"


def _replay(
    timeline: list[tuple[_Capture, set[str]]], detector: VisionDetector, vision: VisionConfig,
    bot: BotConfig, report: dict, counters: Counter, run_id: str, run_key: str, scene_number: int,
) -> int:
    tracker = PerceptionTracker(bot, vision)
    forecaster = CliffForecaster(vision.ref_player_x, playfield_x1=vision.playfield_x1)
    registration = _Registration()
    left, ref = vision.playfield_x1 + 4, vision.ref_player_x
    scene: _Scene | None = None
    prev_t: float | None = None

    def finish(reason: str) -> None:
        nonlocal scene, scene_number
        if scene is None:
            return
        scene_number += 1
        identity = f"{run_key}-cliff{scene_number:02d}"
        cases, skipped = _estimate(scene, identity, run_id, reason)
        report["cases"].extend(cases)
        if skipped is not None:
            report["skipped"].append({
                "name": identity, "run_id": run_id, "clips": sorted(scene.clips), "reason": skipped,
                "end_reason": reason,
            })
        counters["cliffs"] += 1
        counters["observed_scenes"] += bool(cases)
        scene = None

    for frame, clips in timeline:
        t = frame.us / 1e6
        row = frame.trace
        bgr = _read_bgr_image(frame.path)
        if bgr is None or row.get("alignment_conflict"):
            counters["invalid_frames"] += 1
            finish("missing_or_conflicting_frame")
            tracker.reset()
            registration = _Registration()
            prev_t = None
            continue
        if prev_t is not None and t - prev_t > _MAX_FRAME_GAP:
            finish("frame_gap")
            tracker.reset()
            registration = _Registration()
        prev_t = t
        p = detector.analyze(bgr)
        counters["decoded_frames"] += 1
        if (p.state != GameState.PLAYING or p.is_transition or p.is_rush
                or row.get("is_rush") == "1" or row.get("is_transition") == "1"):
            finish("non_playing")
            tracker.reset()
            registration = _Registration()
            continue
        ts = tracker.update(t, p)
        right = ts.obstacle_right_limit_x
        geom = forecaster._observe_frame(ts, right)
        rate = _number(row.get("vx"))
        travel = registration.place(geom, rate if rate is not None and 160 <= rate <= 1550 else None)
        if travel is None:
            finish("unregistered_scroll")
            registration = _Registration()
            travel = registration.place(geom, None)
        gaps = [gap for gap in p.cliffs if gap.x2 - gap.x1 >= _MIN_GAP_WIDTH]
        if scene is not None:
            registered = travel + scene.edge_adjustment
            predicted = max(left, scene.origin - registered) if scene.entry_visible else left
            # A confirmed bank stops the old gap from attaching to a new one
            # after an intervening stretch of floor moves into view.
            far_edge = median(scene.bank_points) if len(scene.bank_points) >= 3 else None
            match = min((gap for gap in gaps if abs(gap.x1 - predicted) <= 40 and (
                far_edge is None or gap.x1 + registered < far_edge - 40
            )), key=lambda gap: abs(gap.x1 - predicted), default=None)
            if match is not None and t - scene.start_t <= 8:
                scene.observe(ts, geom, match, travel, left, right, ref, clips)
                continue
            scene.previous_view = []
            scene.bank_candidate.clear()
            if scene.last_t is not None and t - scene.last_t <= _MAX_FRAME_GAP:
                continue
            finish("cliff_left_view")
        gap = min((gap for gap in gaps if gap.x2 > ref), key=lambda item: item.x1, default=None)
        if gap is not None:
            visible = gap.x1 > left + 3
            scene = _Scene(t, gap.x1 + travel, visible)
            scene.observe(ts, geom, gap, travel, left, right, ref, clips)
    finish("clip_end")
    return scene_number


def rebuild_cliffs(run_dirs: list[Path], vision: VisionConfig, bot: BotConfig) -> dict:
    """Return versioned, deterministic search cases and evidence for retained clips."""
    counters: Counter = Counter()
    report = {"schema_version": 1, "experiment": "cliff-rebuild", "cases": [], "skipped": []}
    detector = VisionDetector(vision)
    names: Counter = Counter()
    paths = sorted({path.resolve(strict=True) for path in run_dirs})
    for run in paths:
        if not run.is_dir():
            raise ValueError(f"跑局路径须为目录 {run}")
        run_id = _identifier(run.name)
        names[run_id] += 1
        run_key = run_id if names[run_id] == 1 else f"{run_id}~{names[run_id]}"
        events = run / "events"
        clip_dirs = [("tail", run)]
        if events.is_dir():
            clip_dirs.extend((_identifier(path.name), path) for path in sorted(events.iterdir())
                             if path.is_dir() and re.fullmatch(r"\d+-[a-zA-Z0-9_.-]+", path.name))
        clips = {name: frames for name, path in clip_dirs if (frames := _read_clip(path, counters))}
        counters["clips"] += len(clips)
        scene_number = 0
        for timeline in _timelines(clips, counters):
            scene_number = _replay(timeline, detector, vision, bot, report, counters, run_id, run_key, scene_number)
        if not scene_number:
            report["skipped"].append({
                "run_id": run_id, "clips": sorted(clips), "reason": "no_cliff" if clips else "no_clips",
            })
    counters["runs"] = len(paths)
    counters["duplicate_run_arguments"] = len(run_dirs) - len(paths)
    counters["cases"] = len(report["cases"])
    counters["complete_cases"] = sum(case["geometry"] == "complete" for case in report["cases"])
    report["summary"] = dict(sorted(counters.items()))
    return report


def select_runs(recording_root: Path, run_dirs: list[Path], through: str | None) -> list[Path]:
    if through is not None:
        fmt = "%Y%m%d-%H%M%S"
        try:
            valid = datetime.strptime(through, fmt).strftime(fmt) == through
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("--through 格式必须为 YYYYMMDD-HHMMSS")
        if run_dirs:
            raise ValueError("--through 用于筛选录制目录，请省略位置参数")
    if run_dirs:
        return run_dirs
    return discover_run_dirs(recording_root / "runs", through=through)


def summarize(report: dict) -> str:
    summary = report["summary"]
    lines = [
        f"扫描 {summary['runs']} 局，重建 {summary.get('observed_scenes', 0)} 个崖段",
        f"输出 {summary['cases']} 个数值场景，其中完整实测 {summary['complete_cases']} 个",
    ]
    for reason, count in sorted(Counter(row["reason"] for row in report["skipped"]).items()):
        lines.append(f"  跳过 {count} 项 · {_REASON_LABELS[reason]}")
    return "\n".join(lines)
