"""In-memory pre-death flight recorder, death classifier, and run artifact writer."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError

import csv
import hashlib
import json
import logging
import math
import subprocess
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Sequence
from uuid import uuid4

import cv2
import numpy as np

from coinrush import __version__
from coinrush.bot.config import (
    LAMP_EXAMPLES_PER_ACTION,
    LAMP_EXAMPLE_TEXT_LIMIT,
    LAMP_PLANNING_LABELS,
    RUSH_PLANNING_LABELS,
)
from coinrush.bot.frame_timing import FrameIntervals
from coinrush.bot.lamp_flight import read_release_flight, release_flight_metrics
from coinrush.bot.policy import ActionDecision, _overlaps_rel
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.settlement import (
    OcrCandidates,
    SettlementResult,
    assess_ocr_candidates,
    assess_stored_values,
    parse_ocr_lines,
    read_settlement,
)
from coinrush.vision.types import FramePerception, GameState, PlayerState

logger = logging.getLogger(__name__)

_SCORE_FIELDS = ("distance_m", "coin_point", "total_score")
_CLIFF_CAUSES = {"fell_in_cliff", "fell_in_cliff_after_grapple"}
_KNOWN_CAUSES = _CLIFF_CAUSES | {
    "hp_drained", "hit_laser_hp_zero", "hit_table_hp_zero", "hit_obstacle_hp_zero",
}
_MIN_RUN_S = 10.0


@dataclass
class TraceEntry:
    t: float
    pf_bgr: np.ndarray
    perception: FramePerception
    ts: TrackedState
    decision: ActionDecision
    space_down: bool
    grab_ms: float = 0.0
    raw_player: PlayerState | None = None


@dataclass
class RecordedEvent:
    kind: str
    run_t: float
    detail: dict
    entries: list[TraceEntry]


class FlightRecorder:
    """Bounded ring buffer holding the last few seconds of playfield frames and bot trace."""

    def __init__(self, maxlen: int) -> None:
        self._buf: deque[TraceEntry] = deque(maxlen=max(1, min(260, int(maxlen))))

    def append(self, entry: TraceEntry) -> None:
        self._buf.append(entry)

    def snapshot(self) -> list[TraceEntry]:
        return list(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


def classify_death(entries: Sequence[TraceEntry], ref_player_x: int = 445) -> str:
    """Classify the likely cause of death from the tail of ``PLAYING`` entries."""
    playing = [e for e in entries if e.perception.state == GameState.PLAYING]
    if not playing:
        return "unknown"

    last = playing[-1]
    t_end = last.t
    last_hp = last.perception.hp_ratio if last.perception.hp_ratio is not None else 0.0
    recent_playing = [e for e in playing if (t_end - e.t) <= 0.35]
    hp_vals = [e.perception.hp_ratio for e in recent_playing if e.perception.hp_ratio is not None]
    max_hp_recent = max(hp_vals) if hp_vals else last_hp

    # Natural HP depletion while clearly airborne above obstacle height (y < 515) is hp_drained, not a cliff fall
    if (
        last_hp <= 0.02
        and max_hp_recent < 0.08
        and last.ts.eff_feet_y is not None
        and last.ts.eff_feet_y < 515.0
    ):
        return "hp_drained"

    cliff_recent = any(
        _overlaps_rel(c.x1, c.x2, ref_player_x, -45.0, 45.0)
        for e in playing
        if (t_end - e.t) <= 0.25
        for c in e.perception.cliffs
    )
    cliff_evidence = (
        (not last.perception.has_ground_under_player)
        or cliff_recent
        or (last_hp > 0.25)
    )
    if cliff_evidence:
        recent_grapple = any(
            e.decision.state == "GRAPPLING"
            for e in playing
            if (t_end - e.t) <= 1.20
        )
        return "fell_in_cliff_after_grapple" if recent_grapple else "fell_in_cliff"

    for e in reversed(recent_playing):
        for ob in e.perception.obstacles:
            if ob.kind == "laser" and _overlaps_rel(ob.bbox.x1, ob.bbox.x2, ref_player_x, -60.0, 55.0):
                return "hit_laser_hp_zero"
    for e in reversed(recent_playing):
        for ob in e.perception.obstacles:
            if ob.kind == "table" and _overlaps_rel(ob.bbox.x1, ob.bbox.x2, ref_player_x, -60.0, 55.0):
                return "hit_table_hp_zero"
    if (max_hp_recent - last_hp) >= 0.08 or last_hp > 0.08:
        return "hit_obstacle_hp_zero"
    if last_hp <= 0.08:
        return "hp_drained"
    return "unknown"


def _create_unique_run_dir(runs_root: Path) -> Path:
    runs_root.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("run-%Y%m%d-%H%M%S")
    suffix = 0
    while True:
        name = stem if suffix == 0 else f"{stem}-{suffix}"
        candidate = runs_root / name
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1


def _write_clip_bundle(
    clip_dir: Path,
    entries: Sequence[TraceEntry],
    vision_cfg: VisionConfig,
) -> None:
    """Write replay-compatible frames/, frames.csv, inputs.csv, and bot_trace.csv into ``clip_dir``."""
    frames_dir = clip_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    x1, x2 = vision_cfg.playfield_x1, vision_cfg.playfield_x2
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    t0 = entries[0].t if entries else 0.0

    with (
        (clip_dir / "frames.csv").open("w", encoding="utf-8", newline="") as f_fp,
        (clip_dir / "inputs.csv").open("w", encoding="utf-8", newline="") as i_fp,
        (clip_dir / "bot_trace.csv").open("w", encoding="utf-8", newline="") as b_fp,
    ):
        fw = csv.writer(f_fp)
        iw = csv.writer(i_fp)
        bw = csv.writer(b_fp)
        fw.writerow(["idx", "t", "grab_ms", "filename", "foreground", "client_w", "client_h", "skipped"])
        iw.writerow(["t", "device", "key", "event", "injected"])
        bw.writerow(
            [
                "idx",
                "t",
                "game_state",
                "vx",
                "eff_y",
                "grounded",
                "has_ground",
                "bot_state",
                "reason",
                "space_down",
                "hp_ratio",
                "next_cliff",
                "obs_count",
                "ch_count",
                "is_rush",
                "is_transition",
                "vy",
                "raw_y",
                "player_detected",
                "player_bbox",
                "next_ch_dist",
            ]
        )

        prev_down = False
        for idx, entry in enumerate(entries):
            rel_t = max(0.0, entry.t - t0)
            rel_name = f"frames/{idx:06d}.jpg"
            canvas[:, x1:x2] = entry.pf_bgr
            ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                (clip_dir / rel_name).write_bytes(buf.tobytes())
                fw.writerow([idx, f"{rel_t:.6f}", f"{entry.grab_ms:.2f}", rel_name, 1, 1280, 720, ""])
            else:
                fw.writerow([idx, f"{rel_t:.6f}", f"{entry.grab_ms:.2f}", "", 1, 1280, 720, "encode_failed"])

            if idx == 0 and entry.space_down:
                iw.writerow([f"{rel_t:.6f}", "keyboard", "space", "down", 1])
            elif entry.space_down != prev_down:
                ev_name = "down" if entry.space_down else "up"
                iw.writerow([f"{rel_t:.6f}", "keyboard", "space", ev_name, 1])
            prev_down = entry.space_down

            p = entry.perception
            player = entry.raw_player if entry.raw_player is not None else p.player
            bbox = player.bbox
            next_ch = min((ch.dist_px for ch in entry.ts.valid_chandeliers if ch.dist_px >= 0), default=None)
            bw.writerow(
                [
                    idx,
                    f"{rel_t:.6f}",
                    p.state.value,
                    f"{entry.ts.vx_px_s:.1f}",
                    f"{entry.ts.eff_feet_y:.1f}" if entry.ts.eff_feet_y is not None else "",
                    int(entry.ts.grounded),
                    int(p.has_ground_under_player),
                    entry.decision.state,
                    entry.decision.reason,
                    int(entry.space_down),
                    f"{p.hp_ratio:.4f}" if p.hp_ratio is not None else "",
                    f"{p.next_cliff_dist_px:.1f}" if p.next_cliff_dist_px is not None else "",
                    len(p.obstacles),
                    len(entry.ts.valid_chandeliers),
                    int(p.is_rush),
                    int(p.is_transition),
                    f"{entry.ts.vy_px_s:.1f}",
                    f"{player.feet_y:.1f}" if player.feet_y is not None else "",
                    int(player.detected),
                    f"{bbox.x1} {bbox.y1} {bbox.x2} {bbox.y2}" if bbox is not None else "",
                    f"{next_ch:.1f}" if next_ch is not None else "",
                ]
            )


@lru_cache(maxsize=1)
def _code_version() -> dict:
    """Identify the checkout and the source contents, including local edits."""
    package = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "-C", str(package), "rev-parse", "--verify", "HEAD"],
            capture_output=True, text=True, timeout=2, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        commit = result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        commit = None

    source = hashlib.sha256()
    try:
        for file in sorted(package.rglob("*.py")):
            source.update(file.relative_to(package).as_posix().encode("utf-8") + b"\\0")
            source.update(hashlib.sha256(file.read_bytes()).digest())
        fingerprint = source.hexdigest()
    except OSError:
        fingerprint = None
    return {"app_version": __version__, "git_commit": commit, "source_sha256": fingerprint}


def _settlement_data(settlement: SettlementResult) -> dict:
    values = {field: getattr(settlement, field) for field in _SCORE_FIELDS}
    raw = settlement.raw_values if settlement.raw_values is not None else tuple(values.values())
    return {
        **values,
        "gold_coins": settlement.gold_coins,
        "silver_coins": settlement.silver_coins,
        "ocr_candidates": (
            {field: list(candidates) for field, candidates in zip(_SCORE_FIELDS, settlement.ocr_candidates)}
            if settlement.ocr_candidates is not None else None
        ),
        "raw_values": dict(zip(_SCORE_FIELDS, raw)),
        "raw_lines": list(settlement.raw_lines),
        "confidence": settlement.confidence,
        "review_reasons": list(settlement.review_reasons),
    }


def _completion(stats: dict, settlement: SettlementResult) -> dict:
    issues: list[str] = []
    if stats.get("guarded_settlement_complete") is False:
        issues.append("guarded_settlement_interrupted")
    duration = _nonnegative_number(stats.get("duration_s"))
    frames = _opt_int(stats.get("frames"))
    start = stats.get("start_observed")
    distance = settlement.distance_m
    if duration is None or frames is None:
        issues.append("missing_timing")
    if frames is not None and frames < 2:
        issues.append("insufficient_frames")
    if duration is not None and duration < _MIN_RUN_S:
        issues.append("short_run")
    # Typical historical runs average 13–22 m/s; this deliberately wider bound
    # only flags disproportionate runs where a start may have been missed.
    if start is False or (
        duration is not None and distance is not None and distance > duration * 50 + 100
    ):
        issues.append("suspected_midrun_takeover")
    if start is not True and (
        distance is None or any(
            issue in settlement.review_reasons for issue in
            ("ambiguous_field_rows", "conflicting_distance_or_coin", "conflicting_ocr_row",
             "missing_ocr_evidence")
        )
    ):
        issues.append("missing_start_evidence")
    status = "review" if issues else "observed" if start is True else "inferred"
    return {"status": status, "review_reasons": issues}


def is_trusted_settlement(stats: dict, settlement: SettlementResult) -> bool:
    return _completion(stats, settlement)["status"] in ("observed", "inferred") and settlement.confidence == "consistent"


def _csv_only_meta(out_root: Path, timestamp: str) -> Path:
    key = hashlib.sha256(timestamp.encode("utf-8")).hexdigest()
    return out_root / "run-details" / f"{key}.json"


def _write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def save_pickup_observation(out_root: Path, reason: str, evidence: dict) -> None:
    save_run_observation(out_root, reason, {"pickup_evidence": evidence})


def save_run_observation(out_root: Path, reason: str, stats: dict) -> None:
    """Persist observations from an unfinished run without indexing it as settled."""
    directory = out_root / "run-observations"
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = directory / f"{now:%Y%m%dT%H%M%S%f}-{uuid4().hex}.json"
    pending = path.with_suffix(".tmp")
    try:
        _write_meta(pending, {
            "timestamp": now.isoformat(),
            "ended_by": reason,
            "run_stats": stats,
        })
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def save_settlement_image(out_root: Path, canvas: np.ndarray) -> Path:
    """Save guarded settlement evidence before OCR or report generation can fail."""
    ok, png = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError("无法编码结算画面")
    run_dir = _create_unique_run_dir(Path(out_root) / "runs")
    (run_dir / "settlement.png").write_bytes(png.tobytes())
    return run_dir


def save_run_artifacts(
    out_root: Path,
    entries: Sequence[TraceEntry],
    settlement_canvas: np.ndarray | None,
    vision_cfg: VisionConfig,
    settlement: SettlementResult,
    death_cause: str,
    run_stats: dict,
    save_clip: bool = True,
    save_csv: bool = True,
    events: Sequence[RecordedEvent] = (),
    *,
    settlement_dir: Path | None = None,
) -> Path | None:
    """Save replayable pre-death clip, event clips, and/or append a row to ``runs.csv``."""
    out_root = Path(out_root)
    run_dir = settlement_dir
    if not (save_clip or save_csv or run_dir is not None):
        return None

    config_snapshot = run_stats.get("config_snapshot")
    config_fingerprint = None
    if isinstance(config_snapshot, dict):
        canonical = json.dumps(
            config_snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )
        config_fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    meta = {
        "app_version": __version__,
        "out_size": [1280, 720],
        "normalized": True,
        "death_cause": death_cause,
        "settlement": _settlement_data(settlement),
        "completion": _completion(run_stats, settlement),
        "code_version": _code_version(),
        "config_sha256": config_fingerprint,
        "run_stats": run_stats,
        "events": [],
    }

    if not save_csv and (settlement_dir is not None or (save_clip and "frame_timing" in run_stats)):
        meta["clip_only_timestamp"] = datetime.now(timezone.utc).isoformat()
    if save_clip and run_dir is None:
        run_dir = _create_unique_run_dir(out_root / "runs")

    if save_clip and run_dir is not None:
        _write_clip_bundle(run_dir, entries, vision_cfg)

        event_summaries: list[dict] = []
        for i, ev in enumerate(events):
            ev_rel = f"events/{i:02d}-{ev.kind}"
            ev_dir = run_dir / ev_rel
            _write_clip_bundle(ev_dir, ev.entries, vision_cfg)
            ev_meta = {
                "app_version": __version__,
                "out_size": [1280, 720],
                "normalized": True,
                "event_kind": ev.kind,
                "run_t": round(float(ev.run_t), 3),
                "detail": ev.detail,
            }
            (ev_dir / "meta.json").write_text(
                json.dumps(ev_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            event_summaries.append(
                {
                    "kind": ev.kind,
                    "run_t": round(float(ev.run_t), 3),
                    "dir": ev_rel,
                    "detail": ev.detail,
                }
            )

        if settlement_canvas is not None and settlement_dir is None:
            ok_s, buf_s = cv2.imencode(".png", settlement_canvas)
            if ok_s:
                (run_dir / "settlement.png").write_bytes(buf_s.tobytes())

        meta["events"] = event_summaries

    if run_dir is not None:
        _write_meta(run_dir / "meta.json", meta)

    if save_csv:
        out_root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).isoformat()
        if run_dir is None:
            # Keep the legacy CSV layout even for installations without clips.
            (out_root / "run-details").mkdir(exist_ok=True)
            while True:
                try:
                    with _csv_only_meta(out_root, timestamp).open("x", encoding="utf-8") as detail:
                        json.dump(meta, detail, ensure_ascii=False, indent=2)
                    break
                except FileExistsError:
                    timestamp = datetime.now(timezone.utc).isoformat()
        csv_path = out_root / "runs.csv"
        need_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            if need_header:
                writer.writerow(
                    [
                        "timestamp",
                        "run_dir",
                        "distance_m",
                        "coin_point",
                        "total_score",
                        "death_cause",
                        "duration_s",
                        "frames",
                        "jumps",
                        "grapples",
                        "max_vx",
                        "avg_grab_ms",
                        "avg_infer_ms",
                    ]
                )
            rel_dir = ""
            if run_dir is not None:
                try:
                    rel_dir = str(run_dir.relative_to(out_root))
                except ValueError:
                    rel_dir = str(run_dir)
            writer.writerow(
                [
                    timestamp,
                    rel_dir,
                    "" if settlement.distance_m is None else settlement.distance_m,
                    "" if settlement.coin_point is None else settlement.coin_point,
                    settlement.total_score if (
                        settlement.confidence == "consistent" and run_stats.get("guarded_score_status") != "review"
                    ) else "",
                    death_cause,
                    f"{float(run_stats.get('duration_s', 0.0)):.2f}",
                    int(run_stats.get("frames", 0)),
                    int(run_stats.get("jumps", 0)),
                    int(run_stats.get("grapples", 0)),
                    f"{float(run_stats.get('max_vx', 0.0)):.1f}",
                    f"{float(run_stats.get('avg_grab_ms', 0.0)):.2f}",
                    f"{float(run_stats.get('avg_infer_ms', 0.0)):.2f}",
                ]
            )

    return run_dir


def _opt_int(value: object) -> int | None:
    try:
        parsed = int(value) if isinstance(value, (int, str)) and not isinstance(value, bool) else -1
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _finite_number(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _nonnegative_number(value: object) -> float | None:
    parsed = _finite_number(value)
    return parsed if parsed is not None and parsed >= 0 else None


def _read_meta(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _stored_ocr_candidates(data: object) -> OcrCandidates | None:
    if not isinstance(data, dict):
        return None
    fields = tuple(data.get(field) for field in _SCORE_FIELDS)
    if not all(isinstance(options, list) and all(type(n) is int and n >= 0 for n in options)
               for options in fields):
        return None
    distances, coins, scores = fields
    return tuple(distances), tuple(coins), tuple(scores)


def _trace_timing(run_dir: Path, stats: dict) -> dict | None:
    config = stats.get("config_snapshot")
    bot = config.get("bot") if isinstance(config, dict) else None
    target_fps = _opt_int(bot.get("target_fps")) if isinstance(bot, dict) else None
    intervals = FrameIntervals(target_fps)
    previous_idx = None
    try:
        with (run_dir / "bot_trace.csv").open(encoding="utf-8-sig", newline="") as fp:
            for row in csv.DictReader(fp):
                idx = _opt_int(row.get("idx"))
                timestamp = _nonnegative_number(row.get("t"))
                if idx is None or timestamp is None or row.get("game_state") != GameState.PLAYING.value:
                    intervals.break_sequence()
                    previous_idx = None
                    continue
                if previous_idx is None or idx != previous_idx + 1:
                    intervals.break_sequence()
                intervals.observe(timestamp)
                previous_idx = idx
    except (OSError, ValueError, csv.Error):
        return None
    summary = intervals.summary()
    if summary["frame_interval_ms"] is None:
        return None
    return {
        "source": "terminal_trace",
        **summary,
        "grab_ms": None,
        "infer_ms": None,
        "decision_to_input_ms": None,
    }


def _pickup_evidence(meta: dict, stats: dict) -> dict:
    evidence = stats.get("pickup_evidence")
    if isinstance(evidence, dict):
        return evidence
    events = meta.get("events")
    starts = {
        t for event in events if isinstance(event, dict) and event.get("kind") == "rush_entry"
        and (t := _nonnegative_number(event.get("run_t"))) is not None
    } if isinstance(events, list) else set()
    return {
        "source": "historical_rush_entry" if starts else "unavailable",
        "items": None,
        "tracks": None,
        "rush": {
            "reported_entry_count": _opt_int(stats.get("rush_entries")),
            "observed_entry_count": len(starts) if starts else None,
            "omitted_rounds": None,
            "rounds": [
                {"start_s": t, "end_s": None, "duration_s": None, "delta": None,
                 "unknown_reason": "historical_entry_only"}
                for t in sorted(starts)
            ],
        },
    }


def _lamp_evidence(stats: dict, *, include_flight: bool = False) -> dict | None:
    evidence = stats.get("lamp_evidence")
    if not isinstance(evidence, dict):
        return None
    version = evidence.get("schema_version")
    if type(version) is not int or version != 1:
        return None
    encounters = evidence.get("encounters")
    if not isinstance(encounters, list) or any(
        not isinstance(entry, dict) or entry.get("kind") not in ("cliff", "laser") for entry in encounters
    ):
        return None
    if include_flight:
        evidence = evidence.copy()
        if "release_flight" in evidence:
            evidence["release_flight"] = read_release_flight(evidence["release_flight"])
        if "planning" in evidence:
            evidence["planning"] = _lamp_planning(evidence, brief=False)
    return evidence


def lamp_encounter_counts(encounters: list[dict]) -> dict[str, int]:
    """Summarize predictions, observations and crossing outcomes independently."""
    predicted = [entry for entry in encounters if entry.get("prediction") == "multi"]
    verifiable = [entry for entry in predicted if not entry.get("first_lamp_conflict")]
    crossed = sum(entry.get("outcome") == "crossed" for entry in encounters)
    return {
        "encounters": len(encounters),
        "predicted_multi": len(predicted),
        "observed_multi": sum(entry.get("observed") == "multi" for entry in encounters),
        "matched_multi": sum(entry.get("observed") == "multi" for entry in verifiable),
        "predicted_multi_observed_single": sum(entry.get("observed") == "single" for entry in verifiable),
        "crossed": crossed,
        "unconfirmed": len(encounters) - crossed,
        "interrupted": sum(entry.get("outcome") == "interrupted" for entry in encounters),
    }


def lamp_omitted_encounters(evidence: dict) -> int:
    count = evidence.get("omitted_encounters")
    return count if type(count) is int and count > 0 else 0


def _lamp_counts(evidence: dict | None) -> dict[str, int] | None:
    if evidence is None or evidence.get("observer_failed"):
        return None
    return {
        **lamp_encounter_counts(evidence["encounters"]),
        "omitted_encounters": lamp_omitted_encounters(evidence),
    }


CLIFF_ACTIONS = ("jump", "hook", "wait", "release")
CLIFF_EXAMPLES_PER_KIND = 3
_CLIFF_ACTION_LABELS = {
    "jump": "起跳", "hook": "出钩", "wait": "等待", "release": "松钩", "baseline": "沿用原策略",
}
_CLIFF_ROUTE_LABELS = {"laser_relay": "连续激光接灯", "falling_relay": "急坠接力"}
_CLIFF_REASON_LABELS = {
    "falling_relay_last_window": "确认最后出钩窗口",
    "falling_relay_recheck_drop": "下落测量突变，等一帧复核远灯",
    "falling_relay_rechecked_hook": "复核下一帧后确认出钩",
    "falling_relay_descent_wait": "连续快速下落，等待远灯进入接触窗口",
    "falling_relay_descent_hook": "复核当前灯框后确认急坠出钩",
    "falling_relay_uncertain": "裁边灯的出钩证据不足",
    "rolling_shore_release": "沿滚动规划提前松钩到岸",
    "historical_hook_wait": "在已确认的出钩窗口内延后一帧",
}
_CLIFF_BLOCK_LABELS = {
    "focus_lost": "失焦", "paused": "暂停", "stopped": "停止", "batch_stopped": "批次停止",
    "input_failed": "发送失败", "release_failed": "松键失败", "space_held": "SPACE 仍处于按下状态",
}


def cliff_landing_fields(bank_px: object, margin_px: object, samples: object) -> dict:
    """Normalize optional evidence without treating a missing reading as zero."""
    bank = _nonnegative_number(bank_px) if type(bank_px) in (int, float) else None
    margin = _finite_number(margin_px) if type(margin_px) in (int, float) else None
    # Ordinary plans default to zero samples. A zero on a recorded landing
    # assessment represents the short descent fallback without a fitted arc.
    count = samples if type(samples) is int and samples >= 0 else None
    if count == 0 and bank is None and margin is None:
        count = None
    return {"landing_bank_px": bank, "landing_margin_px": margin, "flight_samples": count}


def _cliff_planning(raw: object, *, brief: bool) -> dict | None:
    if not isinstance(raw, dict):
        return None
    actions = raw.get("actions")
    reported_actions = tuple(action for action in CLIFF_ACTIONS
                             if action != "release" or isinstance(actions, dict) and action in actions)
    counts = None
    if isinstance(actions, dict):
        counts = {}
        for action in reported_actions:
            entry = actions.get(action)
            counts[action] = {
                key: _opt_int(entry.get(key)) if isinstance(entry, dict) else None
                for key in ("suggested_frames", "suggested_episodes", "executed")
            }

    def outcome_counts(key: str, actions: tuple[str, ...]) -> dict | None:
        values = raw.get(key)
        return {action: _opt_int(values.get(action)) for action in actions} if isinstance(values, dict) else None

    examples = []
    if isinstance(entries := raw.get("examples"), list):
        for entry in entries[:(3 * len(CLIFF_ACTIONS) + 3) * CLIFF_EXAMPLES_PER_KIND]:
            if not isinstance(entry, dict) or entry.get("action") not in (*CLIFF_ACTIONS, "baseline"):
                continue
            if not all(isinstance(entry.get(key), str) for key in ("route", "reason")):
                continue
            block = entry.get("blocked_by")
            baseline = entry.get("baseline_input")
            examples.append({
                "action": entry["action"],
                "route": entry["route"][:LAMP_EXAMPLE_TEXT_LIMIT],
                "reason": entry["reason"][:LAMP_EXAMPLE_TEXT_LIMIT],
                "executed": entry.get("executed") is True,
                "blocked_by": block if isinstance(block, str) and block in _CLIFF_BLOCK_LABELS else None,
                "baseline_input": baseline if baseline in ("jump", "hook") else None,
                "at_ms": _nonnegative_number(entry.get("at_ms")),
                **{key: _finite_number(entry.get(key)) for key in (
                    "target_px", "speed_px_s", "window_start_ms", "window_end_ms", "launch_delay_ms",
                )},
                "speed_trusted": entry.get("speed_trusted") if type(entry.get("speed_trusted")) is bool else None,
                "observed_lamps": _opt_int(entry.get("observed_lamps")),
                "template_support": _opt_int(entry.get("template_support")),
                **cliff_landing_fields(
                    entry.get("landing_bank_px"), entry.get("landing_margin_px"), entry.get("flight_samples"),
                ),
            })
    if brief:
        by_action: dict[tuple[str, bool], dict] = {}
        for entry in examples:
            key = (entry["baseline_input"] or entry["action"], entry["blocked_by"] is not None)
            previous = by_action.get(key)
            if previous is None or (entry["executed"], entry["landing_bank_px"] is not None) >= (
                previous["executed"], previous["landing_bank_px"] is not None,
            ):
                by_action[key] = entry
        examples = sorted(by_action.values(), key=lambda entry: entry["at_ms"] or 0)
    return {
        "actions": counts,
        "baseline_inputs": outcome_counts("baseline_inputs", ("jump", "hook")),
        "blocked": outcome_counts("blocked", reported_actions),
        "blocked_reasons": outcome_counts("blocked_reasons", tuple(_CLIFF_BLOCK_LABELS)),
        "planner_error_frames": _opt_int(raw.get("planner_error_frames")),
        "read_error_frames": _opt_int(raw.get("read_error_frames")),
        "examples": examples,
        "omitted_examples": _opt_int(raw.get("omitted_examples")),
    }


def _lamp_planning(evidence: dict | None, *, brief: bool) -> dict | None:
    planning = evidence.get("planning") if evidence is not None else None
    if not isinstance(planning, dict):
        return None
    version = planning.get("schema_version")
    if type(version) is not int or version != 1:
        return None
    mode, status = planning.get("mode"), planning.get("status")
    if not isinstance(mode, str) or mode not in LAMP_PLANNING_LABELS:
        return None
    if status not in ("off", "ready", "unavailable", "failed"):
        return None
    failure_reason = planning.get("failure_reason")
    examples = []
    raw = planning.get("examples")
    if isinstance(raw, list):
        for entry in raw[:2 * LAMP_EXAMPLES_PER_ACTION]:
            if not isinstance(entry, dict) or entry.get("action") not in ("baseline", "release"):
                continue
            if not all(isinstance(entry.get(key), str) for key in ("route", "reason")):
                continue
            examples.append({
                "action": entry["action"],
                "route": entry["route"][:LAMP_EXAMPLE_TEXT_LIMIT],
                "reason": entry["reason"][:LAMP_EXAMPLE_TEXT_LIMIT],
                **{key: _nonnegative_number(entry.get(key)) for key in (
                    "at_ms", "hold_ms", "target_px", "sent_at_ms", "sent_hold_ms",
                )},
            })
    if brief:
        examples = list({entry["action"]: entry for entry in examples}.values())
    result = {
        "schema_version": 1,
        "mode": mode,
        "status": status,
        "failure_reason": failure_reason if failure_reason in ("horizon_error", "policy_error") else None,
        "suggested_releases": _opt_int(planning.get("suggested_releases")),
        "sent_releases": _opt_int(planning.get("sent_releases")),
        "error_frames": _opt_int(planning.get("error_frames")),
        "examples": examples,
        "omitted_examples": _opt_int(planning.get("omitted_examples")),
    }
    if (cliff := _cliff_planning(planning.get("cliff"), brief=brief)) is not None:
        result["cliff"] = cliff
    return result


def lamp_planning_text(planning: dict | None) -> str:
    if planning is None:
        return "接灯记录未知"
    mode = LAMP_PLANNING_LABELS[planning["mode"]]
    status = {"unavailable": "（规划未启用）", "failed": "（降级前观测）"}.get(planning["status"], "")
    if planning.get("failure_reason") == "horizon_error":
        status = "（视野更新失败，已恢复原策略）"
    suggested, sent = ("未知" if planning[key] is None else f"{planning[key]} 次"
                       for key in ("suggested_releases", "sent_releases"))
    summary = f"接灯 {mode}{status} | 建议提前松手 {suggested} | 成功发送 {sent}"
    if failures := planning.get("error_frames"):
        summary += f" | 评估失败 {failures} 帧"
    return summary


def lamp_planning_example_text(example: dict) -> str:
    fields = [
        "建议提前松手" if example["action"] == "release" else "沿用原策略",
        example["route"], example["reason"],
    ]
    for key, label, unit in (
        ("target_px", "目标", "px"), ("at_ms", "局内", "ms"), ("hold_ms", "持爪", "ms"),
        ("sent_at_ms", "已发送于", "ms"), ("sent_hold_ms", "发送时持爪", "ms"),
    ):
        if example[key] is not None:
            fields.append(f"{label} {example[key]:g} {unit}")
    return " · ".join(fields)


def cliff_planning_text(planning: dict | None) -> str:
    if planning and planning["mode"] == "off":
        return "断崖路线未评估（原策略）"
    cliff = (planning or {}).get("cliff")
    if cliff is None:
        return "接灯路线记录未知"

    def count(action: str, key: str) -> str:
        value = cliff["actions"][action][key]
        return str(value) if value is not None else "未知"

    if cliff["actions"] is None:
        summary = "接灯路线记录未知"
    else:
        release = (cliff["actions"].get("release") or {}).get("suggested_frames")
        suggested = " · ".join(
            f"{_CLIFF_ACTION_LABELS[action]} {count(action, 'suggested_frames')} / {count(action, 'suggested_episodes')}"
            for action in CLIFF_ACTIONS if action != "release" or release
        )
        summary = (
            f"接灯路线建议（帧 / 段） {suggested} | 实际干预 起跳发送 {count('jump', 'executed')} 次 · "
            f"出钩发送 {count('hook', 'executed')} 次 · 主动等待 {count('wait', 'executed')} 段"
        )
        if release:
            summary += f" · 松钩发送 {count('release', 'executed')} 次"
        if baseline := cliff.get("baseline_inputs"):
            values = " · ".join(
                f"{_CLIFF_ACTION_LABELS[action]} {value if value is not None else '未知'}"
                for action, value in baseline.items()
            )
            summary += f" | 规划帧原策略发送 {values}"
        if (blocked := cliff.get("blocked")) and any(blocked.values()):
            values = " · ".join(
                f"{_CLIFF_ACTION_LABELS[action]} {value}" for action, value in blocked.items() if value
            )
            summary += f" | 拦截 {values}"
            if reasons := cliff.get("blocked_reasons"):
                labels = " · ".join(
                    f"{_CLIFF_BLOCK_LABELS[reason]} {value}" for reason, value in reasons.items() if value
                )
                if labels:
                    summary += f"（{labels}）"
    if failures := cliff.get("planner_error_frames"):
        summary += f" | 路线评估失败 {failures} 帧"
    if failures := cliff.get("read_error_frames"):
        summary += f" | 路线读取失败 {failures} 帧"
    return summary


def cliff_planning_example_text(example: dict) -> str:
    action = example["action"]
    label = _CLIFF_ACTION_LABELS[action]
    if action != "baseline":
        label = (
            ("实际等待" if action == "wait" else f"已发送{label}")
            if example["executed"] else f"建议{label}"
        )
    if block := example.get("blocked_by"):
        label = f"{_CLIFF_ACTION_LABELS[action]}被拦截（{_CLIFF_BLOCK_LABELS[block]}）"
    elif baseline := example.get("baseline_input"):
        label = f"原策略发送{_CLIFF_ACTION_LABELS[baseline]}"
    route = _CLIFF_ROUTE_LABELS.get(example["route"], example["route"])
    reason = _CLIFF_REASON_LABELS.get(example["reason"], example["reason"])
    fields = [label, route, reason]
    if (target := example["target_px"]) is not None:
        fields.append(f"目标距离 {target:g} px")
    if (speed := example["speed_px_s"]) is not None:
        trust = {True: "（可信）", False: "（未确认）", None: ""}[example["speed_trusted"]]
        fields.append(f"滚速 {speed:g} px/s{trust}")
    start, end = example["window_start_ms"], example["window_end_ms"]
    if start is not None or end is not None:
        window = " ～ ".join(f"{value:g}" if value is not None else "未知" for value in (start, end))
        fields.append(f"相对窗口 {window} ms")
    landing = cliff_landing_fields(
        example.get("landing_bank_px"), example.get("landing_margin_px"), example.get("flight_samples"),
    )
    if (bank := landing["landing_bank_px"]) is not None:
        fields.append(f"距岸 {bank:g} px")
    if (margin := landing["landing_margin_px"]) is not None:
        fields.append(f"预计余量 {margin:g} px")
    if (samples := landing["flight_samples"]) is not None:
        fields.append(f"轨迹样本 {samples} 帧")
    if (at := example["at_ms"]) is not None:
        fields.append(f"局内 {at:g} ms")
    return " · ".join(fields)


def _rush_planning(stats: dict) -> dict | None:
    planning = stats.get("rush_planning")
    if not isinstance(planning, dict) or planning.get("schema_version") != 1:
        return None
    if planning.get("mode") not in ("off", "shadow", "active"):
        return None
    return planning


def rush_planning_text(planning: dict | None) -> str:
    if planning is None:
        return "RUSH预测记录未知"
    mode = planning["mode"]
    label = RUSH_PLANNING_LABELS[mode]
    heading = label if mode == "active" else f"RUSH预测 {label}"
    reason = {
        "interface_missing": "接口不可用，使用 RUSH 原策略",
        "saving_disabled": "跳过评估",
        "init_error": "初始化失败，已恢复 RUSH 原策略",
        "policy_error": "运行失败，已恢复 RUSH 原策略",
        "observer_error": "读取失败，已停止记录建议",
    }.get(str(planning.get("failure_reason")))
    status = f"（{reason}）" if reason else ""

    def count(key: str, unit: str) -> str:
        value = _opt_int(planning.get(key))
        return f"{value} {unit}" if value is not None else "未知"

    summary = (
        f"{heading}{status} | 建议 起跳 {count('recommended_jumps', '次')} / "
        f"等待 {count('recommended_waits', '段')} | 实际 起跳 {count('jump_inputs', '次')} / "
        f"等待 {count('waits', '段')} | 干预 起跳 {count('jump_interventions', '次')} / "
        f"等待 {count('wait_interventions', '段')}"
    )
    if failures := _opt_int(planning.get("planner_error_frames")):
        summary += f" | {failures} 帧评估失败，沿用 RUSH 原策略"
    return summary


def _review_row(
    out_root: Path, row: dict, recheck_ocr: bool, meta: dict | None = None,
    *, include_pickups: bool = False, include_lamps: bool = False, include_lamp_counts: bool = False,
    include_rush_planning: bool = False,
) -> dict:
    directory = (row.get("run_dir") or "").strip()
    timestamp = (row.get("timestamp") or "").strip()
    run_dir = out_root / directory if directory else None
    if meta is None:
        meta = _read_meta(run_dir / "meta.json" if run_dir else _csv_only_meta(out_root, timestamp))
    saved = meta.get("settlement")
    saved = saved if isinstance(saved, dict) else {}
    stats = meta.get("run_stats")
    stats = stats.copy() if isinstance(stats, dict) else {}
    for key in ("duration_s", "frames"):
        if stats.get(key) is None:
            stats[key] = row.get(key)

    raw_lines = saved.get("raw_lines")
    lines = tuple(line for line in raw_lines if isinstance(line, str)) if isinstance(raw_lines, list) else ()
    csv_raw = {field: row.get(field) for field in _SCORE_FIELDS}
    csv_values = {field: _opt_int(value) for field, value in csv_raw.items()}
    saved_values = tuple(_opt_int(saved.get(field)) for field in _SCORE_FIELDS)
    raw_data = saved.get("raw_values")
    stored_raw = (
        tuple(_opt_int(raw_data.get(field)) for field in _SCORE_FIELDS)
        if isinstance(raw_data, dict) else None
    )
    saved_reasons = saved.get("review_reasons")
    field_issues = [
        reason for reason in saved_reasons
        if reason in ("ambiguous_field_rows", "conflicting_ocr_row", "missing_ocr_evidence")
    ] if isinstance(saved_reasons, list) else []
    candidates = _stored_ocr_candidates(saved.get("ocr_candidates"))
    if candidates is not None:
        recorded = assess_ocr_candidates(candidates, lines, field_issues)
        source = "recorded_ocr"
    elif lines:
        recorded = parse_ocr_lines(lines)
        source = "historical_ocr_text"
        if stored_raw is not None:
            # Older metadata can retain row identities that the text alone lost.
            # Reuse those readings, but keep the review flag when row evidence is ambiguous.
            if "ambiguous_field_rows" in recorded.review_reasons:
                field_issues.append("ambiguous_field_rows")
                candidates = tuple((value,) if value is not None else () for value in stored_raw)
            else:
                if any(value is not None and value not in options
                       for value, options in zip(stored_raw, recorded.ocr_candidates)):
                    field_issues.append("missing_ocr_evidence")
                candidates = tuple(
                    ((value,) if value is not None else ()) + options
                    for value, options in zip(stored_raw, recorded.ocr_candidates)
                )
            recorded = assess_ocr_candidates(candidates, lines, field_issues)
            source = "recorded_ocr"
    else:
        values = tuple(
            value if value is not None else csv_values[field]
            for field, value in zip(_SCORE_FIELDS, stored_raw if stored_raw is not None else saved_values)
        )
        recorded = assess_stored_values(*values)
        source = "historical_values"

    selected = recorded
    recheck = None
    recheck_status = "not_requested"
    if recheck_ocr:
        recheck_status = "missing_image"
        if run_dir is not None and (image_path := run_dir / "settlement.png").is_file():
            try:
                image = cv2.imdecode(np.frombuffer(image_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                recheck = read_settlement(image)
            except (OSError, ValueError, cv2.error):
                recheck_status = "invalid_image"
            else:
                recheck_status = "no_values" if recheck.confidence == "missing" else "read"
                if recheck_status == "read":
                    selected, source = recheck, "settlement_image"

    completion = _completion(stats, selected)
    lamps = _lamp_evidence(stats, include_flight=include_lamps) if include_lamps or include_lamp_counts else None
    frame_timing = stats.get("frame_timing")
    if not isinstance(frame_timing, dict):
        frame_timing = _trace_timing(run_dir, stats) if run_dir is not None else None
    return {
        "timestamp": timestamp,
        "run_dir": directory,
        "duration_s": _nonnegative_number(stats.get("duration_s")),
        "frames": _opt_int(stats.get("frames")),
        "death_cause": (row.get("death_cause") or meta.get("death_cause") or "unknown").strip() or "unknown",
        "csv_raw": csv_raw,
        "csv_values": csv_values,
        "stored_values": dict(zip(_SCORE_FIELDS, saved_values)),
        "stored_raw_values": dict(zip(_SCORE_FIELDS, stored_raw)) if stored_raw is not None else None,
        "stored_confidence": saved.get("confidence"),
        "recorded": _settlement_data(recorded),
        "selected": _settlement_data(selected),
        "selected_source": source,
        "recheck_status": recheck_status,
        "image_ocr": _settlement_data(recheck) if recheck is not None else None,
        "completion": completion,
        "code_version": meta.get("code_version") or {"app_version": meta.get("app_version")},
        "config_sha256": meta.get("config_sha256"),
        "damage_hits": _opt_int(stats.get("damage_hits")),
        "grapple_whiffs": _opt_int(stats.get("grapple_whiffs")),
        "rush_entries": _opt_int(stats.get("rush_entries")),
        "frame_timing": frame_timing,
        **({"pickup_evidence": _pickup_evidence(meta, stats)} if include_pickups else {}),
        **({"lamp_evidence": lamps} if include_lamps else {}),
        **({"rush_planning": _rush_planning(stats)} if include_rush_planning else {}),
        **({"lamp_counts": _lamp_counts(lamps), "lamp_planning": _lamp_planning(lamps, brief=True)}
           if include_lamp_counts else {}),
    }


def _mean(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def is_ranked_run(record: dict) -> bool:
    """Return whether the run is eligible for trusted score statistics."""
    return (
        record["completion"]["status"] in ("observed", "inferred")
        and record["selected"]["confidence"] == "consistent"
    )


def summarize_runs(
    out_root: Path,
    last_n: int | None = None,
    *,
    first_n: int | None = None,
    recheck_ocr: bool = False,
    include_pickups: bool = False,
    include_lamps: bool = False,
    include_lamp_counts: bool = False,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Read recorded runs and calculate metrics from the relevant eligible cohorts."""
    out_root = Path(out_root)
    csv_path = out_root / "runs.csv"
    rows: list[tuple[dict, dict | None]] = []
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
            rows = [(row, None) for row in csv.DictReader(fp)]
    indexed_dirs = {Path(row["run_dir"]) for row, _ in rows if row.get("run_dir")}
    clip_only_rows = []
    clip_lamp_summaries = {}
    for meta_path in (out_root / "runs").glob("run-*/meta.json"):
        directory = meta_path.parent.relative_to(out_root)
        if directory not in indexed_dirs:
            meta = _read_meta(meta_path)
            timestamp = meta.get("clip_only_timestamp")
            if isinstance(timestamp, str) and timestamp:
                stats = meta.get("run_stats")
                if not include_lamps and isinstance(stats, dict):
                    # The index can hold many clip-only runs before windowing.
                    if include_lamp_counts:
                        lamps = _lamp_evidence(stats)
                        clip_lamp_summaries[str(directory)] = (
                            _lamp_counts(lamps), _lamp_planning(lamps, brief=True),
                        )
                    stats.pop("lamp_evidence", None)
                clip_only_rows.append(({"timestamp": timestamp, "run_dir": str(directory)}, meta))
    if clip_only_rows:
        rows.extend(clip_only_rows)
        rows.sort(key=lambda pair: pair[0].get("timestamp") or "")

    if last_n is not None and last_n > 0:
        rows = rows[-last_n:]
    if first_n is not None:
        rows = rows[:first_n]
    extras = {}
    if include_pickups or include_lamps:
        unfinished = {"pickup": [], "lamp": [], "rush": []}
        for path in sorted((out_root / "run-observations").glob("*.json")):
            meta = _read_meta(path)
            stats = meta.get("run_stats")
            if not isinstance(stats, dict):
                continue
            info = {"timestamp": meta.get("timestamp"), "ended_by": meta.get("ended_by")}
            if include_pickups and isinstance(stats.get("pickup_evidence"), dict):
                unfinished["pickup"].append({**info, "pickup_evidence": stats["pickup_evidence"]})
            if include_lamps and (evidence := _lamp_evidence(stats, include_flight=True)) is not None:
                unfinished["lamp"].append({**info, "lamp_evidence": evidence})
            if include_lamps and (planning := _rush_planning(stats)) is not None:
                unfinished["rush"].append({**info, "rush_planning": planning})
        for kind, enabled in (("pickup", include_pickups), ("lamp", include_lamps), ("rush", include_lamps)):
            if enabled:
                observations = unfinished[kind]
                if last_n is not None and last_n > 0:
                    observations = observations[-last_n:]
                extras[f"unfinished_{kind}_observations"] = observations[:first_n]
    if not rows:
        if include_lamps:
            extras["lamp_release_flight"] = release_flight_metrics(())
        return {
            "count": 0,
            "records": [],
            "observed_starts_count": 0,
            "no_damage_hp_drained_count": 0,
            "no_damage_hp_drained_rate": None,
            "no_damage_evidence_insufficient_count": 0,
            **extras,
        }

    records = []
    for row, meta in rows:
        if cancelled is not None and cancelled():
            raise CancelledError()
        cached_lamp_counts = include_lamp_counts and meta is not None and not include_lamps
        record = _review_row(
            out_root, row, recheck_ocr, meta, include_pickups=include_pickups, include_lamps=include_lamps,
            include_lamp_counts=include_lamp_counts and not cached_lamp_counts,
            include_rush_planning=include_lamps or include_lamp_counts,
        )
        if cached_lamp_counts:
            record["lamp_counts"], record["lamp_planning"] = clip_lamp_summaries.get(row["run_dir"], (None, None))
        records.append(record)
    if include_lamps:
        extras["lamp_release_flight"] = release_flight_metrics(
            (record["lamp_evidence"] or {}).get("release_flight") for record in records
        )
    complete = [r for r in records if r["completion"]["status"] in ("observed", "inferred")]
    ranked = [r["selected"] for r in records if is_ranked_run(r)]
    dists = [r["distance_m"] for r in ranked]
    coins = [r["coin_point"] for r in ranked]
    scores = [r["total_score"] for r in ranked]
    coin_splits = [r for r in ranked if r["gold_coins"] is not None and r["silver_coins"] is not None]

    death_causes: dict[str, int] = {}
    for record in complete:
        cause = record["death_cause"]
        death_causes[cause] = death_causes.get(cause, 0) + 1
    death_count = sum(death_causes.get(cause, 0) for cause in _KNOWN_CAUSES)
    hp_drained = death_causes.get("hp_drained", 0)
    cliffs = sum(death_causes.get(cause, 0) for cause in _CLIFF_CAUSES)
    damage_hits = [r["damage_hits"] for r in complete if r["damage_hits"] is not None]
    whiffs = [r["grapple_whiffs"] for r in complete if r["grapple_whiffs"] is not None]
    rush = [r["rush_entries"] for r in complete if r["rush_entries"] is not None]
    zero_hits = damage_hits.count(0)
    observed = [r for r in complete if r["completion"]["status"] == "observed"]
    verified = [
        r for r in observed if r["death_cause"] in _KNOWN_CAUSES and r["damage_hits"] is not None
    ]
    no_damage_hp_drained = sum(r["death_cause"] == "hp_drained" and r["damage_hits"] == 0 for r in verified)
    return {
        "count": len(records),
        "complete_count": len(complete),
        "observed_starts_count": len(observed),
        "no_damage_hp_drained_count": no_damage_hp_drained,
        "no_damage_hp_drained_rate": no_damage_hp_drained / len(observed) if observed else None,
        "no_damage_evidence_insufficient_count": len(observed) - len(verified),
        "score_review_count": sum(r["selected"]["confidence"] != "consistent" for r in records),
        "short_count": sum("short_run" in r["completion"]["review_reasons"] for r in records),
        "takeover_count": sum("suspected_midrun_takeover" in r["completion"]["review_reasons"] for r in records),
        "dists_count": len(dists),
        "avg_distance_m": _mean(dists),
        "max_distance_m": max(dists, default=None),
        "min_distance_m": min(dists, default=None),
        "avg_coin_point": _mean(coins),
        "coin_breakdown_count": len(coin_splits),
        "avg_gold_coins": _mean([r["gold_coins"] for r in coin_splits]),
        "avg_silver_coins": _mean([r["silver_coins"] for r in coin_splits]),
        "scores_count": len(scores),
        "avg_total_score": _mean(scores),
        "median_total_score": median(scores) if scores else None,
        "max_total_score": max(scores, default=None),
        "death_count": death_count,
        "hp_drained_count": hp_drained,
        "hp_drained_rate": hp_drained / death_count if death_count else None,
        "cliff_count": cliffs,
        "cliff_rate": cliffs / death_count if death_count else None,
        "death_causes": death_causes,
        "event_runs": len(damage_hits),
        "zero_hit_count": zero_hits,
        "zero_hit_rate": zero_hits / len(damage_hits) if damage_hits else None,
        "total_damage_hits": sum(damage_hits),
        "avg_damage_hits": _mean(damage_hits),
        "grapple_whiff_runs": len(whiffs),
        "total_grapple_whiffs": sum(whiffs),
        "avg_grapple_whiffs": _mean(whiffs),
        "rush_runs": len(rush),
        "total_rush_entries": sum(rush),
        "avg_rush_entries": _mean(rush),
        "records": records,
        **extras,
    }
