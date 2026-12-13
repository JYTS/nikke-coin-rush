"""In-memory pre-death flight recorder, death classifier, and run artifact writer."""

from __future__ import annotations

import csv
import json
import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from coinrush import __version__
from coinrush.bot.policy import ActionDecision, _overlaps_rel
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.settlement import SettlementResult
from coinrush.vision.types import FramePerception, GameState

logger = logging.getLogger(__name__)


@dataclass
class TraceEntry:
    t: float
    pf_bgr: np.ndarray
    perception: FramePerception
    ts: TrackedState
    decision: ActionDecision
    space_down: bool
    grab_ms: float = 0.0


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
                ]
            )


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
) -> Path | None:
    """Save replayable pre-death clip, event clips, and/or append a row to ``runs.csv``."""
    out_root = Path(out_root)
    run_dir: Path | None = None

    if save_clip:
        run_dir = _create_unique_run_dir(out_root / "runs")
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

        if settlement_canvas is not None:
            ok_s, buf_s = cv2.imencode(".png", settlement_canvas)
            if ok_s:
                (run_dir / "settlement.png").write_bytes(buf_s.tobytes())

        meta = {
            "app_version": __version__,
            "out_size": [1280, 720],
            "normalized": True,
            "death_cause": death_cause,
            "settlement": {
                "distance_m": settlement.distance_m,
                "coin_point": settlement.coin_point,
                "total_score": settlement.total_score,
                "raw_lines": list(settlement.raw_lines),
            },
            "run_stats": run_stats,
            "events": event_summaries,
        }
        (run_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if save_csv:
        out_root.mkdir(parents=True, exist_ok=True)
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
                    datetime.now(timezone.utc).isoformat(),
                    rel_dir,
                    "" if settlement.distance_m is None else settlement.distance_m,
                    "" if settlement.coin_point is None else settlement.coin_point,
                    "" if settlement.total_score is None else settlement.total_score,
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


def _opt_int(val: str | None) -> int | None:
    if val is None:
        return None
    s = val.strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def summarize_runs(out_root: Path, last_n: int | None = None) -> dict:
    """Aggregate ``runs.csv`` and per-run ``meta.json`` telemetry for batch diagnostics."""
    out_root = Path(out_root)
    csv_path = out_root / "runs.csv"
    if not csv_path.is_file():
        return {"count": 0}

    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        return {"count": 0}

    if last_n is not None and last_n > 0:
        rows = rows[-last_n:]

    dists = [v for r in rows if (v := _opt_int(r.get("distance_m"))) is not None]
    coins = [v for r in rows if (v := _opt_int(r.get("coin_point"))) is not None]
    scores = [v for r in rows if (v := _opt_int(r.get("total_score"))) is not None]

    death_causes: dict[str, int] = {}
    for r in rows:
        cause = (r.get("death_cause") or "unknown").strip() or "unknown"
        death_causes[cause] = death_causes.get(cause, 0) + 1

    event_runs = 0
    total_dmg = 0
    total_whiffs = 0
    total_rush = 0
    for r in rows:
        rel_dir = (r.get("run_dir") or "").strip()
        if not rel_dir:
            continue
        meta_path = out_root / rel_dir / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rstats = meta.get("run_stats")
        if isinstance(rstats, dict) and "damage_hits" in rstats:
            event_runs += 1
            total_dmg += int(rstats.get("damage_hits", 0) or 0)
            total_whiffs += int(rstats.get("grapple_whiffs", 0) or 0)
            total_rush += int(rstats.get("rush_entries", 0) or 0)

    count = len(rows)
    hp_drained = death_causes.get("hp_drained", 0)
    return {
        "count": count,
        "dists_count": len(dists),
        "avg_distance_m": (sum(dists) / len(dists)) if dists else None,
        "max_distance_m": max(dists) if dists else None,
        "min_distance_m": min(dists) if dists else None,
        "avg_coin_point": (sum(coins) / len(coins)) if coins else None,
        "scores_count": len(scores),
        "avg_total_score": (sum(scores) / len(scores)) if scores else None,
        "max_total_score": max(scores) if scores else None,
        "hp_drained_count": hp_drained,
        "hp_drained_rate": hp_drained / count,
        "death_causes": death_causes,
        "event_runs": event_runs,
        "total_damage_hits": total_dmg,
        "avg_damage_hits": (total_dmg / event_runs) if event_runs else None,
        "total_grapple_whiffs": total_whiffs,
        "avg_grapple_whiffs": (total_whiffs / event_runs) if event_runs else None,
        "total_rush_entries": total_rush,
        "avg_rush_entries": (total_rush / event_runs) if event_runs else None,
    }
