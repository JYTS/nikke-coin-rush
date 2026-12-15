"""Read-only review of bot clip timestamps and original-frame jump response."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import GameState


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _summary(values: list[float]) -> dict | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, (50, 95))
    return {"count": len(values), "p50_ms": float(p50), "p95_ms": float(p95)}


def _player_y(folder: Path, row: dict[str, str], detector: VisionDetector) -> float | None:
    name = row.get("filename")
    if not name or row.get("foreground") == "0" or row.get("skipped"):
        return None
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        return None
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (720, 1280, 3):
        return None
    current = detector.analyze(image)
    if current.state != GameState.PLAYING or current.is_transition or current.player.bbox is None:
        return None
    return float(current.player.bbox.cy)


def _jump_window(
    folder: Path, idx: int, frames: dict[int, dict], trace: dict[int, dict], detector: VisionDetector,
) -> dict | None:
    """Require a stable pre-action pose and two images with sustained upward movement."""
    anchor = float(frames[idx]["t"])
    first_rise = None
    last_flat = None
    baseline = None
    previous = None
    for i in range(idx - 1, idx + 7):
        row = frames.get(i)
        if row is None or i not in trace:
            return None
        t = float(row["t"])
        if (previous is not None and not 0 < t - previous <= 0.060) or t - anchor > 0.160:
            return None
        previous = t
        p = trace[i]
        if p.get("game_state") != "playing" or p.get("is_transition") == "1" or (
            p.get("is_rush", "0") != trace[idx].get("is_rush", "0")
        ):
            return None
        if i > idx and p.get("reason", "").startswith(("jump_", "grapple_chandelier")):
            return None
        y = _player_y(folder, row, detector)
        if y is None:
            return None
        if i == idx - 1:
            baseline = y
            continue
        if i == idx:
            if baseline is None or abs(y - baseline) > 8:
                return None
            baseline = y
        if baseline - y >= 10:
            if first_rise is not None:
                return {
                    "action_idx": idx,
                    "last_below_threshold_idx": last_flat,
                    "first_rise_idx": first_rise,
                    "confirmed_idx": i,
                    "last_below_threshold_ms": (float(frames[last_flat]["t"]) - anchor) * 1000,
                    "first_rise_ms": (float(frames[first_rise]["t"]) - anchor) * 1000,
                }
            first_rise = i
        elif first_rise is not None:
            return None
        else:
            last_flat = i
    return None


def evaluate_recording(folder: Path, vision: VisionConfig) -> dict:
    """Audit an exported bot clip. Its generated input CSV shares frame timestamps."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8-sig"))
    stats = meta.get("run_stats") or {}
    timing = stats.get("frame_timing") or {}
    frames = {int(row["idx"]): row for row in _rows(folder / "frames.csv")}
    trace = {int(row["idx"]): row for row in _rows(folder / "bot_trace.csv")}
    inputs = _rows(folder / "inputs.csv")

    timeline = {}
    clip_intervals = []
    previous_idx = None
    previous_s = None
    for idx, row in sorted(frames.items()):
        tracked = trace.get(idx)
        if tracked is None or float(row["t"]) != float(tracked["t"]):
            continue
        if row.get("foreground") == "0" or row.get("skipped") or tracked.get("game_state") != "playing":
            continue
        if tracked.get("is_transition") == "1":
            continue
        t = float(row["t"])
        timeline[t] = idx
        if previous_idx is not None and idx == previous_idx + 1 and t > previous_s:
            clip_intervals.append((t - previous_s) * 1000)
        previous_idx, previous_s = idx, t

    detector = VisionDetector(vision)
    first_idx = min(frames, default=None)
    edges = matched_edges = eligible = 0
    edge_grabs = []
    windows = []
    for event in inputs:
        if (event["device"], event["key"], event["injected"]) != ("keyboard", "space", "1"):
            continue
        if event["event"] not in ("down", "up"):
            continue
        edges += 1
        idx = timeline.get(float(event["t"]))
        if idx is None or idx == first_idx:
            continue  # The first row may copy an already-held key.
        tracked = trace[idx]
        before = trace.get(idx - 1)
        after_down = "1" if event["event"] == "down" else "0"
        if before is None or before.get("space_down") != ("0" if after_down == "1" else "1") or (
            tracked.get("space_down") != after_down
        ):
            continue
        matched_edges += 1
        edge_grabs.append(float(frames[idx]["grab_ms"]))
        if after_down != "1" or tracked.get("grounded") != "1" or not tracked["reason"].startswith("jump_"):
            continue
        eligible += 1
        window = _jump_window(folder, idx, frames, trace, detector)
        if window is not None:
            windows.append(window)

    return {
        "run": folder.name,
        "recorded_outcome": {
            "death_cause": meta.get("death_cause"),
            "distance_m": (meta.get("settlement") or {}).get("distance_m"),
            "damage_hits": stats.get("damage_hits"),
        },
        "run_frame_timing": timing,
        "run_avg_grab_ms": stats.get("avg_grab_ms"),
        "run_avg_infer_ms": stats.get("avg_infer_ms"),
        "clip_frame_interval": _summary(clip_intervals),
        "clip_inputs": {
            "clock": "frame_capture_end_proxy",
            "space_edges": edges,
            "matched_space_edges": matched_edges,
            "action_frame_grab_ms": _summary(edge_grabs),
        },
        "image_jump_response": {
            "clock": "frame_capture_end_proxy",
            "threshold_px": 10,
            "eligible_jumps": eligible,
            "confirmed_jumps": len(windows),
            "last_below_threshold": _summary([row["last_below_threshold_ms"] for row in windows]),
            "first_rise": _summary([row["first_rise_ms"] for row in windows]),
            "windows": windows,
        },
    }
