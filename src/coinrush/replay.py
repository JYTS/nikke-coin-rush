"""Offline session replay with synchronized SPACE/mouse overlay."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.overlay import draw_perception_overlay
from coinrush.vision.types import FramePerception

_SPEED_STEPS = (0.25, 0.5, 1.0, 1.5, 2.0)


@dataclass(frozen=True)
class FrameRecord:
    idx: int
    t: float
    grab_ms: float
    filename: str
    foreground: bool
    client_w: int
    client_h: int
    skipped: str


@dataclass(frozen=True)
class InputRecord:
    t: float
    device: str
    key: str
    event: str  # "down" | "up"
    injected: bool


@dataclass(frozen=True)
class InputState:
    space_held: bool
    space_hold_s: float
    mouse_left_held: bool
    mouse_left_hold_s: float
    last_event: str


@dataclass(frozen=True)
class ReplaySession:
    session_dir: Path
    meta: dict
    frames: list[FrameRecord]
    inputs: list[InputRecord]


def load_session(session_dir: Path) -> ReplaySession:
    """Load ``meta.json``, ``frames.csv``, and ``inputs.csv`` from ``session_dir``."""
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        raise FileNotFoundError(f"Session directory not found: {session_dir}")

    meta_path = session_dir / "meta.json"
    frames_path = session_dir / "frames.csv"
    inputs_path = session_dir / "inputs.csv"
    for req in (meta_path, frames_path, inputs_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing session file: {req}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    frames: list[FrameRecord] = []
    with frames_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frames.append(
                FrameRecord(
                    idx=int(row["idx"]),
                    t=float(row["t"]),
                    grab_ms=float(row["grab_ms"]),
                    filename=row["filename"],
                    foreground=bool(int(row["foreground"])),
                    client_w=int(row["client_w"]),
                    client_h=int(row["client_h"]),
                    skipped=row["skipped"],
                )
            )

    inputs: list[InputRecord] = []
    with inputs_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            inputs.append(
                InputRecord(
                    t=float(row["t"]),
                    device=row["device"],
                    key=row["key"],
                    event=row["event"],
                    injected=bool(int(row["injected"])),
                )
            )
    inputs.sort(key=lambda r: r.t)
    return ReplaySession(session_dir=session_dir, meta=meta, frames=frames, inputs=inputs)


def compute_input_state_at(inputs: Sequence[InputRecord], t: float) -> InputState:
    """Compute held status, hold duration, and last event at timestamp ``t``."""
    space_down_t: float | None = None
    mouse_down_t: float | None = None
    last_event = "-"

    for rec in inputs:
        if rec.t > t:
            break
        tag = f"{rec.device}:{rec.key} {rec.event}"
        if rec.injected:
            tag += " [inj]"
        last_event = f"{tag} @ {rec.t:.3f}s"

        if rec.device == "keyboard" and rec.key == "space":
            if rec.event == "down":
                if space_down_t is None:
                    space_down_t = rec.t
            elif rec.event == "up":
                space_down_t = None
        elif rec.device == "mouse" and rec.key == "left":
            if rec.event == "down":
                if mouse_down_t is None:
                    mouse_down_t = rec.t
            elif rec.event == "up":
                mouse_down_t = None

    return InputState(
        space_held=space_down_t is not None,
        space_hold_s=max(0.0, t - space_down_t) if space_down_t is not None else 0.0,
        mouse_left_held=mouse_down_t is not None,
        mouse_left_hold_s=max(0.0, t - mouse_down_t) if mouse_down_t is not None else 0.0,
        last_event=last_event,
    )


def draw_overlay(
    frame: np.ndarray,
    rec: FrameRecord,
    state: InputState,
    speed: float,
    paused: bool,
) -> np.ndarray:
    """Return a copy of ``frame`` annotated with timing and input status."""
    out = frame.copy()
    cv2.rectangle(out, (12, 12), (560, 148), (20, 20, 20), -1)
    cv2.rectangle(out, (12, 12), (560, 148), (90, 90, 90), 1)

    status_tag = "PAUSED" if paused else f"PLAY {speed:.2f}x"
    line1 = f"Frame #{rec.idx}  t={rec.t:.3f}s  [{status_tag}]  fg={int(rec.foreground)}"
    cv2.putText(out, line1, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)

    sp_color = (60, 230, 80) if state.space_held else (160, 160, 160)
    sp_txt = f"SPACE: HELD ({state.space_hold_s * 1000:.0f} ms)" if state.space_held else "SPACE: up"
    cv2.putText(out, sp_txt, (22, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.62, sp_color, 2, cv2.LINE_AA)

    ms_color = (60, 200, 255) if state.mouse_left_held else (160, 160, 160)
    ms_txt = (
        f"LMB: HELD ({state.mouse_left_hold_s * 1000:.0f} ms)"
        if state.mouse_left_held
        else "LMB: up"
    )
    cv2.putText(out, ms_txt, (295, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ms_color, 2, cv2.LINE_AA)

    cv2.putText(
        out,
        f"Last: {state.last_event}",
        (22, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 200, 140),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "Keys: SPACE=pause  ,/.=step  +/-=speed  V=vision  Q/Esc=quit",
        (22, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (170, 170, 170),
        1,
        cv2.LINE_AA,
    )
    return out


def _read_frame_image(session: ReplaySession, rec: FrameRecord) -> np.ndarray:
    out_w, out_h = session.meta.get("out_size", [1280, 720])
    if rec.filename:
        img_path = session.session_dir / rec.filename
        if img_path.is_file():
            try:
                raw = img_path.read_bytes()
                if raw:
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        return img
            except (cv2.error, OSError):
                pass
    blank = np.zeros((int(out_h), int(out_w), 3), dtype=np.uint8)
    label = f"No image ({rec.skipped or 'missing'})"
    cv2.putText(
        blank,
        label,
        (40, int(out_h) // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (80, 80, 220),
        2,
        cv2.LINE_AA,
    )
    return blank


def run_replay(
    session_dir: Path,
    initial_speed: float = 1.0,
    vision_cfg: VisionConfig | None = None,
    show_vision: bool = False,
) -> int:
    """Open an OpenCV window to replay a recorded session."""
    if initial_speed <= 0:
        raise ValueError("initial_speed must be > 0")

    session = load_session(session_dir)
    if not session.frames:
        print("[提示] 该录制会话没有帧记录。")
        return 1

    win_name = f"coinrush replay - {session.session_dir.name}"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    detector = VisionDetector(vision_cfg)
    vision_on = bool(show_vision)

    idx = 0
    paused = False
    speed = float(initial_speed)
    n_frames = len(session.frames)

    cached_idx = -1
    cached_raw: np.ndarray | None = None
    cached_perc_idx = -1
    cached_perc: FramePerception | None = None

    try:
        while True:
            rec = session.frames[idx]
            if not paused and idx >= n_frames - 1:
                paused = True

            if idx != cached_idx or cached_raw is None:
                cached_raw = _read_frame_image(session, rec)
                cached_idx = idx
                cached_perc_idx = -1
                cached_perc = None

            base_img = cached_raw
            if vision_on:
                if cached_perc_idx != idx or cached_perc is None:
                    if base_img.shape == (720, 1280, 3) and base_img.dtype == np.uint8:
                        cached_perc = detector.analyze(base_img)
                    else:
                        cached_perc = None
                    cached_perc_idx = idx
                if cached_perc is not None:
                    base_img = draw_perception_overlay(base_img, cached_perc, detector.config)

            state = compute_input_state_at(session.inputs, rec.t)
            annotated = draw_overlay(base_img, rec, state, speed=speed, paused=paused)
            cv2.imshow(win_name, annotated)

            if paused:
                wait_ms = 50
            else:
                dt = max(0.001, session.frames[idx + 1].t - rec.t)
                wait_ms = max(1, int(round((dt / speed) * 1000.0)))

            key = cv2.waitKeyEx(wait_ms)
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

            if key in (ord("q"), ord("Q"), 27):  # q / Esc
                break
            if key in (ord("v"), ord("V")):
                vision_on = not vision_on
            elif key == 32:  # Space
                if paused and idx >= n_frames - 1:
                    idx = 0
                    paused = False
                else:
                    paused = not paused
            elif key == ord(","):
                paused = True
                idx = max(0, idx - 1)
            elif key == ord("."):
                paused = True
                idx = min(n_frames - 1, idx + 1)
            elif key in (ord("+"), ord("=")):
                higher = [s for s in _SPEED_STEPS if s > speed]
                speed = higher[0] if higher else _SPEED_STEPS[-1]
            elif key == ord("-"):
                lower = [s for s in _SPEED_STEPS if s < speed]
                speed = lower[-1] if lower else _SPEED_STEPS[0]
            elif not paused and idx + 1 < n_frames:
                idx += 1
    finally:
        cv2.destroyAllWindows()

    return 0
