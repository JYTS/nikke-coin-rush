"""Offline batch evaluation of VisionDetector over recorded sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from coinrush.replay import load_session
from coinrush.vision.detector import VisionDetector
from coinrush.vision.overlay import draw_perception_overlay
from coinrush.vision.types import GameState


@dataclass
class EvalReport:
    session_name: str
    total_frames: int
    foreground_frames: int
    background_frames: int
    mean_infer_ms: float
    p95_infer_ms: float
    state_counts_fg: dict[str, int] = field(default_factory=dict)
    playing_fg_frames: int = 0
    player_detected_playing_fg: int = 0
    player_detect_rate: float = 0.0
    shielded_playing_fg: int = 0
    cliff_frames: int = 0
    laser_frames: int = 0
    table_frames: int = 0
    chandelier_frames: int = 0
    coin_frames: int = 0
    pickup_frames: int = 0
    settlement_detected: bool = False
    dumped_images: int = 0


def evaluate_session(
    session_dir: Path,
    detector: VisionDetector,
    dump_dir: Path | None = None,
    sample_every: int = 0,
) -> EvalReport:
    """Run ``detector`` over every valid frame in ``session_dir`` and aggregate metrics."""
    session = load_session(session_dir)
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)

    infer_times: list[float] = []
    fg_counts: dict[str, int] = {s.value: 0 for s in GameState}
    fg_frames = 0
    bg_frames = 0
    playing_fg = 0
    player_det_fg = 0
    shielded_fg = 0
    cliff_frames = 0
    laser_frames = 0
    table_frames = 0
    chandelier_frames = 0
    coin_frames = 0
    pickup_frames = 0
    settlement_detected = False
    dumped = 0

    for rec in session.frames:
        if not rec.filename:
            continue
        img_path = session.session_dir / rec.filename
        if not img_path.is_file():
            continue
        try:
            raw = img_path.read_bytes()
            if not raw:
                continue
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            continue
        if img is None or img.shape != (720, 1280, 3) or img.dtype != np.uint8:
            continue

        perc = detector.analyze(img)
        infer_times.append(perc.infer_ms)

        if not rec.foreground:
            bg_frames += 1
            continue

        fg_frames += 1
        fg_counts[perc.state.value] = fg_counts.get(perc.state.value, 0) + 1
        if perc.state == GameState.SETTLEMENT:
            settlement_detected = True

        if perc.state == GameState.PLAYING:
            playing_fg += 1
            if perc.player.detected:
                player_det_fg += 1
            if perc.player.shielded:
                shielded_fg += 1
            if perc.cliffs:
                cliff_frames += 1
            if any(o.kind == "laser" for o in perc.obstacles):
                laser_frames += 1
            if any(o.kind == "table" for o in perc.obstacles):
                table_frames += 1
            if perc.chandeliers:
                chandelier_frames += 1
            if any(c.kind in ("gold_coin", "silver_coin") for c in perc.collectibles):
                coin_frames += 1
            if any(c.kind not in ("gold_coin", "silver_coin") for c in perc.collectibles):
                pickup_frames += 1

        if dump_dir is not None and sample_every > 0 and (rec.idx % sample_every == 0):
            annotated = draw_perception_overlay(img, perc, detector.config)
            ok, buf = cv2.imencode(".png", annotated)
            if ok:
                out_name = f"{session.session_dir.name}_f{rec.idx:06d}_{perc.state.value}.png"
                (dump_dir / out_name).write_bytes(buf.tobytes())
                dumped += 1

    mean_ms = float(np.mean(infer_times)) if infer_times else 0.0
    p95_ms = float(np.percentile(infer_times, 95)) if infer_times else 0.0
    det_rate = (player_det_fg / playing_fg) if playing_fg > 0 else 0.0

    return EvalReport(
        session_name=session.session_dir.name,
        total_frames=len(infer_times),
        foreground_frames=fg_frames,
        background_frames=bg_frames,
        mean_infer_ms=mean_ms,
        p95_infer_ms=p95_ms,
        state_counts_fg=fg_counts,
        playing_fg_frames=playing_fg,
        player_detected_playing_fg=player_det_fg,
        player_detect_rate=det_rate,
        shielded_playing_fg=shielded_fg,
        cliff_frames=cliff_frames,
        laser_frames=laser_frames,
        table_frames=table_frames,
        chandelier_frames=chandelier_frames,
        coin_frames=coin_frames,
        pickup_frames=pickup_frames,
        settlement_detected=settlement_detected,
        dumped_images=dumped,
    )
