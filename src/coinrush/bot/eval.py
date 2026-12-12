"""Offline shadow evaluation of PerceptionTracker + BotPolicy on recorded sessions."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker
from coinrush.replay import load_session
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import GameState


@dataclass
class BotEvalReport:
    session_name: str
    playing_fg_frames: int
    bot_jumps: int
    bot_grapples: int
    human_playing_presses: int
    spurious_non_playing_presses: int
    hazards_total: int
    hazards_covered: int
    hazard_coverage: float
    vx_early: float | None
    vx_mid: float | None
    vx_late: float | None
    reason_counts: dict[str, int] = field(default_factory=dict)


def evaluate_bot_session(
    session_dir: Path,
    bot_cfg: BotConfig,
    vision_cfg: VisionConfig,
    seed: int = 42,
) -> BotEvalReport:
    """Replay ``session_dir`` offline through detector -> tracker -> policy."""
    session = load_session(session_dir)
    detector = VisionDetector(vision_cfg)
    tracker = PerceptionTracker(bot_cfg, vision_cfg)
    policy = BotPolicy(bot_cfg, ref_player_x=vision_cfg.ref_player_x, rng=random.Random(seed))

    playing_fg = 0
    bot_jumps = 0
    bot_grapples = 0
    spurious_non_playing = 0
    reason_counts: dict[str, int] = {}
    prev_down = False
    playing_intervals: list[tuple[float, float]] = []
    cur_play_start: float | None = None
    vx_samples: list[tuple[float, float]] = []

    # Discrete approaching hazard lifecycle tracking
    active_hazard_key: str | None = None
    active_hazard_covered = False
    prev_cand_dist: float | None = None
    hazards_total = 0
    hazards_covered = 0

    def _close_active_hazard() -> None:
        nonlocal active_hazard_key, active_hazard_covered, prev_cand_dist, hazards_total, hazards_covered
        if active_hazard_key is not None:
            hazards_total += 1
            if active_hazard_covered:
                hazards_covered += 1
            active_hazard_key = None
            active_hazard_covered = False
            prev_cand_dist = None

    for rec in session.frames:
        if not rec.foreground or not rec.filename:
            tracker.reset()
            policy.reset()
            prev_down = False
            _close_active_hazard()
            if cur_play_start is not None:
                playing_intervals.append((cur_play_start, rec.t))
                cur_play_start = None
            continue

        img_path = session.session_dir / rec.filename
        if not img_path.is_file():
            continue
        try:
            raw = img_path.read_bytes()
            if not raw:
                continue
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            continue
        if img is None or img.shape != (720, 1280, 3) or img.dtype != np.uint8:
            continue

        perc = detector.analyze(img)
        ts = tracker.update(rec.t, perc)
        dec = policy.step(ts)

        if perc.state == GameState.PLAYING:
            playing_fg += 1
            if cur_play_start is None:
                cur_play_start = rec.t
            vx_samples.append((rec.t, ts.vx_px_s))
        else:
            _close_active_hazard()
            if cur_play_start is not None:
                playing_intervals.append((cur_play_start, rec.t))
                cur_play_start = None
            if dec.desired_space_down:
                spurious_non_playing += 1

        # Rising edge counts
        if dec.desired_space_down and not prev_down:
            reason_counts[dec.reason] = reason_counts.get(dec.reason, 0) + 1
            if dec.state == "JUMP_TAP":
                bot_jumps += 1
            elif dec.state == "GRAPPLING":
                bot_grapples += 1
        prev_down = dec.desired_space_down

        # Hazard lifecycle coverage: nearest approaching hazard in [0, 260]
        if perc.state == GameState.PLAYING:
            cand_dist: float | None = None
            cand_kind: str | None = None
            for ob in perc.obstacles:
                if 0.0 <= ob.dist_px <= 260.0 and (cand_dist is None or ob.dist_px < cand_dist):
                    cand_dist = ob.dist_px
                    cand_kind = ob.kind
            if perc.next_cliff_dist_px is not None and 0.0 <= perc.next_cliff_dist_px <= 260.0:
                if cand_dist is None or perc.next_cliff_dist_px < cand_dist:
                    cand_dist = perc.next_cliff_dist_px
                    cand_kind = "cliff"

            if cand_kind is not None and cand_dist is not None:
                new_same_kind = prev_cand_dist is not None and cand_dist > (prev_cand_dist + 40.0)
                if active_hazard_key is None or active_hazard_key != cand_kind or new_same_kind:
                    _close_active_hazard()
                    active_hazard_key = cand_kind
                    active_hazard_covered = False
                prev_cand_dist = cand_dist
                if dec.desired_space_down or dec.state in ("JUMP_TAP", "AIRBORNE", "GRAPPLING") or not ts.grounded:
                    active_hazard_covered = True
            else:
                _close_active_hazard()

    _close_active_hazard()
    if cur_play_start is not None and session.frames:
        playing_intervals.append((cur_play_start, session.frames[-1].t))

    # Count human down presses inside foreground PLAYING intervals
    human_presses = 0
    for ev in session.inputs:
        if ev.event == "down" and not ev.injected:
            if any(t0 <= ev.t <= t1 for t0, t1 in playing_intervals):
                human_presses += 1

    def _med_vx(t_lo: float, t_hi: float) -> float | None:
        vals = [v for t, v in vx_samples if t_lo <= t < t_hi]
        return float(np.median(vals)) if vals else None

    t_max = vx_samples[-1][0] if vx_samples else 0.0
    cov = (hazards_covered / hazards_total) if hazards_total > 0 else 1.0

    return BotEvalReport(
        session_name=session.session_dir.name,
        playing_fg_frames=playing_fg,
        bot_jumps=bot_jumps,
        bot_grapples=bot_grapples,
        human_playing_presses=human_presses,
        spurious_non_playing_presses=spurious_non_playing,
        hazards_total=hazards_total,
        hazards_covered=hazards_covered,
        hazard_coverage=cov,
        vx_early=_med_vx(0.0, max(15.0, t_max / 3.0)),
        vx_mid=_med_vx(max(15.0, t_max / 3.0), max(30.0, 2.0 * t_max / 3.0)),
        vx_late=_med_vx(max(30.0, 2.0 * t_max / 3.0), t_max + 1.0),
        reason_counts=reason_counts,
    )
