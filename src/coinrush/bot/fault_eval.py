"""Offline regression evaluation against recorded live-run fault clips and death tails."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import Chandelier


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

    @property
    def passed(self) -> bool:
        return (
            self.self_chandelier_grapples == 0
            and self.false_interior_cliffs == 0
            and self.missed_cliff_jumps == 0
            and self.midair_jump_taps == 0
            and not self.rush_stuck
        )


@dataclass
class FaultEvalReport:
    runs_scanned: int
    cases: list[FaultCaseResult] = field(default_factory=list)

    @property
    def total_cases(self) -> int:
        return len(self.cases)

    @property
    def failed_cases(self) -> list[FaultCaseResult]:
        return [c for c in self.cases if not c.passed]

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
        return len(self.failed_cases) == 0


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


def _load_timestamps(trace_csv: Path, count: int, fallback_fps: float) -> list[float]:
    dt_default = 1.0 / max(20.0, fallback_fps)
    ts: list[float] = []
    if trace_csv.is_file():
        try:
            with trace_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        ts.append(float(row["t"]))
                    except (KeyError, TypeError, ValueError):
                        break
        except OSError:
            ts = []
    while len(ts) < count:
        prev = ts[-1] if ts else -dt_default
        ts.append(prev + dt_default)
    return ts[:count]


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
) -> FaultCaseResult | None:
    frames_dir = clip_dir / "frames"
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("*.png"))
    if not frame_paths:
        return None

    times = _load_timestamps(clip_dir / "bot_trace.csv", len(frame_paths), float(bot_cfg.target_fps))
    tracker = PerceptionTracker(bot_cfg, vision_cfg)
    policy = BotPolicy(bot_cfg, ref_player_x=vision_cfg.ref_player_x, rng=random.Random(seed))

    result = FaultCaseResult(case_id=case_id, kind=kind, frames=len(frame_paths))
    prev_state = "IDLE"
    last_evade_t: float | None = None
    latest_cliff_edge_t: float | None = None
    notes: list[str] = []

    for img_path, t in zip(frame_paths, times):
        bgr = _read_bgr_image(img_path)
        if bgr is None:
            continue
        perc = detector.analyze(bgr)
        ts = tracker.update(t, perc)
        dec = policy.step(ts)

        if dec.state in ("JUMP_TAP", "GRAPPLING"):
            last_evade_t = t

        # 1. Check narrow interior false cliffs in normal mode
        if not perc.is_rush and not perc.is_transition:
            for c in perc.cliffs:
                if (
                    c.x1 > (vision_cfg.playfield_x1 + 4)
                    and c.x2 < (vision_cfg.playfield_x2 - 4)
                    and (c.x2 - c.x1) < 75
                ):
                    result.false_interior_cliffs += 1

        # 2. Check grappling when a leaked self-bleed chandelier is present or no valid >=35px target exists
        if dec.state == "GRAPPLING" and prev_state != "GRAPPLING":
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
        if perc.is_rush and not perc.is_transition:
            result.rush_frames += 1
            if ts.eff_feet_y is not None and ts.eff_feet_y >= (vision_cfg.floor_surface_y - 67.0):
                result.rush_floor_band_frames += 1
                if ts.grounded:
                    result.rush_grounded_frames += 1
            if dec.reason in ("jump_rush_chandelier", "jump_rush_coins", "grapple_chandelier"):
                result.rush_actions += 1

        prev_state = dec.state

    if kind == "death_tail" and death_cause == "fell_in_cliff" and latest_cliff_edge_t is not None:
        if last_evade_t is None or (latest_cliff_edge_t - last_evade_t) > 0.25:
            result.missed_cliff_jumps += 1
            notes.append("missed_cliff_jump")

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
    result.note = ", ".join(notes) if notes else "ok"
    return result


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
            continue
        meta_path = rdir / "meta.json"
        death_cause = ""
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                death_cause = str(meta.get("death_cause") or "")
            except (OSError, ValueError, TypeError):
                death_cause = ""

        # Event clips (damage_hit, grapple_whiff)
        events_dir = rdir / "events"
        if events_dir.is_dir():
            for ev_dir in sorted(events_dir.iterdir()):
                if not ev_dir.is_dir():
                    continue
                if "damage_hit" not in ev_dir.name and "grapple_whiff" not in ev_dir.name:
                    continue
                res = _replay_clip(
                    ev_dir,
                    case_id=f"{rdir.name}/{ev_dir.name}",
                    kind="event",
                    detector=detector,
                    bot_cfg=bot_cfg,
                    vision_cfg=vision_cfg,
                    seed=seed,
                )
                if res is not None:
                    report.cases.append(res)

        # Death tail / RUSH clip in top-level run frames
        if (rdir / "frames").is_dir():
            res_tail = _replay_clip(
                rdir,
                case_id=f"{rdir.name}/tail({death_cause or 'frames'})",
                kind="death_tail" if death_cause else "rush_clip",
                detector=detector,
                bot_cfg=bot_cfg,
                vision_cfg=vision_cfg,
                seed=seed,
                death_cause=death_cause,
            )
            if res_tail is not None and (
                res_tail.rush_frames >= 15
                or death_cause.startswith("fell_in_cliff")
                or death_cause.startswith("hit_")
            ):
                report.cases.append(res_tail)

    return report


def discover_run_dirs(runs_root: Path, last_n: int | None = None) -> list[Path]:
    """Return sorted run-* directories inside ``runs_root``, optionally sliced to the newest ``last_n``."""
    if not runs_root.is_dir():
        return []
    dirs = sorted(p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith("run-"))
    if last_n is not None and last_n > 0:
        dirs = dirs[-last_n:]
    return dirs
