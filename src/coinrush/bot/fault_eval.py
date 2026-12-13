"""Offline regression evaluation against recorded live-run fault clips and death tails."""

from __future__ import annotations

import csv
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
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


@dataclass
class FaultEvalReport:
    runs_scanned: int
    cases: list[FaultCaseResult] = field(default_factory=list)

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
) -> FaultCaseResult:
    frames_dir = clip_dir / "frames"
    paths = sorted(p for p in frames_dir.glob("*") if p.suffix.lower() in (".jpg", ".png"))
    if all(p.stem.isdecimal() for p in paths):
        frame_paths = {int(p.stem): p for p in reversed(paths)}
    else:
        frame_paths = dict(enumerate(paths))
    trace = _load_trace(clip_dir / "bot_trace.csv")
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
        try:
            t = float(row["t"])
        except (KeyError, TypeError, ValueError):
            t = math.nan
        if not math.isfinite(t) or t <= prev_t:
            t = prev_t + (idx - prev_idx) * dt_default
        if idx != prev_idx + 1:
            guard.interrupt()
        prev_t, prev_idx = t, idx

        img_path = frame_paths.get(idx)
        bgr = _read_bgr_image(img_path) if img_path is not None else None
        if bgr is None:
            result.skipped_frames += 1
            guard.interrupt()
            continue
        raw = detector.analyze(bgr)
        perc = guard.update(t, raw)
        ts = tracker.update(t, perc)
        dec = policy.step(ts)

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
        meta_path = rdir / "meta.json"
        death_cause = ""
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict):
                    death_cause = str(meta.get("death_cause") or "")
            except (OSError, ValueError, TypeError):
                death_cause = ""

        before = len(report.cases)
        events_dir = rdir / "events"
        if events_dir.is_dir():
            for ev_dir in sorted(events_dir.iterdir()):
                if not ev_dir.is_dir() or ev_dir.name.partition("-")[2] not in (
                    "damage_hit", "grapple_whiff", "rush_entry",
                ):
                    continue
                report.cases.append(_replay_clip(
                    ev_dir,
                    case_id=f"{rdir.name}/{ev_dir.name}",
                    kind="event",
                    detector=detector,
                    bot_cfg=bot_cfg,
                    vision_cfg=vision_cfg,
                    seed=seed,
                ))

        if (rdir / "frames").is_dir() or (rdir / "bot_trace.csv").is_file():
            report.cases.append(_replay_clip(
                rdir,
                case_id=f"{rdir.name}/tail({death_cause or 'frames'})",
                kind="death_tail" if death_cause else "rush_clip",
                detector=detector,
                bot_cfg=bot_cfg,
                vision_cfg=vision_cfg,
                seed=seed,
                death_cause=death_cause,
            ))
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
