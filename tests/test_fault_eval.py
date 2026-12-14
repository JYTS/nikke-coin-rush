from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from coinrush import cli
from coinrush.bot import BotConfig, evaluate_fault_bank
from coinrush.vision.config import VisionConfig
from tests.test_vision import _blank_frame, _draw_floor, _draw_hud, _draw_player


def _write_jpg(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def _write_trace(path: Path, times: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "t"])
        for i, t in enumerate(times):
            w.writerow([i, f"{t:.6f}"])


def test_fault_eval_passes_on_clean_synthetic_cases_and_detects_rush_stuck(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run-20261213-000001"
    (run_dir / "meta.json").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(
        json.dumps({"death_cause": "fell_in_cliff"}),
        encoding="utf-8",
    )

    # Death tail: solid floor walking into cliff on right -> must trigger JUMP_TAP before stepping off
    tail_frames: list[np.ndarray] = []
    for k in range(12):
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        cliff_x1 = max(475, 650 - k * 18)
        _draw_floor(f, [(372, cliff_x1)])
        _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
        tail_frames.append(f)
        _write_jpg(run_dir / "frames" / f"{k:06d}.jpg", f)
    _write_trace(run_dir / "bot_trace.csv", [i * 0.03 for i in range(len(tail_frames))])

    # Event clip with RUSH mode neon floor + coins -> should stay grounded & jump for coins
    ev_dir = run_dir / "events" / "00-grapple_whiff"
    rush_frames = 20
    for k in range(rush_frames):
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        cv2.rectangle(f, (445, 62), (500, 118), (240, 200, 40), -1)  # cyan blueprint RUSH badge
        _draw_player(f, cx=445, cy=505, with_eyes=True, shield=False)  # feet ~ 537 (<542)
        if k >= 4:
            cv2.circle(f, (555, 420), 17, (10, 10, 10), -1)
            cv2.circle(f, (555, 420), 14, (30, 205, 240), -1)
        _write_jpg(ev_dir / "frames" / f"{k:06d}.jpg", f)
    _write_trace(ev_dir / "bot_trace.csv", [i * 0.03 for i in range(rush_frames)])

    report_ok = evaluate_fault_bank(
        [run_dir],
        BotConfig(enable_human_jitter=False),
        VisionConfig(),
        seed=0,
    )
    assert report_ok.passed is True
    assert report_ok.total_cases == 2
    assert report_ok.total_rush_stuck == 0
    assert report_ok.total_missed_cliff_jumps == 0
    assert report_ok.total_midair_jump_taps == 0
    assert [comparison.status for comparison in report_ok.whiff_comparisons] == ["insufficient"]

    # Raising grounded_y_min above RUSH standing feet (~537) simulates ground lock -> caught cleanly
    report_fail = evaluate_fault_bank(
        [run_dir],
        BotConfig(grounded_y_min=550.0, enable_human_jitter=False),
        VisionConfig(),
        seed=0,
    )
    assert report_fail.passed is False
    assert report_fail.total_rush_stuck == 1


def test_fault_eval_detects_midair_jump_tap_regression(tmp_path: Path, monkeypatch) -> None:
    from coinrush.bot import fault_eval
    from coinrush.bot.policy import ActionDecision

    run_dir = tmp_path / "runs" / "run-20261213-000003"
    ev_dir = run_dir / "events" / "00-grapple_whiff"
    for k in range(4):
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=360, with_eyes=True, shield=False)  # mid-air feet ~ 392 (< 515)
        _write_jpg(ev_dir / "frames" / f"{k:06d}.jpg", f)
    _write_trace(ev_dir / "bot_trace.csv", [i * 0.03 for i in range(4)])

    calls = {"n": 0}

    def _fake_step(self, ts):
        calls["n"] += 1
        if calls["n"] == 2:
            return ActionDecision(True, "JUMP_TAP", "jump_rush_chandelier")
        return ActionDecision(False, "IDLE", "hold_none")

    monkeypatch.setattr(fault_eval.BotPolicy, "step", _fake_step)
    report = evaluate_fault_bank([run_dir], BotConfig(enable_human_jitter=False), VisionConfig(), seed=0)
    assert report.passed is False
    assert report.total_midair_jump_taps == 1


def test_fault_eval_cli_invocation_and_argument_validation(tmp_path: Path) -> None:
    assert cli.main(["fault-eval", "--last", "0"]) == 2
    assert cli.main(["fault-eval", str(tmp_path / "does-not-exist")]) == 2

    run_dir = tmp_path / "run-20261213-000002"
    f = _blank_frame()
    _draw_hud(f, hp_frac=0.8)
    _draw_floor(f, [(372, 908)])
    _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
    _write_jpg(run_dir / "frames" / "000000.jpg", f)
    _write_trace(run_dir / "bot_trace.csv", [0.0])
    assert cli.main(["fault-eval", str(run_dir), "--no-jitter"]) == 0


def test_fault_eval_skips_corrupt_frames_and_catches_late_missed_cliff(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-20261213-000003"
    (run_dir / "meta.json").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps({"death_cause": "fell_in_cliff"}), encoding="utf-8")

    # Early obstacle triggers JUMP_TAP at t=0.00..0.09, then a corrupt/wrong-shape frame is skipped,
    # then cliff approaches at t=1.20 without a fresh evade (e.g. jump_cooldown_s=5.0 prevents 2nd jump)
    for k in range(3):
        f = _blank_frame()
        _draw_hud(f, hp_frac=0.8)
        _draw_floor(f, [(372, 908)])
        _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
        cv2.rectangle(f, (530, 530), (575, 560), (25, 30, 210), -1)  # early table obstacle
        _write_jpg(run_dir / "frames" / f"{k:06d}.jpg", f)

    # Corrupt byte frame + wrong-resolution frame -> must be skipped safely without crashing
    (run_dir / "frames" / "000003.jpg").write_bytes(b"not-a-jpeg")
    small = np.zeros((100, 100, 3), dtype=np.uint8)
    _write_jpg(run_dir / "frames" / "000004.jpg", small)

    f_cliff = _blank_frame()
    _draw_hud(f_cliff, hp_frac=0.8)
    _draw_floor(f_cliff, [(372, 480)])  # cliff edge at +35px ahead of 445
    _draw_player(f_cliff, cx=445, cy=528, with_eyes=True, shield=False)
    _write_jpg(run_dir / "frames" / "000005.jpg", f_cliff)

    _write_trace(run_dir / "bot_trace.csv", [0.00, 0.03, 0.06, 0.50, 0.80, 1.20])

    # Long cooldown prevents jumping at the 2nd hazard: early obstacle jump MUST NOT mask it
    report = evaluate_fault_bank(
        [run_dir],
        BotConfig(jump_cooldown_s=5.0, enable_human_jitter=False),
        VisionConfig(),
        seed=0,
    )
    assert report.passed is False
    assert report.total_missed_cliff_jumps == 1


def test_fault_eval_late_press_cannot_hide_a_missed_cliff(tmp_path: Path, monkeypatch) -> None:
    from coinrush.bot import fault_eval
    from coinrush.bot.policy import ActionDecision

    run_dir = tmp_path / "run-20261214-004004"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text('{"death_cause": "fell_in_cliff"}', encoding="utf-8")
    for idx, edge in enumerate((480, 432)):
        f = _blank_frame()
        _draw_hud(f)
        _draw_floor(f, [(372, edge)])
        _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
        _write_jpg(run_dir / "frames" / f"{idx:06d}.jpg", f)
    _write_trace(run_dir / "bot_trace.csv", [0.0, 0.03])

    def late_cliff_jump(self, ts):
        if ts.t > 0.0:
            return ActionDecision(True, "JUMP_TAP", "jump_cliff")
        return ActionDecision(False, "IDLE", "hold_none")

    monkeypatch.setattr(fault_eval.BotPolicy, "step", late_cliff_jump)
    report = evaluate_fault_bank([run_dir], BotConfig(), VisionConfig())
    assert report.total_missed_cliff_jumps == 1
    assert not report.passed


def test_fault_eval_terminal_oracle_detects_input_when_guard_is_bypassed(tmp_path: Path, monkeypatch) -> None:
    from coinrush.bot import fault_eval

    run_dir = tmp_path / "run-20261214-010904"
    empty_hp = _blank_frame()
    _draw_hud(empty_hp, hp_frac=0.0)
    false_playing = _blank_frame()
    _draw_hud(false_playing, hp_frac=0.3)
    for idx, frame in enumerate((empty_hp, empty_hp, false_playing)):
        _write_jpg(run_dir / "frames" / f"{idx:06d}.jpg", frame)
    with (run_dir / "bot_trace.csv").open("w", encoding="utf-8", newline="") as f_csv:
        w = csv.writer(f_csv)
        w.writerow(["idx", "t", "game_state", "eff_y", "has_ground", "space_down"])
        w.writerow([0, 0.0, "game_over_pending", "", 0, 0])
        w.writerow([1, 0.03, "game_over_pending", "", 0, 0])
        w.writerow([2, 1.50, "playing", "", 0, 1])

    cfg = BotConfig(enable_human_jitter=False)
    report = evaluate_fault_bank([run_dir], cfg, VisionConfig())
    assert report.passed
    assert report.total_terminal_frames == 3
    assert report.total_terminal_input_frames == 0
    assert report.total_legacy_terminal_input_frames == 1

    monkeypatch.setattr(fault_eval.TerminalStateGuard, "update", lambda self, t, p: p)
    report = evaluate_fault_bank([run_dir], cfg, VisionConfig())
    assert not report.passed
    assert report.total_terminal_input_frames == 1


def test_fault_eval_cutoff_and_reports_empty_and_missing_data(tmp_path: Path, capsys) -> None:
    from coinrush.bot.fault_eval import discover_run_dirs
    from coinrush.config import AppConfig

    cfg = AppConfig()
    cfg.recording.dir = str(tmp_path)
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "run-20261214-010904"
    ev_dir = run_dir / "events" / "00-rush_entry"
    (ev_dir / "frames").mkdir(parents=True)
    (ev_dir / "frames" / "000001.jpg").write_bytes(b"corrupt")
    _write_trace(ev_dir / "bot_trace.csv", [0.0, 0.03, 0.06])
    (runs_root / "run-20261214-010905").mkdir()
    assert discover_run_dirs(runs_root, through="20261214-010904") == [run_dir]
    report = evaluate_fault_bank([run_dir], BotConfig(), VisionConfig())
    assert not report.passed
    assert [c.case_id for c in report.skipped_cases] == [f"{run_dir.name}/00-rush_entry"]
    assert report.total_valid_frames == 0
    assert report.total_skipped_frames == 3
    assert cli.cmd_fault_eval(cfg, [], through="20261214-010904") == 2
    output = capsys.readouterr().out
    assert "缺失或损坏帧=3" in output
    assert "rush_entry" in output
    assert cli.cmd_fault_eval(cfg, [], through="20261214-010903") == 2
    assert "有效样本=0/0" in capsys.readouterr().out
    assert cli.cmd_fault_eval(cfg, [], through="20261214-10600") == 2

    _write_jpg(ev_dir / "frames" / "000002.jpg", _blank_frame())
    report = evaluate_fault_bank([run_dir], BotConfig(), VisionConfig())
    assert report.passed
    assert not report.skipped_cases
    assert report.total_valid_frames == 1
    assert report.total_skipped_frames == 2


def test_fault_eval_keeps_low_hp_playable_despite_legacy_pending_label(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-20261212-192240"
    frame = _blank_frame()
    _draw_hud(frame, hp_frac=0.0)
    vcfg = VisionConfig()
    cv2.rectangle(frame, (vcfg.hp_x1, vcfg.hp_y1), (vcfg.hp_x1 + 115, vcfg.hp_y2), (20, 110, 245), -1)
    _draw_floor(frame, [(372, 480)])
    _draw_player(frame, cx=445, cy=528, with_eyes=True, shield=False)
    for idx in range(2):
        _write_jpg(run_dir / "frames" / f"{idx:06d}.jpg", frame)
    with (run_dir / "bot_trace.csv").open("w", encoding="utf-8", newline="") as f_csv:
        w = csv.writer(f_csv)
        w.writerow(["idx", "t", "game_state"])
        w.writerow([0, 0.0, "game_over_pending"])
        w.writerow([1, 0.03, "game_over_pending"])

    report = evaluate_fault_bank([run_dir], BotConfig(enable_human_jitter=False), vcfg)
    assert report.passed
    assert report.total_valid_frames == 2
    assert report.total_terminal_frames == 0



@pytest.mark.parametrize(
    ("shift", "missing", "status"),
    [
        (0, None, "same_frame"),
        (-2, None, "earlier"),
        (2, None, "later"),
        (None, None, "not_replayed"),
        (None, "both", "insufficient"),
        (None, "trace", "insufficient"),
        (0, "tail", "same_frame"),
    ],
)
def test_whiff_compares_one_event_against_overlapping_death_tail(
    tmp_path, monkeypatch, capsys, shift, missing, status,
):
    from coinrush.bot import fault_eval
    from coinrush.bot.policy import ActionDecision
    from coinrush.config import AppConfig
    from coinrush.vision.types import BBox, Chandelier

    run_dir = tmp_path / "run-20261214-010000"
    event_dir = run_dir / "events" / "00-grapple_whiff"
    # Both clips contain the same captured attempt, with independent time origins.
    times = [i * 0.031 + i * i * 0.0003 for i in range(24)]
    detail = {"hold_s": round(times[18] - times[12], 3), "feet_y": 562.0}
    frame = _blank_frame()
    _draw_hud(frame)
    _draw_floor(frame, [(372, 908)])
    _draw_player(frame, cx=445, cy=528, with_eyes=True, shield=False)

    for clip, start, end in ((run_dir, 0, 24), (event_dir, 5, 21)):
        clip.mkdir(parents=True, exist_ok=True)
        with (clip / "bot_trace.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "t", "game_state", "eff_y", "bot_state", "reason", "space_down"])
            for idx, source in enumerate(range(start, end)):
                grappling = 2 <= source <= 4 or 12 <= source <= 19
                reason = "grapple_hold" if grappling else "hold_none"
                if source in (2, 12):
                    reason = "grapple_chandelier"
                writer.writerow([
                    idx, f"{times[source] - times[start]:.6f}", "playing", 562.0 if source == 18 else 540,
                    "GRAPPLING" if grappling else "IDLE", reason,
                    "" if missing == "trace" and source == 8 else int(grappling),
                ])
                path = clip / "frames" / f"{idx:06d}.jpg"
                if source == 12 and (missing == "both" or (missing == "tail" and clip == run_dir)):
                    if clip == run_dir:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(b"not a frame")
                else:
                    _write_jpg(path, frame)

    # The run summary is sufficient when a legacy clip lacks its own meta.json.
    (run_dir / "meta.json").write_text(json.dumps({
        "death_cause": "fell_in_cliff_after_grapple",
        "events": [{"kind": "grapple_whiff", "dir": "events/00-grapple_whiff", "detail": detail}],
    }), encoding="utf-8")
    track = fault_eval.PerceptionTracker.update
    chandelier = Chandelier(BBox(545, 150, 665, 270), 605, 200, 160)

    def update_with_chandelier(self, t, perception):
        return replace(track(self, t, perception), valid_chandeliers=(chandelier,))

    calls = []
    shot_t = times[12 + shift] if shift is not None else -1.0

    def step(self, ts):
        calls.append(ts.t)
        expected_t = shot_t - times[5] if missing == "tail" else shot_t
        if abs(ts.t - expected_t) < 0.000001:
            return ActionDecision(True, "GRAPPLING", "grapple_chandelier")
        return ActionDecision(False, "IDLE", "hold_none")

    monkeypatch.setattr(fault_eval.PerceptionTracker, "update", update_with_chandelier)
    monkeypatch.setattr(fault_eval.BotPolicy, "step", step)
    cfg = AppConfig()
    report = evaluate_fault_bank([run_dir], cfg.bot, cfg.vision)
    assert report.passed
    assert len(calls) == 40 - {"tail": 1, "both": 2}.get(missing, 0)
    assert len(report.whiff_comparisons) == 1
    comparison = report.whiff_comparisons[0]
    assert comparison.status == status
    expected_idx = 7 if missing == "tail" else 12
    assert comparison.source == ("event" if missing == "tail" else "tail")
    assert comparison.recorded_idx == expected_idx
    if shift is not None:
        assert comparison.replay_idx == expected_idx + shift
        assert comparison.delta_ms == pytest.approx((times[12 + shift] - times[12]) * 1000)
    else:
        assert comparison.replay_idx is None
        assert comparison.delta_ms is None

    if shift == 2:
        assert cli.cmd_fault_eval(cfg, [str(run_dir)]) == 0
        output = capsys.readouterr().out
        assert "历史空钩事件=1" in output
        assert "延后 2 帧" in output
        assert "回归判据全部通过" in output

    if shift == 0 and missing is None:
        # A recorded grapple and the fall classification alone do not label a whiff.
        event_dir.rename(run_dir / "unlabelled")
        (run_dir / "meta.json").write_text('{"death_cause":"fell_in_cliff_after_grapple"}', encoding="utf-8")
        report = evaluate_fault_bank([run_dir], cfg.bot, cfg.vision)
        assert report.passed
        assert not report.whiff_comparisons



def test_fault_eval_counts_metadata_without_clip_and_whiffs_without_event(tmp_path) -> None:
    frame = _blank_frame()
    _draw_hud(frame)
    _write_jpg(tmp_path / "frames" / "000000.jpg", frame)
    (tmp_path / "meta.json").write_text(json.dumps({
        "events": [{"kind": "grapple_whiff", "dir": "events/03-grapple_whiff"}],
        "run_stats": {"grapple_whiffs": 3},
    }), encoding="utf-8")
    report = evaluate_fault_bank([tmp_path], BotConfig(), VisionConfig())
    assert report.passed
    assert len(report.whiff_comparisons) == 1
    assert report.whiff_comparisons[0].status == "insufficient"
    assert report.whiffs_without_event == 2



def test_fault_eval_cli_summarizes_whiffs_with_recent_details_by_default(tmp_path, monkeypatch, capsys) -> None:
    from coinrush.bot.fault_eval import FaultCaseResult, FaultEvalReport, WhiffComparison, WhiffPullEvidence

    report = FaultEvalReport(
        runs_scanned=1,
        cases=[FaultCaseResult("tail", "death_tail", 1)],
        whiff_comparisons=[
            WhiffComparison(
                f"run/{idx:02d}-grapple_whiff", "not_replayed", pull=WhiffPullEvidence(8, 11, 63.0) if idx == 9 else None,
            )
            for idx in reversed(range(10))
        ],
    )
    monkeypatch.setattr(cli, "evaluate_fault_bank", lambda *args, **kwargs: report)
    assert cli.main(["fault-eval", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "窗口内未复现=10" in output
    assert "有拉升证据的疑似误报=1" in output
    assert "事件帧 8–11 拉升 63 px" in output
    assert output.count("-grapple_whiff") == 8
    assert "run/00-grapple_whiff" not in output
    assert "run/09-grapple_whiff" in output
    assert "另有 2 条" in output
    assert cli.main(["--verbose", "fault-eval", str(tmp_path)]) == 0
    assert capsys.readouterr().out.count("-grapple_whiff") == 10


@pytest.mark.parametrize("missing", [None, "tail", "both"])
def test_fault_eval_release_difference_uses_original_frame_and_deduplicates(tmp_path, monkeypatch, missing):
    from coinrush.bot import fault_eval
    from coinrush.bot.policy import ActionDecision
    from coinrush.bot.tracker import TrackedState
    from coinrush.vision.detector import VisionDetector

    frame = _blank_frame()
    _draw_hud(frame)
    original = VisionDetector().analyze(frame)
    tracked = TrackedState(0.0, original, 600.0, 442.0, 0.0, False, ())
    monkeypatch.setattr(fault_eval.VisionDetector, "analyze", lambda *_: original)
    monkeypatch.setattr(fault_eval.PerceptionTracker, "update", lambda self, t, perc: replace(tracked, t=t))
    monkeypatch.setattr(fault_eval.BotPolicy, "step", lambda *_: ActionDecision(True, "GRAPPLING", "grapple_hold"))

    run = tmp_path / "run"
    event = run / "events" / "00-rush_entry"
    for clip, first in ((run, 0), (event, 2)):
        frames = clip / "frames"
        frames.mkdir(parents=True)
        with (clip / "bot_trace.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "t", "eff_y", "reason", "space_down", "bot_state"])
            for idx, source in enumerate(range(first, 9)):
                held = source < 5
                reason = "grapple_hold" if held else "grapple_release" if source == 5 else "hold_none"
                writer.writerow([idx, f"{(source - first) * .03:.6f}", 283 if source == 5 else 420,
                                 reason, int(held), "GRAPPLING" if held else "IDLE"])
                if not (source == 5 and (missing == "both" or missing == "tail" and clip == run)):
                    (frames / f"{idx:06d}.jpg").touch()
    monkeypatch.setattr(fault_eval, "_read_bgr_image", lambda _: frame)
    report = evaluate_fault_bank([run], BotConfig(), VisionConfig())
    if missing == "both":
        assert not report.release_comparisons
    else:
        comparison, = report.release_comparisons
        assert comparison.idx == (3 if missing == "tail" else 5)
        assert (comparison.recorded_y, comparison.replay_y) == (283, 442)
        assert comparison.replay_reason == "grapple_hold"
        assert comparison.replay_space_down


@pytest.mark.parametrize(
    ("hp", "rush_at", "missing", "status"),
    [
        ([.92, .92, .03, .34, .78, .81, .85, .89], 7, None, "rush_fill"),
        ([.59, .59, .59, .49, .49, .49, .49, .49, .49], None, None, "sustained_drop"),
        ([.92, .92, .03, .34, .78, .81, .85, .89], 7, 7, "insufficient"),
    ],
)
def test_fault_eval_classifies_damage_with_original_hp_and_legacy_rush_fallback(hp, rush_at, missing, status):
    from coinrush.bot.fault_eval import _ClipTrace, _ReplayFrame, _diagnose_damage

    trace = _ClipTrace()
    for idx, ratio in enumerate(hp):
        trace.recorded[idx] = {"t": f"{idx * .031:.6f}", "hp_ratio": str(ratio)}
        if idx != missing:
            trace.replay[idx] = _ReplayFrame(None, "hold_none", False, ratio + .003, idx == rush_at, False)
    after = .81 if rush_at else .49
    result = _diagnose_damage("test", trace, {"hp_before": hp[0], "hp_after": after})
    assert result.status == status
    assert result.replay_hp == pytest.approx(after + .003)
    assert result.rush_ms == (pytest.approx(62) if status == "rush_fill" else None)


@pytest.mark.parametrize(
    ("hp", "rush_at", "changed_row", "status"),
    [
        ([.45, .45, .45, .02, .32, .78, .82, .86], 7, {}, "rush_fill"),
        ([.45, .45, .45, .02, .32, .78, .82, .86], None, {}, "insufficient"),
        ([.45, .45, .45, .02, .32, .78, .82, .86], 7, {"t": ".201"}, "insufficient"),
        ([.45, .45, .45, .02, .32, .78, .82, .86], 7, {"hp_ratio": ""}, "insufficient"),
        ([.45, .45, .45, .02, .32, .78, .82, .86], 7, {"is_transition": "1"}, "insufficient"),
        ([.45, .45, .45, .02, .32, .78, .82, .86], 7, {"game_state": "settlement"}, "insufficient"),
        ([.45, .45, .45, .34, .32, .31, .28, .24, .22], None, {}, "sustained_drop"),
    ],
    ids=["fill", "no-recorded-rush", "gap", "missing-hp", "transition", "settlement", "continued-drop"],
)
def test_fault_eval_uses_contiguous_recorded_low_hp_evidence(hp, rush_at, changed_row, status):
    from coinrush.bot.fault_eval import _ClipTrace, _ReplayFrame, _diagnose_damage

    trace = _ClipTrace()
    for idx, ratio in enumerate(hp):
        trace.recorded[idx] = {
            "t": f"{idx * .033:.6f}", "hp_ratio": str(ratio), "is_rush": str(int(idx == rush_at)),
            "is_transition": "0", "game_state": "playing",
        }
        trace.replay[idx] = _ReplayFrame(None, "hold_none", False, ratio, idx == 7, False)
    trace.recorded[5].update(changed_row)
    result = _diagnose_damage("test", trace, {"hp_before": .45, "hp_after": .32})
    assert result.idx == 4
    assert result.status == status
    assert result.rush_ms == (pytest.approx(99) if status == "rush_fill" else None)


@pytest.mark.parametrize(
    ("idx", "change", "suspected"),
    [
        (0, {}, True),
        (8, {"player_detected": "0", "raw_y": ""}, False),
        (8, {"raw_y": "280.0"}, False),
        (9, {"raw_y": "529.0", "eff_y": "529.0"}, False),
        (10, {"bot_state": "IDLE", "space_down": "0", "reason": "grapple_release"}, False),
        (11, {"t": ".504"}, False),
        (7, {"next_ch_dist": "95.0"}, False),
        (10, {"next_ch_dist": "180.0"}, False),
        (8, {"has_ground": "1"}, False),
    ],
    ids=[
        "continuous-pull", "player-missing", "filtered-outlier", "downward-step", "released", "capture-gap",
        "distant-light", "another-target", "ground-under-player",
    ],
)
def test_fault_eval_marks_whiff_only_with_observed_pull(idx, change, suspected):
    from coinrush.bot.fault_eval import _ClipTrace, _diagnose_whiff

    trace = _ClipTrace()
    for i in range(12):
        y = [340, 345, 381, 409, 476, 504, 532, 524, 526, 516, 478, 463][i]
        distance = [None, 265, 248, 223, 196, 148, 95, 71, 22, None, None, None][i]
        trace.recorded[i] = {
            "t": f"{i * .037:.6f}", "game_state": "playing", "is_rush": "0", "is_transition": "0",
            "raw_y": str(y), "eff_y": str(y), "player_detected": "1", "grounded": "0", "has_ground": "0",
            "next_cliff": "0", "ch_count": "1", "next_ch_dist": str(distance) if distance is not None else "",
            "bot_state": "GRAPPLING" if i else "IDLE", "space_down": "1" if i else "0",
            "reason": "grapple_chandelier" if i == 1 else "grapple_hold" if i else "hold_none",
        }
    trace.recorded[idx].update(change)
    result = _diagnose_whiff("test", trace, {"hold_s": .259, "feet_y": 526}, None)
    assert result.status == "insufficient"  # Raw evidence and replay timing are independent.
    assert result.recorded_idx == 1
    if suspected:
        assert (result.pull.event_idx, result.pull.rise_idx, result.pull.lift_px) == (8, 11, 63.0)
    else:
        assert result.pull is None
