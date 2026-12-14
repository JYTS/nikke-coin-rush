import csv
from dataclasses import replace

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.flight_log import _write_clip_bundle
from coinrush.bot.policy import ActionDecision
from coinrush.bot.run_stats import RunStats
from coinrush.bot.tracker import TrackedState
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import BBox, PlayerState
from tests.test_bot_runner import _jump_frame


def test_run_stats_freezes_completed_and_pending_clips_at_their_own_tails() -> None:
    detector = VisionDetector()
    frame = _jump_frame()
    perception = detector.analyze(frame)
    run = RunStats(BotConfig(max_events_per_run=2), detector.config)
    run.start(0.0, True)

    def observe(t: float, hp: float, *, rush: bool = False, action: str = "IDLE") -> None:
        tracked = TrackedState(t, replace(perception, hp_ratio=hp, is_rush=rush), 600.0, 528.0, 0.0, True, ())
        decision = ActionDecision(action == "JUMP_TAP", action, "test")
        run.observe_playing(
            frame, tracked, decision, grab_ms=1.0, space_down=decision.desired_space_down,
            space_pressed=False, input_interrupted=False,
        )

    observe(0.0, 0.80, action="JUMP_TAP")
    observe(0.0625, 0.55, action="JUMP_TAP")
    observe(0.125, 0.55)
    for index in range(1, 15):
        observe(0.125 + index * 0.0625, 0.55)
    observe(1.125, 0.55, rush=True)
    observe(1.1875, 0.55, rush=True)
    observe(1.25, 0.55)
    observe(1.3125, 0.55, rush=True)  # Still within the RUSH entry cooldown.
    observe(4.0, 0.55)
    observe(4.25, 0.55, rush=True)  # Count this entry even though the clip cap is full.

    stats = run.summary()
    entries, events = run.snapshot_trace()
    observe(4.3125, 0.55, rush=True)
    assert stats["frames"] == len(entries) == 23
    assert stats["jumps"] == stats["damage_hits"] == 1
    assert stats["rush_entries"] == 2
    assert entries[-1].t == 4.25
    assert [(event.kind, event.run_t, event.entries[-1].t) for event in events] == [
        ("damage_hit", 0.125, 1.0),
        ("rush_entry", 1.125, 4.25),
    ]
    assert events[0].detail == {"hp_before": 0.8, "hp_after": 0.55, "delta": 0.25}
    assert len(run.snapshot_trace()[0]) == len(entries) + 1


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ([(0.06, .04), (0.09, .35), (0.12, .78), (0.15, .81), (0.18, .85), (0.21, .89)], 0),
        ([(0.06, .72), (0.09, .72), (0.12, .90)], 1),
        ([(0.06, .04), (0.09, .35), (0.12, .78), (0.15, .81), (0.34, .89)], 1),
        ([(0.06, .04), (0.09, .35), (0.12, .78), (0.15, .81)], 1),
        ([(0.06, .04), (0.09, .35), (0.12, .78), (0.15, .81), (0.18, .84)], 1),
    ],
    ids=["rush-fill", "stable-hit-before-rush", "rush-too-late", "truncated-fill", "unconfirmed-rush-fill"],
)
def test_damage_waits_only_for_a_fast_rush_fill(samples, expected):
    detector = VisionDetector()
    frame = _jump_frame()
    perception = detector.analyze(frame)
    run = RunStats(BotConfig(max_events_per_run=1), detector.config)
    run.start(0.0, True)
    for t, hp in [(0.0, .92), (0.03, .92), *samples]:
        rush = (t, hp) == samples[-1] and hp >= .84
        tracked = TrackedState(t, replace(perception, hp_ratio=hp, is_rush=rush), 600.0, 528.0, 0.0, True, ())
        run.observe_playing(
            frame, tracked, ActionDecision(False, "IDLE", "test"),
            grab_ms=1.0, space_down=False, space_pressed=False, input_interrupted=False,
        )
    assert run.summary()["damage_hits"] == expected
    _, events = run.snapshot_trace()
    assert [event.kind for event in events] == ["damage_hit" if expected else "rush_entry"]
    hits = [event for event in events if event.kind == "damage_hit"]
    assert len(hits) == expected
    if hits:
        assert hits[0].run_t == (0.09 if samples[0][1] == .72 else 0.15)


def test_trace_preserves_raw_player_when_tracker_filters_detection(tmp_path):
    detector = VisionDetector()
    frame = _jump_frame()
    raw_player = PlayerState(True, BBox(422, 237, 464, 283), 283.0, False, False)
    filtered = replace(detector.analyze(frame), player=PlayerState(False, None, None, False, False))
    tracked = TrackedState(0.0, filtered, 600.0, 442.0, 0.0, False, ())
    run = RunStats(BotConfig(), detector.config)
    run.start(0.0, True)
    run.observe_playing(
        frame, tracked, ActionDecision(False, "IDLE", "test"), grab_ms=1.0, space_down=False,
        space_pressed=False, input_interrupted=False, raw_player=raw_player,
    )
    entries, _ = run.snapshot_trace()
    assert not entries[0].perception.player.detected
    _write_clip_bundle(tmp_path, entries, detector.config)
    with (tmp_path / "bot_trace.csv").open(encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["player_detected"] == "1"
    assert row["player_bbox"] == "422 237 464 283"
    assert (row["raw_y"], row["eff_y"]) == ("283.0", "442.0")


@pytest.mark.parametrize(
    ("prefix", "following", "expected"),
    [
        ([.45, .45, .45, .02, .32], [.78, .82, .86], 0),
        ([.45, .45, .45, .02, .32], [.78, .82], 1),
        ([.45, .45, .45, .02, .32], [.78, .82, .85, .88, .91, .86], 1),
        ([.45, .45, .45, .02, .32], [.86, .82], 1),
        ([.45, .45, .45, .02, .32], [None, .82, .86], 1),
        ([.45, .45, .45, .02, .32], ["gap", .78, .86], 1),
        ([.45, .45, .45, .02, .32], ["pause", .78, .82, .86], 1),
        ([.45, .45, .45, .02, .32], ["terminal", .78, .82, .86], 1),
        ([.45, .45, .45, .02, .32], ["transition", .78, .82, .86], 1),
        ([.45, .45, .45, .02, .32], [.32, .32, .86], 1),
        ([.45, .45, .45, .02, .32], [.78, .65, .86], 1),
        ([.45, .45, .45, .33, .32], [.31, .30, .86], 1),
        ([.45, .425, .418, .02, .32], [.78, .82, .86], 1),
        ([.45, .45, None, .02, .32], [.78, .82, .86], 1),
    ],
    ids=[
        "fill", "no-rush-evidence", "late-rush", "rush-before-observed-rise", "missing-hp", "capture-gap",
        "paused", "settlement", "transition",
        "plateau-before-rush", "reversal-before-rush", "continued-damage", "unstable-baseline", "missing-pre-fill",
    ],
)
def test_low_hp_rush_fill_preserves_unconfirmed_damage(prefix, following, expected):
    detector = VisionDetector()
    frame = _jump_frame()
    perception = detector.analyze(frame)
    run = RunStats(BotConfig(max_events_per_run=1), detector.config)
    run.start(0.0, True)
    decision = ActionDecision(False, "IDLE", "test")
    for i, sample in enumerate([*prefix, *following]):
        if sample == "gap":
            continue
        if sample == "pause":
            run.break_observation("paused")
            continue
        hp = sample if not isinstance(sample, str) else None
        tracked = TrackedState(
            i * .034, replace(perception, hp_ratio=hp, is_rush=sample == .86, is_transition=sample == "transition"),
            600.0, 528.0, 0.0, True, (),
        )
        if sample == "terminal":
            run.observe_game_over(frame, tracked, decision, grab_ms=1.0, space_down=False)
            continue
        run.observe_playing(
            frame, tracked, decision,
            grab_ms=1.0, space_down=False, space_pressed=False, input_interrupted=False,
        )
    assert run.summary()["damage_hits"] == expected
    _, events = run.snapshot_trace()
    assert [event.kind for event in events] == ["damage_hit" if expected else "rush_entry"]
    if expected:
        assert events[0].run_t == pytest.approx(4 * .034)
