from dataclasses import replace

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import ActionDecision
from coinrush.bot.run_stats import RunStats
from coinrush.bot.tracker import TrackedState
from coinrush.vision.detector import VisionDetector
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
