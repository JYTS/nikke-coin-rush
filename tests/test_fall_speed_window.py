from dataclasses import replace

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy, _ray_intercepts_chandelier
from coinrush.bot.tracker import PerceptionTracker
from coinrush.vision.types import (
    BBox,
    Chandelier,
    CliffSegment,
    FramePerception,
    GameState,
    PlayerState,
)


def _light(center_x: int) -> Chandelier:
    bbox = BBox(center_x - 73, 252, center_x + 73, 325)
    return Chandelier(bbox=bbox, anchor_x=center_x, anchor_y=bbox.y2, dist_px=center_x - 445)


def _over_pit(top: int, feet: int, light_center_x: int) -> FramePerception:
    return FramePerception(
        state=GameState.PLAYING,
        hp_ratio=0.43,
        player=PlayerState(
            detected=True,
            bbox=BBox(420, top, 475, feet),
            feet_y=float(feet),
            on_ground=False,
            shielded=False,
        ),
        has_ground_under_player=False,
        cliffs=(CliffSegment(410, 885),),
        next_cliff_dist_px=0.0,
        obstacles=(),
        chandeliers=(_light(light_center_x),),
        collectibles=(),
        infer_ms=0.0,
    )


@pytest.fixture
def fixed_scroll() -> BotConfig:
    return BotConfig(
        default_vx_px_s=660.0,
        min_vx_px_s=660.0,
        max_vx_px_s=660.0,
        enable_human_jitter=False,
    )


def test_downward_bbox_spike_cannot_bypass_the_far_catch_ray(fixed_scroll: BotConfig) -> None:
    tracker = PerceptionTracker(fixed_scroll)
    policy = BotPolicy(fixed_scroll)

    for t, top, feet, light_x in (
        (0.000, 213, 276, 846),
        (0.032, 216, 304, 834),
        (0.067, 269, 321, 808),
        (0.091, 290, 332, 796),
    ):
        tracked = tracker.update(t, _over_pit(top, feet, light_x))
        assert not policy.step(tracked).desired_space_down
    assert 600.0 < tracked.vy_px_s < 900.0

    # A 58.5 px center jump over 26 ms drives the estimate near terminal speed.
    # The light is just outside the emergency distance and the ray has no pull-up room.
    spike = tracker.update(0.117, _over_pit(343, 396, 771))
    assert spike.vy_px_s > 1250.0
    assert not policy.step(spike).desired_space_down

    recoverable = tracker.update(0.150, _over_pit(352, 412, 746))
    assert 0.0 < recoverable.vy_px_s < spike.vy_px_s
    catch = policy.step(recoverable)
    assert catch.desired_space_down
    assert catch.reason == "grapple_chandelier"


def test_slow_frames_keep_the_upward_grapple_guard_until_the_ray_reaches(
    fixed_scroll: BotConfig,
) -> None:
    tracker = PerceptionTracker(fixed_scroll)
    policy = BotPolicy(fixed_scroll)
    assert policy.step(tracker.update(0.000, _over_pit(475, 525, 840))).reason == "jump_cliff"
    assert policy.step(tracker.update(0.057, _over_pit(439, 497, 800))).reason == "tap_hold"
    assert policy.step(tracker.update(0.126, _over_pit(398, 436, 755))).reason == "tap_release"

    rising = tracker.update(0.184, _over_pit(365, 404, 700))
    assert rising.vy_px_s < -500.0
    assert not policy.step(rising).desired_space_down

    near_apex = tracker.update(0.252, _over_pit(362, 400, 655))
    assert rising.vy_px_s < near_apex.vy_px_s < 0.0
    assert policy.step(near_apex).reason == "grapple_chandelier"


@pytest.mark.parametrize(
    ("lag_s", "catch_y", "expected"),
    [
        (0.022, 535.0, True),
        (0.032, 535.0, False),
        (0.032, 560.0, True),
    ],
)
def test_cliff_ray_contact_is_sensitive_to_input_lag_and_pull_up_height(
    lag_s: float, catch_y: float, expected: bool,
) -> None:
    cfg = replace(BotConfig(), grapple_input_lag_s=lag_s)
    assert _ray_intercepts_chandelier(
        410.0, 645.0, 684.0, 445.0, _light(746), cfg, catch_y, catch_top_ratio=0.12,
    ) is expected
