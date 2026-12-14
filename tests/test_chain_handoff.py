from __future__ import annotations

import random

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.sim.physics import NoiseProfile, SimChandelier, SimObstacle, SimWorld, WorldConfig
from coinrush.vision.types import BBox, Chandelier, FramePerception, GameState, Obstacle, PlayerState


def _airborne(
    t: float,
    feet: int,
    vy: float,
    lamp_dx: int | None = None,
    *,
    lamp_bottom: int = 325,
    vx: float = 781.0,
) -> TrackedState:
    lamps = ()
    if lamp_dx is not None:
        cx = 445 + lamp_dx
        lamps = (Chandelier(BBox(cx - 73, 252, cx + 73, lamp_bottom), cx, lamp_bottom, lamp_dx),)
    p = FramePerception(
        state=GameState.PLAYING,
        hp_ratio=0.43,
        player=PlayerState(True, BBox(413, feet - 55, 477, feet), float(feet), False, False),
        has_ground_under_player=True,
        cliffs=(),
        next_cliff_dist_px=None,
        obstacles=(Obstacle("laser", BBox(372, 539, 900, 552), -73.0),),
        chandeliers=lamps,
        collectibles=(),
        infer_ms=0.0,
    )
    return TrackedState(t, p, vx, float(feet), vy, False, lamps)


def _released_after_swing() -> BotPolicy:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    first = policy.step(_airborne(0.077, 413, -350.0, 221, vx=759.0))
    assert first.reason == "grapple_chandelier"
    release = policy.step(_airborne(0.603, 295, -750.0, vx=739.0))
    assert release.reason == "grapple_release"
    assert not release.desired_space_down
    return policy


def test_laser_handoff_can_catch_before_distance_only_window() -> None:
    policy = _released_after_swing()
    assert not policy.step(_airborne(0.884, 313, 646.0, 285, vx=806.0)).desired_space_down
    assert not policy.step(_airborne(0.907, 323, 483.0, 271, vx=783.0)).desired_space_down
    decision = policy.step(_airborne(0.932, 357, 1144.0, 242, lamp_bottom=323, vx=783.0))
    assert decision.reason == "grapple_chandelier"


def test_laser_handoff_keeps_reachable_lamp_beyond_the_emergency_distance() -> None:
    policy = _released_after_swing()
    assert not policy.step(_airborne(0.917, 343, 797.0, 344, lamp_bottom=332, vx=740.0)).desired_space_down
    decision = policy.step(_airborne(0.941, 375, 1009.0, 331, lamp_bottom=333, vx=740.0))
    assert decision.reason == "grapple_chandelier"


def test_laser_handoff_rejects_late_distance_only_shot() -> None:
    policy = _released_after_swing()
    decision = policy.step(_airborne(0.980, 412, 1099.0, 199, lamp_bottom=333, vx=810.0))
    assert not decision.desired_space_down


def test_laser_handoff_does_not_shoot_at_lamp_already_overhead() -> None:
    policy = _released_after_swing()
    decision = policy.step(_airborne(0.82, 310, 180.0, 48, lamp_bottom=347))
    assert not decision.desired_space_down


@pytest.mark.parametrize(
    ("speed", "beam_start", "lamp_gap", "beam_trail", "second_lamp_top", "noisy"),
    [
        (560.0, 480.0, 390.0, 170.0, 252.0, False),
        (640.0, 440.0, 570.0, 120.0, 272.0, True),
    ],
)
def test_chained_grapples_clear_a_continuous_laser_in_closed_loop(
    speed: float,
    beam_start: float,
    lamp_gap: float,
    beam_trail: float,
    second_lamp_top: float,
    noisy: bool,
) -> None:
    first_lamp_x = 450.0
    second_lamp_x = first_lamp_x + lamp_gap
    settings = WorldConfig(sim_fps=30.0, start_vx_px_s=speed, max_vx_px_s=speed, max_episode_s=4.0)
    noise = NoiseProfile(enabled=noisy)
    world = SimWorld(
        cliffs=(),
        obstacles=(SimObstacle("laser", beam_start, second_lamp_x + beam_trail, 539.0, 552.0),),
        chandeliers=(
            SimChandelier(1, first_lamp_x, first_lamp_x + 146.0),
            SimChandelier(2, second_lamp_x, second_lamp_x + 146.0, second_lamp_top, second_lamp_top + 73.0),
        ),
        world_cfg=settings,
        noise_cfg=noise,
        noise_rng=random.Random(1_000_004),
    )
    cfg = BotConfig(default_vx_px_s=speed, enable_human_jitter=noisy)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg, rng=random.Random(2_000_004))
    timing_rng = random.Random(3_000_004)
    caught = set()
    while not world.done:
        decision = policy.step(tracker.update(world.t, world.observe()))
        jitter = timing_rng.uniform(-noise.frame_dt_jitter_frac, noise.frame_dt_jitter_frac) if noisy else 0.0
        world.step((1.0 + jitter) / settings.sim_fps, decision.desired_space_down)
        if world.attached_ch is not None:
            caught.add(world.attached_ch.cid)

    assert caught == {1, 2}
    assert world.damage_hits == 0
    assert world.grapple_whiffs == 0
