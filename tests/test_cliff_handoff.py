from __future__ import annotations

import random
from dataclasses import replace

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker
from coinrush.sim.physics import NoiseProfile, SimChandelier, SimCliff, SimWorld, WorldConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, PlayerState


def _over_cliff(feet_y: int, lamp_left: int) -> FramePerception:
    lamp_box = BBox(lamp_left, 252, lamp_left + 146, 330)
    return FramePerception(
        state=GameState.PLAYING,
        hp_ratio=0.5,
        player=PlayerState(True, BBox(412, feet_y - 55, 470, feet_y), float(feet_y), False, False),
        has_ground_under_player=False,
        cliffs=(CliffSegment(372, 908),),
        next_cliff_dist_px=0.0,
        obstacles=(),
        chandeliers=(Chandelier(lamp_box, lamp_box.cx, 330.0, lamp_box.cx - 445),),
        collectibles=(),
        infer_ms=0.0,
    )


@pytest.mark.parametrize(("wrong_feet", "repeat"), [(283, 1), (290, 3)])
def test_lamp_cannot_replace_an_airborne_player_and_release_the_claw(wrong_feet: int, repeat: int) -> None:
    cfg = BotConfig(default_vx_px_s=800.0, enable_human_jitter=False)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    first = tracker.update(0.0, _over_cliff(430, 613))
    assert policy.step(first).reason == "grapple_chandelier"

    for t, feet_y, lamp_left in [(0.175, 374, 500), (0.20, 411, 480), (0.225, 426, 460), (0.25, 442, 437)]:
        assert policy.step(tracker.update(t, _over_cliff(feet_y, lamp_left))).desired_space_down

    for i in range(repeat):
        t = 0.275 + i * 0.025
        # The mistaken box is on the lamp. The overlap moves left with the scroll.
        frame = _over_cliff(wrong_feet - 2 * i, 416 - 16 * i)
        frame = replace(frame, player=replace(frame.player, bbox=BBox(412, 248, 460, wrong_feet - 2 * i)))
        tracked = tracker.update(t, frame)
        assert policy.step(tracked).reason == "grapple_hold"
        assert tracked.eff_feet_y is not None and tracked.eff_feet_y >= 420.0

    tracked = tracker.update(0.275 + repeat * 0.025, _over_cliff(439, 372))
    assert policy.step(tracked).reason == "grapple_hold"
    assert tracked.eff_feet_y == 439.0


def test_real_fall_can_release_the_claw_near_a_lamp() -> None:
    cfg = BotConfig(default_vx_px_s=800.0, enable_human_jitter=False)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    assert policy.step(tracker.update(0.0, _over_cliff(430, 613))).reason == "grapple_chandelier"

    for t, feet_y, lamp_left in [
        (0.175, 306, 500),
        (0.20, 313, 480),
        (0.225, 322, 460),
        (0.25, 327, 437),
    ]:
        assert policy.step(tracker.update(t, _over_cliff(feet_y, lamp_left))).desired_space_down

    tracked = tracker.update(0.275, _over_cliff(350, 416))
    assert tracked.eff_feet_y == 350.0
    assert policy.step(tracked).reason == "grapple_release"


@pytest.mark.parametrize(
    ("fps", "speed", "first_lead", "lamp_offsets", "seed"),
    [
        (40, 830.0, 75.0, (0.0, 464.0, 912.0), 4),
        (30, 750.0, 235.0, (0.0, 765.0), 4),
        (40, 790.0, 235.0, (0.0, 765.0), 20),
    ],
)
def test_cliff_handoff_lands_after_a_false_player_box_in_closed_loop(
    fps: int, speed: float, first_lead: float, lamp_offsets: tuple[float, ...], seed: int,
) -> None:
    cliff_start = 700.0
    lamp_centers = tuple(cliff_start + first_lead + offset for offset in lamp_offsets)
    cliff_end = lamp_centers[-1] + 220.0
    noise = NoiseProfile(enabled=True)
    world = SimWorld(
        cliffs=(SimCliff(cliff_start, cliff_end),),
        obstacles=(),
        chandeliers=tuple(
            SimChandelier(index, center - 73.0, center + 73.0)
            for index, center in enumerate(lamp_centers, 1)
        ),
        world_cfg=WorldConfig(sim_fps=fps, start_vx_px_s=speed, max_vx_px_s=speed, max_episode_s=5.0),
        noise_cfg=noise,
        noise_rng=random.Random(1_000_000 + seed),
    )
    cfg = BotConfig(default_vx_px_s=speed)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg, rng=random.Random(2_000_000 + seed))
    timing_rng = random.Random(3_000_000 + seed)
    caught = set()
    injected = False
    landed = False
    while not world.done:
        frame = world.observe()
        if (
            not injected
            and world.attached_ch is not None
            and world.attached_ch.cid == 1
            and world.attach_elapsed_s >= 0.12
            and not frame.has_ground_under_player
            and frame.player.feet_y is not None
            and frame.player.feet_y >= 385.0
            and any(ch.bbox.x1 <= 445 <= 462 <= ch.bbox.x2 for ch in frame.chandeliers)
        ):
            # Only the observation changes. The world still owns the swing, claw and landing.
            frame = replace(frame, player=replace(frame.player, bbox=BBox(415, 254, 475, 290), feet_y=290.0))
            injected = True

        decision = policy.step(tracker.update(world.t, frame))
        dt_jitter = timing_rng.uniform(-noise.frame_dt_jitter_frac, noise.frame_dt_jitter_frac)
        world.step((1.0 + dt_jitter) / fps, decision.desired_space_down)
        if world.attached_ch is not None:
            caught.add(world.attached_ch.cid)
        landed = landed or (world.world_x > cliff_end and world.on_ground)

    assert injected
    assert caught == set(range(1, len(lamp_centers) + 1))
    assert landed
    assert world.death_cause == "time_limit"
    assert world.damage_hits == world.grapple_whiffs == 0
