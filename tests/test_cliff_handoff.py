from __future__ import annotations

import random
from dataclasses import replace

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.sim.physics import NoiseProfile, SimChandelier, SimCliff, SimWorld, WorldConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, Obstacle, PlayerState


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


@pytest.mark.parametrize("lamp_disappeared", [False, True])
def test_player_tracking_recovers_immediately_when_the_lamp_explanation_ends(lamp_disappeared: bool) -> None:
    cfg = BotConfig(default_vx_px_s=800.0, enable_human_jitter=False)
    tracker = PerceptionTracker(cfg)
    tracker.update(0.0, _over_cliff(410, 475))
    tracker.update(0.03, _over_cliff(425, 450))
    glitch = _over_cliff(290, 427)
    assert not tracker.update(0.06, glitch).perception.player.detected

    if lamp_disappeared:
        # With no lamp, even a player box at the rejected height is taken normally.
        observed = replace(glitch, chandeliers=())
    else:
        # The player reappears below the same lamp while falling quickly.
        observed = _over_cliff(488, 403)

    recovered = tracker.update(0.09, observed)
    assert recovered.perception.player.detected
    assert recovered.eff_feet_y == observed.player.feet_y
    if not lamp_disappeared:
        assert recovered.vy_px_s > 600.0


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
    ("fps", "speed", "first_lead", "lamp_offsets", "seed", "false_feet"),
    [
        (40, 830.0, 75.0, (0.0, 464.0, 912.0), 4, (283,)),
        (30, 750.0, 235.0, (0.0, 765.0), 4, (283,)),
        (40, 790.0, 235.0, (0.0, 765.0), 20, (283,)),
        (30, 750.0, 235.0, (0.0, 765.0), 57, (290, 288, 286)),
        (30, 790.0, 235.0, (0.0, 765.0), 15, (290, 288, 286)),
        (36, 750.0, 200.0, (0.0, 720.0), 43, (290, 288, 286)),
    ],
)
def test_cliff_handoff_lands_after_a_false_player_box_in_closed_loop(
    fps: int, speed: float, first_lead: float, lamp_offsets: tuple[float, ...], seed: int,
    false_feet: tuple[int, ...],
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
    injected = 0
    landed = False
    while not world.done:
        frame = world.observe()
        starts_on_first_lamp = (
            injected == 0
            and world.attached_ch is not None
            and world.attached_ch.cid == 1
            and world.attach_elapsed_s >= 0.12
            and not frame.has_ground_under_player
            and frame.player.feet_y is not None
            and frame.player.feet_y >= 385.0
            and any(ch.bbox.x1 <= 445 <= 462 <= ch.bbox.x2 for ch in frame.chandeliers)
        )
        if starts_on_first_lamp or 0 < injected < len(false_feet):
            # Only the observation changes. The world still owns the swing, claw and landing.
            feet = false_feet[injected]
            player = replace(frame.player, detected=True, bbox=BBox(415, 254, 475, feet), feet_y=float(feet))
            frame = replace(frame, player=player)
            injected += 1

        decision = policy.step(tracker.update(world.t, frame))
        dt_jitter = timing_rng.uniform(-noise.frame_dt_jitter_frac, noise.frame_dt_jitter_frac)
        world.step((1.0 + dt_jitter) / fps, decision.desired_space_down)
        if world.attached_ch is not None:
            caught.add(world.attached_ch.cid)
        landed = landed or (world.world_x > cliff_end and world.on_ground)

    assert injected == len(false_feet)
    assert caught == set(range(1, len(lamp_centers) + 1))
    assert landed
    assert world.death_cause == "time_limit"
    assert world.damage_hits == world.grapple_whiffs == 0


@pytest.mark.parametrize(
    ("fps", "speed", "first_lead", "offsets", "seed", "lag_s", "hide_next"),
    [
        (30, 750.0, 110.0, (0.0, 420.0, 865.0), 4, 0.022, False),
        (36, 790.0, 110.0, (0.0, 420.0, 865.0), 4, 0.022, False),
        (24, 830.0, 110.0, (0.0, 420.0, 865.0), 604, 0.040, False),
        (30, 750.0, 110.0, (0.0, 420.0, 865.0), 4, 0.022, True),
        (40, 830.0, 75.0, (0.0, 464.0, 912.0), 44, 0.022, False),
        (30, 750.0, 235.0, (0.0, 765.0), 4, 0.022, False),
    ],
)
def test_close_cliff_grapple_chain_lands(
    fps: int,
    speed: float,
    first_lead: float,
    offsets: tuple[float, ...],
    seed: int,
    lag_s: float,
    hide_next: bool,
) -> None:
    cliff_start = 700.0
    centers = tuple(cliff_start + first_lead + offset for offset in offsets)
    cliff_end = centers[-1] + 220.0
    noise = NoiseProfile(enabled=True)
    world = SimWorld(
        cliffs=(SimCliff(cliff_start, cliff_end),),
        obstacles=(),
        chandeliers=tuple(
            SimChandelier(index, center - 73.0, center + 73.0)
            for index, center in enumerate(centers, 1)
        ),
        world_cfg=WorldConfig(
            sim_fps=fps, start_vx_px_s=speed, max_vx_px_s=speed, grapple_lag_s=lag_s, max_episode_s=5.0,
        ),
        noise_cfg=noise,
        noise_rng=random.Random(1_000_000 + seed),
    )
    cfg = BotConfig(default_vx_px_s=speed)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg, rng=random.Random(2_000_000 + seed))
    timing_rng = random.Random(3_000_000 + seed)
    caught = set()
    landed = False
    while not world.done:
        frame = world.observe()
        if hide_next and 1310.0 <= world.world_x <= 1450.0:
            frame = replace(frame, chandeliers=tuple(ch for ch in frame.chandeliers if ch.dist_px < 160.0))
        decision = policy.step(tracker.update(world.t, frame))
        jitter = timing_rng.uniform(-noise.frame_dt_jitter_frac, noise.frame_dt_jitter_frac)
        world.step((1.0 + jitter) / fps, decision.desired_space_down)
        if world.attached_ch is not None:
            caught.add(world.attached_ch.cid)
        landed = landed or (world.world_x > cliff_end and world.on_ground)

    assert landed
    assert world.death_cause == "time_limit"
    assert caught == set(range(1, len(centers) + 1))
    assert world.damage_hits == world.grapple_whiffs == 0


@pytest.mark.parametrize("case", ["crossing", "still_below_lamp", "ground", "laser", "cliff_ends", "no_next"])
def test_early_cliff_release_requires_a_clear_handoff(case: str) -> None:
    cfg = BotConfig(default_vx_px_s=750.0, enable_human_jitter=False)
    policy = BotPolicy(cfg)

    def step(t: float, frame: FramePerception, vy: float = 0.0) -> str:
        ts = TrackedState(t, frame, 750.0, frame.player.feet_y, vy, False, frame.chandeliers)
        return policy.step(ts).reason

    assert step(0.0, _over_cliff(430, 613)) == "grapple_chandelier"
    assert step(0.275, replace(_over_cliff(350, 416), chandeliers=()), 450.0) == "grapple_release"
    assert step(0.42, _over_cliff(304, 464), 386.0) == "grapple_chandelier"

    # Even with the next lamp in range, the high player should keep the claw
    # down while scrolling past the lamp that was just targeted.
    frame = _over_cliff(280, 592)
    assert step(0.68, frame, -120.0) == "grapple_hold"
    frame = _over_cliff(280, 579)
    if case == "still_below_lamp":
        frame = replace(frame, chandeliers=_over_cliff(280, 389).chandeliers + frame.chandeliers)
    elif case == "ground":
        frame = replace(frame, has_ground_under_player=True)
    elif case == "laser":
        frame = replace(frame, obstacles=(Obstacle("laser", BBox(372, 539, 850, 552), -73.0),))
    elif case == "cliff_ends":
        frame = replace(frame, cliffs=(CliffSegment(372, 630), CliffSegment(644, 908)))
    elif case == "no_next":
        frame = replace(frame, chandeliers=())
    reason = step(0.74, frame, -120.0)
    assert reason == ("grapple_release" if case == "crossing" else "grapple_hold")


@pytest.mark.parametrize("high_release", [False, True], ids=["catchable-descent", "high-apex"])
def test_high_release_can_pass_above_a_still_visible_lamp(high_release: bool) -> None:
    speed = 830.0
    policy = BotPolicy(BotConfig(default_vx_px_s=speed, enable_human_jitter=False))

    def step(t: float, feet: int, vy: float, lamp_distance: int) -> str:
        perception = _over_cliff(feet, 445 + lamp_distance - 73)
        tracked = TrackedState(t, perception, speed, float(feet), vy, False, perception.chandeliers)
        return policy.step(tracked).reason

    assert step(0.0, 430, -300.0, 230) == "grapple_chandelier"
    if not high_release:
        assert step(0.43, 430, -150.0, 318) == "grapple_release"
        assert step(0.51, 405, -45.0, 248) == "grapple_chandelier"
        return

    assert step(0.43, 365, -650.0, 318) == "grapple_release"
    # The detector keeps the same lamp visible throughout. Its hit region
    # is below the claw while the player is high and behind it on descent.
    for t, feet, vy, distance in (
        (0.51, 298, -750.0, 248),
        (0.55, 280, -670.0, 215),
        (0.58, 272, -480.0, 190),
        (0.61, 267, -230.0, 165),
        (0.64, 263, -80.0, 140),
        (0.67, 260, 170.0, 115),
        (0.70, 274, 200.0, 90),
        (0.73, 276, 110.0, 65),
        (0.76, 286, 290.0, 40),
        (0.79, 310, 500.0, 15),
    ):
        assert step(t, feet, vy, distance) == "hold_none"
