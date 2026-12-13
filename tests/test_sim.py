from __future__ import annotations

import random

import pytest

from coinrush.bot import BotConfig, BotPolicy, PerceptionTracker
from coinrush.sim import (
    NoiseProfile,
    SimChandelier,
    SimCliff,
    SimCollectible,
    SimObstacle,
    SimWorld,
    WorldConfig,
    generate_scenario,
    make_chained_chandelier_scenario,
    make_cliff_chandelier_scenario,
    make_flat_safe_scenario,
    make_laser_chandelier_scenario,
)
from coinrush.vision.config import VisionConfig


def test_sim_world_jump_parabola_and_natural_hp_drain() -> None:
    track = make_flat_safe_scenario(length_px=20_000.0)
    wcfg = WorldConfig(hp_drain_per_s=0.40, max_episode_s=10.0)
    world = SimWorld(track.cliffs, track.obstacles, track.chandeliers, world_cfg=wcfg)

    p0 = world.observe()
    assert p0.has_ground_under_player is True
    assert p0.player.feet_y == pytest.approx(562.0)

    # Trigger jump and track apex
    world.step(0.025, True)
    min_y = world.player_y
    for _ in range(30):
        world.step(0.025, False)
        min_y = min(min_y, world.player_y)
    assert min_y < 410.0
    assert world.jumps == 1
    assert world.player_y == pytest.approx(562.0)

    # Continue running until HP passively drains to 0
    res = world.step(0.025, False)
    while not res.done:
        res = world.step(0.025, False)
    assert res.death_cause == "hp_drained"
    assert res.hp_ratio == pytest.approx(0.0)


def test_sim_world_substeps_catch_chandelier_and_auto_detach() -> None:
    # Even at slow 32 FPS (dt=0.03125s), sub-stepping prevents claw tunneling
    track = make_cliff_chandelier_scenario(cliff_x1=360.0, cliff_w=320.0, ch_offset_from_cliff_x1=190.0)
    wcfg = WorldConfig(start_vx_px_s=850.0, hp_drain_per_s=0.01)
    world = SimWorld(track.cliffs, track.obstacles, track.chandeliers, world_cfg=wcfg)
    dt = 1.0 / 32.0

    # Advance to cliff edge, jump, then hold SPACE to shoot 45-degree claw
    while world.world_x < 315.0:
        world.step(dt, False)
    world.step(dt, True)
    world.step(dt, True)
    world.step(dt, False)
    for _ in range(3):
        world.step(dt, False)

    # Hold SPACE to grapple chandelier and check attachment + auto-detach swing
    saw_attached = False
    saw_detached_launch = False
    for _ in range(35):
        world.step(dt, True)
        if world.grapple_phase == "ATTACHED":
            saw_attached = True
        elif saw_attached and world.grapple_phase == "IDLE":
            saw_detached_launch = True
            break
    assert saw_attached is True
    assert saw_detached_launch is True
    assert world.grapple_whiffs == 0
    assert world.player_vy < 0.0


def test_sim_world_extending_cancel_and_obstacle_shield_damage() -> None:
    obs = (
        SimObstacle("laser", 520.0, 560.0, 540.0, 552.0),
        SimObstacle("laser", 1100.0, 1140.0, 540.0, 552.0),
        SimObstacle("laser", 1700.0, 1740.0, 540.0, 552.0),
    )
    cols = (
        SimCollectible(1, "shield", 430.0, 465.0, 520.0, 555.0),
        SimCollectible(2, "chocolate", 1400.0, 1435.0, 520.0, 555.0),
    )
    world = SimWorld(
        cliffs=(),
        obstacles=obs,
        chandeliers=(SimChandelier(1, 2500.0, 2646.0),),
        collectibles=cols,
        world_cfg=WorldConfig(hp_drain_per_s=0.0, damage_hp=0.60, chocolate_heal_hp=0.15),
    )

    # Test EXTENDING cancels cleanly when SPACE is released early
    world.step(0.025, True)   # jump
    world.step(0.025, False)  # airborne
    world.step(0.025, True)   # start EXTENDING
    assert world.grapple_phase == "EXTENDING"
    world.step(0.025, False)  # cancel extension
    assert world.grapple_phase == "IDLE"
    assert world.grapple_whiffs == 0

    # Walk past first laser (absorbed by shield), then take 2 hits + 1 heal -> lethal
    while world.world_x < 650.0:
        res = world.step(0.025, False)
    assert world.damage_hits == 0
    assert world.shield_active is False
    assert world.hp_ratio == pytest.approx(1.0)

    while not res.done:
        res = world.step(0.025, False)
    assert res.damage_hits == 2
    assert res.death_cause == "hit_laser_hp_zero"


def test_sim_world_observe_contract_and_somersault_cy_noise() -> None:
    track = make_laser_chandelier_scenario(laser_x1=300.0, laser_w=200.0, ch_x1=320.0)
    ncfg = NoiseProfile(enabled=True, somersault_curl_px=18.0, dropout_prob=0.0, glitch_spike_prob=0.0)
    world = SimWorld(
        track.cliffs,
        track.obstacles,
        track.chandeliers,
        noise_cfg=ncfg,
        noise_rng=random.Random(7),
    )
    world.step(0.025, True)  # airborne jump
    for _ in range(4):
        world.step(0.025, False)
    perc = world.observe()
    assert perc.player.detected is True and perc.player.bbox is not None
    # Somersault curl perturbs feet_y while keeping bbox.cy anchored around true CoM
    true_cy = world.player_y - 27.5
    assert abs(perc.player.bbox.cy - true_cy) <= 2.5
    assert perc.obstacles[0].dist_px == pytest.approx(float(perc.obstacles[0].bbox.x1 - 445))
    assert perc.chandeliers[0].dist_px == pytest.approx(perc.chandeliers[0].bbox.cx - 445.0)


def test_generate_scenario_determinism_and_policy_clears_chained_cliff() -> None:
    t1 = generate_scenario(seed=123, length_px=15_000.0)
    t2 = generate_scenario(seed=123, length_px=15_000.0)
    assert t1 == t2
    assert len(t1.cliffs) > 0 and len(t1.chandeliers) > 0

    # Policy clears the curated chained cliff end-to-end without falling
    chain = make_chained_chandelier_scenario()
    world = SimWorld(chain.cliffs, chain.obstacles, chain.chandeliers, world_cfg=WorldConfig(hp_drain_per_s=0.10))
    tracker = PerceptionTracker(BotConfig(enable_human_jitter=False), VisionConfig())
    policy = BotPolicy(BotConfig(enable_human_jitter=False), ref_player_x=445, rng=random.Random(0))
    res = world.step(0.025, False)
    while not res.done:
        ts = tracker.update(world.t, world.observe())
        dec = policy.step(ts)
        res = world.step(0.025, dec.desired_space_down)
    assert res.death_cause == "hp_drained"
