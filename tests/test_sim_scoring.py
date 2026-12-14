from dataclasses import replace

import pytest

from coinrush import cli
from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.sim.physics import NoiseProfile, SimCliff, SimCollectible, SimObstacle, WorldConfig
from coinrush.sim.scenarios import ScenarioTrack, generate_scenario, generate_scoring_scenario, make_flat_safe_scenario
from coinrush.sim.scoring import (
    RUSH_DURATION_S,
    ScoringWorld,
    estimate_score,
    evaluate_scoring_suite,
    simulate_scoring_episode,
)


def pickup(cid: int, kind: str, x: float = 0.0, y: float = 520.0) -> SimCollectible:
    return SimCollectible(cid, kind, x, x + 12.0, y, y + 12.0)


def blueprints(first_id: int, x: float = 0.0) -> tuple[SimCollectible, ...]:
    return tuple(pickup(cid, "blueprint", x) for cid in range(first_id, first_id + 4))


def flat_track(*collectibles: SimCollectible) -> ScenarioTrack:
    return replace(make_flat_safe_scenario(), collectibles=collectibles)


def world_config(**kwargs: float) -> WorldConfig:
    return replace(
        WorldConfig(start_vx_px_s=128.0, vx_ramp_px_per_m=0.0, substep_max_s=0.0625),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("distance_m", "gold", "silver", "estimate"),
    [
        (3191, 2095, 1181, 429755),
        (418, 249, 153, 55015),
        (1828, 988, 537, 234885),
        (4660, 4155, 1158, 679540),
    ],
)
def test_estimated_score_matches_reported_settlements(distance_m, gold, silver, estimate) -> None:
    assert estimate_score(distance_m, gold, silver) == estimate


def test_normal_pickups_are_unique_and_only_gold_and_silver_score() -> None:
    track = flat_track(
        pickup(1, "blueprint"), pickup(1, "blueprint"),
        pickup(2, "blueprint"), pickup(3, "blueprint"),
        pickup(4, "gold_coin"), pickup(4, "gold_coin"),
        pickup(5, "silver_coin"), pickup(6, "chocolate"), pickup(7, "shield"),
        pickup(8, "blueprint", y=200.0), pickup(9, "gold_coin", y=200.0),
    )
    world = ScoringWorld(track, world_cfg=world_config(hp_drain_per_s=0.10, max_episode_s=1.0))
    world.hp_ratio = 0.75
    world.step(0.125, False)
    assert world.hp_ratio == pytest.approx(0.75 - 0.0125 + 0.08)
    assert world.healed_hp == pytest.approx(0.08)
    assert world.shield_active
    assert not world.observe().is_rush

    while not world.done:
        world.step(0.125, False)
    assert world.blueprint_count == 3
    assert world.chocolate_count == 1
    assert world.coins == 2
    assert (world.gold_coins, world.silver_coins) == (1, 1)
    assert world.rush_rounds == []

    empty = simulate_scoring_episode(
        BotConfig(), scenario=flat_track(), world_cfg=world_config(max_episode_s=0.125)
    )
    assert empty.coin_points == 0
    assert empty.chocolate_count == empty.blueprint_count == 0
    assert not empty.rush_rounds


def test_chocolate_extends_time_to_hp_drain_and_only_counts_effective_healing() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    physics = world_config(hp_drain_per_s=4.0, chocolate_heal_hp=0.5, max_episode_s=1.0)
    plain = simulate_scoring_episode(cfg, scenario=flat_track(), world_cfg=physics)
    chocolate = simulate_scoring_episode(cfg, scenario=flat_track(pickup(1, "chocolate")), world_cfg=physics)
    assert plain.survival.death_cause == chocolate.survival.death_cause == "hp_drained"
    assert chocolate.chocolate_count == 1
    assert 0.0 < chocolate.healed_hp < physics.chocolate_heal_hp
    assert chocolate.survival.duration_s > plain.survival.duration_s


def test_two_rush_rounds_have_local_pickups_and_pause_hp_drain(monkeypatch) -> None:
    bonus = flat_track(pickup(1, "gold_coin"), pickup(2, "silver_coin"))
    monkeypatch.setattr("coinrush.sim.scoring.generate_rush_scenario", lambda *_: bonus)
    normal = flat_track(*blueprints(1), *blueprints(5, 140.0), pickup(9, "gold_coin"))
    world = ScoringWorld(normal, world_cfg=world_config(hp_drain_per_s=0.1, max_episode_s=25.0))

    world.step(0.125, False)
    start_hp = world.hp_ratio
    assert world.observe().is_rush
    while world.is_rush:
        world.step(0.125, False)
    assert world.hp_ratio == start_hp
    assert not world.observe().is_rush
    assert world.world_x == pytest.approx(16.0)
    assert world.on_ground
    assert [c.kind for c in world.observe().collectibles] == ["blueprint"] * 4

    while len(world.rush_rounds) < 2 and not world.done:
        world.step(0.125, False)
    assert world.blueprint_count == 8
    assert (world.gold_coins, world.silver_coins, world.coins) == (3, 2, 5)
    assert len(world.rush_rounds) == 2
    for rush in world.rush_rounds:
        assert rush.completed
        assert rush.end_s - rush.start_s == pytest.approx(RUSH_DURATION_S)
        assert (rush.gold_coins, rush.silver_coins, rush.coin_points) == (1, 1, 3)
        assert rush.estimated_score_delta == rush.distance_m * 100 + 55

    world.reset()
    world.step(0.125, False)
    assert world.is_rush and world.coins == 1 and not world.rush_rounds


@pytest.mark.parametrize(
    ("cap", "bonus_duration", "completed", "done"),
    [
        (9.0, RUSH_DURATION_S, True, False),
        (0.25, 0.125, False, True),
        (0.125 + RUSH_DURATION_S, RUSH_DURATION_S, True, True),
    ],
)
def test_rush_timer_excludes_boundary_pickup_and_keeps_earlier_reward(
    monkeypatch, cap: float, bonus_duration: float, completed: bool, done: bool
) -> None:
    boundary_pickup_x = bonus_duration * 128.0 + 28.0
    bonus = flat_track(
        pickup(1, "silver_coin"),
        pickup(2, "gold_coin", boundary_pickup_x),
    )
    monkeypatch.setattr("coinrush.sim.scoring.generate_rush_scenario", lambda *_: bonus)
    world = ScoringWorld(flat_track(*blueprints(1)), world_cfg=world_config(max_episode_s=cap))
    world.step(0.125, False)
    while world.is_rush:
        world.step(0.125, False)
    (rush,) = world.rush_rounds
    assert rush.end_s - rush.start_s == pytest.approx(bonus_duration)
    assert (rush.gold_coins, rush.silver_coins) == (0, 1)
    assert rush.completed is completed
    assert world.done is done
    if done:
        assert world.death_cause == "time_limit"
        assert world.step(0.125, True).t == cap
        assert world.rush_rounds == [rush]


def test_blueprint_at_hard_limit_cannot_create_a_rush_round() -> None:
    track = flat_track(*blueprints(1)[:3], pickup(4, "blueprint", x=44.0))
    world = ScoringWorld(track, world_cfg=world_config(max_episode_s=0.125))
    res = world.step(0.125, False)
    assert res.death_cause == "time_limit"
    assert world.blueprint_count == 3
    assert not world.is_rush and not world.rush_rounds


def test_rush_exits_onto_safe_platform_without_awarding_skipped_distance() -> None:
    track = replace(
        flat_track(*blueprints(1)),
        cliffs=(SimCliff(120.0, 280.0),),
        obstacles=(SimObstacle("table", 390.0, 420.0, 528.0, 562.0),),
    )
    world = ScoringWorld(track, world_cfg=world_config())
    world.step(0.125, False)
    assert not world.observe().cliffs and not world.observe().obstacles
    while world.is_rush:
        world.step(0.125, True)
    assert world.world_x == 448.0
    assert world.distance_m == int((16.0 + 128.0 * RUSH_DURATION_S) / 42.0)
    assert world.on_ground and world.grapple_phase == "IDLE"
    assert world.player_vy == 0.0 and not world.prev_space_down
    assert world.damage_hits == 0
    assert not world.observe().is_rush and world.observe().has_ground_under_player


def test_runner_passes_rush_and_restored_normal_mode_to_real_policy(monkeypatch) -> None:
    bonus = flat_track(pickup(1, "gold_coin", x=170.0, y=430.0))
    monkeypatch.setattr("coinrush.sim.scoring.generate_rush_scenario", lambda *_: bonus)
    decisions: list[str] = []
    original_step = BotPolicy.step

    def capture_decision(self, tracked):
        decision = original_step(self, tracked)
        decisions.append(decision.reason)
        return decision

    monkeypatch.setattr(BotPolicy, "step", capture_decision)
    track = replace(
        flat_track(*blueprints(1)),
        obstacles=(SimObstacle("table", 550.0, 600.0, 528.0, 562.0),),
    )
    result = simulate_scoring_episode(
        BotConfig(enable_human_jitter=False), scenario=track, world_cfg=WorldConfig(max_episode_s=10.0)
    )
    assert "jump_rush_coins" in decisions
    assert "jump_obstacle" in decisions
    assert decisions.index("jump_rush_coins") < decisions.index("jump_obstacle")
    assert result.rush_rounds[0].completed


def test_reproducible_scoring_suite_and_unchanged_standard_terrain() -> None:
    for seed in (30000, 30001):
        base = generate_scenario(seed)
        enriched = generate_scoring_scenario(seed)
        assert (base.cliffs, base.obstacles, base.chandeliers) == (
            enriched.cliffs, enriched.obstacles, enriched.chandeliers
        )
        assert enriched.collectibles[: len(base.collectibles)] == base.collectibles
        assert len({c.cid for c in enriched.collectibles}) == len(enriched.collectibles)
    cfg = BotConfig()
    kwargs = {"world_cfg": WorldConfig(max_episode_s=25.0), "noise_cfg": NoiseProfile(enabled=True)}
    report = evaluate_scoring_suite(cfg, episodes=2, seed=30000, **kwargs)
    assert report == evaluate_scoring_suite(cfg, episodes=2, seed=30000, **kwargs)
    assert report.results[1] == simulate_scoring_episode(cfg, seed=30001, **kwargs)
    assert report.results[0].coin_points != report.results[1].coin_points
    assert sum(report.survival.death_causes.values()) == 2


def test_scoring_cli_requires_opt_in(capsys) -> None:
    args = ["sim-eval", "--episodes", "1", "--seed", "30000", "--no-jitter"]
    assert cli.main(args) == 0
    assert "估算总分" not in capsys.readouterr().out
    assert cli.main([*args, "--scoring"]) == 0
    output = capsys.readouterr().out
    assert "估算总分" in output
    assert "金币点 普通=" in output
    assert "整局无伤达标=" in output
    assert "无伤到时限=" in output
    assert "种子 30000 第 1 轮 RUSH" in output
