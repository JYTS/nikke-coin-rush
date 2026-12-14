from __future__ import annotations

import random

import pytest

from coinrush import cli
from coinrush.bot import BotConfig, BotPolicy, PerceptionTracker
from coinrush.config import AppConfig, validate_config
from coinrush.sim import (
    EpisodeResult,
    NoiseProfile,
    SimChandelier,
    SimCliff,
    SimCollectible,
    SimObstacle,
    SimSuiteReport,
    SimWorld,
    WorldConfig,
    evaluate_policy_suite,
    generate_scenario,
    make_chained_chandelier_scenario,
    make_cliff_chandelier_scenario,
    make_flat_safe_scenario,
    make_laser_chandelier_scenario,
    score_report,
    simulate_episode,
    tune_bot_config,
)
from coinrush.sim.runner import _aggregate_results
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


@pytest.mark.parametrize(
    ("drain", "obstacles", "cause", "hp"),
    [
        (1.0, (), "time_limit", 0.75),
        (4.0, (), "hp_drained", 0.0),
        (0.0, (SimObstacle("table", 140.0, 145.0, 528.0, 562.0),), "hit_table_hp_zero", 0.0),
    ],
)
def test_sim_world_end_reason_at_time_limit(
    drain: float, obstacles: tuple[SimObstacle, ...], cause: str, hp: float
) -> None:
    world = SimWorld(
        cliffs=(),
        obstacles=obstacles,
        chandeliers=(),
        world_cfg=WorldConfig(
            hp_drain_per_s=drain, damage_hp=1.0, max_episode_s=0.25, substep_max_s=0.125
        ),
    )
    assert not world.step(0.125, False).done

    result = world.step(0.125, False)
    assert result.done
    assert result.death_cause == cause
    assert result.hp_ratio == pytest.approx(hp)
    assert result.t == pytest.approx(0.25)
    assert world.step(0.125, True) == result


def test_sim_report_preserves_historical_survival_and_prefers_longer_runs() -> None:
    def report(*outcomes: tuple[str, float, int]) -> SimSuiteReport:
        results = [
            EpisodeResult(
                seed=seed,
                distance_m=int(duration * 20),
                duration_s=duration,
                death_cause=cause,
                hp_ratio=0.0 if cause == "hp_drained" else 0.5,
                damage_hits=damage_hits,
                grapple_whiffs=0,
                jumps=0,
                grapples=0,
                coins=0,
            )
            for seed, (cause, duration, damage_hits) in enumerate(outcomes)
        ]
        return _aggregate_results(results, sim_fps=40.0, noisy=False)

    timeout = ("time_limit", 135.0, 0)
    late_drain = ("hp_drained", 130.0, 0)
    early_drain = ("hp_drained", 50.0, 1)
    cliff = ("fell_in_cliff", 120.0, 0)
    lethal_hit = ("hit_laser_hp_zero", 100.0, 1)
    mixed = report(timeout, late_drain, early_drain, cliff, lethal_hit)
    assert mixed.hp_drained_count == 2
    assert mixed.time_limit_count == 1
    assert mixed.cliff_death_count == 1
    assert mixed.lethal_hit_count == 1
    assert mixed.hp_drained_rate == 2 / 5
    assert mixed.time_limit_rate == 1 / 5
    assert mixed.survival_count == 3
    assert mixed.survival_rate == 3 / 5
    assert mixed.no_damage_hp_drained_count == 1
    assert mixed.no_damage_hp_drained_rate == 1 / 5
    assert mixed.no_damage_time_limit_count == 1
    assert report(("time_limit", 135.0, 1)).no_damage_time_limit_count == 0

    empty = report()
    assert empty.survival_rate == empty.time_limit_rate == 0.0
    assert empty.no_damage_hp_drained_count == empty.no_damage_time_limit_count == 0
    assert empty.no_damage_hp_drained_rate == 0.0
    assert score_report(report(timeout, timeout)) > score_report(report(late_drain, late_drain))
    assert score_report(report(timeout, late_drain)) > score_report(report(timeout, early_drain))
    assert score_report(report(timeout, cliff)) > score_report(report(timeout, early_drain))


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

    # Walk past first laser (absorbed by shield), hit second laser, pick up chocolate, then third laser lethal
    while world.world_x < 650.0:
        res = world.step(0.025, False)
    assert world.damage_hits == 0
    assert world.shield_active is False
    assert world.hp_ratio == pytest.approx(1.0)

    while world.world_x < 1250.0:
        res = world.step(0.025, False)
    assert world.damage_hits == 1
    assert world.hp_ratio == pytest.approx(0.40)

    while world.world_x < 1500.0:
        res = world.step(0.025, False)
    assert world.hp_ratio == pytest.approx(0.55)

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


def test_sim_world_cliff_whiff_table_and_noise_dropout_branches() -> None:
    # 1. fell_in_cliff without grapple
    cliff_only = SimWorld(
        cliffs=(SimCliff(200.0, 500.0),),
        obstacles=(),
        chandeliers=(),
        world_cfg=WorldConfig(hp_drain_per_s=0.0),
    )
    res_cliff = cliff_only.step(0.025, False)
    while not res_cliff.done:
        res_cliff = cliff_only.step(0.025, False)
    assert res_cliff.death_cause == "fell_in_cliff"

    # 2. whiffing past claw_max_dx_px -> grapple_whiffs > 0 and fell_in_cliff_after_grapple
    cliff_whiff = SimWorld(
        cliffs=(SimCliff(200.0, 700.0),),
        obstacles=(),
        chandeliers=(),
        world_cfg=WorldConfig(hp_drain_per_s=0.0),
    )
    cliff_whiff.step(0.025, True)   # jump
    cliff_whiff.step(0.025, False)  # airborne
    res_whiff = cliff_whiff.step(0.025, True)
    while not res_whiff.done:
        res_whiff = cliff_whiff.step(0.025, True)
    assert res_whiff.grapple_whiffs >= 1
    assert res_whiff.death_cause == "fell_in_cliff_after_grapple"

    # 3. hit_table_hp_zero
    table_world = SimWorld(
        cliffs=(),
        obstacles=(SimObstacle("table", 250.0, 300.0, 528.0, 562.0),),
        chandeliers=(),
        world_cfg=WorldConfig(hp_drain_per_s=0.0, damage_hp=1.0),
    )
    res_tbl = table_world.step(0.025, False)
    while not res_tbl.done:
        res_tbl = table_world.step(0.025, False)
    assert res_tbl.death_cause == "hit_table_hp_zero"

    # 4. NoiseProfile dropout_prob=1.0 and glitch_spike_prob=1.0 branches
    drop_world = SimWorld(
        cliffs=(),
        obstacles=(),
        chandeliers=(),
        noise_cfg=NoiseProfile(enabled=True, dropout_prob=1.0),
        noise_rng=random.Random(1),
    )
    assert drop_world.observe().player.detected is False

    spike_world = SimWorld(
        cliffs=(),
        obstacles=(),
        chandeliers=(),
        noise_cfg=NoiseProfile(enabled=True, dropout_prob=0.0, glitch_spike_prob=1.0),
        noise_rng=random.Random(1),
    )
    spike_world.step(0.025, True)  # airborne
    assert spike_world.observe().player.feet_y == pytest.approx(562.0)


def test_sim_runner_rng_isolation_suite_tuner_and_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fast_w = WorldConfig(hp_drain_per_s=0.14, max_episode_s=9.0, sim_fps=40.0)

    # 1. RNG isolation: toggling enable_human_jitter must leave noise/dt RNG draws identical
    observed_dts: list[float] = []
    orig_step = SimWorld.step

    def _spy_step(self: SimWorld, dt: float, desired_space_down: bool):
        observed_dts.append(round(dt, 9))
        return orig_step(self, dt, desired_space_down)

    monkeypatch.setattr(SimWorld, "step", _spy_step)
    hazard_track = make_cliff_chandelier_scenario(cliff_x1=360.0, cliff_w=280.0, ch_offset_from_cliff_x1=190.0)
    r_det = simulate_episode(
        BotConfig(enable_human_jitter=False),
        VisionConfig(),
        scenario=hazard_track,
        seed=5,
        noise_cfg=NoiseProfile(enabled=True, somersault_curl_px=12.0, dropout_prob=0.05),
        world_cfg=fast_w,
    )
    dts_det = list(observed_dts)
    observed_dts.clear()
    r_jit = simulate_episode(
        BotConfig(enable_human_jitter=True),
        VisionConfig(),
        scenario=hazard_track,
        seed=5,
        noise_cfg=NoiseProfile(enabled=True, somersault_curl_px=12.0, dropout_prob=0.05),
        world_cfg=fast_w,
    )
    dts_jit = list(observed_dts)
    n_cmp = min(len(dts_det), len(dts_jit))
    assert n_cmp >= 20
    assert dts_det[:n_cmp] == dts_jit[:n_cmp]
    assert r_det == simulate_episode(
        BotConfig(enable_human_jitter=False),
        VisionConfig(),
        scenario=hazard_track,
        seed=5,
        noise_cfg=NoiseProfile(enabled=True, somersault_curl_px=12.0, dropout_prob=0.05),
        world_cfg=fast_w,
    )
    monkeypatch.undo()

    # 2. Batch suite report aggregates metrics cleanly
    rep = evaluate_policy_suite(
        BotConfig(enable_human_jitter=False),
        VisionConfig(),
        episodes=4,
        seed=10,
        noise_cfg=NoiseProfile(enabled=True),
        world_cfg=fast_w,
    )
    assert rep.episodes == 4
    assert sum(rep.death_causes.values()) == 4
    assert rep.noisy is True

    # 3. Tuner validates candidates and enforces held-out validation gate
    base_cfg = BotConfig(enable_human_jitter=False)
    tres = tune_bot_config(
        base_cfg,
        VisionConfig(),
        trials=3,
        train_episodes=3,
        val_episodes=3,
        seed=20,
        noise_cfg=NoiseProfile(enabled=False),
        world_cfg=fast_w,
        top_k=2,
    )
    assert len(tres.top_candidates) >= 1
    for cand_res in tres.top_candidates:
        validate_config(AppConfig(bot=cand_res.bot_cfg))
        expected_adopt = (
            cand_res.val_report.survival_rate >= tres.base_val_report.survival_rate
            and cand_res.val_report.avg_duration_s >= tres.base_val_report.avg_duration_s
            and cand_res.val_report.cliff_death_rate <= tres.base_val_report.cliff_death_rate
            and score_report(cand_res.val_report) > score_report(tres.base_val_report)
        )
        assert cand_res.adopted is expected_adopt
    validate_config(AppConfig(bot=tres.best_cfg))
    if tres.adopted_best:
        assert score_report(tres.best_val_report) > score_report(tres.base_val_report)
        assert tres.best_val_report.survival_rate >= tres.base_val_report.survival_rate
        assert tres.best_val_report.avg_duration_s >= tres.base_val_report.avg_duration_s
        assert tres.best_val_report.cliff_death_rate <= tres.base_val_report.cliff_death_rate
    else:
        assert tres.best_cfg == base_cfg

    # 4. CLI validation (including 0 / inf / nan fps) & execution
    assert cli.main(["sim-eval", "--episodes", "0"]) == 2
    assert cli.main(["sim-eval", "--fps", "0"]) == 2
    assert cli.main(["sim-eval", "--fps", "inf"]) == 2
    assert cli.main(["sim-eval", "--fps", "nan"]) == 2
    assert cli.main(["sim-tune", "--trials", "0"]) == 2
    assert cli.main(["sim-tune", "--train-episodes", "0"]) == 2
    assert cli.main(["sim-tune", "--val-episodes", "0"]) == 2
    assert cli.main(["sim-tune", "--fps", "inf"]) == 2
    assert cli.main(["sim-eval", "--episodes", "2", "--seed", "0", "--fps", "40", "--noisy", "--no-jitter"]) == 0
    eval_output = capsys.readouterr().out
    for label in (
        "自然耗血=", "超时=", "坠崖=", "致命碰撞=", "生存（历史口径）=", "均时长=", "终局分布",
        "整局无伤达标=", "无伤到时限=",
    ):
        assert label in eval_output
    assert (
        cli.main(
            [
                "sim-tune",
                "--trials",
                "2",
                "--train-episodes",
                "2",
                "--val-episodes",
                "2",
                "--seed",
                "0",
                "--no-jitter",
            ]
        )
        == 0
    )
    tune_output = capsys.readouterr().out
    for label in ("自然耗血=", "超时=", "坠崖=", "致命碰撞=", "生存（历史口径）=", "均时长="):
        assert tune_output.count(label) == 2


def test_sim_physics_ceiling_arrest_and_scenarios_scaling() -> None:
    # 1. Chandelier catch arrests fast downward velocity (<= 250 px/s) and clamps above ceiling_y=215
    track = make_cliff_chandelier_scenario(cliff_x1=350.0, cliff_w=300.0, ch_offset_from_cliff_x1=120.0)
    wcfg = WorldConfig(ceiling_y=215.0)
    world = SimWorld(track.cliffs, track.obstacles, track.chandeliers, world_cfg=wcfg)
    world.world_x = 320.0
    world.player_y = 330.0
    world.player_vy = 850.0
    world.on_ground = False

    was_attached = False
    for _ in range(40):
        world.step(0.025, True)
        if world.grapple_phase == "ATTACHED" and not was_attached:
            was_attached = True
            assert world.player_vy <= 250.0 + 1e-6
        assert world.player_y >= wcfg.ceiling_y - 1e-6
    assert was_attached is True

    # 2. generate_scenario increases spacing at high distance and emits chandelier-free narrow pits
    gen = generate_scenario(seed=7, length_px=125_000.0)
    events_x = sorted(
        [c.world_x1 for c in gen.cliffs]
        + [o.world_x1 for o in gen.obstacles]
    )
    early_gaps = [b - a for a, b in zip(events_x, events_x[1:]) if b < 15_000.0]
    late_gaps = [b - a for a, b in zip(events_x, events_x[1:]) if a > 85_000.0]
    assert early_gaps and late_gaps
    assert (sum(late_gaps) / len(late_gaps)) > (sum(early_gaps) / len(early_gaps))
    narrow_pits = [c for c in gen.cliffs if (c.world_x2 - c.world_x1) < 180.0]
    assert narrow_pits
    for c in narrow_pits:
        assert not any(ch.world_x1 <= c.world_x2 + 20.0 and ch.world_x2 >= c.world_x1 - 20.0 for ch in gen.chandeliers)
