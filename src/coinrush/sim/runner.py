"""Closed-loop episode runner, batch suite evaluator, and offline parameter tuner."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker
from coinrush.config import AppConfig, validate_config
from coinrush.sim.physics import NoiseProfile, SimWorld, WorldConfig
from coinrush.sim.scenarios import ScenarioTrack, generate_scenario
from coinrush.vision.config import VisionConfig


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    distance_m: int
    duration_s: float
    death_cause: str
    hp_ratio: float
    damage_hits: int
    grapple_whiffs: int
    jumps: int
    grapples: int
    coins: int


@dataclass(frozen=True)
class SimSuiteReport:
    episodes: int
    sim_fps: float
    noisy: bool
    hp_drained_count: int
    hp_drained_rate: float
    cliff_death_count: int
    cliff_death_rate: float
    lethal_hit_count: int
    avg_distance_m: float
    min_distance_m: int
    max_distance_m: int
    avg_duration_s: float
    avg_damage_hits: float
    avg_grapple_whiffs: float
    death_causes: dict[str, int]
    no_damage_hp_drained_count: int = 0
    no_damage_time_limit_count: int = 0

    @property
    def no_damage_hp_drained_rate(self) -> float:
        return self.no_damage_hp_drained_count / max(1, self.episodes)

    @property
    def time_limit_count(self) -> int:
        return self.death_causes.get("time_limit", 0)

    @property
    def time_limit_rate(self) -> float:
        return self.time_limit_count / max(1, self.episodes)

    @property
    def survival_count(self) -> int:
        """Historical count of episodes ending without a fall or lethal hit."""
        return self.hp_drained_count + self.time_limit_count

    @property
    def survival_rate(self) -> float:
        return self.survival_count / max(1, self.episodes)


@dataclass(frozen=True)
class TuneCandidateResult:
    bot_cfg: BotConfig
    train_report: SimSuiteReport
    val_report: SimSuiteReport
    adopted: bool


@dataclass(frozen=True)
class TuneResult:
    base_train_report: SimSuiteReport
    base_val_report: SimSuiteReport
    best_cfg: BotConfig
    best_train_report: SimSuiteReport
    best_val_report: SimSuiteReport
    adopted_best: bool
    top_candidates: tuple[TuneCandidateResult, ...]


def simulate_episode(
    bot_cfg: BotConfig,
    vision_cfg: VisionConfig | None = None,
    scenario: ScenarioTrack | None = None,
    seed: int = 0,
    noise_cfg: NoiseProfile | None = None,
    world_cfg: WorldConfig | None = None,
) -> EpisodeResult:
    """Run one closed-loop episode with isolated RNG streams for track, noise, and policy."""
    vcfg = vision_cfg if vision_cfg is not None else VisionConfig()
    wcfg = world_cfg if world_cfg is not None else WorldConfig()
    ncfg = noise_cfg if noise_cfg is not None else NoiseProfile()
    track = scenario if scenario is not None else generate_scenario(seed=seed)

    world = SimWorld(
        cliffs=track.cliffs,
        obstacles=track.obstacles,
        chandeliers=track.chandeliers,
        collectibles=track.collectibles,
        world_cfg=wcfg,
        vision_cfg=vcfg,
        noise_cfg=ncfg,
        noise_rng=random.Random(seed + 1_000_003),
    )
    return _run_episode(world, bot_cfg, vcfg, seed, ncfg, wcfg)


def _run_episode(
    world: SimWorld,
    bot_cfg: BotConfig,
    vcfg: VisionConfig,
    seed: int,
    ncfg: NoiseProfile,
    wcfg: WorldConfig,
) -> EpisodeResult:
    policy_rng = random.Random(seed + 2_000_003)
    dt_rng = random.Random(seed + 3_000_003)
    tracker = PerceptionTracker(bot_cfg, vcfg)
    policy = BotPolicy(bot_cfg, ref_player_x=vcfg.ref_player_x, rng=policy_rng)

    base_dt = 1.0 / max(1.0, float(wcfg.sim_fps))
    res = None
    was_in_rush = False
    while not world.done:
        perc = world.observe()
        if perc.is_rush != was_in_rush:
            tracker.reset()
            policy.reset()
            was_in_rush = perc.is_rush
        ts = tracker.update(world.t, perc)
        dec = policy.step(ts)
        if ncfg.enabled and ncfg.frame_dt_jitter_frac > 0.0:
            jitter = dt_rng.uniform(-ncfg.frame_dt_jitter_frac, ncfg.frame_dt_jitter_frac)
            step_dt = max(0.005, base_dt * (1.0 + jitter))
        else:
            step_dt = base_dt
        res = world.step(step_dt, dec.desired_space_down)

    cause = (res.death_cause if res is not None and res.death_cause is not None else "unknown")
    return EpisodeResult(
        seed=seed,
        distance_m=world.distance_m,
        duration_s=world.t,
        death_cause=cause,
        hp_ratio=world.hp_ratio,
        damage_hits=world.damage_hits,
        grapple_whiffs=world.grapple_whiffs,
        jumps=world.jumps,
        grapples=world.grapples,
        coins=world.coins,
    )


def _aggregate_results(
    results: list[EpisodeResult],
    sim_fps: float,
    noisy: bool,
) -> SimSuiteReport:
    n = max(1, len(results))
    causes: dict[str, int] = {}
    hp_drained = 0
    no_damage_hp_drained = 0
    no_damage_time_limit = 0
    cliff_deaths = 0
    lethal_hits = 0
    for r in results:
        causes[r.death_cause] = causes.get(r.death_cause, 0) + 1
        if r.death_cause == "hp_drained":
            hp_drained += 1
            no_damage_hp_drained += r.damage_hits == 0
        elif r.death_cause == "time_limit":
            no_damage_time_limit += r.damage_hits == 0
        elif r.death_cause in ("fell_in_cliff", "fell_in_cliff_after_grapple"):
            cliff_deaths += 1
        elif r.death_cause in ("hit_laser_hp_zero", "hit_table_hp_zero"):
            lethal_hits += 1

    dists = [r.distance_m for r in results]
    return SimSuiteReport(
        episodes=len(results),
        sim_fps=sim_fps,
        noisy=noisy,
        hp_drained_count=hp_drained,
        hp_drained_rate=hp_drained / n,
        cliff_death_count=cliff_deaths,
        cliff_death_rate=cliff_deaths / n,
        lethal_hit_count=lethal_hits,
        avg_distance_m=sum(dists) / n,
        min_distance_m=min(dists) if dists else 0,
        max_distance_m=max(dists) if dists else 0,
        avg_duration_s=sum(r.duration_s for r in results) / n,
        avg_damage_hits=sum(r.damage_hits for r in results) / n,
        avg_grapple_whiffs=sum(r.grapple_whiffs for r in results) / n,
        death_causes=causes,
        no_damage_hp_drained_count=no_damage_hp_drained,
        no_damage_time_limit_count=no_damage_time_limit,
    )


def evaluate_policy_suite(
    bot_cfg: BotConfig,
    vision_cfg: VisionConfig | None = None,
    episodes: int = 30,
    seed: int = 0,
    noise_cfg: NoiseProfile | None = None,
    world_cfg: WorldConfig | None = None,
    tracks: tuple[ScenarioTrack, ...] | None = None,
) -> SimSuiteReport:
    """Evaluate ``bot_cfg`` over ``episodes`` closed-loop runs."""
    vcfg = vision_cfg if vision_cfg is not None else VisionConfig()
    wcfg = world_cfg if world_cfg is not None else WorldConfig()
    ncfg = noise_cfg if noise_cfg is not None else NoiseProfile()

    if tracks is None:
        eval_tracks = tuple(generate_scenario(seed + i) for i in range(episodes))
    else:
        eval_tracks = tracks

    results = [
        simulate_episode(
            bot_cfg=bot_cfg,
            vision_cfg=vcfg,
            scenario=trk,
            seed=seed + i,
            noise_cfg=ncfg,
            world_cfg=wcfg,
        )
        for i, trk in enumerate(eval_tracks)
    ]
    return _aggregate_results(results, sim_fps=wcfg.sim_fps, noisy=ncfg.enabled)


def score_report(rep: SimSuiteReport) -> tuple[float, ...]:
    """Rank longer lives before the historical survival and safety metrics."""
    return (
        rep.time_limit_rate,
        rep.avg_duration_s,
        rep.survival_rate,
        -rep.cliff_death_rate,
        -rep.avg_damage_hits,
        -rep.avg_grapple_whiffs,
        rep.avg_distance_m,
    )


def _sample_candidate(base: BotConfig, rng: random.Random, vcfg: VisionConfig) -> BotConfig | None:
    cand = replace(
        base,
        grapple_max_dist_px=round(rng.uniform(235.0, 290.0), 1),
        grapple_vx_lead_s=round(rng.uniform(0.0, 0.12), 3),
        grapple_vy_lead_s=round(rng.uniform(0.08, 0.16), 3),
        grapple_ray_max_dist_px=round(rng.uniform(330.0, 395.0), 1),
        grapple_safe_catch_y=round(rng.uniform(515.0, 550.0), 1),
        grapple_travel_px=round(rng.uniform(340.0, 410.0), 1),
        grapple_release_cooldown_s=round(rng.uniform(0.04, 0.09), 3),
        grapple_ceiling_y=round(rng.uniform(225.0, 260.0), 1),
        cliff_jump_ttc_s=round(rng.uniform(0.09, 0.13), 3),
        obs_jump_ttc_s=round(rng.uniform(0.24, 0.30), 3),
    )
    if cand.grapple_ray_max_dist_px < cand.grapple_max_dist_px:
        return None
    try:
        validate_config(AppConfig(vision=vcfg, bot=cand))
    except ValueError:
        return None
    return cand


def tune_bot_config(
    base_cfg: BotConfig,
    vision_cfg: VisionConfig | None = None,
    trials: int = 24,
    train_episodes: int = 12,
    val_episodes: int = 20,
    seed: int = 0,
    noise_cfg: NoiseProfile | None = None,
    world_cfg: WorldConfig | None = None,
    top_k: int = 3,
) -> TuneResult:
    """Search bounded BotConfig perturbations on train seeds and gate adoption on validation seeds."""
    vcfg = vision_cfg if vision_cfg is not None else VisionConfig()
    wcfg = world_cfg if world_cfg is not None else WorldConfig()
    ncfg = noise_cfg if noise_cfg is not None else NoiseProfile()
    rng = random.Random(seed + 4_000_003)

    train_tracks = tuple(generate_scenario(seed + i) for i in range(train_episodes))
    val_tracks = tuple(generate_scenario(seed + 10_000 + i) for i in range(val_episodes))

    base_train = evaluate_policy_suite(
        base_cfg, vcfg, episodes=train_episodes, seed=seed, noise_cfg=ncfg, world_cfg=wcfg, tracks=train_tracks
    )
    base_val = evaluate_policy_suite(
        base_cfg,
        vcfg,
        episodes=val_episodes,
        seed=seed + 10_000,
        noise_cfg=ncfg,
        world_cfg=wcfg,
        tracks=val_tracks,
    )

    candidates: list[BotConfig] = []
    attempts = 0
    while len(candidates) < trials and attempts < trials * 5:
        attempts += 1
        cand = _sample_candidate(base_cfg, rng, vcfg)
        if cand is not None:
            candidates.append(cand)

    scored_train: list[tuple[tuple[float, ...], BotConfig, SimSuiteReport]] = []
    for cand in candidates:
        rep = evaluate_policy_suite(
            cand,
            vcfg,
            episodes=train_episodes,
            seed=seed,
            noise_cfg=ncfg,
            world_cfg=wcfg,
            tracks=train_tracks,
        )
        scored_train.append((score_report(rep), cand, rep))

    scored_train.sort(key=lambda x: x[0], reverse=True)
    shortlist = scored_train[: max(1, min(top_k, len(scored_train)))]

    evaluated: list[TuneCandidateResult] = []
    for _, cand, tr_rep in shortlist:
        val_rep = evaluate_policy_suite(
            cand,
            vcfg,
            episodes=val_episodes,
            seed=seed + 10_000,
            noise_cfg=ncfg,
            world_cfg=wcfg,
            tracks=val_tracks,
        )
        ok_adopt = (
            val_rep.survival_rate >= base_val.survival_rate
            and val_rep.avg_duration_s >= base_val.avg_duration_s
            and val_rep.cliff_death_rate <= base_val.cliff_death_rate
            and score_report(val_rep) > score_report(base_val)
        )
        evaluated.append(
            TuneCandidateResult(
                bot_cfg=cand,
                train_report=tr_rep,
                val_report=val_rep,
                adopted=ok_adopt,
            )
        )

    evaluated.sort(key=lambda c: score_report(c.val_report), reverse=True)
    adopted_list = [c for c in evaluated if c.adopted]
    if adopted_list:
        winner = adopted_list[0]
        return TuneResult(
            base_train_report=base_train,
            base_val_report=base_val,
            best_cfg=winner.bot_cfg,
            best_train_report=winner.train_report,
            best_val_report=winner.val_report,
            adopted_best=True,
            top_candidates=tuple(evaluated),
        )

    return TuneResult(
        base_train_report=base_train,
        base_val_report=base_val,
        best_cfg=base_cfg,
        best_train_report=base_train,
        best_val_report=base_val,
        adopted_best=False,
        top_candidates=tuple(evaluated),
    )
