"""Opt-in Coin Rush and scoring model for paired offline route comparisons."""

from __future__ import annotations

import random
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from itertools import accumulate

from coinrush.bot.config import BotConfig
from coinrush.scoring import coin_points, total_score
from coinrush.sim.physics import NoiseProfile, SimCollectible, SimStepResult, SimWorld, WorldConfig
from coinrush.sim.runner import EpisodeResult, SimSuiteReport, _aggregate_results, _run_episode
from coinrush.sim.scenarios import ScenarioTrack, generate_rush_scenario, generate_scoring_scenario
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import FramePerception


BLUEPRINTS_PER_RUSH = 4
RUSH_DURATION_S = 7.4
_TIME_EPSILON_S = 1e-9


def estimate_score(distance_m: int, gold_coins: int, silver_coins: int) -> int:
    """Apply the formula observed in settlements to simulated quantities."""
    return total_score(distance_m, gold_coins, silver_coins)


@dataclass(frozen=True)
class RushRound:
    start_s: float
    end_s: float
    gold_coins: int
    silver_coins: int
    distance_m: int
    completed: bool

    @property
    def coin_points(self) -> int:
        return coin_points(self.gold_coins, self.silver_coins)

    @property
    def estimated_score_delta(self) -> int:
        return estimate_score(self.distance_m, self.gold_coins, self.silver_coins)


@dataclass(frozen=True)
class ScoringEpisodeResult:
    survival: EpisodeResult
    chocolate_count: int
    healed_hp: float
    blueprint_count: int
    gold_coins: int
    silver_coins: int
    rush_rounds: tuple[RushRound, ...]

    @property
    def coin_points(self) -> int:
        return coin_points(self.gold_coins, self.silver_coins)

    @property
    def estimated_score(self) -> int:
        return estimate_score(self.survival.distance_m, self.gold_coins, self.silver_coins)


@dataclass(frozen=True)
class ScoringSuiteReport:
    survival: SimSuiteReport
    results: tuple[ScoringEpisodeResult, ...]


@dataclass(frozen=True)
class _RushEntry:
    t: float
    normal_x: float
    gold_coins: int
    silver_coins: int
    distance_m: int
    normal_collected_ids: set[int]


class ScoringWorld(SimWorld):
    """Use the standard physics on separate normal and bonus scenes."""

    def __init__(
        self,
        track: ScenarioTrack,
        seed: int = 0,
        world_cfg: WorldConfig | None = None,
        vision_cfg: VisionConfig | None = None,
        noise_cfg: NoiseProfile | None = None,
    ) -> None:
        self._normal_track = track
        self._seed = seed
        super().__init__(
            track.cliffs,
            track.obstacles,
            track.chandeliers,
            track.collectibles,
            world_cfg=world_cfg,
            vision_cfg=vision_cfg,
            noise_cfg=noise_cfg,
            noise_rng=random.Random(seed + 1_000_003),
        )

    def reset(self) -> None:
        self._entry: _RushEntry | None = None
        self._distance_offset_px = 0.0
        self.gold_coins = self.silver_coins = 0
        self.chocolate_count = self.blueprint_count = 0
        self.healed_hp = 0.0
        self.rush_rounds: list[RushRound] = []
        self._activate_track(self._normal_track, set())
        super().reset()

    def _activate_track(self, track: ScenarioTrack, collected: set[int]) -> None:
        self._cliffs = tuple(sorted(track.cliffs, key=lambda c: c.world_x1))
        self._obstacles = tuple(sorted(track.obstacles, key=lambda o: o.world_x1))
        self._chandeliers = tuple(sorted(track.chandeliers, key=lambda c: c.world_x1))
        self._collectibles = tuple(sorted(track.collectibles, key=lambda c: c.world_x1))
        self._collected_ids = collected
        self._collectible_starts = tuple(c.world_x1 for c in self._collectibles)
        self._max_collectible_ends = tuple(accumulate((c.world_x2 for c in self._collectibles), max))

    @property
    def is_rush(self) -> bool:
        return self._entry is not None

    @property
    def distance_m(self) -> int:
        px = self.world_x + self._distance_offset_px
        if self._entry is not None:
            px += self._entry.normal_x
        return int(px / self._wcfg.px_per_meter)

    @property
    def _deadline(self) -> float:
        if self._entry is not None:
            return min(self._wcfg.max_episode_s, self._entry.t + RUSH_DURATION_S)
        return self._wcfg.max_episode_s

    def _drain_hp(self, dt: float) -> None:
        if not self.is_rush:
            super()._drain_hp(dt)

    def _collectibles_in_x_range(self, lo: float, hi: float) -> tuple[SimCollectible, ...]:
        first = bisect_left(self._max_collectible_ends, lo)
        last = bisect_right(self._collectible_starts, hi)
        return self._collectibles[first:last]

    def _collect(self, collectible: SimCollectible) -> None:
        if self.t >= self._deadline - _TIME_EPSILON_S:
            return
        kind = collectible.kind
        if kind == "blueprint":
            self.blueprint_count += 1
        elif kind == "gold_coin":
            self.gold_coins += 1
            self.coins += 1
        elif kind == "silver_coin":
            self.silver_coins += 1
            self.coins += 1
        elif kind == "chocolate":
            hp_before = self.hp_ratio
            super()._collect(collectible)
            self.chocolate_count += 1
            self.healed_hp += self.hp_ratio - hp_before
        elif kind == "shield":
            super()._collect(collectible)

    def _enter_rush(self) -> None:
        self._entry = _RushEntry(
            self.t, self.world_x, self.gold_coins, self.silver_coins, self.distance_m, self._collected_ids
        )
        # The bonus starts at the current track speed, with subsequent acceleration
        # still based on normal-track progress.
        self._activate_track(
            generate_rush_scenario(
                self._seed, len(self.rush_rounds) + 1, self._wcfg.max_vx_px_s * RUSH_DURATION_S
            ),
            set(),
        )
        self.world_x = 0.0
        self._reset_pose()

    def _next_vx(self) -> float:
        if self._entry is not None:
            return self.vx
        return super()._next_vx()

    def _finish_rush(self, entry: _RushEntry, completed: bool) -> None:
        self.rush_rounds.append(
            RushRound(
                entry.t,
                self.t,
                self.gold_coins - entry.gold_coins,
                self.silver_coins - entry.silver_coins,
                self.distance_m - entry.distance_m,
                completed,
            )
        )
        self._distance_offset_px += self.world_x
        self._activate_track(self._normal_track, entry.normal_collected_ids)
        # Land on a clear platform. Any distance skipped to find it earns no points.
        resume_x = entry.normal_x
        hazards = sorted((*self._cliffs, *self._obstacles), key=lambda h: h.world_x1)
        for hazard in hazards:
            if hazard.world_x1 > resume_x + 240.0:
                break
            if hazard.world_x2 + 28.0 > resume_x:
                resume_x = hazard.world_x2 + 28.0
        self._distance_offset_px -= resume_x - entry.normal_x
        self.world_x = resume_x
        self.invuln_until_t += self.t - entry.t
        self.vx = super()._next_vx()
        self._reset_pose()
        self._entry = None

    def step(self, dt: float, desired_space_down: bool) -> SimStepResult:
        if self.done:
            return super().step(dt, desired_space_down)
        entry = self._entry
        deadline = self._deadline
        result = super().step(min(dt, max(0.0, deadline - self.t)), desired_space_down)
        if self.t >= deadline - _TIME_EPSILON_S:
            self.t = deadline
            if self.t >= self._wcfg.max_episode_s and not self.done:
                self.done = True
                self.death_cause = "time_limit"
        if entry is not None and (self.done or self.t >= deadline):
            self._finish_rush(entry, self.t >= entry.t + RUSH_DURATION_S)
        elif entry is None and not self.done and self.blueprint_count >= BLUEPRINTS_PER_RUSH * (len(self.rush_rounds) + 1):
            self._enter_rush()
        return replace(result, done=self.done, death_cause=self.death_cause, t=self.t, distance_m=self.distance_m)

    def observe(self) -> FramePerception:
        perception = super().observe()
        return replace(perception, is_rush=True) if self.is_rush else perception


def simulate_scoring_episode(
    bot_cfg: BotConfig,
    vision_cfg: VisionConfig | None = None,
    scenario: ScenarioTrack | None = None,
    seed: int = 0,
    noise_cfg: NoiseProfile | None = None,
    world_cfg: WorldConfig | None = None,
) -> ScoringEpisodeResult:
    vcfg = vision_cfg if vision_cfg is not None else VisionConfig()
    wcfg = world_cfg if world_cfg is not None else WorldConfig()
    ncfg = noise_cfg if noise_cfg is not None else NoiseProfile()
    track = scenario if scenario is not None else generate_scoring_scenario(seed)
    world = ScoringWorld(track, seed, wcfg, vcfg, ncfg)
    survival = _run_episode(world, bot_cfg, vcfg, seed, ncfg, wcfg)
    return ScoringEpisodeResult(
        survival=survival,
        chocolate_count=world.chocolate_count,
        healed_hp=world.healed_hp,
        blueprint_count=world.blueprint_count,
        gold_coins=world.gold_coins,
        silver_coins=world.silver_coins,
        rush_rounds=tuple(world.rush_rounds),
    )


def evaluate_scoring_suite(
    bot_cfg: BotConfig,
    vision_cfg: VisionConfig | None = None,
    episodes: int = 30,
    seed: int = 0,
    noise_cfg: NoiseProfile | None = None,
    world_cfg: WorldConfig | None = None,
) -> ScoringSuiteReport:
    """Run sequentially so matching seeds can be reused for another route."""
    wcfg = world_cfg if world_cfg is not None else WorldConfig()
    ncfg = noise_cfg if noise_cfg is not None else NoiseProfile()
    results = tuple(
        simulate_scoring_episode(bot_cfg, vision_cfg, seed=seed + i, noise_cfg=ncfg, world_cfg=wcfg)
        for i in range(episodes)
    )
    survival = _aggregate_results([r.survival for r in results], wcfg.sim_fps, ncfg.enabled)
    return ScoringSuiteReport(survival, results)
