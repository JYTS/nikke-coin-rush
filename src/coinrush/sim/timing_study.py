"""Paired offline timing sweeps using the live policy and simulated physics."""

from __future__ import annotations

import argparse
import json
import random
from collections import deque
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Sequence

from coinrush.bot.config import BotConfig, LampPlanningMode, RushPlanningMode
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker
from coinrush.config import AppConfig, load_config
from coinrush.sim.physics import NoiseProfile, SimChandelier, SimWorld, WorldConfig
from coinrush.sim.scenarios import (
    ScenarioTrack,
    generate_rush_scenario,
    generate_scenario,
    make_chained_chandelier_scenario,
    make_laser_chandelier_scenario,
)
from coinrush.sim.scoring import RUSH_DURATION_S
from coinrush.sim.timing_recordings import evaluate_recording


@dataclass(frozen=True)
class Variant:
    name: str
    hold_scale: float = 1.0
    hold_sign: int = 0
    dist: bool = True
    tap: bool = True
    enabled: bool | None = None
    jump_lead_s: float = 0.0
    hook_lag_add_s: float = 0.0

    def config(self, base: BotConfig) -> BotConfig:
        return replace(
            base,
            enable_human_jitter=base.enable_human_jitter if self.enabled is None else self.enabled,
            hold_jitter_s=base.hold_jitter_s * self.hold_scale,
            dist_jitter_px=base.dist_jitter_px if self.dist else 0.0,
            tap_sd_ms=base.tap_sd_ms if self.tap else 0.0,
            obs_jump_ttc_s=base.obs_jump_ttc_s + self.jump_lead_s,
            cliff_jump_ttc_s=base.cliff_jump_ttc_s + self.jump_lead_s,
            grapple_input_lag_s=base.grapple_input_lag_s + self.hook_lag_add_s,
        )


VARIANTS = (
    Variant("configured"),
    Variant("all_off", enabled=False),
    Variant("hold_half", hold_scale=0.5),
    Variant("hold_off", hold_scale=0.0),
    Variant("hold_minus", hold_sign=-1),
    Variant("hold_plus", hold_sign=1),
    Variant("dist_off", dist=False),
    Variant("tap_off", tap=False),
    Variant("jump_lead_20ms", jump_lead_s=0.020),
    Variant("hook_prediction_20ms", hook_lag_add_s=0.020),
    Variant("both_20ms", jump_lead_s=0.020, hook_lag_add_s=0.020),
)

SPLITS = {"train": (11, 23, 37, 49), "holdout": (1021, 1033, 1049, 1061)}
SCENES = ("ordinary", "long_cliff", "laser", "rush")
FPS = (30, 42, 49, 60)
TRANSPORT_MS = (0, 20, 35)
PLANNER_MODES = ("off", "shadow", "active")


class _PairedPolicy(BotPolicy):
    """Keep production sampling formulas, indexed by frame and jitter component."""

    def __init__(self, cfg: BotConfig, ref_x: int, seed: int, hold_sign: int) -> None:
        self._hold_sign = hold_sign
        self._case_seed = seed
        self._channels = tuple(random.Random(0) for _ in range(3))
        self.begin_frame(-1)
        super().__init__(cfg, ref_player_x=ref_x, rng=self._channels[0])

    def begin_frame(self, frame: int) -> None:
        self._frame = frame
        self._used: set[int] = set()

    def _select_channel(self, channel: int) -> None:
        self._rng = self._channels[channel]
        if channel not in self._used:
            self._rng.seed(f"timing:policy:{self._case_seed}:{self._frame}:{channel}")
            self._used.add(channel)

    def _sample_dist_jitter(self) -> float:
        self._select_channel(0)
        return super()._sample_dist_jitter()

    def _sample_tap_duration(self) -> float:
        self._select_channel(1)
        return super()._sample_tap_duration()

    def _sample_hold_jitter(self) -> float:
        self._select_channel(2)
        if self._hold_sign and self._cfg.enable_human_jitter:
            return self._hold_sign * self._cfg.hold_jitter_s
        return super()._sample_hold_jitter()


class _TimingWorld(SimWorld):
    def reset(self) -> None:
        super().reset()
        self.clean_landings = 0
        self._air_start_hits = 0

    def _step_sub(self, sub_dt: float, desired_space_down: bool, rising_edge: bool) -> None:
        grounded = self.on_ground
        if grounded:
            self._air_start_hits = self.damage_hits
        super()._step_sub(sub_dt, desired_space_down, rising_edge)
        if not grounded and self.on_ground and self.damage_hits == self._air_start_hits:
            self.clean_landings += 1


class _Transport:
    """Apply both edges after a fixed delay, including between capture ticks."""

    def __init__(self, delay_s: float, *, deadline_s: float) -> None:
        self.delay_s = delay_s
        self.deadline_s = deadline_s
        self.requested = self.applied = False
        self.pending: deque[tuple[float, bool]] = deque()

    def step(self, world: SimWorld, dt: float, desired: bool) -> None:
        if world.done:
            return
        if self.requested != desired:
            self.requested = desired
            self.pending.append((world.t + self.delay_s, desired))
        end = min(world.t + dt, self.deadline_s)
        while self.pending and self.pending[0][0] < end:
            at, state = self.pending.popleft()
            self._advance_to(world, at)
            if world.done:
                return
            self.applied = state
        self._advance_to(world, end)

    def _advance_to(self, world: SimWorld, end: float) -> None:
        if end > world.t:
            world.step(end - world.t, self.applied)
        if world.done and world.death_cause != "time_limit":
            world.t = min(world.t, end)
        elif world.done or end == self.deadline_s:
            # Use the requested endpoint when accumulated substeps round across the deadline.
            world.t = end
            world.done = end == self.deadline_s
            world.death_cause = "time_limit" if world.done else None


@dataclass(frozen=True)
class Outcome:
    completed: bool
    damage: int
    clean_landings: int
    whiffs: int
    coins: int
    death_cause: str | None
    lamp_applied_frames: int
    rush_plan_frames: int

    @property
    def safe_landing(self) -> bool:
        return self.completed and self.damage == 0 and self.clean_landings > 0


def _track(scene: str, seed: int, duration: float) -> ScenarioTrack:
    rng = random.Random(f"timing:track:{seed}")
    if scene == "ordinary":
        return generate_scenario(seed, length_px=8_000)
    if scene == "long_cliff":
        return make_chained_chandelier_scenario(rng.uniform(365, 455), rng.uniform(540, 690))
    if scene == "laser":
        first_lamp = rng.uniform(455, 520)
        second_lamp = first_lamp + rng.uniform(700, 880)
        track = make_laser_chandelier_scenario(
            first_lamp - 212, second_lamp - first_lamp + 424, first_lamp - 73,
        )
        second = SimChandelier(2, second_lamp - 73, second_lamp + 73)
        return replace(track, chandeliers=(*track.chandeliers, second))
    if scene == "rush":
        return generate_rush_scenario(seed, round_number=1, length_px=910.0 * duration)
    raise ValueError(f"unknown timing scene: {scene}")


def _run(
    config: AppConfig,
    track: ScenarioTrack,
    seed: int,
    world_config: WorldConfig,
    dt_jitter: float,
    transport_ms: int,
    rush: bool,
    variant: Variant,
    planning: tuple[LampPlanningMode, RushPlanningMode],
) -> Outcome:
    bot = variant.config(config.bot)
    observations = random.Random(0)
    obs_seeds = random.Random(f"timing:observation:{seed}")
    cadence = random.Random(f"timing:cadence:{seed}")
    world = _TimingWorld(
        track.cliffs, track.obstacles, track.chandeliers, track.collectibles,
        world_cfg=world_config, vision_cfg=config.vision, noise_cfg=NoiseProfile(enabled=True),
        noise_rng=observations,
    )
    tracker = PerceptionTracker(bot, config.vision)
    policy = _PairedPolicy(bot, config.vision.ref_player_x, seed, variant.hold_sign)
    lamp_mode, rush_mode = planning
    if lamp_mode != "off":
        policy.enable_lamp_planning(config.vision, active=lamp_mode == "active")
    if rush_mode != "off":
        policy.enable_rush_planning(active=rush_mode == "active")
    transport = _Transport(transport_ms / 1000, deadline_s=world_config.max_episode_s)
    frame = lamp_applied = rush_plans = 0
    while not world.done:
        observations.seed(obs_seeds.getrandbits(64))
        perception = world.observe()
        if rush:
            perception = replace(perception, is_rush=True)
        policy.begin_frame(frame)
        tracked = tracker.update(world.t, perception)
        next_dt = (1 + cadence.uniform(-dt_jitter, dt_jitter)) / world_config.sim_fps
        decision = policy.step(tracked)
        lamp_applied += any(plan is not None and plan.applied for plan in (
            policy.last_lamp_plan, policy.last_cliff_plan,
        ))
        rush_plans += policy.last_rush_plan is not None
        transport.step(world, next_dt, decision.desired_space_down)
        frame += 1

    return Outcome(
        world.death_cause == "time_limit",
        world.damage_hits,
        world.clean_landings,
        world.grapple_whiffs,
        world.coins,
        world.death_cause,
        lamp_applied,
        rush_plans,
    )


def _totals(pairs: Sequence[tuple[Outcome, Outcome]]) -> dict:
    return {
        "n": len(pairs),
        "completed": sum(result.completed for _, result in pairs),
        "success_lost": sum(base.completed and not result.completed for base, result in pairs),
        "success_rescued": sum(not base.completed and result.completed for base, result in pairs),
        "damage_hits": sum(result.damage for _, result in pairs),
        "safe_landing_episodes": sum(result.safe_landing for _, result in pairs),
        "safe_landing_lost": sum(base.safe_landing and not result.safe_landing for base, result in pairs),
        "safe_landing_rescued": sum(not base.safe_landing and result.safe_landing for base, result in pairs),
        "clean_landings": sum(result.clean_landings for _, result in pairs),
        "whiffs": sum(result.whiffs for _, result in pairs),
        "coins_delta": sum(result.coins - base.coins for base, result in pairs),
        "lamp_applied_frames": sum(result.lamp_applied_frames for _, result in pairs),
        "rush_plan_frames": sum(result.rush_plan_frames for _, result in pairs),
    }


def evaluate_timing(
    config: AppConfig,
    *,
    splits: Sequence[str] = tuple(SPLITS),
    scenes: Sequence[str] = SCENES,
    fps_values: Sequence[int] = FPS,
    transport_values: Sequence[int] = TRANSPORT_MS,
    variants: Sequence[Variant] = VARIANTS,
    lamp_mode: LampPlanningMode = "off",
    rush_mode: RushPlanningMode = "off",
) -> dict:
    if not variants or variants[0] != VARIANTS[0]:
        raise ValueError("the first variant must be the configured baseline")
    report = {}
    for split in splits:
        groups: dict[tuple[str, int, float, int], list[list[tuple[Outcome, Outcome]]]] = {}
        for scene, seed in product(scenes, SPLITS[split]):
            duration = RUSH_DURATION_S if scene == "rush" else 6.0 if scene == "ordinary" else 3.0
            track = _track(scene, seed, duration)
            # Cross transport separately from claw deployment. The latter varies by
            # case, and is held fixed across all treatments and FPS for that case.
            claw_ms = random.Random(f"timing:claw:{seed}").choice((12, 22, 34))
            speed = random.Random(f"timing:speed:{seed}").uniform(620, 880)
            for fps, dt_jitter, transport_ms in product(fps_values, (0.0, 0.25), transport_values):
                physics = WorldConfig(
                    sim_fps=fps, start_vx_px_s=speed, max_episode_s=duration, grapple_lag_s=claw_ms / 1000,
                )
                outcomes = [
                    _run(
                        config, track, seed, physics, dt_jitter, transport_ms, scene == "rush",
                        variant, (lamp_mode, rush_mode),
                    )
                    for variant in variants
                ]
                by_variant = groups.setdefault(
                    (scene, fps, dt_jitter, transport_ms), [[] for _ in variants],
                )
                for pairs, result in zip(by_variant, outcomes):
                    pairs.append((outcomes[0], result))
        report[split] = {
            "seeds": SPLITS[split],
            "totals": {
                variant.name: _totals([pair for group in groups.values() for pair in group[i]])
                for i, variant in enumerate(variants)
            },
            "strata": [
                {
                    "scene": scene, "fps": fps, "dt_jitter": dt_jitter, "transport_ms": delay,
                    "variants": {variant.name: _totals(pairs) for variant, pairs in zip(variants, group)},
                }
                for (scene, fps, dt_jitter, delay), group in groups.items()
            ],
        }
    return {
        "bot_config": asdict(config.bot),
        "planning": {"lamp": lamp_mode, "rush": rush_mode, "lamp_library": "visible_only"},
        "simulation": report,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--fps", type=int, choices=FPS, action="append")
    parser.add_argument(
        "--lamp-planning", choices=PLANNER_MODES, default="off",
        help="Lamp planning mode (default: off, overrides TOML lamp_planning).",
    )
    parser.add_argument(
        "--rush-planning", choices=PLANNER_MODES, default="off",
        help="RUSH planning mode (default: off, overrides TOML rush_planning).",
    )
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--recordings-only", action="store_true")
    args = parser.parse_args(argv)
    if args.recordings_only and not args.run:
        parser.error("--recordings-only requires at least one --run")
    config = load_config(args.config)
    result = {}
    if not args.recordings_only:
        result = evaluate_timing(
            config, splits=args.split or tuple(SPLITS), fps_values=args.fps or FPS,
            lamp_mode=args.lamp_planning, rush_mode=args.rush_planning,
        )
    if args.run:
        result["recordings"] = [evaluate_recording(path, config.vision) for path in args.run]
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
