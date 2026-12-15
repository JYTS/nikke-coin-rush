"""Paired, observation-only comparisons on a fixed synthetic RUSH stage."""

from __future__ import annotations

import json
import pickle
import random
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from typing import Literal, Sequence

from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.tracker import PerceptionTracker
from coinrush.scoring import coin_points
from coinrush.sim.physics import SimChandelier, SimCollectible, SimWorld, SwingReleaseCurve, WorldConfig
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import FramePerception, PlayerState

_DEFAULT_SEEDS = (42, 43, 44, 45)
_MODES = ("baseline", "shadow", "active")
_Mode = Literal["baseline", "shadow", "active"]
_Phase = Literal["normal", "entry", "rush", "ending", "recovery"]
_RUSH_S = 6.22
_ENDING_S = 5.63
_CYCLE_COUNT = 8  # Cover about seven passes plus the next pattern entering the viewport.
_COL_STEP_PX = 38.65
_COLUMN_MASKS = (31, 20, 22, 9, 0, 30, 1, 1, 30, 0, 9, 21, 21, 18, 0, 31, 4, 4, 31, 0)
_ROW_Y = (322, 360, 399, 437, 476)
_HIGH_ROWS_Y = (206, 245, 283)
_HIGH_CYCLES = (1, 4)
_HEIGHT_RELEASE = SwingReleaseCurve(gravity_px_s2=3500, apex_feet_y_px=262.5)
_VISION = VisionConfig()
_NO_PLAYER = PlayerState(detected=False, bbox=None, feet_y=None, on_ground=False, shielded=False)


@dataclass(frozen=True)
class RushCase:
    name: str
    fps: int
    first_lamp_px: float
    elevated_coins: bool
    partial_detection: bool
    release_model: Literal["fixed", "height"]

    def __post_init__(self) -> None:
        if self.fps <= 0:
            raise ValueError("RUSH 场景帧率必须为正数。")


CASES = (
    RushCase("near-30-normal-visible-fixed", 30, 685, False, False, "fixed"),
    RushCase("far-40-normal-partial-height", 40, 815, False, True, "height"),
    RushCase("far-30-high-partial-fixed", 30, 815, True, True, "fixed"),
    RushCase("near-40-high-visible-height", 40, 685, True, False, "height"),
)


@dataclass(frozen=True)
class _Frame:
    t_s: float
    dt_s: float
    phase: _Phase
    key_seed: int
    missing_image: bool = False
    missing_player: bool = False
    missing_lamps: bool = False
    missing_coin_band_x: int | None = None


@dataclass(frozen=True)
class _Press:
    frame: int
    t_s: float


@dataclass(frozen=True)
class _PlanChange:
    frame: int
    action: str
    reason: str
    target_px: float
    support: int
    speed_px_s: float


@dataclass(frozen=True)
class _Outcome:
    gold: int
    coin_points: int
    first_jump: _Press | None
    jump_frames: tuple[int, ...]
    grapple_frames: tuple[int, ...]
    caught_lamp_ids: tuple[int, ...]
    grapple_whiffs: int
    other_uncaught_attempts: int
    operation_changes: tuple[tuple[int, bool, str, str], ...]
    plan_frames: int
    applied_plans: tuple[_PlanChange, ...]
    policy_rng_sha256: str


class RushPlannerUnavailableError(RuntimeError):
    """The current checkout has no RUSH planning policy interface."""


class _RushWorld(SimWorld):
    def __init__(self, lamps: tuple[SimChandelier, ...], coins: tuple[SimCollectible, ...], config: WorldConfig) -> None:
        super().__init__((), (), lamps, coins, world_cfg=config, vision_cfg=_VISION)

    def reset(self) -> None:
        super().reset()
        self.catches: dict[int, int] = {}

    def _step_sub(self, sub_dt: float, desired_space_down: bool, rising_edge: bool) -> None:
        super()._step_sub(sub_dt, desired_space_down, rising_edge)
        if self.attached_ch is not None:
            self.catches.setdefault(self.grapples, self.attached_ch.cid)


def _layout(case: RushCase) -> tuple[tuple[SimChandelier, ...], tuple[SimCollectible, ...]]:
    lamps: list[SimChandelier] = []
    coins: list[SimCollectible] = []
    for cycle in range(_CYCLE_COUNT):
        lamp_x = case.first_lamp_px + cycle * len(_COLUMN_MASKS) * _COL_STEP_PX
        lamps.append(SimChandelier(cycle + 1, lamp_x - 73, lamp_x + 73, 252, 325))
        for column, mask in enumerate(_COLUMN_MASKS):
            x = lamp_x + (column - 16.5) * _COL_STEP_PX
            rows = [y for index, y in enumerate(_ROW_Y) if mask & (16 >> index)]
            if case.elevated_coins and cycle in _HIGH_CYCLES and column < 6 and mask:
                rows = [*_HIGH_ROWS_Y, *rows]
            for y in rows:
                coins.append(SimCollectible(len(coins) + 1, "gold_coin", x - 14, x + 14, y - 14, y + 14))
    return tuple(lamps), tuple(coins)


def _frame_tape(case: RushCase, seed: int) -> tuple[_Frame, ...]:
    timing = random.Random(f"rush-routes:timing:{seed}")
    detection = random.Random(f"rush-routes:detection:{seed}")
    key_jitter = random.Random(f"rush-routes:keys:{seed}")
    frames = [
        _Frame(-2 / case.fps, 0, "normal", key_jitter.getrandbits(64)),
        _Frame(-1 / case.fps, 0, "entry", key_jitter.getrandbits(64)),
    ]
    t_s = 0.0
    missed_image = False
    while t_s < _RUSH_S:
        dt_s = min((1 + timing.uniform(-0.12, 0.12)) / case.fps, _RUSH_S - t_s)
        frame = _Frame(t_s, dt_s, "rush" if t_s < _ENDING_S else "ending", key_jitter.getrandbits(64))
        if case.partial_detection:
            no_image = t_s >= 2.4 and not missed_image
            drop_player = detection.random() < 0.04
            drop_lamps = detection.random() < 0.12
            drop_coin_band = detection.random() < 0.40
            coin_band_x = detection.randrange(_VISION.playfield_x1, _VISION.playfield_x2 - 139)
            frame = replace(
                frame,
                missing_image=no_image,
                missing_player=drop_player,
                missing_lamps=drop_lamps,
                missing_coin_band_x=coin_band_x if drop_coin_band else None,
            )
            missed_image |= no_image
        frames.append(frame)
        t_s += dt_s
    frames.extend((
        _Frame(_RUSH_S, 0, "recovery", key_jitter.getrandbits(64)),
        _Frame(_RUSH_S + 1 / case.fps, 0, "recovery", key_jitter.getrandbits(64)),
    ))
    return tuple(frames)


def _observe(world: SimWorld, normal: FramePerception, frame: _Frame) -> FramePerception:
    if frame.phase == "entry":
        return replace(normal, player=_NO_PLAYER, hp_ratio=None, has_ground_under_player=False, is_transition=True)
    if frame.phase in ("normal", "recovery"):
        return normal

    perception = world.observe()
    band_x = frame.missing_coin_band_x
    return replace(
        perception,
        player=_NO_PLAYER if frame.missing_player else perception.player,
        chandeliers=() if frame.missing_lamps else perception.chandeliers,
        collectibles=(
            perception.collectibles if band_x is None else
            tuple(c for c in perception.collectibles if not band_x <= c.bbox.cx < band_x + 140)
        ),
        is_rush=True,
        rush_ending=frame.phase == "ending",
    )


def _run(
    seed: int, config: WorldConfig, frames: tuple[_Frame, ...],
    lamps: tuple[SimChandelier, ...], coins: tuple[SimCollectible, ...], mode: _Mode,
) -> tuple[_Outcome, tuple[ActionDecision, ...]]:
    world = _RushWorld(lamps, coins, config)
    normal = SimWorld((), (), (), vision_cfg=_VISION).observe()
    tracker = PerceptionTracker(vision_cfg=_VISION)
    rng = random.Random(f"rush-routes:init:{seed}")
    policy = BotPolicy(ref_player_x=_VISION.ref_player_x, rng=rng)
    if mode != "baseline":
        enable = getattr(policy, "enable_rush_planning", None)
        if enable is None:
            raise RushPlannerUnavailableError("当前版本缺少 BotPolicy.enable_rush_planning，无法完成三模式配对。")
        enable(active=mode == "active")

    rng_digest = sha256(pickle.dumps(rng.getstate(), protocol=4))
    decisions: list[ActionDecision] = []
    jumps: list[int] = []
    grapples: list[int] = []
    changes: list[tuple[int, bool, str, str]] = []
    plan_frames = 0
    applied_plans: list[_PlanChange] = []
    for index, frame in enumerate(frames):
        # Divergent routes can consume different numbers of draws. Keep the
        # starting RNG state for each frame synchronized across all modes.
        rng.seed(frame.key_seed)
        if frame.missing_image:
            tracker.reset()
            policy.reset()
            decision = ActionDecision(False, "IDLE", "capture_failed")
            plan = None
        else:
            decision = policy.step(tracker.update(frame.t_s, _observe(world, normal, frame)))
            plan = None if mode == "baseline" else policy.last_rush_plan

        rng_digest.update(pickle.dumps(rng.getstate(), protocol=4))
        if not decisions or decisions[-1] != decision:
            changes.append((index, decision.desired_space_down, decision.state, decision.reason))
        decisions.append(decision)
        if plan is not None:
            plan_frames += 1
            if plan.applied:
                applied_plans.append(_PlanChange(
                    index, plan.action, plan.reason, float(plan.target_px), plan.support, float(plan.speed_px_s),
                ))

        if frame.dt_s > 0:
            previous_jumps, previous_grapples = world.jumps, world.grapples
            world.step(frame.dt_s, decision.desired_space_down)
            if world.jumps > previous_jumps:
                jumps.append(index)
            if world.grapples > previous_grapples:
                grapples.append(index)

    outcome = _Outcome(
        gold=world.coins,
        coin_points=coin_points(world.coins, 0),
        first_jump=_Press(jumps[0], frames[jumps[0]].t_s) if jumps else None,
        jump_frames=tuple(jumps),
        grapple_frames=tuple(grapples),
        caught_lamp_ids=tuple(world.catches.values()),
        grapple_whiffs=world.grapple_whiffs,
        other_uncaught_attempts=world.grapples - len(world.catches) - world.grapple_whiffs,
        operation_changes=tuple(changes),
        plan_frames=plan_frames,
        applied_plans=tuple(applied_plans),
        policy_rng_sha256=rng_digest.hexdigest(),
    )
    return outcome, tuple(decisions)


def _world_config(case: RushCase, seed: int) -> WorldConfig:
    speed = 975 + random.Random(f"rush-routes:speed:{seed}").uniform(-12, 12)
    return WorldConfig(
        sim_fps=case.fps,
        start_vx_px_s=speed,
        max_vx_px_s=speed,
        hp_drain_per_s=0,
        swing_release_curve=_HEIGHT_RELEASE if case.release_model == "height" else None,
    )


def _paired_case(case: RushCase, seed: int) -> dict:
    config = _world_config(case, seed)
    frames = _frame_tape(case, seed)
    lamps, coins = _layout(case)
    runs = {mode: _run(seed, config, frames, lamps, coins, mode) for mode in _MODES}
    baseline, baseline_decisions = runs["baseline"]
    shadow, shadow_decisions = runs["shadow"]
    active, active_decisions = runs["active"]
    shadow_operations_match = baseline_decisions == shadow_decisions
    shadow_rng_match = baseline.policy_rng_sha256 == shadow.policy_rng_sha256
    shadow_world_match = (
        baseline.gold, baseline.jump_frames, baseline.grapple_frames, baseline.caught_lamp_ids, baseline.grapple_whiffs
    ) == (
        shadow.gold, shadow.jump_frames, shadow.grapple_frames, shadow.caught_lamp_ids, shadow.grapple_whiffs
    )
    shadow_pass = shadow_operations_match and shadow_rng_match and shadow_world_match and not shadow.applied_plans
    first_active_change = next(
        (i for i, (base, changed) in enumerate(zip(baseline_decisions, active_decisions, strict=True)) if base != changed),
        None,
    )
    return {
        "seed": seed,
        "speed_px_s": config.start_vx_px_s,
        "frame_dt_s": [frame.dt_s for frame in frames],
        "first_ending_frame": next(i for i, frame in enumerate(frames) if frame.phase == "ending"),
        "missing_image_frames": [i for i, frame in enumerate(frames) if frame.missing_image],
        "shadow_operations_match": shadow_operations_match,
        "shadow_rng_match": shadow_rng_match,
        "shadow_world_match": shadow_world_match,
        "shadow_pass": shadow_pass,
        "first_active_operation_change": first_active_change,
        "delta_gold": active.gold - baseline.gold,
        "delta_coin_points": active.coin_points - baseline.coin_points,
        "modes": {mode: asdict(outcome) for mode, (outcome, _) in runs.items()},
    }


def _group(case: RushCase, seeds: Sequence[int]) -> dict:
    pairs = [_paired_case(case, seed) for seed in seeds]
    totals = {}
    for mode in _MODES:
        results = [pair["modes"][mode] for pair in pairs]
        totals[mode] = {
            "gold": sum(r["gold"] for r in results),
            "coin_points": sum(r["coin_points"] for r in results),
            "grapple_whiffs": sum(r["grapple_whiffs"] for r in results),
            "catches": sum(len(r["caught_lamp_ids"]) for r in results),
        }
    return {
        "case": asdict(case),
        "totals": totals,
        "delta_gold": sum(pair["delta_gold"] for pair in pairs),
        "delta_coin_points": sum(pair["delta_coin_points"] for pair in pairs),
        "improved_seeds": [pair["seed"] for pair in pairs if pair["delta_gold"] > 0],
        "regressed_seeds": [pair["seed"] for pair in pairs if pair["delta_gold"] < 0],
        "shadow_failures": [pair["seed"] for pair in pairs if not pair["shadow_pass"]],
        "pairs": pairs,
    }


def evaluate_rush_routes(seeds: Sequence[int] | None = None, *, cases: Sequence[RushCase] = CASES) -> dict:
    """Run baseline, shadow and active against the same fixed inputs per pair."""
    seeds = tuple(dict.fromkeys(_DEFAULT_SEEDS if seeds is None else seeds))
    if not seeds or not cases:
        raise ValueError("RUSH 配对至少需要一个随机种子和一个场景。")
    groups = [_group(case, seeds) for case in cases]
    return {
        "experiment": "rush-routes",
        "version": 1,
        "seeds": seeds,
        "rush_duration_s": _RUSH_S,
        "rush_ending_s": _ENDING_S,
        "shadow_pass": not any(group["shadow_failures"] for group in groups),
        "groups": groups,
    }


def show_rush_routes(seeds: Sequence[int] | None, as_json: bool) -> int:
    report = evaluate_rush_routes(seeds)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    else:
        print("=== 合成 RUSH 配对检验（金币为模拟碰撞收集计数） ===")
        print(f"只评估操作、随机状态及模拟结果一致性 {'通过' if report['shadow_pass'] else '失败'}")
        for group in report["groups"]:
            print(f"  {group['case']['name']} | 净变化 金 {group['delta_gold']:+d} / 点 {group['delta_coin_points']:+d}")
            print(f"    改善 {group['improved_seeds']} | 退化 {group['regressed_seeds']} | 一致性失败 {group['shadow_failures']}")
            for mode, total in group["totals"].items():
                print(
                    f"    {mode:8s} 金 {total['gold']:3d} / 点 {total['coin_points']:3d}"
                    f" | 空钩 {total['grapple_whiffs']:2d} | 接灯 {total['catches']:2d}"
                )
            for pair in group["pairs"]:
                jumps = [
                    f"{r['first_jump']['t_s']:.3f}s" if r["first_jump"] is not None else "无"
                    for r in pair["modes"].values()
                ]
                print(f"    种子 {pair['seed']} | 首跳 {' / '.join(jumps)} | 金 {pair['delta_gold']:+d}")
    return 0 if report["shadow_pass"] else 1
