"""Paired, synthetic cliff-route experiments with observation-only candidates."""

from __future__ import annotations

import json
import math
import random
from collections import deque
from dataclasses import asdict, dataclass, replace
from typing import Sequence

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import ActionDecision, BotPolicy, _ray_intercepts_chandelier
from coinrush.bot.tracker import PerceptionTracker, TrackedState, predict_ballistic_y
from coinrush.sim.physics import (
    NoiseProfile,
    SimChandelier,
    SimCliff,
    SimObstacle,
    SimWorld,
    SwingReleaseCurve,
    WorldConfig,
)
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import Chandelier, GameState

ROUTES = ("baseline", "early_release", "reserve_far")
DEFAULT_SEEDS = (1200, 1201, 1202, 2401, 2402)
LAUNCH_SPEEDS = (520, 735, 810)
HEIGHT_STUDY_EXTRA_LAUNCH = 905
_HEIGHT_ROUTES = ("baseline", "early_release", "double_release")
_RELEASE_TRAVEL_CUTS_PX = (105, 180)
_RELEASE_HEIGHTS = ((3500, 235), (4400, 225))  # Gravity and body-center apex.
_CENTER_TO_FEET_PX = 27.5
_VISION = VisionConfig()
_CLIFF_START_X = 700
_LAMP_HALF_WIDTH = 73
_LANDING_GAP = 220
_MAX_EPISODE_S = 5.0
_NOISE = NoiseProfile(enabled=True)


@dataclass(frozen=True)
class RouteCase:
    name: str
    first_lead_px: int
    offsets_px: tuple[int, ...]
    fps: int
    speed_px_s: int
    lag_ms: int
    detach_dist_px: int
    laser: SimObstacle | None = None


CASES = (
    RouteCase("a-29", 85, (0, 457, 910), 29, 760, 16, 95),
    RouteCase("a-39", 85, (0, 457, 910), 39, 850, 32, 120),
    RouteCase("b-35", 107, (0, 436, 884), 35, 800, 24, 95),
    RouteCase("b-39", 107, (0, 436, 884), 39, 760, 32, 120),
    RouteCase("tight-39", 128, (0, 345, 549), 39, 760, 32, 120),
    RouteCase("wide-39", 105, (0, 531, 1030), 39, 850, 32, 105),
    RouteCase("b-laser", 107, (0, 436, 884), 35, 800, 24, 95, SimObstacle("laser", 1370, 1420, 375, 390)),
)
LONG_CASE = RouteCase("long-5", 80, (0, 449, 913, 1368, 1825), 41, 865, 24, 105)


@dataclass(frozen=True)
class RouteResult:
    outcome: str
    damage_hits: int
    grapple_whiffs: int
    other_uncaught_attempts: int
    grapple_frames: tuple[int, ...]
    caught_lamps: tuple[int, ...]
    first_release_frame: int | None
    reserve_frames: tuple[int, ...]
    clipped_reserve_frames: tuple[int, ...]


def _open_cliff(ts: TrackedState) -> bool:
    p = ts.perception
    x = _VISION.ref_player_x
    return (
        p.state == GameState.PLAYING
        and not (p.is_transition or p.is_rush or ts.grounded or p.has_ground_under_player or p.obstacles)
        and any(cl.x1 <= x < cl.x2 == ts.obstacle_right_limit_x for cl in p.cliffs)
    )


def _visible_handoff(ts: TrackedState, min_dist_px: float) -> bool:
    return _open_cliff(ts) and any(lamp.dist_px >= min_dist_px for lamp in ts.valid_chandeliers)


def _far_hypotheses(ts: TrackedState, near: Chandelier, far: Chandelier) -> tuple[Chandelier, ...]:
    if far.bbox.x2 < ts.obstacle_right_limit_x:
        return (far,)
    # Estimate width only for a real, edge-clipped box with comparable
    # vertical bounds. 55 px is the detector's minimum visible lamp width.
    visible = far.bbox.x2 - far.bbox.x1
    near_width = near.bbox.x2 - near.bbox.x1
    if (
        visible < 55 or visible > 1.2 * near_width
        or abs(far.bbox.y1 - near.bbox.y1) > 8 or abs(far.bbox.y2 - near.bbox.y2) > 8
    ):
        return ()
    widths = (
        max(visible, round(0.8 * near_width)),
        max(visible, near_width),
        round(1.2 * near_width),
    )
    hypotheses = []
    for width in dict.fromkeys(widths):
        bbox = replace(far.bbox, x2=far.bbox.x1 + width)
        hypotheses.append(replace(far, bbox=bbox, anchor_x=bbox.cx, dist_px=bbox.cx - _VISION.ref_player_x))
    return tuple(hypotheses)


def _reserve_far_lamp(
    ts: TrackedState,
    poses: deque[tuple[float, float]],
    release_t: float,
    cfg: BotConfig,
) -> Chandelier | None:
    """Decline the nearer lamp only with a credible window on another visible lamp."""
    if len(poses) < 3 or not _open_cliff(ts):
        return None
    ref_x = _VISION.ref_player_x
    lamps = sorted(
        (lamp for lamp in ts.valid_chandeliers if lamp.dist_px >= 35),
        key=lambda lamp: lamp.dist_px,
    )
    if len(lamps) != 2:
        return None
    near, far = lamps
    if (
        near.bbox.x1 <= _VISION.playfield_x1 + 4
        or near.bbox.x2 >= ts.obstacle_right_limit_x
        or far.bbox.x2 > ts.obstacle_right_limit_x
        or near.bbox.x2 > far.bbox.x1
    ):
        return None
    far_options = _far_hypotheses(ts, near, far)
    if not far_options:
        return None
    recent = tuple(poses)
    (t0, y0), (t1, y1), (t2, y2) = recent[-3:]
    dt = t2 - t1
    if not (0.015 <= t1 - t0 <= 0.06 and 0.015 <= dt <= 0.06):
        return None
    # Allow the first frames off an observed ascent, including the apex.
    # An unrelated, already falling pose gives no evidence for this route.
    if not any(prev_y - y >= 2 for (_, prev_y), (_, y) in zip(recent, recent[1:])):
        return None
    vy = (y2 - y1) / dt + 0.5 * cfg.gravity_px_s2 * dt
    prev_vy = (y1 - y0) / (t1 - t0) + 0.5 * cfg.gravity_px_s2 * (t1 - t0)
    if vy > 320 or abs(vy - prev_vy - cfg.gravity_px_s2 * dt) > 170:
        return None
    cooldown = max(0.0, release_t + cfg.grapple_release_cooldown_s - ts.t)
    vx = ts.vx_px_s
    if vx <= 0:
        return None
    # Check for a credible near shot throughout its remaining visible window.
    # Beyond this short horizon, let the base policy respond to more evidence.
    near_deadline = (near.dist_px - 35) / vx
    horizon = 0.26
    if near_deadline > horizon or y2 + 7 < cfg.grapple_ceiling_y:
        return None

    def intersections(lamp: Chandelier, wait_s: float, top_ratio: float) -> tuple[bool, ...]:
        shift = vx * wait_s
        bbox = replace(lamp.bbox, x1=round(lamp.bbox.x1 - shift), x2=round(lamp.bbox.x2 - shift))
        projected = replace(lamp, bbox=bbox, anchor_x=bbox.cx, dist_px=bbox.cx - ref_x)
        return tuple(
            _ray_intercepts_chandelier(
                feet, speed, vx, ref_x, projected, cfg,
                cfg.grapple_safe_catch_y, catch_top_ratio=top_ratio,
            )
            for feet, speed in (
                predict_ballistic_y(y2 + dy, vy + dv, wait_s, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
                for dy in (-7, 0, 7) for dv in (-110, 0, 110)
            )
        )

    if cooldown <= near_deadline:
        near_samples = math.ceil((near_deadline - cooldown) / 0.01)
        near_windows = (
            intersections(near, min(near_deadline, cooldown + tick * 0.01), 0.12)
            for tick in range(near_samples + 1)
        )
        if any(window[4] or sum(window) >= 5 for window in near_windows):
            return None
    # Demand two adjacent viable observations a frame apart, after the
    # cooldown. A single even narrower gap is too sensitive to timing noise.
    last_viable = False
    last_robust = False
    for tick in range(1, math.floor(horizon / dt) + 1):
        wait_s = cooldown + tick * dt
        if wait_s > horizon:
            break
        windows = tuple(
            intersections(option, wait_s, 0.22)
            if 35 + vx * dt <= option.dist_px - vx * wait_s <= cfg.grapple_ray_max_dist_px else ()
            for option in far_options
        )
        viable = all(window and window[4] for window in windows)
        robust = viable and all(all(window) for window in windows)
        if last_viable and viable and (last_robust or robust):
            return near
        last_viable = viable
        last_robust = robust
    return None


class _RoutePolicy:
    """Keep interventions and any mutable config local to one policy instance."""

    def __init__(self, route: str, cfg: BotConfig, rng: random.Random) -> None:
        self._route = route
        self._cfg = replace(cfg)
        self._policy = BotPolicy(self._cfg, ref_player_x=_VISION.ref_player_x, rng=rng)
        self._attempts = 0
        self._release_t: float | None = None
        self._prev_t: float | None = None
        self._poses: deque[tuple[float, float]] = deque(maxlen=5)
        self.reserved_this_frame = False
        self.clipped_reserve_this_frame = False

    def step(self, ts: TrackedState) -> ActionDecision:
        self.reserved_this_frame = False
        self.clipped_reserve_this_frame = False
        dt = ts.t - self._prev_t if self._prev_t is not None else 0.0
        self._prev_t = ts.t
        travel = self._cfg.grapple_travel_px
        if (
            self._route == "early_release" and self._attempts == 1 and self._release_t is None
            and _visible_handoff(ts, self._cfg.grapple_min_dist_px)
        ):
            self._cfg.grapple_travel_px = max(1.0, travel - 3 * dt * ts.vx_px_s)
        if (
            self._route == "double_release" and 1 <= self._attempts <= len(_RELEASE_TRAVEL_CUTS_PX)
            and _visible_handoff(ts, self._cfg.grapple_min_dist_px)
        ):
            self._cfg.grapple_travel_px = max(1.0, travel - _RELEASE_TRAVEL_CUTS_PX[self._attempts - 1])
        if self._route == "reserve_far" and self._attempts == 1:
            player = ts.perception.player
            if player.detected and player.bbox is not None and _open_cliff(ts):
                # Center is less sensitive to the rolling sprite's foot-box curl.
                self._poses.append((ts.t, player.bbox.cy + 27.5))
                leave = (
                    _reserve_far_lamp(ts, self._poses, self._release_t, self._cfg)
                    if self._release_t is not None else None
                )
                if leave is not None:
                    self.clipped_reserve_this_frame = any(
                        ch.bbox.x2 == ts.obstacle_right_limit_x for ch in ts.valid_chandeliers
                    )
                    ts = replace(ts, valid_chandeliers=tuple(ch for ch in ts.valid_chandeliers if ch != leave))
                    self.reserved_this_frame = True
            else:
                self._poses.clear()
        try:
            decision = self._policy.step(ts)
        finally:
            self._cfg.grapple_travel_px = travel
        if decision.reason == "grapple_chandelier":
            self._attempts += 1
        if decision.reason == "grapple_release" and self._release_t is None:
            self._release_t = ts.t
        return decision


def simulate(case: RouteCase, launch_speed: int, seed: int, route: str) -> RouteResult:
    if route not in ROUTES:
        raise ValueError(f"unknown route: {route}")
    return _simulate(case, launch_speed, seed, route)


def _simulate(
    case: RouteCase, launch_speed: int | None, seed: int, route: str, release_curve: SwingReleaseCurve | None = None,
) -> RouteResult:
    centers = tuple(_CLIFF_START_X + case.first_lead_px + offset for offset in case.offsets_px)
    cliff_end = centers[-1] + _LANDING_GAP
    noise_seeds = random.Random(seed + 1_000_000)
    frame_rng = random.Random(0)
    timing_rng = random.Random(seed + 3_000_000)
    world = SimWorld(
        cliffs=(SimCliff(_CLIFF_START_X, cliff_end),),
        obstacles=() if case.laser is None else (case.laser,),
        chandeliers=tuple(
            SimChandelier(index, center - _LAMP_HALF_WIDTH, center + _LAMP_HALF_WIDTH)
            for index, center in enumerate(centers, 1)
        ),
        world_cfg=WorldConfig(
            sim_fps=case.fps, start_vx_px_s=case.speed_px_s, max_vx_px_s=case.speed_px_s,
            grapple_lag_s=case.lag_ms / 1000, swing_detach_rel_x=-case.detach_dist_px,
            swing_launch_vy_px_s=-launch_speed if launch_speed is not None else WorldConfig.swing_launch_vy_px_s,
            max_episode_s=_MAX_EPISODE_S, swing_release_curve=release_curve,
        ),
        vision_cfg=_VISION,
        noise_cfg=_NOISE,
        noise_rng=frame_rng,
    )
    cfg = BotConfig(default_vx_px_s=case.speed_px_s)
    tracker = PerceptionTracker(cfg, _VISION)
    policy = _RoutePolicy(route, cfg, random.Random(seed + 2_000_000))
    first_release = None
    reserve_frames: list[int] = []
    clipped_reserve_frames: list[int] = []
    grapple_frames: list[int] = []
    caught_lamps: dict[int, int] = {}
    frame = 0
    landed = False
    while not (world.done or landed):
        # An airborne frame consumes more draws than a grounded frame. Give
        # each index its own seed so this cannot shift later paired frames.
        frame_rng.seed(noise_seeds.getrandbits(64))
        decision = policy.step(tracker.update(world.t, world.observe()))
        if first_release is None and decision.reason == "grapple_release":
            first_release = frame
        if policy.reserved_this_frame:
            reserve_frames.append(frame)
        if policy.clipped_reserve_this_frame:
            clipped_reserve_frames.append(frame)
        jitter = timing_rng.uniform(-_NOISE.frame_dt_jitter_frac, _NOISE.frame_dt_jitter_frac)
        attempts_before = world.grapples
        world.step((1.0 + jitter) / case.fps, decision.desired_space_down)
        if world.grapples > attempts_before:
            grapple_frames.append(frame)
        if world.attached_ch is not None:
            caught_lamps[world.grapples] = world.attached_ch.cid
        landed = world.world_x > cliff_end and world.on_ground
        frame += 1

    return RouteResult(
        outcome="landed" if landed else (world.death_cause or "unknown"),
        damage_hits=world.damage_hits,
        grapple_whiffs=world.grapple_whiffs,
        other_uncaught_attempts=world.grapples - len(caught_lamps) - world.grapple_whiffs,
        grapple_frames=tuple(grapple_frames),
        caught_lamps=tuple(caught_lamps.values()),
        first_release_frame=first_release,
        reserve_frames=tuple(reserve_frames),
        clipped_reserve_frames=tuple(clipped_reserve_frames),
    )


def _group_counts(pairs: list[tuple[int, dict[str, RouteResult]]]) -> dict[str, dict]:
    baseline = {seed for seed, results in pairs if results["baseline"].outcome == "landed"}
    counts = {}
    for route in ROUTES:
        landed = {seed for seed, results in pairs if results[route].outcome == "landed"}
        outcomes = [results[route] for _, results in pairs]
        changed_grapples = {
            seed for seed, results in pairs if results[route].grapple_frames != results["baseline"].grapple_frames
        }
        counts[route] = {
            "landed": len(landed),
            "uninjured_landed": sum(r.outcome == "landed" and r.damage_hits == 0 for r in outcomes),
            "rescued_seeds": sorted(landed - baseline),
            "new_failure_seeds": sorted(baseline - landed),
            "grapple_whiffs": sum(r.grapple_whiffs for r in outcomes),
            "other_uncaught_attempts": sum(r.other_uncaught_attempts for r in outcomes),
            "injured": sum(r.damage_hits > 0 for r in outcomes),
            "damage_hits": sum(r.damage_hits for r in outcomes),
            "reserve_seeds": [seed for seed, results in pairs if results[route].reserve_frames],
            "clipped_reserve_seeds": [seed for seed, results in pairs if results[route].clipped_reserve_frames],
            "reserve_unchanged_seeds": [
                seed for seed, results in pairs if results[route].reserve_frames and seed not in changed_grapples
            ],
            "grapple_changed_seeds": sorted(changed_grapples),
        }
    return counts


def compare(cases: Sequence[RouteCase], seeds: Sequence[int], launch_speeds: Sequence[int]) -> dict:
    groups = []
    for case in cases:
        for speed in launch_speeds:
            pairs = [
                (seed, {route: simulate(case, speed, seed, route) for route in ROUTES})
                for seed in dict.fromkeys(seeds)
            ]
            groups.append({
                "case": asdict(case),
                "launch_speed_px_s": speed,
                "pairs": len(pairs),
                "routes": _group_counts(pairs),
                "results": [
                    {"seed": seed, "routes": {route: asdict(result) for route, result in results.items()}}
                    for seed, results in pairs
                ],
            })
    return {
        "schema_version": 1,
        "cliff_start_x": _CLIFF_START_X,
        "lamp_width_px": 2 * _LAMP_HALF_WIDTH,
        "landing_gap_px": _LANDING_GAP,
        "max_episode_s": _MAX_EPISODE_S,
        "noise": asdict(_NOISE),
        "groups": groups,
    }


def compare_height_study(
    cases: Sequence[RouteCase], seeds: Sequence[int], launch_speeds: Sequence[int] = LAUNCH_SPEEDS,
) -> dict:
    cases = tuple(dict.fromkeys(cases))
    seeds = tuple(dict.fromkeys(seeds))
    models = [
        {"name": f"fixed-{speed}", "kind": "fixed", "launch_speed_px_s": speed, "gravity_px_s2": WorldConfig.gravity_px_s2,
         "manual_launch_factor": 0.85}
        for speed in dict.fromkeys(launch_speeds)
    ] + [
        {"name": f"height-{gravity}-{apex}", "kind": "height", "gravity_px_s2": gravity,
         "apex_center_y_px": apex, "apex_feet_y_px": apex + _CENTER_TO_FEET_PX}
        for gravity, apex in _RELEASE_HEIGHTS
    ]
    groups = []
    for model in models:
        fixed_speed = model.get("launch_speed_px_s")
        curve = (
            SwingReleaseCurve(model["gravity_px_s2"], model["apex_feet_y_px"])
            if fixed_speed is None else None
        )
        for case in cases:
            pairs = [
                (seed, {route: _simulate(case, fixed_speed, seed, route, curve) for route in _HEIGHT_ROUTES})
                for seed in seeds
            ]
            baseline = {seed for seed, results in pairs if results["baseline"].outcome == "landed"}
            counts = {}
            for route in _HEIGHT_ROUTES:
                landed = {seed for seed, results in pairs if results[route].outcome == "landed"}
                counts[route] = {
                    "landed": len(landed),
                    "uninjured_landed": sum(not results[route].damage_hits for seed, results in pairs if seed in landed),
                    "rescued_seeds": sorted(landed - baseline),
                    "new_failure_seeds": sorted(baseline - landed),
                }
            groups.append({
                "case": case.name,
                "model": model["name"],
                "routes": counts,
                "results": [
                    {
                        "seed": seed,
                        "routes": {
                            route: {
                                "outcome": result.outcome,
                                "damage_hits": result.damage_hits,
                                "grapple_frames": result.grapple_frames,
                                "caught_lamps": result.caught_lamps,
                                "first_release_frame": result.first_release_frame,
                            }
                            for route, result in results.items()
                        },
                    }
                    for seed, results in pairs
                ],
            })
    return {
        "schema_version": 1,
        "experiment": "height-study",
        "case_seed_pairs": len(cases) * len(seeds),
        "cliff_start_x": _CLIFF_START_X,
        "lamp_width_px": 2 * _LAMP_HALF_WIDTH,
        "landing_gap_px": _LANDING_GAP,
        "max_episode_s": _MAX_EPISODE_S,
        "noise": asdict(_NOISE),
        "models": models,
        "cases": [asdict(case) for case in cases],
        "seeds": seeds,
        "double_release_travel_cuts_px": _RELEASE_TRAVEL_CUTS_PX,
        "groups": groups,
    }


def _show_height_study(report: dict) -> None:
    print(f'松爪高度实验（{report["case_seed_pairs"]} 个场景／种子组合，各物理假设重复使用）')
    print("各路线报告落地／无伤落地，以及相对同组基线的救回和新增失败种子。")
    for model in report["models"]:
        name = model["name"]
        gravity = model["gravity_px_s2"]
        if model["kind"] == "fixed":
            print(
                f'{name} 固定上抛 {model["launch_speed_px_s"]} px/s，'
                f'主动松爪乘 {model["manual_launch_factor"]}，重力 {gravity} px/s^2'
            )
        else:
            print(f'{name} 高度相关上抛，中心目标顶点 y={model["apex_center_y_px"]} px，重力 {gravity} px/s^2')
        for group in report["groups"]:
            if group["model"] != name:
                continue
            print(f'  {group["case"]}')
            for route, row in group["routes"].items():
                print(
                    f'    {route:14} {row["landed"]}/{row["uninjured_landed"]}  '
                    f'救回 {row["rescued_seeds"]}  新增失败 {row["new_failure_seeds"]}'
                )


def show_comparison(
    case_name: str | None, seeds: Sequence[int] | None, launch: int | None, as_json: bool, *, height_study: bool = False,
) -> int:
    available_cases = (*CASES, LONG_CASE) if height_study else CASES
    cases = CASES if case_name is None else tuple(case for case in available_cases if case.name == case_name)
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    launch_speeds = LAUNCH_SPEEDS if launch is None else (launch,)
    report = compare_height_study(cases, seeds, launch_speeds) if height_study else compare(cases, seeds, launch_speeds)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if height_study:
        _show_height_study(report)
        return 0
    print("吊灯离线配对（落地／无伤落地，空钩／其余未接灯，受伤局／受伤次数）")
    for group in report["groups"]:
        print(f'{group["case"]["name"]}  上抛 {group["launch_speed_px_s"]} px/s  {group["pairs"]} 组')
        for route, row in group["routes"].items():
            print(
                f'  {route:13} {row["landed"]}/{row["uninjured_landed"]}  '
                f'空钩 {row["grapple_whiffs"]}/{row["other_uncaught_attempts"]}  '
                f'受伤 {row["injured"]}/{row["damage_hits"]}  '
                f'救回 {row["rescued_seeds"]}  新增失败 {row["new_failure_seeds"]}'
                + (
                    f'  远灯预留判定 {row["reserve_seeds"]}（截边 {row["clipped_reserve_seeds"]}，'
                    f'出爪未变 {row["reserve_unchanged_seeds"]}）'
                    if row["reserve_seeds"] else ""
                )
            )
    return 0
