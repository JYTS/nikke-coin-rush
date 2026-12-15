"""Paired, synthetic cliff-route experiments with observation-only candidates."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, fields, replace
from functools import partial
from typing import Sequence

from coinrush.bot.config import BotConfig
from coinrush.bot.lamp_layout import LampSample
from coinrush.bot.policy import ActionDecision, BotPolicy, _ray_intercepts_chandelier
from coinrush.bot.tracker import PerceptionTracker, TrackedState, predict_ballistic_y
from coinrush.sim.physics import (
    NoiseProfile,
    SimChandelier,
    SimCliff,
    SimObstacle,
    SimStepResult,
    SimWorld,
    SwingReleaseCurve,
    WorldConfig,
)
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import Chandelier, GameState

ROUTES = ("baseline", "early_release", "reserve_far")
_POLICY_ROUTES = {"release": "release", "shadow": "route", "active": "route", "rolling": "rolling"}
DEFAULT_SEEDS = (1200, 1201, 1202, 2401, 2402)
LAUNCH_SPEEDS = (520, 735, 810)
HEIGHT_STUDY_EXTRA_LAUNCH = 905
_HEIGHT_ROUTES = ("baseline", "early_release", "double_release")
_PLANNER_ROUTES = ("baseline", "double_release", "dynamic")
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


@dataclass(frozen=True)
class _GroundLaser:
    width_px: int
    lamp_offsets_px: tuple[int, ...]
    start_after_shore_px: int = 125
    y1: int = 540
    y2: int = 552
    tail_clearance_px: int = 16


@dataclass(frozen=True, kw_only=True)
class _GroundLaserCase(RouteCase):
    ground_laser: _GroundLaser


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
LONG_PREFIX_CASE = replace(LONG_CASE, name="long-3", offsets_px=LONG_CASE.offsets_px[:3])
_PREFIX_CASES = (LONG_CASE, LONG_PREFIX_CASE)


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


@dataclass(frozen=True)
class _PlanEvent:
    frame: int
    action: str
    route: str
    reason: str
    applied: bool
    target_px: float | None
    decision_reason: str


@dataclass
class _EpisodeTrace:
    release_frames: list[int] = field(default_factory=list)
    plans: list[_PlanEvent] = field(default_factory=list)
    # Keep full policy inputs and decisions when doing a frame-by-frame comparison.
    frames: list[tuple[TrackedState, ActionDecision]] | None = None


@dataclass
class _HookAttempt:
    frame: int
    t_s: float
    resolution: str = "uncaught"
    lamp_id: int | None = None
    resolved_t_s: float | None = None


@dataclass
class _HookTrace(_EpisodeTrace):
    first_jump: tuple[int, float] | None = None
    attempts: list[_HookAttempt] = field(default_factory=list)
    cliff_plans: dict[int, dict] = field(default_factory=dict)
    initial_rng_state: int | None = None
    frame_randomness: list[tuple[int, int, float, int]] = field(default_factory=list)


class _HookStudyWorld(SimWorld):
    """Observe the real input and catch counters at the physics substep boundary."""

    def __init__(
        self, *args, trace: _HookTrace | None, laser_exit_x: float | None = None, **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._trace = trace
        self._frame = 0
        self._laser_exit_x = laser_exit_x
        self.landed_past_laser = False

    def step(self, dt: float, desired_space_down: bool) -> SimStepResult:
        result = super().step(dt, desired_space_down)
        self._frame += 1
        return result

    def _step_sub(self, sub_dt: float, desired_space_down: bool, rising_edge: bool) -> None:
        t = self.t
        jumps, attempts, whiffs = self.jumps, self.grapples, self.grapple_whiffs
        super()._step_sub(sub_dt, desired_space_down, rising_edge)
        if self._laser_exit_x is not None and not self.done and self.on_ground and self.world_x > self._laser_exit_x:
            self.landed_past_laser = True
            self.done = True
        if self._trace is None:
            return
        if self.jumps > jumps and self._trace.first_jump is None:
            self._trace.first_jump = (self._frame, t)
        if self.grapples > attempts:
            self._trace.attempts.append(_HookAttempt(self._frame, t))
        if not self._trace.attempts or self._trace.attempts[-1].resolution != "uncaught":
            return
        attempt = self._trace.attempts[-1]
        if self.attached_ch is not None:
            attempt.resolution = "caught"
            attempt.lamp_id = self.attached_ch.cid
            attempt.resolved_t_s = self.t
        elif self.grapple_whiffs > whiffs:
            attempt.resolution = "whiff"
            attempt.resolved_t_s = self.t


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

    def __init__(
        self, route: str, cfg: BotConfig, rng: random.Random, *,
        library: tuple[LampSample, ...] | None = None,
    ) -> None:
        self._route = route
        self._cfg = replace(cfg)
        self._policy = BotPolicy(self._cfg, ref_player_x=_VISION.ref_player_x, rng=rng)
        strategy = "release" if route == "dynamic" else _POLICY_ROUTES.get(route)
        if strategy is not None:
            self._policy.enable_lamp_planning(_VISION, library, active=route != "shadow", strategy=strategy)
        self._attempts = 0
        self._release_t: float | None = None
        self._prev_t: float | None = None
        self._poses: deque[tuple[float, float]] = deque(maxlen=5)
        self.reserved_this_frame = False
        self.clipped_reserve_this_frame = False

    def record(self, trace: _EpisodeTrace, frame: int, ts: TrackedState, decision: ActionDecision) -> None:
        if trace.frames is not None:
            trace.frames.append((ts, decision))
        if decision.reason == "grapple_release":
            trace.release_frames.append(frame)
        if self._route == "dynamic" or self._route in _POLICY_ROUTES:
            if (plan := self._policy.last_lamp_plan) is not None:
                trace.plans.append(_PlanEvent(
                    frame, plan.action, plan.route, plan.reason, plan.applied, plan.target_px, decision.reason,
                ))
        if isinstance(trace, _HookTrace) and self._route in ("shadow", "active", "rolling"):
            if (cliff_plan := self._policy.last_cliff_plan) is not None:
                trace.cliff_plans[frame] = {**asdict(cliff_plan), "frame": frame, "decision_reason": decision.reason}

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
    if route not in ROUTES and route not in _POLICY_ROUTES:
        raise ValueError(f"unknown route: {route}")
    trace = _HookTrace() if route in _POLICY_ROUTES else None
    return _simulate(case, launch_speed, seed, route, trace=trace)


def _simulate(
    case: RouteCase, launch_speed: int | None, seed: int, route: str, release_curve: SwingReleaseCurve | None = None,
    *, trace: _EpisodeTrace | None = None, library: tuple[LampSample, ...] | None = None,
) -> RouteResult:
    centers = tuple(_CLIFF_START_X + case.first_lead_px + offset for offset in case.offsets_px)
    cliff_end = centers[-1] + _LANDING_GAP
    laser_exit_x = None
    obstacles = () if case.laser is None else (case.laser,)
    ground_laser = case.ground_laser if isinstance(case, _GroundLaserCase) else None
    if ground_laser is not None:
        start = cliff_end + ground_laser.start_after_shore_px
        tail = start + ground_laser.width_px
        obstacles += (SimObstacle("laser", start, tail, ground_laser.y1, ground_laser.y2),)
        centers += tuple(start + offset for offset in ground_laser.lamp_offsets_px)
        laser_exit_x = tail + ground_laser.tail_clearance_px

    noise_seeds = random.Random(seed + 1_000_000)
    frame_rng = random.Random(0)
    timing_rng = random.Random(seed + 3_000_000)
    hook_trace = trace if isinstance(trace, _HookTrace) else None
    make_world = (
        SimWorld if hook_trace is None and laser_exit_x is None else
        partial(_HookStudyWorld, trace=hook_trace, laser_exit_x=laser_exit_x)
    )
    world = make_world(
        cliffs=(SimCliff(_CLIFF_START_X, cliff_end),),
        obstacles=obstacles,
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
    # Only legacy studies seed the tracker and policy with world ground truth.
    cfg = BotConfig(default_vx_px_s=case.speed_px_s) if hook_trace is None else BotConfig()
    tracker = PerceptionTracker(cfg, _VISION)
    policy_rng = random.Random(seed + 2_000_000)
    policy = (
        _RoutePolicy(route, cfg, policy_rng, library=library)
        if route == "dynamic" or route in _POLICY_ROUTES else _RoutePolicy(route, cfg, policy_rng)
    )
    if hook_trace is not None:
        hook_trace.initial_rng_state = hash(policy_rng.getstate())
        # Retain the normal jitter distributions. A route that uses additional
        # draws on one frame cannot shift the inputs of later paired frames.
        policy_seeds = random.Random(seed + 2_000_000)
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
        noise_seed = noise_seeds.getrandbits(64)
        frame_rng.seed(noise_seed)
        tracked = tracker.update(world.t, world.observe())
        if hook_trace is not None:
            policy_seed = policy_seeds.getrandbits(64)
            policy_rng.seed(policy_seed)
        decision = policy.step(tracked)
        if trace is not None:
            policy.record(trace, frame, tracked, decision)
        if first_release is None and decision.reason == "grapple_release":
            first_release = frame
        if policy.reserved_this_frame:
            reserve_frames.append(frame)
        if policy.clipped_reserve_this_frame:
            clipped_reserve_frames.append(frame)
        jitter = timing_rng.uniform(-_NOISE.frame_dt_jitter_frac, _NOISE.frame_dt_jitter_frac)
        dt = (1.0 + jitter) / case.fps
        if hook_trace is not None:
            hook_trace.frame_randomness.append((noise_seed, policy_seed, dt, hash(policy_rng.getstate())))
        attempts_before = world.grapples
        world.step(dt, decision.desired_space_down)
        if world.grapples > attempts_before:
            grapple_frames.append(frame)
        if world.attached_ch is not None:
            caught_lamps[world.grapples] = world.attached_ch.cid
        landed = (
            world.world_x > cliff_end and world.on_ground if laser_exit_x is None else world.landed_past_laser
        )
        frame += 1

    if hook_trace is not None:
        caught_lamps = {
            index: attempt.lamp_id for index, attempt in enumerate(hook_trace.attempts, 1)
            if attempt.lamp_id is not None
        }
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


def _study_models(launch_speeds: Sequence[int]) -> list[dict]:
    return [
        {"name": f"fixed-{speed}", "kind": "fixed", "launch_speed_px_s": speed, "gravity_px_s2": WorldConfig.gravity_px_s2,
         "manual_launch_factor": 0.85}
        for speed in dict.fromkeys(launch_speeds)
    ] + [
        {"name": f"height-{gravity}-{apex}", "kind": "height", "gravity_px_s2": gravity,
         "apex_center_y_px": apex, "apex_feet_y_px": apex + _CENTER_TO_FEET_PX}
        for gravity, apex in _RELEASE_HEIGHTS
    ]


def _study_physics(model: dict) -> tuple[int | None, SwingReleaseCurve | None]:
    fixed_speed = model.get("launch_speed_px_s")
    curve = (
        SwingReleaseCurve(model["gravity_px_s2"], model["apex_feet_y_px"])
        if fixed_speed is None else None
    )
    return fixed_speed, curve


def compare_height_study(
    cases: Sequence[RouteCase], seeds: Sequence[int], launch_speeds: Sequence[int] = LAUNCH_SPEEDS,
) -> dict:
    cases = tuple(dict.fromkeys(cases))
    seeds = tuple(dict.fromkeys(seeds))
    models = _study_models(launch_speeds)
    groups = []
    for model in models:
        fixed_speed, curve = _study_physics(model)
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


def _planner_counts(results: list[dict], route: str) -> dict:
    pairs = [
        (row["seed"], row["routes"]["baseline"], row["routes"][route])
        for row in results
    ]
    outcomes = [result for _, _, result in pairs]
    counts = {
        "landed": sum(row["outcome"] == "landed" for row in outcomes),
        "uninjured_landed": sum(row["outcome"] == "landed" and row["damage_hits"] == 0 for row in outcomes),
        "injured": sum(row["damage_hits"] > 0 for row in outcomes),
        "damage_hits": sum(row["damage_hits"] for row in outcomes),
        "grapple_whiffs": sum(row["grapple_whiffs"] for row in outcomes),
        "other_uncaught_attempts": sum(row["other_uncaught_attempts"] for row in outcomes),
        "rescued_seeds": sorted(
            seed for seed, base, result in pairs if base["outcome"] != "landed" and result["outcome"] == "landed"
        ),
        "new_failure_seeds": sorted(
            seed for seed, base, result in pairs if base["outcome"] == "landed" and result["outcome"] != "landed"
        ),
        "new_injury_seeds": sorted(
            seed for seed, base, result in pairs if base["damage_hits"] == 0 and result["damage_hits"] > 0
        ),
        "uninjured_landing_lost_seeds": sorted(
            seed for seed, base, result in pairs
            if base["outcome"] == "landed" and base["damage_hits"] == 0
            and (result["outcome"] != "landed" or result["damage_hits"] > 0)
        ),
    }
    if route == "dynamic":
        plans = [plan for row in outcomes for plan in row["lamp_plans"]]
        counts.update({
            "applied_releases": sum(len(row["applied_release_frames"]) for row in outcomes),
            "applied_release_seeds": sorted(seed for seed, _, row in pairs if row["applied_release_frames"]),
            "proposal_reasons": dict(Counter(plan["reason"] for plan in plans if plan["action"] == "release")),
            "rejection_reasons": dict(Counter(plan["reason"] for plan in plans if plan["action"] != "release")),
        })
    return counts


def _prefix_comparison(short: _EpisodeTrace, long: _EpisodeTrace) -> dict:
    assert short.frames is not None and long.frames is not None
    first_input = first_decision = first_plan = None
    observed_changes = []
    short_plans = {plan.frame: plan for plan in short.plans}
    long_plans = {plan.frame: plan for plan in long.plans}
    short_cliff_plans = short.cliff_plans if isinstance(short, _HookTrace) else {}
    long_cliff_plans = long.cliff_plans if isinstance(long, _HookTrace) else {}
    compared = min(len(short.frames), len(long.frames))
    for frame, ((short_ts, short_action), (long_ts, long_action)) in enumerate(zip(short.frames, long.frames)):
        if first_input is None and short_ts != long_ts:
            first_input = frame
            observed_changes = [
                item.name for item in fields(short_ts.perception)
                if getattr(short_ts.perception, item.name) != getattr(long_ts.perception, item.name)
            ]
        if first_decision is None and short_action != long_action:
            first_decision = frame
        if first_plan is None and (
            short_plans.get(frame) != long_plans.get(frame)
            or short_cliff_plans.get(frame) != long_cliff_plans.get(frame)
        ):
            first_plan = frame
    shared = compared if first_input is None else first_input
    return {
        "shared_observation_frames": shared,
        "compared_frames": compared,
        "first_input_divergence_frame": first_input,
        "first_perception_differences": observed_changes,
        "first_decision_divergence_frame": first_decision,
        "first_plan_divergence_frame": first_plan,
        "same_prefix_decisions": all(frame is None or frame >= shared for frame in (first_decision, first_plan)),
    }


def _planner_group(
    case: RouteCase, model: dict, seeds: Sequence[int], library: tuple[LampSample, ...] | None,
) -> tuple[dict, dict[int, dict[str, _EpisodeTrace]]]:
    speed, curve = _study_physics(model)
    keep_prefix = case in _PREFIX_CASES
    traces_by_seed = {}
    results = []
    for seed in seeds:
        routes = {}
        traces = {}
        for route in _PLANNER_ROUTES:
            trace = _EpisodeTrace(frames=[] if keep_prefix else None)
            result = _simulate(case, speed, seed, route, curve, trace=trace, library=library)
            routes[route] = {
                name: value for name, value in asdict(result).items()
                if name not in ("reserve_frames", "clipped_reserve_frames")
            }
            routes[route]["release_frames"] = trace.release_frames
            if route == "dynamic":
                routes[route]["lamp_plans"] = [asdict(plan) for plan in trace.plans]
                routes[route]["applied_release_frames"] = [plan.frame for plan in trace.plans if plan.applied]
            if keep_prefix:
                traces[route] = trace
        if keep_prefix:
            traces_by_seed[seed] = traces
        results.append({"seed": seed, "routes": routes})
    return {
        "case": case.name,
        "model": model["name"],
        "pairs": len(results),
        "routes": {route: _planner_counts(results, route) for route in _PLANNER_ROUTES},
        "results": results,
    }, traces_by_seed


def compare_planner_study(
    cases: Sequence[RouteCase], seeds: Sequence[int], launch_speeds: Sequence[int] | None = None, *,
    library: tuple[LampSample, ...] | None = None,
) -> dict:
    cases = tuple(dict.fromkeys(cases))
    seeds = tuple(dict.fromkeys(seeds))
    if LONG_CASE in cases and LONG_PREFIX_CASE not in cases:
        cases = (*cases, LONG_PREFIX_CASE)
    default_launches = launch_speeds is None
    if launch_speeds is None:
        common = LAUNCH_SPEEDS if any(case not in _PREFIX_CASES for case in cases) else ()
        pressure = (HEIGHT_STUDY_EXTRA_LAUNCH,) if any(case in _PREFIX_CASES for case in cases) else ()
        launch_speeds = (*common, *pressure)
    models = _study_models(launch_speeds)
    groups = []
    prefixes = []
    for model in models:
        speed = model.get("launch_speed_px_s")
        traces = {}
        for case in cases:
            if default_launches and speed is not None and ((case in _PREFIX_CASES) != (speed == HEIGHT_STUDY_EXTRA_LAUNCH)):
                continue
            group, prefix_traces = _planner_group(case, model, seeds, library)
            groups.append(group)
            if prefix_traces:
                traces[case] = prefix_traces
        if LONG_CASE in traces and LONG_PREFIX_CASE in traces:
            prefixes.extend({
                "model": model["name"],
                "short_case": LONG_PREFIX_CASE.name,
                "long_case": LONG_CASE.name,
                "seed": seed,
                "routes": {
                    route: _prefix_comparison(traces[LONG_PREFIX_CASE][seed][route], traces[LONG_CASE][seed][route])
                    for route in _PLANNER_ROUTES
                },
            } for seed in seeds)
    return {
        "schema_version": 1,
        "experiment": "planner-study",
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
        "lamp_library_samples": None if library is None else len(library),
        "groups": groups,
        "prefix_comparisons": prefixes,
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


def show_planner_study(
    case_name: str | None, seeds: Sequence[int] | None, launch: int | None, as_json: bool, *,
    library: tuple[LampSample, ...] | None = None,
) -> int:
    cases = (*CASES, LONG_CASE)
    if case_name is not None:
        cases = tuple(case for case in cases if case.name == case_name)
    report = compare_planner_study(
        cases, DEFAULT_SEEDS if seeds is None else seeds, None if launch is None else (launch,), library=library,
    )
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print("真实吊灯策略配对（落地／无伤落地，受伤局／受伤次数，空钩／其他未接灯）")
    for model in report["models"]:
        name = model["name"]
        print(name)
        model_groups = [group for group in report["groups"] if group["model"] == name]
        common_groups = [group for group in model_groups if group["case"] not in ("long-3", "long-5")]
        sections = [(group["case"], [group]) for group in model_groups if group not in common_groups]
        if common_groups:
            label = common_groups[0]["case"] if len(common_groups) == 1 else "常见场景"
            sections.insert(0, (label, common_groups))
        for label, groups in sections:
            print(f'  {label}（{sum(group["pairs"] for group in groups)} 组）')
            for route in _PLANNER_ROUTES:
                rows = [group["routes"][route] for group in groups]
                landed, clean, injured, damage, whiffs, other = (
                    sum(row[key] for row in rows) for key in
                    ("landed", "uninjured_landed", "injured", "damage_hits", "grapple_whiffs", "other_uncaught_attempts")
                )
                rescued, lost, new_injury, clean_lost = (
                    sum(len(row[key]) for row in rows) for key in
                    ("rescued_seeds", "new_failure_seeds", "new_injury_seeds", "uninjured_landing_lost_seeds")
                )
                print(
                    f"    {route:14} {landed}/{clean}  受伤 {injured}/{damage}  空钩 {whiffs}/{other}  "
                    f"救回 {rescued}  丢失 {lost}  新增受伤 {new_injury}  无伤落地变差 {clean_lost}"
                )
                if route == "dynamic":
                    proposals: Counter[str] = Counter()
                    rejections: Counter[str] = Counter()
                    for row in rows:
                        proposals.update(row["proposal_reasons"])
                        rejections.update(row["rejection_reasons"])
                    applied = sum(row["applied_releases"] for row in rows)
                    print(f"      实际早松 {applied}  建议 {proposals.most_common(3)}  拒判 {rejections.most_common(3)}")
        prefixes = [row for row in report["prefix_comparisons"] if row["model"] == name]
        if prefixes:
            checks = [route for row in prefixes for route in row["routes"].values()]
            matched = sum(check["same_prefix_decisions"] for check in checks)
            print(f"  观察分化前动作及建议一致 {matched}/{len(checks)} 组")
    return 0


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
