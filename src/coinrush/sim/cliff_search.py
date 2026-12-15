"""Offline paired search of observable cliff timing in the existing bot policy."""

from __future__ import annotations

import itertools
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Sequence

from coinrush.bot.config import BotConfig
from coinrush.bot.lamp_layout import LampSample, load_library
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.sim.physics import NoiseProfile, SimChandelier, SimCliff, SimObstacle, SimWorld, WorldConfig
from coinrush.vision.config import VisionConfig

CLIFF_START_X = 700
LAMP_HALF_WIDTH = 73
ASSUMED_LAG_MS = 24
ASSUMED_DETACH_DIST_PX = 105
MAX_CASE_FILE_BYTES = 8 * 1024 * 1024
MAX_SELECTED_CASES = 48
MAX_SEEDS_PER_SPLIT = 8
MAX_SEARCH_TRIALS = 5_000
MAX_EPISODE_S = 12.0
DEFAULT_TRAIN_SEEDS = (1200, 1201)
DEFAULT_VAL_SEEDS = (3401, 3402)
_VISION = VisionConfig()
_NOISE = NoiseProfile(enabled=True)
_FALLS = {"fell_in_cliff", "fell_in_cliff_after_grapple"}


@dataclass(frozen=True)
class CliffCase:
    name: str
    first_lead_px: int
    offsets_px: tuple[int, ...]
    fps: int
    speed_px_s: int
    landing_gap_px: int
    observed_count: int = 0
    bank_observed: bool = False
    run_id: str = "synthetic"
    clip: str = "synthetic"
    source: str = "synthetic"
    lag_ms: int = ASSUMED_LAG_MS
    detach_dist_px: int = ASSUMED_DETACH_DIST_PX
    swing_launch_px_s: int = 520
    obstacles: tuple[SimObstacle, ...] = ()

    @property
    def bank_x(self) -> int:
        return CLIFF_START_X + self.first_lead_px + self.offsets_px[-1] + self.landing_gap_px

    @property
    def world_key(self) -> tuple:
        return (*self.approach_key, self.offsets_px, self.landing_gap_px, self.obstacles)

    @property
    def approach_key(self) -> tuple[int, ...]:
        return (
            self.first_lead_px, self.fps, self.speed_px_s, self.lag_ms, self.detach_dist_px, self.swing_launch_px_s,
        )

    @property
    def source_key(self) -> tuple[str, str]:
        return self.source, self.run_id if self.source == "reconstructed" else self.name


_FASTER = CliffCase("shared-6", 89, (0, 443, 886, 1329, 1772, 2215), 38, 823, 220, lag_ms=27)
_SLOWER = CliffCase("slower-4", 94, (0, 438, 876, 1314), 33, 780, 220, lag_ms=29, detach_dist_px=97)
DEFAULT_CASES = (
    *(replace(_FASTER, name=f"shared-{n}", offsets_px=_FASTER.offsets_px[:n]) for n in range(3, 7)),
    replace(_FASTER, name="shared-4-long-bank", offsets_px=_FASTER.offsets_px[:4], landing_gap_px=340),
    replace(_FASTER, name="shared-5-wide-last", offsets_px=(*_FASTER.offsets_px[:4], 1839)),
    _SLOWER,
    replace(_SLOWER, name="slower-5", offsets_px=(*_SLOWER.offsets_px, 1752), landing_gap_px=245),
    *(
        replace(_FASTER, name=f"high-launch-{n}", offsets_px=_FASTER.offsets_px[:n], swing_launch_px_s=810)
        for n in range(3, 7)
    ),
)

# Each axis changes a public BotConfig timing knob. All candidates still let
# BotPolicy accept or reject the observed aim and own the SPACE state machine.
_JUMP = {
    "early": dict(grapple_approach_lead_s=0.22, cliff_jump_min_px=90, cliff_jump_max_px=120),
    "default": {},
    "late": dict(grapple_approach_lead_s=0.09, cliff_jump_min_px=30, cliff_jump_max_px=55),
}
_HOOK = {
    "early": dict(grapple_after_jump_min_s=0.045, grapple_release_cooldown_s=0.025),
    "default": {},
    "late": dict(grapple_after_jump_min_s=0.155, grapple_release_cooldown_s=0.105),
}
_RELEASE = {
    "early": dict(grapple_min_hold_s=0.16, grapple_max_hold_s=0.32, grapple_travel_px=210),
    "default": {},
    "late": dict(grapple_min_hold_s=0.31, grapple_max_hold_s=0.85, grapple_travel_px=430),
}


@dataclass(frozen=True)
class Timing:
    jump: str
    hook: str
    release: str

    @property
    def name(self) -> str:
        if (self.jump, self.hook, self.release) == ("default", "default", "default"):
            return "baseline"
        return f"jump-{self.jump}_hook-{self.hook}_release-{self.release}"

    @property
    def overrides(self) -> dict[str, float]:
        return _JUMP[self.jump] | _HOOK[self.hook] | _RELEASE[self.release]

    @property
    def changed_axes(self) -> int:
        return sum(setting != "default" for setting in (self.jump, self.hook, self.release))


_TIMINGS = tuple(Timing(*axes) for axes in itertools.product(_JUMP, _HOOK, _RELEASE))
_BASELINE = Timing("default", "default", "default")
_LIBRARY_REFERENCE = "library-reference"


def _tag(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str) or not 1 <= len(value) <= 120 or value.strip() != value
        or re.search(r"[a-zA-Z]:[\\/]|^[\\/]|//|\\\\|[\x00-\x1f\x7f]", value) or value in (".", "..")
    ):
        raise ValueError(f"{field_name} 必须是简短标识，不能含路径")
    return value


def _positive(value: object, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} 必须是正整数")
    return value


def _parse_case(row: dict) -> CliffCase:
    name = _tag(row["name"], "name")
    raw_offsets = row["offsets_px"]
    if (
        not isinstance(raw_offsets, list) or not 2 <= len(raw_offsets) <= 8
        or any(type(offset) is not int for offset in raw_offsets)
        or raw_offsets[0] != 0 or any(a >= b for a, b in itertools.pairwise(raw_offsets))
    ):
        raise ValueError("offsets_px 必须从 0 开始严格递增，包含 2 至 8 盏灯")
    observed = _positive(row["observed_count"], "observed_count")
    if observed > len(raw_offsets):
        raise ValueError("observed_count 超出灯数")
    if type(row["bank_observed"]) is not bool:
        raise ValueError("bank_observed 必须是布尔值")
    return CliffCase(
        name=name,
        first_lead_px=_positive(row["first_lead_px"], "first_lead_px"),
        offsets_px=tuple(raw_offsets),
        fps=_positive(row["fps"], "fps"),
        speed_px_s=_positive(row["speed_px_s"], "speed_px_s"),
        landing_gap_px=_positive(row["landing_gap_px"], "landing_gap_px"),
        observed_count=observed,
        bank_observed=row["bank_observed"],
        run_id=_tag(row["run_id"], "run_id"),
        clip=_tag(row["clip"], "clip"),
        source="reconstructed",
    )


def load_cases(path: Path) -> tuple[CliffCase, ...]:
    """Read the reconstruction handoff without using it as policy input."""
    with path.open("rb") as handle:
        raw = handle.read(MAX_CASE_FILE_BYTES + 1)
    if len(raw) > MAX_CASE_FILE_BYTES:
        raise ValueError(f"重建 JSON 超出 {MAX_CASE_FILE_BYTES // (1024 * 1024)} MiB")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("无法解析重建 JSON") from exc
    if (
        not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1
        or data.get("experiment") != "cliff-rebuild" or not isinstance(data.get("cases"), list)
    ):
        raise ValueError("重建 JSON 需要 schema_version=1、experiment=cliff-rebuild 和 cases 数组")
    cases = []
    names = set()
    for index, row in enumerate(data["cases"], 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("场景必须是对象")
            case = _parse_case(row)
            if case.name in names:
                raise ValueError(f"场景名称重复（{case.name}）")
        except (KeyError, ValueError) as exc:
            raise ValueError(f"cases 第 {index} 项无效（{exc}）") from exc
        cases.append(case)
        names.add(case.name)
    return tuple(cases)


@dataclass(frozen=True)
class Tick:
    frame: int
    t_s: float
    x_px: float


@dataclass
class Hook:
    pressed: Tick
    resolution: str = "pending"
    resolved: Tick | None = None
    lamp_id: int | None = None


@dataclass(frozen=True)
class Release:
    tick: Tick
    kind: str
    lamp_id: int | None


@dataclass(frozen=True)
class SpaceEdge:
    tick: Tick
    down: bool
    reason: str
    observed_cliff_dist_px: float | None
    visible_lamp_distances_px: tuple[float, ...]


@dataclass(frozen=True)
class Episode:
    outcome: str
    progress_from_bank_px: float
    damage_hits: int
    grapple_whiffs: int
    jumps: tuple[Tick, ...]
    attempts: tuple[Hook, ...]
    releases: tuple[Release, ...]
    space_edges: tuple[SpaceEdge, ...]

    @property
    def landed(self) -> bool:
        return self.outcome == "landed"

    @property
    def uninjured(self) -> bool:
        return self.landed and self.damage_hits == 0

    @property
    def grapple_hits(self) -> int:
        return sum(hook.resolution == "caught" for hook in self.attempts)

    @property
    def other_uncaught(self) -> int:
        return sum(hook.resolution not in ("caught", "whiff") for hook in self.attempts)

    @property
    def bank_shortfall_px(self) -> float:
        return max(0.0, -self.progress_from_bank_px)

    def report(self) -> dict:
        lamps = [hook.lamp_id for hook in self.attempts if hook.lamp_id is not None]
        result = asdict(self)
        result.update(
            landed=self.landed,
            uninjured_landed=self.uninjured,
            bank_shortfall_px=self.bank_shortfall_px,
            grapple_attempts=len(self.attempts),
            grapple_hits=self.grapple_hits,
            caught_lamps=lamps,
            other_uncaught_attempts=self.other_uncaught,
        )
        return result


class _SearchWorld(SimWorld):
    """Record input and physics outcomes at the same boundary as the engine."""

    def __init__(self, case: CliffCase, frame_rng: random.Random) -> None:
        self.bank_x = case.bank_x
        first_x = CLIFF_START_X + case.first_lead_px
        super().__init__(
            cliffs=(SimCliff(CLIFF_START_X, self.bank_x),),
            obstacles=case.obstacles,
            chandeliers=tuple(
                SimChandelier(index, first_x + offset - LAMP_HALF_WIDTH, first_x + offset + LAMP_HALF_WIDTH)
                for index, offset in enumerate(case.offsets_px, 1)
            ),
            world_cfg=WorldConfig(
                sim_fps=case.fps, start_vx_px_s=case.speed_px_s, max_vx_px_s=case.speed_px_s,
                grapple_lag_s=case.lag_ms / 1000, swing_detach_rel_x=-case.detach_dist_px,
                swing_launch_vy_px_s=-case.swing_launch_px_s, max_episode_s=_episode_duration(case),
            ),
            vision_cfg=_VISION,
            noise_cfg=_NOISE,
            noise_rng=frame_rng,
        )
        self.frame = 0
        self.jump_events: list[Tick] = []
        self.hooks: list[Hook] = []
        self.releases: list[Release] = []

    def tick(self) -> Tick:
        return Tick(self.frame, round(self.t, 6), round(self.world_x, 3))

    def _step_sub(self, sub_dt: float, desired_space_down: bool, rising_edge: bool) -> None:
        before = self.tick() if rising_edge or self.grapple_phase == "ATTACHED" and not desired_space_down else None
        jumps, grapples, whiffs = self.jumps, self.grapples, self.grapple_whiffs
        was_attached = self.attached_ch
        was_extending = self.grapple_phase == "EXTENDING"
        super()._step_sub(sub_dt, desired_space_down, rising_edge)
        if rising_edge:
            assert before is not None
            if self.jumps != jumps:
                self.jump_events.append(before)
            if self.grapples != grapples:
                self.hooks.append(Hook(before))
        if self.hooks and self.hooks[-1].resolution == "pending":
            hook = self.hooks[-1]
            if self.attached_ch is not None:
                hook.resolution, hook.lamp_id, hook.resolved = "caught", self.attached_ch.cid, self.tick()
            elif self.grapple_whiffs != whiffs:
                hook.resolution, hook.resolved = "whiff", self.tick()
            elif was_extending and self.grapple_phase != "EXTENDING":
                hook.resolution = "input_cancelled" if not desired_space_down else "landed_before_catch"
                hook.resolved = self.tick()
        if was_attached is not None and self.attached_ch is None:
            kind = "input" if not desired_space_down else "landing" if self.on_ground else "automatic"
            self.releases.append(Release(before if before is not None else self.tick(), kind, was_attached.cid))
        if (
            self.on_ground and self.world_x >= self.bank_x
            and self.death_cause in (None, "time_limit")
        ):
            self.done, self.death_cause = True, "landed"

    def result(self, edges: list[SpaceEdge]) -> Episode:
        if self.hooks and self.hooks[-1].resolution == "pending":
            self.hooks[-1].resolution = "episode_end"
            self.hooks[-1].resolved = self.tick()
        return Episode(
            self.death_cause or "unknown", round(self.world_x - self.bank_x, 3),
            self.damage_hits, self.grapple_whiffs, tuple(self.jump_events), tuple(self.hooks),
            tuple(self.releases), tuple(edges),
        )


def _episode_duration(case: CliffCase) -> float:
    # The reference player still needs time to descend after reaching the bank.
    # The cap is checked before a batch, so supported cases do not silently time out on approach.
    return case.bank_x / case.speed_px_s + 1.25


Frame = tuple[TrackedState, bool]


def simulate(
    case: CliffCase, seed: int, timing: Timing = _BASELINE, *,
    frames: list[Frame] | None = None, library: tuple[LampSample, ...] | None = None,
) -> Episode:
    """Drive the sim from tracked frames; ground truth is used only by the world and trace."""
    noise_seeds = random.Random(seed + 1_000_000)
    policy_seeds = random.Random(seed + 2_000_000)
    timing_rng = random.Random(seed + 3_000_000)
    frame_rng, policy_rng = random.Random(0), random.Random(0)
    world = _SearchWorld(case, frame_rng)
    cfg = replace(BotConfig(), **timing.overrides)
    tracker = PerceptionTracker(cfg, _VISION)
    policy = BotPolicy(cfg, ref_player_x=_VISION.ref_player_x, rng=policy_rng)
    if library is not None:
        policy.enable_lamp_planning(_VISION, library, active=True)
    edges: list[SpaceEdge] = []
    while not world.done:
        # Frame-indexed draws keep a changed pose or policy branch from shifting
        # the randomness shared by all subsequent paired frames.
        frame_rng.seed(noise_seeds.getrandbits(64))
        policy_rng.seed(policy_seeds.getrandbits(64))
        tracked = tracker.update(world.t, world.observe())
        decision = policy.step(tracked)
        pressed = decision.desired_space_down
        if frames is not None:
            frames.append((tracked, pressed))
        dt = (1.0 + timing_rng.uniform(-_NOISE.frame_dt_jitter_frac, _NOISE.frame_dt_jitter_frac)) / case.fps
        if pressed != world.prev_space_down:
            edges.append(SpaceEdge(
                world.tick(), pressed, decision.reason, tracked.perception.next_cliff_dist_px,
                tuple(lamp.dist_px for lamp in tracked.valid_chandeliers),
            ))
        world.step(dt, pressed)
        world.frame += 1
    return world.result(edges)



def _select_cases(
    cases: Sequence[CliffCase], names: Sequence[str] | None, lamp_counts: Sequence[int] | None,
) -> tuple[CliffCase, ...]:
    requested_names = set(names or ())
    unknown_names = requested_names - {case.name for case in cases}
    if unknown_names:
        raise ValueError(f"找不到指定场景（{', '.join(sorted(unknown_names))}）")
    requested_counts = set(lamp_counts or ())
    selected = tuple(
        case for case in cases if (not requested_names or case.name in requested_names)
        and (not requested_counts or len(case.offsets_px) in requested_counts)
    )
    excluded_requested = requested_names - {case.name for case in selected}
    if excluded_requested:
        raise ValueError(f"--lamp-count 排除了指定场景（{', '.join(sorted(excluded_requested))}）")
    if not selected:
        raise ValueError("没有符合筛选条件的场景")
    if len(selected) > MAX_SELECTED_CASES:
        raise ValueError(f"选中 {len(selected)} 个场景，上限为 {MAX_SELECTED_CASES}，请使用 --case 或 --lamp-count")
    return selected


def _validate_batch(cases: Sequence[CliffCase], train: Sequence[int], validation: Sequence[int]) -> None:
    for label, seeds in (("训练", train), ("验证", validation)):
        if not 1 <= len(seeds) <= MAX_SEEDS_PER_SPLIT or len(seeds) != len(set(seeds)):
            raise ValueError(f"{label}种子需互不重复，每组 1 至 {MAX_SEEDS_PER_SPLIT} 个")
    if set(train) & set(validation):
        raise ValueError("训练种子和验证种子不能重叠")
    if len({case.name for case in cases}) != len(cases):
        raise ValueError("场景名称必须唯一")
    for case in cases:
        if (
            case.fps > 240 or case.speed_px_s > 10_000 or case.bank_x > 120_000
            or _episode_duration(case) > MAX_EPISODE_S
        ):
            raise ValueError(f"{case.name} 超出单场仿真范围（最高 240 FPS、10000 px/s、12 秒）")
    trial_count = len(cases) * len(train) * len(_TIMINGS)
    if trial_count > MAX_SEARCH_TRIALS:
        raise ValueError(f"预计 {trial_count} 次训练仿真，上限为 {MAX_SEARCH_TRIALS}，请筛选场景或减少训练种子")


def _seed_rows(cases: Sequence[CliffCase], seeds: Sequence[int]) -> list[tuple[CliffCase, int]]:
    return list(itertools.product(cases, seeds))


def _paired_summary(pairs: Sequence[tuple[Episode, Episode]]) -> dict:
    return {
        "paired_trials": len(pairs),
        "baseline_landed": sum(base.landed for base, _ in pairs),
        "candidate_landed": sum(result.landed for _, result in pairs),
        "baseline_uninjured_landed": sum(base.uninjured for base, _ in pairs),
        "candidate_uninjured_landed": sum(result.uninjured for _, result in pairs),
        "rescued": sum(not base.landed and result.landed for base, result in pairs),
        "unsaved": sum(not base.landed and not result.landed for base, result in pairs),
        "new_failures": sum(base.landed and not result.landed for base, result in pairs),
        "new_cliff_falls": sum(base.outcome not in _FALLS and result.outcome in _FALLS for base, result in pairs),
        "more_damage": sum(result.damage_hits > base.damage_hits for base, result in pairs),
        "baseline_damage_hits": sum(base.damage_hits for base, _ in pairs),
        "candidate_damage_hits": sum(result.damage_hits for _, result in pairs),
        "baseline_whiffs": sum(base.grapple_whiffs for base, _ in pairs),
        "candidate_whiffs": sum(result.grapple_whiffs for _, result in pairs),
        "baseline_grapple_hits": sum(base.grapple_hits for base, _ in pairs),
        "candidate_grapple_hits": sum(result.grapple_hits for _, result in pairs),
        "baseline_grapple_attempts": sum(len(base.attempts) for base, _ in pairs),
        "candidate_grapple_attempts": sum(len(result.attempts) for _, result in pairs),
    }


def _difference(base: Episode, candidate: Episode) -> dict[str, bool | float]:
    return {
        "rescued": not base.landed and candidate.landed,
        "unsaved": not base.landed and not candidate.landed,
        "new_failure": base.landed and not candidate.landed,
        "new_cliff_fall": base.outcome not in _FALLS and candidate.outcome in _FALLS,
        "more_damage": candidate.damage_hits > base.damage_hits,
        "bank_progress_delta_px": round(candidate.progress_from_bank_px - base.progress_from_bank_px, 3),
    }


def _rank_result(result: Episode) -> tuple[int, ...]:
    return (
        int(result.uninjured), int(result.landed), -result.damage_hits, -int(result.outcome in _FALLS),
        -result.grapple_whiffs, -result.other_uncaught, -len(result.attempts), -len(result.space_edges),
        -round(result.bank_shortfall_px * 1000),
    )


def _prefixes(cases: Sequence[CliffCase]) -> list[tuple[tuple[int, ...], tuple[CliffCase, ...]]]:
    groups = defaultdict(list)
    for case in cases:
        for end in range(1, len(case.offsets_px) + 1):
            groups[case.approach_key, case.offsets_px[:end]].append(case)
    # Keep the longest shared prefix for identical membership. Nested groups
    # with different membership also get a result.
    longest: dict[tuple[CliffCase, ...], tuple[int, ...]] = {}
    for (_, offsets), members in groups.items():
        if len({case.world_key for case in members}) < 2:
            continue
        key = tuple(members)
        if len(offsets) > len(longest.get(key, ())):
            longest[key] = offsets
    return [(offsets, members) for members, offsets in longest.items()]


def _prefix_comparison(left: Sequence[Frame], right: Sequence[Frame]) -> dict:
    equal_inputs = 0
    first_action_mismatch = None
    for index, ((left_input, left_action), (right_input, right_action)) in enumerate(zip(left, right)):
        if left_input != right_input:
            return {
                "equal_input_frames": equal_inputs, "first_different_input_frame": index,
                "first_action_mismatch_frame": first_action_mismatch,
            }
        equal_inputs += 1
        if left_action != right_action and first_action_mismatch is None:
            first_action_mismatch = index
    return {
        "equal_input_frames": equal_inputs, "first_different_input_frame": None,
        "first_action_mismatch_frame": first_action_mismatch,
    }


class _Search:
    def __init__(
        self, train: Sequence[int], validation: Sequence[int], library: tuple[LampSample, ...] | None,
    ) -> None:
        self.train = train
        self.validation = validation
        self.library = library
        self._episodes: dict[tuple, Episode] = {}
        self._frames: dict[tuple, list[Frame]] = {}

    def episode(self, case: CliffCase, seed: int, timing: Timing, *, reference: bool = False) -> Episode:
        key = case.world_key, seed, timing, reference
        if key not in self._episodes:
            self._episodes[key] = simulate(case, seed, timing, library=self.library if reference else None)
        return self._episodes[key]

    def frames(self, case: CliffCase, seed: int, timing: Timing) -> list[Frame]:
        key = case.world_key, seed, timing
        if key not in self._frames:
            frames: list[Frame] = []
            simulate(case, seed, timing, frames=frames)
            self._frames[key] = frames
        return self._frames[key]

    def pairs(self, rows: Sequence[tuple[CliffCase, int]], timing: Timing) -> list[tuple[Episode, Episode]]:
        return [(self.episode(case, seed, _BASELINE), self.episode(case, seed, timing)) for case, seed in rows]

    def rank(self, cases: Sequence[CliffCase]) -> list[Timing]:
        # One historical run has one vote per seed. Repeated identical worlds
        # from that run get no extra weight, and variant endings share its vote.
        sources: dict[tuple[str, str], dict[tuple, CliffCase]] = defaultdict(dict)
        for case in cases:
            sources[case.source_key][case.world_key] = case

        def key(timing: Timing) -> tuple:
            case_metrics = [
                list(zip(*[_rank_result(self.episode(case, seed, timing)) for case in worlds.values()]))
                for worlds, seed in itertools.product(sources.values(), self.train)
            ]
            weighted_totals = [
                sum(Fraction(sum(values), len(values)) for values in per_source)
                for per_source in zip(*case_metrics)
            ]
            return (*weighted_totals, -timing.changed_axes)

        return sorted(_TIMINGS, key=key, reverse=True)

    def result_row(
        self, case: CliffCase, seed: int, selected: Timing, changed: Timing, *,
        include_reference: bool = False,
    ) -> dict:
        base = self.episode(case, seed, _BASELINE)
        result = self.episode(case, seed, selected)
        row = {
            "case": case.name, "seed": seed, "baseline": base.report(), "selected": result.report(),
            "delta": _difference(base, result),
        }
        if changed not in (selected, _BASELINE):
            alternative = self.episode(case, seed, changed)
            row.update(best_changed=alternative.report(), best_changed_delta=_difference(base, alternative))
        if include_reference and self.library is not None:
            reference = self.episode(case, seed, _BASELINE, reference=True)
            row.update(library_reference=reference.report(), library_reference_delta=_difference(base, reference))
        return row

    def case_report(self, case: CliffCase, selected: Timing, changed: Timing) -> dict:
        rows = _seed_rows((case,), self.train)
        upper_bound = []
        for _, seed in rows:
            base = self.episode(case, seed, _BASELINE)
            landed = [timing for timing in _TIMINGS if self.episode(case, seed, timing).landed]
            upper_bound.append({
                "seed": seed,
                "baseline_landed": base.landed,
                "landing_candidates": len(landed),
                "uninjured_landing_candidates": sum(self.episode(case, seed, timing).uninjured for timing in landed),
                "none_rescued": not base.landed and not landed,
            })
        return {
            **asdict(case),
            "train": _paired_summary(self.pairs(rows, selected)),
            "offline_train_upper_bound": upper_bound,
            "train_results": [self.result_row(case, seed, selected, changed) for seed in self.train],
            "validation": [
                self.result_row(case, seed, selected, changed, include_reference=True)
                for seed in self.validation
            ],
        }

    def group_report(self, offsets: tuple[int, ...], cases: Sequence[CliffCase]) -> dict:
        train = _seed_rows(cases, self.train)
        validation = _seed_rows(cases, self.validation)
        ranked = self.rank(cases)
        common = [timing for timing in ranked if all(self.episode(case, seed, timing).uninjured for case, seed in train)]
        selected = ranked[0]
        val_pairs = self.pairs(validation, selected)
        distinct_worlds = {case.world_key: case for case in cases}
        comparisons = [
            {
                "left_case": left.name, "right_case": right.name, "seed": seed, "candidate": timing.name,
                **_prefix_comparison(self.frames(left, seed, timing), self.frames(right, seed, timing)),
            }
            for (left, right), seed, timing in itertools.product(
                itertools.combinations(distinct_worlds.values(), 2), self.validation,
                tuple(dict.fromkeys((_BASELINE, selected))),
            )
        ]
        return {
            "shared_offsets_px": offsets,
            "cases": [case.name for case in cases],
            "distinct_layouts": len(distinct_worlds),
            "source_runs": sorted({case.run_id for case in cases if case.source == "reconstructed"}),
            "selected_on_train": selected.name,
            "train_common_uninjured_candidates": [timing.name for timing in common],
            "common_uninjured_landing_verified": bool(common) and all(result.uninjured for _, result in val_pairs),
            "train": _paired_summary(self.pairs(train, selected)),
            "validation": _paired_summary(val_pairs),
            "validation_results": [
                self.result_row(case, seed, selected, selected)
                for case, seed in validation
            ],
            "prefix_comparisons": comparisons,
        }


def compare(
    cases: Sequence[CliffCase], train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    val_seeds: Sequence[int] = DEFAULT_VAL_SEEDS, *, names: Sequence[str] | None = None,
    lamp_counts: Sequence[int] | None = None, library: tuple[LampSample, ...] | None = None,
) -> dict:
    """Select fixed timing on training seeds, then measure on disjoint seeds."""
    selected_cases = _select_cases(cases, names, lamp_counts)
    _validate_batch(selected_cases, train_seeds, val_seeds)
    input_run_ids = {case.run_id for case in cases if case.source == "reconstructed"}
    active_library = None if library is None else tuple(sample for sample in library if sample.run_id not in input_run_ids)
    search = _Search(train_seeds, val_seeds, active_library)
    ranked = search.rank(selected_cases)
    selected = ranked[0]
    best_changed = next(timing for timing in ranked if timing != _BASELINE)
    train = _seed_rows(selected_cases, train_seeds)
    validation = _seed_rows(selected_cases, val_seeds)
    groups = [search.group_report(offsets, group) for offsets, group in _prefixes(selected_cases)]
    report = {
        "schema_version": 1,
        "experiment": "cliff-search",
        "mode": "offline_simulation",
        "cliff_start_x": CLIFF_START_X,
        "lamp_width_px": 2 * LAMP_HALF_WIDTH,
        "noise": asdict(_NOISE),
        "tracker_initial_vx_px_s": BotConfig().default_vx_px_s,
        "reconstructed_physics_assumptions": {
            "lag_ms": ASSUMED_LAG_MS, "detach_dist_px": ASSUMED_DETACH_DIST_PX,
            "swing_launch_vy_px_s": WorldConfig.swing_launch_vy_px_s,
        },
        "train_seeds": list(train_seeds),
        "val_seeds": list(val_seeds),
        "input": {
            "cases": len(cases),
            "selected_cases": len(selected_cases),
            "excluded_cases": len(cases) - len(selected_cases),
            "case_filter": list(names or ()),
            "lamp_count_filter": list(lamp_counts or ()),
            "selected_reconstructed_runs": sorted(
                {case.run_id for case in selected_cases if case.source == "reconstructed"}
            ),
            "distinct_selected_worlds": len({case.world_key for case in selected_cases}),
        },
        "library": None if library is None else {
            "supplied_samples": len(library), "used_samples": len(active_library),
            "excluded_same_run_samples": len(library) - len(active_library),
            "reference": _LIBRARY_REFERENCE,
        },
        "candidate_count": len(_TIMINGS),
        "selected_on_train": selected.name,
        "best_changed_on_train": best_changed.name,
        "train_candidates": [
            {
                "name": timing.name, "timing": asdict(timing), "bot_overrides": timing.overrides,
                **_paired_summary(search.pairs(train, timing)),
            }
            for timing in ranked
        ],
        "validation": _paired_summary(search.pairs(validation, selected)),
        "best_changed_validation": _paired_summary(search.pairs(validation, best_changed)),
        "cases": [search.case_report(case, selected, best_changed) for case in selected_cases],
        "prefix_groups": groups,
        "prefix_invariants_passed": all(
            pair["first_action_mismatch_frame"] is None for group in groups for pair in group["prefix_comparisons"]
        ),
    }
    return report


def _print_report(report: dict) -> None:
    val = report["validation"]
    print(
        f'训练搜索 {report["candidate_count"]} 组时机，选中 {report["selected_on_train"]}。'
        f' 场景 {report["input"]["selected_cases"]}/{report["input"]["cases"]}。'
    )
    print(
        f'验证 {val["paired_trials"]} 对，无伤落地 {val["baseline_uninjured_landed"]} → '
        f'{val["candidate_uninjured_landed"]}，救回 {val["rescued"]}，仍未落地 {val["unsaved"]}，'
        f'新增坠崖 {val["new_cliff_falls"]}，空钩 {val["baseline_whiffs"]} → {val["candidate_whiffs"]}。'
    )
    for group in report["prefix_groups"]:
        status = "验证各布局均无伤落地" if group["common_uninjured_landing_verified"] else "未验证出共同无伤方案"
        names = ", ".join(group["cases"])
        print(f'  {names} | {group["selected_on_train"]} | {status}')
    print("使用 --json 查看逐场出钩、接灯顺序、松手和落地余量。")


def show(
    cases_json: Path | None, names: Sequence[str] | None, lamp_counts: Sequence[int] | None,
    train_seeds: Sequence[int] | None, val_seeds: Sequence[int] | None, lamp_library: Path | None,
    as_json: bool,
) -> int:
    cases = DEFAULT_CASES if cases_json is None else load_cases(cases_json)
    library = None
    if lamp_library is not None:
        library = load_library(lamp_library)
        if library is None:
            raise ValueError(f"找不到 --lamp-library 指定的文件（{lamp_library}）")
    report = compare(
        cases, DEFAULT_TRAIN_SEEDS if train_seeds is None else train_seeds,
        DEFAULT_VAL_SEEDS if val_seeds is None else val_seeds, names=names, lamp_counts=lamp_counts, library=library,
    )
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0 if report["prefix_invariants_passed"] else 1
