"""Paired evaluation of the policy's cliff timing and actual chandelier catches."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, replace
from typing import Sequence

from coinrush.bot.config import BotConfig
from coinrush.bot.lamp_layout import LampSample
from coinrush.sim import lamp_routes as lab

_FAST_30 = lab.RouteCase("fast-6-30", 80, (0, 457, 917, 1379, 1838, 2298), 30, 970, 32, 105)
_FAST_40 = replace(_FAST_30, name="fast-6-40", fps=40)
_UNKNOWN_4 = lab.RouteCase("unknown-4", 91, (0, 430, 870, 1320), 36, 785, 28, 110)
_B35 = next(case for case in lab.CASES if case.name == "b-35")
_GROUND_SINGLE = lab._GroundLaserCase(
    **{**asdict(_B35), "name": "ground-laser-single"}, ground_laser=lab._GroundLaser(420, (210,)),
)
_GROUND_LONG = replace(
    _GROUND_SINGLE, name="ground-laser-long", ground_laser=replace(
        _GROUND_SINGLE.ground_laser, width_px=1195, lamp_offsets_px=(210, 985),
    ),
)
_PREFIX_PAIRS = (
    (lab.LONG_CASE, lab.LONG_PREFIX_CASE),
    (_FAST_30, replace(_FAST_30, name="fast-3-30", offsets_px=_FAST_30.offsets_px[:3])),
    (_FAST_40, replace(_FAST_40, name="fast-3-40", offsets_px=_FAST_40.offsets_px[:3])),
    (_UNKNOWN_4, replace(_UNKNOWN_4, name="unknown-3", offsets_px=_UNKNOWN_4.offsets_px[:3])),
    (_GROUND_LONG, _GROUND_SINGLE),
)
_PRESSURE_CASES = tuple(case for pair in _PREFIX_PAIRS for case in pair)
HOOK_CASES = (*lab.CASES, *_PRESSURE_CASES)
_ROUTES = ("baseline", "release", "shadow", "active")
_DEFAULT_SEEDS = (1200, 1201, 2401)


def _first_difference(left: Sequence, right: Sequence) -> int | None:
    for frame, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return frame
    return min(len(left), len(right)) if len(left) != len(right) else None


def _shadow_check(
    baseline: lab.RouteResult, shadow: lab.RouteResult, base_trace: lab._HookTrace, shadow_trace: lab._HookTrace,
) -> dict:
    assert base_trace.frames is not None and shadow_trace.frames is not None
    action_frame = _first_difference(
        [action for _, action in base_trace.frames], [action for _, action in shadow_trace.frames],
    )
    input_frame = _first_difference([ts for ts, _ in base_trace.frames], [ts for ts, _ in shadow_trace.frames])
    rng_frame = _first_difference(base_trace.frame_randomness, shadow_trace.frame_randomness)
    same_initial_rng = base_trace.initial_rng_state == shadow_trace.initial_rng_state
    same_result = (
        baseline == shadow
        and base_trace.first_jump == shadow_trace.first_jump
        and base_trace.attempts == shadow_trace.attempts
        and base_trace.release_frames == shadow_trace.release_frames
    )
    applied_frames = sorted(
        {plan["frame"] for plan in shadow_trace.cliff_plans.values() if plan["applied"]}
        | {plan.frame for plan in shadow_trace.plans if plan.applied}
    )
    return {
        "same": (
            action_frame is None and input_frame is None and rng_frame is None
            and same_initial_rng and same_result and not applied_frames
        ),
        "compared_frames": min(len(base_trace.frames), len(shadow_trace.frames)),
        "first_input_divergence_frame": input_frame,
        "first_action_divergence_frame": action_frame,
        "first_randomness_divergence_frame": rng_frame,
        "same_initial_policy_rng": same_initial_rng,
        "same_world_result": same_result,
        "applied_plan_frames": applied_frames,
    }


def _result_row(result: lab.RouteResult, trace: lab._HookTrace) -> dict:
    attempts = len(trace.attempts)
    hits = len(result.caught_lamps)
    first_jump = trace.first_jump
    return {
        "outcome": result.outcome,
        "damage_hits": result.damage_hits,
        "grapple_attempts": attempts,
        "grapple_hits": hits,
        "grapple_hit_rate": hits / attempts if attempts else None,
        "grapple_whiffs": result.grapple_whiffs,
        "other_uncaught_attempts": result.other_uncaught_attempts,
        "first_jump": (
            {"frame": first_jump[0], "t_s": first_jump[1]} if first_jump is not None else None
        ),
        "attempts": [asdict(attempt) for attempt in trace.attempts],
        "caught_lamps": result.caught_lamps,
        "release_frames": trace.release_frames,
        "lamp_plans": [asdict(plan) for plan in trace.plans],
        "cliff_plans": list(trace.cliff_plans.values()),
    }


def _route_counts(results: list[dict], route: str) -> dict:
    pairs = [(pair["seed"], pair["routes"]["baseline"], pair["routes"][route]) for pair in results]
    rows = [row for _, _, row in pairs]
    both_landed = [(seed, base, row) for seed, base, row in pairs if base["outcome"] == row["outcome"] == "landed"]
    attempts = sum(row["grapple_attempts"] for row in rows)
    hits = sum(row["grapple_hits"] for row in rows)
    plans = [plan for row in rows for key in ("lamp_plans", "cliff_plans") for plan in row[key]]
    return {
        **lab._planner_counts(results, route),
        "grapple_attempts": attempts,
        "grapple_hits": hits,
        "grapple_hit_rate": hits / attempts if attempts else None,
        "suggestion_reasons": dict(Counter(plan["reason"] for plan in plans)),
        "intervention_reasons": dict(Counter(plan["reason"] for plan in plans if plan["applied"])),
        "uninjured_landing_gained_seeds": sorted(
            seed for seed, base, row in pairs if row["outcome"] == "landed" and row["damage_hits"] == 0
            and (base["outcome"] != "landed" or base["damage_hits"] > 0)
        ),
        "both_landed": len(both_landed),
        "both_landed_more_damage_seeds": sorted(
            seed for seed, base, row in both_landed if row["damage_hits"] > base["damage_hits"]
        ),
        "both_landed_less_damage_seeds": sorted(
            seed for seed, base, row in both_landed if row["damage_hits"] < base["damage_hits"]
        ),
        "rescued_injured_seeds": sorted(
            seed for seed, base, row in pairs
            if base["outcome"] != "landed" and row["outcome"] == "landed" and row["damage_hits"] > 0
        ),
    }


def _compare_group(
    case: lab.RouteCase, model: dict, seeds: Sequence[int], library: tuple[LampSample, ...] | None,
) -> tuple[dict, dict[int, dict[str, lab._HookTrace]]]:
    speed, curve = lab._study_physics(model)
    results = []
    prefix_traces = {}
    for seed in seeds:
        traces = {route: lab._HookTrace(frames=[]) for route in _ROUTES}
        outcomes = {
            route: lab._simulate(case, speed, seed, route, curve, trace=traces[route], library=library)
            for route in _ROUTES
        }
        results.append({
            "seed": seed,
            "shadow_check": _shadow_check(outcomes["baseline"], outcomes["shadow"], traces["baseline"], traces["shadow"]),
            "routes": {route: _result_row(outcomes[route], traces[route]) for route in _ROUTES},
        })
        if case in _PRESSURE_CASES:
            prefix_traces[seed] = traces
    return {
        "case": case.name,
        "model": model["name"],
        "pairs": len(results),
        "routes": {route: _route_counts(results, route) for route in _ROUTES},
        "results": results,
    }, prefix_traces


def compare_hook_study(
    cases: Sequence[lab.RouteCase], seeds: Sequence[int], launch_speeds: Sequence[int] | None = None, *,
    library: tuple[LampSample, ...] | None = None,
) -> dict:
    cases = tuple(dict.fromkeys(cases))
    cases += tuple(short for long, short in _PREFIX_PAIRS if long in cases and short not in cases)
    seeds = tuple(dict.fromkeys(seeds))
    default_launches = launch_speeds is None
    if launch_speeds is None:
        lab_launches = lab.LAUNCH_SPEEDS if any(case not in _PRESSURE_CASES for case in cases) else ()
        pressure_launches = (lab.HEIGHT_STUDY_EXTRA_LAUNCH,) if any(case in _PRESSURE_CASES for case in cases) else ()
        launch_speeds = (*lab_launches, *pressure_launches)
    models = lab._study_models(launch_speeds)
    groups = []
    prefixes = []
    for model in models:
        traces = {}
        for case in cases:
            if default_launches and model["kind"] == "fixed":
                pressure_launch = model["launch_speed_px_s"] == lab.HEIGHT_STUDY_EXTRA_LAUNCH
                if (case in _PRESSURE_CASES) != pressure_launch:
                    continue
            group, prefix_traces = _compare_group(case, model, seeds, library)
            groups.append(group)
            if prefix_traces:
                traces[case] = prefix_traces
        for long, short in _PREFIX_PAIRS:
            if long not in traces or short not in traces:
                continue
            prefixes.extend({
                "model": model["name"],
                "short_case": short.name,
                "long_case": long.name,
                "seed": seed,
                "routes": {
                    route: lab._prefix_comparison(traces[short][seed][route], traces[long][seed][route])
                    for route in _ROUTES
                },
            } for seed in seeds)
    return {
        "schema_version": 1,
        "experiment": "hook-study",
        "cliff_start_x": lab._CLIFF_START_X,
        "lamp_width_px": 2 * lab._LAMP_HALF_WIDTH,
        "landing_gap_px": lab._LANDING_GAP,
        "max_episode_s": lab._MAX_EPISODE_S,
        "noise": asdict(lab._NOISE),
        "tracker_initial_vx_px_s": BotConfig().default_vx_px_s,
        "models": models,
        "cases": [asdict(case) for case in cases],
        "seeds": seeds,
        "lamp_library_samples": None if library is None else len(library),
        "invariants_passed": (
            all(pair["shadow_check"]["same"] for group in groups for pair in group["results"])
            and all(row["same_prefix_decisions"] for pair in prefixes for row in pair["routes"].values())
        ),
        "groups": groups,
        "prefix_comparisons": prefixes,
    }


def _print_report(report: dict) -> None:
    print("出钩配对（命中／出钩，空钩／其余未接，落地／无伤落地）")
    for group in report["groups"]:
        print(f'{group["model"]}  {group["case"]}（{group["pairs"]} 对）')
        for route, row in group["routes"].items():
            interventions = f'  干预 {row["intervention_reasons"]}' if row["intervention_reasons"] else ""
            print(
                f'  {route:8} {row["grapple_hits"]}/{row["grapple_attempts"]}  '
                f'{row["grapple_whiffs"]}/{row["other_uncaught_attempts"]}  '
                f'{row["landed"]}/{row["uninjured_landed"]}  '
                f'救回 {row["rescued_seeds"]}  新增失败 {row["new_failure_seeds"]}  '
                f'新增受伤 {row["new_injury_seeds"]}  带伤救回 {row["rescued_injured_seeds"]}  '
                f'双方落地 {row["both_landed"]}  受击增加／减少 '
                f'{len(row["both_landed_more_damage_seeds"])}/{len(row["both_landed_less_damage_seeds"])}'
                f'{interventions}'
            )
    shadow = [pair["shadow_check"]["same"] for group in report["groups"] for pair in group["results"]]
    prefix = [row["same_prefix_decisions"] for pair in report["prefix_comparisons"] for row in pair["routes"].values()]
    print(f"观察组与基线逐帧一致 {sum(shadow)}/{len(shadow)}，同前缀动作及建议一致 {sum(prefix)}/{len(prefix)}")
    print("使用 --json 查看可复现的逐种子时机、接灯顺序与建议。")


def show_hook_study(
    case_name: str | None, seeds: Sequence[int] | None, launch: int | None, as_json: bool, *,
    library: tuple[LampSample, ...] | None = None,
) -> int:
    cases = HOOK_CASES if case_name is None else tuple(case for case in HOOK_CASES if case.name == case_name)
    report = compare_hook_study(
        cases, _DEFAULT_SEEDS if seeds is None else seeds, None if launch is None else (launch,), library=library,
    )
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0 if report["invariants_passed"] else 1
