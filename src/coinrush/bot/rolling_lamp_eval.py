"""Read-only comparison of rolling lamp policies on the same retained frames."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

from coinrush.bot.config import BotConfig, LampPlanningMode
from coinrush.bot.fault_eval import _read_bgr_image
from coinrush.bot.lamp_layout import LampSample, load_library
from coinrush.bot.policy import BotPolicy
from coinrush.bot.rolling_lamps import HistoricalHooks, configure_lamp_policy, load_rolling_history
from coinrush.bot.success_routes import _group, _valid_stamp
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.sim.cliff_rebuild import _read_clip, _timelines
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector


class _ReplayPolicy:
    def __init__(
        self, bot: BotConfig, vision: VisionConfig, layouts: tuple[LampSample, ...] | None, mode: LampPlanningMode,
        history: HistoricalHooks | None = None,
    ) -> None:
        self.policy = BotPolicy(bot, vision.ref_player_x, rng=random.Random(0))
        configure_lamp_policy(self.policy, vision, layouts, mode=mode, strategy="rolling", history=history)
        self.history = history
        self.space_down = False
        self.confirmed_hook = False

    def step(self, ts: TrackedState) -> tuple[bool, bool]:
        if self.history is not None:
            self.history.observe(ts)
        decision = self.policy.step(ts)
        pressed = decision.desired_space_down and not self.space_down
        released = self.space_down and not decision.desired_space_down
        self.space_down = decision.desired_space_down
        if self.history is not None:
            plan = self.policy.last_cliff_action_plan
            self.confirmed_hook = bool(plan is not None and self.history.confirmed(plan.actions[-1]))
            self.history.note_dispatch(ts.t, decision, space_pressed=pressed, space_released=released)
        return pressed, released


def _p95(values: list[float]) -> float | None:
    return round(sorted(values)[(95 * len(values) + 99) // 100 - 1], 3) if values else None


def _round_cutoff(cutoff: str, run_name: str, known_start: str | None) -> str | None:
    end = _group(run_name)
    if known_start is None or not all(_valid_stamp(stamp) for stamp in (cutoff, end, known_start)):
        return None
    return cutoff if cutoff <= known_start <= end else None


def _prior_layouts(layouts: tuple[LampSample, ...] | None, cutoff: str) -> tuple[LampSample, ...]:
    return tuple(sample for sample in (layouts or ())
                 if _valid_stamp(group := _group(sample.run_id)) and group < cutoff)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--layouts", type=Path)
    parser.add_argument("--before-group", required=True, help="strict cutoff known to precede all target round starts")
    parser.add_argument("--round-start", action="append", default=[], metavar="RUN=YYYYMMDD-HHMMSS",
                        help="independently verified start second for one replayed round; repeat for other rounds")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    cutoff = args.before_group
    if not _valid_stamp(cutoff):
        parser.error("expected a valid cutoff in YYYYMMDD-HHMMSS")
    start_times = {}
    run_names = {run.name for run in args.runs}
    for value in args.round_start:
        name, separator, start = value.partition("=")
        if not separator or name not in run_names or name in start_times:
            parser.error("round starts must identify distinct replayed runs")
        start_times[name] = start
    vision = VisionConfig()
    bot = BotConfig()
    detector = VisionDetector(vision)
    cutoffs = {run.name: _round_cutoff(cutoff, run.name, start_times.get(run.name)) for run in args.runs}
    sources_available = any(cutoffs.values())
    layouts = ()
    history = None
    layout_status = index_status = "skipped"
    if sources_available:
        try:
            history = load_rolling_history(vision, args.index)
            index_status = "loaded"
        except (OSError, ValueError, OverflowError, RecursionError):
            index_status = "unavailable"
        if args.layouts is not None:
            try:
                layouts = _prior_layouts(load_library(args.layouts), cutoff)
                layout_status = "loaded" if layouts else "no_prior_samples"
            except (OSError, ValueError):
                layout_status = "unavailable"
    shadow_history = history.new_session() if history is not None else None
    summary = Counter()
    query_ms, additional_ms = [], []
    without_history = []
    for run in args.runs:
        run_cutoff = cutoffs[run.name]
        run_layouts = layouts if run_cutoff is not None else ()
        if run_cutoff is None:
            without_history.append(run.name)
        clips = {
            name: captures for name, path in (
                [("tail", run)] + [(p.name, p) for p in sorted((run / "events").glob("[0-9]*")) if p.is_dir()]
            ) if (captures := _read_clip(path, Counter()))
        }
        summary["clips"] += len(clips)
        for timeline in _timelines(clips, Counter()):
            def restart():
                if history is not None and shadow_history is not None:
                    history.start_run(run_cutoff)
                    shadow_history.start_run(run_cutoff)
                return (
                    PerceptionTracker(bot, vision),
                    _ReplayPolicy(bot, vision, run_layouts, "off"),
                    _ReplayPolicy(bot, vision, run_layouts, "shadow", shadow_history if run_cutoff else None),
                    _ReplayPolicy(bot, vision, run_layouts, "active"),
                    _ReplayPolicy(bot, vision, run_layouts, "active", history if run_cutoff else None),
                )

            tracker, off, shadow, physical, guided = restart()
            previous_t = None
            for capture, _ in timeline:
                image = _read_bgr_image(capture.path)
                if image is None or capture.trace.get("alignment_conflict"):
                    tracker, off, shadow, physical, guided = restart()
                    previous_t = None
                    continue
                t = capture.us / 1e6
                if previous_t is not None and not 0 < t - previous_t <= 0.120:
                    tracker, off, shadow, physical, guided = restart()
                previous_t = t
                ts = tracker.update(t, detector.analyze(image))
                summary["frames"] += 1
                summary["shadow_input_changes"] += off.step(ts) != shadow.step(ts)
                started = perf_counter()
                physical_edge = physical.step(ts)
                elapsed = perf_counter() - started
                before = history.queries.total() if history is not None else 0
                started = perf_counter()
                guided_edge = guided.step(ts)
                guided_elapsed = perf_counter() - started
                additional_ms.append((guided_elapsed - elapsed) * 1000)
                if history is not None and history.queries.total() > before:
                    query_ms.append(guided_elapsed * 1000)
                baseline_plan = physical.policy.last_cliff_action_plan
                guided_plan = guided.policy.last_cliff_action_plan
                baseline_action = physical.policy.last_cliff_plan
                guided_action = guided.policy.last_cliff_plan
                summary["confirmed_hook_frames"] += guided.confirmed_hook
                summary["history_plan_changes"] += (guided_plan, guided_action) != (baseline_plan, baseline_action)
                summary["history_input_changes"] += guided_edge != physical_edge
                summary["history_waits"] += bool(
                    guided_action and guided_action.reason == "historical_hook_wait" and guided_action.applied
                )
                summary["rolling_releases"] += bool(guided_plan and guided_plan.applied and guided_edge[1])
    print(json.dumps({
        "cutoff": cutoff,
        "runs": len(args.runs),
        "physical_only_runs": without_history,
        "route_index": index_status,
        "layout_index": layout_status,
        **summary,
        "queries": dict(history.queries) if history is not None else {},
        "trusted_queries": dict(history.trusted) if history is not None else {},
        "query_frame_p95_ms": _p95(query_ms),
        "guided_minus_physical_p95_ms": _p95(additional_ms),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
