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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--layouts", type=Path)
    parser.add_argument("--before-group", required=True, help="strict cutoff known to precede all target round starts")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    cutoff = args.before_group
    if not _valid_stamp(cutoff) or any(not _group(run.name) or _group(run.name) <= cutoff for run in args.runs):
        parser.error("supply a valid cutoff strictly earlier than all target round starts")
    vision = VisionConfig()
    bot = BotConfig()
    detector = VisionDetector(vision)
    layouts = load_library(args.layouts) if args.layouts is not None else None
    history = load_rolling_history(vision, args.index)
    shadow_history = history.new_session()
    summary = Counter()
    query_ms, additional_ms = [], []
    for run in args.runs:
        clips = {
            name: captures for name, path in (
                [("tail", run)] + [(p.name, p) for p in sorted((run / "events").glob("[0-9]*")) if p.is_dir()]
            ) if (captures := _read_clip(path, Counter()))
        }
        summary["clips"] += len(clips)
        for timeline in _timelines(clips, Counter()):
            def restart():
                history.start_run(cutoff)
                shadow_history.start_run(cutoff)
                return (
                    PerceptionTracker(bot, vision),
                    _ReplayPolicy(bot, vision, layouts, "off"),
                    _ReplayPolicy(bot, vision, layouts, "shadow", shadow_history),
                    _ReplayPolicy(bot, vision, layouts, "active"),
                    _ReplayPolicy(bot, vision, layouts, "active", history),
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
                before = history.queries.total()
                started = perf_counter()
                guided_edge = guided.step(ts)
                guided_elapsed = perf_counter() - started
                additional_ms.append((guided_elapsed - elapsed) * 1000)
                if history.queries.total() > before:
                    query_ms.append(guided_elapsed * 1000)
                baseline_plan = physical.policy.last_cliff_action_plan
                guided_plan = guided.policy.last_cliff_action_plan
                summary["confirmed_hook_frames"] += guided.confirmed_hook
                summary["history_plan_changes"] += guided_plan != baseline_plan
                summary["history_input_changes"] += guided_edge != physical_edge
                summary["rolling_releases"] += bool(guided_plan and guided_plan.applied and guided_edge[1])
    print(json.dumps({
        "cutoff": cutoff,
        "runs": len(args.runs),
        **summary,
        "queries": dict(history.queries),
        "trusted_queries": dict(history.trusted),
        "query_frame_p95_ms": _p95(query_ms),
        "guided_minus_physical_p95_ms": _p95(additional_ms),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
