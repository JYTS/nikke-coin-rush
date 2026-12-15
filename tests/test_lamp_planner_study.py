from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import ActionDecision
from coinrush.bot.tracker import TrackedState
from coinrush.cli import build_parser, main
from coinrush.sim import lamp_routes as lab
from coinrush.sim.physics import SimWorld, SwingReleaseCurve
from coinrush.vision.config import VisionConfig


@dataclass(frozen=True)
class _Plan:
    action: str
    route: str
    reason: str
    applied: bool
    target_px: float | None


@pytest.fixture
def observed_policy(monkeypatch):
    class ObservedPolicy(lab.BotPolicy):
        instances = []
        intervene = False

        def __init__(self, cfg, ref_player_x, rng):
            assert cfg == BotConfig(default_vx_px_s=cfg.default_vx_px_s)
            super().__init__(cfg, ref_player_x=ref_player_x, rng=rng)
            self.instances.append(self)
            self.enables = []
            self._observed_plan = None
            self._reported_intervention = False

        @property
        def last_lamp_plan(self):
            return self._observed_plan

        def enable_lamp_planning(self, vision, library=None, *, active=False, strategy="route"):
            assert strategy == "release"
            assert vision == VisionConfig()
            self.enables.append((library, active))

        def step(self, ts):
            assert type(ts) is TrackedState
            decision = super().step(ts)
            self._observed_plan = None
            if self.enables and decision.state == "GRAPPLING" and decision.reason != "grapple_chandelier":
                self._observed_plan = _Plan("baseline", "unknown", "test_rejection", False, None)
                if self.intervene and not self._reported_intervention:
                    self._reported_intervention = True
                    self._observed_plan = _Plan("release", "relay", "test_suggestion", True, 100.0)
                    decision = ActionDecision(False, "AIRBORNE", "grapple_release")
            return decision

    monkeypatch.setattr(lab, "BotPolicy", ObservedPolicy)
    return ObservedPolicy


def test_cli_prefix_is_a_real_three_lamp_world_and_runs_all_requested_models(observed_policy, capsys):
    args = [
        "lamp-routes", "--planner-study", "--case", "long-5", "--launch", "905", "--json",
        "--seed", "1200", "--seed", "1200",
    ]
    assert main(args) == 0
    first = capsys.readouterr().out
    assert main(args) == 0
    assert capsys.readouterr().out == first
    report = json.loads(first)
    assert report["seeds"] == [1200]
    assert report["case_seed_pairs"] == 2
    assert report["lamp_library_samples"] is None
    long, short = report["cases"]
    assert short == {**long, "name": "long-3", "offsets_px": long["offsets_px"][:3]}
    assert [model["name"] for model in report["models"]] == ["fixed-905", "height-3500-235", "height-4400-225"]
    assert len(report["groups"]) == 6
    for pair in report["prefix_comparisons"]:
        assert (pair["short_case"], pair["long_case"], pair["seed"]) == ("long-3", "long-5", 1200)
        for row in pair["routes"].values():
            assert row["shared_observation_frames"] > 0
            assert row["same_prefix_decisions"]
        assert any(row["first_input_divergence_frame"] is not None for row in pair["routes"].values())
    fixed_long, fixed_short = report["groups"][:2]
    assert tuple(fixed_long["routes"]) == ("baseline", "double_release", "dynamic")
    long_result = fixed_long["results"][0]["routes"]["double_release"]
    short_result = fixed_short["results"][0]["routes"]["double_release"]
    assert long_result["outcome"] == short_result["outcome"] == "landed"
    assert long_result["caught_lamps"] == [1, 2, 4, 5]
    assert max(short_result["caught_lamps"]) <= 3
    assert [inst.enables for inst in observed_policy.instances] == [[], [], [(None, True)]] * 12
    assert main([arg for arg in args if arg != "--json"]) == 0
    assert "观察分化前动作及建议一致" in capsys.readouterr().out


def test_default_matrix_keeps_pressure_runs_bounded(observed_policy):
    report = lab.compare_planner_study((*lab.CASES, lab.LONG_CASE), [1200])
    for model in report["models"]:
        cases = [group["case"] for group in report["groups"] if group["model"] == model["name"]]
        expected = [case.name for case in lab.CASES]
        if model["name"] == "fixed-905":
            expected = ["long-5", "long-3"]
        elif model["kind"] == "height":
            expected += ["long-5", "long-3"]
        assert cases == expected
    assert report["case_seed_pairs"] == 9


def test_real_planner_decisions_flow_to_simulator_and_report(monkeypatch):
    policies = []
    worlds = []

    class ObservedPolicy(lab.BotPolicy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.steps = []
            policies.append(self)

        def step(self, ts):
            decision = super().step(ts)
            self.steps.append((decision, self.last_lamp_plan))
            return decision

    class ObservedWorld(SimWorld):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.inputs = []
            worlds.append(self)

        def step(self, dt, desired_space_down):
            self.inputs.append(desired_space_down)
            return super().step(dt, desired_space_down)

    monkeypatch.setattr(lab, "BotPolicy", ObservedPolicy)
    monkeypatch.setattr(lab, "SimWorld", ObservedWorld)
    report = lab.compare_planner_study((*lab.CASES, lab.LONG_CASE), lab.DEFAULT_SEEDS)
    prefix = [check["routes"]["dynamic"] for check in report["prefix_comparisons"]]
    assert any(check["first_input_divergence_frame"] is not None for check in prefix)
    assert all(check["shared_observation_frames"] > 0 and check["same_prefix_decisions"] for check in prefix)

    simulations = iter(zip(policies, worlds, strict=True))
    intervention_cases = 0
    unchanged_cases = 0
    for group in report["groups"]:
        for pair in group["results"]:
            base_policy, base_world = next(simulations)
            next(simulations)  # The fixed double-release control.
            policy, world = next(simulations)
            dynamic = pair["routes"]["dynamic"]
            assert world.inputs == [decision.desired_space_down for decision, _ in policy.steps]
            assert dynamic["damage_hits"] == world.damage_hits
            assert dynamic["grapple_whiffs"] == world.grapple_whiffs
            actual_plans = [
                {
                    "frame": frame,
                    "action": plan.action,
                    "route": plan.route,
                    "reason": plan.reason,
                    "applied": plan.applied,
                    "target_px": plan.target_px,
                    "decision_reason": decision.reason,
                }
                for frame, (decision, plan) in enumerate(policy.steps) if plan is not None
            ]
            assert dynamic["lamp_plans"] == actual_plans
            assert dynamic["release_frames"] == [
                frame for frame, (decision, _) in enumerate(policy.steps) if decision.reason == "grapple_release"
            ]
            applied = [row["frame"] for row in actual_plans if row["applied"]]
            assert dynamic["applied_release_frames"] == applied
            for frame in applied:
                assert policy.steps[frame][1].action == "release"
                assert frame > 0 and frame in dynamic["release_frames"]
                assert world.inputs[frame - 1] and not world.inputs[frame]
            if applied:
                first = applied[0]
                assert base_world.inputs[:first] == world.inputs[:first]
                assert base_world.inputs[first]
                intervention_cases += 1
            else:
                assert base_world.inputs == world.inputs
                assert [decision for decision, _ in base_policy.steps] == [decision for decision, _ in policy.steps]
                assert base_policy._rng.getstate() == policy._rng.getstate()
                unchanged_cases += 1
    assert next(simulations, None) is None
    assert intervention_cases > 0 and unchanged_cases > 0


def test_models_are_private_and_no_applied_suggestion_preserves_full_trace(observed_policy, monkeypatch):
    worlds = []

    class ObservedWorld(SimWorld):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.frames = 0
            self.first_detachment = None
            worlds.append(self)

        def step(self, dt, desired_space_down):
            attached = self.attached_ch is not None
            result = super().step(dt, desired_space_down)
            if self.first_detachment is None and attached and self.attached_ch is None:
                self.first_detachment = self.frames
            self.frames += 1
            return result

    monkeypatch.setattr(lab, "SimWorld", ObservedWorld)
    case = next(case for case in lab.CASES if case.name == "a-39")
    base_trace = lab._EpisodeTrace(frames=[])
    fixed_trace = lab._EpisodeTrace(frames=[])
    curve_trace = lab._EpisodeTrace(frames=[])
    base = lab._simulate(case, 520, 1200, "baseline", trace=base_trace)
    fixed = lab._simulate(case, 520, 1200, "dynamic", trace=fixed_trace)
    lab._simulate(case, None, 1200, "dynamic", SwingReleaseCurve(4400, 252.5), trace=curve_trace)
    assert base == fixed
    assert base_trace.frames == fixed_trace.frames
    assert base_trace.release_frames == fixed_trace.release_frames
    assert fixed_trace.plans and not any(plan.applied for plan in fixed_trace.plans)
    assert observed_policy.instances[0]._rng.getstate() == observed_policy.instances[1]._rng.getstate()
    release = worlds[1].first_detachment
    assert release is not None and release == worlds[2].first_detachment
    assert fixed_trace.frames[:release + 1] == curve_trace.frames[:release + 1]
    assert fixed_trace.frames[release + 1][0] != curve_trace.frames[release + 1][0]


def test_prefix_check_flags_decisions_and_plans_before_visible_difference():
    short = lab._EpisodeTrace(frames=[])
    long = lab._EpisodeTrace(frames=[])
    lab._simulate(lab.LONG_PREFIX_CASE, 905, 1200, "double_release", trace=short)
    lab._simulate(lab.LONG_CASE, 905, 1200, "double_release", trace=long)
    short.frames[0] = (short.frames[0][0], ActionDecision(True, "GRAPPLING", "unexpected"))
    short.plans.append(lab._PlanEvent(1, "baseline", "unknown", "unexpected", False, None, "hold_none"))
    report = lab._prefix_comparison(short, long)
    assert report["first_input_divergence_frame"] > short.plans[0].frame
    assert report["first_decision_divergence_frame"] == 0
    assert report["first_plan_divergence_frame"] == short.plans[0].frame
    assert not report["same_prefix_decisions"]


def test_dynamic_telemetry_counts_applied_actions_and_respects_boundaries(observed_policy, monkeypatch):
    observed_policy.intervene = True
    worlds = []

    class ObservedWorld(SimWorld):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            worlds.append(self)
            self.actions = []

        def step(self, dt, desired_space_down):
            self.actions.append(desired_space_down)
            return super().step(dt, desired_space_down)

    monkeypatch.setattr(lab, "SimWorld", ObservedWorld)
    report = lab.compare_planner_study([lab.LONG_CASE], [1200], [905])
    group = report["groups"][0]
    routes = group["results"][0]["routes"]
    dynamic = routes["dynamic"]
    applied = [plan for plan in dynamic["lamp_plans"] if plan["applied"]]
    assert len(applied) == group["routes"]["dynamic"]["applied_releases"] == 1
    frame = applied[0]["frame"]
    assert dynamic["applied_release_frames"] == [frame]
    assert applied[0]["decision_reason"] == "grapple_release"
    assert frame in dynamic["release_frames"] and frame not in routes["baseline"]["release_frames"]
    assert worlds[0].actions[frame] and not worlds[2].actions[frame]
    assert group["routes"]["dynamic"]["proposal_reasons"] == {"test_suggestion": 1}
    assert group["routes"]["dynamic"]["rejection_reasons"]["test_rejection"] > 0
    for index, route in ((1, group), (4, report["groups"][1])):
        case = lab.LONG_CASE if index == 1 else lab.LONG_PREFIX_CASE
        world = worlds[index]
        end = report["cliff_start_x"] + case.first_lead_px + case.offsets_px[-1] + report["landing_gap_px"]
        assert route["results"][0]["routes"]["double_release"]["outcome"] == "landed"
        assert world.world_x > end and world.on_ground

    monkeypatch.setattr(lab, "_MAX_EPISODE_S", 3.1)
    report = lab.compare_planner_study([lab.LONG_CASE], [1200], [905])
    assert report["groups"][0]["results"][0]["routes"]["double_release"]["outcome"] == "time_limit"


def test_paired_injury_and_landing_counts():
    def row(outcome, hits=0):
        return {"outcome": outcome, "damage_hits": hits, "grapple_whiffs": 0, "other_uncaught_attempts": 0}

    results = [
        {"seed": seed, "routes": {"baseline": base, "double_release": other}}
        for seed, base, other in (
            (1, row("cliff"), row("landed", 1)),
            (2, row("landed"), row("time_limit")),
            (3, row("landed"), row("landed", 2)),
            (4, row("landed", 1), row("landed")),
        )
    ]
    counts = lab._planner_counts(results, "double_release")
    assert counts["landed"] == 3 and counts["uninjured_landed"] == 1
    assert counts["injured"] == 2 and counts["damage_hits"] == 3
    assert counts["rescued_seeds"] == [1]
    assert counts["new_failure_seeds"] == [2]
    assert counts["new_injury_seeds"] == [1, 3]
    assert counts["uninjured_landing_lost_seeds"] == [2, 3]


def test_cli_loads_explicit_library_only_for_dynamic(observed_policy, tmp_path, capsys):
    library = tmp_path / "合成样本库.json"
    library.write_text('{"schema_version":1,"samples":[]}', encoding="utf-8")
    args = ["lamp-routes", "--planner-study", "--case", "a-29", "--launch", "520", "--seed", "1200", "--json"]
    assert main([*args, "--lamp-library", str(library)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["lamp_library_samples"] == 0
    assert [inst.enables for inst in observed_policy.instances] == [[], [], [((), True)]] * 3


@pytest.mark.parametrize("flag", ["--l", "--la"])
def test_cli_preserves_launch_abbreviations(flag):
    args = build_parser().parse_args(["lamp-routes", flag, "735"])
    assert args.launch == 735
    assert args.lamp_library is None


@pytest.mark.parametrize("options", [
    ["--planner-study", "--height-study"],
    ["--lamp-library", "missing.json"],
    ["--planner-study", "--lamp-library", "missing.json"],
    ["--planner-study", "--lamp-library", "invalid.json"],
])
def test_cli_rejects_conflicting_modes_and_invalid_library(options, tmp_path):
    (tmp_path / "invalid.json").write_text("invalid", encoding="utf-8")
    options = [str(tmp_path / arg) if arg.endswith(".json") else arg for arg in options]
    with pytest.raises(SystemExit) as error:
        main(["lamp-routes", *options])
    assert error.value.code == 2
