from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import zip_longest

import pytest

from coinrush.bot.policy import ActionDecision
from coinrush.cli import main
from coinrush.sim import lamp_hook_study as study
from coinrush.sim import lamp_routes as lab
from coinrush.sim.physics import SimChandelier, SimCliff, WorldConfig


@dataclass(frozen=True)
class _CliffPlan:
    action: str
    route: str
    reason: str
    applied: bool
    target_px: float | None = 235.0
    speed_px_s: float = 970.0
    speed_trusted: bool = True
    window_start_s: float | None = 0.0
    window_end_s: float | None = 0.0


@pytest.fixture
def fake_policy(monkeypatch):
    class FakePolicy(lab.BotPolicy):
        enables = []
        draw_in_shadow = False
        intervene = False

        def __init__(self, cfg, ref_player_x, rng):
            super().__init__(cfg, ref_player_x=ref_player_x, rng=rng)
            self.selection = None
            self.fake_cliff_plan = None
            self.first_jump_seen = False

        def enable_lamp_planning(self, vision, library=None, *, active=False, strategy="route"):
            self.selection = (strategy, active)
            self.enables.append((strategy, active, library))

        @property
        def last_cliff_plan(self):
            return self.fake_cliff_plan

        def step(self, ts):
            decision = super().step(ts)
            self.fake_cliff_plan = None
            if self.selection == ("route", False) and self.draw_in_shadow:
                self._rng.random()
            if self.selection and self.selection[0] == "route" and not self.first_jump_seen:
                if decision.reason.startswith("jump_"):
                    self.first_jump_seen = True
                    applied = self.intervene and self.selection[1]
                    self.fake_cliff_plan = _CliffPlan("wait", "relay", "fixture_wait", applied)
                    if applied:
                        self._rng.random()
                        return ActionDecision(False, decision.state, "fixture_wait")
            return decision

    monkeypatch.setattr(lab, "BotPolicy", FakePolicy)
    return FakePolicy


def _air_world(trace, chandeliers=(), **config):
    return lab._HookStudyWorld(
        cliffs=(SimCliff(-1000.0, 1000.0),),
        obstacles=(),
        chandeliers=chandeliers,
        world_cfg=WorldConfig(start_vx_px_s=0, max_vx_px_s=0, gravity_px_s2=0, **config),
        trace=trace,
    )


def test_substep_catch_and_detach_counts_once_and_preserves_other_attempts():
    trace = lab._HookTrace()
    world = _air_world(trace, (SimChandelier(7, 25, 171),), swing_max_attach_s=0.008)
    world.player_y = 420.0
    world.step(0.10, True)
    assert world.attached_ch is None
    assert trace.attempts[0].resolution == "caught"
    assert trace.attempts[0].lamp_id == 7
    assert 0 < trace.attempts[0].resolved_t_s < 0.10

    world.step(0.01, True)
    assert len(trace.attempts) == 1
    world.step(0.01, False)
    world.step(0.01, True)
    world.step(0.01, False)
    world.player_y = 250.0
    world.step(0.09, True)

    assert world.grapples == 3
    assert world.jumps == 0
    assert world.grapple_whiffs == 1
    assert [attempt.frame for attempt in trace.attempts] == [0, 3, 5]
    assert [attempt.t_s for attempt in trace.attempts] == pytest.approx([0, 0.12, 0.14])
    assert [attempt.resolution for attempt in trace.attempts] == ["caught", "uncaught", "whiff"]
    assert trace.attempts[1].resolved_t_s is None


def test_two_independent_catches_of_the_same_lamp_count_twice():
    trace = lab._HookTrace()
    world = _air_world(trace, (SimChandelier(7, 25, 171),), swing_max_attach_s=0.008)
    for _ in range(2):
        world.player_y, world.player_vy = 420.0, 0.0
        world.step(0.10, True)
        world.step(0.01, False)
    assert [(shot.frame, shot.lamp_id) for shot in trace.attempts] == [(0, 7), (2, 7)]


def test_shore_and_timeout_do_not_drop_actual_shots():
    shore_trace = lab._HookTrace()
    shore = lab._HookStudyWorld(
        cliffs=(SimCliff(-1000.0, 4.0),),
        obstacles=(),
        chandeliers=(),
        world_cfg=WorldConfig(start_vx_px_s=500, max_vx_px_s=500),
        trace=shore_trace,
    )
    shore.step(0.012, True)
    assert shore.on_ground and shore.grapple_phase == "IDLE"
    assert [(shot.frame, shot.resolution) for shot in shore_trace.attempts] == [(0, "uncaught")]

    end_trace = lab._HookTrace()
    end = _air_world(end_trace, max_episode_s=0.008)
    end.step(0.02, True)
    assert end.done and end.death_cause == "time_limit"
    assert [(shot.frame, shot.resolution) for shot in end_trace.attempts] == [(0, "uncaught")]


def test_first_world_jump_is_distinct_from_claw_edges():
    trace = lab._HookTrace()
    world = lab._HookStudyWorld((), (), (), trace=trace)
    world.step(0.02, False)
    world.step(0.02, True)
    world.step(0.02, False)
    world.step(0.02, True)
    assert trace.first_jump == pytest.approx((1, 0.02))
    assert [(attempt.frame, attempt.resolution) for attempt in trace.attempts] == [(3, "uncaught")]


def test_cli_runs_all_four_modes_and_keeps_prefixes(fake_policy, tmp_path, capsys):
    fake_policy.intervene = True
    library = tmp_path / "合成样本.json"
    library.write_text('{"schema_version":1,"samples":[]}', encoding="utf-8")
    args = [
        "lamp-routes", "--hook-study", "--case", "fast-6-30", "--launch", "905",
        "--seed", "1200", "--seed", "1200", "--lamp-library", str(library), "--json",
    ]
    assert main(args) == 0
    first = capsys.readouterr().out
    report = json.loads(first)
    assert main(args) == 0
    assert capsys.readouterr().out == first
    assert report["invariants_passed"]
    assert report["tracker_initial_vx_px_s"] == 560.0
    assert report["lamp_library_samples"] == 0 and report["seeds"] == [1200]
    long, short = report["cases"]
    assert short == {**long, "name": "fast-3-30", "offsets_px": long["offsets_px"][:3]}
    assert [model["name"] for model in report["models"]] == ["fixed-905", "height-3500-235", "height-4400-225"]
    assert fake_policy.enables == [("release", True, ()), ("route", False, ()), ("route", True, ())] * 12
    for prefix in report["prefix_comparisons"]:
        assert prefix["seed"] == 1200
        assert all(row["shared_observation_frames"] > 0 for row in prefix["routes"].values())
        assert all(row["same_prefix_decisions"] for row in prefix["routes"].values())
    compared_interventions = 0
    for group in report["groups"]:
        pair, = group["results"]
        assert pair["shadow_check"]["same"]
        assert tuple(pair["routes"]) == ("baseline", "release", "shadow", "active")
        base, shadow, active = (pair["routes"][mode] for mode in ("baseline", "shadow", "active"))
        assert base == {**shadow, "cliff_plans": []}
        for mode, result in pair["routes"].items():
            counts = group["routes"][mode]
            assert counts["grapple_attempts"] == len(result["attempts"])
            caught = [shot["lamp_id"] for shot in result["attempts"] if shot["resolution"] == "caught"]
            assert counts["grapple_hits"] == len(caught)
            assert result["caught_lamps"] == caught
            assert sum(counts[key] for key in (
                "grapple_hits", "grapple_whiffs", "other_uncaught_attempts",
            )) == counts["grapple_attempts"]
            assert counts["grapple_hit_rate"] == (
                len(caught) / len(result["attempts"]) if result["attempts"] else None
            )
        if active["cliff_plans"]:
            applied, = active["cliff_plans"]
            assert applied["applied"] and applied["reason"] == "fixture_wait"
            assert applied["frame"] == base["first_jump"]["frame"]
            assert not active["first_jump"] or active["first_jump"]["frame"] > applied["frame"]
            assert group["routes"]["active"]["intervention_reasons"] == {"fixture_wait": 1}
            compared_interventions += 1
    assert compared_interventions > 0


def test_hook_study_starts_with_live_scroll_prior_and_legacy_keeps_known_speed():
    case = next(case for case in study.HOOK_CASES if case.name == "unknown-4")
    hook = lab._HookTrace(frames=[])
    legacy = lab._EpisodeTrace(frames=[])
    lab._simulate(case, 905, 1200, "baseline", trace=hook)
    lab._simulate(case, 905, 1200, "baseline", trace=legacy)

    assert hook.frames[0][0].vx_px_s == 560.0
    assert legacy.frames[0][0].vx_px_s == case.speed_px_s == 785
    assert any(ts.vx_px_s > 560.0 for ts, _ in hook.frames[1:])


def test_unknown_shore_cli_keeps_the_four_and_three_lamp_prefix(capsys):
    args = ["lamp-routes", "--hook-study", "--case", "unknown-4", "--seed", "1200", "--json"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    long, short = report["cases"]
    assert long == {
        "name": "unknown-4", "first_lead_px": 91, "offsets_px": [0, 430, 870, 1320],
        "fps": 36, "speed_px_s": 785, "lag_ms": 28, "detach_dist_px": 110, "laser": None,
    }
    assert short == {**long, "name": "unknown-3", "offsets_px": long["offsets_px"][:3]}
    assert report["invariants_passed"]
    assert len(report["prefix_comparisons"]) == 3
    checks = [row for pair in report["prefix_comparisons"] for row in pair["routes"].values()]
    assert all(check["shared_observation_frames"] > 0 and check["same_prefix_decisions"] for check in checks)
    assert any("cliffs" in check["first_perception_differences"] for check in checks)


@pytest.mark.parametrize(("width", "jump_times", "expected_outcome"), [
    (420, (0.57, 1.76), "landed"),
    # The tail clears in the first substep of the frame that would time out.
    (2920, (0.57,), "landed"),
    (3800, (0.57,), "time_limit"),
])
def test_ground_laser_continues_after_shore_and_requires_ground_past_tail(
    monkeypatch, width, jump_times, expected_outcome,
):
    case = lab._GroundLaserCase(
        "walking-test", 10, (0,), 40, 800, 24, 95,
        ground_laser=lab._GroundLaser(width, (210,)),
    )
    shore = 930
    laser_start = 1055
    clear_x = laser_start + width + 16
    worlds = []

    class JumpAndWalk(lab.BotPolicy):
        def __init__(self, cfg, ref_player_x, rng):
            self.pending = iter(jump_times)
            self.next_jump = next(self.pending, None)

        def step(self, ts):
            jump = self.next_jump is not None and ts.t >= self.next_jump
            if jump:
                self.next_jump = next(self.pending, None)
            return ActionDecision(jump, "JUMP_TAP" if jump else "IDLE", "jump_cliff" if jump else "hold_none")

    class ObservedWorld(lab._HookStudyWorld):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shore_ground_x = None
            self.first_damage_x = None
            self.airborne_past_tail = False
            worlds.append(self)

        def _step_sub(self, dt, held, rising):
            super()._step_sub(dt, held, rising)
            if self.shore_ground_x is None and self.world_x > shore and self.on_ground:
                self.shore_ground_x = self.world_x
            if self.first_damage_x is None and self.damage_hits:
                self.first_damage_x = self.world_x
            self.airborne_past_tail |= self.world_x > clear_x and not self.on_ground

    monkeypatch.setattr(lab, "BotPolicy", JumpAndWalk)
    monkeypatch.setattr(lab, "_HookStudyWorld", ObservedWorld)
    result = lab._simulate(case, 905, 1200, "baseline", trace=lab._HookTrace())
    world, = worlds
    assert world.shore_ground_x < laser_start - 16 <= world.first_damage_x
    assert result.damage_hits == world.damage_hits > 0
    assert result.outcome == expected_outcome
    if expected_outcome == "landed":
        assert world.on_ground and world.world_x > clear_x
        assert world.airborne_past_tail == (len(jump_times) == 2)
        assert world.t < lab._MAX_EPISODE_S and world.death_cause is None
    else:
        assert world.world_x < clear_x and world.death_cause == "time_limit"


def test_ground_laser_cli_keeps_the_first_lamp_and_visible_prefix(capsys):
    args = ["lamp-routes", "--hook-study", "--case", "ground-laser-long", "--seed", "1200", "--json"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    long, single = report["cases"]
    assert long["ground_laser"] == {
        "width_px": 1195, "lamp_offsets_px": [210, 985], "start_after_shore_px": 125,
        "y1": 540, "y2": 552, "tail_clearance_px": 16,
    }
    assert single == {
        **long, "name": "ground-laser-single",
        "ground_laser": {**long["ground_laser"], "width_px": 420, "lamp_offsets_px": [210]},
    }
    assert report["invariants_passed"] and len(report["prefix_comparisons"]) == 3
    checks = [row for pair in report["prefix_comparisons"] for row in pair["routes"].values()]
    assert all(check["same_prefix_decisions"] and check["shared_observation_frames"] > 0 for check in checks)
    assert any(check["first_perception_differences"] == ["obstacles"] for check in checks)


def test_random_streams_start_from_the_same_frame_even_after_an_active_intervention(fake_policy):
    fake_policy.intervene = True
    case = next(case for case in study.HOOK_CASES if case.name == "fast-6-40")
    base, active = (lab._HookTrace(frames=[]) for _ in range(2))
    lab._simulate(case, 905, 1200, "baseline", trace=base)
    lab._simulate(case, 905, 1200, "active", trace=active)
    assert any(
        (a is None or b is None or a[1] != b[1])
        for a, b in zip_longest(base.frames, active.frames)
    )
    assert all(a[:3] == b[:3] for a, b in zip(base.frame_randomness, active.frame_randomness))
    assert any(a[3] != b[3] for a, b in zip(base.frame_randomness, active.frame_randomness))


def test_shadow_random_consumption_fails_even_when_actions_and_world_result_match(fake_policy, capsys):
    fake_policy.draw_in_shadow = True
    assert main(["lamp-routes", "--hook-study", "--case", "a-29", "--seed", "1200", "--launch", "520", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["invariants_passed"]
    for group in report["groups"]:
        check = group["results"][0]["shadow_check"]
        assert check["first_randomness_divergence_frame"] == 0
        assert check["first_action_divergence_frame"] is None
        assert check["same_world_result"]


def test_prefix_check_compares_suggestion_windows_before_observations_diverge(fake_policy):
    case_long, case_short = study._PREFIX_PAIRS[0]
    long, short = (lab._HookTrace(frames=[]) for _ in range(2))
    lab._simulate(case_long, 905, 1200, "shadow", trace=long)
    lab._simulate(case_short, 905, 1200, "shadow", trace=short)
    frame = next(iter(short.cliff_plans))
    short.cliff_plans[frame]["window_end_s"] = 0.015
    check = lab._prefix_comparison(short, long)
    assert check["shared_observation_frames"] > frame
    assert check["first_plan_divergence_frame"] == frame
    assert not check["same_prefix_decisions"]


def test_legacy_planner_selects_release_on_the_new_policy_interface(fake_policy, capsys):
    args = ["lamp-routes", "--planner-study", "--case", "a-29", "--seed", "1200", "--launch", "520", "--json"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["experiment"] == "planner-study"
    assert fake_policy.enables == [("release", True, None)] * 3


def test_higher_hit_rate_keeps_its_landing_and_injury_regressions():
    def row(outcome, damage, attempts, hits):
        return {
            "outcome": outcome, "damage_hits": damage, "grapple_attempts": attempts, "grapple_hits": hits,
            "grapple_whiffs": 0, "other_uncaught_attempts": attempts - hits, "cliff_plans": [], "lamp_plans": [],
        }

    results = [
        {"seed": 1200, "routes": {"baseline": row("landed", 0, 5, 4), "active": row("time_limit", 1, 2, 2)}},
        {"seed": 2401, "routes": {"baseline": row("time_limit", 0, 3, 2), "active": row("landed", 0, 3, 3)}},
        {"seed": 2402, "routes": {"baseline": row("time_limit", 0, 1, 0), "active": row("landed", 1, 0, 0)}},
        {"seed": 2403, "routes": {"baseline": row("landed", 0, 4, 3), "active": row("landed", 1, 1, 1)}},
        {"seed": 2404, "routes": {"baseline": row("landed", 2, 6, 5), "active": row("landed", 1, 3, 3)}},
    ]
    baseline = study._route_counts(results, "baseline")
    active = study._route_counts(results, "active")
    assert active["grapple_hit_rate"] > baseline["grapple_hit_rate"]
    assert active["grapple_hits"] < baseline["grapple_hits"]
    assert active["rescued_seeds"] == [2401, 2402]
    assert active["rescued_injured_seeds"] == [2402]
    assert active["uninjured_landing_gained_seeds"] == [2401]
    assert active["new_failure_seeds"] == [1200]
    assert active["new_injury_seeds"] == [1200, 2402, 2403]
    assert active["uninjured_landing_lost_seeds"] == [1200, 2403]
    assert active["both_landed"] == 2
    assert active["both_landed_more_damage_seeds"] == [2403]
    assert active["both_landed_less_damage_seeds"] == [2404]


@pytest.mark.parametrize("args", [
    ["--hook-study", "--height-study"],
    ["--hook-study", "--planner-study"],
    ["--planner-study", "--case", "fast-6-30"],
    ["--height-study", "--case", "long-3"],
    ["--planner-study", "--case", "ground-laser-single"],
])
def test_cli_rejects_conflicting_modes_and_mode_specific_cases(args):
    with pytest.raises(SystemExit) as error:
        main(["lamp-routes", *args])
    assert error.value.code == 2
