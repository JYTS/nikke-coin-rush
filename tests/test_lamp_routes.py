from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import replace
from random import Random

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.tracker import TrackedState
from coinrush.cli import main
from coinrush.sim import lamp_routes as lab
from coinrush.sim.physics import SimChandelier, SimWorld, SwingReleaseCurve, WorldConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, Obstacle, PlayerState


def _case(name: str) -> lab.RouteCase:
    return next(case for case in lab.CASES if case.name == name)


@pytest.mark.parametrize(
    ("name", "launch_speed", "seed", "expected"),
    [
        ("a-29", 520, 1200, ("landed", "landed")),
        ("a-39", 735, 1200, ("fell_in_cliff_after_grapple", "landed")),
        ("b-35", 810, 1201, ("landed", "fell_in_cliff_after_grapple")),
    ],
    ids=["default-impulse", "early-release-rescue", "early-release-regression"],
)
def test_legacy_geometry_pairs(name: str, launch_speed: int, seed: int, expected: tuple[str, str]) -> None:
    case = _case(name)
    before = lab.simulate(case, launch_speed, seed, "baseline")
    early = lab.simulate(case, launch_speed, seed, "early_release")
    assert (before.outcome, early.outcome) == expected
    assert early.grapple_frames[0] == before.grapple_frames[0]
    if before.outcome != early.outcome:
        assert early.first_release_frame < before.first_release_frame
    assert lab.simulate(case, launch_speed, seed, "baseline") == before


def test_legacy_baseline_and_real_landing() -> None:
    result = lab.simulate(_case("a-39"), 520, 1200, "baseline")
    assert result.outcome == "landed"
    assert result.grapple_frames == (27, 53, 71)
    assert result.caught_lamps == (1, 2, 3)
    assert result.damage_hits == result.grapple_whiffs == result.other_uncaught_attempts == 0


@pytest.mark.parametrize("launch_speed", (520, 735, 810))
def test_standard_simulation_applies_rolling_only_on_a_safe_shore(launch_speed: int) -> None:
    case = replace(_case("tight-39"), offsets_px=(0, 260), speed_px_s=510)
    ordinary = lab.simulate(case, launch_speed, 2, "active")
    rolling = lab.simulate(case, launch_speed, 2, "rolling")
    trace = lab._HookTrace()

    assert lab._simulate(case, launch_speed, 2, "rolling", trace=trace) == rolling
    assert ordinary.outcome == rolling.outcome == "landed"
    assert ordinary.damage_hits == rolling.damage_hits == 0
    assert rolling.grapple_frames == ordinary.grapple_frames
    applied = [plan for plan in trace.cliff_plans.values() if plan["reason"] == "rolling_shore_release"]
    assert len(applied) == 1 and applied[0]["applied"] and applied[0]["decision_reason"] == "grapple_release"


@pytest.mark.parametrize(("case", "seed"), [(_case("a-39"), 19), (lab.LONG_PREFIX_CASE, 2401)], ids=["a-39", "long-3"])
def test_rolling_terminal_relay_catches_the_visible_last_lamp(case: lab.RouteCase, seed: int) -> None:
    curve = SwingReleaseCurve(gravity_px_s2=4400.0, apex_feet_y_px=252.5)
    ordinary_trace, rolling_trace = lab._HookTrace(frames=[]), lab._HookTrace(frames=[])
    ordinary = lab._simulate(case, None, seed, "active", curve, trace=ordinary_trace)
    rolling = lab._simulate(case, None, seed, "rolling", curve, trace=rolling_trace)

    assert ordinary.outcome == "fell_in_cliff_after_grapple"
    assert rolling.outcome == "landed"
    assert rolling.damage_hits == rolling.grapple_whiffs == 0
    assert rolling.caught_lamps == (*ordinary.caught_lamps, len(case.offsets_px))
    assert rolling.grapple_frames[:-1] == ordinary.grapple_frames
    frame = rolling.grapple_frames[-1]
    assert rolling_trace.frames[:frame] == ordinary_trace.frames[:frame]
    assert rolling_trace.frame_randomness[:frame] == ordinary_trace.frame_randomness[:frame]
    assert rolling_trace.frame_randomness[frame][:3] == ordinary_trace.frame_randomness[frame][:3]
    proposal = rolling_trace.cliff_plans[frame]
    assert proposal["reason"] == "rolling_terminal_relay"
    assert proposal["applied"]
    assert proposal["target_px"] in {lamp.dist_px for lamp in rolling_trace.frames[frame][0].perception.chandeliers}


def test_ground_contact_is_required_even_beyond_far_edge(monkeypatch) -> None:
    worlds = []

    class ObservedWorld(lab.SimWorld):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            worlds.append(self)

    monkeypatch.setattr(lab, "SimWorld", ObservedWorld)
    monkeypatch.setattr(lab, "_MAX_EPISODE_S", 2.32)
    result = lab.simulate(_case("a-39"), 520, 1200, "baseline")
    assert worlds[0].world_x > 700 + 85 + 910 + 220
    assert not worlds[0].on_ground
    assert result.caught_lamps == (1, 2, 3)
    assert result.outcome == "time_limit"


def _lamp(distance: int) -> Chandelier:
    x = 445 + distance
    return Chandelier(BBox(x - 73, 252, x + 73, 325), x, 325, distance)


def _observed(t: float, feet: float, vy: float, *distances: int) -> TrackedState:
    lamps = tuple(_lamp(dist) for dist in distances)
    frame = FramePerception(
        state=GameState.PLAYING,
        hp_ratio=0.5,
        player=PlayerState(True, BBox(417, round(feet) - 55, 473, round(feet)), feet, False, False),
        has_ground_under_player=False,
        cliffs=(CliffSegment(372, 908),),
        next_cliff_dist_px=0.0,
        obstacles=(),
        chandeliers=lamps,
        collectibles=(),
        infer_ms=0.0,
    )
    return TrackedState(t, frame, 800.0, feet, vy, False, lamps)


def _rising_frame(near: int, far: int) -> tuple[TrackedState, deque[tuple[float, float]]]:
    # A continuous upward trajectory slowing under nominal gravity.
    poses = deque(((1.0 - dt, 387.0 + 205.0 * dt + 1700.0 * dt * dt) for dt in (0.06, 0.03, 0.0)), maxlen=3)
    return _observed(1.0, 387.0, -205.0, near, far), poses


def test_reservation_requires_observed_far_window_and_closed_middle_window() -> None:
    state, poses = _rising_frame(75, 262)
    cfg = BotConfig(default_vx_px_s=800.0)
    assert lab._reserve_far_lamp(state, poses, 0.92, cfg) == state.valid_chandeliers[0]

    reachable, _ = _rising_frame(125, 282)
    assert lab._reserve_far_lamp(reachable, poses, 0.92, cfg) is None
    missing_far = replace(state, valid_chandeliers=state.valid_chandeliers[:1])
    assert lab._reserve_far_lamp(missing_far, poses, 0.92, cfg) is None
    assert lab._reserve_far_lamp(state, deque(), 0.92, cfg) is None
    slow_cooldown = replace(cfg, grapple_release_cooldown_s=0.5)
    assert lab._reserve_far_lamp(state, poses, 1.0, slow_cooldown) is None


def test_clipped_far_lamp_uses_visible_span_and_width_uncertainty() -> None:
    state = _observed(1.0, 425.0, -102, 37, 406)
    near, far = state.valid_chandeliers
    box = replace(far.bbox, x2=state.obstacle_right_limit_x)
    clipped = replace(far, bbox=box, anchor_x=box.cx, dist_px=box.cx - 445)
    lamps = (near, clipped)
    state = replace(
        state, vx_px_s=912.0, valid_chandeliers=lamps, perception=replace(state.perception, chandeliers=lamps),
    )
    poses = deque(
        ((1.0 - dt, 425.0 + 102.0 * dt + 1700.0 * dt * dt) for dt in (4 / 39, 3 / 39, 2 / 39, 1 / 39, 0.0)),
        maxlen=5,
    )
    hypotheses = lab._far_hypotheses(state, near, clipped)
    assert [lamp.bbox.x2 - lamp.bbox.x1 for lamp in hypotheses] == [130, 146, 175]
    cfg = BotConfig(default_vx_px_s=800.0)
    assert lab._reserve_far_lamp(state, poses, 0.92, cfg) == near
    assert state.valid_chandeliers[1] == clipped
    assert clipped.bbox.x2 == state.obstacle_right_limit_x

    narrow_box = replace(box, x1=box.x2 - 54)
    narrow = replace(clipped, bbox=narrow_box, anchor_x=narrow_box.cx, dist_px=narrow_box.cx - 445)
    assert not lab._far_hypotheses(state, near, narrow)
    assert lab._reserve_far_lamp(replace(state, valid_chandeliers=(near, narrow)), poses, 0.92, cfg) is None


def test_reserving_far_lamp_can_hold_space_up_at_the_apex() -> None:
    cfg = BotConfig(default_vx_px_s=800.0, enable_human_jitter=False)
    policies = [lab._RoutePolicy(route, cfg, Random(12)) for route in ("baseline", "reserve_far")]
    # The reported velocity spikes on the last frame while the body-center
    # sequence shows a recent ascent to an apex. Both policies see that frame.
    for policy in policies:
        assert policy.step(_observed(0.0, 430.0, -50, 240)).desired_space_down
        assert policy.step(_observed(0.45, 430.0, -150, 320)).reason == "grapple_release"
        assert not policy.step(_observed(0.54, 286.12, -204)).desired_space_down
        assert not policy.step(_observed(0.57, 281.53, -102)).desired_space_down
    frame = _observed(0.60, 280.0, 550, 75, 222)
    baseline, reserve = policies
    assert baseline.step(frame).reason == "grapple_chandelier"
    assert not reserve.step(frame).desired_space_down
    assert reserve.reserved_this_frame


def test_cli_json_is_reproducible_and_reports_pairs(capsys, tmp_path) -> None:
    args = [
        "--config", str(tmp_path / "absent.toml"), "lamp-routes", "--json",
        "--case", "b-39", "--launch", "810", "--seed", "2401", "--seed", "1200", "--seed", "1200",
    ]
    assert main(args) == 0
    first = capsys.readouterr().out
    assert main(args) == 0
    assert capsys.readouterr().out == first
    group, = json.loads(first)["groups"]
    assert group["pairs"] == 2
    assert [row["seed"] for row in group["results"]] == [2401, 1200]
    assert group["routes"]["early_release"]["rescued_seeds"] == [2401]
    assert group["routes"]["early_release"]["new_failure_seeds"] == [1200]


def test_damage_and_uncaught_attempts_have_distinct_counts() -> None:
    report = lab.compare((_case("b-laser"),), (1201,), (810,))
    group, = report["groups"]
    baseline = group["routes"]["baseline"]
    assert baseline["landed"] == baseline["injured"] == baseline["damage_hits"] == 1
    assert baseline["uninjured_landed"] == 0

    outcome = lab.simulate(_case("a-39"), 810, 2402, "early_release")
    assert outcome.grapple_whiffs == 0
    assert outcome.other_uncaught_attempts == 1
    assert len(outcome.grapple_frames) == len(outcome.caught_lamps) + 1


def test_reservation_can_leave_closed_loop_actions_unchanged() -> None:
    group, = lab.compare((_case("tight-39"),), (1201,), (520,))["groups"]
    row = group["routes"]["reserve_far"]
    assert row["reserve_seeds"] == row["reserve_unchanged_seeds"] == [1201]
    assert row["clipped_reserve_seeds"] == row["grapple_changed_seeds"] == []
    results = group["results"][0]["routes"]
    assert results["baseline"]["caught_lamps"] == results["reserve_far"]["caught_lamps"] == (1, 3)


@pytest.mark.parametrize("feet_y", [390.0, 420.0])
def test_height_launch_uses_release_height_and_its_own_gravity(feet_y: float) -> None:
    lamp = SimChandelier(1, 100, 246)
    curve = SwingReleaseCurve(4400, 252.5)
    world = SimWorld((), (), (lamp,), world_cfg=WorldConfig(swing_release_curve=curve))
    world.on_ground = False
    world.grapple_phase = "ATTACHED"
    world.attached_ch = lamp
    world.player_y = feet_y
    world.player_vy = -200.0

    world.step(0.12, False)

    vy = -math.sqrt(2 * curve.gravity_px_s2 * (feet_y - curve.apex_feet_y_px))
    assert world.grapple_phase == "IDLE"
    assert world.attached_ch is None
    assert world.player_y == pytest.approx(feet_y + vy * 0.12 + 0.5 * curve.gravity_px_s2 * 0.12**2)
    assert world.player_vy == pytest.approx(vy + curve.gravity_px_s2 * 0.12)
    world.step(0.8, False)
    assert world.on_ground
    world.step(0.12, True)
    assert world.player_vy == pytest.approx(WorldConfig.jump_vy_px_s + WorldConfig.gravity_px_s2 * 0.12)


def test_height_launch_keeps_auto_detach_trigger_and_faster_upward_motion() -> None:
    lamp = SimChandelier(1, 100, 246)
    curve = SwingReleaseCurve(3500, 262.5)
    cfg = WorldConfig(swing_release_curve=curve)
    world = SimWorld((), (), (lamp,), world_cfg=cfg)
    world.on_ground = False
    world.grapple_phase = "ATTACHED"
    world.attached_ch = lamp
    world.attach_elapsed_s = cfg.swing_max_attach_s - 0.001
    world.player_y = 260.0
    world.player_vy = -350.0

    world.step(0.002, True)
    assert world.grapple_phase == "IDLE"
    assert world.player_vy == pytest.approx(-350.0 + 1400.0 * 0.002)
    vy_before = world.player_vy
    world.step(0.002, True)
    assert world.player_vy == pytest.approx(vy_before + curve.gravity_px_s2 * 0.002)


@pytest.mark.parametrize("phase", ["jump", "EXTENDING", "ATTACHED"])
def test_height_curve_leaves_normal_jump_cancellation_and_slow_release_alone(phase: str) -> None:
    lamp = SimChandelier(1, 100, 246)
    curve = SwingReleaseCurve(4400, 252.5)
    worlds = [SimWorld((), (), (lamp,), world_cfg=WorldConfig(swing_release_curve=c)) for c in (None, curve)]
    for world in worlds:
        if phase != "jump":
            world.on_ground = False
            world.grapple_phase = phase
            world.attached_ch = lamp if phase == "ATTACHED" else None
            world.player_y = 390.0
            world.player_vy = -150.0
        world.step(0.12, phase == "jump")
    default, height = worlds
    assert height.grapple_phase == default.grapple_phase == "IDLE"
    assert (height.player_y, height.player_vy) == (default.player_y, default.player_vy)


def test_double_release_uses_only_first_two_attempts_and_the_existing_handoff_gate(monkeypatch) -> None:
    seen = []

    class ObservedPolicy:
        def __init__(self, cfg, *, ref_player_x, rng):
            self.cfg = cfg

        def step(self, ts):
            seen.append(self.cfg.grapple_travel_px)
            is_shot = ts.t in (0, 6, 8)
            return lab.ActionDecision(True, "GRAPPLING", "grapple_chandelier" if is_shot else "grapple_hold")

    monkeypatch.setattr(lab, "BotPolicy", ObservedPolicy)
    cfg = BotConfig()
    policy = lab._RoutePolicy("double_release", cfg, Random(12))
    frame = _observed(0, 430.0, -50.0, 240)
    blocked = replace(frame.perception, obstacles=(Obstacle("laser", BBox(500, 375, 510, 390), 55),))
    ground = replace(frame.perception, has_ground_under_player=True)
    short_cliff = replace(frame.perception, cliffs=(CliffSegment(372, 800),))
    frames = (
        frame, replace(frame, t=1), replace(frame, t=2, perception=blocked),
        replace(frame, t=3, perception=ground), replace(frame, t=4, perception=short_cliff),
        _observed(5, 430.0, -50.0, -100), frame,
        frame, frame, frame,
    )
    for t, observed in enumerate(frames):
        policy.step(replace(observed, t=t))
    assert seen == [345, 240, 345, 345, 345, 345, 240, 165, 165, 345]
    assert cfg.grapple_travel_px == policy._cfg.grapple_travel_px == 345


def test_height_study_cli_pairs_same_seeds_across_models(capsys) -> None:
    args = [
        "lamp-routes", "--height-study", "--json", "--case", "b-35", "--launch", "810",
        "--seed", "1204", "--seed", "1208", "--seed", "1212", "--seed", "1204",
    ]
    assert main(args) == 0
    first = capsys.readouterr().out
    assert main(args) == 0
    assert capsys.readouterr().out == first
    report = json.loads(first)
    assert report["case_seed_pairs"] == 3
    assert report["seeds"] == [1204, 1208, 1212]
    assert [model["name"] for model in report["models"]] == ["fixed-810", "height-3500-235", "height-4400-225"]
    assert [model.get("apex_feet_y_px") for model in report["models"]] == [None, 262.5, 252.5]
    for group in report["groups"]:
        assert [result["seed"] for result in group["results"]] == [1204, 1208, 1212]
        assert tuple(group["routes"]) == ("baseline", "early_release", "double_release")
    first_curve = report["groups"][1]["routes"]
    assert first_curve["double_release"]["rescued_seeds"] == [1208]
    assert first_curve["double_release"]["new_failure_seeds"] == [1204]
    second_curve = report["groups"][2]["routes"]
    assert second_curve["early_release"]["new_failure_seeds"] == []
    assert second_curve["double_release"]["new_failure_seeds"] == [1212]
    assert main([arg for arg in args if arg != "--json"]) == 0
    assert "height-3500-235" in capsys.readouterr().out


@pytest.mark.parametrize("option", [("--case", "long-5"), ("--launch", "905")])
def test_long_case_and_905_require_height_study(option, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        main(["lamp-routes", *option])
    assert error.value.code == 2
    assert "仅用于 --height-study" in capsys.readouterr().err


def test_long_case_is_not_in_the_default_height_study(capsys) -> None:
    assert main(["lamp-routes", "--height-study", "--json", "--seed", "1200"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["cases"]) == report["case_seed_pairs"] == 7
    assert "long-5" not in {case["name"] for case in report["cases"]}
    assert [model["launch_speed_px_s"] for model in report["models"] if model["kind"] == "fixed"] == [520, 735, 810]


def test_long_case_counts_landing_only_past_fifth_lamp_and_far_edge(monkeypatch, capsys) -> None:
    worlds = []

    class ObservedWorld(SimWorld):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            worlds.append(self)

    monkeypatch.setattr(lab, "SimWorld", ObservedWorld)
    args = ["lamp-routes", "--height-study", "--json", "--case", "long-5", "--launch", "905", "--seed", "1200"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cases"] == [{
        "name": "long-5", "first_lead_px": 80, "offsets_px": [0, 449, 913, 1368, 1825],
        "fps": 41, "speed_px_s": 865, "lag_ms": 24, "detach_dist_px": 105, "laser": None,
    }]
    assert [model["name"] for model in report["models"]] == ["fixed-905", "height-3500-235", "height-4400-225"]
    result = report["groups"][0]["results"][0]["routes"]["double_release"]
    assert result["outcome"] == "landed"
    assert result["caught_lamps"] == [1, 2, 4, 5]
    assert worlds[2].world_x > 2825 and worlds[2].on_ground

    monkeypatch.setattr(lab, "_MAX_EPISODE_S", 3.1)
    before_shore = lab._simulate(lab.LONG_CASE, 905, 1200, "double_release")
    assert before_shore.caught_lamps == (1, 2, 4, 5)
    assert 2605 < worlds[-1].world_x < 2825 and not worlds[-1].on_ground
    assert before_shore.outcome == "time_limit"


def test_height_model_is_not_passed_to_the_policy(monkeypatch) -> None:
    traces = []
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

    class ObservedPolicy(lab._RoutePolicy):
        def __init__(self, route: str, cfg: BotConfig, rng: Random):
            assert cfg == BotConfig(default_vx_px_s=850)
            super().__init__(route, cfg, rng)
            self.trace = []
            traces.append(self.trace)

        def step(self, ts: TrackedState) -> lab.ActionDecision:
            assert type(ts) is TrackedState
            decision = super().step(ts)
            self.trace.append((ts, decision))
            return decision

    monkeypatch.setattr(lab, "_RoutePolicy", ObservedPolicy)
    monkeypatch.setattr(lab, "SimWorld", ObservedWorld)
    case = _case("a-39")
    lab.simulate(case, 520, 1200, "baseline")
    lab._simulate(case, None, 1200, "baseline", SwingReleaseCurve(4400, 252.5))
    release = worlds[0].first_detachment
    assert release is not None
    assert release == worlds[1].first_detachment
    assert traces[0][:release + 1] == traces[1][:release + 1]
    assert traces[0][release + 1][0] != traces[1][release + 1][0]
