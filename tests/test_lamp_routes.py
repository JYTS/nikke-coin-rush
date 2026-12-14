from __future__ import annotations

import json
from collections import deque
from dataclasses import replace
from random import Random

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.tracker import TrackedState
from coinrush.cli import main
from coinrush.sim import lamp_routes as lab
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, PlayerState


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
