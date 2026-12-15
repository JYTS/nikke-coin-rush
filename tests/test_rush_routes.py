"""Synthetic-only verification for the fixed RUSH paired evaluation."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from coinrush.bot.policy import ActionDecision
from coinrush.cli import main
from coinrush.sim import rush_routes as routes


class _FakePlanner:
    def __init__(self, *, ref_player_x, rng):
        self.rng = rng
        self.enabled = self.active = False
        self.last_rush_plan = None

    def enable_rush_planning(self, *, active=False):
        self.enabled = True
        self.active = active

    def reset(self):
        self.last_rush_plan = None
        self.rng.random()

    def step(self, tracked):
        self.rng.random()
        p = tracked.perception
        suggest_jump = p.is_rush and not p.rush_ending and 0.10 <= tracked.t < 0.16
        push = suggest_jump and self.active
        self.last_rush_plan = (
            SimpleNamespace(action="jump", reason="fake_jump", target_px=130.0, support=3, speed_px_s=970.0, applied=push)
            if self.enabled and suggest_jump else None
        )
        return ActionDecision(push, "JUMP_TAP" if push else "IDLE", "fake_jump" if push else "fake_hold")


def test_fixed_layout_uses_independent_numeric_geometry():
    normal = routes.CASES[0]
    high = routes.CASES[-1]
    lamps, coins = routes._layout(normal)
    high_lamps, high_coins = routes._layout(high)

    assert lamps == high_lamps
    assert len(lamps) == 8
    assert (lamps[0].world_x1, lamps[0].world_x2, lamps[0].y1, lamps[0].y2) == (612, 758, 252, 325)
    assert lamps[1].world_x1 - lamps[0].world_x1 == pytest.approx(20 * 38.65)
    assert (coins[0].world_x1 + coins[0].world_x2) / 2 == pytest.approx(685 - 16.5 * 38.65)
    assert {(coin.y1 + coin.y2) / 2 for coin in coins} == {322, 360, 399, 437, 476}
    assert len(high_coins) - len(coins) == 2 * 5 * 3
    assert min(coin.y1 for coin in high_coins) == 206 - 14


@pytest.mark.parametrize("fps", [0, -30])
def test_fixed_layout_rejects_nonpositive_frame_rate(fps):
    with pytest.raises(ValueError, match="帧率"):
        replace(routes.CASES[0], fps=fps)


def test_real_baseline_collects_and_catches_with_no_image_and_no_late_lamp_chase():
    case = routes.CASES[1]
    seed = 42
    frames = routes._frame_tape(case, seed)
    config = routes._world_config(case, seed)
    lamps, coins = routes._layout(case)
    outcome, decisions = routes._run(seed, config, frames, lamps, coins, "baseline")

    missing, = [i for i, frame in enumerate(frames) if frame.missing_image]
    assert frames[missing].t_s == pytest.approx(2.4, abs=0.04)
    assert decisions[missing] == ActionDecision(False, "IDLE", "capture_failed")
    assert decisions[1].reason == "transition_wait"
    assert decisions[-2].reason == "rush_boundary_wait"
    assert not decisions[-1].desired_space_down
    assert sum(frame.dt_s for frame in frames) == pytest.approx(6.22)
    assert outcome.first_jump is not None
    assert outcome.gold > 0
    assert outcome.coin_points == 2 * outcome.gold
    assert outcome.caught_lamp_ids
    assert (
        len(outcome.caught_lamp_ids) + outcome.grapple_whiffs + outcome.other_uncaught_attempts
        == len(outcome.grapple_frames)
    )
    assert all(
        decision.reason not in ("grapple_chandelier", "jump_rush_chandelier")
        for frame, decision in zip(frames, decisions, strict=True)
        if frame.phase == "ending"
    )


def test_cli_repeats_seeds_and_separates_recommendations_from_applied_inputs(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(routes, "BotPolicy", _FakePlanner)
    args = ["--config", str(tmp_path / "absent.toml"), "rush-routes", "--seed", "9", "--seed", "-2", "--json"]
    assert main(args) == 0
    first_json = capsys.readouterr().out
    assert main(args) == 0
    assert capsys.readouterr().out == first_json

    report = json.loads(first_json)
    assert report["seeds"] == [9, -2]
    assert report["shadow_pass"]
    assert len(report["groups"]) == 4
    for group in report["groups"]:
        for pair in group["pairs"]:
            baseline = pair["modes"]["baseline"]
            shadow = pair["modes"]["shadow"]
            active = pair["modes"]["active"]
            assert pair["shadow_operations_match"] and pair["shadow_rng_match"] and pair["shadow_world_match"]
            assert baseline["operation_changes"] == shadow["operation_changes"]
            assert baseline["jump_frames"] == shadow["jump_frames"] == []
            assert shadow["plan_frames"] > 0 and shadow["applied_plans"] == []
            assert active["applied_plans"] and active["first_jump"] is not None
            assert pair["first_active_operation_change"] == active["first_jump"]["frame"]
            assert active["gold"] > baseline["gold"] == shadow["gold"] == 0
            assert pair["delta_coin_points"] == 2 * pair["delta_gold"]
            assert pair["seed"] in group["improved_seeds"]


@pytest.mark.parametrize("change_rng", [False, True], ids=["reason-only", "rng-only"])
def test_shadow_check_detects_regressions_without_changed_space(monkeypatch, change_rng):
    class _BadShadow(_FakePlanner):
        def step(self, tracked):
            decision = super().step(tracked)
            if self.enabled and not self.active and tracked.perception.is_rush:
                if change_rng:
                    self.rng.random()
                else:
                    return ActionDecision(False, "IDLE", "altered_reason")
            return decision

    monkeypatch.setattr(routes, "BotPolicy", _BadShadow)
    report = routes.evaluate_rush_routes((9,), cases=routes.CASES[:1])
    group, = report["groups"]
    pair, = group["pairs"]
    assert not report["shadow_pass"]
    assert group["shadow_failures"] == [9]
    assert pair["shadow_operations_match"] is change_rng
    assert pair["shadow_rng_match"] is not change_rng
    assert pair["shadow_world_match"]


def test_real_planner_changes_operations_only_when_active():
    report = routes.evaluate_rush_routes((42,), cases=routes.CASES[1:2])
    assert report["shadow_pass"]
    group, = report["groups"]
    pair, = group["pairs"]
    baseline = pair["modes"]["baseline"]
    shadow = pair["modes"]["shadow"]
    active = pair["modes"]["active"]

    assert shadow["plan_frames"] > 0 and not shadow["applied_plans"]
    assert baseline["operation_changes"] == shadow["operation_changes"]
    assert active["applied_plans"]
    # The worlds stay identical until the first applied intervention.
    first_change = pair["first_active_operation_change"]
    assert first_change == active["applied_plans"][0]["frame"]
    assert first_change < pair["first_ending_frame"]
    assert all(i < pair["first_ending_frame"] for i in active["grapple_frames"])
    assert all(plan["frame"] < pair["first_ending_frame"] for plan in active["applied_plans"])
    assert active["operation_changes"] != baseline["operation_changes"]
    assert pair["delta_gold"] == active["gold"] - baseline["gold"]
