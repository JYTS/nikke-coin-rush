from __future__ import annotations

import random
from dataclasses import replace

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.lamp_planner import _ray_intercepts_chandelier
from coinrush.bot.policy import BotPolicy
from coinrush.bot.rush_planner import RushPlanner
from coinrush.bot.tracker import TrackedState
from coinrush.vision.types import BBox, CliffSegment, GameState, Obstacle
from tests.test_rush_phase import _coin, _lamp, _tracked, _word

_PLAYER_X = 445
_SPEED = 970.0


def _policy(active: bool | None = None, *, experimental: bool = False) -> BotPolicy:
    policy = BotPolicy(
        BotConfig(enable_human_jitter=False),
        experimental_rush_routing=experimental,
    )
    if active is not None:
        policy.enable_rush_planning(active=active, strategy="cadence")
    return policy


def _airborne(ts: TrackedState) -> TrackedState:
    p = ts.perception
    player = replace(p.player, bbox=BBox(425, 360, 465, 420), feet_y=420.0, on_ground=False)
    return replace(ts, perception=replace(p, player=player), grounded=False, eff_feet_y=420.0)


def _descending(ts: TrackedState, feet_y: int, vy: float) -> TrackedState:
    p = ts.perception
    player = replace(p.player, bbox=BBox(425, feet_y - 55, 465, feet_y), feet_y=float(feet_y), on_ground=False)
    return replace(ts, perception=replace(p, player=player), grounded=False, eff_feet_y=float(feet_y), vy_px_s=vy)


@pytest.mark.parametrize("fps", [24, 40, 60])
def test_fixed_word_delays_first_coin_jump_until_launch_window(fps: int) -> None:
    baseline, active = _policy(), _policy(True)
    baseline_ttc = active_ttc = None
    for frame in range(fps):
        t = frame / fps
        x = _PLAYER_X + 756 - _SPEED * t
        ts = _tracked(t, _word(x))
        base = baseline.step(ts)
        decision = active.step(ts)
        plan = active.last_rush_plan
        if frame == 0:
            assert base.reason == "jump_rush_coins"
            assert not decision.desired_space_down
            assert plan is not None and plan.reason == "phase_calibrating" and plan.applied
        if baseline_ttc is None and base.desired_space_down:
            baseline_ttc = (x - _PLAYER_X) / _SPEED
        if decision.desired_space_down:
            active_ttc = (x - _PLAYER_X) / _SPEED
            assert plan is not None and plan.action == "jump" and plan.support >= 3
            assert plan.speed_px_s == pytest.approx(_SPEED, abs=25)
            assert 0.45 <= plan.target_px / plan.speed_px_s <= 0.56
            break
    assert baseline_ttc == pytest.approx(0.779, abs=0.001)
    assert active_ttc is not None and 0.44 <= active_ttc <= 0.57


@pytest.mark.parametrize("experimental", [False, True])
def test_observation_leaves_actions_reasons_and_random_stream_equal(experimental: bool) -> None:
    rng_base, rng_shadow = random.Random(12), random.Random(12)
    baseline = BotPolicy(rng=rng_base, experimental_rush_routing=experimental)
    shadow = BotPolicy(rng=rng_shadow, experimental_rush_routing=experimental)
    shadow.enable_rush_planning()
    observations = 0
    for frame in range(72):
        t = frame / 60
        x = 1201 - _SPEED * t
        ts = _tracked(
            t, _word(x), (_lamp(x),),
            is_rush=frame < 65, ending=frame in (63, 64), transition=frame == 66,
        )
        if 14 <= frame < 35:
            ts = _airborne(ts)
        assert shadow.step(ts) == baseline.step(ts)
        assert rng_shadow.getstate() == rng_base.getstate()
        assert baseline.last_rush_plan is None
        plan = shadow.last_rush_plan
        if plan is not None:
            assert not plan.applied
            observations += 1
    assert observations > 0
    assert shadow.last_rush_plan is None


def test_prejump_can_start_without_a_visible_lamp_and_repeat_after_landing() -> None:
    active = _policy(True)
    jump_times = []
    last_jump = -1.0
    for frame in range(54):
        t = frame / 40
        x = 1100 - _SPEED * t
        lead = (x - _PLAYER_X) % 772 / _SPEED
        ts = _tracked(t, _word(x, letters="S"))
        if 0 < t - last_jump < 0.57:
            ts = _airborne(ts)
        decision = active.step(ts)
        if decision.state == "JUMP_TAP" and decision.reason != "tap_hold":
            plan = active.last_rush_plan
            assert not ts.valid_chandeliers
            assert plan is not None and plan.action == "jump" and plan.applied
            assert decision.reason == "jump_rush_chandelier"
            assert 0.45 <= lead <= 0.56
            jump_times.append(t)
            last_jump = t
        assert decision.state != "GRAPPLING"
    assert len(jump_times) == 2
    assert jump_times[1] - jump_times[0] == pytest.approx(772 / _SPEED, abs=1 / 40)


def test_entry_calibration_expires_and_unpatterned_coins_use_baseline() -> None:
    active = _policy(True)
    x = 1201.0
    for t in (0.0, 0.034, 0.066):
        # A static glyph never supplies enough coherent motion to lock.
        assert not active.step(_tracked(t, _word(x))).desired_space_down
        plan = active.last_rush_plan
        assert plan is not None and plan.reason == "phase_calibrating"
    assert active.step(_tracked(0.108, _word(x))).reason == "jump_rush_coins"
    assert active.last_rush_plan is None

    active.reset()
    assert active.step(_tracked(7.0, (_coin(550, 399),))).reason == "jump_rush_coins"
    assert active.last_rush_plan is None


def test_partial_coin_grid_only_defers_during_entry_window() -> None:
    active = _policy(True)
    coins = tuple(_coin(x, y) for x in (538, 577) for y in (360, 399, 437, 476))

    assert active.step(_tracked(1.0, is_rush=False)).reason == "hold_none"
    assert active.step(_tracked(1.01, coins)).reason == "rush_boundary_wait"
    for t in (1.033, 1.05, 1.085):
        assert not active.step(_tracked(t, coins)).desired_space_down
        plan = active.last_rush_plan
        assert plan is not None and plan.reason == "phase_grid_calibrating"
        assert plan.applied and plan.support == 0
    assert active.step(_tracked(1.112, coins)).reason == "jump_rush_coins"

    active.reset()
    assert not active.step(_tracked(2.0)).desired_space_down
    assert active.step(_tracked(2.11, coins)).reason == "jump_rush_coins"
    assert active.last_rush_plan is None


def test_entry_calibration_handles_first_h_beyond_one_period() -> None:
    active, baseline = _policy(True), _policy()
    for frame in range(40):
        t = frame / 40
        x = 1258 - _SPEED * t
        ts = _tracked(t, _word(x))
        decision = active.step(ts)
        plan = active.last_rush_plan
        if frame == 0:
            assert baseline.step(ts).reason == "jump_rush_coins"
            assert plan is not None and plan.reason == "phase_calibrating"
            assert plan.target_px > 773
        if decision.desired_space_down:
            assert plan is not None and 0.45 <= plan.target_px / plan.speed_px_s <= 0.56
            assert 0.44 <= (x - _PLAYER_X) / _SPEED <= 0.57
            break
    else:
        pytest.fail("no launch aligned to the first H")


@pytest.mark.parametrize("active", [False, True])
def test_phase_only_filters_an_existing_airborne_shot(monkeypatch, active: bool) -> None:
    monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: True)
    policy = _policy(active)
    for t in (0.0, 0.025):
        assert not policy.step(_airborne(_tracked(t, _word(715 - _SPEED * t)))).desired_space_down

    x = 715 - _SPEED * 0.05
    shot = _airborne(_tracked(0.05, _word(x), (_lamp(x + 58, width=42),)))
    decision = policy.step(shot)
    plan = policy.last_rush_plan
    assert plan is not None and plan.reason == "phase_lamp_conflict"
    assert plan.action == "wait" and plan.applied is active
    assert decision.desired_space_down is not active
    if not active:
        assert decision.reason == "grapple_chandelier"
        return

    # A matching, current lamp still needs to pass the existing ray check.
    monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: False)
    x = 715 - _SPEED * 0.075
    lamps = (_lamp(x + 58, width=42), _lamp(x))
    assert not policy.step(_airborne(_tracked(0.075, _word(x), lamps))).desired_space_down
    monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: True)
    x = 715 - _SPEED * 0.10
    assert policy.step(_airborne(_tracked(0.10, _word(x), (_lamp(x + 58, width=42), _lamp(x))))).reason == "grapple_chandelier"
    assert policy.last_rush_plan is None
    assert policy.step(_airborne(_tracked(0.90, ending=True))).reason == "grapple_release"


@pytest.mark.parametrize("height", [45, 47])
def test_phase_preserves_a_clipped_lamp_at_the_expected_center(monkeypatch, height: int) -> None:
    monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: True)
    active = _policy(True)
    for t in (0.0, 0.025):
        assert not active.step(_airborne(_tracked(t, _word(715 - _SPEED * t)))).desired_space_down
    x = 715 - _SPEED * 0.05
    lamp = _lamp(x + 18, width=105, y=285, height=height)
    assert active.step(_airborne(_tracked(0.05, _word(x), (lamp,)))).reason == "grapple_chandelier"
    assert active.last_rush_plan is None


@pytest.mark.parametrize("entry_x", [1100, 1258])
@pytest.mark.parametrize("gap", [False, True])
def test_continuous_wave_count_stops_new_eighth_lamp_plans_before_timer_flag(entry_x: float, gap: bool) -> None:
    planner = RushPlanner(_PLAYER_X, strategy="cadence")
    wave_jumps: set[int] = set()
    for frame in range(6 * 60):
        t = frame / 60
        if gap and 1.4 <= t < 1.7:
            continue
        x = entry_x - _SPEED * t
        ts = _tracked(t, _word(x))
        phase = planner.observe(ts)
        plan = planner.ground_plan(ts, phase, first_jump=not wave_jumps)
        if plan is not None and plan.action == "jump":
            wave = 1 + max(0, int((_PLAYER_X - x) // 772 + 1))
            wave_jumps.add(wave)
    assert set(range(1, 8)) <= wave_jumps
    assert (8 in wave_jumps) is gap


@pytest.mark.parametrize("interrupt", ["gap", "lost_coins", "end", "transition", "pause", "exit"])
def test_unstable_phase_and_stage_boundaries_fall_back(interrupt: str) -> None:
    active, baseline = _policy(True), _policy()
    for t in (0.0, 0.025, 0.05):
        ts = _tracked(t, _word(1060 - _SPEED * t, letters="S"))
        assert active.step(ts) == baseline.step(ts)
    assert active.last_rush_plan is not None

    now = 0.25 if interrupt == "gap" else 0.139
    ts = _tracked(
        now, (_coin(550, 399),), ending=interrupt == "end",
        transition=interrupt == "transition", is_rush=interrupt != "exit",
        state=GameState.PAUSED if interrupt == "pause" else GameState.PLAYING,
    )
    assert active.step(ts) == baseline.step(ts)
    assert active.last_rush_plan is None


def test_coin_strategy_keeps_baseline_ground_taps_in_an_ordinary_word() -> None:
    baseline = _policy()
    active = _policy()
    active.enable_rush_planning(active=True)
    assert active.step(_tracked(0.0, _word(1201))) == baseline.step(_tracked(0.0, _word(1201)))
    assert active.last_rush_plan is None
    for t in (0.025, 0.05, 0.075, 0.10):
        ts = _airborne(_tracked(t, _word(1201 - _SPEED * t)))
        assert active.step(ts) == baseline.step(ts)


@pytest.mark.parametrize(("upper_count", "upper_y", "upper_x", "jump"), [
    (0, 270, (795, 836, 874), False),
    (2, 270, (795, 836, 874), False),
    (3, 270, (795, 836, 874), True),
    (3, 317, (795, 836, 874), False),
    (3, 270, (500, 540, 581), False),
])
def test_coin_strategy_adds_a_phase_jump_only_with_a_dense_reachable_upper_band(
    upper_count: int, upper_y: int, upper_x: tuple[int, ...], jump: bool,
) -> None:
    active = _policy()
    active.enable_rush_planning(active=True)
    upper = tuple(_coin(x, upper_y) for x in upper_x[:upper_count])
    for t in (0.0, 0.025):
        assert not active.step(_tracked(t, _word(1000 - _SPEED * t, letters="S") + upper)).desired_space_down
    decision = active.step(_tracked(0.05, _word(1000 - _SPEED * 0.05, letters="S") + upper))
    assert decision.desired_space_down is jump
    plan = active.last_rush_plan
    if jump:
        assert plan is not None and plan.reason == "phase_upper_coins" and plan.applied
    else:
        assert plan is None


@pytest.mark.parametrize("scene", ["letters", "sparse_upper", "dense_upper", "lost_coins"])
def test_coin_strategy_only_stays_low_when_visible_coins_support_it(monkeypatch, scene: str) -> None:
    monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: True)
    active, shadow, baseline = _policy(), _policy(), _policy()
    active.enable_rush_planning(active=True)
    shadow.enable_rush_planning()
    for t in (0.0, 0.025, 0.05):
        ts = _airborne(_tracked(t, _word(715 - _SPEED * t)))
        assert all(not policy.step(ts).desired_space_down for policy in (active, shadow, baseline))
    x = 715 - _SPEED * 0.075
    if scene == "lost_coins":
        ts = _airborne(_tracked(0.075, lamps=(_lamp(x + 58, width=42),)))
    else:
        count = {"letters": 0, "sparse_upper": 2, "dense_upper": 3}[scene]
        upper = tuple(_coin(cx, 268) for cx in (550, 596, 643)[:count])
        ts = _airborne(_tracked(0.075, _word(x) + upper, (_lamp(x),)))
    decision = active.step(ts)
    assert shadow.step(ts) == baseline.step(ts)
    assert decision.desired_space_down is (scene in ("dense_upper", "lost_coins"))
    if scene in ("letters", "sparse_upper"):
        assert active.last_rush_plan is not None
        assert active.last_rush_plan.reason == "phase_stay_with_coins"
        assert active.last_rush_plan.applied
        assert shadow.last_rush_plan is not None and not shadow.last_rush_plan.applied
    else:
        assert active.last_rush_plan is None


def test_coin_strategy_preserves_an_existing_emergency_grapple() -> None:
    active = _policy()
    active.enable_rush_planning(active=True)
    for t, feet, vy in ((0.0, 298, 865.0), (0.025, 321, 940.0), (0.05, 347, 1030.0)):
        ts = _descending(_tracked(t, _word(778 - _SPEED * t)), feet, vy)
        assert not active.step(ts).desired_space_down
    x = 778 - _SPEED * 0.075
    lamp = _lamp(x, y=285, height=70)
    ts = _descending(_tracked(0.075, _word(x), (lamp,)), 375, 1110.0)
    assert _ray_intercepts_chandelier(375, 1152.5, ts.vx_px_s, _PLAYER_X, lamp, BotConfig(), 535)
    assert active.step(ts).reason == "grapple_chandelier"
    assert active.last_rush_plan is None


def test_coin_strategy_skips_emergency_grapple_that_would_land_first() -> None:
    active, shadow, baseline = _policy(), _policy(), _policy()
    active.enable_rush_planning(active=True)
    shadow.enable_rush_planning()
    steps = ((0.0, 420, 700.0), (0.025, 439, 780.0), (0.05, 461, 870.0))
    for t, feet, vy in steps:
        ts = _descending(_tracked(t, _word(733 - _SPEED * t)), feet, vy)
        assert active.step(ts) == shadow.step(ts) == baseline.step(ts)

    t = 0.075
    x = 733 - _SPEED * t
    shot = _descending(_tracked(t, _word(x), (_lamp(x),)), 485, 950.0)
    assert not active.step(shot).desired_space_down
    baseline_shot = baseline.step(shot)
    assert baseline_shot.reason == "grapple_chandelier" and baseline_shot.desired_space_down
    assert shadow.step(shot) == baseline_shot
    assert baseline.last_rush_plan is None
    plan = active.last_rush_plan
    assert plan is not None and plan.action == "wait" and plan.reason == "phase_lamp_after_touchdown"
    assert plan.applied and shadow.last_rush_plan == replace(plan, applied=False)

    # The shadow recommendation must not preempt the existing hold or release.
    follow = _descending(_tracked(0.10, _word(733 - _SPEED * 0.10)), 510, 1030.0)
    assert shadow.step(follow) == baseline.step(follow)
    assert shadow.last_rush_plan is None
    assert not active.step(follow).desired_space_down
    landed = _tracked(0.75, ending=True)
    release = baseline.step(landed)
    assert release.reason == "grapple_release" and not release.desired_space_down
    assert shadow.step(landed) == release


@pytest.mark.parametrize(("lamp_y", "input_lag", "skip"), [
    (220, 0.022, True),
    (270, 0.022, False),
    (270, 0.045, True),
])
def test_touchdown_guard_uses_lamp_height_and_input_delay(lamp_y: int, input_lag: float, skip: bool) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False, grapple_input_lag_s=input_lag))
    policy.enable_rush_planning(active=True)
    for t, feet, vy in ((0.0, 390, 680.0), (0.025, 409, 760.0), (0.05, 429, 840.0)):
        t_frame = _descending(_tracked(t, _word(733 - _SPEED * t)), feet, vy)
        assert not policy.step(t_frame).desired_space_down
    x = 733 - _SPEED * 0.075
    shot = _descending(_tracked(0.075, _word(x), (_lamp(x, y=lamp_y),)), 452, 920.0)
    assert policy.step(shot).desired_space_down is not skip
    assert (policy.last_rush_plan is not None) is skip


@pytest.mark.parametrize("scene", [
    "upper", "missing_phase", "coasting_phase", "bad_previous_box", "box_jump",
    "no_ground", "obstacle", "cliff", "cliff_distance", "ending", "outside_rush",
    "cadence", "clipped_lamp", "no_baseline_target",
])
def test_touchdown_guard_defers_to_existing_safety_and_aim(monkeypatch, scene: str) -> None:
    monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: False)
    baseline, active = _policy(), _policy()
    active.enable_rush_planning(active=True, strategy="cadence" if scene == "cadence" else "coins")
    for t, feet, vy in ((0.0, 420, 700.0), (0.025, 439, 780.0), (0.05, 461, 870.0)):
        coins = () if scene == "missing_phase" else _word(733 - _SPEED * t)
        ts = _descending(_tracked(t, coins, is_rush=scene != "outside_rush"), feet, vy)
        if t == 0.05 and scene == "bad_previous_box":
            p = ts.perception
            ts = replace(ts, perception=replace(p, player=replace(p.player, bbox=None)))
        assert active.step(ts) == baseline.step(ts)

    x = 733 - _SPEED * 0.075
    coins = _word(x)
    if scene == "upper":
        coins += tuple(_coin(cx, 268) for cx in (550, 596, 643))
    if scene in ("missing_phase", "coasting_phase"):
        coins = tuple(_coin(cx, 410) for cx in (505, 530, 552, 589, 653, 760))
    lamp = _lamp(x, height=47, y=285) if scene == "clipped_lamp" else _lamp(x)
    if scene == "no_baseline_target":
        lamp = _lamp(x + 150)
    frame = _tracked(0.075, coins, (lamp,), ending=scene == "ending", is_rush=scene != "outside_rush")
    shot = _descending(frame, 485, 950.0)
    p = shot.perception
    if scene == "box_jump":
        shot = replace(shot, perception=replace(p, player=replace(p.player, bbox=BBox(425, 450, 465, 485))))
    if scene == "no_ground":
        shot = replace(shot, perception=replace(p, has_ground_under_player=False))
    if scene == "obstacle":
        shot = replace(shot, perception=replace(p, obstacles=(Obstacle("table", BBox(650, 500, 730, 562), 205),)))
    if scene == "cliff":
        shot = replace(shot, perception=replace(p, cliffs=(CliffSegment(600, 750),)))
    if scene == "cliff_distance":
        shot = replace(shot, perception=replace(p, next_cliff_dist_px=150.0))
    action = baseline.step(shot)
    assert action.desired_space_down is (scene not in ("ending", "no_baseline_target"))
    assert active.step(shot) == action
    assert active.last_rush_plan is None


@pytest.mark.parametrize("estimator", ["touchdown_deadline", "lamp_after_touchdown"])
def test_touchdown_estimation_failure_preserves_existing_coin_aim(monkeypatch, estimator: str) -> None:
    active, control = _policy(), _policy()
    active.enable_rush_planning(active=True)
    control.enable_rush_planning(active=True)
    monkeypatch.setattr(control._rush_planner, "touchdown_deadline", lambda *args: None)
    near_touchdown = estimator == "lamp_after_touchdown"
    for t, feet, vy in ((0.0, 420, 700.0), (0.025, 439, 780.0), (0.05, 461, 870.0)):
        frame = _tracked(t, _word(733 - _SPEED * t))
        ts = _descending(frame, feet, vy) if near_touchdown else _airborne(frame)
        assert active.step(ts) == control.step(ts)

    calls = []

    def broken_estimate(*args):
        calls.append(True)
        raise RuntimeError("simulated touchdown estimation failure")

    monkeypatch.setattr(active._rush_planner, estimator, broken_estimate)
    if not near_touchdown:
        monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: True)
    x = 733 - _SPEED * 0.075
    frame = _tracked(0.075, _word(x), (_lamp(x),))
    shot = _descending(frame, 485, 950.0) if near_touchdown else _airborne(frame)
    action = control.step(shot)
    assert action.desired_space_down is near_touchdown
    assert active.step(shot) == action
    assert calls == [True] and active.last_rush_plan == control.last_rush_plan
    if not near_touchdown:
        assert active.last_rush_plan is not None and active.last_rush_plan.reason == "phase_stay_with_coins"


def _landing_jump_frame(
    t: float, feet_y: int, *, lamp: bool = True, grounded: bool = True, coins: bool = True,
) -> TrackedState:
    x = 825 - _SPEED * (t - 0.425)
    frame = _tracked(t, _word(x) if coins else (), (_lamp(x),) if lamp else ())
    return replace(_descending(frame, feet_y, 0.0 if grounded else 780.0), grounded=grounded)


@pytest.mark.parametrize("resume", ["feet", "floor_contact", "timeout"])
def test_coin_policy_waits_for_confirmed_touchdown_before_rejumping(resume: str) -> None:
    rngs = [random.Random(12) for _ in range(3)]
    active, shadow, baseline = [BotPolicy(rng=rng) for rng in rngs]
    active.enable_rush_planning(active=True)
    shadow.enable_rush_planning()
    policies = (active, shadow, baseline)
    for policy in policies:
        assert policy.step(_tracked(0.0, lamps=(_lamp(745),))).reason == "jump_rush_chandelier"
        assert policy.step(_tracked(0.15)).reason == "tap_release"
        for t, feet in ((0.35, 450), (0.375, 477), (0.40, 506)):
            assert not policy.step(_landing_jump_frame(t, feet, grounded=False, lamp=False)).desired_space_down

    early = _landing_jump_frame(0.425, 543)
    baseline_jump = baseline.step(early)
    assert baseline_jump.reason == "jump_rush_chandelier"
    assert shadow.step(early) == baseline_jump
    assert rngs[1].getstate() == rngs[2].getstate()
    assert not active.step(early).desired_space_down
    plan = active.last_rush_plan
    assert plan is not None and plan.action == "wait" and plan.reason == "phase_confirm_touchdown" and plan.applied
    assert shadow.last_rush_plan == replace(plan, applied=False)

    if resume == "timeout":
        for t in (0.45, 0.475, 0.50):
            assert not active.step(_landing_jump_frame(t, 543)).desired_space_down
        ready = _landing_jump_frame(0.526, 543)
    else:
        ready = replace(_landing_jump_frame(0.45, 561 if resume == "feet" else 543),
                        floor_contact=resume == "floor_contact")
    assert active.step(ready).reason == "jump_rush_chandelier"
    assert active.last_rush_plan is None


@pytest.mark.parametrize("scene", ["first_jump", "cadence", "no_phase", "cliff", "obstacle"])
def test_touchdown_confirmation_preserves_unrelated_rush_jumps(scene: str) -> None:
    policy = _policy()
    policy.enable_rush_planning(active=True, strategy="cadence" if scene == "cadence" else "coins")
    if scene != "first_jump":
        assert policy.step(_tracked(0.0, lamps=(_lamp(745),))).reason == "jump_rush_chandelier"
        assert policy.step(_tracked(0.15)).reason == "tap_release"
    for t, feet in ((0.35, 450), (0.375, 477), (0.40, 506)):
        frame = _landing_jump_frame(t, feet, grounded=False, lamp=False, coins=scene != "no_phase")
        assert not policy.step(frame).desired_space_down

    early = _landing_jump_frame(0.425, 543, coins=scene != "no_phase")
    p = early.perception
    if scene == "cliff":
        early = replace(early, perception=replace(p, next_cliff_dist_px=150.0))
    if scene == "obstacle":
        early = replace(early, perception=replace(p, obstacles=(Obstacle("table", BBox(650, 500, 730, 562), 205),)))
    assert policy.step(early).reason == "jump_rush_chandelier"
    assert policy.last_rush_plan is None


def test_coin_strategy_uses_baseline_shot_when_band_observation_fails(monkeypatch) -> None:
    monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: True)
    active = _policy()
    active.enable_rush_planning(active=True)
    for t in (0.0, 0.025, 0.05):
        assert not active.step(_airborne(_tracked(t, _word(715 - _SPEED * t)))).desired_space_down

    def broken_coin_band(*args, **kwargs):
        raise RuntimeError("simulated coin-band observation failure")

    monkeypatch.setattr("coinrush.bot.rush_planner.RushPlanner.coin_band", broken_coin_band)
    x = 715 - _SPEED * 0.075
    ts = _airborne(_tracked(0.075, _word(x), (_lamp(x),)))
    assert active.step(ts).reason == "grapple_chandelier"
    assert active.last_rush_plan is None


def test_active_planner_preserves_entry_release_and_tap_release(monkeypatch) -> None:
    active = _policy(True)
    assert active.step(_tracked(0.0, is_rush=False)).reason == "hold_none"
    assert active.step(_tracked(0.025, _word(1010))).reason == "rush_boundary_wait"
    assert active.last_rush_plan is None
    for t in (0.05, 0.075):
        assert not active.step(_tracked(t, _word(1040 - _SPEED * t, letters="S"))).desired_space_down
    assert active.step(_tracked(0.10, _word(1040 - _SPEED * 0.10, letters="S"))).reason == "jump_rush_chandelier"
    assert active.step(_airborne(_tracked(0.15, ending=True))).reason == "tap_hold"
    assert active.last_rush_plan is None

    def broken_observer(*args, **kwargs):
        raise RuntimeError("simulated observation failure")

    monkeypatch.setattr("coinrush.bot.rush_planner.RushPlanner.observe", broken_observer)
    assert active.step(_airborne(_tracked(0.20, ending=True))).reason == "tap_release"
    assert active.last_rush_plan is None
