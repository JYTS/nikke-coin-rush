from __future__ import annotations

import random
from dataclasses import replace

import pytest

from coinrush.bot.cliff_actions import CliffAction, CliffActionPlan
from coinrush.bot.cliff_forecast import CliffForecast
from coinrush.bot.cliff_route import CliffPlan, _RouteFrame
from coinrush.bot.config import BotConfig
from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.bot.wide_relay import WideRelay, _Fit
from coinrush.sim.cliff_search import CliffCase, Hook, _NOISE, _VISION, _SearchWorld
from coinrush.sim.relay_window import compare_relay_frames
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, PlayerState


def _frame(t, feet, vy, distance=None):
    ref = _VISION.ref_player_x
    right = _VISION.playfield_x2 - 4
    lamps = ()
    if distance is not None:
        x = ref + distance
        lamps = (Chandelier(BBox(x - 73, 250, min(right, x + 73), 325), x, 325, distance),)
    y = round(feet)
    player = PlayerState(True, BBox(ref - 20, y - 55, ref + 20, y), y, False, False)
    p = FramePerception(GameState.PLAYING, 0.8, player, False, (CliffSegment(375, right),),
                        None, (), lamps, (), 0.0)
    return TrackedState(t, p, 760.0, y, vy, False, lamps)


def _waiting_relay(*, holding=True):
    relay = WideRelay(BotConfig(), _VISION.ref_player_x)
    shot = _frame(0.0, 420, 50.0, 225)
    relay.record_hook(shot, shot.valid_chandeliers[0], shot.vy_px_s, following=False)
    for tick in range(1, 30):
        relay.observe(_frame(tick * 0.025, 320, -380.0), holding=holding and tick < 22)
    for tick in range(30, 33):
        back = (32 - tick) * 0.025
        frame = _frame(tick * 0.025, 330 - 1030 * back + 1700 * back**2, 1030 - 3400 * back, 345 + (32 - tick) * 19)
        relay.observe(frame, holding=False)
    return relay, frame


def test_followup_requires_observed_pull_up_before_deferring():
    relay, frame = _waiting_relay(holding=False)
    assert relay.consider(frame, frame.valid_chandeliers[0], 0.55) is None


@pytest.mark.parametrize("change", ["none", "missing", "different", "late"])
def test_followup_rechecks_the_same_visible_lamp_after_one_frame(change):
    relay, frame = _waiting_relay()
    action, lamp, wait_s = relay.consider(frame, frame.valid_chandeliers[0], 0.55)
    assert action == "wait" and lamp is frame.valid_chandeliers[0] and wait_s == pytest.approx(0.025)

    dt = 0.05 if change == "late" else 0.025
    distance = None if change == "missing" else (342 if change == "different" else 326)
    current = _frame(frame.t + dt, 330 + 1030 * dt + 1700 * dt**2, 1030 + 3400 * dt, distance)
    relay.observe(current, holding=False)
    proposal = relay.consider(current, None, 0.55, can_defer=False)
    if change == "none":
        assert proposal == ("hook", current.valid_chandeliers[0], 0.0)
    else:
        assert proposal is None


@pytest.mark.parametrize(("strategy", "active"), [("route", True), ("rolling", False), ("release", True)])
def test_wide_relay_is_created_only_for_active_rolling(strategy, active):
    policy = BotPolicy()
    policy.enable_lamp_planning(_VISION, strategy=strategy, active=active)
    assert policy._wide_relay is None


def _episode(*, wide_relay, ordinary_reason=None):
    seed = 897
    case = CliffCase("synthetic-wide-relay", 350, (0, 785), 36, 765, 249, lag_ms=22, swing_launch_px_s=865)
    noise = random.Random(f"cliff-search:observation:{seed}")
    action = random.Random(f"cliff-search:policy:{seed}")
    timing = random.Random(f"cliff-search:timing:{seed}")
    frames, choices = random.Random(0), random.Random(0)
    world = _SearchWorld(case, frames)
    world._wcfg = replace(world._wcfg, hand_dx_px=45.0, hand_dy_px=31.0, claw_slope=1.19, claw_vx_px_s=2274.0)
    cfg = BotConfig()
    tracker = PerceptionTracker(cfg, _VISION)
    policy = BotPolicy(cfg, rng=choices)
    policy.enable_lamp_planning(_VISION, strategy="rolling", active=True)
    if not wide_relay:
        policy._wide_relay = None
    if ordinary_reason is not None:
        air_plan = policy._cliff_route.air_plan

        def keep_ordinary(frame, ordinary, ready_s):
            if ordinary is not None and policy._grapple_release_t > max(policy._last_jump_start_t, policy._last_land_t):
                return CliffPlan("baseline", "unknown", ordinary_reason), None
            return air_plan(frame, ordinary, ready_s)

        policy._cliff_route.air_plan = keep_ordinary
    waits = []
    while not world.done:
        frames.seed(noise.getrandbits(64))
        choices.seed(action.getrandbits(64))
        ts = tracker.update(world.t, world.observe())
        decision = policy.step(ts)
        dt = (1.0 + timing.uniform(-_NOISE.frame_dt_jitter_frac, _NOISE.frame_dt_jitter_frac)) / case.fps
        if (plan := policy.last_cliff_plan) is not None and plan.reason == "wide_relay_wait":
            assert plan.applied and not decision.desired_space_down
            probe_timing = random.Random(0)
            probe_timing.setstate(timing.getstate())
            remaining = tuple(
                (1.0 + probe_timing.uniform(-_NOISE.frame_dt_jitter_frac, _NOISE.frame_dt_jitter_frac)) / case.fps
                for _ in range(12)
            )
            waits.append(compare_relay_frames(world, 2, (dt, *remaining)))
        world.step(dt, decision.desired_space_down)
        world.frame += 1
    return world.result([]), waits


def test_rolling_active_wait_saves_a_whole_synthetic_relay():
    baseline, _ = _episode(wide_relay=False)
    improved, waits = _episode(wide_relay=True)

    assert not baseline.uninjured
    assert improved.uninjured
    assert improved.attempts[0].pressed == baseline.attempts[0].pressed
    (now, after_one), = waits
    assert now.outcome != "target_caught"
    assert after_one.outcome == "target_caught"
    assert improved.attempts[1].pressed.frame == after_one.input_frame


def test_current_ordinary_catch_is_preserved_when_next_frame_misses():
    ref = _VISION.ref_player_x
    lamp = Chandelier(BBox(ref + 300, 270, ref + 446, 345), ref + 373, 345, 373)
    fit = _Fit(lamp, 370.0, 1020.0, 760.0, 0.020)
    relay = WideRelay(BotConfig(), ref)
    assert relay._support(fit, 0.0) == (0, 0, 0)
    assert relay._support(fit, fit.frame_s) == (3, 3, 3)
    assert not relay._worth_waiting(fit)

    now, after_one = _ordinary_catch_outcomes(fit)
    assert now.outcome == "target_caught"
    assert after_one.outcome != "target_caught"


def _ordinary_catch_outcomes(fit):
    fps = round(1 / fit.frame_s)
    lamp = fit.lamp
    case = CliffCase("ordinary-window", 300, (0, 800), fps, round(fit.scroll), 230, lag_ms=22)
    world = _SearchWorld(case, random.Random(0))
    world._chandeliers = tuple(
        replace(item, y1=lamp.bbox.y1, y2=lamp.bbox.y2) if item.cid == 2 else item for item in world._chandeliers
    )
    world.world_x = world.bank_x - 230.0 - lamp.dist_px
    world.player_y = fit.feet
    world.player_vy = fit.vy
    world.on_ground = False
    world.grapples = 1
    world.hooks.append(Hook(world.tick(), "caught", world.tick(), 1))

    return compare_relay_frames(world, 2, (fit.frame_s,) * 14)


@pytest.mark.parametrize("ordinary_reason", ["keep_ordinary_hook", "ordinary_hook_available"])
def test_rolling_preserves_the_existing_route_veto(ordinary_reason):
    baseline, _ = _episode(wide_relay=False, ordinary_reason=ordinary_reason)
    guarded, waits = _episode(wide_relay=True, ordinary_reason=ordinary_reason)

    assert not waits
    assert guarded == baseline


def test_rolling_preserves_a_verified_current_hook_window(monkeypatch):
    ref = _VISION.ref_player_x
    initial = _frame(1.0, 362, 910.0, 368)
    lamp = Chandelier(BBox(ref + 295, 252, ref + 441, 325), ref + 368, 325, 368)
    ts = replace(initial, perception=replace(initial.perception, chandeliers=(lamp,)), valid_chandeliers=(lamp,))
    forecast = CliffForecast(speed_px_s=760.0, speed_trusted=True, open_cliff=True, visible=(lamp,), observed_lamps=1)
    frame = _RouteFrame(ts, forecast, 0.025, 362.0, 910.0, (lamp,))

    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy="rolling", active=True)
    policy._state = "AIRBORNE"
    policy._grapple_release_t = 0.70
    monkeypatch.setattr(policy, "_observe_cliff_route", lambda *args: (frame, None))

    def unexpected_second_guess(*args):
        pytest.fail("rolling relay reconsidered a confirmed current hook")

    monkeypatch.setattr(policy._wide_relay, "consider", unexpected_second_guess)
    assert policy.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert policy.last_cliff_plan.reason == "hook_window_open"

    now, after_one = _ordinary_catch_outcomes(_Fit(lamp, 362.0, 910.0, 760.0, 0.025))
    assert now.outcome == "target_caught"
    assert after_one.outcome != "target_caught"


@pytest.mark.parametrize("strategy", ["route", "rolling"])
def test_221740_successful_second_hook_stays_on_frame_70(strategy):
    # Synthetic motion and outline samples around the observed successful
    # press. The later attachment falsifies a claw-tip-only miss test.
    samples = (
        (0.814, 259, -20.0, 682.6, (406, 234, 446, 259), (774, 251, 908, 332)),
        (0.832, 279, 365.5, 682.6, (413, 231, 454, 279), (761, 251, 908, 326)),
        (0.850, 288, 695.2, 682.6, (428, 251, 461, 288), (749, 251, 895, 324)),
        (0.875, 317, 976.4, 717.1, (425, 274, 473, 317), (724, 251, 870, 324)),
        (0.893, 330, 945.4, 717.1, (425, 295, 478, 330), (712, 251, 857, 324)),
        (0.912, 348, 1149.8, 717.1, (433, 322, 474, 348), (699, 251, 845, 319)),
    )

    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy=strategy, active=True)
    policy._state = "AIRBORNE"
    policy._grapple_release_t = 0.585
    policy._last_jump_start_t = -0.253
    policy._jump_release_t = -0.1625
    if policy._wide_relay is not None:
        shot = _frame(0.0, 390, -310.0, 241)
        policy._wide_relay.record_hook(shot, shot.valid_chandeliers[0], shot.vy_px_s, following=False)
        for index in range(1, 41):
            policy._wide_relay.observe(_frame(0.02 * index, 310, -450.0), holding=index < 30)
        assert policy._wide_relay._pulled_up

    ref = _VISION.ref_player_x
    for number, (t, feet, vy, scroll, body, outline) in enumerate(samples, start=66):
        ts = _frame(t, feet, vy)
        player = PlayerState(True, BBox(*body), feet, False, False)
        box = BBox(*outline)
        lamp = Chandelier(box, box.cx, box.y2, box.cx - ref)
        ts = replace(ts, vx_px_s=scroll, perception=replace(ts.perception, player=player, chandeliers=(lamp,)),
                     valid_chandeliers=(lamp,))
        action = policy.step(ts)
        if number < 70:
            assert action == ActionDecision(False, "AIRBORNE", "hold_none")
        elif number == 70:
            assert action == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
            assert policy.last_cliff_plan.reason == "keep_ordinary_hook"
        else:
            assert action == ActionDecision(True, "GRAPPLING", "grapple_hold")


@pytest.mark.parametrize("first_wait", ["history", "wide", "ordinary"])
def test_rolling_wait_limit_applies_only_to_history_and_wide_relay(monkeypatch, first_wait):
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy="rolling", active=True)
    policy._state = "AIRBORNE"
    policy._grapple_release_t = 0.55
    first = _frame(0.8, 400, 360.0, 240)
    next_frame = _frame(0.825, 410, 445.0, 221)

    def observe(ts, *args):
        forecast = CliffForecast(speed_px_s=760, speed_trusted=True, open_cliff=True, visible=ts.valid_chandeliers)
        return _RouteFrame(ts, forecast, 0.025, ts.eff_feet_y, ts.vy_px_s, ts.valid_chandeliers), None

    def ordinary_plan(frame, ordinary, ready_s):
        assert ordinary is frame.lamps[0]
        if first_wait == "ordinary":
            if frame.ts is first:
                return CliffPlan("wait", "relay", "hook_window_opens_after_wait"), None
            return CliffPlan("hook", "relay", "hook_window_open"), None
        if (frame.ts is first) == (first_wait == "history"):
            return CliffPlan("hook", "relay", "hook_window_open"), None
        return CliffPlan("baseline", "unknown", "no_verified_hook_window"), None

    history_calls, wide_calls = [], []

    def history_wait(frame, lamp, release_age):
        history_calls.append(frame.ts.t)
        return CliffPlan("wait", "relay", "historical_hook_wait")

    def wide_wait(ts, ordinary, released, *, can_defer):
        wide_calls.append((ts.t, can_defer))
        if can_defer:
            return "wait", ordinary, 0.025
        return None

    monkeypatch.setattr(policy, "_observe_cliff_route", observe)
    monkeypatch.setattr(policy._cliff_route, "air_plan", ordinary_plan)
    monkeypatch.setattr(policy._cliff_actions, "historical_hook_wait", history_wait)
    monkeypatch.setattr(policy._wide_relay, "consider", wide_wait)

    assert policy.step(first) == ActionDecision(False, "AIRBORNE", "hold_none")
    reason = {
        "history": "historical_hook_wait",
        "wide": "wide_relay_wait",
        "ordinary": "hook_window_opens_after_wait",
    }[first_wait]
    assert policy.last_cliff_plan.reason == reason and policy.last_cliff_plan.applied
    if first_wait == "ordinary":
        assert policy.step(next_frame) == ActionDecision(False, "AIRBORNE", "hold_none")
        assert policy.last_cliff_plan.reason == "historical_hook_wait" and policy.last_cliff_plan.applied
        assert policy._hook_wait_flight_t == policy._grapple_release_t
        assert history_calls == [next_frame.t]
        assert wide_calls == []
        return

    assert policy.step(next_frame) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    if first_wait == "history":
        assert history_calls == [first.t]
        assert wide_calls == [(next_frame.t, False)]
    else:
        assert history_calls == []
        assert wide_calls == [(first.t, True)]


def test_rolling_terminal_rescue_precedes_wide_relay(monkeypatch):
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy="rolling", active=True)
    policy._state = "AIRBORNE"
    policy._grapple_release_t = 0.55
    ts = _frame(0.8, 390, 400.0, 170)
    lamp = ts.valid_chandeliers[0]
    forecast = CliffForecast(speed_px_s=760.0, speed_trusted=True, bank_px=390, visible=(lamp,))
    frame = _RouteFrame(ts, forecast, 0.025, 390.0, 400.0, (lamp,))
    terminal = CliffPlan("baseline", "shore", "shore_margin_below_safe")
    rescue = CliffActionPlan((CliffAction("hook", 0.0, 0.0, lamp.dist_px),))

    monkeypatch.setattr(policy, "_observe_cliff_route", lambda *args: (frame, frame))
    monkeypatch.setattr(policy._cliff_route, "air_plan", lambda *args: (None, None))
    monkeypatch.setattr(policy._cliff_route, "landing_plan", lambda *args: (terminal, None))
    monkeypatch.setattr(
        policy._cliff_actions, "terminal_relay", lambda *args: (rescue, lamp, "rolling_terminal_relay"),
    )
    monkeypatch.setattr("coinrush.bot.policy._ray_intercepts_chandelier", lambda *args, **kwargs: False)

    def unexpected_wide_relay(*args, **kwargs):
        pytest.fail("wide relay reconsidered an existing terminal rescue")

    monkeypatch.setattr(policy._wide_relay, "consider", unexpected_wide_relay)
    assert policy.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert policy.last_cliff_plan.reason == "rolling_terminal_relay" and policy.last_cliff_plan.applied
    assert policy.last_cliff_action_plan == replace(rescue, applied=True)
