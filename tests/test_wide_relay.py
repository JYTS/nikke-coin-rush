from __future__ import annotations

import random
from dataclasses import replace

import pytest

from coinrush.bot.cliff_route import CliffPlan
from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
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
    proposal = relay.consider(current, None, 0.55)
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

    world = _SearchWorld(CliffCase("ordinary-window", 300, (0, 800), 50, 760, 230, lag_ms=22), random.Random(0))
    world._chandeliers = tuple(
        replace(item, y1=270, y2=345) if item.cid == 2 else item for item in world._chandeliers
    )
    world.world_x = world.bank_x - 230.0 - lamp.dist_px
    world.player_y = fit.feet
    world.player_vy = fit.vy
    world.on_ground = False
    world.grapples = 1
    world.hooks.append(Hook(world.tick(), "caught", world.tick(), 1))

    now, after_one = compare_relay_frames(world, 2, (fit.frame_s,) * 14)

    assert now.outcome == "target_caught"
    assert after_one.outcome != "target_caught"


@pytest.mark.parametrize("ordinary_reason", ["keep_ordinary_hook", "ordinary_hook_available"])
def test_rolling_preserves_the_existing_route_veto(ordinary_reason):
    baseline, _ = _episode(wide_relay=False, ordinary_reason=ordinary_reason)
    guarded, waits = _episode(wide_relay=True, ordinary_reason=ordinary_reason)

    assert not waits
    assert guarded == baseline
