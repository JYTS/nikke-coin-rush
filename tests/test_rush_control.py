from dataclasses import replace
from random import Random

import cv2
import pytest

from coinrush.bot import BotConfig, BotPolicy
from coinrush.bot.policy import ActionDecision
from coinrush.bot.run_stats import RunStats
from coinrush.vision import VisionDetector
from coinrush.vision.types import BBox, Chandelier, Collectible, FramePerception
from tests.test_bot_policy import _perc, _ts
from tests.test_vision import _blank_frame, _draw_hud


def _lamp(x: int, y: int, width: int = 146) -> Chandelier:
    return Chandelier(BBox(x, y, x + width, y + 78), x + width / 2, y + 78, x + width / 2 - 445)


def test_rush_waits_for_airborne_claw_intercept() -> None:
    policy = BotPolicy(BotConfig(), rng=Random(2))
    rising = _perc(feet_y=265.0, is_rush=True)
    policy.step(replace(_ts(1.00, rising, vx=774.4, grounded=False), vy_px_s=-640.0))

    # A one-frame spike during a somersault looks like an urgent fall, even
    # though the claw in the preceding pose will fly above the distant lamp.
    miss = _perc(feet_y=334.0, chandeliers=(_lamp(703, 252),), is_rush=True)
    assert not policy.step(replace(_ts(1.025, miss, vx=774.4, grounded=False), vy_px_s=1500.0)).desired_space_down
    hit = _perc(feet_y=343.0, chandeliers=(_lamp(572, 252),), is_rush=True)
    dropout = replace(hit, player=replace(hit.player, detected=False, bbox=None, feet_y=None))
    assert not policy.step(replace(_ts(1.10, dropout, grounded=False), eff_feet_y=343.0, vy_px_s=1054.0)).desired_space_down
    assert policy.step(replace(_ts(1.125, hit, vx=591.0, grounded=False), vy_px_s=1054.0)).reason == "grapple_chandelier"


def test_rush_ground_route_needs_a_reachable_lamp_or_gain_over_running() -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    ground_coin = Collectible("gold_coin", BBox(535, 476, 557, 491))
    high_coin = Collectible("gold_coin", BBox(535, 397, 557, 416))
    p = _perc(feet_y=529.0, is_rush=True, chandeliers=(_lamp(657, 550),))

    assert not policy.step(_ts(1.00, replace(p, collectibles=(ground_coin,)))).desired_space_down
    assert not policy.step(_ts(1.03, replace(p, collectibles=(high_coin,)), grounded=False)).desired_space_down
    assert policy.step(_ts(1.06, replace(p, collectibles=(high_coin,)))).reason == "jump_rush_coins"


def test_rush_timer_preserves_coin_hop_and_releases_active_claw_at_exit() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    policy = BotPolicy(cfg)
    p = _perc(feet_y=420.0, chandeliers=(_lamp(555, 252),), is_rush=True)
    ending = replace(p, rush_ending=True)
    assert not BotPolicy(cfg).step(_ts(1.00, ending, grounded=False)).desired_space_down
    assert policy.step(_ts(1.00, p, grounded=False)).reason == "grapple_chandelier"
    assert policy.step(_ts(1.03, ending, grounded=False)).reason == "grapple_hold"
    assert policy.step(_ts(1.06, replace(p, is_rush=False), grounded=False)) == ActionDecision(
        False, "IDLE", "rush_boundary_wait",
    )
    coin = Collectible("gold_coin", BBox(535, 397, 557, 416))
    next_rush = replace(_perc(feet_y=529.0, is_rush=True, collectibles=(coin,)), rush_ending=True)
    assert not policy.step(_ts(1.09, next_rush)).desired_space_down
    assert policy.step(_ts(1.12, next_rush)).reason == "jump_rush_coins"


@pytest.mark.parametrize(("blue_end", "timer_visible", "expected"), [(720, True, False), (508, True, True), (508, False, False)])
def test_rush_ending_requires_a_visible_drained_timer(blue_end: int, timer_visible: bool, expected: bool) -> None:
    frame = _blank_frame()
    _draw_hud(frame)
    cv2.rectangle(frame, (445, 62), (500, 118), (240, 200, 40), -1)
    if timer_visible:
        cv2.rectangle(frame, (500, 82), (790, 96), (22, 23, 26), -1)
        cv2.rectangle(frame, (500, 84), (blue_end, 92), (239, 126, 33), -1)
        cv2.rectangle(frame, (514, 98), (789, 103), (80, 100, 115), -1)

    p = VisionDetector().analyze(frame)
    assert p.is_rush and not p.is_transition
    assert p.rush_ending is expected


@pytest.mark.parametrize(("flash", "exit_rush", "whiffs"), [(False, False, 1), (True, False, 0), (False, True, 0)])
def test_rush_whiff_requires_evidence_within_one_scene(flash: bool, exit_rush: bool, whiffs: int) -> None:
    frame = _blank_frame()
    run = RunStats(BotConfig(), VisionDetector().config)
    run.start(0.0, True)
    air = _perc(feet_y=410.0, is_rush=True)
    floor = _perc(feet_y=530.0, is_rush=True)

    def observe(t: float, p: FramePerception, reason: str, down: bool) -> None:
        state = "GRAPPLING" if down else "IDLE"
        run.observe_playing(
            frame, _ts(t, p, grounded=p is not air), ActionDecision(down, state, reason),
            grab_ms=1.0, space_down=down, space_pressed=reason == "grapple_chandelier", input_interrupted=False,
        )

    observe(1.00, air, "grapple_chandelier", True)
    observe(1.26, floor, "grapple_hold", True)
    observe(1.29, replace(floor, is_rush=not exit_rush, is_transition=flash), "grapple_release", False)
    assert run.summary()["grapples"] == 1
    assert run.summary()["grapple_whiffs"] == whiffs
