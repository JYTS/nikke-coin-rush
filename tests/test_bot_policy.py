from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

from coinrush.bot import ActionDecision, BotConfig, BotPolicy, PerceptionTracker, TrackedState
from coinrush.bot.tracker import predict_ballistic_y
from coinrush.bot.eval import evaluate_bot_session
from coinrush.sim.physics import NoiseProfile, SimChandelier, SimObstacle, SimWorld, WorldConfig
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import (
    BBox,
    Chandelier,
    CliffSegment,
    Collectible,
    FramePerception,
    GameState,
    Obstacle,
    PlayerState,
)
from tests.test_vision_eval import _make_synthetic_session


def _perc(
    state: GameState = GameState.PLAYING,
    feet_y: float | None = 560.0,
    detected: bool = True,
    has_ground: bool = True,
    cliffs: tuple[CliffSegment, ...] = (),
    next_cliff_dist_px: float | None = None,
    obstacles: tuple[Obstacle, ...] = (),
    chandeliers: tuple[Chandelier, ...] = (),
    collectibles: tuple[Collectible, ...] = (),
    is_rush: bool = False,
    is_transition: bool = False,
) -> FramePerception:
    bbox = BBox(425, int((feet_y or 560) - 55), 465, int(feet_y or 560)) if detected and feet_y is not None else None
    return FramePerception(
        state=state,
        hp_ratio=0.8 if state == GameState.PLAYING else None,
        player=PlayerState(
            detected=detected,
            bbox=bbox,
            feet_y=feet_y,
            on_ground=has_ground and feet_y is not None and feet_y >= 548,
            shielded=False,
        ),
        has_ground_under_player=has_ground,
        cliffs=cliffs,
        next_cliff_dist_px=next_cliff_dist_px,
        obstacles=obstacles,
        chandeliers=chandeliers,
        collectibles=collectibles,
        infer_ms=1.0,
        is_rush=is_rush,
        is_transition=is_transition,
    )


def _ts(t: float, p: FramePerception, vx: float = 600.0, grounded: bool = True) -> TrackedState:
    return TrackedState(
        t=t,
        perception=p,
        vx_px_s=vx,
        eff_feet_y=p.player.feet_y,
        vy_px_s=0.0,
        grounded=grounded,
        valid_chandeliers=p.chandeliers,
    )


def test_policy_speed_adaptive_obstacle_and_cliff_jumps() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))

    # At vx=500 -> obs_trigger=125: table at 150px should NOT trigger yet
    ob_far = Obstacle(kind="table", bbox=BBox(595, 530, 640, 560), dist_px=150.0)
    d1 = policy.step(_ts(1.0, _perc(obstacles=(ob_far,)), vx=500.0))
    assert d1.desired_space_down is False

    # At vx=700 -> obs_trigger=175: same 150px table MUST trigger JUMP_TAP
    d2 = policy.step(_ts(1.03, _perc(obstacles=(ob_far,)), vx=700.0))
    assert d2.desired_space_down is True
    assert d2.state == "JUMP_TAP"
    assert d2.reason == "jump_obstacle"

    # Hold for tap_mean_ms (95ms), then release to AIRBORNE
    d3 = policy.step(_ts(1.08, _perc(feet_y=520.0, obstacles=(ob_far,)), vx=700.0, grounded=False))
    assert d3.desired_space_down is True
    d4 = policy.step(_ts(1.13, _perc(feet_y=450.0, obstacles=(ob_far,)), vx=700.0, grounded=False))
    assert d4.desired_space_down is False
    assert d4.state == "AIRBORNE"


def test_policy_grapple_wide_laser_interval_overlap_safety() -> None:
    cfg = BotConfig(enable_human_jitter=False, grapple_min_hold_s=0.25, grapple_travel_px=300.0)
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(1))

    # Jump at t=1.0, release at t=1.10
    ob = Obstacle(kind="laser", bbox=BBox(580, 540, 820, 550), dist_px=135.0)
    policy.step(_ts(1.0, _perc(obstacles=(ob,)), vx=600.0))
    policy.step(_ts(1.10, _perc(feet_y=450.0, obstacles=(ob,)), vx=600.0, grounded=False))

    # Airborne at t=1.22 (0.12s after release >= 0.105s), chandelier in [165, 255] with laser ahead -> enter GRAPPLING
    ch = Chandelier(bbox=BBox(600, 210, 700, 290), anchor_x=650.0, anchor_y=290.0, dist_px=205.0)
    d_grp = policy.step(_ts(1.22, _perc(feet_y=410.0, obstacles=(ob,), chandeliers=(ch,)), vx=600.0, grounded=False))
    assert d_grp.desired_space_down is True
    assert d_grp.state == "GRAPPLING"

    # At t=1.74 (hold_elapsed=0.52 >= target_hold=0.50), wide laser spans x1=360..x2=560
    # Left edge dist_px is -85 (< -40!), yet interval overlaps [-40, +90] -> MUST NOT release!
    wide_laser = Obstacle(kind="laser", bbox=BBox(360, 540, 560, 550), dist_px=-85.0)
    d_hold = policy.step(_ts(1.74, _perc(feet_y=300.0, obstacles=(wide_laser,)), vx=600.0, grounded=False))
    assert d_hold.desired_space_down is True
    assert d_hold.state == "GRAPPLING"

    # Once wide laser passes behind (-90..-50, outside [-40, +90]) -> safe_below is True -> release!
    passed_laser = Obstacle(kind="laser", bbox=BBox(350, 540, 400, 550), dist_px=-95.0)
    d_rel = policy.step(_ts(1.76, _perc(feet_y=300.0, obstacles=(passed_laser,)), vx=600.0, grounded=False))
    assert d_rel.desired_space_down is False
    assert d_rel.reason == "grapple_release"


def test_policy_chandelier_approach_and_elevated_pickup_gates() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(2))

    # Chandelier at 300px with laser ahead (at 240px, outside obs_trigger=150px) -> jump_for_chandelier
    ch = Chandelier(bbox=BBox(695, 210, 795, 290), anchor_x=745.0, anchor_y=290.0, dist_px=300.0)
    laser_ahead = Obstacle(kind="laser", bbox=BBox(685, 540, 820, 550), dist_px=240.0)
    d_ch = policy.step(_ts(1.0, _perc(obstacles=(laser_ahead,), chandeliers=(ch,)), vx=560.0))
    assert d_ch.desired_space_down is True
    assert d_ch.reason == "jump_for_chandelier"

    # Ground-level shield (cy=530 >= 485) must NOT trigger jump_pickup
    policy.reset()
    low_shield = Collectible(kind="shield", bbox=BBox(530, 515, 560, 545))
    assert policy.step(_ts(2.0, _perc(collectibles=(low_shield,)), vx=560.0)).desired_space_down is False

    # Elevated shield (cy=400 < 485) with clear path ahead triggers jump_pickup
    high_shield = Collectible(kind="shield", bbox=BBox(530, 385, 560, 415))
    d_pick = policy.step(_ts(2.1, _perc(collectibles=(high_shield,)), vx=560.0))
    assert d_pick.desired_space_down is True
    assert d_pick.reason == "jump_pickup"

    # Non-PLAYING state immediately releases and resets
    d_stop = policy.step(_ts(2.12, _perc(state=GameState.SETTLEMENT, feet_y=None, detected=False), vx=560.0))
    assert d_stop.desired_space_down is False
    assert d_stop.state == "IDLE"


def test_tracker_vx_ema_dropout_bridge_and_false_chandelier_filter() -> None:
    cfg = BotConfig(default_vx_px_s=560.0, vx_ema_alpha=0.5)
    tracker = PerceptionTracker(cfg, VisionConfig())

    # Two frames 0.05s apart with a chandelier moving 35px -> implied vx = 700 px/s
    ch1 = Chandelier(bbox=BBox(700, 210, 790, 290), anchor_x=745.0, anchor_y=290.0, dist_px=300.0)
    ch2 = Chandelier(bbox=BBox(665, 210, 755, 290), anchor_x=710.0, anchor_y=290.0, dist_px=265.0)
    tracker.update(1.00, _perc(feet_y=560.0, chandeliers=(ch1,)))
    ts2 = tracker.update(1.05, _perc(feet_y=320.0, chandeliers=(ch2,)))
    assert ts2.vx_px_s == pytest.approx(630.0)  # 0.5*560 + 0.5*700
    assert ts2.grounded is False

    # 1-frame airborne player dropout uses ballistic prediction rather than freezing,
    # while false chandelier near high Ade is still filtered
    false_ch = Chandelier(bbox=BBox(420, 220, 490, 295), anchor_x=455.0, anchor_y=295.0, dist_px=10.0)
    ts3 = tracker.update(1.08, _perc(feet_y=None, detected=False, chandeliers=(false_ch,)))
    assert ts3.eff_feet_y == pytest.approx(321.53)
    assert ts3.vy_px_s == pytest.approx(102.0)
    assert ts3.valid_chandeliers == ()


def test_bot_eval_on_synthetic_session(tmp_path: Path) -> None:
    sdir = _make_synthetic_session(tmp_path)
    rep = evaluate_bot_session(sdir, BotConfig(enable_human_jitter=False), VisionConfig(), seed=0)
    assert rep.playing_fg_frames == 1
    assert rep.spurious_non_playing_presses == 0


def test_policy_cliff_edge_and_grapple_release_branches() -> None:
    cfg = BotConfig(
        enable_human_jitter=False,
        grapple_min_hold_s=0.25,
        grapple_max_hold_s=0.80,
        grapple_travel_px=300.0,
        grapple_ceiling_y=240.0,
    )
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(3))

    # Cliff jump trigger (0.105 * 600 = 63; 90px at vx=760 does NOT trigger prematurely)
    assert policy.step(_ts(0.95, _perc(next_cliff_dist_px=90.0), vx=760.0)).desired_space_down is False
    d_cliff = policy.step(_ts(1.0, _perc(next_cliff_dist_px=60.0), vx=600.0))
    assert d_cliff.desired_space_down is True
    assert d_cliff.reason == "jump_cliff"

    # Emergency edge jump when ground disappears under feet
    policy.reset()
    d_edge = policy.step(_ts(2.0, _perc(feet_y=540.0, has_ground=False), vx=600.0, grounded=False))
    assert d_edge.desired_space_down is True
    assert d_edge.reason == "jump_edge"

    # Unconditional cap release (target_hold_s + 0.15 = 0.65s) even when laser is still below
    policy.reset()
    ch = Chandelier(bbox=BBox(600, 210, 700, 290), anchor_x=650.0, anchor_y=290.0, dist_px=205.0)
    laser = Obstacle(kind="laser", bbox=BBox(400, 540, 600, 550), dist_px=-45.0)
    policy.step(_ts(3.0, _perc(obstacles=(laser,)), vx=600.0))
    policy.step(_ts(3.10, _perc(feet_y=450.0, obstacles=(laser,)), vx=600.0, grounded=False))
    d_g = policy.step(_ts(3.22, _perc(feet_y=410.0, obstacles=(laser,), chandeliers=(ch,)), vx=600.0, grounded=False))
    assert d_g.state == "GRAPPLING"
    d_cap = policy.step(_ts(3.89, _perc(feet_y=300.0, obstacles=(laser,)), vx=600.0, grounded=False))
    assert d_cap.desired_space_down is False
    assert d_cap.reason == "grapple_release"

    # Ceiling guard requires hold >= 0.45s and no high collectibles ahead
    policy.reset()
    policy.step(_ts(4.0, _perc(obstacles=(laser,)), vx=600.0))
    policy.step(_ts(4.10, _perc(feet_y=450.0, obstacles=(laser,)), vx=600.0, grounded=False))
    policy.step(_ts(4.22, _perc(feet_y=410.0, obstacles=(laser,), chandeliers=(ch,)), vx=600.0, grounded=False))
    # At t=4.49 (0.27s < 0.45s) -> still GRAPPLING
    d_early = policy.step(_ts(4.49, _perc(feet_y=220.0, has_ground=True), vx=600.0, grounded=False))
    assert d_early.desired_space_down is True
    assert d_early.state == "GRAPPLING"
    # At t=4.69 (0.47s >= 0.45s) with high coin ahead -> still GRAPPLING
    high_coin = Collectible(kind="gold_coin", bbox=BBox(520, 300, 550, 330))
    d_coin = policy.step(_ts(4.69, _perc(feet_y=220.0, has_ground=True, collectibles=(high_coin,)), vx=600.0, grounded=False))
    assert d_coin.desired_space_down is True
    assert d_coin.state == "GRAPPLING"
    # Once high coin is collected -> ceiling guard releases!
    d_ceil = policy.step(_ts(4.71, _perc(feet_y=220.0, has_ground=True), vx=600.0, grounded=False))
    assert d_ceil.desired_space_down is False
    assert d_ceil.reason == "grapple_release"


def test_tracker_dropout_expiry_and_matched_prior_chandelier_retention() -> None:
    cfg = BotConfig(default_vx_px_s=600.0)
    tracker = PerceptionTracker(cfg, VisionConfig())

    # Previously tracked chandelier moving smoothly into dist_px < 90 while Ade is high (< 365)
    ch_a = Chandelier(bbox=BBox(540, 210, 630, 290), anchor_x=585.0, anchor_y=290.0, dist_px=140.0)
    ch_b = Chandelier(bbox=BBox(510, 210, 600, 290), anchor_x=555.0, anchor_y=290.0, dist_px=110.0)
    ch_c = Chandelier(bbox=BBox(480, 210, 570, 290), anchor_x=525.0, anchor_y=290.0, dist_px=80.0)
    tracker.update(1.00, _perc(feet_y=420.0, chandeliers=(ch_a,)))
    tracker.update(1.05, _perc(feet_y=390.0, chandeliers=(ch_b,)))
    ts_c = tracker.update(1.10, _perc(feet_y=320.0, chandeliers=(ch_c,)))
    assert len(ts_c.valid_chandeliers) == 1  # retained via motion-predicted prior!

    # Dropout > 0.15s expires bridge -> eff_feet_y becomes None
    ts_exp = tracker.update(1.30, _perc(feet_y=None, detected=False))
    assert ts_exp.eff_feet_y is None


def test_tracker_preserves_vx_across_transition_and_policy_waits() -> None:
    cfg = BotConfig(default_vx_px_s=560.0, vx_ema_alpha=0.5, enable_human_jitter=False)
    tracker = PerceptionTracker(cfg, VisionConfig())
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))

    ch1 = Chandelier(bbox=BBox(700, 210, 790, 290), anchor_x=745.0, anchor_y=290.0, dist_px=300.0)
    ch2 = Chandelier(bbox=BBox(665, 210, 755, 290), anchor_x=710.0, anchor_y=290.0, dist_px=265.0)
    tracker.update(1.00, _perc(feet_y=560.0, chandeliers=(ch1,)))
    ts2 = tracker.update(1.05, _perc(feet_y=560.0, chandeliers=(ch2,)))
    assert ts2.vx_px_s == pytest.approx(630.0)

    # Transition frame keeps vx=630.0 intact while policy releases keys with transition_wait
    ts_tr = tracker.update(1.10, _perc(feet_y=None, detected=False, is_transition=True))
    assert ts_tr.vx_px_s == pytest.approx(630.0)
    dec_tr = policy.step(ts_tr)
    assert dec_tr.desired_space_down is False
    assert dec_tr.reason == "transition_wait"


def test_policy_speed_adaptive_grapple_and_chained_handoff() -> None:
    cfg = BotConfig(
        enable_human_jitter=False,
        default_vx_px_s=560.0,
        grapple_min_dist_px=165.0,
        grapple_max_dist_px=285.0,
        grapple_vx_lead_s=0.14,
        grapple_min_hold_s=0.20,
        grapple_travel_px=280.0,
    )
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(4))

    # Jump at t=1.0, release at t=1.10
    laser = Obstacle(kind="laser", bbox=BBox(540, 540, 820, 550), dist_px=95.0)
    policy.step(_ts(1.0, _perc(obstacles=(laser,)), vx=700.0))
    policy.step(_ts(1.10, _perc(feet_y=450.0, obstacles=(laser,)), vx=700.0, grounded=False))

    # At vx=700 -> eff_grapple_max = 285 + 140*0.14 = 304.6 -> chandelier at 300px catches!
    ch1 = Chandelier(bbox=BBox(695, 210, 795, 290), anchor_x=745.0, anchor_y=290.0, dist_px=300.0)
    d_grp = policy.step(_ts(1.22, _perc(feet_y=420.0, obstacles=(laser,), chandeliers=(ch1,)), vx=700.0, grounded=False))
    assert d_grp.state == "GRAPPLING"

    # At t=1.63 (hold_elapsed=0.41 >= target_hold=280/700=0.40), laser is STILL below,
    # ch1 has passed (-50px), and a distant ch_far at 450px (> eff_grapple_max + cooldown*vx = 409.6)
    # must NOT trigger early handoff while unsafe below!
    laser_below = Obstacle(kind="laser", bbox=BBox(400, 540, 620, 550), dist_px=-45.0)
    ch1_past = Chandelier(bbox=BBox(350, 210, 440, 290), anchor_x=395.0, anchor_y=290.0, dist_px=-50.0)
    ch_far = Chandelier(bbox=BBox(845, 210, 945, 290), anchor_x=895.0, anchor_y=290.0, dist_px=450.0)
    d_hold = policy.step(
        _ts(1.63, _perc(feet_y=300.0, obstacles=(laser_below,), chandeliers=(ch1_past, ch_far)), vx=700.0, grounded=False)
    )
    assert d_hold.desired_space_down is True
    assert d_hold.state == "GRAPPLING"

    # Once ch2 is within handoff range (+270px in [165, 409.6]) -> early chained handoff release!
    ch2_next = Chandelier(bbox=BBox(665, 210, 765, 290), anchor_x=715.0, anchor_y=290.0, dist_px=270.0)
    d_rel = policy.step(
        _ts(1.64, _perc(feet_y=300.0, obstacles=(laser_below,), chandeliers=(ch1_past, ch2_next)), vx=700.0, grounded=False)
    )
    assert d_rel.desired_space_down is False
    assert d_rel.reason == "grapple_release"


def test_policy_rush_mode_chandelier_and_coin_harvesting() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(5))

    # 1. RUSH chandelier approach from ground
    ch = Chandelier(bbox=BBox(680, 210, 780, 290), anchor_x=730.0, anchor_y=290.0, dist_px=285.0)
    d_ch = policy.step(_ts(1.0, _perc(chandeliers=(ch,), is_rush=True), vx=600.0))
    assert d_ch.desired_space_down is True
    assert d_ch.reason == "jump_rush_chandelier"

    # Release tap & catch in mid-air even with 0 obstacles/cliffs/coins (0.12s after release >= 0.105s)
    policy.step(_ts(1.12, _perc(feet_y=450.0, chandeliers=(ch,), is_rush=True), vx=600.0, grounded=False))
    ch_mid = Chandelier(bbox=BBox(600, 210, 700, 290), anchor_x=650.0, anchor_y=290.0, dist_px=205.0)
    d_grp = policy.step(_ts(1.24, _perc(feet_y=420.0, chandeliers=(ch_mid,), is_rush=True), vx=600.0, grounded=False))
    assert d_grp.state == "GRAPPLING"

    # 2. RUSH elevated coins hop when no chandelier is in range
    policy.reset()
    coin = Collectible(kind="gold_coin", bbox=BBox(540, 390, 570, 420))
    d_coin = policy.step(_ts(2.0, _perc(collectibles=(coin,), is_rush=True), vx=600.0))
    assert d_coin.desired_space_down is True
    assert d_coin.reason == "jump_rush_coins"


def test_tracker_glitch_rejection_two_frame_landing_and_vy_reset() -> None:
    cfg = BotConfig(default_vx_px_s=600.0)
    tracker = PerceptionTracker(cfg, VisionConfig())

    # Jump into airborne
    tracker.update(1.00, _perc(feet_y=560.0))
    ts1 = tracker.update(1.03, _perc(feet_y=450.0))
    assert ts1.grounded is False

    # 1-frame downward glitch (450 -> 562 while vy < 600) MUST be rejected & not spike vy
    ts_glitch = tracker.update(1.06, _perc(feet_y=562.0))
    assert ts_glitch.eff_feet_y == pytest.approx(450.0)
    assert ts_glitch.grounded is False
    assert ts_glitch.vy_px_s == pytest.approx(0.0)

    # Real landing requires 2 consecutive grounded frames (1st frame: False, 2nd frame: True)
    ts_rise = tracker.update(1.09, _perc(feet_y=480.0))
    assert ts_rise.vy_px_s > 0.0
    ts_l1 = tracker.update(1.12, _perc(feet_y=558.0))
    assert ts_l1.grounded is False
    ts_l2 = tracker.update(1.15, _perc(feet_y=560.0))
    assert ts_l2.grounded is True
    assert ts_l2.vy_px_s == pytest.approx(0.0)

    # Airborne vy_ema resets to 0.0 when dropout expires (> 0.15s)
    tracker.update(1.20, _perc(feet_y=400.0))
    tracker.update(1.23, _perc(feet_y=430.0))
    ts_air = tracker.update(1.26, _perc(feet_y=460.0))
    assert ts_air.vy_px_s > 0.0
    ts_exp = tracker.update(1.50, _perc(feet_y=None, detected=False))
    assert ts_exp.eff_feet_y is None
    assert ts_exp.vy_px_s == pytest.approx(0.0)


def test_policy_over_laser_airborne_guard_fall_lead_blueprint_and_safe_coins() -> None:
    cfg = BotConfig(
        enable_human_jitter=False,
        grapple_max_dist_px=250.0,
        grapple_vx_lead_s=0.0,
        grapple_vy_lead_s=0.065,
    )
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(6))

    # 1. AIRBORNE over a laser [-30, 50]: even if grounded=True, must NOT fire JUMP_TAP
    laser = Obstacle(kind="laser", bbox=BBox(420, 540, 620, 550), dist_px=-25.0)
    policy.step(_ts(1.00, _perc(obstacles=(laser,)), vx=600.0))
    policy.step(_ts(1.10, _perc(feet_y=450.0, obstacles=(laser,)), vx=600.0, grounded=False))
    d_over = policy.step(_ts(1.25, _perc(feet_y=520.0, obstacles=(laser,)), vx=600.0, grounded=True))
    assert d_over.desired_space_down is False
    assert d_over.state == "AIRBORNE"

    # 2. 2D 45-degree grapple ray model:
    #    - High-altitude slow fall (y=340, vy=0, dist=255) rejects to prevent early LEFT whiff
    #    - Mid-air falling into ray (y=375, vy=650, dist=255) catches cleanly
    #    - High-speed early catch (vx=852, y=380, vy=706, dist=353) fires BEFORE deep fall
    ch_2d = Chandelier(bbox=BBox(650, 252, 796, 325), anchor_x=723.0, anchor_y=325.0, dist_px=255.0)
    d_high = policy.step(
        TrackedState(1.28, _perc(feet_y=340.0, obstacles=(laser,), chandeliers=(ch_2d,)), 700.0, 340.0, 0.0, False, (ch_2d,))
    )
    assert d_high.desired_space_down is False
    d_fall = policy.step(
        TrackedState(1.31, _perc(feet_y=375.0, obstacles=(laser,), chandeliers=(ch_2d,)), 700.0, 375.0, 650.0, False, (ch_2d,))
    )
    assert d_fall.desired_space_down is True
    assert d_fall.reason == "grapple_chandelier"

    policy.reset()
    policy.step(_ts(1.50, _perc(obstacles=(laser,)), vx=852.0))
    policy.step(_ts(1.60, _perc(feet_y=450.0, obstacles=(laser,)), vx=852.0, grounded=False))
    ch_fast = Chandelier(bbox=BBox(725, 252, 871, 325), anchor_x=798.0, anchor_y=325.0, dist_px=353.0)
    # 1) 0.084s right after tap_release with noisy vy=-16 must NOT fire at dist=328 (worth=True via laser)
    ch_post_jump = Chandelier(bbox=BBox(700, 252, 846, 320), anchor_x=773.0, anchor_y=320.0, dist_px=328.0)
    d_post_jump = policy.step(
        TrackedState(1.684, _perc(feet_y=476.7, has_ground=False, obstacles=(laser,), chandeliers=(ch_post_jump,)), 670.1, 476.7, -16.2, False, (ch_post_jump,))
    )
    assert d_post_jump.desired_space_down is False
    # 2) Independent dt < 0.14 guard: even when vy=706 >= 450 and ray hits, dist=353 stays blocked before 0.14s
    d_early_dt = policy.step(
        TrackedState(1.684, _perc(feet_y=380.0, obstacles=(laser,), chandeliers=(ch_fast,)), 852.0, 380.0, 706.0, False, (ch_fast,))
    )
    assert d_early_dt.desired_space_down is False
    # 3) Independent vy < 450 guard: even at dt=0.16 >= 0.14 when ray hits, vy=200 < 450 stays blocked at dist=328
    d_slow_vy = policy.step(
        TrackedState(1.76, _perc(feet_y=476.7, has_ground=False, obstacles=(laser,), chandeliers=(ch_post_jump,)), 670.1, 476.7, 200.0, False, (ch_post_jump,))
    )
    assert d_slow_vy.desired_space_down is False
    # 4) Both dt >= 0.14 and vy >= 450 satisfied: ray_hi extension fires early at dist=353
    d_fast = policy.step(
        TrackedState(1.76, _perc(feet_y=380.0, obstacles=(laser,), chandeliers=(ch_fast,)), 852.0, 380.0, 706.0, False, (ch_fast,))
    )
    assert d_fast.desired_space_down is True
    assert d_fast.reason == "grapple_chandelier"

    # Fast-fall within C15 [lo_ch, hi_ch] (y=376, vy=1212, dist=301) must fire immediately without 380px veto
    policy.reset()
    policy.step(_ts(1.78, _perc(next_cliff_dist_px=60.0), vx=742.4))
    policy.step(_ts(1.88, _perc(feet_y=450.0, has_ground=False), vx=742.4, grounded=False))
    cliff_high = CliffSegment(x1=360, x2=900)
    ch_ff = Chandelier(bbox=BBox(673, 252, 819, 324), anchor_x=746.0, anchor_y=324.0, dist_px=301.0)
    d_ff = policy.step(
        TrackedState(2.04, _perc(feet_y=376.0, has_ground=False, cliffs=(cliff_high,), chandeliers=(ch_ff,)), 742.4, 376.0, 1212.0, False, (ch_ff,))
    )
    assert d_ff.desired_space_down is True
    assert d_ff.reason == "grapple_chandelier"

    # High-altitude open cliff (y=330, vy=0, has_ground=False) must NOT bypass 2D ray via emergency fallback
    policy.reset()
    policy.step(_ts(1.80, _perc(next_cliff_dist_px=60.0), vx=700.0))
    policy.step(_ts(1.90, _perc(feet_y=400.0, has_ground=False), vx=700.0, grounded=False))
    ch_early = Chandelier(bbox=BBox(635, 252, 781, 325), anchor_x=708.0, anchor_y=325.0, dist_px=240.0)
    d_cliff_high = policy.step(
        TrackedState(1.98, _perc(feet_y=330.0, has_ground=False, cliffs=(cliff_high,), chandeliers=(ch_early,)), 700.0, 330.0, 0.0, False, (ch_early,))
    )
    assert d_cliff_high.desired_space_down is False

    # 3. Blueprint and a positive safe gold route still trigger a tap
    policy.reset()
    bp = Collectible(kind="blueprint", bbox=BBox(530, 390, 552, 415))
    d_bp = policy.step(_ts(2.0, _perc(collectibles=(bp,)), vx=600.0))
    assert d_bp.desired_space_down is True
    assert d_bp.reason == "jump_pickup"

    policy.reset()
    c1 = Collectible(kind="gold_coin", bbox=BBox(515, 420, 545, 450))
    c2 = Collectible(kind="gold_coin", bbox=BBox(555, 420, 585, 450))
    d_sc = policy.step(_ts(3.0, _perc(collectibles=(c1, c2)), vx=600.0))
    assert d_sc.desired_space_down is True
    assert d_sc.reason == "jump_safe_coins"

    # Blocked if cliff/obstacle/chandelier is ahead or ground missing under player
    policy.reset()
    ch_block = Chandelier(bbox=BBox(685, 210, 785, 290), anchor_x=735.0, anchor_y=290.0, dist_px=290.0)
    assert policy.step(_ts(4.0, _perc(has_ground=False, collectibles=(c1, c2)), vx=600.0)).reason != "jump_safe_coins"
    assert policy.step(_ts(4.1, _perc(collectibles=(c1, c2), chandeliers=(ch_block,)), vx=600.0)).reason != "jump_safe_coins"


def test_policy_c12_hit_launched_and_ground_abort_and_jump_guards() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(7))

    # 1. hit_launched releases unconditionally over a cliff once launched (hold >= 0.48s, y < 290)
    cliff = CliffSegment(x1=360, x2=900)
    ch1 = Chandelier(bbox=BBox(600, 210, 700, 290), anchor_x=650.0, anchor_y=290.0, dist_px=205.0)
    policy.step(_ts(1.00, _perc(next_cliff_dist_px=60.0), vx=600.0))
    policy.step(_ts(1.10, _perc(feet_y=450.0, has_ground=False, cliffs=(cliff,)), vx=600.0, grounded=False))
    d_g = policy.step(
        _ts(1.22, _perc(feet_y=410.0, has_ground=False, cliffs=(cliff,), chandeliers=(ch1,)), vx=600.0, grounded=False)
    )
    assert d_g.state == "GRAPPLING"

    # At hold=0.50s (t=1.72), Ade launched to y=275 over cliff -> hit_launched releases to AIRBORNE
    d_launch = policy.step(
        TrackedState(1.72, _perc(feet_y=275.0, has_ground=False, cliffs=(cliff,)), 600.0, 275.0, -900.0, False, ())
    )
    assert d_launch.desired_space_down is False
    assert d_launch.state == "AIRBORNE"
    assert d_launch.reason == "grapple_release"

    # After 0.09s cooldown (t=1.82), fast-falling Ade can catch Chandelier #2 cleanly
    ch2 = Chandelier(bbox=BBox(690, 210, 790, 290), anchor_x=740.0, anchor_y=290.0, dist_px=295.0)
    d_regrab = policy.step(
        TrackedState(1.82, _perc(feet_y=390.0, has_ground=False, cliffs=(cliff,), chandeliers=(ch2,)), 600.0, 390.0, 1100.0, False, (ch2,))
    )
    assert d_regrab.desired_space_down is True
    assert d_regrab.reason == "grapple_chandelier"

    # 2. hit_ground_abort immediately transitions GRAPPLING -> IDLE on landing and blocks opportunistic jumps for 0.22s
    policy.reset()
    policy.step(_ts(2.00, _perc(next_cliff_dist_px=60.0), vx=600.0))
    policy.step(_ts(2.10, _perc(feet_y=450.0, has_ground=False, cliffs=(cliff,)), vx=600.0, grounded=False))
    d_g2 = policy.step(_ts(2.22, _perc(feet_y=410.0, has_ground=False, cliffs=(cliff,), chandeliers=(ch1,)), vx=600.0, grounded=False))
    assert d_g2.state == "GRAPPLING"
    d_abort = policy.step(_ts(2.49, _perc(feet_y=558.0, has_ground=True), vx=600.0, grounded=True))
    assert d_abort.desired_space_down is False
    assert d_abort.state == "IDLE"
    assert d_abort.reason == "grapple_release"

    c1 = Collectible(kind="gold_coin", bbox=BBox(515, 420, 545, 450))
    c2 = Collectible(kind="gold_coin", bbox=BBox(555, 420, 585, 450))
    # At t=2.59 (0.10s < 0.22s after landing), safe-coin jump is blocked
    d_wait = policy.step(_ts(2.59, _perc(collectibles=(c1, c2)), vx=600.0, grounded=True))
    assert d_wait.desired_space_down is False
    # Survival obstacle jump remains instant even within 0.22s
    ob = Obstacle(kind="table", bbox=BBox(540, 530, 585, 560), dist_px=95.0)
    d_surv = policy.step(_ts(2.60, _perc(obstacles=(ob,), collectibles=(c1, c2)), vx=600.0, grounded=True))
    assert d_surv.desired_space_down is True
    assert d_surv.reason == "jump_obstacle"

    # 3. Unreachable ceiling collectibles (cy < 345) must not trigger jump_safe_coins or jump_pickup
    policy.reset()
    ceil1 = Collectible(kind="gold_coin", bbox=BBox(515, 220, 545, 250))
    ceil2 = Collectible(kind="gold_coin", bbox=BBox(555, 250, 585, 280))
    ceil_bp = Collectible(kind="blueprint", bbox=BBox(530, 260, 552, 285))
    assert policy.step(_ts(3.00, _perc(collectibles=(ceil1, ceil2)), vx=600.0)).desired_space_down is False
    assert policy.step(_ts(3.10, _perc(collectibles=(ceil_bp,)), vx=600.0)).desired_space_down is False

    # 4. jump_rush_coins yields when chandelier is in [120, 420] and waits 0.10s after landing
    policy.reset()
    rush_coin = Collectible(kind="gold_coin", bbox=BBox(520, 410, 550, 440))
    ch_rush = Chandelier(bbox=BBox(795, 210, 895, 290), anchor_x=845.0, anchor_y=290.0, dist_px=400.0)
    assert policy.step(_ts(4.00, _perc(collectibles=(rush_coin,), chandeliers=(ch_rush,), is_rush=True), vx=600.0)).desired_space_down is False
    ch_rush_far = Chandelier(bbox=BBox(845, 210, 945, 290), anchor_x=895.0, anchor_y=290.0, dist_px=450.0)
    policy._last_land_t = 4.05
    assert policy.step(_ts(4.10, _perc(collectibles=(rush_coin,), chandeliers=(ch_rush_far,), is_rush=True), vx=600.0)).desired_space_down is False
    assert policy.step(_ts(4.16, _perc(collectibles=(rush_coin,), chandeliers=(ch_rush_far,), is_rush=True), vx=600.0)).reason == "jump_rush_coins"

    # 5. hit_ground_abort over a laser stays AIRBORNE and does not fire JUMP_TAP on next tick
    policy.reset()
    laser = Obstacle(kind="laser", bbox=BBox(420, 540, 620, 550), dist_px=-25.0)
    policy.step(_ts(5.00, _perc(next_cliff_dist_px=60.0), vx=600.0))
    policy.step(_ts(5.10, _perc(feet_y=450.0, has_ground=False, cliffs=(cliff,)), vx=600.0, grounded=False))
    policy.step(_ts(5.22, _perc(feet_y=410.0, has_ground=False, cliffs=(cliff,), chandeliers=(ch1,)), vx=600.0, grounded=False))
    d_laser_abort = policy.step(_ts(5.49, _perc(feet_y=525.0, has_ground=True, obstacles=(laser,)), vx=600.0, grounded=True))
    assert d_laser_abort.desired_space_down is False
    assert d_laser_abort.state == "AIRBORNE"
    d_next = policy.step(_ts(5.52, _perc(feet_y=530.0, has_ground=True, obstacles=(laser,)), vx=600.0, grounded=True))
    assert d_next.desired_space_down is False
    assert d_next.state == "AIRBORNE"

    # 6. Open-cliff emergency grapple fires down to y=555 when has_ground=False, but rejects y=530 when has_ground=True
    policy.reset()
    ch_open = Chandelier(bbox=BBox(645, 210, 745, 290), anchor_x=695.0, anchor_y=290.0, dist_px=250.0)
    bp_worth = Collectible(kind="blueprint", bbox=BBox(600, 390, 622, 415))
    # Enter AIRBORNE first via a jump so Step 4 (Airborne grapple check) is evaluated cleanly
    policy.step(_ts(5.80, _perc(next_cliff_dist_px=60.0), vx=700.0))
    policy.step(_ts(5.90, _perc(feet_y=450.0, has_ground=True), vx=700.0, grounded=False))
    assert (
        policy.step(
            TrackedState(6.02, _perc(feet_y=530.0, has_ground=True, collectibles=(bp_worth,), chandeliers=(ch_open,)), 700.0, 530.0, 600.0, False, (ch_open,))
        ).desired_space_down
        is False
    )
    d_open = policy.step(
        TrackedState(6.03, _perc(feet_y=530.0, has_ground=False, cliffs=(cliff,), chandeliers=(ch_open,)), 700.0, 530.0, 600.0, False, (ch_open,))
    )
    assert d_open.desired_space_down is True
    assert d_open.reason == "grapple_chandelier"

    # 7. hit_post_apex_fall releases early when Ade is falling past apex after >= grapple_min_hold_s
    policy.reset()
    policy.step(_ts(7.00, _perc(next_cliff_dist_px=60.0), vx=840.0))
    policy.step(_ts(7.10, _perc(feet_y=360.0, has_ground=False, cliffs=(cliff,)), vx=840.0, grounded=False))
    ch_high = Chandelier(bbox=BBox(600, 210, 700, 290), anchor_x=650.0, anchor_y=290.0, dist_px=205.0)
    d_gh = policy.step(_ts(7.22, _perc(feet_y=375.0, has_ground=False, cliffs=(cliff,), chandeliers=(ch_high,)), vx=840.0, grounded=False))
    assert d_gh.state == "GRAPPLING"
    # At hold=0.28s (t=7.50), Ade reached ceiling and is now falling (y=310, vy=+650) -> early release!
    d_fall_rel = policy.step(
        TrackedState(7.50, _perc(feet_y=310.0, has_ground=False, cliffs=(cliff,)), 840.0, 310.0, 650.0, False, ())
    )
    assert d_fall_rel.desired_space_down is False
    assert d_fall_rel.state == "AIRBORNE"
    assert d_fall_rel.reason == "grapple_release"

    # 8. Negative dist jitter must not shrink air_grapple_max during fast-fall or open-cliff catches
    class _MinRng(random.Random):
        def uniform(self, a: float, b: float) -> float:
            return a

    jit_cfg = BotConfig(
        enable_human_jitter=True,
        dist_jitter_px=8.0,
        grapple_vy_lead_s=0.11,
        tap_mean_ms=95.0,
        tap_min_ms=95.0,
        tap_max_ms=95.0,
        tap_sd_ms=0.0,
    )
    jit_policy = BotPolicy(jit_cfg, ref_player_x=445, rng=_MinRng(0))
    jit_policy.step(_ts(8.00, _perc(next_cliff_dist_px=60.0), vx=840.0))
    d_tap_rel = jit_policy.step(_ts(8.10, _perc(feet_y=450.0, has_ground=False, cliffs=(cliff,)), vx=840.0, grounded=False))
    assert d_tap_rel.reason == "tap_release"
    # vy=1026 -> air_grapple_max = 250 + 626*0.11 = 318.86; with dj=-8, unguarded hi_ch=310.86 would miss 315!
    ch_edge = Chandelier(bbox=BBox(710, 210, 810, 290), anchor_x=760.0, anchor_y=290.0, dist_px=315.0)
    d_jit = jit_policy.step(
        TrackedState(8.22, _perc(feet_y=470.0, has_ground=False, cliffs=(cliff,), chandeliers=(ch_edge,)), 840.0, 470.0, 1026.0, False, (ch_edge,))
    )
    assert d_jit.desired_space_down is True
    assert d_jit.reason == "grapple_chandelier"

    # Symmetric check: positive dist jitter (+8 -> unguarded lo_ch=173) must not shrink lo_ch below 165 over open cliff
    class _MaxRng(random.Random):
        def uniform(self, a: float, b: float) -> float:
            return b

    max_policy = BotPolicy(jit_cfg, ref_player_x=445, rng=_MaxRng(0))
    max_policy.step(_ts(9.00, _perc(next_cliff_dist_px=60.0), vx=840.0))
    assert max_policy.step(_ts(9.10, _perc(feet_y=450.0, has_ground=False, cliffs=(cliff,)), vx=840.0, grounded=False)).reason == "tap_release"
    ch_near = Chandelier(bbox=BBox(563, 210, 663, 290), anchor_x=613.0, anchor_y=290.0, dist_px=168.0)
    d_near = max_policy.step(
        TrackedState(9.22, _perc(feet_y=450.0, has_ground=False, cliffs=(cliff,), chandeliers=(ch_near,)), 840.0, 450.0, 200.0, False, (ch_near,))
    )
    assert d_near.desired_space_down is True
    assert d_near.reason == "grapple_chandelier"


def test_tracker_multiframe_vx_anchor_eliminates_sub_48ms_aliasing() -> None:
    cfg = BotConfig(default_vx_px_s=500.0, min_vx_px_s=420.0, vx_ema_alpha=0.5)
    tracker = PerceptionTracker(cfg, VisionConfig())

    # Simulate 42 FPS (dt=0.024s) at true 514 px/s (1-tick=8px -> 333 px/s < 420, 2-tick=17px -> 708 px/s):
    # Anchor accumulates until dt_vx >= 0.048s so 2-frame delta is ~25px / 0.048s ≈ 521 px/s (no inflation!)
    ch0 = Chandelier(bbox=BBox(780, 210, 870, 290), anchor_x=825.0, anchor_y=290.0, dist_px=380.0)
    ch1 = Chandelier(bbox=BBox(772, 210, 862, 290), anchor_x=817.0, anchor_y=290.0, dist_px=372.0)
    ch2 = Chandelier(bbox=BBox(755, 210, 845, 290), anchor_x=800.0, anchor_y=290.0, dist_px=355.0)
    ts0 = tracker.update(1.000, _perc(feet_y=560.0, chandeliers=(ch0,)))
    ts1 = tracker.update(1.024, _perc(feet_y=560.0, chandeliers=(ch1,)))
    assert ts1.vx_px_s == pytest.approx(500.0)  # sub-48ms frame does not update EMA
    ts2 = tracker.update(1.048, _perc(feet_y=560.0, chandeliers=(ch2,)))
    # implied = (780 - 755) / 0.048 = 520.833; EMA = 0.5*500 + 0.5*520.833 = 510.417
    assert ts2.vx_px_s == pytest.approx(510.4167, abs=0.5)


def test_tracker_airborne_ballistic_dropout_vs_grounded_flat_hold() -> None:
    # Terminal velocity split-time integration and v0 > v_term safety clamp
    y_term, vy_term = predict_ballistic_y(300.0, 1200.0, 0.10, 3400.0, 1350.0)
    assert vy_term == pytest.approx(1350.0)
    assert y_term < 300.0 + 1350.0 * 0.10
    y_fast, vy_fast = predict_ballistic_y(300.0, 1500.0, 0.05, 3400.0, 1350.0)
    assert vy_fast == pytest.approx(1350.0)
    assert y_fast == pytest.approx(300.0 + 1350.0 * 0.05)

    cfg = BotConfig(default_vx_px_s=700.0, gravity_px_s2=3400.0, max_fall_vy_px_s=1350.0)
    tracker = PerceptionTracker(cfg, VisionConfig())

    # 1. Grounded occlusion keeps eff_feet_y flat at 560 and vy_px_s == 0.0
    tracker.update(1.00, _perc(feet_y=560.0, has_ground=True))
    ts_gmiss = tracker.update(1.05, _perc(feet_y=None, detected=False, has_ground=True))
    assert ts_gmiss.eff_feet_y == pytest.approx(560.0)
    assert ts_gmiss.vy_px_s == pytest.approx(0.0)

    # 2. Airborne falling occlusion integrates monotonically across dropped frames
    tracker.update(2.00, _perc(feet_y=320.0, has_ground=False))
    ts_a1 = tracker.update(2.04, _perc(feet_y=340.0, has_ground=False))  # vy = 500
    assert ts_a1.vy_px_s == pytest.approx(500.0)
    ts_m1 = tracker.update(2.08, _perc(feet_y=None, detected=False, has_ground=False))
    # dt_miss=0.04 from y=340, v0=500 -> y=340 + 20 + 2.72 = 362.72, vy=636
    assert ts_m1.eff_feet_y == pytest.approx(362.72, abs=0.5)
    assert ts_m1.vy_px_s == pytest.approx(636.0, abs=1.0)
    ts_m2 = tracker.update(2.12, _perc(feet_y=None, detected=False, has_ground=False))
    # Anchored from (2.04, 340.0), dt_miss=0.08 -> y=340 + 40 + 10.88 = 390.88, vy=772 (no compounding drift)
    assert ts_m2.eff_feet_y == pytest.approx(390.88, abs=0.5)
    assert ts_m2.vy_px_s == pytest.approx(772.0, abs=1.0)

    # 3. Two bridged frames landing past 535.0 set grounded=True with vy_px_s == 0.0
    tracker.reset()
    tracker.update(3.00, _perc(feet_y=460.0, has_ground=True))
    tracker.update(3.04, _perc(feet_y=500.0, has_ground=True))  # vy = 1000
    ts_l1 = tracker.update(3.08, _perc(feet_y=None, detected=False, has_ground=True))  # pred > 535 -> streak 1
    assert ts_l1.grounded is False
    ts_l2 = tracker.update(3.12, _perc(feet_y=None, detected=False, has_ground=True))  # streak 2 -> grounded=True
    assert ts_l2.grounded is True
    assert ts_l2.vy_px_s == pytest.approx(0.0)
    assert ts_l2.eff_feet_y is not None and ts_l2.eff_feet_y >= 535.0
    ts_l3 = tracker.update(3.15, _perc(feet_y=None, detected=False, has_ground=True))  # 3rd occluded frame stays grounded
    assert ts_l3.grounded is True
    assert ts_l3.vy_px_s == pytest.approx(0.0)
    assert ts_l3.eff_feet_y == pytest.approx(ts_l2.eff_feet_y)


def test_tracker_cy_vy_stability_hysteresis_and_phys_spike_cap() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    vcfg = VisionConfig()
    tracker = PerceptionTracker(cfg, vcfg)

    def _custom_perc(y1: int, y2: int, *, has_ground: bool = True) -> FramePerception:
        return FramePerception(
            state=GameState.PLAYING,
            hp_ratio=0.8,
            player=PlayerState(
                detected=True,
                bbox=BBox(425, y1, 465, y2),
                feet_y=float(y2),
                on_ground=False,
                shielded=False,
            ),
            has_ground_under_player=has_ground,
            cliffs=(),
            next_cliff_dist_px=None,
            obstacles=(),
            chandeliers=(),
            collectibles=(),
            infer_ms=1.0,
            is_rush=False,
            is_transition=False,
        )

    # First airborne sample establishes cy=410; bottom leg curl (-15px) keeps cy=410 -> vy stays 0
    tracker.update(1.00, _custom_perc(370, 450))
    ts_curl = tracker.update(1.03, _custom_perc(385, 435))
    assert ts_curl.vy_px_s == pytest.approx(0.0)

    # Falling step pushes vy_ema >= 600; next unphysical jump straight to floor is capped by max_phys_dy
    ts_fall = tracker.update(1.07, _custom_perc(408, 464))  # cy=436 -> vy_raw = 650
    assert ts_fall.vy_px_s == pytest.approx(650.0)
    ts_spike = tracker.update(1.095, _custom_perc(500, 555))  # dt=0.025, dy=91 > max_phys_dy=70.75
    assert ts_spike.eff_feet_y is not None and ts_spike.eff_feet_y < 520.0

    # Landing hysteresis: airborne does not latch grounded at y=530 (<542), but stays grounded once >=542
    tr2 = PerceptionTracker(cfg, vcfg)
    assert tr2.update(2.00, _perc(feet_y=450.0, has_ground=True)).grounded is False
    assert tr2.update(2.03, _perc(feet_y=530.0, has_ground=True)).grounded is False
    assert tr2.update(2.06, _perc(feet_y=530.0, has_ground=True)).grounded is False
    assert tr2.update(2.09, _perc(feet_y=530.0, has_ground=True)).grounded is False
    assert tr2.update(2.12, _perc(feet_y=552.0, has_ground=True)).grounded is False
    assert tr2.update(2.15, _perc(feet_y=552.0, has_ground=True)).grounded is True
    assert tr2.update(2.18, _perc(feet_y=530.0, has_ground=True)).grounded is True


def test_policy_grapple_release_gates_and_urgent_cliff_edge() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))

    # Jump into airborne state and latch grapple on cliff chandelier
    ch_in_range = Chandelier(bbox=BBox(625, 220, 725, 290), anchor_x=675.0, anchor_y=290.0, dist_px=230.0)
    assert policy.step(_ts(1.00, _perc(cliffs=(CliffSegment(480, 740),), next_cliff_dist_px=35.0, chandeliers=(ch_in_range,)))).state == "JUMP_TAP"
    assert policy.step(_ts(1.10, _perc(feet_y=470.0, has_ground=False, cliffs=(CliffSegment(480, 740),), chandeliers=(ch_in_range,)), grounded=False)).state == "AIRBORNE"
    d_gr = policy.step(_ts(1.22, _perc(feet_y=415.0, has_ground=False, cliffs=(CliffSegment(480, 740),), chandeliers=(ch_in_range,)), grounded=False))
    assert d_gr.state == "GRAPPLING"

    # 1. Near cliff edge while grounded below 560 keeps grappling; at feet_y=560 aborts to IDLE
    d_hold = policy.step(
        TrackedState(
            t=1.25,
            perception=_perc(feet_y=550.0, has_ground=True, cliffs=(CliffSegment(460, 560),), chandeliers=(ch_in_range,)),
            vx_px_s=600.0,
            eff_feet_y=550.0,
            vy_px_s=0.0,
            grounded=True,
            valid_chandeliers=(ch_in_range,),
        )
    )
    assert d_hold.state == "GRAPPLING"

    d_abort = policy.step(
        TrackedState(
            t=1.28,
            perception=_perc(feet_y=560.0, has_ground=True, cliffs=(CliffSegment(460, 560),), chandeliers=(ch_in_range,)),
            vx_px_s=600.0,
            eff_feet_y=560.0,
            vy_px_s=0.0,
            grounded=True,
            valid_chandeliers=(ch_in_range,),
        )
    )
    assert d_abort.state == "IDLE" and d_abort.reason == "grapple_release"

    # 2. hit_passed_safe releases >=0.14s once chandelier is passed (-45px) over safe ground
    p2 = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    ch_pass = Chandelier(bbox=BBox(625, 220, 725, 290), anchor_x=675.0, anchor_y=290.0, dist_px=230.0)
    p2.step(_ts(2.00, _perc(cliffs=(CliffSegment(480, 740),), next_cliff_dist_px=35.0, chandeliers=(ch_pass,))))
    p2.step(_ts(2.10, _perc(feet_y=450.0, has_ground=False, chandeliers=(ch_pass,)), grounded=False))
    assert p2.step(_ts(2.22, _perc(feet_y=410.0, has_ground=False, cliffs=(CliffSegment(480, 740),), chandeliers=(ch_pass,)), grounded=False)).state == "GRAPPLING"
    ch_behind = Chandelier(bbox=BBox(350, 220, 450, 290), anchor_x=400.0, anchor_y=290.0, dist_px=-45.0)
    d_passed = p2.step(_ts(2.38, _perc(feet_y=390.0, has_ground=True, chandeliers=(ch_behind,)), grounded=False))
    assert d_passed.state == "AIRBORNE" and d_passed.reason == "grapple_release"

    # 3. hit_post_apex_fall releases even when another chandelier is underneath (+80px)
    p3 = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    p3.step(_ts(3.00, _perc(cliffs=(CliffSegment(480, 740),), next_cliff_dist_px=35.0, chandeliers=(ch_in_range,))))
    p3.step(_ts(3.10, _perc(feet_y=450.0, has_ground=False, chandeliers=(ch_in_range,)), grounded=False))
    assert p3.step(_ts(3.22, _perc(feet_y=410.0, has_ground=False, cliffs=(CliffSegment(480, 740),), chandeliers=(ch_in_range,)), grounded=False)).state == "GRAPPLING"
    ch_under = Chandelier(bbox=BBox(475, 220, 575, 290), anchor_x=525.0, anchor_y=290.0, dist_px=80.0)
    d_apex = p3.step(
        TrackedState(
            t=3.50,
            perception=_perc(feet_y=340.0, has_ground=False, cliffs=(CliffSegment(480, 740),), chandeliers=(ch_under,)),
            vx_px_s=600.0,
            eff_feet_y=340.0,
            vy_px_s=380.0,
            grounded=False,
            valid_chandeliers=(ch_under,),
        )
    )
    assert d_apex.state == "AIRBORNE" and d_apex.reason == "grapple_release"

    # 4. urgent_cliff_edge jumps immediately from AIRBORNE when touching cliff edge at feet_y>=560
    p4 = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    p4._state = "AIRBORNE"  # simulate single-frame landing before 2-frame grounded confirmation
    d_urgent = p4.step(
        _ts(
            4.00,
            _perc(feet_y=560.0, detected=True, has_ground=True, cliffs=(CliffSegment(460, 620),), next_cliff_dist_px=15.0),
            grounded=False,
        )
    )
    assert d_urgent.state == "JUMP_TAP" and d_urgent.reason == "jump_cliff"


def test_policy_high_alt_emergency_and_blind_cap() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    # High-and-wrong chandelier outside ray cone; verify in_window_emergency altitude + 325px cap
    ch_high_unreachable = Chandelier(bbox=BBox(605, 110, 705, 175), anchor_x=655.0, anchor_y=175.0, dist_px=210.0)
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    policy._state = "AIRBORNE"
    policy._jump_release_t = 0.50

    # At eff_feet_y=370 with vy=700, predicted y (370 + 0.12*700 + lag) stays below 510 -> no blind emergency whiff
    d_high = policy.step(
        TrackedState(
            t=1.00,
            perception=_perc(feet_y=370.0, has_ground=False, cliffs=(CliffSegment(400, 760),), chandeliers=(ch_high_unreachable,)),
            vx_px_s=650.0,
            eff_feet_y=370.0,
            vy_px_s=700.0,
            grounded=False,
            valid_chandeliers=(ch_high_unreachable,),
        )
    )
    assert d_high.desired_space_down is False

    # Low falling emergency (500 + 0.12*700 >= 510): capped at emergency_hi=325px, succeeds at 310px
    ch_too_far = Chandelier(bbox=BBox(730, 110, 830, 175), anchor_x=780.0, anchor_y=175.0, dist_px=335.0)
    d_far = policy.step(
        TrackedState(
            t=1.03,
            perception=_perc(feet_y=500.0, has_ground=False, cliffs=(CliffSegment(400, 860),), chandeliers=(ch_too_far,)),
            vx_px_s=900.0,
            eff_feet_y=500.0,
            vy_px_s=700.0,
            grounded=False,
            valid_chandeliers=(ch_too_far,),
        )
    )
    assert d_far.desired_space_down is False

    ch_in_cap = Chandelier(bbox=BBox(705, 110, 805, 175), anchor_x=755.0, anchor_y=175.0, dist_px=310.0)
    d_ok = policy.step(
        TrackedState(
            t=1.06,
            perception=_perc(feet_y=500.0, has_ground=False, cliffs=(CliffSegment(400, 860),), chandeliers=(ch_in_cap,)),
            vx_px_s=900.0,
            eff_feet_y=500.0,
            vy_px_s=700.0,
            grounded=False,
            valid_chandeliers=(ch_in_cap,),
        )
    )
    assert d_ok.state == "GRAPPLING" and d_ok.reason == "grapple_chandelier"


@pytest.mark.parametrize(
    ("has_ground", "cliff_x", "vy", "is_rush", "should_grapple"),
    [
        (False, 400, 1314.0, False, True),
        (True, 645, 1314.0, False, True),
        (True, 710, 1314.0, False, False),
        (False, 400, -400.0, False, False),
        (False, 400, 1314.0, True, False),
    ],
)
def test_policy_checks_far_ray_during_fast_fall_near_cliff(
    has_ground: bool, cliff_x: int, vy: float, is_rush: bool, should_grapple: bool,
) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    ch = Chandelier(bbox=BBox(791, 252, 908, 325), anchor_x=849.5, anchor_y=325.0, dist_px=404.5)
    p = _perc(
        feet_y=335.0,
        has_ground=has_ground,
        cliffs=(CliffSegment(cliff_x, 870),),
        chandeliers=(ch,),
        is_rush=is_rush,
    )
    p = replace(p, player=replace(p.player, bbox=BBox(425, 292, 465, 335)))
    tracked = replace(_ts(1.0, p, vx=802.0, grounded=False), vy_px_s=vy)

    decision = policy.step(tracked)

    assert decision.desired_space_down is should_grapple
    if should_grapple:
        assert decision.reason == "grapple_chandelier"


def test_policy_waits_for_a_catch_with_pullup_room() -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    far_ch = Chandelier(bbox=BBox(701, 252, 847, 331), anchor_x=774.0, anchor_y=331.0, dist_px=329.0)
    p = _perc(
        feet_y=431.0,
        has_ground=False,
        cliffs=(CliffSegment(400, 870),),
        chandeliers=(far_ch,),
    )
    p = replace(p, player=replace(p.player, bbox=BBox(425, 378, 465, 431)))
    falling = replace(_ts(1.0, p, vx=720.0, grounded=False), vy_px_s=602.0)

    assert not policy.step(falling).desired_space_down

    # The next observation has a lower measured fall speed and a closer target.
    # The claw now reaches it before the player enters the floor band.
    nearer_ch = Chandelier(bbox=BBox(676, 252, 822, 328), anchor_x=749.0, anchor_y=328.0, dist_px=304.0)
    p = replace(
        p,
        player=replace(p.player, feet_y=432.0, bbox=BBox(425, 393, 465, 432)),
        chandeliers=(nearer_ch,),
    )
    recoverable = replace(_ts(1.03, p, vx=720.0, grounded=False), vy_px_s=280.0)

    assert policy.step(recoverable).reason == "grapple_chandelier"


def test_tracker_unground_at_520_captures_liftoff_vy_and_ray_extend_300() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    tracker = PerceptionTracker(cfg, VisionConfig())

    # 509px (<520) ungrounds immediately on liftoff so frame+1 sees negative upward vy instead of 0.0
    assert tracker.update(1.000, _perc(feet_y=562.0, has_ground=True)).grounded is True
    ts_lift = tracker.update(1.024, _perc(feet_y=509.0, has_ground=True))
    assert ts_lift.grounded is False
    ts_climb = tracker.update(1.049, _perc(feet_y=478.0, has_ground=True))
    assert ts_climb.vy_px_s < -1000.0

    # allow_ray_extend fires past hi_ch (~290) at dist=309 when eff_vy >= 300, staying blocked at eff_vy < 300
    ch_ext = Chandelier(bbox=BBox(680, 252, 826, 320), anchor_x=753.0, anchor_y=320.0, dist_px=309.0)
    policy = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    policy._state = "AIRBORNE"
    policy._jump_release_t = 0.50
    d_slow = policy.step(
        TrackedState(
            t=1.000,
            perception=_perc(feet_y=432.0, has_ground=False, cliffs=(CliffSegment(400, 820),), chandeliers=(ch_ext,)),
            vx_px_s=716.0,
            eff_feet_y=432.0,
            vy_px_s=180.0,
            grounded=False,
            valid_chandeliers=(ch_ext,),
        )
    )
    assert d_slow.desired_space_down is False

    d_fall = policy.step(
        TrackedState(
            t=1.025,
            perception=_perc(feet_y=432.0, has_ground=False, cliffs=(CliffSegment(400, 820),), chandeliers=(ch_ext,)),
            vx_px_s=716.0,
            eff_feet_y=432.0,
            vy_px_s=285.0,
            grounded=False,
            valid_chandeliers=(ch_ext,),
        )
    )
    assert d_fall.state == "GRAPPLING" and d_fall.reason == "grapple_chandelier"


def test_tracker_rush_grounded_and_self_chandelier_ceiling_guards() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    tracker = PerceptionTracker(cfg, VisionConfig())

    # 1. In RUSH mode, continuous neon floor keeps feet ~525px; grounded MUST latch with grounded_y_min=495
    assert tracker.update(0.97, _perc(feet_y=400.0, has_ground=True, is_rush=True)).grounded is False
    assert tracker.update(1.00, _perc(feet_y=525.0, has_ground=True, is_rush=True)).grounded is False
    ts_rush = tracker.update(1.03, _perc(feet_y=525.0, has_ground=True, is_rush=True))
    assert ts_rush.grounded is True

    # 2. Repeated narrow self-bleed chandeliers over high Ade (<395) are rejected even across frames
    tracker.reset()
    self_ch1 = Chandelier(bbox=BBox(415, 240, 495, 315), anchor_x=455.0, anchor_y=315.0, dist_px=10.0)
    self_ch2 = Chandelier(bbox=BBox(409, 240, 497, 315), anchor_x=453.0, anchor_y=315.0, dist_px=8.0)
    tracker.update(2.00, _perc(feet_y=330.0, has_ground=False, chandeliers=(self_ch1,)))
    ts_bleed = tracker.update(2.025, _perc(feet_y=347.0, has_ground=False, chandeliers=(self_ch2,)))
    assert ts_bleed.valid_chandeliers == ()

    # 3. Ray minimum distance stays at 35 px even with negative jitter.
    jit_cfg = BotConfig(enable_human_jitter=True, dist_jitter_px=8.0)
    pol = BotPolicy(jit_cfg, ref_player_x=445, rng=random.Random(0))
    pol._state = "AIRBORNE"
    pol._latched_dist_jitter_px = -8.0
    ch_over_head = Chandelier(bbox=BBox(390, 230, 536, 310), anchor_x=463.0, anchor_y=310.0, dist_px=18.0)
    assert pol.step(
        TrackedState(3.00, _perc(feet_y=370.0, has_ground=False, cliffs=(CliffSegment(380, 820),), chandeliers=(ch_over_head,)), 700.0, 370.0, 500.0, False, (ch_over_head,))
    ).desired_space_down is False

    det_pol = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    det_pol._state = "AIRBORNE"
    det_pol._jump_release_t = 0.50
    ch_ceil = Chandelier(bbox=BBox(717, 252, 863, 325), anchor_x=790.0, anchor_y=325.0, dist_px=345.0)
    cliff = (CliffSegment(400, 860),)
    too_high = _perc(feet_y=295.0, has_ground=False, cliffs=cliff, chandeliers=(ch_ceil,))
    in_reach = _perc(feet_y=343.0, has_ground=False, cliffs=cliff, chandeliers=(ch_ceil,))
    # From the first height the claw passes above the target. During the fall it
    # enters the hitbox before Ade reaches the floor band.
    high_fall = replace(_ts(3.00, too_high, vx=840.0, grounded=False), vy_px_s=1200.0)
    lower_fall = replace(_ts(3.04, in_reach, vx=840.0, grounded=False), vy_px_s=1200.0)
    assert not det_pol.step(high_fall).desired_space_down
    assert det_pol.step(lower_fall).desired_space_down


def test_rush_midair_ground_abort_guard_and_post_jump_grapple_delay() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    tracker = PerceptionTracker(cfg, VisionConfig())

    # 1. RUSH land_y_min=512 keeps mid-air swing y=504 ungrounded while y=520 latches ground
    assert tracker.update(1.00, _perc(feet_y=520.0, has_ground=True, is_rush=True)).grounded is True
    assert tracker.update(1.03, _perc(feet_y=504.0, has_ground=True, is_rush=True)).grounded is False

    # 2. hit_ground_abort never aborts in mid-air (< 520px), and Step 3 forces mid-air IDLE (< 515) back to AIRBORNE
    pol = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    pol._state = "GRAPPLING"
    pol._grapple_start_t = 1.00
    ch_rush = Chandelier(bbox=BBox(680, 210, 780, 290), anchor_x=730.0, anchor_y=290.0, dist_px=285.0)
    d_keep = pol.step(
        TrackedState(1.10, _perc(feet_y=504.0, has_ground=True, is_rush=True, chandeliers=(ch_rush,)), 600.0, 504.0, 100.0, True, (ch_rush,))
    )
    assert d_keep.state == "GRAPPLING"

    pol._state = "IDLE"
    d_guard = pol.step(
        TrackedState(1.20, _perc(feet_y=394.0, has_ground=True, is_rush=True, chandeliers=(ch_rush,)), 600.0, 394.0, -700.0, False, (ch_rush,))
    )
    assert d_guard.state == "AIRBORNE"
    assert d_guard.desired_space_down is False

    # 3. Default grapple_after_jump_min_s=0.105 prevents premature somersault whiff at +0.07s, allows grapple at +0.12s
    pol.reset()
    ch_post = Chandelier(bbox=BBox(660, 210, 760, 290), anchor_x=710.0, anchor_y=290.0, dist_px=265.0)
    pol.step(_ts(2.00, _perc(next_cliff_dist_px=60.0, chandeliers=(ch_post,)), vx=600.0))
    pol.step(_ts(2.10, _perc(feet_y=450.0, has_ground=False, cliffs=(CliffSegment(450, 760),), chandeliers=(ch_post,)), vx=600.0, grounded=False))
    d_early = pol.step(
        _ts(2.17, _perc(feet_y=430.0, has_ground=False, cliffs=(CliffSegment(450, 760),), chandeliers=(ch_post,)), vx=600.0, grounded=False)
    )
    assert d_early.state == "AIRBORNE" and d_early.desired_space_down is False
    d_ready = pol.step(
        _ts(2.22, _perc(feet_y=410.0, has_ground=False, cliffs=(CliffSegment(450, 760),), chandeliers=(ch_post,)), vx=600.0, grounded=False)
    )
    assert d_ready.state == "GRAPPLING" and d_ready.reason == "grapple_chandelier"

    # 4. Sustained 525-535px running on ground (>= 12 frames, low |vy|) re-latches grounded=True from AIRBORNE
    tr3 = PerceptionTracker(cfg, VisionConfig())
    assert tr3.update(0.00, _perc(feet_y=420.0, has_ground=True)).grounded is False
    for step_i in range(1, 12):
        fy = 528.0 + (step_i % 3) * 2.0
        assert tr3.update(0.025 * step_i, _perc(feet_y=fy, has_ground=True)).grounded is False
    assert tr3.update(0.025 * 12, _perc(feet_y=530.0, has_ground=True)).grounded is True


def test_policy_rejects_above_anchor_close_grapple_and_allows_below_anchor() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    pol = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    pol._state = "AIRBORNE"
    pol._jump_release_t = 0.0

    # 1. Above chandelier anchor (y=289 <= 329 - 30) at close dist=58 (<65) with vy<600 must NOT shoot into ceiling
    ch_below = Chandelier(bbox=BBox(426, 206, 580, 329), anchor_x=503.0, anchor_y=329.0, dist_px=58.0)
    d_above = pol.step(
        TrackedState(
            1.00,
            _perc(feet_y=289.0, has_ground=False, cliffs=(CliffSegment(372, 908),), chandeliers=(ch_below,)),
            840.0,
            289.0,
            400.0,
            False,
            (ch_below,),
        )
    )
    assert d_above.desired_space_down is False

    # 2. Once Ade drops below anchor (y=360 > 329 - 30) at reachable dist=230, grapple fires cleanly
    ch_reach = Chandelier(bbox=BBox(605, 252, 745, 329), anchor_x=675.0, anchor_y=329.0, dist_px=230.0)
    d_below = pol.step(
        TrackedState(
            1.03,
            _perc(feet_y=360.0, has_ground=False, cliffs=(CliffSegment(372, 908),), chandeliers=(ch_reach,)),
            733.0,
            360.0,
            600.0,
            False,
            (ch_reach,),
        )
    )
    assert d_below.state == "GRAPPLING" and d_below.reason == "grapple_chandelier"


def test_policy_scoring_priority_high_chandelier_and_speed_scaled_vital_pickups() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    pol = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))

    # 1. Jump for chandelier over flat ground when high blueprint (cy < 365) or >=4 high gold coins (cy < 320) ahead
    ch_app = Chandelier(bbox=BBox(700, 210, 800, 290), anchor_x=750.0, anchor_y=290.0, dist_px=305.0)
    high_bp = Collectible(kind="blueprint", bbox=BBox(680, 290, 704, 316))
    d_bp = pol.step(_ts(1.00, _perc(chandeliers=(ch_app,), collectibles=(high_bp,)), vx=600.0))
    assert d_bp.state == "JUMP_TAP" and d_bp.reason == "jump_for_chandelier"

    pol.reset()
    high_golds = tuple(Collectible(kind="gold_coin", bbox=BBox(620 + i * 38, 220, 650 + i * 38, 250)) for i in range(4))
    d_golds = pol.step(_ts(2.00, _perc(chandeliers=(ch_app,), collectibles=high_golds), vx=600.0))
    assert d_golds.state == "JUMP_TAP" and d_golds.reason == "jump_for_chandelier"

    # At 850 px/s the pickup is in reach, but the early hop leaves no room to
    # land and jump again before a cliff 210 px ahead.
    pol.reset()
    pol._last_land_t = 2.90
    choc = Collectible(kind="chocolate", bbox=BBox(600, 440, 640, 480))
    cliff = CliffSegment(655, 800)
    blocked = _perc(cliffs=(cliff,), next_cliff_dist_px=210.0, collectibles=(choc,))
    assert pol.step(_ts(3.00, blocked, vx=850.0)).reason == "hold_none"

    # With clear runway the high-value pickup remains available after 0.08 s;
    # a support pickup needs the longer post-landing window.
    shield = Collectible(kind="shield", bbox=choc.bbox)
    assert pol.step(_ts(3.01, _perc(collectibles=(shield,)), vx=850.0)).reason == "hold_none"
    assert pol.step(_ts(3.02, _perc(collectibles=(choc,)), vx=850.0)).reason == "jump_pickup"


def test_policy_idle_survives_509px_running_jitter_and_urgent_cliff_edge_covers_525px() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    pol = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))

    # 1. Single-frame ground-running jitter y=509 (>=470) must NOT flip IDLE -> AIRBORNE
    d_jit = pol.step(
        TrackedState(
            1.00,
            _perc(feet_y=509.0, has_ground=True, cliffs=(CliffSegment(579, 800),), next_cliff_dist_px=134.0),
            734.0,
            509.0,
            0.0,
            False,
            (),
        )
    )
    assert d_jit.state == "IDLE"
    d_jump = pol.step(
        TrackedState(
            1.05,
            _perc(feet_y=530.0, has_ground=True, cliffs=(CliffSegment(514, 800),), next_cliff_dist_px=69.0),
            734.0,
            530.0,
            0.0,
            False,
            (),
        )
    )
    assert d_jump.state == "JUMP_TAP" and d_jump.reason == "jump_cliff"

    # 2. Even if AIRBORNE at y=526 with low |vy| <= 250 near cliff edge (nc=34 <= 45), urgent_cliff_edge jumps!
    pol2 = BotPolicy(cfg, ref_player_x=445, rng=random.Random(0))
    pol2._state = "AIRBORNE"
    d_urg = pol2.step(
        TrackedState(
            2.00,
            _perc(feet_y=526.0, detected=True, has_ground=True, cliffs=(CliffSegment(479, 700),), next_cliff_dist_px=34.0),
            750.0,
            526.0,
            50.0,
            False,
            (),
        )
    )
    assert d_urg.state == "JUMP_TAP" and d_urg.reason == "jump_cliff"


def test_tracker_defers_single_frame_upward_vy_wobble_during_fast_fall() -> None:
    cfg = BotConfig(enable_human_jitter=False)
    tr = PerceptionTracker(cfg, VisionConfig())

    # Establish fast downward fall (vy >= 800)
    tr.update(1.000, _perc(feet_y=320.0, has_ground=False))
    ts1 = tr.update(1.025, _perc(feet_y=350.0, has_ground=False))
    assert ts1.vy_px_s >= 800.0

    # Single-frame upward somersault wobble (350 -> 338) must NOT flip vy negative
    ts_wobble = tr.update(1.050, _perc(feet_y=338.0, has_ground=False))
    assert ts_wobble.vy_px_s >= 400.0

    # Resuming fall clears pending flag and tracks downward speed
    ts_fall = tr.update(1.075, _perc(feet_y=375.0, has_ground=False))
    assert ts_fall.vy_px_s >= 800.0

    # Two consecutive upward frames (real grapple swing-up) DO flip vy negative on frame 2
    tr.update(1.100, _perc(feet_y=360.0, has_ground=False))
    ts_swing = tr.update(1.125, _perc(feet_y=335.0, has_ground=False))
    assert ts_swing.vy_px_s < 0.0


def _approach_swing_obstacle(
    observations: list[tuple[int | None, int, float | None, str]],
    *,
    obstacle_width: int | None = None,
    missing_obstacle_frame: int | None = None,
    final_frame_time: float | None = None,
    speed: float = 730.0,
) -> list[ActionDecision]:
    cfg = BotConfig(default_vx_px_s=speed, enable_human_jitter=False)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    lamp = Chandelier(BBox(685, 252, 831, 325), 758.0, 325.0, 313.0)
    decisions = []
    for index, (feet, dx, center, kind) in enumerate(observations):
        top, width = (539, 230) if kind == "laser" else (527, 50)
        right_x = min(VisionConfig().playfield_x2 - 4, 445 + dx + (obstacle_width or width))
        ob = Obstacle(kind, BBox(445 + dx, top, right_x, 552), float(dx))
        p = _perc(
            feet_y=feet, detected=feet is not None,
            obstacles=() if index == missing_obstacle_frame else (ob,),
            chandeliers=(lamp,) if index <= 3 else (),
        )
        if center is not None and feet is not None:
            p = replace(p, player=replace(p.player, bbox=BBox(425, round(2 * center - feet), 465, feet)))
        t = final_frame_time if index == len(observations) - 1 and final_frame_time is not None else index * 0.03
        decisions.append(policy.step(tracker.update(t, p)))
    assert any(d.reason == "grapple_chandelier" for d in decisions[:4])
    return decisions


def test_grapple_hold_ignores_near_floor_box_when_the_swing_turns_up() -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 198, None), (475, 176, None), (511, 154, None), (540, 132, 515.5),
        (545, 110, 523.5), (552, 88, 525.0), (553, 66, 525.0),
    ]
    decisions = _approach_swing_obstacle([(*sample, "laser") for sample in samples])
    assert all(d.reason == "grapple_hold" for d in decisions[4:])


@pytest.mark.parametrize("kind,landing_distance", [("laser", 32), ("table", 48)])
def test_grapple_releases_on_fast_fall_and_jumps_only_after_measured_floor_contact(
    kind: str, landing_distance: int,
) -> None:
    samples = [
        (325, 280, None, "laser"), (350, 260, None, "laser"),
        (378, 240, None, "laser"), (408, 220, None, "laser"),
        (440, 198, None, kind), (475, 176, None, kind), (510, 154, None, kind),
        (545, landing_distance + 66, 518.0, kind), (None, landing_distance + 44, None, kind),
        (549, landing_distance + 22, 528.0, kind), (562, landing_distance, None, kind),
    ]
    decisions = _approach_swing_obstacle(samples)
    assert decisions[8].reason == "grapple_release"
    assert not decisions[9].desired_space_down
    assert decisions[10].reason == "jump_obstacle"


@pytest.mark.parametrize("dropout", [False, True])
def test_swing_can_release_and_jump_when_the_landed_player_box_stays_short(dropout: bool) -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 198, None), (475, 176, None), (510, 154, None), (540, 134, 525.0),
        (532, 112, 525.0), (545, 100, 525.0), (551, 80, 525.0),
        (553, 60, 525.0), (551, 43, 525.0),
    ]
    if dropout:
        samples[10] = (None, 80, None)
    observations = [(*sample, "table" if i > 3 else "laser") for i, sample in enumerate(samples)]
    decisions = _approach_swing_obstacle(observations)
    assert decisions[10].reason == "grapple_hold"
    assert not decisions[11].desired_space_down
    assert decisions[11].reason == "grapple_release"
    assert decisions[12].reason == "jump_obstacle"


def test_swing_does_not_take_an_urgent_jump_that_lands_on_the_laser_tail() -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 198, None), (475, 176, None), (510, 154, None), (547, 76, None),
        (None, 54, None), (549, 42, 525.5), (562, 32, None), (562, 18, None),
    ]
    decisions = _approach_swing_obstacle([(*sample, "laser") for sample in samples], obstacle_width=470)
    assert not any(d.reason == "jump_obstacle" for d in decisions)


def test_swing_lands_between_lasers_and_jumps_again_after_a_dropout() -> None:
    settings = WorldConfig(sim_fps=36.0, start_vx_px_s=600.0, max_vx_px_s=600.0, max_episode_s=1.3)
    world = SimWorld(
        cliffs=(),
        obstacles=(
            SimObstacle("laser", -20.0, 95.0, 539.0, 552.0),
            SimObstacle("laser", 235.0, 470.0, 539.0, 552.0),
        ),
        chandeliers=(SimChandelier(1, 310.0, 456.0),),
        world_cfg=settings,
    )
    world.player_y = 320.0
    world.player_vy = 850.0
    world.on_ground = False

    cfg = BotConfig(default_vx_px_s=600.0, enable_human_jitter=False)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    frame = 0
    caught_lamp = False
    while not world.done:
        perception = world.observe()
        if frame == 8:
            perception = replace(perception, player=PlayerState(False, None, None, False, False))
        decision = policy.step(tracker.update(world.t, perception))
        if decision.reason == "jump_obstacle":
            assert world.on_ground
            assert world.world_x > 95.0 + 16.0
        world.step(1.0 / settings.sim_fps, decision.desired_space_down)
        caught_lamp |= world.attached_ch is not None
        frame += 1

    assert caught_lamp
    assert world.jumps == 1
    assert world.damage_hits == 0
    assert world.death_cause == "time_limit"



def test_already_grounded_swing_does_not_wait_for_the_last_possible_frame() -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 198, None), (475, 176, None), (510, 154, None), (547, 132, None),
        (None, 110, None), (549, 83, 528.0), (562, 64, None),
    ]
    observations = [(*sample, "table" if i > 3 else "laser") for i, sample in enumerate(samples)]
    # The preceding interval is 26ms. A 35ms following frame would leave
    # under 31ms of ascent before the table's leading edge.
    decisions = _approach_swing_obstacle(observations, final_frame_time=0.296)
    assert decisions[8].reason == "grapple_release"
    assert decisions[10].reason == "jump_obstacle"


def test_swing_ignores_a_clipped_laser_tail_for_the_new_handoff() -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 198, None), (475, 176, None), (510, 154, None), (547, 124, None),
        (None, 76, None), (549, 54, 528.0), (562, 38, None),
    ]
    decisions = _approach_swing_obstacle(
        [(*sample, "laser") for sample in samples], obstacle_width=550, speed=800.0,
    )
    assert decisions[8].reason == "grapple_hold"
    assert decisions[10].reason == "grapple_release"


def test_swing_waits_when_the_obstacle_disappears_and_feet_touch_before_the_body() -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 198, None), (475, 176, None), (510, 154, None), (547, 132, None),
        (None, 110, None), (549, 88, 525.5), (562, 65, 529.5), (562, 44, 534.5),
    ]
    decisions = _approach_swing_obstacle([(*sample, "laser") for sample in samples], missing_obstacle_frame=9)
    assert decisions[8].reason == "grapple_release"
    assert not decisions[9].desired_space_down
    assert not decisions[10].desired_space_down
    assert decisions[11].reason == "jump_obstacle"



def test_near_floor_swing_ignores_a_single_spike_of_both_feet_and_center() -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 198, None), (475, 176, None), (511, 154, None), (536, 132, 515.5),
        (541, 110, 523.5), (538, 88, 523.5), (562, 66, 534.5), (545, 44, 520.0),
    ]
    decisions = _approach_swing_obstacle([(*sample, "laser") for sample in samples])
    assert all(d.reason == "grapple_hold" for d in decisions[4:])


def test_short_floor_pose_does_not_persist_through_multiple_missing_frames() -> None:
    tracker = PerceptionTracker()
    for t in (0.0, 0.03, 0.06, 0.09):
        assert not tracker.update(t, _perc(feet_y=549.0)).floor_contact
    for t in (0.12, 0.15):
        assert not tracker.update(t, _perc(feet_y=None, detected=False)).floor_contact
    assert not tracker.update(0.18, _perc(feet_y=549.0)).floor_contact
    assert not tracker.update(0.30, _perc(feet_y=549.0)).floor_contact


def test_short_floor_pose_survives_one_missed_frame_at_jittered_30_fps() -> None:
    tracker = PerceptionTracker()
    for t in (0.0, 0.032, 0.068):
        assert not tracker.update(t, _perc(feet_y=549.0)).floor_contact
    assert not tracker.update(0.105, _perc(feet_y=None, detected=False)).floor_contact
    assert tracker.update(0.142, _perc(feet_y=549.0)).floor_contact
    assert not tracker.update(0.177, _perc(feet_y=546.0, has_ground=False)).floor_contact


def test_slow_pullup_lands_and_rejumps_between_two_lasers_with_short_oscillating_boxes() -> None:
    speed, fps = 590.0, 40.0
    noise = NoiseProfile(enabled=True)
    wcfg = WorldConfig(sim_fps=fps, start_vx_px_s=speed, max_vx_px_s=speed, max_episode_s=4.0)
    world = SimWorld(
        cliffs=(),
        obstacles=(
            SimObstacle("laser", 360.0, 590.0, 539.0, 552.0),
            SimObstacle("laser", 1035.0, 1265.0, 539.0, 552.0),
        ),
        chandeliers=(SimChandelier(1, 405.0, 551.0), SimChandelier(2, 1074.0, 1220.0)),
        world_cfg=wcfg, noise_cfg=noise, noise_rng=random.Random(1_000_126),
    )
    cfg = BotConfig(default_vx_px_s=speed)
    policy = BotPolicy(cfg, rng=random.Random(2_000_126))
    tracker = PerceptionTracker(cfg)
    timing = random.Random(3_000_126)
    short_samples = 0
    between_lasers_jumps = 0
    while not world.done:
        p = world.observe()
        if world.on_ground and 590.0 < world.world_x < 1035.0 and p.player.bbox is not None:
            box = p.player.bbox
            feet_y = 535 + round(9 * math.cos(world.t * 31))
            p = replace(p, player=replace(
                p.player, bbox=BBox(box.x1, feet_y - 41, box.x2, feet_y),
                feet_y=feet_y, on_ground=False,
            ))
            short_samples += 1
        decision = policy.step(tracker.update(world.t, p))
        if decision.reason == "jump_obstacle" and 590.0 < world.world_x < 1035.0:
            assert world.on_ground
            between_lasers_jumps += 1
        jitter = timing.uniform(-noise.frame_dt_jitter_frac, noise.frame_dt_jitter_frac)
        world.step((1.0 + jitter) / fps, decision.desired_space_down)

    assert short_samples >= 2
    assert between_lasers_jumps == 1
    assert world.damage_hits == 0
    assert world.death_cause == "time_limit"



def test_slow_swing_turn_above_the_floor_is_not_a_settled_short_pose() -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 213, None), (475, 198, None), (510, 182, None), (520, 168, 507.0),
        (522, 154, 511.0), (531, 139, 514.0), (None, 124, None), (531, 108, 514.0),
        (542, 93, 512.0), (526, 78, 509.0),
    ]
    decisions = _approach_swing_obstacle([(*sample, "laser") for sample in samples])
    assert all(d.reason == "grapple_hold" for d in decisions[4:])



def test_short_stationary_pose_can_release_and_jump_with_low_center() -> None:
    samples = [
        (325, 280, None), (350, 260, None), (378, 240, None), (408, 220, None),
        (440, 198, None), (475, 176, None), (510, 154, None), (540, 134, 517.5),
        (545, 112, 517.5), (545, 100, 517.5), (545, 80, 517.5),
        (545, 60, 517.5), (545, 43, 517.5),
    ]
    observations = [(*sample, "table" if i > 3 else "laser") for i, sample in enumerate(samples)]
    decisions = _approach_swing_obstacle(observations)
    assert decisions[11].reason == "grapple_release"
    assert decisions[12].reason == "jump_obstacle"


def test_short_stationary_pose_can_wobble_between_pixels_at_60_fps() -> None:
    tracker = PerceptionTracker()
    for index in range(8):
        p = _perc(feet_y=549.0)
        center = 524 if index % 2 else 526
        box = BBox(425, 2 * center - 549, 465, 549)
        p = replace(p, player=replace(p.player, bbox=box))
        ts = tracker.update(index / 60.0, p)
        assert ts.floor_contact == (index == 7)
