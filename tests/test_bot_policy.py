from __future__ import annotations

import random
from pathlib import Path

import pytest

from coinrush.bot import BotConfig, BotPolicy, PerceptionTracker, TrackedState
from coinrush.bot.eval import evaluate_bot_session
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

    # Airborne at t=1.18, chandelier in [165, 255] with laser ahead -> enter GRAPPLING
    ch = Chandelier(bbox=BBox(600, 210, 700, 290), anchor_x=650.0, anchor_y=290.0, dist_px=205.0)
    d_grp = policy.step(_ts(1.18, _perc(feet_y=410.0, obstacles=(ob,), chandeliers=(ch,)), vx=600.0, grounded=False))
    assert d_grp.desired_space_down is True
    assert d_grp.state == "GRAPPLING"

    # At t=1.70 (hold_elapsed=0.52 >= target_hold=0.50), wide laser spans x1=360..x2=560
    # Left edge dist_px is -85 (< -40!), yet interval overlaps [-40, +90] -> MUST NOT release!
    wide_laser = Obstacle(kind="laser", bbox=BBox(360, 540, 560, 550), dist_px=-85.0)
    d_hold = policy.step(_ts(1.70, _perc(feet_y=300.0, obstacles=(wide_laser,)), vx=600.0, grounded=False))
    assert d_hold.desired_space_down is True
    assert d_hold.state == "GRAPPLING"

    # Once wide laser passes behind (-90..-50, outside [-40, +90]) -> safe_below is True -> release!
    passed_laser = Obstacle(kind="laser", bbox=BBox(350, 540, 400, 550), dist_px=-95.0)
    d_rel = policy.step(_ts(1.72, _perc(feet_y=300.0, obstacles=(passed_laser,)), vx=600.0, grounded=False))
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

    # 1-frame player dropout bridged via zero-order hold (320.0), and false chandelier near high Ade filtered
    false_ch = Chandelier(bbox=BBox(420, 220, 490, 295), anchor_x=455.0, anchor_y=295.0, dist_px=10.0)
    ts3 = tracker.update(1.08, _perc(feet_y=None, detected=False, chandeliers=(false_ch,)))
    assert ts3.eff_feet_y == pytest.approx(320.0)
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

    # Cliff jump trigger
    d_cliff = policy.step(_ts(1.0, _perc(next_cliff_dist_px=80.0), vx=600.0))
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
    d_g = policy.step(_ts(3.18, _perc(feet_y=410.0, obstacles=(laser,), chandeliers=(ch,)), vx=600.0, grounded=False))
    assert d_g.state == "GRAPPLING"
    d_cap = policy.step(_ts(3.85, _perc(feet_y=300.0, obstacles=(laser,)), vx=600.0, grounded=False))
    assert d_cap.desired_space_down is False
    assert d_cap.reason == "grapple_release"

    # Ceiling guard requires hold >= 0.45s and no high collectibles ahead
    policy.reset()
    policy.step(_ts(4.0, _perc(obstacles=(laser,)), vx=600.0))
    policy.step(_ts(4.10, _perc(feet_y=450.0, obstacles=(laser,)), vx=600.0, grounded=False))
    policy.step(_ts(4.18, _perc(feet_y=410.0, obstacles=(laser,), chandeliers=(ch,)), vx=600.0, grounded=False))
    # At t=4.45 (0.27s < 0.45s) -> still GRAPPLING
    d_early = policy.step(_ts(4.45, _perc(feet_y=220.0, has_ground=True), vx=600.0, grounded=False))
    assert d_early.desired_space_down is True
    assert d_early.state == "GRAPPLING"
    # At t=4.65 (0.47s >= 0.45s) with high coin ahead -> still GRAPPLING
    high_coin = Collectible(kind="gold_coin", bbox=BBox(520, 300, 550, 330))
    d_coin = policy.step(_ts(4.65, _perc(feet_y=220.0, has_ground=True, collectibles=(high_coin,)), vx=600.0, grounded=False))
    assert d_coin.desired_space_down is True
    assert d_coin.state == "GRAPPLING"
    # Once high coin is collected -> ceiling guard releases!
    d_ceil = policy.step(_ts(4.67, _perc(feet_y=220.0, has_ground=True), vx=600.0, grounded=False))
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
    d_grp = policy.step(_ts(1.18, _perc(feet_y=420.0, obstacles=(laser,), chandeliers=(ch1,)), vx=700.0, grounded=False))
    assert d_grp.state == "GRAPPLING"

    # At t=1.60 (hold_elapsed=0.42 >= target_hold=280/700=0.40), laser is STILL below,
    # ch1 has passed (-50px), and a distant ch_far at 450px (> eff_grapple_max + cooldown*vx = 409.6)
    # must NOT trigger early handoff while unsafe below!
    laser_below = Obstacle(kind="laser", bbox=BBox(400, 540, 620, 550), dist_px=-45.0)
    ch1_past = Chandelier(bbox=BBox(350, 210, 440, 290), anchor_x=395.0, anchor_y=290.0, dist_px=-50.0)
    ch_far = Chandelier(bbox=BBox(845, 210, 945, 290), anchor_x=895.0, anchor_y=290.0, dist_px=450.0)
    d_hold = policy.step(
        _ts(1.59, _perc(feet_y=300.0, obstacles=(laser_below,), chandeliers=(ch1_past, ch_far)), vx=700.0, grounded=False)
    )
    assert d_hold.desired_space_down is True
    assert d_hold.state == "GRAPPLING"

    # Once ch2 is within handoff range (+270px in [165, 409.6]) -> early chained handoff release!
    ch2_next = Chandelier(bbox=BBox(665, 210, 765, 290), anchor_x=715.0, anchor_y=290.0, dist_px=270.0)
    d_rel = policy.step(
        _ts(1.60, _perc(feet_y=300.0, obstacles=(laser_below,), chandeliers=(ch1_past, ch2_next)), vx=700.0, grounded=False)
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

    # Release tap & catch in mid-air even with 0 obstacles/cliffs/coins
    policy.step(_ts(1.12, _perc(feet_y=450.0, chandeliers=(ch,), is_rush=True), vx=600.0, grounded=False))
    ch_mid = Chandelier(bbox=BBox(600, 210, 700, 290), anchor_x=650.0, anchor_y=290.0, dist_px=205.0)
    d_grp = policy.step(_ts(1.20, _perc(feet_y=420.0, chandeliers=(ch_mid,), is_rush=True), vx=600.0, grounded=False))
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

    # 2. Fall-velocity grapple lead: ch at 290px is rejected at vy=100, caught at vy=1300
    ch_far = Chandelier(bbox=BBox(685, 210, 785, 290), anchor_x=735.0, anchor_y=290.0, dist_px=290.0)
    d_slow = policy.step(
        TrackedState(1.28, _perc(feet_y=410.0, obstacles=(laser,), chandeliers=(ch_far,)), 700.0, 410.0, 100.0, False, (ch_far,))
    )
    assert d_slow.desired_space_down is False
    d_fast = policy.step(
        TrackedState(1.31, _perc(feet_y=410.0, obstacles=(laser,), chandeliers=(ch_far,)), 700.0, 410.0, 1300.0, False, (ch_far,))
    )
    assert d_fast.desired_space_down is True
    assert d_fast.reason == "grapple_chandelier"

    # 3. Blueprint triggers jump_pickup; >=2 elevated safe coins trigger jump_safe_coins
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
    assert policy.step(_ts(4.0, _perc(has_ground=False, collectibles=(c1, c2)), vx=600.0)).reason != "jump_safe_coins"
    assert policy.step(_ts(4.1, _perc(collectibles=(c1, c2), chandeliers=(ch_far,)), vx=600.0)).reason != "jump_safe_coins"
