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
