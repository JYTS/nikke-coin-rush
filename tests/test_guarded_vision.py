from dataclasses import replace

import cv2
import numpy as np

from coinrush.bot.guarded_run import GuardedSingleRun
from coinrush.bot.guarded_vision import GuardedSceneEvidence, guarded_scene_evidence
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import BBox, GameState


def _hud() -> np.ndarray:
    canvas = np.full((720, 1280, 3), (64, 53, 50), dtype=np.uint8)
    canvas[13:60, 427:550] = (20, 160, 240)
    canvas[15:58, 782:832] = (20, 160, 240)
    canvas[22:45, 599:647] = 235
    canvas[22:45, 689:725] = 235
    canvas[85:94, 523:784] = (224, 150, 40)
    return canvas


def _sprite(canvas: np.ndarray, center: tuple[int, int], shape: tuple[int, int], *, eye: bool) -> None:
    cv2.ellipse(canvas, center, (shape[0] + 3, shape[1] + 3), 0, 0, 360, (14, 14, 14), -1)
    cv2.ellipse(canvas, center, shape, 0, 0, 360, (118, 184, 225), -1)
    cv2.ellipse(canvas, center, shape, 0, 10, 120, (195, 205, 219), -1)
    cv2.ellipse(canvas, center, (shape[0] - 11, shape[1] - 7), 0, 0, 360, (14, 14, 14), 4)
    if eye:
        cv2.circle(canvas, center, 4, (40, 145, 60), -1)


def _play(*, rush: bool = False, player: BBox | None = None, cliff: bool = False):
    base = VisionDetector(VisionConfig()).analyze(np.zeros((720, 1280, 3), dtype=np.uint8))
    state = replace(base.player, detected=player is not None, bbox=player, feet_y=player.y2 if player else None)
    return replace(
        base, state=GameState.PLAYING, hp_ratio=0.9, player=state, is_rush=rush,
        has_ground_under_player=not cliff, next_cliff_dist_px=0.0 if cliff else None,
    )


def test_rush_flash_requires_strong_streaks_and_complete_hud():
    canvas = _hud()
    previous = _play(player=BBox(423, 280, 475, 330))
    missing = _play(rush=True)
    assert not guarded_scene_evidence(canvas, missing, previous, VisionConfig()).rush_flash
    for y in (175, 270, 385, 500):
        canvas[y:y + 23, 382:899] = (20, 160, 240)
    assert guarded_scene_evidence(canvas, missing, previous, VisionConfig()).rush_flash
    canvas[15:58, 782:832] = 0
    assert not guarded_scene_evidence(canvas, missing, previous, VisionConfig()).rush_flash


def test_rush_roll_needs_an_outlined_sprite_close_to_a_recent_player():
    canvas = _hud()
    _sprite(canvas, (454, 294), (42, 22), eye=False)
    current = _play(rush=True)
    previous = _play(rush=True, player=BBox(437, 291, 478, 331))
    assert guarded_scene_evidence(canvas, current, previous, VisionConfig()).rush_roll
    assert not guarded_scene_evidence(canvas, current, None, VisionConfig()).rush_roll
    assert not guarded_scene_evidence(canvas, replace(current, is_rush=False), previous, VisionConfig()).rush_roll
    canvas[22:45, 689:725] = 0
    assert not guarded_scene_evidence(canvas, current, previous, VisionConfig()).rush_roll


def test_fall_requires_shape_below_the_cutoff_and_a_started_descent_over_a_cliff():
    canvas = _hud()
    _sprite(canvas, (464, 614), (27, 24), eye=True)
    previous = _play(player=BBox(437, 553, 490, 600), cliff=True)
    current = _play(cliff=True)
    assert guarded_scene_evidence(canvas, current, previous, VisionConfig()).confirmed_fall
    assert not guarded_scene_evidence(canvas, _play(cliff=False), previous, VisionConfig()).confirmed_fall
    assert not guarded_scene_evidence(canvas, current, _play(player=BBox(430, 462, 484, 523), cliff=True), VisionConfig()).confirmed_fall
    assert not guarded_scene_evidence(
        canvas, replace(current, state=GameState.UNKNOWN), previous, VisionConfig(),
    ).confirmed_fall


def _start(guard: GuardedSingleRun, *, rush: bool = False):
    guard.record_click(0.0, True)
    play = _play(rush=rush, player=BBox(430, 280, 484, 330))
    guard.observe(0.1, replace(play, state=GameState.COUNTDOWN), False)
    assert guard.observe(0.2, play, False)
    return play


def test_same_rush_roll_recovery_requires_three_consecutive_primary_detections():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    play = _start(guard, rush=True)
    roll = GuardedSceneEvidence(full_hud=True, rush_roll=True)
    assert not guard.observe(0.25, _play(rush=True), False, roll)
    assert not guard.input_fresh(0.25)
    assert not guard.observe(0.3, play, False)
    assert not guard.observe(0.35, _play(rush=True), False, roll)
    assert not guard.observe(0.4, play, False)
    assert not guard.observe(0.45, play, False)
    assert guard.observe(0.5, play, False)


def test_unknown_frame_stops_during_a_previously_confirmed_roll():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    play = _start(guard, rush=True)
    assert not guard.observe(0.25, _play(rush=True), False, GuardedSceneEvidence(full_hud=True, rush_roll=True))
    assert not guard.observe(0.3, replace(play, state=GameState.UNKNOWN), False)
    assert guard.stop_reason(0.3) is not None
    assert not guard.observe(0.35, play, False)
