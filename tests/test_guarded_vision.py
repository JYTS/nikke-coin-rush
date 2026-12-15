from dataclasses import replace
from threading import Event

import cv2
import numpy as np

from coinrush.bot.guarded_grapple import GrappleContact
from coinrush.bot.guarded_run import GuardedSingleRun
from coinrush.bot.guarded_vision import GuardedSceneEvidence, guarded_scene_evidence
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import BBox, Chandelier, CliffSegment, GameState


def _hud() -> np.ndarray:
    canvas = np.full((720, 1280, 3), (64, 53, 50), dtype=np.uint8)
    canvas[13:60, 427:550] = (20, 160, 240)
    canvas[15:58, 782:832] = (20, 160, 240)
    canvas[22:45, 599:647] = 235
    canvas[22:45, 689:725] = 235
    canvas[67:76, 503:519] = 235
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
        cliffs=(CliffSegment(372, 825),) if cliff else (),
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
    assert guarded_scene_evidence(
        canvas, current, previous, VisionConfig(), prior_grapple=GrappleContact(619, 260, False),
    ).confirmed_fall
    assert not guarded_scene_evidence(canvas, _play(cliff=False), previous, VisionConfig()).confirmed_fall
    assert not guarded_scene_evidence(canvas, current, _play(player=BBox(430, 462, 484, 523), cliff=True), VisionConfig()).confirmed_fall
    assert not guarded_scene_evidence(
        canvas, replace(current, state=GameState.UNKNOWN), previous, VisionConfig(),
    ).confirmed_fall


def test_continuous_cliff_descent_confirms_fall_before_player_leaves_search_band():
    cfg = VisionConfig()
    earlier = _play(player=BBox(427, 504, 474, 549), cliff=True)
    first = _play(player=BBox(436, 537, 478, 579), cliff=True)
    low = _play(player=BBox(442, 573, 489, 600), cliff=True)
    assert guarded_scene_evidence(_hud(), low, first, cfg, earlier=earlier).confirmed_fall
    assert guarded_scene_evidence(
        _hud(), low, first, cfg, earlier=earlier, prior_grapple=GrappleContact(619, 260, False),
    ).confirmed_fall
    assert not guarded_scene_evidence(_hud(), low, first, cfg).confirmed_fall
    assert not guarded_scene_evidence(_hud(), low, low, cfg, earlier=earlier).confirmed_fall
    assert not guarded_scene_evidence(_hud(), replace(low, cliffs=()), first, cfg, earlier=earlier).confirmed_fall
    assert not guarded_scene_evidence(
        _hud(), low, _play(player=first.player.bbox, cliff=False), cfg, earlier=earlier,
    ).confirmed_fall
    clipped = _play(player=BBox(444, 552, 480, 580), cliff=True)
    above_clipped = _play(player=BBox(437, 530, 475, 578), cliff=True)
    low = _play(player=BBox(441, 576, 485, 600), cliff=True)
    assert guarded_scene_evidence(_hud(), low, clipped, cfg, earlier=above_clipped).confirmed_fall


def test_attached_low_swing_is_not_a_fall():
    canvas = _hud()
    canvas[155:, :] = (90, 115, 153)
    cv2.ellipse(canvas, (658, 269), (16, 13), 0, 0, 360, (115, 72, 77), -1)
    cv2.line(canvas, (647, 274), (462, 583), (12, 12, 12), 3)
    cfg = VisionConfig()
    earlier = _play(player=BBox(427, 504, 474, 549), cliff=True)
    previous = _play(player=BBox(436, 537, 478, 579), cliff=True)
    lamp = Chandelier(bbox=BBox(545, 223, 665, 321), anchor_x=605.0, anchor_y=321.0, dist_px=160.0)
    low = replace(_play(player=BBox(442, 573, 489, 600), cliff=True), chandeliers=(lamp,))
    attached = guarded_scene_evidence(canvas, low, previous, cfg, check_grapple=True, earlier=earlier)
    assert attached.grapple_contact is not None
    assert not attached.confirmed_fall
    assert guarded_scene_evidence(_hud(), low, previous, cfg, check_grapple=True, earlier=earlier).confirmed_fall


def _start(guard: GuardedSingleRun, *, rush: bool = False):
    guard.record_click(0.0, True)
    play = _play(rush=rush, player=BBox(430, 280, 484, 330))
    guard.observe(0.1, replace(play, state=GameState.COUNTDOWN), False)
    assert guard.observe(0.2, play, False)
    return play


def test_same_grapple_bridge_can_only_keep_an_accepted_held_key():
    primary = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(500, 269, False))
    for physically_pressed, claw_x, keep in ((False, 480, False), (True, 480, True), (True, 600, False)):
        guard = GuardedSingleRun(15, 0.0, lambda: None)
        player = _start(guard)
        guard.record_space_dispatch(0.2, grappling=True, down=True, pressed=physically_pressed)
        assert guard.observe(0.25, player, False, primary, space_down=True)
        bridge = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(claw_x, 269, True))
        assert not guard.observe(0.3, _play(), False, bridge, space_down=True)
        assert guard.keep_grapple is keep
        assert not guard.input_fresh(0.3)
        if keep:
            assert not guard.observe(0.35, _play(), False, space_down=True)
            assert guard.stop_reason(0.35) is not None
        else:
            assert guard.stop_reason(0.3) is not None


def test_late_visual_result_cannot_renew_grapple_lease():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    player = _start(guard)
    guard.record_space_dispatch(0.2, grappling=True, down=True, pressed=True)
    primary = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(500, 269, False))
    assert guard.observe(0.25, player, False, primary, space_down=True)
    bridge = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(480, 269, True))
    assert not guard.observe(0.38, _play(), False, bridge, space_down=True, clock=lambda: 0.41)
    assert not guard.keep_grapple
    assert guard.stop_reason(0.41) == "挂钩画面凭据已超时"


def test_grapple_monitor_releases_at_original_deadline_during_bridge():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    player = _start(guard)
    guard.record_space_dispatch(0.2, grappling=True, down=True, pressed=True)
    primary = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(500, 269, False))
    assert guard.observe(0.25, player, False, primary, space_down=True)
    bridge = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(480, 269, True))
    assert not guard.observe(0.38, _play(), False, bridge, space_down=True)
    assert guard.confirm_grapple_hold(0.39, space_down=True)
    now = [0.39]
    released = Event()

    def release():
        released.set()
        return True

    with guard.watch_input(lambda: now[0], lambda: True, lambda: True, release):
        now[0] = 0.401
        assert released.wait(0.5)
        assert guard.stop_reason(now[0]) == "挂钩画面凭据已超时"
    assert not guard.keep_grapple


def test_rush_grapple_cannot_open_a_normal_swing_lease():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    player = _start(guard, rush=True)
    guard.record_space_dispatch(0.2, grappling=True, down=True, pressed=True)
    assert guard.observe(0.30, player, False, space_down=True)
    assert guard.observe(0.40, player, False, space_down=True)
    assert guard.stop_reason(0.40) is None
    assert not guard.recent_grapple_input(0.40)


def test_release_and_new_press_cannot_reuse_the_previous_grapple_contact():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    player = _start(guard)
    guard.record_space_dispatch(0.2, grappling=True, down=True, pressed=True)
    primary = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(500, 269, False))
    assert guard.observe(0.25, player, False, primary, space_down=True)
    assert guard.recent_grapple_contact(0.26) is not None
    guard.record_space_dispatch(0.26, grappling=False, down=False, pressed=False)
    assert guard.recent_grapple_contact(0.27) is None
    assert guard.observe(0.33, player, False)
    guard.record_space_dispatch(0.335, grappling=True, down=True, pressed=True)
    bridge = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(480, 269, True))
    assert not guard.observe(0.35, _play(), False, bridge, space_down=True)
    assert not guard.keep_grapple
    assert guard.stop_reason(0.35) == "无法连续确认同一次挂钩"


def test_confirmed_fall_latches_before_any_grapple_continuation():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    player = _start(guard)
    guard.record_space_dispatch(0.2, grappling=True, down=True, pressed=True)
    primary = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(500, 269, False))
    assert guard.observe(0.25, player, False, primary, space_down=True)
    fall = GuardedSceneEvidence(
        full_hud=True, confirmed_fall=True, grapple_contact=GrappleContact(480, 269, True),
    )
    assert not guard.observe(0.3, _play(cliff=True), False, fall, space_down=True)
    assert guard.has_fallen and not guard.keep_grapple
    assert guard.recent_grapple_contact(0.3) is None
    bridge = GuardedSceneEvidence(full_hud=True, grapple_contact=GrappleContact(480, 269, True))
    assert not guard.observe(0.31, _play(), False, bridge)
    assert guard.stop_reason(0.31) is None


def test_same_rush_roll_recovery_requires_three_consecutive_primary_detections():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    play = _start(guard, rush=True)
    roll = GuardedSceneEvidence(full_hud=True, rush_roll=True)
    phase = GuardedSceneEvidence(full_hud=True, phase_confirmed=True)
    assert not guard.observe(0.25, _play(rush=True), False, roll)
    assert not guard.input_fresh(0.25)
    assert not guard.observe(0.3, play, False, phase)
    assert not guard.observe(0.35, _play(rush=True), False, roll)
    assert not guard.observe(0.4, play, False, phase)
    assert not guard.observe(0.45, play, False, phase)
    assert guard.observe(0.5, play, False, phase)


def test_recognized_exit_stays_input_free_until_normal_hud_recovers():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    rush = _start(guard, rush=True)
    normal = replace(rush, is_rush=False)
    phase = GuardedSceneEvidence(full_hud=True, phase_confirmed=True)
    assert not guard.observe(0.3, normal, False, phase)
    assert not guard.observe(0.4, normal, False, phase)
    assert guard.observe(0.5, normal, False, phase)

    flash = _hud()
    for y in (175, 270, 385, 500):
        flash[y:y + 23, 382:899] = (20, 160, 240)
    masked = replace(_play(), is_transition=True, is_rush_transition=True)
    exit_flash = guarded_scene_evidence(flash, masked, normal, VisionConfig(), check_rush_exit=True)
    assert exit_flash.rush_exit_flash
    for tick in range(6, 17):
        t = tick / 10
        assert not guard.observe(t, masked, False, exit_flash)
        assert not guard.input_fresh(t)
        assert guard.stop_reason(t) is None
    assert not guard.observe(1.65, normal, False, phase)
    assert not guard.observe(1.70, normal, False, phase)
    assert guard.observe(1.75, normal, False, phase)


def test_verified_rush_exit_extension_has_an_absolute_limit():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    _start(guard, rush=True)
    masked = replace(_play(), is_transition=True, is_rush_transition=True)
    exit_flash = GuardedSceneEvidence(full_hud=True, rush_exit_flash=True)
    for tick in range(3, 15):
        t = tick / 10
        assert not guard.observe(t, masked, False, exit_flash)
        assert guard.stop_reason(t) is None
    assert not guard.observe(1.51, masked, False, exit_flash)
    assert guard.stop_reason(1.51) is not None


def test_verified_rush_entry_can_cross_750_ms_only_with_continuous_flash_and_phase_confirmation():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    normal = _start(guard)
    masked = replace(_play(rush=True), is_transition=True, is_rush_transition=True)
    entry_flash = GuardedSceneEvidence(full_hud=True, rush_flash=True)
    for tick in range(3, 14):
        t = tick / 10
        assert not guard.observe(t, masked, False, entry_flash)
        assert not guard.input_fresh(t)
        assert guard.stop_reason(t) is None
    rush = replace(normal, is_rush=True)
    phase = GuardedSceneEvidence(full_hud=True, phase_confirmed=True)
    assert not guard.observe(1.35, rush, False, phase)
    assert not guard.observe(1.4, rush, False, phase)
    assert guard.observe(1.45, rush, False, phase)


def test_extended_flash_cannot_survive_lost_hud_or_conflicting_phase():
    for conflicting in (False, True):
        guard = GuardedSingleRun(15, 0.0, lambda: None)
        rush = _start(guard, rush=True)
        masked = replace(_play(), is_transition=True, is_rush_transition=True)
        exit_flash = GuardedSceneEvidence(full_hud=True, rush_exit_flash=True)
        for tick in range(3, 11):
            assert not guard.observe(tick / 10, masked, False, exit_flash)
        evidence = GuardedSceneEvidence(full_hud=conflicting, rush_flash=conflicting)
        assert not guard.observe(1.08, replace(masked, is_rush=conflicting), False, evidence)
        assert guard.stop_reason(1.08) is not None
        assert not guard.observe(1.1, rush, False, GuardedSceneEvidence(full_hud=True, phase_confirmed=True))


def test_unknown_frame_stops_during_a_previously_confirmed_roll():
    guard = GuardedSingleRun(15, 0.0, lambda: None)
    play = _start(guard, rush=True)
    assert not guard.observe(0.25, _play(rush=True), False, GuardedSceneEvidence(full_hud=True, rush_roll=True))
    assert not guard.observe(0.3, replace(play, state=GameState.UNKNOWN), False)
    assert guard.stop_reason(0.3) is not None
    assert not guard.observe(0.35, play, False)
