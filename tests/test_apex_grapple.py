from dataclasses import replace

import pytest

from coinrush.bot import BotConfig, BotPolicy, PerceptionTracker, TrackedState
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, PlayerState


def _light(distance: int, width: int = 146) -> Chandelier:
    center = 445 + distance
    bbox = BBox(center - width // 2, 252, center + width // 2, 326)
    return Chandelier(bbox, center, bbox.y2, distance)


def _perception(
    top: int, feet: int, shield_y: int | None, light: Chandelier, *, ground: bool = False, rush: bool = False,
) -> FramePerception:
    return FramePerception(
        state=GameState.PLAYING,
        hp_ratio=0.6,
        player=PlayerState(True, BBox(420, top, 476, feet), float(feet), ground, False, shield_y),
        has_ground_under_player=ground,
        cliffs=(CliffSegment(515 if ground else 397, 885),),
        next_cliff_dist_px=70.0 if ground else 0.0,
        obstacles=(),
        chandeliers=(light,),
        collectibles=(),
        infer_ms=0.0,
        is_rush=rush,
    )


def _fixed_scroll(vx: float) -> BotConfig:
    return BotConfig(default_vx_px_s=vx, min_vx_px_s=vx, max_vx_px_s=vx, enable_human_jitter=False)


@pytest.mark.parametrize("feet_outlier", [488, 413], ids=["live-height-spike", "jpeg-redecode"])
def test_rising_shield_delays_the_distant_claw_until_the_lamp_moves_in(feet_outlier: int) -> None:
    cfg = _fixed_scroll(671.0)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    start = _perception(507, 562, None, _light(395), ground=True)
    assert policy.step(tracker.update(0.0, start)).reason == "jump_cliff"

    for t, top, feet, center, distance, reason in (
        (0.104, 427, 475, 461, 389, "tap_release"),
        (0.164, 398, 458, 431, 355, "hold_none"),
        (0.188, 381, 434, 415, 333, "hold_none"),
        (0.207, 375, feet_outlier, 408, 322, "hold_none"),
        (0.237, 365, 404, 399, 299, "hold_none"),
        (0.261, 362, 426, 396, 288, "hold_none"),
        (0.287, 343, 385, 393, 266, "hold_none"),
        (0.310, 343, 394, 393, 255, "hold_none"),
        (0.329, 339, 406, 394, 243, "grapple_chandelier"),
    ):
        tracked = tracker.update(t, _perception(top, feet, center, _light(distance)))
        assert policy.step(tracked).reason == reason


@pytest.mark.parametrize("low_box", [False, True], ids=["jpeg-box", "live-feet-displacement"])
def test_flat_apex_rejects_a_far_lamp_and_catches_on_the_usable_descent(low_box: bool) -> None:
    cfg = _fixed_scroll(745.0)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    assert policy.step(tracker.update(0.0, _perception(480, 529, None, _light(440), ground=True))).reason == "jump_cliff"
    assert policy.step(tracker.update(0.100, _perception(448, 509, None, _light(439)))).reason == "tap_release"

    for t, top, feet, center, distance in (
        (0.244, 365, 425, None, 418),
        (0.261, 362, 422, None, 411),
        (0.279, 340 if low_box else 361, 356 if low_box else 421, None, 405),
        (0.298, 361, 425 if low_box else 399, None, 399),
        (0.316, 364, 428 if low_box else 403, 403, 386),
        (0.334, 351, 431, 406, 370),
        (0.364, 372, 433, 409, 357),
        (0.383, 371, 409, 417, 332),
    ):
        tracked = tracker.update(t, _perception(top, feet, center, _light(distance)))
        assert not policy.step(tracked).desired_space_down
    usable = tracker.update(0.408, _perception(378, 416 if low_box else 426, 425, _light(320)))
    assert policy.step(usable).reason == "grapple_chandelier"


@pytest.mark.parametrize(
    "distance, feet, initial_center, center, speed, rush, expected",
    [
        (210, 405, 390, 389, 150.0, False, "grapple_chandelier"),
        (300, 404, 422, 402, -800.0, False, "hold_none"),
        (310, 450, 408, 429, 820.0, False, "grapple_chandelier"),
        (350, 431, 404, 406, 380.0, True, "grapple_chandelier"),
    ],
    ids=["near-lamp", "still-rising", "genuine-fast-fall", "rush"],
)
def test_shield_aim_preserves_surrounding_grapple_routes(
    distance: int, feet: int, initial_center: int, center: int, speed: float, rush: bool, expected: str,
) -> None:
    cfg = _fixed_scroll(745.0)
    policy = BotPolicy(cfg)
    start = _perception(480, 550, None, _light(440), ground=True)
    assert policy.step(TrackedState(0.0, start, 745.0, 550.0, 0.0, True, ())).reason == "jump_cliff"
    release = _perception(440, 497, None, _light(430))
    assert policy.step(TrackedState(0.100, release, 745.0, 497.0, -800.0, False, ())).reason == "tap_release"
    prior = _perception(360, 414, initial_center, _light(distance + 18), rush=rush)
    policy.step(TrackedState(0.276, prior, 745.0, 414.0, 0.0, False, ()))

    cast = _perception(feet - 54, feet, center, _light(distance), rush=rush)
    decision = policy.step(TrackedState(0.301, cast, 745.0, float(feet), speed, False, cast.chandeliers))
    assert decision.reason == expected


def test_a_narrow_player_highlight_cannot_trigger_calibrated_aim() -> None:
    cfg = _fixed_scroll(670.0)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    start = _perception(490, 550, None, _light(395), ground=True)
    assert policy.step(tracker.update(0.0, start)).reason == "jump_cliff"
    assert policy.step(tracker.update(0.105, _perception(415, 480, None, _light(390)))).reason == "tap_release"
    fake = _perception(346, 389, 393, _light(35, width=70))
    for t in (0.231, 0.258):
        tracked = tracker.update(t, fake)
        assert not tracked.valid_chandeliers
        assert not policy.step(tracked).desired_space_down


@pytest.mark.parametrize("frame_gap", [0.016, 0.050], ids=["60fps", "20fps"])
def test_shield_dropout_restores_the_ordinary_ray_on_the_same_frame(frame_gap: float) -> None:
    policy = BotPolicy(_fixed_scroll(745.0))
    start = _perception(480, 550, None, _light(440), ground=True)
    assert policy.step(TrackedState(0.0, start, 745.0, 550.0, 0.0, True, ())).reason == "jump_cliff"
    release = _perception(440, 497, None, _light(430))
    assert policy.step(TrackedState(0.100, release, 745.0, 497.0, -700.0, False, ())).reason == "tap_release"

    before = _perception(364, 414, round(407 - 185 * frame_gap), _light(390))
    policy.step(TrackedState(0.334 - frame_gap, before, 745.0, 414.0, 0.0, False, ()))
    distant = _perception(377, 431, 407, _light(370))
    held = policy.step(TrackedState(0.334, distant, 745.0, 431.0, 380.0, False, distant.chandeliers))
    assert held.reason == "hold_none"

    no_shield = _perception(377, 431, None, _light(353))
    catch = policy.step(TrackedState(0.358, no_shield, 745.0, 431.0, 380.0, False, no_shield.chandeliers))
    assert catch.reason == "grapple_chandelier"


def test_slow_capture_uses_the_ordinary_ray_even_with_a_visible_shield() -> None:
    policy = BotPolicy(_fixed_scroll(745.0))
    start = _perception(480, 550, None, _light(440), ground=True)
    assert policy.step(TrackedState(0.0, start, 745.0, 550.0, 0.0, True, ())).reason == "jump_cliff"
    release = _perception(440, 497, None, _light(430))
    assert policy.step(TrackedState(0.100, release, 745.0, 497.0, -700.0, False, ())).reason == "tap_release"
    before = _perception(364, 414, 390, _light(390))
    policy.step(TrackedState(0.244, before, 745.0, 414.0, 0.0, False, ()))
    distant = _perception(377, 431, 407, _light(370))
    assert policy.step(TrackedState(0.334, distant, 745.0, 431.0, 380.0, False, distant.chandeliers)).reason == "grapple_chandelier"


@pytest.mark.parametrize(
    "scenario, expected_frames",
    [
        ("displaced-box", (191,)),
        ("missing-box", (191,)),
        ("isolated-ring", (192,)),
        ("stationary-ring", (192,)),
        ("no-shield", (192,)),
        ("no-crossing", (192,)),
        ("far-lamp", (190,)),
        ("fast-fall", (191,)),
        ("late-only", ()),
    ],
)
def test_shield_aim_for_the_first_near_lamp_after_jumping_towards_a_pit(
    scenario: str, expected_frames: tuple[int, ...],
) -> None:
    # Live geometry and capture cadence around the apex, with independent
    # perturbations to the observations and crossing conditions.
    cfg = _fixed_scroll(680.0)
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    takeoff = replace(
        _perception(511, 565, None, _light(380), ground=True),
        cliffs=(CliffSegment(599, 908),),
        next_cliff_dist_px=154.0,
    )
    assert policy.step(tracker.update(0.0, takeoff)).reason == "jump_for_chandelier"
    casts = []
    for frame, t, top, feet, shield_y, distance, cliff_x1, ground in (
        (184, 0.089, 449, 490, None, 333, 543, True),
        (185, 0.119, 427, 468, None, 311, 521, True),
        (186, 0.151, 413, 454, None, 288, 499, True),
        (187, 0.193, 348, 405, None, 266, 476, True),
        (188, 0.222, 335, 390, None, 244, 454, True),
        (189, 0.253, 371, 412, 399, 221, 432, False),
        (190, 0.290, 365, 408, 395, 199, 410, False),
        (191, 0.330, 322, 378, 395, 177, 387, False),
        (192, 0.364, None, None, 406, 143, 372, False),
    ):
        if scenario == "no-shield" or (scenario == "isolated-ring" and frame != 191):
            shield_y = None
        if scenario == "stationary-ring" and shield_y is not None:
            shield_y = 395
        if scenario == "missing-box" and frame == 191:
            top = feet = None
        if scenario == "fast-fall" and frame in (189, 190, 191):
            top, feet, shield_y = {
                189: (323, 367, 351),
                190: (355, 410, 388),
                191: (392, 446, 426),
            }[frame]
        if scenario == "far-lamp" and frame >= 189:
            distance += 150
        perception = _perception(top or 0, feet or 0, shield_y, _light(distance), ground=ground)
        if top is None:
            perception = replace(
                perception,
                player=PlayerState(False, None, None, False, False, unboxed_shield_center_y=shield_y),
            )
        if scenario == "late-only" and frame == 191:
            perception = replace(perception, chandeliers=(_light(400),))
        perception = replace(
            perception,
            cliffs=(CliffSegment(460 if scenario == "no-crossing" and not ground else cliff_x1, 908),),
            next_cliff_dist_px=max(0.0, cliff_x1 - 445),
        )
        if policy.step(tracker.update(t, perception)).reason == "grapple_chandelier":
            casts.append(frame)
    assert tuple(casts) == expected_frames
