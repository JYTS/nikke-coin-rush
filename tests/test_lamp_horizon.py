from dataclasses import replace

import pytest

from coinrush.bot.lamp_horizon import LampHorizon, LampHorizonTracker
from coinrush.bot.lamp_layout import LampFeature, LampObserver, LampSample
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.sim.physics import SimChandelier, SimCliff, SimWorld
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import (
    BBox, Chandelier, CliffSegment, FramePerception, GameState, Obstacle, PlayerState,
)

VISION = VisionConfig()
REF = VISION.ref_player_x
LEFT, RIGHT = VISION.playfield_x1 + 4, VISION.playfield_x2 - 4


def frame(t, edge=410, end=1600, lamps=(), *, other_gaps=(), obstacles=(), vx=500):
    gaps = tuple(CliffSegment(max(LEFT, a), min(RIGHT, b)) for a, b in ((edge, end), *other_gaps)
                 if min(RIGHT, b) > max(LEFT, a))
    ground = not any(gap.x1 <= REF < gap.x2 for gap in gaps)
    chandeliers = tuple(Chandelier(box, box.cx, float(box.y2), box.cx - REF) for x in lamps
                        if (box := BBox(max(LEFT, x - 73), 244, min(RIGHT, x + 73), 320)).w >= 35)
    player = PlayerState(True, BBox(421, 425, 469, 470), 470, False, False)
    p = FramePerception(GameState.PLAYING, 1.0, player, ground, gaps, None, obstacles, chandeliers, (), 0)
    return TrackedState(t, p, vx, 470, 0, False, chandeliers)


def test_visible_requires_consecutive_shape_and_returns_only_current_sorted_detections():
    tracker = LampHorizonTracker(VISION)
    for i in range(3):
        ts = frame(i * .04, 410 - i * 20, lamps=(780 - i * 20, 570 - i * 20))
        result = tracker.update(ts)
        if i < 2:
            assert result.visible == ()
            assert result.observed_lamps == 0
    assert result.open_cliff
    assert result.visible == tuple(reversed(ts.valid_chandeliers))
    assert result.observed_lamps == 2

    hidden = tracker.update(frame(.12, 350))
    assert hidden.visible == ()
    assert hidden.observed_lamps == 2
    assert tracker.update(frame(.16, 330, lamps=(490,))).visible == ()
    ts = frame(.20, 310, lamps=(470,))
    assert tracker.update(ts).visible == ts.valid_chandeliers


def test_right_clipped_lamp_needs_consistent_motion_and_reveal():
    tracker = LampHorizonTracker(VISION)
    for i, x in enumerate((925, 905, 885)):
        ts = frame(i * .04, 410 - i * 20, lamps=(x,))
        result = tracker.update(ts)
        if i < 2:
            assert result.visible == ()
    assert result.visible == ts.valid_chandeliers
    assert result.visible[0].bbox.x2 == RIGHT
    assert result.visible[0].bbox.w < 120
    assert result.observed_lamps == 1


@pytest.mark.parametrize("noise", ["static_clip", "horizontal_jump", "inconsistent_shape", "single_coin_group"])
def test_unreliable_contours_never_become_candidates(noise):
    tracker = LampHorizonTracker(VISION)
    for i in range(6):
        lamps = {
            "static_clip": (895,), "horizontal_jump": ((925, 905, 840, 865, 740, 630)[i],),
            "inconsistent_shape": (925 - i * 20,),
            "single_coin_group": (740 - i * 20,) if i == 3 else (),
        }[noise]
        ts = frame(i * .04, 410 - i * 20, lamps=lamps)
        if noise == "inconsistent_shape" and i % 2:
            [lamp] = ts.valid_chandeliers
            ts = replace(ts, valid_chandeliers=(replace(lamp, bbox=replace(lamp.bbox, y1=225, y2=340)),))
        result = tracker.update(ts)
        assert result.visible == ()
        assert result.observed_lamps == 0


def test_bank_requires_continuous_visible_clear_terrain_and_is_revoked_immediately():
    tracker = LampHorizonTracker(VISION)
    for i in range(9):
        edge = 410 - i * 20
        end = 790 - i * 20 if i < 2 else 750 - i * 20 if i >= 5 else 1500
        result = tracker.update(frame(i * .04, edge, end))
        if i < 8:
            assert result.bank_px is None
        if i == 3:
            assert result.open_cliff
    assert result.bank_px == 750 - 8 * 20 - REF
    assert not result.open_cliff

    bank = 750 - 9 * 20
    table = Obstacle("table", BBox(bank + 15, 520, bank + 55, 562), bank + 15 - REF)
    result = tracker.update(frame(.36, 230, bank, obstacles=(table,)))
    assert result.bank_px is None
    open_frame = frame(.40, 210, obstacles=(table,))
    assert not tracker.update(open_frame).open_cliff
    assert not tracker.update(replace(open_frame, t=.44)).open_cliff


def test_short_island_and_adjacent_cliff_do_not_supply_landing_or_lamps():
    tracker = LampHorizonTracker(VISION)
    for i in range(7):
        dx = i * 20
        ts = frame(i * .04, 410 - dx, 680 - dx, lamps=(540 - dx, 810 - dx),
                   other_gaps=((720 - dx, 1200),))
        result = tracker.update(ts)
        assert result.bank_px is None
        assert not result.open_cliff
        assert all(lamp.bbox.cx < 680 - dx for lamp in result.visible)
    assert result.observed_lamps == 1


def test_crossing_starts_next_cliff_with_fresh_evidence():
    tracker = LampHorizonTracker(VISION)
    for i in range(18):
        dx = i * 20
        ts = frame(i * .04, 415 - dx, 560 - dx, lamps=(520 - dx, 790 - dx),
                   other_gaps=((690 - dx, 1600),))
        result = tracker.update(ts)
        if i == 4:
            assert result.observed_lamps == 1
            assert result.bank_px == 35
        if i == 6:
            assert result.observed_lamps == 0
            assert result.bank_px is None
        if i == 8:
            assert result.observed_lamps == 1
            assert result.first_px == 100
    assert result.observed_lamps == 1
    assert result.open_cliff


def test_floor_flicker_or_missing_geometry_suppresses_current_confidence():
    tracker = LampHorizonTracker(VISION)
    for i in range(3):
        result = tracker.update(frame(i * .04, 410 - i * 20, lamps=(710 - i * 20,)))
    assert result.visible and result.open_cliff
    ts = frame(.12, 350, lamps=(650,))
    assert tracker.update(replace(ts, perception=replace(ts.perception, has_ground_under_player=True))) == LampHorizon()
    ts = frame(.16, 330, lamps=(630,))
    assert tracker.update(replace(ts, perception=replace(ts.perception, cliffs=()))) == LampHorizon()
    result = tracker.update(frame(.20, 310, lamps=(610,)))
    assert result.visible == ()
    assert not result.open_cliff
    assert result.bank_px is None


def test_false_floor_fragment_cannot_finish_an_open_cliff():
    tracker = LampHorizonTracker(VISION)
    for i in range(3):
        result = tracker.update(frame(i * .04, 410 - i * 20, lamps=(730 - i * 20,)))
    assert result.open_cliff and result.observed_lamps == 1

    ts = frame(.12, 350, 430, lamps=(670,), other_gaps=((440, 1600),))
    assert tracker.update(ts) == LampHorizon()

    result = tracker.update(frame(.16, 330, lamps=(650,)))
    assert (result.visible, result.observed_lamps) == ((), 1)
    ts = frame(.20, 310, lamps=(630,))
    result = tracker.update(ts)
    assert result.open_cliff and result.visible == ts.valid_chandeliers


@pytest.mark.parametrize("lead, confirmed_at", [(230, 4), (340, 7)])
def test_single_lookalike_cannot_block_a_later_true_first_lamp(lead, confirmed_at):
    tracker = LampHorizonTracker(VISION)
    assert tracker.update(frame(0, 650, lamps=(810,))).observed_lamps == 0
    for i in range(1, confirmed_at + 1):
        edge = 650 - i * 20
        result = tracker.update(frame(i * .04, edge, lamps=(edge + lead,)))
    assert result.visible
    assert result.observed_lamps == 1
    assert result.first_px == lead


def test_overlapping_contours_cannot_confirm_two_lamps_inside_minimum_spacing():
    tracker = LampHorizonTracker(VISION)
    for i in range(4):
        ts = frame(i * .04, 410 - i * 20, lamps=(680 - i * 20, 610 - i * 20))
        result = tracker.update(ts)
        if i >= 2:
            assert result.visible == (ts.valid_chandeliers[1],)
            assert result.observed_lamps == 1


def test_late_visible_lamp_is_not_reported_as_first_when_the_leading_span_was_hidden():
    tracker = LampHorizonTracker(VISION)
    for i in range(12):
        edge = 710 - 20 * i
        ts = frame(i * .04, edge, lamps=(edge + 310,))
        player = replace(ts.perception.player, shielded=i < 9)
        result = tracker.update(replace(ts, perception=replace(ts.perception, player=player)))
    assert result.observed_lamps == 1
    assert result.visible
    assert result.first_px is None


@pytest.mark.parametrize("stop", ["transition", "rush", "paused", "settlement", "gap", "reverse", "duplicate",
                                  "invalid", "reset"])
def test_temporal_and_game_boundaries_expire_confidence(stop):
    tracker = LampHorizonTracker(VISION)
    for i in range(3):
        result = tracker.update(frame(i * .04, 410 - i * 20, lamps=(730 - i * 20,)))
    assert result.visible
    ts = frame(.12, 350, lamps=(670,))
    if stop in ("transition", "rush"):
        ts = replace(ts, perception=replace(ts.perception, **{"is_" + stop: True}))
    if stop in ("paused", "settlement"):
        ts = replace(ts, perception=replace(ts.perception, state=GameState(stop)))
    if stop in ("gap", "reverse", "duplicate", "invalid"):
        ts = replace(ts, t={"gap": .3, "reverse": .05, "duplicate": .08, "invalid": float("nan")}[stop])
    if stop == "reset":
        tracker.reset()
    assert tracker.update(ts) == LampHorizon()
    assert tracker.update(frame(.14 if stop != "gap" else .32, 340, lamps=(660,))).visible == ()


def test_cutoff_hint_reuses_independent_run_support_until_next_real_lamp_confirms(monkeypatch):
    def no_records(*args):
        pytest.fail("live observation accessed record data")

    monkeypatch.setattr(LampObserver, "_record", no_records)
    monkeypatch.setattr(LampObserver, "summary", no_records)
    feature = LampFeature(80, 320, frozenset(), frozenset())
    library = tuple(LampSample(run_id, feature, "multi", 300, spacing)
                    for run_id, spacing in (("1", 414), ("1", 420), ("2", 425), ("3", 434)))
    tracker = LampHorizonTracker(VISION, library)
    scarce = LampHorizonTracker(VISION, library[:3])
    for i in range(15):
        edge = 720 - i * 32
        ts = frame(i * .04, edge, lamps=(edge + 80, edge + 505), vx=800)
        result = tracker.update(ts)
        assert scarce.update(ts).spacing_px is None
        if i == 3:
            assert (result.first_px, result.spacing_px, result.support) == (80, (414, 434), 3)
            assert result.visible == ts.valid_chandeliers
        if i >= 12:
            assert result.observed_lamps == 2
            assert (result.spacing_px, result.support) == (None, 0)
    tracker.reset()
    assert tracker.update(frame(.7, 240)).spacing_px is None


def test_simulator_supplies_visible_candidates_without_templates_and_without_known_bank():
    world = SimWorld((SimCliff(380, 1600),), (), (SimChandelier(1, 430, 576),))
    perception = PerceptionTracker(vision_cfg=VISION)
    tracker = LampHorizonTracker(VISION)
    saw_candidate_over_void = False
    for _ in range(35):
        world.step(.025, desired_space_down=False)
        ts = perception.update(world.t, world.observe())
        result = tracker.update(ts)
        assert result.bank_px is None
        assert result.spacing_px is None
        if result.open_cliff and result.visible:
            assert all(lamp in ts.valid_chandeliers for lamp in result.visible)
            saw_candidate_over_void = True
    assert saw_candidate_over_void
