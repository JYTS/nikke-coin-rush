from dataclasses import replace

import pytest

from coinrush.sim.hook_contact_calibration import RopeSegment
from coinrush.sim.rope_contact_window import ExtensionSample, observed_contact, project_contact
from coinrush.vision.types import BBox


def extension(t, cross_x, tip_x, lamp_left, lamp_right, *, idx=0):
    x = 490
    y = 269 + round(1.2 * (cross_x - x))
    tip_y = y - round(1.2 * (tip_x - x))
    return ExtensionSample(t, RopeSegment((x, y), (tip_x, tip_y)),
                           BBox(lamp_left, 250, lamp_right, 324), (tip_x, tip_y),
                           frame_idx=idx, shot_id="shot", lamp_id="lamp")


def test_high_claw_preserves_late_rope_candidate():
    # Synthetic overshoot and descending wrist, shaped like the f70 regression.
    prev = extension(0.103, 585, 675, 637, 783)
    curr = extension(0.121, 600, 710, 621, 767, idx=1)

    margins = observed_contact(curr)
    assert margins.tip_px < -90
    assert margins.rope_px == pytest.approx(-21)

    forecast = project_contact(prev, curr)
    assert forecast.tip_s is None
    assert forecast.rope_s == pytest.approx((0.018 * 21 / 31, 1 / 60))
    assert project_contact(prev, curr, clearance_px=8).rope_s is None


def test_point_hit_and_rope_hit_are_distinct():
    point = observed_contact(extension(0.1, 665, 635, 600, 745))
    assert point.tip_px > 0
    assert point.rope_px == pytest.approx(-30)

    rope = observed_contact(extension(0.1, 620, 750, 616, 762))
    assert rope.tip_px < 0
    assert rope.rope_px == pytest.approx(4)


def test_only_corroborated_claw_extends_the_visible_segment():
    sample = ExtensionSample(0.1, RopeSegment((490, 401), (590, 281)),
                             BBox(590, 250, 750, 324))
    visible = observed_contact(sample)
    assert visible.tip_px is None
    assert visible.rope_px == pytest.approx(-10)

    tracked = observed_contact(replace(sample, claw=(650, 209)))
    assert tracked.rope_px == pytest.approx(10)
    assert observed_contact(replace(sample, claw=(650, 230))) is None


def test_projection_can_cross_a_lamp_between_the_two_horizon_endpoints():
    prev = extension(0.100, 590, 660, 632, 644)
    curr = extension(0.110, 610, 690, 614, 626, idx=1)
    other_prev = replace(prev, lamp=BBox(780, 250, 792, 324))
    other_curr = replace(curr, lamp=BBox(762, 250, 774, 324))

    assert project_contact(prev, curr).rope_s == pytest.approx((4 / 3800, 16 / 3800))
    assert project_contact(prev, curr, clearance_px=8).rope_s is None
    assert project_contact(other_prev, other_curr, clearance_px=-8).rope_s is None


@pytest.mark.parametrize("change", [
    {"claw": None},
    {"claw": (650, 235)},
    {"capture_s": 0.170},
    {"capture_s": 0.100},
    {"frame_idx": 2},
    {"frame_idx": None},
    {"shot_id": "other shot"},
    {"shot_id": None},
    {"lamp_id": "other lamp"},
    {"lamp_id": None},
    {"rope": RopeSegment((490, 350), (490, 100))},
])
def test_projection_abstains_when_evidence_is_inadequate(change):
    prev = extension(0.100, 590, 650, 635, 781)
    curr = extension(0.120, 600, 690, 622, 768, idx=1)
    assert project_contact(prev, replace(curr, **change)) is None


def test_projection_abstains_on_retreat_or_excess_horizon():
    prev = extension(0.100, 590, 710, 635, 781)
    retreat = extension(0.120, 565, 690, 622, 768, idx=1)
    extending = extension(0.120, 610, 739, 622, 768, idx=1)

    default_window = project_contact(prev, extending)
    assert default_window is not None
    assert default_window.rope_s is not None
    assert project_contact(prev, retreat) is None
    assert project_contact(prev, extending, horizon_s=0.038) is None


def test_projection_abstains_on_implausible_lamp_jump_with_same_id():
    prev = extension(0.100, 590, 660, 880, 892)
    curr = extension(0.110, 610, 690, 710, 722, idx=1)
    assert project_contact(prev, curr) is None


def test_aligned_claw_behind_visible_rope_does_not_shorten_it():
    sample = ExtensionSample(0.1, RopeSegment((490, 401), (605, 263)),
                             BBox(598, 250, 745, 324))

    assert observed_contact(sample).rope_px == pytest.approx(2)
    with_claw = replace(sample, claw=(597, 272.6))
    assert observed_contact(with_claw).rope_px == pytest.approx(2)
