"""Offline regression and timing audit for a long laser under two lamps."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import PerceptionTracker, predict_ballistic_y
from coinrush.sim.physics import SimChandelier, SimObstacle, SimWorld, WorldConfig


@dataclass(frozen=True)
class Detach:
    t: float
    feet: float
    vy: float


@dataclass(frozen=True)
class HandoffResult:
    caught: frozenset[int]
    grapples: int
    hits: int
    whiffs: int
    first_detach: Detach | None
    first_key_up: float | None
    next_lamp_visible_at_key_up: bool
    landed_in_gap: bool


def _run_handoff(
    speed: float,
    spacing: float,
    fps: int,
    lag_s: float,
    detach_x: float,
    launch_vy: float = -900.0,
    start_offset: float = 0.0,
    *,
    probe: str = "baseline",
    second_lamp: bool = True,
    landing_gap: bool = False,
) -> HandoffResult:
    cfg = BotConfig(target_fps=fps, default_vx_px_s=speed, enable_human_jitter=False)
    step_s = 1.0 / fps
    probes = {
        "jump_earlier": ("obs_jump_ttc_s", cfg.obs_jump_ttc_s + step_s),
        "jump_later": ("obs_jump_ttc_s", cfg.obs_jump_ttc_s - step_s),
        "claw_earlier": ("grapple_after_jump_min_s", cfg.grapple_after_jump_min_s - step_s),
        "claw_later": ("grapple_after_jump_min_s", cfg.grapple_after_jump_min_s + step_s),
        "release_340ms": ("grapple_max_hold_s", 0.34),
        "release_430ms": ("grapple_max_hold_s", 0.43),
        "release_900ms": ("grapple_max_hold_s", 0.90),
    }
    field, original = "", 0.0
    if probe != "baseline":
        field, changed = probes[probe]
        original = getattr(cfg, field)
        setattr(cfg, field, changed)

    first_x = 490.0 + start_offset
    second_x = first_x + spacing
    lamps = (SimChandelier(1, first_x - 73.0, first_x + 73.0),)
    if second_lamp:
        lamps += (SimChandelier(2, second_x - 73.0, second_x + 73.0),)
    if landing_gap:
        left_end, right_start = first_x + 235.0, second_x + 70.0
        beams = (
            SimObstacle("laser", first_x - 212.0, left_end, 539.0, 552.0),
            SimObstacle("laser", right_start, second_x + 212.0, 539.0, 552.0),
        )
    else:
        beams = (SimObstacle("laser", first_x - 212.0, second_x + 212.0, 539.0, 552.0),)
    world = SimWorld(
        cliffs=(),
        obstacles=beams,
        chandeliers=lamps,
        world_cfg=WorldConfig(
            sim_fps=fps,
            start_vx_px_s=speed,
            max_vx_px_s=speed,
            grapple_lag_s=lag_s,
            swing_detach_rel_x=detach_x,
            swing_launch_vy_px_s=launch_vy,
            max_episode_s=2.6,
        ),
    )
    tracker = PerceptionTracker(cfg)
    policy = BotPolicy(cfg)
    caught: set[int] = set()
    first_detach = None
    first_key_up = None
    next_lamp_visible = False
    landed_in_gap = False
    while not world.done:
        ts = tracker.update(world.t, world.observe())
        decision = policy.step(ts)
        if decision.reason == "grapple_release" and first_key_up is None:
            first_key_up = world.t
            next_lamp_visible = any(lamp.dist_px > 0.0 for lamp in ts.valid_chandeliers)
        previous = world.attached_ch
        world.step(step_s, decision.desired_space_down)
        if world.attached_ch is not None:
            caught.add(world.attached_ch.cid)
        if first_detach is None and previous is not None and previous.cid == 1 and world.attached_ch is None:
            first_detach = Detach(world.t, world.player_y, world.player_vy)
        if landing_gap and world.on_ground and left_end + 16.0 < world.world_x < right_start - 16.0:
            landed_in_gap = True

        first_edge_applied = (
            (field == "obs_jump_ttc_s" and world.jumps > 0)
            or (field == "grapple_after_jump_min_s" and world.grapples > 0)
            or (field == "grapple_max_hold_s" and first_key_up is not None)
        )
        if first_edge_applied:
            setattr(cfg, field, original)
            field = ""

    return HandoffResult(
        frozenset(caught), world.grapples, world.damage_hits, world.grapple_whiffs,
        first_detach, first_key_up, next_lamp_visible, landed_in_gap,
    )


def _contact_before_braking_limit(
    roll: tuple[float, float, float],
    lamp: tuple[float, float, float],
    claw: tuple[float, float, float],
    lag_s: float,
) -> bool:
    """Find the first claw contact while the character can still brake above the beam."""
    feet, fall_vy, scroll = roll
    lamp_left, lamp_right, lamp_bottom = lamp
    hand_x, hand_dy, slope = claw
    lamp_width = lamp_right - lamp_left
    claw_vx = 1900.0
    relative_vx = claw_vx + scroll
    start = max(lag_s, (lamp_left + 0.10 * lamp_width - hand_x + claw_vx * lag_s) / relative_vx)
    end = min(0.170, (lamp_right - 0.12 * lamp_width - hand_x + claw_vx * lag_s) / relative_vx)
    top = 252.0 + 0.22 * (lamp_bottom - 252.0)
    bottom = 252.0 + 0.64 * (lamp_bottom - 252.0)

    def feet_at(t: float) -> float:
        return predict_ballistic_y(feet, fall_vy, t, 3400.0, 1350.0)[0]

    def tip_at(t: float) -> float:
        return feet_at(t) - hand_dy - slope * claw_vx * (t - lag_s)

    # Even at terminal fall speed the tip moves upward for both measured slopes.
    if start > end or tip_at(start) < top or tip_at(end) > bottom:
        return False
    if tip_at(start) > bottom:
        for _ in range(18):
            mid = (start + end) * 0.5
            if tip_at(mid) > bottom:
                start = mid
            else:
                end = mid
        start = end
    # The simulator still drops after latching until the pull cancels downward speed.
    braking_drop = 250.0**2 / (2.0 * 2625.0)
    return feet_at(start) + braking_drop < 539.0 + 2.0


@pytest.mark.parametrize(
    ("speed", "spacing", "fps", "lag_s", "detach_x"),
    [
        (754, 778, 30, .012, -105),
        (754, 778, 36, .022, -105),
        (865, 772, 40, .032, -120),
        (865, 772, 60, .042, -120),
    ],
)
def test_current_policy_can_clear_long_laser_when_next_lamp_starts_out_of_view(
    speed: float, spacing: float, fps: int, lag_s: float, detach_x: float,
) -> None:
    result = _run_handoff(speed, spacing, fps, lag_s, detach_x)
    assert result.first_detach is not None
    assert result.first_key_up is not None
    assert result.first_detach.t < result.first_key_up
    assert not result.next_lamp_visible_at_key_up
    assert result.caught == {1, 2}
    assert result.grapples == 2
    assert result.hits == result.whiffs == 0


def test_current_jump_timing_avoids_an_empty_claw_at_short_delay() -> None:
    result = _run_handoff(754, 778, 40, .012, -95, -850, -12)
    assert result.caught == {1, 2}
    assert result.grapples == 2
    assert result.hits == result.whiffs == 0


def test_changing_key_up_after_auto_detach_keeps_the_contact_trajectory() -> None:
    baseline = _run_handoff(754, 778, 36, .022, -105)
    trial = _run_handoff(754, 778, 36, .022, -105, probe="release_430ms")
    assert trial.first_key_up != baseline.first_key_up
    assert trial.first_detach == baseline.first_detach
    assert trial.caught == baseline.caught == {1, 2}
    assert trial.hits == trial.whiffs == 0


def test_no_followup_claw_without_a_second_lamp() -> None:
    result = _run_handoff(754, 778, 36, .022, -105, second_lamp=False)
    assert result.caught == {1}
    assert result.grapples == 1
    assert result.whiffs == 0


def test_safe_gap_supports_landing_between_beams() -> None:
    result = _run_handoff(754, 778, 36, .022, -105, landing_gap=True)
    assert result.landed_in_gap
    assert result.hits == result.whiffs == 0


@pytest.mark.parametrize(
    ("roll", "lamp", "expected_shallow", "expected_steep"),
    [
        ((343.5, 1337, 754), (721, 868, 321), (True, True, False, False), (False, False, True, True)),
        ((325, 782, 865), (643, 789, 325), (False, False, True, True), (False, False, False, True)),
        ((360, 1276, 865), (614, 760, 323), (True, False, False, False), (True, True, True, False)),
    ],
    ids=["long-gap-first-run", "long-gap-second-run-early", "long-gap-second-run-next-frame"],
)
def test_an_earlier_contact_window_depends_on_claw_pose_and_delay(
    roll: tuple[float, float, float], lamp: tuple[float, float, float],
    expected_shallow: tuple[bool, ...], expected_steep: tuple[bool, ...],
) -> None:
    delays = (.012, .022, .032, .042)
    shallow = tuple(_contact_before_braking_limit(roll, lamp, (465, 25, 1.0), lag) for lag in delays)
    steep = tuple(_contact_before_braking_limit(roll, lamp, (490, 31, 1.19), lag) for lag in delays)
    assert shallow == expected_shallow
    assert steep == expected_steep


def _print_timing_audit() -> None:
    # Use the same synthetic track for each probe and change only one input phase.
    names = ("baseline", "jump_earlier", "jump_later", "claw_earlier", "claw_later",
             "release_340ms", "release_430ms", "release_900ms")
    totals = {name: Counter() for name in names}
    for params in product(
        (754, 865), (752, 778, 802), (30, 40, 60), (.012, .022, .032, .042), (-95, -120), (-850, -1000), (-12, 12),
    ):
        baseline = _run_handoff(*params)
        for name in names:
            result = baseline if name == "baseline" else _run_handoff(*params, probe=name)
            total = totals[name]
            total["runs"] += 1
            total["hits"] += result.hits
            total["whiffs"] += result.whiffs
            total["both"] += result.caught == {1, 2}
            total["improved"] += result.hits < baseline.hits and result.whiffs <= baseline.whiffs
            total["regressed"] += result.hits > baseline.hits or result.whiffs > baseline.whiffs
            total["detach_changed"] += result.first_detach != baseline.first_detach
    columns = ("runs", "hits", "whiffs", "both", "improved", "regressed", "detach_changed")
    print("probe", *columns, sep="\t")
    for name, total in totals.items():
        print(name, *(total[key] for key in columns), sep="\t")


if __name__ == "__main__":
    _print_timing_audit()
