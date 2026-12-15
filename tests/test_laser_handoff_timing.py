"""Offline regression and timing audit for a long laser under two lamps."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product
from random import Random

import pytest

from coinrush.bot.cliff_route import CliffPlan
from coinrush.bot.config import BotConfig
from coinrush.bot.laser_handoff import LaserHandoff
from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.tracker import PerceptionTracker, predict_ballistic_y
from coinrush.sim.physics import NoiseProfile, SimChandelier, SimCliff, SimObstacle, SimWorld, WorldConfig
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import FramePerception, GameState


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
    decisions: tuple[ActionDecision, ...]
    relay_plans: tuple[tuple[int, CliffPlan], ...]
    pit_death: bool
    rng_state: object | None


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
    cliff: bool = False,
    planning: str | None = None,
    steep_claw: bool = False,
    claw_vx_px_s: float = WorldConfig.claw_vx_px_s,
    second_hook_earlier_s: float = 0.0,
    noise_seed: int | None = None,
    jitter_seed: int | None = None,
    edit_perception: Callable[[int, FramePerception], FramePerception | None] | None = None,
) -> HandoffResult:
    cfg = BotConfig(target_fps=fps, default_vx_px_s=speed, enable_human_jitter=jitter_seed is not None)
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
        cliffs=(SimCliff(first_x + 250.0, second_x + 210.0),) if cliff else (),
        obstacles=beams,
        chandeliers=lamps,
        world_cfg=WorldConfig(
            sim_fps=fps,
            start_vx_px_s=speed,
            max_vx_px_s=speed,
            grapple_lag_s=lag_s,
            swing_detach_rel_x=detach_x,
            swing_launch_vy_px_s=launch_vy,
            claw_vx_px_s=claw_vx_px_s,
            max_episode_s=2.6,
            claw_slope=1.19 if steep_claw else 1.0,
            hand_dx_px=45.0 if steep_claw else 20.0,
            hand_dy_px=31.0 if steep_claw else 25.0,
            second_grapple_lag_s=max(.004, lag_s - second_hook_earlier_s) if second_hook_earlier_s else None,
        ),
        noise_cfg=NoiseProfile(enabled=noise_seed is not None),
        noise_rng=Random(noise_seed),
    )
    tracker = PerceptionTracker(cfg)
    rng = Random(jitter_seed)
    policy = BotPolicy(cfg, rng=rng)
    if planning is not None:
        policy.enable_lamp_planning(
            VisionConfig(), active=planning in ("active", "release"),
            strategy="release" if planning == "release" else "route",
        )
    caught: set[int] = set()
    decisions: list[ActionDecision] = []
    relay_plans: list[tuple[int, CliffPlan]] = []
    first_detach = None
    first_key_up = None
    next_lamp_visible = False
    landed_in_gap = False
    while not world.done:
        perception = world.observe()
        if edit_perception is not None:
            perception = edit_perception(len(decisions), perception)
        if perception is None:
            decision = decisions[-1] if decisions else ActionDecision(False, "IDLE", "hold_none")
        else:
            ts = tracker.update(world.t, perception)
            decision = policy.step(ts)
            plan = policy.last_cliff_plan
            if plan is not None and plan.route == "laser_relay":
                relay_plans.append((len(decisions), plan))
            if decision.reason == "grapple_release" and first_key_up is None:
                first_key_up = world.t
                next_lamp_visible = any(lamp.dist_px > 0.0 for lamp in ts.valid_chandeliers)
        decisions.append(decision)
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
        tuple(decisions), tuple(relay_plans), bool(world.death_cause and world.death_cause.startswith("fell_in_cliff")),
        rng.getstate() if jitter_seed is not None else None,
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


_LATE_SECOND_HOOK = (754, 752, 30, .042, -95, -1000, -12)


def test_only_active_mode_can_send_the_earlier_hook() -> None:
    baseline = _run_handoff(*_LATE_SECOND_HOOK, jitter_seed=3)
    shadow = _run_handoff(*_LATE_SECOND_HOOK, planning="shadow", jitter_seed=3)
    assert replace(shadow, relay_plans=()) == baseline
    (index, suggestion), = shadow.relay_plans
    assert suggestion.action == "hook" and not suggestion.applied
    assert not shadow.decisions[index].desired_space_down

    active = _run_handoff(*_LATE_SECOND_HOOK, planning="active", jitter_seed=3)
    assert active.decisions[:index] == baseline.decisions[:index]
    assert active.relay_plans == ((index, replace(suggestion, applied=True)),)
    assert active.decisions[index] == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.hits == active.whiffs == 0 and baseline.hits == 1
    assert not _run_handoff(*_LATE_SECOND_HOOK, planning="release").relay_plans


@pytest.mark.parametrize("geometry", ["landing_gap", "one_lamp", "cliff"])
def test_relay_requires_the_same_continuous_beam_and_a_new_lamp(geometry: str) -> None:
    options = dict(landing_gap=geometry == "landing_gap", second_lamp=geometry != "one_lamp", cliff=geometry == "cliff")
    result = _run_handoff(*_LATE_SECOND_HOOK, planning="active", **options)
    assert not result.relay_plans


@pytest.mark.parametrize("fault", [
    "missing_player", "vertical_spike", "shield", "lamp_jump", "missing_beam", "missing_frame", "rush", "settlement",
])
def test_relay_abstains_when_a_window_frame_loses_visual_evidence(fault: str) -> None:
    control = _run_handoff(*_LATE_SECOND_HOOK, planning="active")
    (index, _), = control.relay_plans

    def disrupt(frame: int, p: FramePerception) -> FramePerception | None:
        if fault == "missing_frame" and frame == index - 1:
            return None
        if frame != index:
            return p
        if fault == "rush":
            return replace(p, is_rush=True)
        if fault == "settlement":
            return replace(p, state=GameState.SETTLEMENT)
        player = p.player
        if fault == "missing_player":
            return replace(p, player=replace(player, detected=False, bbox=None, feet_y=None))
        if fault == "vertical_spike":
            box = player.bbox
            assert box is not None and player.feet_y is not None
            box = replace(box, y1=box.y1 + 29, y2=box.y2 + 29)
            return replace(p, player=replace(player, bbox=box, feet_y=player.feet_y + 29))
        if fault == "shield":
            return replace(p, player=replace(player, shielded=True))
        if fault == "lamp_jump":
            lamps = tuple(replace(ch, bbox=replace(ch.bbox, y1=ch.bbox.y1 + 15, y2=ch.bbox.y2 + 15))
                          for ch in p.chandeliers)
            return replace(p, chandeliers=lamps)
        return replace(p, obstacles=())

    result = _run_handoff(*_LATE_SECOND_HOOK, planning="active", edit_perception=disrupt)
    assert not result.relay_plans


@pytest.mark.parametrize(("method", "mode"), [
    ("record_hook", "shadow"), ("observe_hold", "shadow"), ("observe_hold", "active"),
    ("observe", "active"), ("reset", "active"),
])
def test_optional_relay_failure_preserves_the_baseline(monkeypatch, method: str, mode: str) -> None:
    baseline = _run_handoff(*_LATE_SECOND_HOOK, jitter_seed=3)
    shadow = _run_handoff(*_LATE_SECOND_HOOK, planning="shadow", jitter_seed=3)
    (candidate, _), = shadow.relay_plans
    failure_frame = {
        "record_hook": next(i for i, dec in enumerate(baseline.decisions) if dec.reason == "grapple_chandelier"),
        "observe_hold": next(i for i, dec in enumerate(baseline.decisions) if dec.reason == "grapple_release"),
        "observe": candidate,
        "reset": candidate,
    }[method]
    frame = -1

    def record_frame(index: int, p: FramePerception) -> FramePerception:
        nonlocal frame
        frame = index
        return p

    original = getattr(LaserHandoff, method)

    def fail_at_frame(self, *args, **kwargs):
        if frame == failure_frame:
            raise RuntimeError("synthetic laser analysis failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LaserHandoff, method, fail_at_frame)
    result = _run_handoff(*_LATE_SECOND_HOOK, planning=mode, jitter_seed=3, edit_perception=record_frame)
    assert replace(result, relay_plans=()) == baseline
    (error_frame, plan), = result.relay_plans
    assert error_frame == failure_frame and plan.reason == "planner_error" and not plan.applied


def test_optional_relay_reset_failure_discards_the_observer(monkeypatch) -> None:
    policy = BotPolicy()
    policy.enable_lamp_planning(VisionConfig())

    def fail(_self):
        raise RuntimeError("synthetic laser analysis reset failure")

    monkeypatch.setattr(LaserHandoff, "reset", fail)
    policy.reset()
    assert policy.last_cliff_plan is not None and policy.last_cliff_plan.reason == "planner_error"
    policy.reset()
    assert policy.last_cliff_plan is None


@pytest.mark.parametrize(("scenario", "steep_claw", "earlier"), [
    ((725, 796, 36, .039, -98, -895, 6), True, .004),
    ((820, 850, 36, .039, -115, -895, 6), True, .004),
    ((910, 796, 36, .039, -115, -975, 6), False, .012),
], ids=["preserves-no-damage", "preserves-no-whiff", "covers-fitting-margin"])
def test_relay_does_not_advance_a_hook_that_now_extends_faster(
    scenario: tuple, steep_claw: bool, earlier: float,
) -> None:
    options = dict(steep_claw=steep_claw, noise_seed=91, second_hook_earlier_s=earlier)
    baseline = _run_handoff(*scenario, **options)
    active = _run_handoff(*scenario, planning="active", **options)
    assert active == baseline
    assert baseline.hits == baseline.whiffs == 0


def test_existing_relay_can_save_fast_steep_claw_after_a_short_delay() -> None:
    scenario = (754, 802, 48, .015, -115, -895, 6)
    options = dict(steep_claw=True, claw_vx_px_s=2275.0, noise_seed=91)
    off = _run_handoff(*scenario, **options)
    active = _run_handoff(*scenario, planning="active", **options)

    assert off.hits == 1 and off.whiffs == 0
    assert active.hits == active.whiffs == 0
    assert active.caught == {1, 2}
    assert any(plan.applied for _, plan in active.relay_plans)


@pytest.mark.parametrize("steep_claw", [False, True], ids=["shallow", "steep"])
def test_calibrated_relay_preserves_safety_on_the_standard_grid(steep_claw: bool) -> None:
    totals = _relay_audit(holdout=False, steep_claw=steep_claw, noise_seed=None)
    assert totals["runs"] == 576 and totals["active_hits"] <= totals["baseline_hits"]
    assert totals["interventions"] >= totals["rescued"]
    if not steep_claw:
        assert totals["rescued"] > 0
    assert all(totals[key] == 0 for key in ("new_hits", "new_whiffs", "new_falls", "changed_first"))


def _handoff_cases(*, holdout: bool):
    if holdout:
        return product(
            (725, 820, 910), (720, 760, 796, 825, 850), (36, 48, 55), (.016, .027, .039),
            (-98, -115), (-895, -975), (6,),
        )
    return product(
        (754, 865), (752, 778, 802), (30, 40, 60), (.012, .022, .032, .042),
        (-95, -120), (-850, -1000), (-12, 12),
    )


def _relay_audit(
    *, holdout: bool, steep_claw: bool, noise_seed: int | None, second_hook_earlier_s: float = 0.0,
) -> Counter:
    totals = Counter()
    for params in _handoff_cases(holdout=holdout):
        options = dict(steep_claw=steep_claw, noise_seed=noise_seed, second_hook_earlier_s=second_hook_earlier_s)
        baseline = _run_handoff(*params, **options)
        active = _run_handoff(*params, planning="active", **options)
        totals.update({
            "runs": 1,
            "baseline_hits": baseline.hits,
            "active_hits": active.hits,
            "baseline_whiffs": baseline.whiffs,
            "active_whiffs": active.whiffs,
            "rescued": active.hits < baseline.hits,
            "new_hits": active.hits > baseline.hits,
            "new_whiffs": active.whiffs > baseline.whiffs,
            "new_falls": active.pit_death and not baseline.pit_death,
            "changed_first": (
                active.first_detach != baseline.first_detach or active.first_key_up != baseline.first_key_up
            ),
            "interventions": sum(plan.applied for _, plan in active.relay_plans),
        })
    return totals


def _print_timing_audit() -> None:
    # Use the same synthetic track for each probe and change only one input phase.
    names = ("baseline", "jump_earlier", "jump_later", "claw_earlier", "claw_later",
             "release_340ms", "release_430ms", "release_900ms")
    totals = {name: Counter() for name in names}
    for params in _handoff_cases(holdout=False):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay", action="store_true", help="compare active second hooks with the baseline")
    parser.add_argument("--holdout", action="store_true", help="use alternate spacings, timings and speeds")
    parser.add_argument("--steep", action="store_true", help="simulate the steeper claw")
    parser.add_argument("--noise-seed", type=int, help="enable repeatable noisy observations")
    parser.add_argument("--second-hook-earlier-ms", type=float, default=0.0, help="reduce delay only for the second hook")
    args = parser.parse_args()
    if args.relay:
        result = _relay_audit(
            holdout=args.holdout, steep_claw=args.steep, noise_seed=args.noise_seed,
            second_hook_earlier_s=args.second_hook_earlier_ms / 1000.0,
        )
        print("\t".join(result))
        print("\t".join(str(value) for value in result.values()))
    else:
        _print_timing_audit()
