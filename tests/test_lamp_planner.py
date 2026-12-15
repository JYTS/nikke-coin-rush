from __future__ import annotations

import random
import sys
from dataclasses import FrozenInstanceError, dataclass, replace
from types import ModuleType

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.policy import ActionDecision, BotPolicy, _ray_intercepts_chandelier
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, Obstacle, PlayerState

_VISION = VisionConfig()
_REF = _VISION.ref_player_x
_SPEED = 850.0
_FRAME = 0.025


@dataclass(frozen=True)
class _Horizon:
    visible: tuple[Chandelier, ...] = ()
    open_cliff: bool = False
    bank_px: float | None = None
    first_px: float | None = None
    spacing_px: tuple[float, float] | None = None
    support: int = 0
    observed_lamps: int = 0


class _FakeHorizonTracker:
    def __init__(self, vision: VisionConfig, library: tuple | None) -> None:
        self.vision = vision
        self.library = library
        self.ticks = 0
        self.resets = 0
        self.bank: float | None = None
        self.spacing: tuple[float, float] | None = None
        self.first_px: float | None = None
        self.count = 1

    def reset(self) -> None:
        self.resets += 1

    def update(self, ts: TrackedState) -> _Horizon:
        self.ticks += 1
        visible = tuple(lamp for lamp in ts.valid_chandeliers if lamp.dist_px >= 55)
        return _Horizon(
            visible, self.bank is None, self.bank,
            self.first_px if self.spacing is None else 80.0, self.spacing,
            3 if self.spacing is not None else 0, self.count,
        )


@pytest.fixture
def fake_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("coinrush.bot.lamp_horizon")
    module.LampHorizonTracker = _FakeHorizonTracker
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _lamp(distance: float) -> Chandelier:
    cx = round(_REF + distance)
    box = BBox(cx - 73, 231, min(cx + 73, _VISION.playfield_x2 - 4), 333)
    return Chandelier(box, cx, 333, float(cx - _REF))


def _frame(t: float, center: float, lamps: tuple[Chandelier, ...], vy: float = -400.0) -> TrackedState:
    top = round(center - 27.5)
    box = BBox(_REF - 21, top, _REF + 21, top + 55)
    p = FramePerception(
        GameState.PLAYING, 0.8, PlayerState(True, box, box.y2, False, False),
        False, (CliffSegment(368, 908),), None, (), lamps, (), 0.0,
    )
    return TrackedState(t, p, _SPEED, box.y2, vy, False, lamps)


def _hold_frame(tick: int, center: float, target: float | None) -> TrackedState:
    t = tick * _FRAME
    current = _lamp(210.0 - t * _SPEED)
    distance = None if target is None else target + _SPEED * (0.3 - t)
    lamps = (current,) if distance is None or distance > 480.0 else (current, _lamp(distance))
    return _frame(t, center + 440.0 * (0.3 - t), lamps)


def _grapple(policy: BotPolicy, center: float, target: float | None, *, count: int = 11) -> None:
    first = policy.step(_frame(0.0, 449.0, (_lamp(210.0),), vy=300.0))
    assert first == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    for tick in range(1, count + 1):
        assert policy.step(_hold_frame(tick, center, target)).reason == "grapple_hold"


def test_active_policy_releases_earlier_from_visible_geometry_without_library(fake_horizon: None) -> None:
    # Some offline callers initialize the tracker at the actual scene speed.
    cfg = BotConfig(default_vx_px_s=_SPEED, enable_human_jitter=False)
    baseline = BotPolicy(cfg)
    active = BotPolicy(cfg)
    active.enable_lamp_planning(_VISION, active=True, strategy="release")
    for policy in (baseline, active):
        _grapple(policy, 350, 160, count=9)
    for tick in range(10, 13):
        frame = _hold_frame(tick, 350, 160)
        assert baseline.step(frame).reason == "grapple_hold"
        decision = active.step(frame)
        if decision.reason == "grapple_release":
            break
    else:
        pytest.fail("the enabled policy kept holding through the closing relay window")

    assert frame.t >= cfg.grapple_min_hold_s
    assert decision == ActionDecision(False, "AIRBORNE", "grapple_release")
    plan = active.last_lamp_plan
    assert plan is not None
    assert (plan.action, plan.route, plan.reason, plan.applied) == (
        "release", "relay", "relay_window_better_now", True,
    )
    assert plan.target_px == frame.valid_chandeliers[-1].dist_px
    with pytest.raises(FrozenInstanceError):
        plan.applied = False
    with pytest.raises(AttributeError):
        active.last_lamp_plan = None
    for tick in (1, 2):
        after = _frame(frame.t + tick * _FRAME, 380.0, (_lamp(170.0),), vy=650.0)
        assert not active.step(after).desired_space_down
        assert active.last_lamp_plan is None


def test_shadow_preserves_decisions_and_seed_even_when_it_suggests_release(fake_horizon: None) -> None:
    cfg = BotConfig()
    baseline_rng, shadow_rng = random.Random(31), random.Random(31)
    baseline, shadow = BotPolicy(cfg, rng=baseline_rng), BotPolicy(cfg, rng=shadow_rng)
    library = ()
    shadow.enable_lamp_planning(_VISION, library, strategy="release")
    tracker = shadow._lamp_horizon
    frames = [_frame(0.0, 449.0, (_lamp(210.0),), vy=300.0)]
    frames.extend(_hold_frame(tick, 350, 160) for tick in range(1, 20))
    frames.append(replace(frames[-1], perception=replace(frames[-1].perception, state=GameState.PAUSED)))
    suggested = False
    for frame in frames:
        assert baseline.step(frame) == shadow.step(frame)
        assert baseline_rng.getstate() == shadow_rng.getstate()
        plan = shadow.last_lamp_plan
        if plan is not None and plan.action == "release":
            assert not plan.applied
            suggested = True
    assert suggested
    assert tracker.vision is _VISION and tracker.library is library
    assert tracker.ticks == len(frames)
    assert tracker.resets == 1
    assert shadow.last_lamp_plan is None


@pytest.mark.parametrize(("center", "target", "reason"), [
    (380, 180, "recheck_after_more_hold"),
    (410, 270, "baseline_relay_window"),
])
def test_distinct_hold_timings(
    fake_horizon: None, center: float, target: float, reason: str,
) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy="release")
    _grapple(policy, center, target)
    assert policy.step(_hold_frame(12, center, target)).reason == "grapple_hold"
    plan = policy.last_lamp_plan
    assert plan is not None and (plan.action, plan.route, plan.reason) == ("baseline", "relay", reason)
    if reason == "recheck_after_more_hold":
        assert plan.wait_s == pytest.approx(_FRAME) or plan.wait_s == pytest.approx(2 * _FRAME)


def test_far_lamp_is_an_observed_wait_option_when_middle_window_is_gone(fake_horizon: None) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, active=True, strategy="release")
    _grapple(policy, 400, 75)
    frame = _hold_frame(12, 400, 75)
    lamps = frame.valid_chandeliers + (_lamp(210),)
    assert policy.step(replace(frame, perception=replace(frame.perception, chandeliers=lamps),
                               valid_chandeliers=lamps)).reason == "grapple_hold"
    plan = policy.last_lamp_plan
    assert plan is not None
    assert (plan.action, plan.route, plan.target_px, plan.applied) == ("baseline", "skip", 210.0, False)


def test_history_cannot_replace_a_visible_lamp_and_bank_needs_current_ground_evidence(fake_horizon: None) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, active=True, strategy="release")
    tracker = policy._lamp_horizon
    tracker.spacing = (420.0, 465.0)
    _grapple(policy, 390, None)
    frame = _hold_frame(12, 390, None)
    assert policy.step(frame).reason == "grapple_hold"
    plan = policy.last_lamp_plan
    assert plan is not None
    assert (plan.action, plan.reason, plan.target_px) == ("baseline", "await_visible_template_lamp", None)
    assert plan.expected_px == pytest.approx((375.0, 420.0))
    tracker.bank = 130.0
    frame = _hold_frame(13, 390, None)
    assert policy.step(frame).reason == "grapple_hold"
    assert policy.last_lamp_plan.route == "unknown"

    frame = _hold_frame(14, 390, None)
    shore = replace(frame.perception, cliffs=(CliffSegment(368, _REF + 130),))
    assert policy.step(replace(frame, perception=shore)).reason == "grapple_hold"
    plan = policy.last_lamp_plan
    assert plan is not None
    assert (plan.action, plan.route, plan.target_px, plan.applied) == ("baseline", "shore", 130.0, False)


@pytest.mark.parametrize("interrupt", ["laser", "obstacle", "lost_player", "falling", "gap", "rush", "transition", "paused"])
def test_guards_fall_back_to_baseline(fake_horizon: None, interrupt: str) -> None:
    cfg = BotConfig(enable_human_jitter=False)
    baseline, active = BotPolicy(cfg), BotPolicy(cfg)
    active.enable_lamp_planning(_VISION, strategy="release")
    for policy in (baseline, active):
        _grapple(policy, 350, 160)
    active._lamp_planning_active = True
    frame = _hold_frame(12, 350, 160)
    p = frame.perception
    if interrupt in {"laser", "obstacle"}:
        kind = "laser" if interrupt == "laser" else "table"
        p = replace(p, obstacles=(Obstacle(kind, BBox(510, 470, 690, 550), 65.0),))
    elif interrupt == "lost_player":
        p = replace(p, player=replace(p.player, detected=False, bbox=None))
    elif interrupt == "falling":
        frame = replace(frame, vy_px_s=450.0)
    elif interrupt == "gap":
        frame = replace(frame, t=0.36)
    elif interrupt == "rush":
        p = replace(p, is_rush=True)
    elif interrupt == "transition":
        p = replace(p, is_transition=True)
    elif interrupt == "paused":
        p = replace(p, state=GameState.PAUSED)
    frame = replace(frame, perception=p)
    assert active.step(frame) == baseline.step(frame)
    assert active.last_lamp_plan is None or not active.last_lamp_plan.applied


def test_mandatory_release_and_reset_use_ordinary_state_transitions(fake_horizon: None) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, active=True, strategy="release")
    tracker = policy._lamp_horizon
    _grapple(policy, 410, 270)
    assert policy.step(_hold_frame(12, 410, 270)).reason == "grapple_hold"
    assert policy.last_lamp_plan is not None
    assert policy.step(_hold_frame(22, 410, 270)) == ActionDecision(False, "AIRBORNE", "grapple_release")
    assert policy.last_lamp_plan is None
    policy.reset()
    assert policy.last_lamp_plan is None
    assert tracker.resets == 1
    assert policy.step(_frame(2.0, 449.0, (_lamp(210.0),), vy=300.0)).reason == "grapple_chandelier"
    assert tracker.ticks == 15


@pytest.mark.parametrize(("center", "distance"), [(290, 340), (355, 415)])
def test_extended_relay_is_available_during_a_measured_pull_up(
    fake_horizon: None, center: float, distance: float,
) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy="release")
    _grapple(policy, center, distance)
    policy._lamp_planning_active = True
    frame = _hold_frame(12, center, distance)
    assert policy.step(frame).reason == "grapple_release"
    assert policy.last_lamp_plan.applied
    assert policy.last_lamp_plan.target_px == distance


def test_lamp_like_pose_jump_and_hold_past_lamp_tail_keep_baseline(fake_horizon: None) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy="release")
    _grapple(policy, 390, 360)
    frame = _hold_frame(12, 290, 360)
    assert policy.step(frame).reason == "grapple_hold"
    assert policy.last_lamp_plan.reason == "insufficient_hold_observations"

    for tick in (13, 14, 15):
        frame = _hold_frame(tick, 390, 360)
        # Keep the next lamp above the old range-based release threshold.
        lamps = (frame.valid_chandeliers[0], _lamp(470))
        frame = replace(frame, valid_chandeliers=lamps, perception=replace(frame.perception, chandeliers=lamps))
        assert policy.step(frame).reason == "grapple_hold"
    assert policy.last_lamp_plan.reason == "held_lamp_past_release_window"


@pytest.mark.parametrize("method", ["horizon", "suggest"])
def test_optional_planning_errors_preserve_release_and_cooldown(
    fake_horizon: None, monkeypatch: pytest.MonkeyPatch, method: str,
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic analysis failure")

    cfg = BotConfig(enable_human_jitter=False)
    baseline, active = BotPolicy(cfg), BotPolicy(cfg)
    active.enable_lamp_planning(_VISION, active=True, strategy="release")
    for policy in (baseline, active):
        _grapple(policy, 390, 360)
    if method == "horizon":
        monkeypatch.setattr(active._lamp_horizon, "update", fail)
        monkeypatch.setattr(active._lamp_horizon, "reset", fail)
    else:
        monkeypatch.setattr(active._lamp_planner, "suggest", fail)

    for tick in (12, 13, 14):
        frame = _hold_frame(tick, 390, 360)
        assert active.step(frame) == baseline.step(frame)
    old_frame = _hold_frame(22, 390, 360)
    assert active.step(old_frame) == baseline.step(old_frame) == ActionDecision(False, "AIRBORNE", "grapple_release")
    close_target = _frame(old_frame.t + _FRAME, 430.0, (_lamp(220.0),), vy=650.0)
    assert active.step(close_target) == baseline.step(close_target)
    assert active.last_lamp_plan is None
    paused = replace(close_target, perception=replace(close_target.perception, state=GameState.PAUSED))
    assert active.step(paused) == baseline.step(paused) == ActionDecision(False, "IDLE", "not_playing")
    assert active.lamp_horizon_failed is (method == "horizon")
    active.enable_lamp_planning(_VISION, active=True, strategy="release")
    assert not active.lamp_horizon_failed


def test_reliable_far_window_competes_with_near_early_release(fake_horizon: None) -> None:
    near_only, with_far = [BotPolicy(BotConfig(enable_human_jitter=False)) for _ in range(2)]
    for policy in (near_only, with_far):
        policy.enable_lamp_planning(_VISION, strategy="release")
        _grapple(policy, 350, 160)
        policy._lamp_planning_active = True

    frame = _hold_frame(12, 350, 160)
    assert near_only.step(frame).reason == "grapple_release"

    lamps = frame.valid_chandeliers + (_lamp(430),)
    both = replace(frame, valid_chandeliers=lamps, perception=replace(frame.perception, chandeliers=lamps))
    assert with_far.step(both).reason == "grapple_hold"
    plan = with_far.last_lamp_plan
    assert plan is not None
    assert (plan.action, plan.route, plan.target_px, plan.applied) == ("baseline", "skip", 430.0, False)


@pytest.mark.parametrize(("spacing", "reason", "action"), [
    ((435.0, 475.0), "relay_window_better_now", "release"),
    ((520.0, 555.0), "visible_spacing_conflicts_with_template", "baseline"),
])
def test_first_lamp_template_cross_checks_newly_confirmed_second(
    fake_horizon: None, spacing: tuple[float, float], reason: str, action: str,
) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy="release")
    tracker = policy._lamp_horizon
    tracker.spacing = spacing
    _grapple(policy, 355, 415)
    tracker.spacing, tracker.first_px, tracker.count = None, 80.0, 2
    policy._lamp_planning_active = True

    decision = policy.step(_hold_frame(12, 355, 415))
    plan = policy.last_lamp_plan
    assert plan is not None
    assert (plan.action, plan.reason, plan.template_support) == (action, reason, 3)
    assert plan.expected_px == pytest.approx((spacing[0] - 45.0, spacing[1] - 45.0))
    assert plan.applied == (action == "release")
    assert decision.reason == ("grapple_release" if plan.applied else "grapple_hold")


def test_template_handoff_rejects_a_cliff_edge_discontinuity(fake_horizon: None) -> None:
    policy = BotPolicy(BotConfig(enable_human_jitter=False))
    policy.enable_lamp_planning(_VISION, strategy="release")
    tracker = policy._lamp_horizon
    tracker.spacing = (520.0, 555.0)
    _grapple(policy, 355, 415)
    tracker.spacing, tracker.first_px, tracker.count = None, 80.0, 2
    frame = _hold_frame(12, 355, 415)
    changed = replace(frame.perception, cliffs=(CliffSegment(390, 908),))
    assert policy.step(replace(frame, perception=changed)).reason == "grapple_hold"
    plan = policy.last_lamp_plan
    assert plan is not None and plan.action == "release"
    assert plan.template_support == 0 and plan.expected_px is None


def test_shared_ray_preserves_right_bound_at_zero_relative_speed() -> None:
    lamp = Chandelier(BBox(350, 231, 390, 333), 370, 333, -75.0)
    cfg = BotConfig()
    assert not _ray_intercepts_chandelier(330, 0, -cfg.grapple_claw_vx_px_s, _REF, lamp, cfg, 560.0)
