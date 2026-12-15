from __future__ import annotations

import random
import sys
from dataclasses import FrozenInstanceError, dataclass, replace
from types import ModuleType

import pytest

from coinrush.bot import falling_relay
from coinrush.bot.cliff_actions import CliffAction, CliffActionHint, CliffActionPlanner
from coinrush.bot.cliff_route import CliffPlan, CliffRoutePlanner, _LandingFrame, _RouteFrame, _move_lamp
from coinrush.bot.config import BotConfig
from coinrush.bot.flight_estimate import FlightEstimate
from coinrush.bot.lamp_layout import LampFeature, LampSample
from coinrush.bot.policy import ActionDecision, BotPolicy
from coinrush.bot.rolling_lamps import HistoricalHooks, configure_lamp_policy
from coinrush.bot.success_routes import (
    ObservedRoute, RouteAction, RouteCheckpoint, RouteEvidence, RouteQuery, SuccessRouteIndex,
)
from coinrush.bot.tracker import TrackedState, predict_ballistic_y
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, Obstacle, PlayerState

_VISION = VisionConfig()
_REF = _VISION.ref_player_x
_RIGHT = _VISION.playfield_x2 - 4
_SPEED = 970.0
_DT = 0.025


@dataclass(frozen=True)
class _Forecast:
    speed_px_s: float = _SPEED
    speed_trusted: bool = True
    edge_px: float | None = -150.0
    bank_px: float | None = None
    first_px: float | None = None
    spacing_px: tuple[float, float] | None = None
    support: int = 0
    observed_lamps: int = 0
    visible: tuple[Chandelier, ...] = ()
    upcoming_px: tuple[float, ...] = ()
    open_cliff: bool = True
    provisional_first_px: float | None = None
    provisional_support: int = 0
    evidence_source: str | None = None


@pytest.fixture
def forecast(monkeypatch):
    class Forecaster:
        def __init__(self, ref_x, *, playfield_x1):
            self.ref_x = ref_x
            self.playfield_x1 = playfield_x1

        def reset(self):
            pass

        def update(self, ts, horizon):
            return self.build(ts)

    module = ModuleType("coinrush.bot.cliff_forecast")
    module.CliffForecaster = Forecaster
    monkeypatch.setitem(sys.modules, module.__name__, module)

    def install(build):
        Forecaster.build = staticmethod(build)

    install(lambda ts: _Forecast(visible=ts.valid_chandeliers, observed_lamps=len(ts.valid_chandeliers)))
    return install


def _lamp(distance: float, top: int = 252) -> Chandelier:
    x = _REF + distance
    box = BBox(round(x - 73), top, min(_RIGHT, round(x + 73)), top + 78)
    return Chandelier(box, x, box.y2, distance)


def _frame(
    tick: int, feet: float, vy: float, edge: float, lamps: tuple[Chandelier, ...], *, grounded: bool = False,
) -> TrackedState:
    y = round(feet)
    box = BBox(_REF - 21, y - 55, _REF + 21, y)
    player = PlayerState(True, box, float(y), grounded, False)
    p = FramePerception(
        GameState.PLAYING, 0.8, player, grounded,
        (CliffSegment(max(100, round(_REF + edge)), _RIGHT),),
        edge if grounded else None, (), lamps, (), 0.0,
    )
    return TrackedState(tick * _DT, p, _SPEED if grounded else 680.0, float(y), vy, grounded, lamps)


def _air(tick, *, distance=252.0, feet=408.0, vy=300.0):
    back = (2 - tick) * _DT
    return _frame(
        tick, feet - vy * back + 1700.0 * back**2, vy - 3400.0 * back, -150.0,
        (_lamp(distance + _SPEED * back),),
    )


def _ground(tick, edge, *, visible=True):
    return _frame(tick, _VISION.floor_surface_y, 0.0, edge,
                  (_lamp(edge + 90.0, 265),) if visible else (), grounded=True)


def _entry_prediction(ts, *, support=3, speed_trusted=True, spacing=(410.0, 430.0)):
    edge = ts.perception.next_cliff_dist_px
    return _Forecast(
        speed_trusted=speed_trusted, open_cliff=False, edge_px=edge, first_px=90.0, spacing_px=spacing,
        support=support, visible=ts.valid_chandeliers, observed_lamps=len(ts.valid_chandeliers),
        upcoming_px=(edge + 90.0 + sum(spacing) / 2,) if edge is not None else (),
    )


def _policy(*, active=None, ground=False, rng=None, jitter=False, library=None):
    policy = BotPolicy(BotConfig(default_vx_px_s=_SPEED if ground else 680.0, enable_human_jitter=jitter), rng=rng)
    if active is not None:
        policy.enable_lamp_planning(_VISION, library, active=active)
    return policy


def test_active_advances_a_verified_hook_and_shadow_keeps_rng_and_state(forecast):
    rng, shadow_rng = random.Random(1), random.Random(1)
    base = _policy(rng=rng, jitter=True)
    shadow = _policy(active=False, rng=shadow_rng, jitter=True)
    active = _policy(active=True, rng=random.Random(1), jitter=True)
    first = _air(0)
    assert base.step(first) == shadow.step(first) == active.step(first)

    frame = _air(1)
    ordinary = base.step(frame)
    assert not ordinary.desired_space_down and shadow.step(frame) == ordinary
    assert active.step(frame) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    plan = active.last_cliff_plan
    assert plan == replace(shadow.last_cliff_plan, applied=True)
    assert isinstance(plan, CliffPlan) and plan.action == "hook" and plan.applied
    assert plan.target_px == frame.valid_chandeliers[0].dist_px
    assert plan.speed_px_s == _SPEED and plan.speed_trusted
    assert plan.window_start_s == 0.0 <= plan.window_end_s
    assert active.last_lamp_plan is None and base.last_cliff_plan is None
    with pytest.raises(FrozenInstanceError):
        plan.applied = False
    with pytest.raises(AttributeError):
        active.last_cliff_plan = None

    for tick in range(2, 24):
        frame = _air(tick)
        assert base.step(frame) == shadow.step(frame)
        assert rng.getstate() == shadow_rng.getstate()


@pytest.mark.parametrize(
    "forecast_evidence, waits",
    [
        pytest.param(_Forecast(), False, id="open_without_relay_evidence"),
        pytest.param(_Forecast(first_px=115.0, spacing_px=(410.0, 430.0), support=2, observed_lamps=1),
                     False, id="weak_template"),
        pytest.param(_Forecast(first_px=115.0, spacing_px=(410.0, 430.0), support=3, observed_lamps=1,
                               bank_px=345.0, open_cliff=False), False, id="measured_bank"),
        pytest.param(_Forecast(spacing_px=(320.0, 344.0), evidence_source="observed", observed_lamps=2),
                     False, id="ordinary_lamp_spacing"),
        pytest.param(_Forecast(first_px=115.0, spacing_px=(410.0, 430.0), support=3, observed_lamps=1),
                     True, id="close_first_lamp_with_templates"),
        pytest.param(_Forecast(spacing_px=(428.0, 452.0), evidence_source="observed", observed_lamps=2),
                     True, id="observed_wide_spacing"),
    ],
)
def test_wait_for_an_existing_hook_requires_long_relay_evidence(forecast, forecast_evidence, waits):
    forecast(lambda ts: replace(forecast_evidence, visible=ts.valid_chandeliers))
    base, active, shadow = _policy(), _policy(active=True), _policy(active=False)
    for tick in (0, 1):
        frame = _air(tick, distance=100.0, feet=296.0)
        assert base.step(frame) == active.step(frame) == shadow.step(frame)
    frame = _air(2, distance=100.0, feet=296.0)
    if forecast_evidence.bank_px is not None:
        gap = replace(frame.perception.cliffs[0], x2=_REF + round(forecast_evidence.bank_px))
        frame = replace(frame, perception=replace(frame.perception, cliffs=(gap,)))

    ordinary = base.step(frame)
    assert shadow.step(frame) == ordinary == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    decision = active.step(frame)
    plan = active.last_cliff_plan
    assert plan == replace(shadow.last_cliff_plan, applied=waits)
    if not waits:
        assert decision == ordinary and plan.reason == "keep_ordinary_hook"
        return

    assert decision == ActionDecision(False, "AIRBORNE", "hold_none")
    assert (plan.action, plan.window_start_s, plan.window_end_s) == ("wait", 0.05, 0.05)
    # Recompute next frame instead of holding until the old predicted time.
    assert active.step(_air(3, distance=100.0, feet=296.0)).reason == "grapple_chandelier"


def test_fast_fall_far_hook_uses_a_current_outline_confirmed_by_scroll(forecast):
    forecast(lambda _: _Forecast(edge_px=None))
    base, active = _policy(), _policy(active=True)
    for tick in (0, 1, 2):
        frame = _air(tick, distance=392.0, feet=357.0, vy=1020.0)
        ordinary, proposed = base.step(frame), active.step(frame)
        if tick < 2:
            assert ordinary == proposed and not proposed.desired_space_down
    assert not ordinary.desired_space_down and proposed.reason == "grapple_chandelier"
    plan = active.last_cliff_plan
    assert plan.applied and plan.action == "hook" and plan.target_px == 392.0
    assert plan.observed_lamps == 0


def test_supported_close_first_lamp_defers_to_an_actual_edge_jump(forecast):
    forecast(_entry_prediction)
    base, active = _policy(ground=True), _policy(active=True, ground=True)
    initial = _ground(0, 364.25, visible=False)
    assert base.step(initial) == active.step(initial)
    frame = _ground(1, 340.0)
    assert base.step(frame).reason == "jump_for_chandelier"
    assert not active.step(frame).desired_space_down
    first = active.last_cliff_plan
    assert (first.action, first.route, first.reason, first.applied) == ("wait", "skip", "next_lamp_from_edge_jump", True)
    assert first.target_px == pytest.approx(850.0)
    assert first.window_start_s >= first.launch_delay_s
    for tick in range(2, 11):
        assert not active.step(_ground(tick, 364.25 - tick * _SPEED * _DT)).desired_space_down
    assert active.step(_ground(11, 97.5)) == ActionDecision(True, "JUMP_TAP", "jump_cliff")
    plan = active.last_cliff_plan
    assert plan.action == "jump" and plan.route == "skip" and plan.applied
    assert plan.launch_delay_s == 0.0


@pytest.mark.parametrize("support,trusted,spacing", [(2, True, (410, 430)), (3, False, (410, 430)), (3, True, (355, 460))])
def test_uncertain_entry_keeps_original_first_jump(forecast, support, trusted, spacing):
    forecast(lambda ts: _entry_prediction(ts, support=support, speed_trusted=trusted, spacing=spacing))
    base, active = _policy(ground=True), _policy(active=True, ground=True)
    for frame in (_ground(0, 364.25, visible=False), _ground(1, 340.0)):
        assert active.step(frame) == base.step(frame)
    assert active.last_cliff_plan is None or not active.last_cliff_plan.applied


def test_partial_entry_probe_is_bounded_when_confirmation_never_arrives(forecast):
    forecast(lambda ts: _Forecast(
        edge_px=ts.perception.next_cliff_dist_px, open_cliff=False, provisional_first_px=90.0,
        provisional_support=3,
    ))
    active = _policy(active=True, ground=True)
    assert not active.step(_ground(0, 380.0, visible=False)).desired_space_down
    assert not active.step(_ground(1, 355.75)).desired_space_down
    assert not active.step(_ground(2, 331.5)).desired_space_down
    plan = active.last_cliff_plan
    assert plan.reason == "confirm_entry_lamp" and plan.applied and plan.template_support == 0
    assert not active.step(_ground(3, 307.25)).desired_space_down
    assert active.step(_ground(4, 283.0)).reason == "jump_for_chandelier"


def test_future_hint_or_same_value_old_lamp_cannot_trigger_a_hook(forecast):
    forecast(lambda ts: _Forecast(
        visible=tuple(replace(lamp) for lamp in ts.valid_chandeliers), upcoming_px=(277.0,),
    ))
    base, active = _policy(), _policy(active=True)
    for tick in (0, 1):
        frame = _air(tick)
        assert active.step(frame) == base.step(frame)
    plan = active.last_cliff_plan
    assert plan.action == "baseline" and plan.reason == "await_visible_lamp" and not plan.applied


@pytest.mark.parametrize("guard", ["missing", "shield", "laser", "table", "short", "near_shore", "gap", "rush", "pause", "transition"])
def test_ineligible_airborne_frame_preserves_the_current_baseline(forecast, guard):
    base, active = _policy(), _policy(active=True)
    assert base.step(_air(0)) == active.step(_air(0))
    frame = _air(1)
    p = frame.perception
    if guard == "missing":
        p = replace(p, player=replace(p.player, detected=False, bbox=None))
    elif guard == "shield":
        p = replace(p, player=replace(p.player, shield_center_y=p.player.bbox.cy))
    elif guard in ("laser", "table"):
        p = replace(p, obstacles=(Obstacle(guard, BBox(630, 539, 690, 560), 185.0),))
    elif guard == "short":
        p = replace(p, cliffs=(CliffSegment(400, 485),))
        forecast(lambda ts: _Forecast(open_cliff=False, bank_px=40.0, edge_px=-45.0, visible=ts.valid_chandeliers))
    elif guard == "near_shore":
        p = replace(p, cliffs=(CliffSegment(100, 490),))
        forecast(lambda ts: _Forecast(open_cliff=False, bank_px=45.0, edge_px=-345.0, visible=ts.valid_chandeliers))
    elif guard == "gap":
        frame = replace(frame, t=0.140)
    elif guard == "rush":
        p = replace(p, is_rush=True)
    elif guard == "pause":
        p = replace(p, state=GameState.PAUSED)
    elif guard == "transition":
        p = replace(p, is_transition=True)
    frame = replace(frame, perception=p)
    assert active.step(frame) == base.step(frame)
    assert active.last_cliff_plan is None or not active.last_cliff_plan.applied


def test_original_edge_jump_and_hold_release_keep_priority(forecast):
    forecast(_entry_prediction)
    active = _policy(active=True, ground=True)
    assert not active.step(_ground(0, 90.0, visible=False)).desired_space_down
    assert active.step(_ground(1, 38.75)).reason == "jump_cliff"
    assert active.last_cliff_plan is None

    forecast(lambda ts: _Forecast(visible=ts.valid_chandeliers))
    active = _policy(active=True)
    active.step(_air(0))
    assert active.step(_air(1)).desired_space_down
    frame = replace(_air(2), t=1.0)
    assert active.step(frame) == ActionDecision(False, "AIRBORNE", "grapple_release")
    assert active.last_cliff_plan is None and active.last_lamp_plan is None


def test_visible_hook_respects_cooldown(forecast):
    base, active = _policy(), _policy(active=True)
    for policy in (base, active):
        policy._grapple_release_t = -0.025
    for tick in (0, 1):
        assert active.step(_air(tick)) == base.step(_air(tick))
    plan = active.last_cliff_plan
    assert plan.action == "wait" and plan.reason == "hook_cooldown" and not plan.applied
    assert plan.window_start_s >= 0.025 - 1e-9


def test_uses_the_configured_left_edge_for_the_forecaster(forecast):
    vision = replace(_VISION, playfield_x1=410, ref_player_x=485)
    policy = BotPolicy(ref_player_x=vision.ref_player_x)
    policy.enable_lamp_planning(vision)
    assert policy._cliff_forecaster.ref_x == vision.ref_player_x
    assert policy._cliff_forecaster.playfield_x1 == vision.playfield_x1


def _raise_planner_error(*_args):
    raise RuntimeError("synthetic cliff planner failure")


def test_forecast_failure_reports_fallback_and_the_next_frame_observes_again(forecast):
    active, base = _policy(active=True), _policy()
    assert base.step(_air(0)) == active.step(_air(0))

    forecast(_raise_planner_error)
    assert active.step(_air(1)) == base.step(_air(1))
    assert active.last_cliff_plan == CliffPlan("baseline", "unknown", "planner_error")
    assert active.last_lamp_plan is None

    received = []

    def recovered(ts):
        received.append(ts.t)

    forecast(recovered)
    assert active.step(_air(2)) == base.step(_air(2))
    assert received == [_air(2).t]
    assert active.last_cliff_plan is None


@pytest.mark.parametrize("method", ["observe", "ground_plan", "air_plan", "air_cooldown"])
def test_action_planner_errors_keep_the_original_action_and_reason(forecast, monkeypatch, method):
    if method == "ground_plan":
        forecast(_entry_prediction)
        base, active = _policy(ground=True), _policy(active=True, ground=True)
        prefix = [_ground(0, 364.25, visible=False)]
        frame = _ground(1, 340.0)
        expected = "jump_for_chandelier"
    else:
        base, active = _policy(), _policy(active=True)
        prefix = [_air(tick, distance=100.0, feet=296.0) for tick in (0, 1)]
        frame = _air(2, distance=100.0, feet=296.0)
        expected = "grapple_chandelier"
        if method == "air_cooldown":
            base._grapple_release_t = active._grapple_release_t = 0.0
            method = "air_plan"
            expected = "hold_none"
    for tracked in prefix:
        assert base.step(tracked) == active.step(tracked)
    monkeypatch.setattr(active._cliff_route, method, _raise_planner_error)
    decision = active.step(frame)
    assert decision == base.step(frame) and decision.reason == expected
    assert active.last_cliff_plan == CliffPlan("baseline", "unknown", "planner_error")


@pytest.mark.parametrize("component", ["_cliff_route", "_cliff_forecaster"])
def test_failed_error_recovery_disables_both_optional_components(forecast, monkeypatch, component):
    active, base = _policy(active=True), _policy()
    assert active.step(_air(0)) == base.step(_air(0))
    monkeypatch.setattr(getattr(active, component), "reset", _raise_planner_error)
    forecast(_raise_planner_error)
    assert active.step(_air(1)) == base.step(_air(1))
    assert active.last_cliff_plan == CliffPlan("baseline", "unknown", "planner_error")
    assert active._cliff_route is None and active._cliff_forecaster is None
    assert active.step(_air(2)) == base.step(_air(2))
    assert active.last_cliff_plan is None


def test_failed_safety_reset_still_leaves_space_up(forecast, monkeypatch):
    active = _policy(active=True)
    active.step(_air(0))
    assert active.step(_air(1)).desired_space_down
    monkeypatch.setattr(active._cliff_route, "reset", _raise_planner_error)

    frame = _air(2)
    paused = replace(frame, perception=replace(frame.perception, state=GameState.PAUSED))
    assert active.step(paused) == ActionDecision(False, "IDLE", "not_playing")
    assert active.last_cliff_plan == CliffPlan("baseline", "unknown", "planner_error")
    assert active._cliff_route is None and active._cliff_forecaster is None
    assert active.step(paused) == ActionDecision(False, "IDLE", "not_playing")
    assert active.last_cliff_plan is None


def test_confirmed_entry_bridges_two_missing_forecasts_on_the_same_ground(forecast):
    forecast(lambda ts: _entry_prediction(ts) if ts.t < 0.04 or ts.t > 0.09 else None)
    active = _policy(active=True, ground=True)
    active.step(_ground(0, 364.25, visible=False))
    assert not active.step(_ground(1, 340.0)).desired_space_down
    for tick in (2, 3):
        ts = _ground(tick, 364.25 - tick * _SPEED * _DT)
        assert not active.step(ts).desired_space_down
        plan = active.last_cliff_plan
        assert plan.applied and plan.action == "wait" and plan.route == "skip"
    assert active.last_cliff_plan.observed_lamps == 0


@pytest.mark.parametrize("dt,edge,top", [(0.040, 263.0, 269), (0.034, 283.0, 266)])
def test_ground_route_keeps_a_wide_first_window_at_slow_frame_rates(forecast, dt, edge, top):
    vx, first = 760.0, 85.0
    forecast(lambda ts: _Forecast(
        speed_px_s=vx, edge_px=ts.perception.next_cliff_dist_px, open_cliff=False,
        first_px=first, support=3, spacing_px=(408.0, 432.0), visible=ts.valid_chandeliers,
        observed_lamps=len(ts.valid_chandeliers), upcoming_px=(ts.perception.next_cliff_dist_px + first + 420.0,),
    ))
    cfg = BotConfig(default_vx_px_s=vx)
    base, active = (BotPolicy(cfg, rng=random.Random(50)) for _ in range(2))
    active.enable_lamp_planning(_VISION, active=True)
    feet = _VISION.floor_surface_y
    initial = replace(_frame(0, feet, 0.0, edge + vx * dt, (), grounded=True), vx_px_s=vx)
    current = replace(_frame(1, feet, 0.0, edge, (_lamp(edge + first, top),), grounded=True), t=dt, vx_px_s=vx)
    assert base.step(initial) == active.step(initial)
    assert base.step(current) == active.step(current) == ActionDecision(True, "JUMP_TAP", "jump_for_chandelier")
    assert active.last_cliff_plan is None or not active.last_cliff_plan.applied


def test_selected_entry_survives_one_narrow_estimate_without_moving_the_launch(forecast, monkeypatch):
    forecast(_entry_prediction)
    active = _policy(active=True, ground=True)
    active.step(_ground(0, 364.25, visible=False))
    assert not active.step(_ground(1, 340.0)).desired_space_down
    launch_t = _DT + active.last_cliff_plan.launch_delay_s

    with monkeypatch.context() as patch:
        patch.setattr(active._cliff_route, "_shared_entry_window", lambda *_args: None)
        assert not active.step(_ground(2, 315.75)).desired_space_down
        plan = active.last_cliff_plan
        assert plan.action == "wait" and plan.reason == "keep_confirmed_entry" and plan.applied
        assert 2 * _DT + plan.launch_delay_s == pytest.approx(launch_t)

    for tick in range(3, 11):
        assert not active.step(_ground(tick, 364.25 - tick * _SPEED * _DT)).desired_space_down
    assert active.step(_ground(11, 97.5)).reason == "jump_cliff"


def test_cached_entry_allows_one_grounded_miss_then_restores_the_ordinary_path(forecast):
    forecast(_entry_prediction)
    base, active = _policy(ground=True), _policy(active=True, ground=True)
    initial = _ground(0, 364.25, visible=False)
    base.step(initial)
    active.step(initial)
    assert not active.step(_ground(1, 340.0)).desired_space_down

    def missing(tick, edge):
        frame = _ground(tick, edge)
        player = replace(frame.perception.player, detected=False, on_ground=False, bbox=None, feet_y=None)
        return replace(frame, perception=replace(frame.perception, player=player))

    assert not active.step(missing(2, 315.75)).desired_space_down
    plan = active.last_cliff_plan
    assert plan.action == "wait" and plan.applied and plan.reason == "keep_confirmed_entry"
    assert active.step(missing(3, 291.5)) == base.step(missing(3, 291.5))
    assert active.last_cliff_plan is None


def test_low_rescue_hook_keeps_priority_when_a_later_ray_is_available(forecast):
    forecast(lambda ts: _Forecast(speed_px_s=650.0, visible=ts.valid_chandeliers))
    base, active = _policy(), _policy(active=True)
    prior = replace(_frame(0, 482.0, -660.0, -150.0, ()), vx_px_s=650.0)
    cur = _frame(1, 485.0, -575.0, -150.0, (_lamp(230.0, 270),))
    # The curled player's bottom remains low while its center is already rising.
    p = cur.perception
    box = replace(p.player.bbox, y1=p.player.bbox.y1 - 20, y2=p.player.bbox.y2 - 20)
    cur = replace(cur, perception=replace(p, player=replace(p.player, bbox=box)), vx_px_s=650.0)
    assert active.step(prior) == base.step(prior)
    assert active.step(cur) == base.step(cur) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.last_cliff_plan is None or not active.last_cliff_plan.applied


@pytest.mark.parametrize("evidence", [
    "rising", "missing_pose", "already_descending", "horizontal_outlier", "vertical_outlier",
])
def test_first_cliff_hook_only_rejects_a_reversal_during_confirmed_ascent(evidence):
    cfg = BotConfig(default_vx_px_s=680.0, tap_min_ms=80, tap_mean_ms=85, tap_max_ms=95)
    off_rng, shadow_rng = random.Random(1), random.Random(1)
    off = BotPolicy(cfg, rng=off_rng)
    shadow = BotPolicy(cfg, rng=shadow_rng)
    active = BotPolicy(cfg, rng=random.Random(1))
    shadow.enable_lamp_planning(_VISION)
    active.enable_lamp_planning(_VISION, active=True)

    # One small downward box correction while the nominal jump is still rising.
    centers = (534.5, 517, 501, 483, 461, 444, 425, 417, 409, 413, 397, 393, 392)
    velocities = (0, -890, -860, -700, -620, -690, -550, -340, -308, 109, -610, -270, -115)
    baseline_hooks, active_hooks = [], []
    for tick, (center, vy) in enumerate(zip(centers, velocities)):
        edge = 59.0 - cfg.default_vx_px_s * tick * _DT
        distance = 290.0 + cfg.default_vx_px_s * (9 - tick) * _DT
        if evidence == "already_descending" and tick == 8:
            vy = 50.0
        if evidence == "vertical_outlier" and tick == 6:
            center += 30.0
        frame = _frame(tick, center + 23, vy, edge, (_lamp(distance, 254),), grounded=tick < 4)
        player = frame.perception.player
        if evidence == "missing_pose" and tick == 6:
            player = replace(player, bbox=None, detected=False)
        else:
            x = _REF + 30 if evidence == "horizontal_outlier" and tick == 6 else _REF
            player = replace(player, bbox=BBox(x - 22, round(center - 23), x + 22, round(center + 23)))
        frame = replace(frame, perception=replace(frame.perception, player=player), vx_px_s=cfg.default_vx_px_s)

        ordinary = off.step(frame)
        assert shadow.step(frame) == ordinary
        assert off_rng.getstate() == shadow_rng.getstate()
        decision = active.step(frame)
        if ordinary.reason == "grapple_chandelier":
            baseline_hooks.append(tick)
        if decision.reason == "grapple_chandelier":
            active_hooks.append(tick)
        if tick == 0:
            assert decision == ordinary == ActionDecision(True, "JUMP_TAP", "jump_cliff")
        if tick == 9:
            plan = active.last_cliff_plan
            assert plan is not None
            if evidence == "rising":
                assert plan == shadow.last_cliff_plan
                assert (plan.action, plan.reason, plan.applied) == ("wait", "first_hook_ascent_conflict", False)
                assert decision == ordinary == ActionDecision(False, "AIRBORNE", "hold_none")
            else:
                assert plan.reason == "hook_window_open" and plan.applied

    assert baseline_hooks == [12]
    assert active_hooks == ([12] if evidence == "rising" else [9])


def test_default_strategy_uses_real_forecaster_to_wait_then_jump():
    library = tuple(LampSample(str(i), LampFeature(90.0, 343.0, frozenset(), frozenset()),
                               "multi", 500.0, spacing)
                    for i, spacing in enumerate((410.0, 420.0, 430.0)))
    base, active = _policy(ground=True), _policy(active=True, ground=True, library=library)
    applied, first_presses = [], [None, None]
    for tick in range(16):
        edge = 445.0 - tick * _SPEED * _DT
        ts = _ground(tick, edge, visible=_lamp(edge + 90.0, 265).bbox.w >= 55)
        for idx, policy in enumerate((base, active)):
            action = policy.step(ts)
            if action.desired_space_down and first_presses[idx] is None:
                first_presses[idx] = tick, action.reason
        if (plan := active.last_cliff_plan) is not None and plan.applied:
            applied.append(plan)
    assert applied[0].action == "wait" and applied[-1].route == "skip"
    assert first_presses[0][1] == "jump_for_chandelier" and first_presses[1][1] == "jump_cliff"
    assert first_presses[1][0] > first_presses[0][0]


def _terminal_frame(tick, *, bank=315.0, distance=46.0, speed=_SPEED, visible=True):
    back = (8 - tick) * _DT
    distance += speed * back
    y = 298.0 - 405.0 * back + 1700.0 * back**2
    vy = 405.0 - 3400.0 * back
    ts = _frame(tick, y, vy, -450.0, (_lamp(distance),) if visible else ())
    # The rolling box can report feet below the ordinary aiming gate while
    # the silhouette center still follows a continuous physical trajectory.
    return replace(ts, eff_feet_y=y - 23.0, perception=replace(
        ts.perception, cliffs=(CliffSegment(_VISION.playfield_x1 + 4, min(_RIGHT, round(_REF + bank + speed * back))),),
    ))


def _terminal_forecast(ts):
    return _Forecast(
        bank_px=ts.perception.cliffs[0].x2 - _REF if ts.t >= 8 * _DT else None,
        open_cliff=False,
    )


def _released_terminal_policy(active, rng=None):
    policy = _policy(active=active, rng=rng, jitter=rng is not None)
    policy._grapple_release_t = -0.25
    return policy


def _falling_frame(tick, *, distance=385.0, y=382.0, vy=1100.0, speed=750.0):
    back = (2 - tick) * _DT
    lamp = _lamp(distance + speed * back)
    lamp = replace(lamp, anchor_x=lamp.bbox.cx, dist_px=lamp.bbox.cx - _REF)
    ts = _frame(tick, y - vy * back + 1700.0 * back**2, vy - 3400.0 * back, -300.0, (lamp,))
    return replace(ts, vx_px_s=speed)


def _falling_policy(active, rng=None):
    policy = _released_terminal_policy(active, rng)
    policy._state = "AIRBORNE"
    return policy


@pytest.mark.parametrize("distance, y, vy", [(385.0, 382.0, 1100.0), (400.0, 370.0, 1000.0)])
def test_falling_relay_applies_only_in_active_route_mode(distance, y, vy):
    base_rng, shadow_rng = random.Random(13), random.Random(13)
    base, shadow = _falling_policy(None, base_rng), _falling_policy(False, shadow_rng)
    active, release_only = _falling_policy(True), _falling_policy(None)
    release_only.enable_lamp_planning(_VISION, active=True, strategy="release")

    for i in (0, 1):
        ts = _falling_frame(i, distance=distance, y=y, vy=vy)
        assert base.step(ts) == shadow.step(ts) == active.step(ts) == release_only.step(ts)

    ts = _falling_frame(2, distance=distance, y=y, vy=vy)
    assert base.step(ts) == shadow.step(ts) == release_only.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")
    assert base_rng.getstate() == shadow_rng.getstate()
    assert base.last_cliff_plan is release_only.last_cliff_plan is None
    assert active.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active._grapple_start_t == ts.t
    assert active.last_cliff_plan == replace(shadow.last_cliff_plan, applied=True)
    assert active.last_cliff_plan.reason == "falling_relay_last_window"
    assert active.last_cliff_plan.target_px == ts.valid_chandeliers[0].dist_px

    paused = replace(ts, perception=replace(ts.perception, state=GameState.PAUSED))
    assert active.step(paused) == ActionDecision(False, "IDLE", "not_playing")


def test_falling_relay_reports_a_weak_cropped_window_without_pressing_space():
    shadow, active = _falling_policy(False), _falling_policy(True)
    for i in range(3):
        ts = _falling_frame(i, distance=412.0, y=370.0, vy=900.0)
        assert active.step(ts) == shadow.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")
    plan = active.last_cliff_plan
    assert plan == shadow.last_cliff_plan
    assert plan.reason == "falling_relay_uncertain" and not plan.applied
    assert plan.target_px == ts.valid_chandeliers[0].dist_px


@pytest.mark.parametrize("lag, y, vy, hooks", [
    (0.001, 373.0, 1225.0, True),
    (0.150, 382.0, 1100.0, False),
    (0.159, 382.0, 1100.0, False),
])
def test_falling_relay_respects_the_configured_input_delay(lag, y, vy, hooks):
    base, active = _falling_policy(None), _falling_policy(True)
    base._cfg.grapple_input_lag_s = active._cfg.grapple_input_lag_s = lag
    for i in (0, 1):
        ts = _falling_frame(i, y=y, vy=vy)
        assert active.step(ts) == base.step(ts)

    ts = _falling_frame(2, y=y, vy=vy)
    assert base.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")
    assert active.step(ts).desired_space_down is hooks
    plan = active.last_cliff_plan
    if hooks:
        assert plan.reason == "falling_relay_last_window" and plan.applied
    else:
        assert plan is None or not plan.applied


def test_falling_relay_checks_height_at_the_exact_delay_and_does_not_repeat_boundary_samples(monkeypatch):
    nominal_lag = 0.001
    relay = falling_relay.FallingRelay(BotConfig(grapple_input_lag_s=nominal_lag), _REF)
    lags = []

    def contact_time(_cfg, _box, _x, _feet, _vy, _scroll, _hand, lag, _inset):
        lags.append(lag)
        # Both neighboring delays would hit safely. The nominal delay hits too low.
        return 0.160 if lag == nominal_lag else 0.020

    monkeypatch.setattr(falling_relay, "_contact_time", contact_time)
    for i in range(3):
        ts = _falling_frame(i)
        relay.observe(ts, after_release=True, bank_visible=False)

    assert relay.plan(ts) is None
    assert sorted(lags) == pytest.approx([0.001, 0.001, 0.011, 0.011, 0.021, 0.021])


@pytest.mark.parametrize("lag", [float("nan"), float("inf"), -float("inf"), -0.001, 0.160])
def test_falling_relay_skips_invalid_delay_before_predicting_contact(lag, monkeypatch):
    relay = falling_relay.FallingRelay(BotConfig(grapple_input_lag_s=lag), _REF)
    monkeypatch.setattr(falling_relay, "_contact_time", _raise_planner_error)
    for i in range(3):
        ts = _falling_frame(i)
        relay.observe(ts, after_release=True, bank_visible=False)

    assert relay.plan(ts) is None


@pytest.mark.parametrize("feet, velocities, distance, hooks", [
    ((287, 321, 356), (1350, 1350, 1350), 390.0, True),
    ((279, 321, 356), (1350, 1350, 1350), 390.0, False),
    ((287, 317, 356), (1350, 1350, 1350), 390.0, False),
    ((290, 315, 373), (900, 1100, 1390), 385.0, False),
])
def test_falling_relay_checks_each_raw_drop_before_capping_the_speed(feet, velocities, distance, hooks):
    base, active = _falling_policy(None), _falling_policy(True)
    for i, (y, vy) in enumerate(zip(feet, velocities, strict=True)):
        source = _falling_frame(i, distance=distance)
        ts = _frame(i, y, vy, -300.0, source.valid_chandeliers)
        ts = replace(ts, vx_px_s=source.vx_px_s)
        assert base.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")
        assert active.step(ts).desired_space_down is (hooks and i == 2)

    plan = active.last_cliff_plan
    if hooks:
        assert plan.reason == "falling_relay_last_window" and plan.applied
    else:
        assert plan is None or not plan.applied


@pytest.mark.parametrize("guard", ["no_release", "cooldown", "visible_bank", "tracker_only", "no_outline_motion",
                                  "missed_pose", "shield", "laser", "rush", "observer_error"])
def test_falling_relay_preserves_ordinary_control_when_evidence_is_inadequate(guard, monkeypatch):
    base, active = _falling_policy(None), _falling_policy(True)
    frames = [_falling_frame(i) for i in range(3)]
    prev, ts = frames[1:]
    p = ts.perception
    if guard == "no_release":
        base._grapple_release_t = active._grapple_release_t = -float("inf")
    elif guard == "visible_bank":
        frames[2] = replace(ts, perception=replace(p, cliffs=(CliffSegment(_REF - 75, _RIGHT - 8),)))
    elif guard == "tracker_only":
        frames[2] = replace(ts, perception=replace(p, chandeliers=()))
    elif guard == "no_outline_motion":
        frames[1] = replace(prev, valid_chandeliers=ts.valid_chandeliers,
                            perception=replace(prev.perception, chandeliers=ts.valid_chandeliers))
    elif guard == "missed_pose":
        missed = replace(prev.perception.player, detected=False, bbox=None)
        frames[1] = replace(prev, perception=replace(prev.perception, player=missed))
    elif guard == "shield":
        frames[2] = replace(ts, perception=replace(p, player=replace(p.player, unboxed_shield_center_y=380.0)))
    elif guard == "laser":
        laser = Obstacle("laser", BBox(_REF - 20, 530, _REF + 175, 552), -20.0)
        frames[2] = replace(ts, perception=replace(p, obstacles=(laser,)))
    elif guard == "rush":
        frames[2] = replace(ts, perception=replace(p, is_rush=True))
    elif guard == "observer_error":
        monkeypatch.setattr(falling_relay, "_contact_time", _raise_planner_error)

    for prior in frames[:2]:
        assert active.step(prior) == base.step(prior)
    if guard == "cooldown":
        base._grapple_release_t = active._grapple_release_t = ts.t - 0.025
    assert active.step(frames[2]) == base.step(frames[2])
    plan = active.last_cliff_plan
    assert plan is None or plan.reason != "falling_relay_last_window"
    if guard == "observer_error":
        assert plan.reason == "planner_error" and not plan.applied


def test_falling_relay_keeps_a_current_ordinary_grapple(monkeypatch):
    base, active = _falling_policy(None), _falling_policy(True)
    for i in (0, 1):
        ts = _falling_frame(i, distance=335.0, y=372.0, vy=800.0)
        assert active.step(ts) == base.step(ts)
    monkeypatch.setattr(active._falling_relay, "plan", _raise_planner_error)
    ts = _falling_frame(2, distance=335.0, y=372.0, vy=800.0)
    assert base.step(ts) == active.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.last_cliff_plan is None or active.last_cliff_plan.reason != "planner_error"


def _relay_after_high_release(policy):
    first = replace(_frame(0, 420.0, 0.0, -35.0, (_lamp(225.0),)), vx_px_s=780.0)
    release = replace(_frame(24, 312.0, -650.0, -300.0, ()), vx_px_s=780.0)
    assert policy.step(first) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert policy.step(release) == ActionDecision(False, "AIRBORNE", "grapple_release")


def _high_relay_frame(tick, y, vy, *, distance=344.0, top=252):
    speed = 780.0
    lamp = _lamp(distance + speed * (36 - tick) * _DT, top)
    lamp = replace(lamp, anchor_x=lamp.bbox.cx, dist_px=lamp.bbox.cx - _REF)
    return replace(_frame(tick, y, vy, -300.0, (lamp,)), vx_px_s=speed)


def _approach_distant_relay(policy):
    _relay_after_high_release(policy)
    for tick, feet in enumerate((275, 274, 295, 298), start=32):
        assert policy.step(_high_relay_frame(tick, feet, 250.0)) == ActionDecision(False, "AIRBORNE", "hold_none")


@pytest.mark.parametrize(
    "next_y, next_vy, hooks",
    [
        pytest.param(363, 930.0, True, id="ordinary-hook"),
        pytest.param(363, 300.0, True, id="steep-hook"),
        pytest.param(352, 300.0, False, id="shallow-only-at-nominal-delay"),
    ],
)
def test_active_rechecks_a_distant_relay_after_a_single_impossible_drop(next_y, next_vy, hooks):
    base, shadow, active = _policy(), _policy(active=False), _policy(active=True)
    for policy in (base, shadow, active):
        _approach_distant_relay(policy)

    ts = _high_relay_frame(36, 343, 1200.0)
    assert base.step(ts) == shadow.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")
    assert active.last_cliff_plan == replace(shadow.last_cliff_plan, applied=True)
    assert active.last_cliff_plan.reason == "falling_relay_recheck_drop"

    ts = _high_relay_frame(37, next_y, next_vy)
    decision = active.step(ts)
    if hooks:
        assert decision == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
        if next_vy == 300.0:
            assert active.last_cliff_plan.reason == "falling_relay_rechecked_hook"
            assert active.last_cliff_plan.applied
    else:
        assert decision == ActionDecision(False, "AIRBORNE", "hold_none")
    paused = replace(ts, perception=replace(ts.perception, state=GameState.PAUSED))
    assert active.step(paused) == ActionDecision(False, "IDLE", "not_playing")


@pytest.mark.parametrize(
    "next_y, next_vy, lamp_visible, hooks",
    [
        pytest.param(330, 300.0, True, True, id="small-correction"),
        pytest.param(327, 300.0, True, False, id="large-correction"),
        pytest.param(330, -300.0, True, False, id="rising-track"),
        pytest.param(330, 300.0, False, False, id="missing-lamp"),
    ],
)
def test_relay_recheck_allows_small_box_correction_while_still_falling(next_y, next_vy, lamp_visible, hooks):
    active = _policy(active=True)
    _relay_after_high_release(active)
    for tick, y in enumerate((248, 265, 276, 294, 331), start=32):
        frame = _high_relay_frame(tick, y, 1200.0 if tick == 36 else 250.0, distance=328.0, top=238)
        assert active.step(frame) == ActionDecision(False, "AIRBORNE", "hold_none")
    assert active.last_cliff_plan.reason == "falling_relay_recheck_drop"

    lamps = (_lamp(315.0, 238),) if lamp_visible else ()
    current = replace(_frame(37, next_y, next_vy, -300.0, lamps), t=0.917, vx_px_s=780.0)
    decision = active.step(current)
    if hooks:
        assert decision == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
        assert active.last_cliff_plan.reason == "falling_relay_rechecked_hook"
        assert active.last_cliff_plan.applied
    else:
        assert decision == ActionDecision(False, "AIRBORNE", "hold_none")


@pytest.mark.parametrize("mismatch_tick", [35, 37], ids=["before-wait", "after-wait"])
def test_relay_recheck_checks_both_edges_of_a_full_lamp(mismatch_tick):
    active = _policy(active=True)
    _relay_after_high_release(active)
    for tick, y in enumerate((275, 274, 295, 298, 343, 347), start=32):
        vy = {36: 1200.0, 37: 300.0}.get(tick, 250.0)
        ts = _high_relay_frame(tick, y, vy, distance=326.0, top=247)
        if tick == mismatch_tick:
            box = BBox(718, 247, 838, 325) if tick == 35 else BBox(679, 247, 799, 325)
            lamps = (Chandelier(box, box.cx, box.y2, box.cx - _REF),)
            ts = replace(ts, perception=replace(ts.perception, chandeliers=lamps), valid_chandeliers=lamps)
        decision = active.step(ts)
        if tick == 36 and mismatch_tick == 35:
            assert decision == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
            assert active.last_cliff_plan is None or active.last_cliff_plan.reason != "falling_relay_recheck_drop"
            return
        assert decision == ActionDecision(False, "AIRBORNE", "hold_none")
        if tick == 36:
            assert active.last_cliff_plan.reason == "falling_relay_recheck_drop"


def test_relay_can_wait_on_a_newly_uncropped_lamp_with_one_nominal_steep_fit():
    active = _policy(active=True)
    _relay_after_high_release(active)
    for tick, y in enumerate((275, 274, 295, 298, 334), start=32):
        ts = _high_relay_frame(tick, y, 1200.0 if tick == 36 else 250.0, distance=372.0, top=238)
        if tick == 35:
            assert ts.valid_chandeliers[0].bbox.x2 == _RIGHT
        assert active.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")
    assert ts.valid_chandeliers[0].bbox.x2 < _RIGHT - 3
    # The slower fit reaches the steep angle at longer delays only on the predicted frame.
    assert active.last_cliff_plan.reason == "falling_relay_recheck_drop"

    # The new pose gives both fits steep contact at the nominal delay.
    current = _high_relay_frame(37, 365, 300.0, distance=372.0, top=238)
    assert active.step(current) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.last_cliff_plan.reason == "falling_relay_rechecked_hook"


@pytest.mark.parametrize("scene", ["consistent_drop", "repeated_spike", "visible_bank", "laser", "rescue_distance"])
def test_rechecking_a_distant_relay_preserves_other_ordinary_hooks(scene):
    base, active = _policy(), _policy(active=True)
    for policy in (base, active):
        _relay_after_high_release(policy)
    poses = {
        "consistent_drop": (275, 281, 295, 316),
        "repeated_spike": (275, 274, 260, 298),
    }.get(scene, (275, 274, 295, 298))
    distance = 320.0 if scene == "rescue_distance" else 344.0
    for tick, feet in enumerate(poses, start=32):
        ts = _high_relay_frame(tick, feet, 250.0, distance=distance)
        assert active.step(ts) == base.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")

    ts = _high_relay_frame(36, 364 if scene == "rescue_distance" else 343, 1200.0, distance=distance)
    if scene == "visible_bank":
        gap = CliffSegment(_REF - 65, _RIGHT - 25)
        ts = replace(ts, perception=replace(ts.perception, cliffs=(gap,)))
    elif scene == "laser":
        laser = Obstacle("laser", BBox(_REF - 20, 530, _REF + 175, 552), -20.0)
        ts = replace(ts, perception=replace(ts.perception, obstacles=(laser,)))
    assert active.step(ts) == base.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.last_cliff_plan is None or active.last_cliff_plan.reason != "falling_relay_recheck_drop"


@pytest.mark.parametrize("reason", ["late", "pose_jump", "pose_above_window", "lamp_changed", "bank", "laser", "paused"])
def test_relay_recheck_expires_without_matching_observations(reason):
    active = _policy(active=True)
    _approach_distant_relay(active)
    assert active.step(_high_relay_frame(36, 343, 1200.0)) == ActionDecision(False, "AIRBORNE", "hold_none")
    assert active.last_cliff_plan.reason == "falling_relay_recheck_drop"

    y = {"pose_jump": 399, "pose_above_window": 344}.get(reason, 363)
    ts = _high_relay_frame(37, y, 300.0,
                           distance=370.0 if reason == "lamp_changed" else 344.0)
    if reason == "late":
        ts = replace(ts, t=ts.t + 0.015)
    elif reason == "bank":
        ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(_REF - 65, _RIGHT - 25),)))
    elif reason == "laser":
        laser = Obstacle("laser", BBox(_REF - 20, 530, _REF + 175, 552), -20.0)
        ts = replace(ts, perception=replace(ts.perception, obstacles=(laser,)))
    elif reason == "paused":
        ts = replace(ts, perception=replace(ts.perception, state=GameState.PAUSED))

    assert not active.step(ts).desired_space_down
    assert active.last_cliff_plan is None or active.last_cliff_plan.reason != "falling_relay_rechecked_hook"

    following = _high_relay_frame(38, 380, 300.0)
    active.step(following)
    assert active.last_cliff_plan is None or active.last_cliff_plan.reason != "falling_relay_rechecked_hook"


@pytest.mark.parametrize("start, fitted", [(3, True), (6, False)])
def test_terminal_short_hook_uses_current_lamp_and_standard_input_state(forecast, start, fitted):
    forecast(_terminal_forecast)
    base_rng, shadow_rng = random.Random(12), random.Random(12)
    base = _released_terminal_policy(None, base_rng)
    shadow = _released_terminal_policy(False, shadow_rng)
    active = _released_terminal_policy(True, random.Random(12))
    for tick in range(start, 8):
        ts = _terminal_frame(tick)
        assert base.step(ts) == shadow.step(ts) == active.step(ts)

    ts = _terminal_frame(8)
    ordinary = base.step(ts)
    assert not ordinary.desired_space_down
    assert shadow.step(ts) == ordinary
    assert base_rng.getstate() == shadow_rng.getstate()
    assert active.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active._grapple_start_t == ts.t
    plan = active.last_cliff_plan
    assert plan == replace(shadow.last_cliff_plan, applied=True)
    assert plan.reason == "landing_short_hook"
    assert plan.target_px == ts.valid_chandeliers[0].dist_px
    assert plan.landing_bank_px == 315.0
    if fitted:
        assert plan.landing_margin_px < 0.0
        assert plan.flight_samples >= 4
    else:
        assert plan.landing_margin_px is None
        assert plan.flight_samples == 0

    paused = replace(ts, perception=replace(ts.perception, state=GameState.PAUSED))
    assert active.step(paused) == ActionDecision(False, "IDLE", "not_playing")


@pytest.mark.parametrize("guard", ["cooldown", "enough_margin", "borderline_margin", "prediction_only", "hidden_bank",
                                    "untrusted_scroll", "lamp_contour", "observer_error"])
def test_terminal_short_hook_preserves_baseline_when_evidence_is_inadequate(forecast, monkeypatch, guard):
    def prediction(ts):
        ordinary = _terminal_forecast(ts)
        if ts.t < 8 * _DT:
            return ordinary
        if guard == "prediction_only":
            return replace(ordinary, visible=(_lamp(32.0),), upcoming_px=(160.0,))
        if guard == "hidden_bank":
            return replace(ordinary, bank_px=None)
        if guard == "untrusted_scroll":
            return replace(ordinary, speed_trusted=False)
        return ordinary

    forecast(prediction)
    base, active = _released_terminal_policy(None), _released_terminal_policy(True)
    start = 6 if guard == "lamp_contour" else 3
    bank = {"enough_margin": 246.0, "borderline_margin": 287.0}.get(guard, 315.0)
    for tick in range(start, 8):
        ts = _terminal_frame(tick, bank=bank)
        assert active.step(ts) == base.step(ts)

    ts = _terminal_frame(8, bank=bank, visible=guard != "prediction_only")
    if guard == "cooldown":
        active._grapple_release_t = base._grapple_release_t = ts.t - 0.035
    if guard == "lamp_contour":
        false_box = BBox(_REF, 254, _REF + 24, 287)
        ts = replace(ts, perception=replace(ts.perception, player=replace(ts.perception.player, bbox=false_box)))
    if guard == "observer_error":
        monkeypatch.setattr(active._cliff_route._flight, "update", _raise_planner_error)

    decision = active.step(ts)
    assert decision == base.step(ts)
    assert not decision.desired_space_down
    plan = active.last_cliff_plan
    assert plan is None or not plan.applied
    if guard == "enough_margin":
        assert plan.reason == "landing_margin_sufficient"
        assert plan.landing_margin_px > 0.0
    elif guard == "borderline_margin":
        assert plan.reason == "landing_margin_uncertain"
        assert plan.landing_margin_px < 0.0
    elif guard == "prediction_only":
        assert plan.reason == "landing_await_visible_lamp"
        assert plan.target_px == 160.0
    elif guard == "observer_error":
        assert plan.reason == "planner_error"



def test_terminal_diagnosis_keeps_the_same_actionable_route_plan_in_both_modes(forecast, monkeypatch):
    forecast(lambda ts: _Forecast(
        bank_px=390.0, open_cliff=False, visible=ts.valid_chandeliers,
        observed_lamps=len(ts.valid_chandeliers),
    ))
    base, shadow, active = (_released_terminal_policy(mode) for mode in (None, False, True))
    terminal_calls = []

    def landing_diagnosis(frame, _ready_s):
        terminal_calls.append(frame.ts.t)
        return CliffPlan("baseline", "unknown", "landing_margin_short"), None

    for policy in (shadow, active):
        monkeypatch.setattr(policy._cliff_route, "landing_plan", landing_diagnosis)

    def frame(tick):
        ts = _air(tick)
        return replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(_REF - 150, _REF + 390),)))

    first = frame(0)
    assert active.step(first) == shadow.step(first) == base.step(first)

    ts = frame(1)
    ordinary = base.step(ts)
    assert not ordinary.desired_space_down and shadow.step(ts) == ordinary
    assert active.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert shadow.last_cliff_plan.reason == "hook_window_open"
    assert active.last_cliff_plan == replace(shadow.last_cliff_plan, applied=True)
    assert terminal_calls == [ts.t, ts.t]



@pytest.mark.parametrize("moving", [False, True])
def test_terminal_independent_lamp_confirmation_checks_actual_scroll(forecast, monkeypatch, moving):
    speed = 200.0
    policy = _released_terminal_policy(True)
    observed = []
    forecast(lambda ts: _Forecast(
        speed_px_s=speed, bank_px=ts.perception.cliffs[0].x2 - _REF if ts.t >= 8 / 60 else None,
        open_cliff=False,
    ))
    original = policy._cliff_route.landing_plan

    def record(frame, ready_s):
        observed.append(frame.lamps)
        return original(frame, ready_s)

    monkeypatch.setattr(policy._cliff_route, "landing_plan", record)
    for tick in range(2, 9):
        back = (8 - tick) / 60
        lamp = _lamp(32.0 + (speed * back if moving else 0.0))
        y, vy = 300.0 - 420.0 * back + 1700.0 * back**2, 420.0 - 3400.0 * back
        ts = _frame(tick, y, vy, -300.0, (lamp,))
        ts = replace(ts, t=tick / 60, eff_feet_y=y - 23.0, perception=replace(
            ts.perception, cliffs=(CliffSegment(_VISION.playfield_x1 + 4, round(_REF + 280.0 + speed * back)),),
        ))
        decision = policy.step(ts)
    assert observed == ([(lamp,)] if moving else [()])
    if not moving:
        assert not decision.desired_space_down



@pytest.mark.parametrize(("distance", "speed", "bank", "hooks"), [
    pytest.param(18.0, _SPEED, 315.0, False, id="lamp-behind-forward-hand-at-extension"),
    pytest.param(42.0, 1350.0, 445.0, False, id="fast-scroll-closes-same-lamp-window"),
    pytest.param(42.0, _SPEED, 315.0, True, id="same-distance-with-room-to-extend"),
])
def test_terminal_hook_requires_room_for_a_forward_hand_after_input_lag(forecast, distance, speed, bank, hooks):
    forecast(lambda ts: replace(_terminal_forecast(ts), speed_px_s=speed))
    base, shadow, active = (_released_terminal_policy(mode) for mode in (None, False, True))
    for tick in range(3, 8):
        ts = _terminal_frame(tick, bank=bank, distance=distance, speed=speed)
        assert active.step(ts) == shadow.step(ts) == base.step(ts)

    ts = _terminal_frame(8, bank=bank, distance=distance, speed=speed)
    ordinary = base.step(ts)
    assert not ordinary.desired_space_down
    assert shadow.step(ts) == ordinary
    assert active.step(ts).desired_space_down is hooks
    if hooks:
        assert active.last_cliff_plan.reason == "landing_short_hook"
        assert active.last_cliff_plan == replace(shadow.last_cliff_plan, applied=True)
    else:
        assert active.last_cliff_plan.reason == "landing_margin_short"
        assert active.last_cliff_plan == shadow.last_cliff_plan



def _continuous_descent_frame(index, *, height=None, lamps_visible=True):
    elapsed = (0.000, 0.019, 0.037, 0.056, 0.075, 0.098, 0.117)[index]
    y = (275, 274, 273, 298.5, 325.5, 341.5, 341.5)[index] if height is None else height
    vy = (160, 20, -80, 1020, 1340, 830, 190)[index]
    left = (790, 775, 760, 746, 717, 703, 688)[index]
    right = min(_RIGHT, left + 146)
    box = BBox(left, 251, right, 326)
    lamps = (Chandelier(box, box.cx, box.y2, box.cx - _REF),) if lamps_visible else ()
    ts = _frame(0, y, vy, -300.0, lamps)
    floor = round(y - 1)
    player_box = BBox(_REF - 14, round(2 * (y - 27.5) - floor), _REF + 14, floor)
    return replace(
        ts, t=0.790 + elapsed, eff_feet_y=float(floor), vx_px_s=820.0 if index <= 4 else 850.0,
        perception=replace(ts.perception, player=replace(ts.perception.player, bbox=player_box, feet_y=float(floor))),
    )


@pytest.mark.parametrize("ready_on_first_recheck", [False, True], ids=["two-rechecks", "one-recheck"])
@pytest.mark.parametrize("uneven_samples", [False, True], ids=["even-drop", "uneven-drop"])
def test_continuous_descent_rechecks_fresh_lamp_until_the_catch_window(ready_on_first_recheck, uneven_samples):
    base_rng, shadow_rng = random.Random(13), random.Random(13)
    base, shadow = _policy(rng=base_rng, jitter=True), _policy(active=False, rng=shadow_rng, jitter=True)
    active = _policy(active=True, rng=random.Random(13), jitter=True)
    for policy in (base, shadow, active):
        _relay_after_high_release(policy)
        for index in range(4):
            height = 293 if uneven_samples and index == 3 else None
            frame = _continuous_descent_frame(index, height=height)
            assert policy.step(frame) == ActionDecision(False, "AIRBORNE", "hold_none")

    ts = _continuous_descent_frame(4, height=326 if uneven_samples else None)
    assert base.step(ts) == shadow.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert base_rng.getstate() == shadow_rng.getstate()
    assert active.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")
    assert active.last_cliff_plan == replace(shadow.last_cliff_plan, applied=True)
    assert active.last_cliff_plan.reason == "falling_relay_descent_wait"
    assert active.last_cliff_plan.window_start_s > 0.025

    if ready_on_first_recheck:
        decision = active.step(_continuous_descent_frame(5, height=354))
    else:
        fresh_pose = replace(_continuous_descent_frame(5), vy_px_s=190.0)
        assert active.step(fresh_pose) == ActionDecision(False, "AIRBORNE", "hold_none")
        assert active.last_cliff_plan.reason == "falling_relay_descent_wait"
        assert not active.last_cliff_plan.applied
        decision = active.step(_continuous_descent_frame(6))
        assert active.last_cliff_plan.applied
    assert decision == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.last_cliff_plan.reason == "falling_relay_descent_hook"


def _with_relay_lamp(ts, box):
    lamps = (Chandelier(box, box.cx, box.y2, box.cx - _REF),)
    return replace(ts, perception=replace(ts.perception, chandeliers=lamps), valid_chandeliers=lamps)


@pytest.mark.parametrize("scene", ["isolated_fast_drop", "cumulative_drift", "lamp_width_changed", "visible_bank"])
def test_continuous_descent_requires_consecutive_poses_and_a_measured_lamp(scene):
    base, active = _policy(), _policy(active=True)
    for policy in (base, active):
        _relay_after_high_release(policy)
    for index in range(5):
        height = 282.5 if scene == "isolated_fast_drop" and index == 3 else None
        ts = _continuous_descent_frame(index, height=height)
        box = ts.valid_chandeliers[0].bbox
        if scene == "cumulative_drift" and index in (0, 1):
            ts = _with_relay_lamp(ts, replace(box, x1=box.x1 + (14 if index == 0 else 7)))
        elif scene == "lamp_width_changed" and index == 3:
            ts = _with_relay_lamp(ts, replace(box, x2=box.x2 - 9))
        elif scene == "visible_bank" and index == 4:
            cliff = CliffSegment(_REF - 65, _RIGHT - 25)
            ts = replace(ts, perception=replace(ts.perception, cliffs=(cliff,)))
        actual, ordinary = active.step(ts), base.step(ts)
        assert actual == ordinary
    assert actual.desired_space_down
    assert active.last_cliff_plan is None or active.last_cliff_plan.reason != "falling_relay_descent_wait"


@pytest.mark.parametrize("loss", ["lamp", "late_frame", "laser", "bank", "shield", "rush", "pause"])
def test_continuous_descent_releases_pending_window_when_the_scene_changes(loss):
    active = _policy(active=True)
    _relay_after_high_release(active)
    for index in range(6):
        assert not active.step(_continuous_descent_frame(index)).desired_space_down
    assert active.last_cliff_plan.reason == "falling_relay_descent_wait"

    ts = _continuous_descent_frame(6, lamps_visible=loss != "lamp")
    if loss == "late_frame":
        ts = replace(ts, t=ts.t + 0.018)
    elif loss == "laser":
        laser = Obstacle("laser", BBox(_REF - 20, 530, _REF + 175, 552), -20.0)
        ts = replace(ts, perception=replace(ts.perception, obstacles=(laser,)))
    elif loss == "bank":
        cliff = CliffSegment(_REF - 65, _RIGHT - 25)
        ts = replace(ts, perception=replace(ts.perception, cliffs=(cliff,)))
    elif loss == "shield":
        ts = replace(ts, perception=replace(ts.perception, player=replace(ts.perception.player, shielded=True)))
    elif loss == "rush":
        ts = replace(ts, perception=replace(ts.perception, is_rush=True))
    elif loss == "pause":
        ts = replace(ts, perception=replace(ts.perception, state=GameState.PAUSED))

    active.step(ts)
    plan = active.last_cliff_plan
    assert plan is None or not plan.reason.startswith("falling_relay_descent_")
    assert active._falling_relay._recheck is None


def test_continuous_descent_yields_to_a_rescue_hook_on_the_next_frame():
    active = _policy(active=True)
    _relay_after_high_release(active)
    for index in range(5):
        assert not active.step(_continuous_descent_frame(index)).desired_space_down
    assert active.last_cliff_plan.reason == "falling_relay_descent_wait"

    ts = _continuous_descent_frame(5, height=390)
    box = BBox(679, 251, 825, 326)
    rescue = replace(_with_relay_lamp(ts, box), vy_px_s=1120.0)
    assert active.step(rescue) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    plan = active.last_cliff_plan
    assert plan is None or not plan.reason.startswith("falling_relay_descent_")



def test_continuous_descent_expires_without_a_verified_contact_on_the_second_recheck():
    active = _policy(active=True)
    _relay_after_high_release(active)
    for index in range(6):
        assert not active.step(_continuous_descent_frame(index)).desired_space_down
    assert active.last_cliff_plan.reason == "falling_relay_descent_wait"

    ts = _continuous_descent_frame(6, height=339.5)
    ts = _with_relay_lamp(ts, BBox(701, 251, 847, 326))
    assert active.step(ts) == ActionDecision(False, "AIRBORNE", "hold_none")
    assert active.last_cliff_plan is None or not active.last_cliff_plan.reason.startswith("falling_relay_descent_")
    assert active._falling_relay._recheck is None



def test_continuous_descent_rechecks_small_center_correction_across_both_measurements():
    active = _policy(active=True)
    _relay_after_high_release(active)
    for index in range(5):
        assert not active.step(_continuous_descent_frame(index)).desired_space_down
    fresh_pose = replace(_continuous_descent_frame(5, height=343.5), vy_px_s=190.0)
    assert not active.step(fresh_pose).desired_space_down

    ts = _continuous_descent_frame(6, height=340.5)
    ts = _with_relay_lamp(ts, BBox(686, 251, 832, 326))
    assert active.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.last_cliff_plan.reason == "falling_relay_descent_hook"



def test_continuous_descent_preserves_the_ordinary_hook_when_a_fit_supports_the_steep_angle():
    active = _policy(active=True)
    _relay_after_high_release(active)
    for index in range(5):
        assert not active.step(_continuous_descent_frame(index)).desired_space_down
    assert active.last_cliff_plan.reason == "falling_relay_descent_wait"

    ts = _continuous_descent_frame(5, height=343.5)
    assert active.step(ts) == ActionDecision(True, "GRAPPLING", "grapple_chandelier")
    assert active.last_cliff_plan is None or not active.last_cliff_plan.applied


def test_continuous_descent_recheck_rejects_two_frames_without_net_drop():
    active = _policy(active=True)
    _relay_after_high_release(active)
    for index, left in enumerate((794, 779, 764, 750, 721, 709, 679)):
        ts = _continuous_descent_frame(index, height=325.5 if index >= 5 else None)
        ts = _with_relay_lamp(ts, BBox(left, 227, min(_RIGHT, left + 146), 302))
        if index >= 5:
            ts = replace(ts, vy_px_s=290.0 if index == 5 else 64.0)
        decision = active.step(ts)
        if index in (4, 5):
            assert active.last_cliff_plan.reason == "falling_relay_descent_wait"
        assert not decision.desired_space_down

    assert active._falling_relay._recheck is None


def test_rolling_hook_forecast_never_fires_for_a_future_or_missing_lamp():
    cfg = BotConfig(default_vx_px_s=760.0, enable_human_jitter=False)
    policy = BotPolicy(cfg)
    policy.enable_lamp_planning(_VISION, strategy="rolling", active=True)
    for tick in range(4):
        back = (5 - tick) * _DT
        feet = 275.0 - 40.0 * back + 1700.0 * back**2
        frame = _frame(tick, feet, 40.0 - 3400.0 * back, -180, (_lamp(205.0 + 760.0 * back, 253),))
        frame = replace(frame, vx_px_s=760.0)
        assert not policy.step(frame).desired_space_down

    plan = policy.last_cliff_action_plan
    assert plan is not None and not plan.applied
    hook, = plan.actions
    assert hook.kind == "hook" and hook.earliest_s >= 0.15
    assert hook.latest_s + 0.170 <= plan.horizon_s == 0.8

    for tick in range(4, 16):
        frame = _frame(tick, 320.0, 460.0, -180, ())
        assert not policy.step(frame).desired_space_down
        assert policy.last_cliff_action_plan is None


@pytest.mark.parametrize("guard", [
    None, "cooldown", "stale", "prediction", "later_lamp", "ordinary_window", "shore",
    "late_steep_claw", "better_next_frame", "last_chance", "shorter_than_cadence",
])
def test_rolling_terminal_relay_checks_each_claw_across_delays_and_preserves_later_windows(guard):
    speed, bank = 786.0, 253.0
    lamp, y, vy = _lamp(33.0), 295.0, 513.0
    dt, gravity = _DT, 3447.0
    if guard == "late_steep_claw":
        # The steep claw launches beyond this lamp at the late input bound.
        lamp, y, vy = _lamp(23.0, 285), 350.0, 250.0
    elif guard == "last_chance":
        y, dt = 288.0, 0.030
    elif guard == "better_next_frame":
        lamp, y, vy = _lamp(48.0), 288.0, 559.0
        speed, bank, dt, gravity = 866.0, 268.0, 0.023, 4400.0
    elif guard == "shorter_than_cadence":
        lamp = Chandelier(BBox(415, 252, 561, 325), 488.0, 325, 43.0)
        y, vy = 290.9369, 581.3526
        speed, bank, dt, gravity = 849.4712, 263.0, 0.02849, 4400.0
    ts = _frame(10, y, vy, -180.0, (lamp,))
    ts = replace(ts, vx_px_s=speed)
    prediction = _Forecast(speed_px_s=speed, bank_px=bank, open_cliff=False, visible=(lamp,))
    flight = FlightEstimate(y, vy, True, 6, "free_flight", gravity, 1350.0, ts.floor_y, 0.0, 0.1)
    landing = CliffPlan("baseline", "unknown", "landing_margin_short")
    ready_s = 0.0
    if guard == "cooldown":
        ready_s = 0.01
    elif guard == "stale":
        flight = replace(flight, observation_age_s=2 * _DT)
    elif guard == "prediction":
        ts = replace(ts, perception=replace(ts.perception, chandeliers=()))
    elif guard == "later_lamp":
        ts = replace(ts, valid_chandeliers=(lamp, _lamp(209.0)))
    elif guard == "ordinary_window":
        landing = replace(landing, action="wait", reason="landing_short_window_ahead", window_start_s=_DT)
    elif guard == "shore":
        prediction = replace(prediction, bank_px=170.0)
    planner = CliffActionPlanner(CliffRoutePlanner(BotConfig(), _REF, -1080.0))
    frame = _LandingFrame(ts, prediction, flight, None, (lamp,), dt)
    fast_speed = planner._route._fast_speed(speed)
    if guard == "late_steep_claw":
        assert planner._terminal_support(frame, flight, lamp, fast_speed) == (4, 0)
    if guard == "better_next_frame":
        support = min(planner._terminal_support(frame, flight, lamp, fast_speed))
        assert 2 <= support < 4
        assert not planner._terminal_window_closes(frame, flight, lamp, fast_speed)
    if guard == "shorter_than_cadence":
        assert min(planner._terminal_support(frame, flight, lamp, fast_speed)) == 2
        assert planner._terminal_support(frame, flight, lamp, fast_speed, 0.008) == (4, 4)
    recommendation = planner.terminal_relay(frame, landing, ready_s)
    if guard not in (None, "last_chance", "shorter_than_cadence"):
        assert recommendation is None
    else:
        plan, target, reason = recommendation
        assert target is lamp
        hook, = plan.actions
        assert hook.kind == "hook" and hook.earliest_s == hook.latest_s == 0.0
        assert reason == ("rolling_terminal_relay" if guard is None else "rolling_terminal_last_chance")


def test_rolling_terminal_relay_preserves_the_better_frame_after_a_capture_gap():
    speed = 510.0
    lamp = Chandelier(BBox(407, 230, 543, 308), 475.0, 308, 30.0)
    ts = replace(_frame(10, 265.0, 350.0, -180.0, (lamp,)), vx_px_s=speed)
    forecast = _Forecast(speed_px_s=speed, bank_px=260.0, open_cliff=False, visible=(lamp,))
    flight = FlightEstimate(265.0, 350.0, True, 6, "free_flight", 3447.0, 1350.0, ts.floor_y, 0.0, 0.1)
    landing = CliffPlan("baseline", "unknown", "landing_margin_short")
    planner = CliffActionPlanner(CliffRoutePlanner(BotConfig(), _REF, -1080.0))
    frame = _LandingFrame(ts, forecast, flight, None, (lamp,), 0.048)
    fast_speed = planner._route._fast_speed(speed)
    assert planner._terminal_support(frame, flight, lamp, fast_speed) == (2, 2)
    assert planner.terminal_relay(frame, landing, 0.0) is None

    elapsed = 0.020
    next_lamp = _move_lamp(lamp, speed * elapsed)
    y, vy = 272.6894, 418.94
    next_ts = replace(_frame(11, y, vy, -180.0, (next_lamp,)), t=ts.t + elapsed, vx_px_s=speed)
    next_forecast = replace(forecast, bank_px=249.8, visible=(next_lamp,))
    next_flight = replace(flight, feet_y=y, vy_px_s=vy)
    next_frame = _LandingFrame(next_ts, next_forecast, next_flight, None, (next_lamp,), elapsed)
    assert planner._terminal_support(next_frame, next_flight, next_lamp, fast_speed) == (4, 4)
    _, target, reason = planner.terminal_relay(next_frame, landing, 0.0)
    assert target is next_lamp and reason == "rolling_terminal_relay"


def test_rolling_terminal_relay_hooks_before_the_lamp_leaves_eligible_range():
    speed = 420.0
    lamp = Chandelier(BBox(377, 225, 537, 303), 457.0, 303, 12.0)
    ts = replace(_frame(10, 260.0, 400.0, -180.0, (lamp,)), vx_px_s=speed)
    forecast = _Forecast(speed_px_s=speed, bank_px=250.0, open_cliff=False, visible=(lamp,))
    flight = FlightEstimate(260.0, 400.0, True, 6, "free_flight", 3447.0, 1350.0, ts.floor_y, 0.0, 0.1)
    landing = CliffPlan("baseline", "unknown", "landing_margin_short")
    planner = CliffActionPlanner(CliffRoutePlanner(BotConfig(), _REF, -1080.0))
    frame = _LandingFrame(ts, forecast, flight, None, (lamp,), 0.048)
    fast_speed = planner._route._fast_speed(speed)
    assert planner._terminal_support(frame, flight, lamp, fast_speed) == (2, 2)
    assert planner._terminal_support(frame, flight, lamp, fast_speed, 0.015833) == (0, 0)

    _, target, reason = planner.terminal_relay(frame, landing, 0.0)
    assert target is lamp and reason == "rolling_terminal_last_chance"


@pytest.mark.parametrize("shore", ["clear", "unseen", "narrow", "laser", "occluded", "weak_rise"])
def test_rolling_release_requires_an_explicit_experiment_and_a_confirmed_safe_shore(shore):
    speed = 510.0
    cfg = BotConfig(default_vx_px_s=speed, enable_human_jitter=False)
    route, shadow, active, experiment = [BotPolicy(cfg, rng=random.Random(0)) for _ in range(4)]
    route.enable_lamp_planning(_VISION, active=True)
    shadow.enable_lamp_planning(_VISION, strategy="rolling")
    active.enable_lamp_planning(_VISION, strategy="rolling", active=True)
    experiment.enable_lamp_planning(_VISION, strategy="rolling", active=True, experimental_rolling_shore_release=True)
    for tick in range(11):
        t = tick * _DT
        feet = 414.0 + 310.0 * min(t, 0.1) - 260.0 * max(0.0, t - 0.1)
        vy = 310.0 if t < 0.1 else -260.0
        if shore == "weak_rise" and tick >= 7:
            feet, vy = 424.5 + 3.0 * (10 - tick), -115.0
        frame = _frame(tick, feet, vy, -180, (_lamp(205.0 - speed * t, 253),))
        bank_x = _RIGHT if shore == "unseen" else round(_REF + 300.0 - speed * t)
        cliffs = (CliffSegment(370, bank_x),)
        obstacles = ()
        player = frame.perception.player
        if shore == "narrow":
            cliffs += (CliffSegment(bank_x + 86, _RIGHT),)
        if shore == "laser" and tick == 10:
            bbox = BBox(bank_x + 105, 530, bank_x + 128, 552)
            obstacles = (Obstacle("laser", bbox, bbox.x1 - _REF),)
        if shore == "occluded" and tick == 10:
            player = replace(player, bbox=None, detected=False, feet_y=None)
        frame = replace(frame, vx_px_s=speed, perception=replace(
            frame.perception, cliffs=cliffs, obstacles=obstacles, player=player,
        ))
        ordinary = route.step(frame)
        assert shadow.step(frame) == ordinary
        assert active.step(frame) == ordinary
        decision = experiment.step(frame)
        if tick == 0:
            assert ordinary.reason == "grapple_chandelier"
        elif tick < 10:
            assert decision == ordinary == ActionDecision(True, "GRAPPLING", "grapple_hold")

    assert ordinary == ActionDecision(True, "GRAPPLING", "grapple_hold")
    if shore == "clear":
        assert decision == ActionDecision(False, "AIRBORNE", "grapple_release")
        planned = shadow.last_cliff_action_plan
        assert planned is not None and not planned.applied
        assert [action.kind for action in planned.actions] == ["release", "land"]
        assert planned.actions[0].earliest_s == 0.0
        assert 0.0 < planned.actions[1].earliest_s <= planned.actions[1].latest_s <= planned.horizon_s
        assert experiment.last_cliff_action_plan == replace(planned, applied=True)
        assert experiment.last_cliff_plan.reason == "rolling_shore_release"
        assert active.last_cliff_action_plan == planned
        assert active.last_cliff_plan == shadow.last_cliff_plan == replace(experiment.last_cliff_plan, applied=False)
    else:
        assert decision == ordinary
        assert active.last_cliff_action_plan is None
        assert experiment.last_cliff_action_plan is None


def _relay_history_index(query, distances, *, unique_target=True, near_failure=False):
    routes = [
        ObservedRoute(
            f"run-20261215-21595{i}", "cliff-001", "landed",
            (RouteCheckpoint(0.10, replace(query, lamp_px=distance)),),
            (RouteAction("hook", 0.10, query.feet_y, query.vy_px_s, distance, unique_visible_target=unique_target),
             RouteAction("release", 0.50, 330, -250, None)),
            RouteEvidence(("tail",), True, True, 0.8, 1.0, (0.10,), 0.9, (), "sustained_landing"),
        ) for i, distance in enumerate(distances)
    ]
    if near_failure:
        routes.append(replace(routes[0], route_id="cliff-002", outcome="fell"))
    routes.append(replace(routes[0], run_id="run-20261215-220000-2", outcome="fell"))
    routes.append(replace(routes[0], run_id="run-20260231-220000", outcome="fell"))
    return SuccessRouteIndex(tuple(routes))


@pytest.mark.parametrize("history_case", [
    "agreed", "tail_frame", "slow_frame", "insufficient", "near_failure", "ambiguous", "scene_change",
    "no_wide_spacing", "template_only",
])
def test_historical_hook_wait_changes_only_the_verified_active_key_edge(forecast, history_case):
    speed, feet, vy, target = 650.0, 355.0, -20.0, 170.0
    previous_s = 0.016
    next_s = {"tail_frame": 0.031, "slow_frame": 0.047}.get(history_case, previous_s)
    release_t = 0.115
    frames = [
        replace(_frame(tick, feet + vy * offset + 1700 * offset**2, vy + 3400 * offset,
                       max(_VISION.playfield_x1 + 4 - _REF, edge - speed * offset),
                       (_lamp(target - speed * offset, 235),) if tick >= 8 else ()),
                t=0.2 + offset, vx_px_s=speed)
        for tick, offset, edge in (
            (7, -previous_s, -22 if history_case == "scene_change" else -170),
            (8, 0.0, -170),
            (9, next_s, -170),
        )
    ]

    def build(ts):
        frame = _Forecast(speed_px_s=speed, visible=ts.valid_chandeliers, observed_lamps=2,
                          evidence_source="observed", spacing_px=(425, 435))
        if history_case == "template_only":
            return replace(frame, first_px=85, spacing_px=(245, 255), support=3, evidence_source="template")
        if history_case == "no_wide_spacing":
            return replace(frame, spacing_px=None)
        return frame

    forecast(build)
    ts = frames[1]
    query = RouteQuery.from_tracked(ts, "relay", since_release_s=ts.t - release_t, vision=_VISION)
    assert query is not None
    old_target = round(target - speed * previous_s)
    historical_distances = (old_target - 1, old_target, old_target + 1)
    if history_case == "insufficient":
        historical_distances = historical_distances[:2]
    index = _relay_history_index(query, historical_distances, unique_target=history_case != "ambiguous",
                                 near_failure=history_case == "near_failure")
    cfg = BotConfig(dist_jitter_px=0.0)
    outcomes = {}
    for mode in ("off", "shadow", "active"):
        rng = random.Random(7)
        history = HistoricalHooks(_VISION, index)
        history.start_run("20261215-220000")
        policy = BotPolicy(cfg, rng=rng)
        configure_lamp_policy(policy, _VISION, None, mode=mode, strategy="rolling", history=history)
        # Start just after a verified release and deliver the same edge to both observers.
        policy._grapple_release_t = release_t
        history.note_dispatch(release_t, ActionDecision(False, "AIRBORNE", "grapple_release"),
                              space_pressed=False, space_released=True)
        decisions = []
        space_down = False
        shot_frame_plan = None
        for frame in frames:
            history.observe(frame)
            decision = policy.step(frame)
            decisions.append(decision)
            if frame is ts:
                shot_frame_plan = policy.last_cliff_plan
            desired = decision.desired_space_down
            history.note_dispatch(frame.t, decision, space_pressed=desired and not space_down,
                                  space_released=space_down and not desired)
            space_down = desired
        outcomes[mode] = decisions, shot_frame_plan, rng.getstate()

    off, shadow, active = (outcomes[mode] for mode in ("off", "shadow", "active"))
    assert off[0] == shadow[0] and off[2] == shadow[2]
    assert off[0][1].reason == "grapple_chandelier"
    if history_case in ("agreed", "tail_frame", "slow_frame"):
        assert not active[0][1].desired_space_down
        assert active[0][2].reason == "grapple_chandelier"
        assert shadow[1].reason == "historical_hook_wait"
        assert active[1] == replace(shadow[1], applied=True)
        assert active[1].window_end_s == pytest.approx(0.050)
    else:
        assert active[0] == off[0]
        assert shadow[1].reason != "historical_hook_wait"


def test_historical_wait_keeps_current_shot_when_fast_frame_overstates_remaining_window():
    route = CliffRoutePlanner(BotConfig(), _REF, -1080.0)
    speed, feet, vy, dt = 650.0, 340.0, 250.0, 0.016
    lamp = _lamp(165, 235)
    ts = replace(_frame(8, feet, vy, -73, (lamp,)), vx_px_s=speed)
    forecast = _Forecast(speed_px_s=speed, spacing_px=(425, 435), evidence_source="observed",
                         observed_lamps=2, visible=(lamp,))
    frame = _RouteFrame(ts, forecast, dt, feet, vy, (lamp,))
    hook, _ = route.air_plan(frame, lamp, 0.0)
    assert hook.reason == "hook_window_open"
    usual = route._windows(frame, feet, vy, 0.0, (0.0, dt, 2 * dt))[0]
    assert usual.start == 0.0 and usual.end == 2 * dt
    assert route._safe_to_wait(frame, lamp, replace(usual, start=dt))
    delayed_y, delayed_vy = route._fall(feet, vy, 0.050)
    assert route._verified_contact(frame, delayed_y, delayed_vy, 0.050, speed=None) is None

    hint = CliffActionHint(lamp.dist_px, 0.0, 0.04, 3, shot_times_s=(dt,) * 3, target_lamp=lamp)
    planner = CliffActionPlanner(route, lambda *_: hint)
    assert planner.historical_hook_wait(frame, lamp, since_release_s=0.1) is None


@pytest.mark.parametrize("ordinary_distance", [165, 192])
def test_historical_wait_checks_the_identity_of_the_ordinary_lamp(ordinary_distance):
    route = CliffRoutePlanner(BotConfig(), _REF, -1080.0)
    feet, vy, ordinary_top = (355.0, -20.0, 235) if ordinary_distance == 165 else (350.0, 20.0, 215)
    speed, dt = 650.0, 0.025
    historical = _lamp(165, 180)
    ordinary = _lamp(ordinary_distance, ordinary_top)
    ts = replace(_frame(8, feet, vy, -73, (historical, ordinary)), vx_px_s=speed)
    forecast = _Forecast(speed_px_s=speed, spacing_px=(425, 435), evidence_source="observed",
                         observed_lamps=2, visible=(ordinary,))
    frame = _RouteFrame(ts, forecast, dt, feet, vy, (ordinary,))
    hook, _ = route.air_plan(frame, ordinary, 0.0)
    assert hook.reason == "hook_window_open"

    priming = ts
    if ordinary_distance == historical.dist_px:
        # Lock the high lamp on an earlier frame before the two distances overlap.
        priming = replace(_frame(8, feet, vy, -73, (_lamp(175.4, 180),)), t=ts.t - 0.016, vx_px_s=speed)
    release_t = ts.t - 0.10
    query = RouteQuery.from_tracked(priming, "relay", since_release_s=priming.t - release_t, vision=_VISION)
    assert query is not None
    history = HistoricalHooks(_VISION, _relay_history_index(query, (148, 149, 150)))
    history.start_run("20261215-220000")
    history.note_dispatch(release_t, ActionDecision(False, "AIRBORNE", "grapple_release"),
                          space_pressed=False, space_released=True)
    history.observe(priming)
    if priming is not ts:
        history.observe(ts)
    hint = history(ts, "relay", ts.t - release_t)
    assert hint.matches(CliffAction("hook", dt, dt, ordinary_distance))
    assert hint.prefers_delay(historical, dt)
    assert not hint.prefers_delay(ordinary, dt)

    # The old distance-only comparison would have let this physically viable
    # ordinary target wait even though the history refers to the other lamp.
    distance_only = CliffActionHint(165, 0.0, 0.055, 3, shot_times_s=(dt,) * 3, target_lamp=ordinary)
    assert CliffActionPlanner(route, lambda *_: distance_only).historical_hook_wait(frame, ordinary, 0.1)
    assert CliffActionPlanner(route, history).historical_hook_wait(frame, ordinary, 0.1) is None


def test_historical_wait_rejects_a_failed_sample_between_successes(monkeypatch):
    route = CliffRoutePlanner(BotConfig(), _REF, -1080.0)
    speed, feet, vy, dt = 650.0, 355.0, -20.0, 0.016
    lamp = _lamp(165, 235)
    ts = replace(_frame(8, feet, vy, -73, (lamp,)), vx_px_s=speed)
    forecast = _Forecast(speed_px_s=speed, spacing_px=(425, 435), evidence_source="observed",
                         observed_lamps=2, visible=(lamp,))
    frame = _RouteFrame(ts, forecast, dt, feet, vy, (lamp,))
    hint = CliffActionHint(lamp.dist_px, 0.0, 0.04, 3, shot_times_s=(dt,) * 3, target_lamp=lamp)
    planner = CliffActionPlanner(route, lambda *_: hint)
    assert planner.historical_hook_wait(frame, lamp, since_release_s=0.1) is not None

    original = route._verified_contact

    def contact(frame, y, vy, delay, *, speed):
        if delay == dt:
            return None
        return original(frame, y, vy, delay, speed=speed)

    monkeypatch.setattr(route, "_verified_contact", contact)
    left, right = 2 * 0.050 / 7, 3 * 0.050 / 7
    # The generic window still groups the two successful grid samples.
    window, = route._windows(frame, feet, vy, 0.0, (left, dt, right), sample_s=0.050 / 7)
    assert window.start == left and window.end == right
    assert planner.historical_hook_wait(frame, lamp, since_release_s=0.1) is None


@pytest.mark.parametrize(
    ("fixtures", "bank", "end", "speed", "feet", "vy", "rise_bounds"),
    [
        ("no_boost", 172, _RIGHT - _REF, 510.0, 424.5, -115.0, (-190.0, -40.0)),
        ("fixed_810", 100, 430, 760.0, 275.5, -0.85 * 810.0, (-375.0, -225.0)),
    ],
)
def test_rolling_shore_rejects_early_fall_and_late_landing(fixtures, bank, end, speed, feet, vy, rise_bounds):
    cfg = BotConfig(default_vx_px_s=speed, enable_human_jitter=False)
    route = CliffRoutePlanner(cfg, _REF, -1080.0)
    planner = CliffActionPlanner(route)
    ts = _frame(10, feet, -115.0 if fixtures == "no_boost" else -300.0, -180, ())
    cliffs = (CliffSegment(370, _REF + bank),)
    if _REF + end < _RIGHT:
        cliffs += (CliffSegment(_REF + end, _RIGHT),)
    ts = replace(ts, vx_px_s=speed, perception=replace(ts.perception, cliffs=cliffs))
    forecast = _Forecast(speed_px_s=speed, bank_px=bank)
    frame = _RouteFrame(ts, forecast, _DT, feet, ts.vy_px_s, ())

    edge = bank if fixtures == "no_boost" else end
    edge_y, _ = predict_ballistic_y(feet, vy, edge / speed, cfg.gravity_px_s2, cfg.max_fall_vy_px_s)
    if fixtures == "no_boost":
        assert edge_y > ts.floor_y
    else:
        assert edge_y < ts.floor_y
    assert planner._release_landing(frame, feet - 27.5, 0.0, *rise_bounds) is None


@pytest.mark.parametrize(("hint_px", "support", "target_px"), [(190.0, 3, 190.0), (260.0, 3, 75.0), (190.0, 2, 75.0)])
def test_rolling_route_hint_only_ranks_real_hook_windows(hint_px, support, target_px):
    route = CliffRoutePlanner(BotConfig(enable_human_jitter=False), _REF, -1080.0)
    queries = []

    def lookup(frame, phase, since_release_s):
        queries.append((frame.t, phase, since_release_s))
        return CliffActionHint(hint_px, 0.04, 0.12, support)

    planner = CliffActionPlanner(route, lookup)
    lamps = (_lamp(75.0, 255), _lamp(190.0, 255))
    ts = _frame(12, 303.0, 230.0, -170.0, lamps)
    forecast = _Forecast(speed_px_s=750.0, visible=lamps)
    frame = _RouteFrame(ts, forecast, _DT, 303.0, 230.0, lamps)
    plan = planner.free_plan(frame, 0.0, since_release_s=0.14)
    assert plan is not None
    assert plan.actions[0].target_px == target_px
    assert queries == [(ts.t, "relay", 0.14)]

    # Even a highly supported hint cannot create a window during cooldown.
    assert planner.free_plan(frame, 0.75, since_release_s=0.14) is None
    assert len(queries) == 1
