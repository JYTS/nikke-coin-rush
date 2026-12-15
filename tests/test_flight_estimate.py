"""Synthetic observations and causal accuracy checks for FlightEstimator."""

import math
from dataclasses import FrozenInstanceError, replace
from statistics import mean

import pytest

from coinrush.bot.config import BotConfig
from coinrush.bot.flight_estimate import FlightEstimator
from coinrush.bot.tracker import PerceptionTracker, TrackedState, predict_ballistic_y
from coinrush.vision.types import BBox, Chandelier, FramePerception, GameState, PlayerState


CFG = BotConfig()
FLOOR = 562.0
CAP = CFG.max_fall_vy_px_s
HORIZON = 0.10
LAMP = Chandelier(BBox(375, 247, 514, 338), 444.5, 269.0, 0.0)


def _truth(y0: float, vy0: float, t: float, gravity: float) -> tuple[float, float]:
    uncapped_s = min(t, (CAP - vy0) / gravity)
    y = y0 + vy0 * uncapped_s + gravity * uncapped_s**2 / 2 + CAP * (t - uncapped_s)
    return y, min(CAP, vy0 + gravity * t)


def _floor_time(y: float, vy: float, gravity: float) -> float:
    cap_s = (CAP - vy) / gravity
    at_cap = y + 0.5 * (vy + CAP) * cap_s
    if at_cap < FLOOR:
        return cap_s + (FLOOR - at_cap) / CAP
    return (math.sqrt(vy**2 + 2 * gravity * (FLOOR - y)) - vy) / gravity


def _perception(
    feet: float | None, *, half_height: float = 27.5, center_shift: float = 0.0,
    lamp: bool = False, grounded: bool = False, ref_x: int = 445,
) -> FramePerception:
    box = None
    if feet is not None:
        center = feet - 27.5 + center_shift
        box = BBox(ref_x - 21, round(center - half_height), ref_x + 21, round(center + half_height))
    return FramePerception(
        GameState.PLAYING, 0.5, PlayerState(box is not None, box, box.y2 if box else None, grounded, False),
        grounded, (), None, (), (LAMP,) if lamp else (), (), 0.0,
    )


def _state(t: float, feet: float | None, **kwargs) -> TrackedState:
    p = _perception(feet, **kwargs)
    # Deliberately adversarial derived tracker values. Only the observation
    # and the tracked state/ground flags should affect the fit.
    return TrackedState(t, p, 700.0, 561.0, -1400.0, p.has_ground_under_player, ())


def _prime(estimator: FlightEstimator, *, holding: bool = False, y0: float = 360.0, vy0: float = -520.0):
    result = None
    for i in range(10):
        t = i * 0.017
        result = estimator.update(_state(t, _truth(y0, vy0, t, 3500.0)[0]), holding=holding)
    assert result and result.trusted
    return result


@pytest.mark.parametrize("gravity,apex", [(3400.0, 245.0), (3500.0, 262.5), (4400.0, 252.5)])
def test_clean_trajectory_and_signed_margin(gravity, apex):
    estimator = FlightEstimator(CFG, ref_x=470)
    y0 = 427.0
    vy0 = -math.sqrt(2.0 * gravity * (y0 - apex))
    for i in range(22):
        t = i * 0.018
        feet, vy = _truth(y0, vy0, t, gravity)
        result = estimator.update(_state(t, feet, ref_x=470))
        if i < 5:
            assert result is not None and result.landing_margin_px(80, 700) is None
        if i >= 9:
            assert result and result.trusted and result.phase == "free_flight"
            assert result.feet_y == pytest.approx(feet, abs=1.2)
            assert result.vy_px_s == pytest.approx(vy, abs=80)
            assert result.predict_y(0.10) == pytest.approx(_truth(y0, vy0, t + 0.10, gravity)[0], abs=12)
            reach = (_floor_time(y0, vy0, gravity) - t) * 680
            for bank in (reach - 40, reach + 40):
                assert result.landing_margin_px(bank, 680.0) == pytest.approx(reach - bank, abs=19)


def test_bridge_over_lamp_and_dropouts_expires_without_counting_predictions():
    estimator = FlightEstimator(CFG)
    fit = _prime(estimator)
    t0 = 9 * 0.017
    # Tracker can still mark this as the player. The crop lies inside a lamp.
    lamp_pose = estimator.update(_state(t0 + 0.016, 309.0, lamp=True))
    assert lamp_pose and lamp_pose.trusted and lamp_pose.samples == fit.samples
    assert lamp_pose.observation_age_s == pytest.approx(0.016)
    assert lamp_pose.feet_y == pytest.approx(fit.predict_y(0.016))

    missing = estimator.update(_state(t0 + 0.038, None))
    assert missing and missing.samples == fit.samples
    assert missing.feet_y == pytest.approx(fit.predict_y(0.038))
    assert estimator.update(_state(t0 + 0.060, None)) is None
    late = estimator.update(_state(t0 + 0.100, 335.0))
    assert late and not late.trusted and late.samples == 1


def test_tracker_rejected_self_lamp_does_not_hide_a_real_rolling_player():
    estimator, tracker = FlightEstimator(CFG), PerceptionTracker(CFG)
    for i in range(18):
        t = i * 0.016
        feet, _ = _truth(305.0, -430.0, t, 3500.0)
        p = _perception(feet, half_height=20 + i % 5)
        player_box = p.player.bbox
        self_lamp = Chandelier(
            BBox(410, player_box.y1 - 12, 492, player_box.y2 + 12),
            451.0, player_box.cy, 6.0,
        )
        tracked = tracker.update(t, replace(p, chandeliers=(self_lamp,)))
        assert tracked.valid_chandeliers == ()
        result = estimator.update(tracked, holding=True)
    assert result and result.phase == "free_flight" and result.trusted
    assert result.observation_age_s == 0.0
    assert result.feet_y == pytest.approx(feet, abs=1.5)


@pytest.mark.parametrize("holding,fps", [(False, 300), (True, 240), (True, 600)])
def test_high_rate_capture_keeps_a_time_span_with_fresh_observations(holding, fps):
    estimator = FlightEstimator(replace(CFG, target_fps=fps))
    for i in range(round(0.24 * fps) + 1):
        t = i / fps
        feet, vy = _truth(385.0, -650.0, t, 3500.0)
        result = estimator.update(_state(t, feet), holding=holding)
    assert result and result.trusted
    assert 5 <= result.samples <= 24
    assert result.observation_age_s == 0.0
    assert result.vy_px_s == pytest.approx(vy, abs=60.0)


def test_single_innovation_refuses_then_recovers_and_sustained_change_starts_fresh():
    estimator = FlightEstimator(CFG)
    fit = _prime(estimator)
    assert estimator.update(_state(0.170, 420.0)) is None
    assert estimator.update(_state(0.178, None)) is None
    now = 0.188
    recovered = estimator.update(_state(now, _truth(360.0, -520.0, now, 3500.0)[0]))
    assert recovered and recovered.trusted
    assert recovered.feet_y == pytest.approx(fit.predict_y(now - 0.153), abs=3)
    assert estimator.update(_state(0.205, 425.0)) is None
    changed = estimator.update(_state(0.223, 424.0))
    assert changed and changed.samples == 1 and not changed.trusted
    assert changed.landing_margin_px(40.0, 700.0) is None


@pytest.mark.parametrize("gravity,apex", [(3500.0, 262.5), (4400.0, 252.5)])
def test_held_pull_then_observable_detachment_without_button_change(gravity, apex):
    estimator = FlightEstimator(CFG)
    detach_t = 0.24
    release_feet = 385.0
    for i in range(12):
        t = i * 0.020
        feet = release_feet + 430 * (detach_t - t)
        result = estimator.update(_state(t, feet), holding=True)
        assert result and result.phase == "holding"
        assert not result.trusted and result.landing_margin_px(50, 700) is None

    launch_vy = -math.sqrt(2 * gravity * (release_feet - apex))
    trusted = []
    for i in range(17):
        dt = i * 0.020
        feet, vy = _truth(release_feet, launch_vy, dt, gravity)
        result = estimator.update(_state(detach_t + dt, feet), holding=True)
        if result and result.trusted:
            trusted.append(dt)
            assert result.vy_px_s == pytest.approx(vy, abs=105)
        if dt <= 0.060:
            assert result is None or not result.trusted
    assert trusted and trusted[0] <= 0.24
    assert estimator.update(_state(0.580, None), holding=True) is None


@pytest.mark.parametrize("mode", ["button", "release", "ground", "pause", "transition", "rush", "rollback", "duplicate", "gap", "reset"])
def test_mode_boundary_discards_preceding_segment(mode):
    estimator = FlightEstimator(CFG)
    holding = mode == "release"
    _prime(estimator, holding=holding)
    frame = _state(0.170, 340.0)
    if mode == "button":
        holding = True
    elif mode == "release":
        holding = False
    elif mode == "ground":
        frame = _state(0.170, FLOOR, grounded=True)
    elif mode == "pause":
        frame = replace(frame, perception=replace(frame.perception, state=GameState.PAUSED))
    elif mode == "transition":
        frame = replace(frame, perception=replace(frame.perception, is_transition=True))
    elif mode == "rush":
        frame = replace(frame, perception=replace(frame.perception, is_rush=True))
    elif mode == "rollback":
        frame = replace(frame, t=0.150)
    elif mode == "duplicate":
        frame = replace(frame, t=9 * 0.017)
    elif mode == "gap":
        frame = replace(frame, t=2.0)
    else:
        estimator.reset()
    broken = estimator.update(frame, holding=holding)
    assert broken is None or (not broken.trusted and broken.samples == 1)
    next_fit = estimator.update(_state(frame.t + 0.02, 334.0), holding=holding)
    assert next_fit and not next_fit.trusted and next_fit.samples <= 2


def test_held_catch_invalidates_a_fast_fall_without_button_change():
    estimator = FlightEstimator(CFG)
    for i in range(11):
        t = i * 0.015
        feet, _ = _truth(230.0, 900.0, t, 3500.0)
        falling = estimator.update(_state(t, feet), holding=True)
    assert falling and falling.trusted and falling.vy_px_s > 1300.0

    for i in range(1, 9):
        dt = i * 0.015
        arrested = estimator.update(_state(t + dt, feet + 250.0 * dt - 1050.0 * dt**2), holding=True)
        assert arrested is None or not arrested.trusted


def test_swing_and_stalled_pose_are_not_accepted_as_free_flight():
    for holding, vx, accel in ((False, 0.0, 0.0), (True, 100.0, 1400.0), (True, -500.0, 0.0)):
        estimator = FlightEstimator(CFG)
        for i in range(17):
            t = i * 0.018
            result = estimator.update(_state(t, 375 + vx * t + accel * t**2 / 2), holding=holding)
            assert result and not result.trusted


def test_nonfinite_fields_and_prediction_guards():
    estimator = FlightEstimator(CFG)
    result = _prime(estimator)
    with pytest.raises(FrozenInstanceError):
        result.feet_y = 0
    for bad in (math.nan, math.inf, -math.inf):
        assert result.landing_margin_px(bad, 700.0) is None
        assert result.landing_margin_px(60.0, bad) is None
        with pytest.raises(ValueError):
            result.predict_y(bad)
        with pytest.raises(ValueError):
            FlightEstimator(replace(CFG, gravity_px_s2=bad))
    with pytest.raises(ValueError):
        result.predict_y(-0.01)
    assert result.predict_y(0.0) == result.feet_y
    assert result.landing_margin_px(30, 0) is None
    assert result.landing_margin_px(30, -100) is None
    assert replace(result, phase="holding").landing_margin_px(30, 700) is None

    frame = _state(0.170, 400.0)
    assert estimator.update(replace(frame, floor_y=math.nan)) is None
    assert estimator.update(replace(frame, t=math.inf)) is None
    badly_boxed = replace(frame.perception.player, bbox=BBox(420, math.nan, 466, 374))
    invalid = replace(frame, perception=replace(frame.perception, player=badly_boxed))
    assert estimator.update(invalid) is None
    warmup = estimator.update(_state(0.190, 383.0))
    assert warmup and warmup.samples == 1 and not warmup.trusted


def test_floor_crossing_at_terminal_and_at_floor():
    estimator = FlightEstimator(CFG)
    for i in range(13):
        now = i * 0.016
        feet, _ = _truth(255.0, 1250.0, now, 4400)
        result = estimator.update(_state(now, feet))
    assert result and result.trusted and result.vy_px_s == pytest.approx(CAP, abs=8)
    assert result.landing_margin_px(15, 720) == pytest.approx((FLOOR - feet) / CAP * 720 - 15, abs=1)
    on_floor = replace(result, feet_y=FLOOR)
    assert on_floor.landing_margin_px(-2.0, 720) == 2.0
    assert replace(on_floor, feet_y=FLOOR + 1.0).landing_margin_px(-2.0, 720) is None
    departing = replace(on_floor, vy_px_s=-700.0, gravity_px_s2=3500.0)
    assert departing.landing_margin_px(0.0, 720) == pytest.approx(0.4 * 720)


def _p90(values):
    return sorted(values)[math.ceil(len(values) * 0.90) - 1]


def _near_lamp_forecasts(gravity, estimator_type=FlightEstimator):
    eligible = 0
    errors = {}
    starts = (
        (255, 700), (261, 510), (238, 390), (247, 190),
        (212, 550), (245, 310), (228, 710), (245, 850),
    )
    for case, (y0, vy0) in enumerate(starts):
        for onset in (1, 2, 3, 4):
            for bias_sign in (-1, 1):
                estimator, tracker = estimator_type(CFG), PerceptionTracker(CFG)
                floor_time = _floor_time(y0, vy0, gravity)
                t, i = 0.0, 0
                while t + HORIZON < floor_time:
                    feet, vy = _truth(y0, vy0, t, gravity)
                    dist = 126 + 8 * (case % 3) - (600 + 20 * case) * t
                    left = int(445 + dist - 72)
                    lamp = Chandelier(BBox(left, 249, left + 144, 332), left + 72.0, 310.0, dist)
                    shift = 2.1 * math.sin(i * 2.17 + case) + 1.2 * math.cos(i * 0.55)
                    if i == onset:
                        shift += bias_sign * (12 + 2 * (case % 4))
                    missing = (i == onset + 2 and case % 4 == 2) or (i == 7 and case % 5 == 1)
                    p = _perception(
                        None if missing else feet, half_height=23 + 6 * math.sin(i + case),
                        center_shift=shift,
                    )
                    ts = tracker.update(t, replace(p, chandeliers=(lamp,)))
                    estimate = estimator.update(ts)
                    if vy > 0.0 and 0.0 < dist < 100.0:
                        eligible += 1
                        if estimate and estimate.trusted:
                            truth = _truth(y0, vy0, t + HORIZON, gravity)[0]
                            errors[case, onset, bias_sign, i] = abs(estimate.predict_y(HORIZON) - truth)
                    i += 1
                    t += 0.0165 + 0.0032 * math.sin(i * 0.71 + case)
    return eligible, errors


@pytest.mark.parametrize("gravity", [3400.0, 3500.0, 4400.0])
def test_noisy_lamp_approach_keeps_corroborated_fall(gravity):
    eligible, errors = _near_lamp_forecasts(gravity)
    p90 = _p90(list(errors.values()))
    print(
        f"{gravity:.0f} noisy approach trusted={len(errors)}/{eligible} "
        f"100ms forecast MAE/p90={mean(errors.values()):.2f}/{p90:.2f}"
    )
    assert len(errors) / eligible >= 0.18
    assert mean(errors.values()) < 5.0
    assert p90 < 13.0


@pytest.mark.parametrize("gravity,vy0", [(0.0, 0.0), (1400.0, 145.0)])
@pytest.mark.parametrize("bias_sign", [-1, 1])
def test_isolated_bias_cannot_promote_stalled_or_weak_motion(gravity, vy0, bias_sign):
    estimator = FlightEstimator(CFG)
    for i in range(20):
        t = i * 0.017
        shift = bias_sign * 17.0 if i in (3, 10) else 1.4 * math.sin(i * 2.0)
        feet = 345.0 + vy0 * t + 0.5 * gravity * t ** 2 + shift
        estimate = estimator.update(_state(t, feet))
        assert estimate is None or not estimate.trusted


def test_recovery_preserves_occlusion_and_discontinuity_guards():
    estimator = FlightEstimator(CFG)
    start_y, start_vy, gravity = 250.0, 350.0, 4400.0
    for i in range(10):
        t = i * 0.017
        feet, _ = _truth(start_y, start_vy, t, gravity)
        result = estimator.update(_state(t, feet + (16.0 if i == 2 else 0.0)))
        if i == 2:
            assert result is None or not result.trusted
    assert result and result.trusted and result.samples == 9
    assert result.fit_error_px < 1.0

    assert estimator.update(_state(0.169, 309.0, lamp=True)) is None

    assert estimator.update(_state(0.186, 470.0)) is None
    assert estimator.update(_state(0.200, None)) is None
    changed = estimator.update(_state(0.214, 470.0))
    assert changed and not changed.trusted and changed.samples == 1


def test_recovery_cannot_make_a_new_landing_estimate_close_to_floor():
    estimator = FlightEstimator(CFG)
    for i in range(10):
        t = i * 0.017
        feet, _ = _truth(412.0, 430.0, t, 4400.0)
        result = estimator.update(_state(t, feet + (16.0 if i == 2 else 0.0)))
    assert result and not result.trusted
    assert result.landing_margin_px(40.0, 700.0) is None


@pytest.mark.parametrize("gravity,apex", [(3400.0, 245.0), (3500.0, 262.5), (4400.0, 252.5)])
@pytest.mark.parametrize("noisy", [False, True], ids=["clean", "noisy"])
def test_forecast_accuracy_and_eligible_coverage(gravity, apex, noisy):
    eligible = 0
    estimator_errors, baseline_errors, paired_baseline, margin_errors = [], [], [], []
    challenged_eligible = challenged_trusted = 0
    for case, (y0, launch_vy) in enumerate((
        (450.0, -math.sqrt(2 * gravity * (450.0 - apex))),
        (400.0, -math.sqrt(2 * gravity * (400.0 - apex))),
        (330.0, -math.sqrt(2 * gravity * (330.0 - apex))),
        (250.0, -180.0), (250.0, 420.0), (232.0, 940.0),
    )):
        estimator, tracker = FlightEstimator(CFG), PerceptionTracker(CFG)
        landing = _floor_time(y0, launch_vy, gravity)
        t = 0.0
        i = 0
        while t + HORIZON < landing:
            feet, vy = _truth(y0, launch_vy, t, gravity)
            predicted_truth = _truth(y0, launch_vy, t + HORIZON, gravity)[0]
            scroll = 540.0 + 65.0 * case
            bank = 120.0 + 10.0 * case - scroll * t
            bad = (i + 2 * case) % 19
            challenged = noisy and (bad in (5, 6, 13, 15) or vy >= 900)
            if noisy and bad in (5, 6):
                p = _perception(None)
            elif noisy and bad == 13:
                p = _perception(309.0, lamp=True)
            elif noisy and bad == 15:
                p = _perception(feet + 82.0)
            elif noisy:
                p = _perception(
                    feet, half_height=23 + 8 * math.sin(i * 0.83 + case),
                    center_shift=2.7 * math.sin(i * 2.4 + case) + 0.8 * math.cos(i * 0.51),
                    lamp=bad in (7, 8),
                )
            else:
                p = _perception(feet)
            stamp = t + (0.0013 * math.sin(i * 2.7) if noisy else 0)
            tracked = tracker.update(stamp, p)
            result = estimator.update(tracked)

            # Score every anchor whose future remains within this flight,
            # including warmup, missing observations and false contours.
            eligible += 1
            challenged_eligible += challenged
            baseline_error = None
            if tracked.eff_feet_y is not None:
                baseline_y, _ = predict_ballistic_y(
                    tracked.eff_feet_y, tracked.vy_px_s, HORIZON, CFG.gravity_px_s2, CAP,
                )
                baseline_error = abs(baseline_y - predicted_truth)
                baseline_errors.append(baseline_error)
            if result and result.trusted:
                estimator_errors.append(abs(result.predict_y(HORIZON) - predicted_truth))
                challenged_trusted += challenged
                assert baseline_error is not None
                paired_baseline.append(baseline_error)
                margin = result.landing_margin_px(bank, scroll)
                assert margin is not None
                margin_errors.append(abs(margin - (scroll * (landing - t) - bank)))
            i += 1
            t += (0.0165 + 0.0052 * math.sin(i * 0.71 + case)) if noisy else 0.017

    n = len(estimator_errors)
    print(
        f"{gravity:.0f} {'noisy' if noisy else 'clean'} trusted={n}/{eligible} "
        f"tracker={len(baseline_errors)}/{eligible} stress={challenged_trusted}/{challenged_eligible} "
        f"forecast MAE/p90={mean(estimator_errors):.2f}/{_p90(estimator_errors):.2f} "
        f"tracker paired={mean(paired_baseline):.2f}/{_p90(paired_baseline):.2f} "
        f"tracker all={mean(baseline_errors):.2f}/{_p90(baseline_errors):.2f} "
        f"margin MAE/p90={mean(margin_errors):.2f}/{_p90(margin_errors):.2f}"
    )
    assert n / eligible >= (0.50 if noisy else 0.65)
    if noisy:
        assert challenged_trusted / challenged_eligible >= 0.35
    assert mean(estimator_errors) < mean(paired_baseline)
    assert _p90(estimator_errors) < 15.0
    assert _p90(margin_errors) < (30.0 if noisy else 6.0)
