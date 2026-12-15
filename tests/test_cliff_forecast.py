from dataclasses import FrozenInstanceError, replace

import pytest

from coinrush.bot.cliff_forecast import CliffForecast, CliffForecaster
from coinrush.bot import lamp_layout
from coinrush.bot.lamp_eval import _sample
from coinrush.bot.lamp_horizon import LampHorizon, LampHorizonTracker
from coinrush.bot.lamp_layout import LampFeature, LampObserver, LampSample
from coinrush.bot.policy import BotPolicy
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import (
    BBox, Chandelier, CliffSegment, Collectible, FramePerception, GameState, Obstacle, PlayerState,
)

VISION = VisionConfig()
REF = VISION.ref_player_x
LEFT, RIGHT = VISION.playfield_x1 + 4, VISION.playfield_x2 - 4


def frame(t, *, travel=0, edge=700, end=4600, lamps=(), other_gaps=(),
          coins=(), vx=660, player=None, obstacles=()):
    gaps = tuple(
        CliffSegment(x1, x2)
        for a, b in ((edge, end), *other_gaps)
        if (x2 := min(RIGHT, round(b - travel))) > (x1 := max(LEFT, round(a - travel)))
    )
    ground = not any(gap.x1 <= REF < gap.x2 for gap in gaps)
    visible = []
    for x in lamps:
        box = BBox(max(LEFT, round(x - travel - 73)), 244, min(RIGHT, round(x - travel + 73)), 320)
        if box.w >= 55:
            visible.append(Chandelier(box, box.cx, float(box.y2), box.cx - REF))
    collectibles = tuple(
        Collectible("gold_coin", BBox(x - 14, y - 14, x + 14, y + 14))
        for initial_x, y in coins
        if LEFT <= (x := round(initial_x - travel)) <= RIGHT
    )
    if player is None:
        player = PlayerState(True, BBox(421, 445, 469, 490), 490, False, False)
    p = FramePerception(GameState.PLAYING, 1.0, player, ground, gaps, None, obstacles,
                        tuple(visible), collectibles, 0.0)
    return TrackedState(t, p, vx, player.feet_y, 0, False, tuple(visible))


def replay(frames):
    horizon, forecaster = LampHorizonTracker(VISION), CliffForecaster()
    return [forecaster.update(ts, horizon.update(ts)) for ts in frames]


@pytest.mark.parametrize("speed,fallback", [(980, 660), (500, 490)])
def test_measures_speed_and_first_lamp_before_the_edge(speed, fallback):
    frames = [frame(i * .033, travel=i * .033 * speed, lamps=(780,), vx=fallback) for i in range(7)]
    outputs = replay(frames)
    assert outputs[0].speed_px_s == fallback
    assert not outputs[0].speed_trusted
    result = outputs[4]
    assert result.edge_px == pytest.approx(700 - 4 * .033 * speed - REF, abs=1)
    assert result.speed_px_s == pytest.approx(speed, abs=20)
    assert result.speed_samples >= 2
    assert result.speed_trusted
    assert result.first_px == 80
    assert len(result.visible) == 1
    assert result.visible[0] is frames[4].valid_chandeliers[0]
    assert result.bank_px is None
    assert result.upcoming_px == ()


def test_high_speed_six_lamps_with_live_spacing_even_when_horizon_misses():
    lamps = (780, 1237, 1697, 2159, 2619, 3080)
    coins = tuple((525 + 38.6 * i, 361 if i % 5 == 3 else 440) for i in range(84))
    frames = [
        frame(i / 30, travel=980 * i / 30, lamps=lamps if i % 7 else (), coins=coins, vx=680)
        for i in range(84)
    ]
    forecaster = CliffForecaster()
    results = [forecaster.update(ts, LampHorizon()) for ts in frames]
    assert all(result.bank_px is None for result in results if result)
    for ts, result in zip(frames, results):
        if result and result.visible:
            assert all(any(lamp is original for original in ts.valid_chandeliers)
                       for lamp in result.visible)
    assert max(result.observed_lamps for result in results if result) == 6
    rolling = [result for result in results if result and len(result.upcoming_px) == 2]
    assert rolling
    result = rolling[0]
    assert result.support == 0
    assert result.spacing_px[0] < 460 < result.spacing_px[1]
    assert result.speed_px_s == pytest.approx(980, abs=35)
    assert all(lo < px / result.speed_px_s < hi
               for px, (lo, hi) in zip(result.upcoming_px, result.upcoming_eta_s))
    assert result.upcoming_px[1] - result.upcoming_px[0] == pytest.approx(460, abs=15)


def test_matching_a_periodic_coin_grid_across_frames_requires_disambiguation():
    periodic = tuple((360 + 38.6 * i, 430) for i in range(80))
    fixed = [frame(i * .064, travel=i * .064 * 980, edge=-300, vx=630, coins=periodic) for i in range(6)]
    assert all(not result.speed_trusted and result.speed_px_s == 630 for result in replay(fixed))
    with_heights = tuple((x, 395 if i % 7 in (0, 2) else y) for i, (x, y) in enumerate(periodic))
    irregular = [
        frame(t, travel=t * 980, edge=-300, vx=630, coins=with_heights)
        for t in (0, .055, .121, .177, .238)
    ]
    ordinary = [replace(ts, perception=replace(ts.perception, cliffs=(), has_ground_under_player=True))
                for ts in irregular[:3]]
    prefixed = replay([*ordinary, *irregular[3:]])
    assert prefixed[:3] == [None, None, None]
    for result in (replay(irregular)[-1], prefixed[-1]):
        assert result.speed_trusted
        assert result.speed_px_s == pytest.approx(980, abs=22)


def test_ambiguous_coin_grid_cannot_renew_an_old_speed_after_the_edge_is_clipped():
    periodic = tuple((320 + 38.6 * i, 430) for i in range(90))
    times = [i * .064 for i in range(30)]
    travel = [500 * t if t <= .64 else 320 + (t - .64) * (500 + 38.6 / .064) for t in times]
    forecasts = replay(frame(t, travel=x, edge=690, coins=periodic, vx=800) for t, x in zip(times, travel))
    assert forecasts[8].speed_trusted
    assert forecasts[8].speed_px_s == pytest.approx(500, abs=20)
    assert all(not result.speed_trusted and result.speed_px_s == 800 for result in forecasts[-5:])


def test_render_steps_do_not_establish_a_second_trusted_pace():
    offsets = (0, 0, 0, -16, 0, 16, 0, 0, 16, 0, -16, 0)
    coins = tuple((400 + 38.6 * i, 355 if i % 7 in (0, 2) else 440) for i in range(100))
    frames = [
        frame(i / 30, travel=32 * i + offsets[i % len(offsets)], edge=830,
              lamps=(910, 1370, 1830) if i < 13 or i % 5 == 0 else (), coins=coins, vx=770)
        for i in range(50)
    ]
    forecasts = replay(frames)
    trusted = [forecast for forecast in forecasts if forecast and forecast.speed_trusted]
    assert len(trusted) >= 30
    assert all(forecast.speed_px_s == pytest.approx(960, abs=60) for forecast in trusted)
    assert all(forecast.speed_px_s == 770 for forecast in forecasts if forecast and not forecast.speed_trusted)


@pytest.mark.parametrize("support", [2, 9])
def test_historical_spacing_proposes_only_the_second_lamp(support):
    forecaster, horizon = CliffForecaster(), LampHorizonTracker(VISION)
    for i in range(7):
        ts = frame(i * .033, travel=i * .033 * 980, lamps=(780,))
        seen = horizon.update(ts)
        result = forecaster.update(ts, replace(seen, spacing_px=(421, 458), support=support))
    assert result.first_px == 80
    if support < 3:
        assert result.spacing_px is None and result.upcoming_px == () and result.support == 0
        return
    assert result.spacing_px == (421, 458)
    assert result.support == support
    assert len(result.upcoming_px) == 1
    assert result.upcoming_px[0] == pytest.approx(780 - .198 * 980 + 439.5 - REF, abs=2)
    assert result.observed_lamps == 1
    assert result.visible == ts.valid_chandeliers



@pytest.mark.parametrize("first_px", [80, 92])
@pytest.mark.parametrize("labels", [("multi", "multi", "multi"), ("multi", "multi", "single"),
                                    ("multi", "multi", "multi", "single")])
def test_early_geometry_requires_unanimous_multi_lamp_runs(labels, first_px):
    feature = LampFeature(first_px, 320, frozenset({(1, 2)}), frozenset({("gold_coin", 1, 2)}))
    samples = [LampSample(str(i), feature, label, 450 if label == "multi" else None,
                          421 + 15 * i if label == "multi" else None)
               for i, label in enumerate(labels)]
    if "single" not in labels:
        samples.append(replace(samples[0], next_px=424))
    horizon = LampHorizonTracker(VISION, tuple(samples))
    forecaster = CliffForecaster()
    outputs = []
    for i in range(14):
        ts = frame(i / 30, travel=980 * i / 30, edge=921 - first_px, lamps=(921,))
        current = horizon.update(ts)
        forecast = forecaster.update(ts, current)
        if forecast:
            outputs.append((current, forecast))
    early = [(current, forecast) for current, forecast in outputs if forecast.evidence_source == "early_geometry"]
    provisional = [forecast for _, forecast in outputs if forecast.provisional_first_px is not None]
    if "single" in labels:
        assert early == []
        assert provisional == []
    else:
        [waiting] = provisional
        assert waiting.provisional_first_px == first_px
        assert waiting.provisional_support == 3
        assert waiting.first_px is None
        assert not waiting.visible and not waiting.observed_lamps and not waiting.support
        assert not waiting.upcoming_px
        current, forecast = early[0]
        assert forecast.provisional_first_px is None
        assert forecast.provisional_support == 0
        assert current.spacing_px is None
        assert forecast.visible[0].dist_px >= 390
        assert forecast.first_px == first_px
        assert forecast.support == 3
        assert forecast.spacing_px == (421, 451)
        assert len(forecast.upcoming_px) == 1
        assert any(forecast.evidence_source == "template" for _, forecast in outputs)
        assert all(not forecast.upcoming_px for _, forecast in outputs if forecast.speed_samples < 2)


def test_occlusion_does_not_turn_prediction_into_a_visible_lamp():
    forecaster, horizon = CliffForecaster(), LampHorizonTracker(VISION)
    for i in range(5):
        ts = frame(i * .033, travel=i * .033 * 980, lamps=(780,))
        result = forecaster.update(ts, horizon.update(ts))
    assert result.visible
    occluded = frame(.165, travel=.165 * 980)
    result = forecaster.update(occluded, horizon.update(occluded))
    assert result.visible == ()
    assert result.observed_lamps == 1
    assert result.speed_trusted
    lost = replace(occluded, t=.198, perception=replace(occluded.perception, cliffs=()))
    assert forecaster.update(lost, horizon.update(lost)) is None


def test_only_clear_measured_bank_and_no_prediction_across_another_cliff():
    forecaster, horizon = CliffForecaster(), LampHorizonTracker(VISION)
    for i in range(9):
        ts = frame(i / 30, travel=18 * i, edge=510, end=810, lamps=(590,), vx=500)
        forecast = forecaster.update(ts, horizon.update(ts))
        if i < 3:
            assert forecast.bank_px is None
    assert forecast.bank_px == 810 - 18 * 8 - REF
    assert not forecast.open_cliff
    bank = 810 - 18 * 9
    obstacle = Obstacle("table", BBox(bank, 515, bank + 45, 562), bank - REF)
    for i in (9, 10):
        ts = frame(i / 30, travel=18 * i, edge=510, end=810, lamps=(590,),
                   other_gaps=((845, 3000),), obstacles=(obstacle,))
        forecast = forecaster.update(ts, horizon.update(ts))
        assert forecast.bank_px is None
        assert forecast.upcoming_px == ()


def test_adjacent_cliff_starts_a_new_lamp_count_and_drops_old_template():
    frames = [
        frame(i * .04, travel=i * 20, edge=510, end=725, lamps=(590, 915), other_gaps=((835, 3000),))
        for i in range(22)
    ]
    results = replay(frames)
    assert results[7].first_px == 80
    assert results[7].observed_lamps == 1
    assert results[15].observed_lamps == 0
    assert results[15].first_px is None
    assert results[15].spacing_px is None
    assert results[-1].observed_lamps == 1
    assert results[-1].first_px == 80


def test_confirmed_bank_survives_a_narrowing_visible_gap_near_landing():
    outputs = replay(frame(i / 30, travel=980 * i / 30, edge=-300, end=780) for i in range(11))
    assert outputs[8].bank_px == 74
    assert outputs[9].bank_px == 41
    assert outputs[10].bank_px == 8


@pytest.mark.parametrize("mixed_heights", [True, False])
def test_lamp_shape_cannot_validate_its_motion_against_a_conflicting_coin_pattern(mixed_heights):
    coins = tuple((360 + 38.6 * i, 399 if mixed_heights and i % 5 in (0, 2) else 442) for i in range(45))
    forecaster = CliffForecaster()
    for i in range(9):
        ts = frame(i / 30, travel=980 * i / 30, edge=-300, lamps=(800 + round((980 - 600) * i / 30),),
                   coins=coins)
        forecast = forecaster.update(ts, LampHorizon())
        if i >= 2:
            assert forecast.speed_px_s == ts.vx_px_s
            assert not forecast.speed_trusted
            assert forecast.visible == ()
            assert forecast.observed_lamps == 0


def test_a_single_unconfirmed_replacement_does_not_shift_the_confirmed_rhythm():
    coins = tuple((525 + 38.6 * i, 361 if i % 5 == 3 else 440) for i in range(84))
    frames = [frame(i / 30, travel=980 * i / 30, lamps=(780, 1240) if i <= 16 else (), coins=coins)
              for i in range(20)]
    as_observed = replay(frames)[-1]
    with_false_lamp = replay([*frames[:-1], frame(19 / 30, travel=980 * 19 / 30, lamps=(1260,), coins=coins)])[-1]
    assert as_observed.upcoming_px
    assert as_observed.observed_lamps == with_false_lamp.observed_lamps == 2
    assert with_false_lamp.visible == ()
    assert with_false_lamp.spacing_px == as_observed.spacing_px
    assert with_false_lamp.upcoming_px == pytest.approx(as_observed.upcoming_px, abs=2)


def test_custom_left_crop_does_not_report_a_clipped_edge_as_a_measurement():
    ts = frame(0, edge=-300)
    ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(404, RIGHT),)))
    result = CliffForecaster(playfield_x1=400).update(ts, LampHorizon())
    assert result.edge_px is None


def test_player_claw_contour_and_one_frame_box_do_not_become_lamps():
    forecaster = CliffForecaster()
    for i in range(7):
        player = PlayerState(True, BBox(420, 245, 470, 310), 310, False, True)
        ts = frame(i * .033, edge=-100, travel=18 * i, player=player)
        body = BBox(LEFT, 244, 515, 320)
        fake = Chandelier(body, body.cx, float(body.y2), body.cx - REF + 20)
        other = BBox(620 - 18 * i, 244, 766 - 18 * i, 320)
        one_frame = Chandelier(other, other.cx, 320.0, other.cx - REF)
        valid = (fake, one_frame) if i in (1, 5) else (fake,)
        ts = replace(ts, valid_chandeliers=valid)
        result = forecaster.update(ts, LampHorizon())
        assert result and result.visible == ()
    assert result.observed_lamps == 0


@pytest.mark.parametrize("reason", ["rush", "ending", "transition", "pause", "jump", "reverse", "duplicate", "reset"])
def test_boundaries_do_not_reuse_speed_lamps_or_stage(reason):
    forecaster, horizon = CliffForecaster(), LampHorizonTracker(VISION)
    for i in range(5):
        ts = frame(i * .033, travel=i * .033 * 980, lamps=(780,))
        result = forecaster.update(ts, horizon.update(ts))
    assert result.visible and result.speed_trusted
    stop = frame(.165, travel=.165 * 980, lamps=(780,))
    if reason in ("rush", "ending", "transition", "pause"):
        flag = {"rush": {"is_rush": True}, "ending": {"rush_ending": True},
                "transition": {"is_transition": True}, "pause": {"state": GameState.PAUSED}}[reason]
        stop = replace(stop, perception=replace(stop.perception, **flag))
    elif reason in ("jump", "reverse", "duplicate"):
        stop = replace(stop, t={"jump": .50, "reverse": .10, "duplicate": ts.t}[reason])
    else:
        forecaster.reset()
    interrupted = forecaster.update(stop, LampHorizon())
    if interrupted is not None:
        assert not interrupted.speed_trusted and interrupted.visible == ()
    t = (.5 if reason == "jump" else .165) + .033
    result = forecaster.update(frame(t, travel=200, lamps=(780,)), LampHorizon())
    assert result.observed_lamps == 0
    assert result.visible == ()
    assert result.speed_px_s == 660
    assert not result.speed_trusted


def test_short_duplicate_images_do_not_count_as_speed_samples():
    forecaster = CliffForecaster()
    first = frame(0, lamps=(780,))
    assert not forecaster.update(first, LampHorizon()).speed_trusted
    assert forecaster.update(replace(first, t=.004), LampHorizon()) is None
    assert forecaster.update(replace(first, t=.033), LampHorizon()) is None
    second = frame(.066, travel=64, lamps=(780,))
    assert not forecaster.update(second, LampHorizon()).speed_trusted
    result = forecaster.update(frame(.099, travel=97, lamps=(780,)), LampHorizon())
    assert result.speed_samples == 2
    assert result.speed_px_s == pytest.approx(980, abs=30)


def test_forecast_and_inputs_are_immutable_and_prefix_consistent():
    frames = [frame(i / 30, travel=980 * i / 30, lamps=(780, 1240, 1700)) for i in range(45)]
    original = tuple(frames)
    full = replay(frames)
    for n in (1, 4, 11, 33):
        assert replay(frames[:n]) == full[:n]
    assert tuple(frames) == original
    with pytest.raises(FrozenInstanceError):
        CliffForecast().support = 1


@pytest.mark.parametrize("bank_tail_px", [220, None])
def test_long_cliff_template_reaches_forecaster_only_after_open_terrain_corroborates(bank_tail_px):
    first, second = 1085, 1810
    cells = frozenset((x, y) for x in range(-9, 9) for y in (0, 4, 5, 6, 7, 8, 9))
    pattern = frozenset(("gold_coin", x, 8) for x in (-4, -2, 0, 2, 4))
    feature = LampFeature(385, 320, cells, pattern)
    prior = tuple(LampSample(str(i), feature, "multi", 720, second - first) for i in range(3))
    rival = LampSample("single", feature, "single", None, None, bank_tail_px)
    horizon = LampHorizonTracker(VISION, (*prior, rival))
    forecaster = CliffForecaster()
    coins = tuple((first + col * 19.35, 515) for _, col, _ in pattern)
    results = []
    for i in range(29):
        ts = frame(i / 30, travel=24 * i, edge=700, lamps=(first, second), coins=coins, vx=720)
        seen = horizon.update(ts)
        results.append((seen, forecaster.update(ts, seen)))
    assert all(seen.spacing_px is None for seen, _ in results[:18])
    assert not any(seen.early_spacing_px for seen, _ in results)
    predicted = [result for _, result in results if result and result.spacing_px]
    if bank_tail_px is None:
        assert predicted == []
    else:
        result = predicted[0]
        assert result.first_px == pytest.approx(385, abs=3)
        assert result.observed_lamps == 1
        assert result.spacing_px == (725, 725)
        assert result.support == 3 and result.evidence_source == "template"
        assert len(result.upcoming_px) == 1
        assert result.upcoming_px[0] + REF > RIGHT


@pytest.mark.parametrize("interruption", ["gap_missing", "floor_conflict"])
def test_open_cliff_recheck_cannot_skip_an_interrupted_observation(interruption):
    first = 1085
    cells = frozenset((x, y) for x in range(-9, 9) for y in (0, 4, 5, 6, 7, 8, 9))
    pattern = frozenset(("gold_coin", x, 8) for x in (-4, -2, 0, 2, 4))
    feature = LampFeature(385, 320, cells, pattern)
    samples = tuple(LampSample(str(i), feature, "multi", 720, 725) for i in range(3))
    library = (*samples, LampSample("single", feature, "single", None, None, 240))
    horizon = LampHorizonTracker(VISION, library)
    observer = LampObserver(VISION, library)
    coins = tuple((first + col * 19.35, 515) for _, col, _ in pattern)
    for i in range(34):
        ts = frame(i / 30, travel=24 * i, edge=700, lamps=() if i == 24 else (first,), coins=coins, vx=720)
        if i in (20, 23):
            if interruption == "gap_missing":
                ts = replace(ts, perception=replace(ts.perception, cliffs=()))
            else:
                ts = replace(ts, perception=replace(ts.perception, has_ground_under_player=True))
        result = horizon.update(ts)
        observer.observe(ts, "", False)
        expected = (725, 725) if i == 22 or 27 <= i <= 30 else None
        direct = observer.cliff_spacing()
        assert (direct[1] if direct else None) == expected
        assert result.spacing_px == expected

    [row] = observer.summary()["encounters"]
    assert row["prediction_ms"] == pytest.approx(733.33)



def _late_cliff_replay(monkeypatch, frame_s, *, spacing=725):
    first = 1085
    cells = frozenset((x, y) for x in range(-9, 9) for y in (0, 4, 5, 6, 7, 8, 9))
    pattern = frozenset(("gold_coin", x, 8) for x in (-4, -2, 0, 2, 4))
    feature = LampFeature(385, 320, cells, pattern)
    samples = tuple(LampSample(str(i), feature, "multi", 720, spacing) for i in range(3))
    library = (*samples, LampSample("single", feature, "single", None, None, 240))
    policy = BotPolicy(ref_player_x=REF)
    policy.enable_lamp_planning(VISION, library, active=True)
    results = []
    forecast = policy._cliff_forecaster.update

    def observe_forecast(ts, horizon):
        result = forecast(ts, horizon)
        results.append((horizon, result))
        return result

    monkeypatch.setattr(policy._cliff_forecaster, "update", observe_forecast)
    observer = LampObserver(VISION, library)
    coins = tuple((first + col * 19.35, 515) for _, col, _ in pattern)

    def replay(i, *, missing_lamp=False, later_lamp=None, interruption=None, delay=0.0):
        lamps = () if missing_lamp else (first,)
        if later_lamp is not None:
            lamps += (first + later_lamp,)
        ts = frame(i * frame_s + delay, travel=24 * i, edge=700,
                   lamps=lamps, coins=coins, vx=24 / frame_s)
        if interruption == "gap_missing":
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        elif interruption == "floor_conflict":
            ts = replace(ts, perception=replace(ts.perception, has_ground_under_player=True))
        policy.step(ts)
        observer.observe(ts, "", False)
        seen, forecasted = results[-1]
        return observer.cliff_spacing(), seen, forecasted

    return replay, observer


@pytest.mark.parametrize(("missing", "recover"), [((23,), 25), ((23, 24), 27), ((28,), None), ((28, 29), None)])
def test_template_spacing_never_bridges_a_wide_first_lamp_missed_by_policy(monkeypatch, missing, recover):
    replay, observer = _late_cliff_replay(monkeypatch, 1 / 30)
    for i in range(34):
        direct, horizon, forecast = replay(i, missing_lamp=i in missing,
                                          interruption="gap_missing" if i == 20 else None)
        if i == 22 or i == recover or (missing[0] == 28 and i == 27):
            assert direct[1] == horizon.spacing_px == forecast.spacing_px == (725, 725)
        if i in missing or (missing[-1] < i < (recover or 34)):
            assert direct is None and horizon.spacing_px is None
            assert forecast is None or forecast.spacing_px is None

    [row] = observer.summary()["encounters"]
    assert row["prediction_ms"] == pytest.approx(733.33)


@pytest.mark.parametrize(("interruption", "count", "frame_s"), [
    ("gap_missing", 4, 1 / 30),
    ("floor_conflict", 4, 1 / 30),
    ("floor_conflict", 2, .055),
    ("gap_missing", 2, .055),
    ("elapsed", 0, 1 / 30),
    ("frame_gap", 0, 1 / 30),
])
def test_long_cliff_visibility_loss_does_not_revive_an_old_match(monkeypatch, interruption, count, frame_s):
    replay, observer = _late_cliff_replay(monkeypatch, frame_s)
    for i in range(35):
        invalid = ("gap_missing" if i == 20 and frame_s < .05
                   else interruption if 23 <= i < 23 + count else None)
        delay = {"elapsed": .085, "frame_gap": .16}.get(interruption, 0.0) if i >= 23 else 0.0
        direct, horizon, forecast = replay(i, interruption=invalid, delay=delay)
        if i == 22:
            assert direct[1] == horizon.spacing_px == forecast.spacing_px == (725, 725)
        if i >= 23:
            assert direct is None and horizon.spacing_px is None
            assert forecast is None or forecast.spacing_px is None

    if interruption != "frame_gap":
        # Real later sightings still complete the original historical evidence.
        for i in range(35, 45):
            replay(i, later_lamp=725, delay=delay)

    history = observer.summary()["encounters"]
    [historical] = [row for row in history if row["prediction"] == "multi"]
    assert historical["prediction_ms"] <= round(22 * frame_s * 1000, 2)
    if interruption != "frame_gap":
        assert len(history) == 1
        assert historical["observed"] == "multi"
        assert _sample("synthetic", historical) is not None



def test_first_missing_sliver_needs_time_to_scroll_out_of_detector_range(monkeypatch):
    replay, _ = _late_cliff_replay(monkeypatch, 1 / 30)
    for i in range(32):
        direct, horizon, forecast = replay(i, missing_lamp=i == 31, delay=-.025 if i == 31 else 0.0)
        if i == 30:
            assert direct[1] == horizon.spacing_px == forecast.spacing_px == (725, 725)
        elif i == 31:
            assert direct is None and horizon.spacing_px is None
            assert forecast is None or forecast.spacing_px is None


def test_first_suspected_later_contour_blocks_policy_spacing_until_revalidated(monkeypatch):
    replay, observer = _late_cliff_replay(monkeypatch, 1 / 30)
    for i in range(29):
        direct, horizon, forecast = replay(i, later_lamp=220 if i == 23 else None)
        if i in (22, 28):
            assert direct[1] == horizon.spacing_px == forecast.spacing_px == (725, 725)
        if 23 <= i < 28:
            assert direct is None and horizon.spacing_px is None
            assert forecast is None or forecast.spacing_px is None

    [row] = observer.summary()["encounters"]
    assert row["prediction_ms"] == pytest.approx(666.67)


@pytest.mark.parametrize("right_edge_loss", [0, 20])
def test_missing_lamp_after_the_first_narrow_contour_revokes_spacing(right_edge_loss):
    cells = frozenset((x, y) for x in range(-9, 9) for y in (0, 4, 5, 6, 7, 8, 9))
    pattern = frozenset(("gold_coin", x, 8) for x in (-4, -2, 0, 2, 4))
    feature = LampFeature(385, 320, cells, pattern)
    coins = tuple((1085 + x * 19.35, 515) for _, x, _ in pattern)
    library = tuple(LampSample(str(i), feature, "multi", 720, 725) for i in range(3))
    library += (LampSample("single", feature, "single", None, None, 240),)
    horizon, observer = LampHorizonTracker(VISION, library), LampObserver(VISION, library)
    forecast = CliffForecaster()
    for i in range(32):
        travel = {30: 710, 31: 724}.get(i, 24 * i)
        ts = frame(travel / 720, travel=travel, edge=700, lamps=() if i == 31 else (1085,), vx=720, coins=coins)
        if i == 30 and right_edge_loss:
            [lamp] = ts.valid_chandeliers
            lamp = replace(lamp, bbox=replace(lamp.bbox, x2=lamp.bbox.x2 - right_edge_loss))
            ts = replace(ts, valid_chandeliers=(lamp,), perception=replace(ts.perception, chandeliers=(lamp,)))
        observer.observe(ts, "", False)
        seen = horizon.update(ts)
        result = forecast.update(ts, seen)
        if i == 29:
            assert observer.cliff_spacing()[1] == seen.spacing_px == (725, 725)
        if i == 31:
            assert observer.cliff_spacing() is None and seen.spacing_px is None
            assert result is None or result.spacing_px is None


@pytest.mark.parametrize(("frame_s", "missing_count", "contradiction"),
                         [(.018, 4, False), (1 / 30, 1, False), (1 / 30, 4, False),
                          (.055, 1, True), (.055, 2, True), (.055, 4, False)])
def test_layout_reopens_before_cutoff_only_from_a_readable_entry(frame_s, missing_count, contradiction):
    lead = 235
    feature = LampFeature(lead, 320, frozenset(), frozenset())
    library = tuple(LampSample(str(i), feature, "multi", 720, 725) for i in range(3))
    horizon, observer = LampHorizonTracker(VISION, library), LampObserver(VISION, library)
    forecast = CliffForecaster()
    hits = []
    for i in range(22):
        travel = 24 * i
        lamps = (810, 1025) if 0 < i <= missing_count else (1025,)
        ts = frame(i * frame_s, travel=travel, edge=790, lamps=lamps, vx=24 / frame_s)
        if 0 < i <= missing_count:
            p = replace(ts.perception, has_ground_under_player=False) if contradiction else replace(ts.perception, cliffs=())
            ts = replace(ts, perception=p)
        observer.observe(ts, "", False)
        seen = horizon.update(ts)
        result = forecast.update(ts, seen)
        direct = observer.cliff_spacing()
        assert (direct[1] if direct else None) == seen.spacing_px
        if direct:
            hits.append(i)
            assert result is not None and result.spacing_px == (725, 725)

    assert hits and hits[0] == 13
    [row] = observer.summary()["encounters"]
    assert row["feature"]["first_px"] == lead
    assert row["prediction_ms"] == row["cutoff_ms"]



def test_unfrozen_reentry_preserves_earlier_confirmed_history_without_reusing_it():
    observer = LampObserver(VISION)
    for i in range(9):
        ts = frame(i / 30, travel=24 * i, edge=790, lamps=(870,) if i < 5 else (), vx=720)
        if 5 <= i <= 7:
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        observer.observe(ts, "", False)
    [row] = observer.summary()["encounters"]
    assert row["cutoff_ms"] is None
    assert [lamp["offset_px"] for lamp in row["lamps"]] == [80]
    assert observer.cliff_spacing() is None



def _adjacent_cliff_library():
    feature = LampFeature(95, 320, frozenset(), frozenset())
    return tuple(LampSample(str(i), feature, "multi", 720, 725) for i in range(3))


@pytest.mark.parametrize("interior_fragment", [False, True])
def test_unfrozen_cliff_keeps_its_lamp_and_inputs_on_replacement(interior_fragment):
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(9):
        dx = 24 * i
        ts = frame(i / 30, travel=dx, edge=710, end=880, other_gaps=((975, 2250),),
                   lamps=(840, 1070), vx=720)
        if i >= 5:
            gaps = (CliffSegment(645, RIGHT),) if interior_fragment else tuple(
                gap for gap in ts.perception.cliffs if gap.x1 == 975 - dx
            )
            ts = replace(ts, perception=replace(ts.perception, cliffs=gaps))
        observer.observe(ts, "old_cliff_press" if i == 4 else "new_cliff_press", i in (4, 8))
    observer.interrupt("settlement")

    rows = observer.summary()["encounters"]
    assert len(rows) == (1 if interior_fragment else 2)
    first = rows[0]
    assert [lamp["offset_px"] for lamp in first["lamps"]] == [130]
    assert first["presses"][0] == {"ms": 133.33, "reason": "old_cliff_press"}
    if interior_fragment:
        assert first["end_reason"] == "settlement"
        assert first["feature"] is None
    else:
        assert first["end_reason"] == "separate_cliff"
        assert first["presses"] == [{"ms": 133.33, "reason": "old_cliff_press"}]
        assert rows[1]["presses"] == [{"ms": 0.0, "reason": "new_cliff_press"}]
        assert rows[1]["lamps"] == []


def test_new_cliff_after_frozen_layout_gets_its_own_record_and_forecast():
    library = _adjacent_cliff_library()
    observer, horizon = LampObserver(VISION, library), LampHorizonTracker(VISION, library)
    forecast = CliffForecaster()
    for i in range(28):
        ts = frame(i / 30, travel=24 * i, edge=700, end=880, other_gaps=((1100, 2250),),
                   lamps=(780, 1195), vx=720)
        reason = "first_press" if i == 3 else "grapple_hold" if 17 <= i <= 19 else ""
        observer.observe(ts, reason, i in (3, 19))
        seen = horizon.update(ts)
        result = forecast.update(ts, seen)
        if i == 19:
            assert list(observer._release_flight._hold_poses) == [(ts.t, 467.5)]
        if i == 21:
            assert observer.cliff_spacing() == (95, (725, 725), 3)
            assert result is not None
            assert (result.spacing_px, result.evidence_source) == ((725, 725), "template")

    earlier, later = observer.summary()["encounters"]
    assert earlier["prediction_ms"] == 100
    assert [lamp["offset_px"] for lamp in earlier["lamps"]] == [80]
    assert earlier["presses"] == [{"ms": 100, "reason": "first_press"}]
    assert later["prediction_ms"] == 66.67
    assert [lamp["offset_px"] for lamp in later["lamps"]] == [95]
    assert later["presses"] == [{"ms": 0, "reason": "grapple_hold"}]



def test_same_cliff_reappearing_too_near_to_freeze_still_records_its_lamp():
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(24):
        ts = frame(i / 30, travel=24 * i, edge=740, lamps=(1120,), vx=720)
        if 5 <= i <= 8:
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        observer.observe(ts, "same_cliff_press", i == 10)
        assert observer.cliff_spacing() is None
    observer.interrupt("settlement")

    [row] = observer.summary()["encounters"]
    assert row["cutoff_ms"] is None and row["observed"] == "unknown"
    assert [lamp["offset_px"] for lamp in row["lamps"]] == [380]
    assert row["presses"] == [{"ms": 333.33, "reason": "same_cliff_press"}]
    assert _sample("synthetic", row) is None



def test_new_nearby_cliff_gets_its_own_input_even_without_an_entry_forecast():
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(14):
        dx = 24 * i
        ts = frame(i / 30, travel=dx, edge=500, end=610, other_gaps=((750, 2250),),
                   lamps=(580, 845), vx=720)
        if 5 <= i < 8:
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        observer.observe(ts, "old_press" if i == 2 else "nearby_entry_press", i in (2, 8))
    observer.interrupt("settlement")

    earlier, later = observer.summary()["encounters"]
    assert earlier["presses"] == [{"ms": 66.67, "reason": "old_press"}]
    assert [lamp["offset_px"] for lamp in earlier["lamps"]] == [80]
    assert later["presses"] == [{"ms": 0, "reason": "nearby_entry_press"}]
    assert later["refusal"] == "entry_truncated"
    assert later["prediction_ms"] is None
    assert [lamp["offset_px"] for lamp in later["lamps"]] == [95]


@pytest.mark.parametrize("bank_frames", [(4, 5), (5,)])
def test_conflicting_floor_cannot_supply_a_bank_for_cliff_handoff(bank_frames):
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(11):
        dx = 24 * i
        ts = frame(i / 30, travel=dx, edge=700, lamps=(780, 1200), vx=720)
        if i in bank_frames:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(700 - dx, 880 - dx),),
                                                has_ground_under_player=False))
        elif i in (6, 7):
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        elif i == 8:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(780, RIGHT),),
                                                has_ground_under_player=True))
        observer.observe(ts, "observed_press", i == 8)
    observer.interrupt("settlement")

    [row] = observer.summary()["encounters"]
    assert row["end_reason"] == "settlement"
    assert [lamp["offset_px"] for lamp in row["lamps"]] == [80]
    assert row["presses"] == [{"ms": 266.67, "reason": "observed_press"}]


@pytest.mark.parametrize("bank_change", ["contradiction", "outlier", "expired"])
def test_handoff_cannot_use_overwritten_or_expired_verified_bank(bank_change):
    observer = LampObserver(VISION, _adjacent_cliff_library())
    replacement = 13 if bank_change == "expired" else 10
    for i in range(replacement + 1):
        dx = i * 24
        ts = frame(i / 30, travel=dx, edge=700, end=880, lamps=(780,), vx=720)
        if (bank_change == "contradiction" and i in (6, 7)) or (bank_change == "outlier" and i == 6):
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(700 - dx, 790 - dx),),
                                                has_ground_under_player=bank_change == "outlier"))
        elif i == replacement:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(680, RIGHT),),
                                                has_ground_under_player=True))
        elif i > 5:
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        observer.observe(ts, "observed_press", i == replacement)
    observer.interrupt("settlement")

    [row] = observer.summary()["encounters"]
    assert row["end_reason"] == "settlement"
    assert row["prediction_ms"] == 100
    assert [lamp["offset_px"] for lamp in row["lamps"]] == [80]
    assert row["presses"] == [{"ms": round(replacement / 30 * 1000, 2), "reason": "observed_press"}]



def test_two_compatible_short_bank_frames_cannot_split_an_open_cliff():
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(12):
        dx = i * 24
        ts = frame(i / 30, travel=dx, edge=700, lamps=(780, 1200), vx=720)
        if i in (4, 5):
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(700 - dx, 880 - dx),)))
        elif 6 <= i <= 8:
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        elif i == 9:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(780, RIGHT),),
                                                has_ground_under_player=True))
        observer.observe(ts, "observed_press", i == 9)
    observer.interrupt("settlement")

    [row] = observer.summary()["encounters"]
    assert row["end_reason"] == "settlement"
    assert row["prediction_ms"] == 100
    assert row["presses"] == [{"ms": 300, "reason": "observed_press"}]


def test_verified_bank_can_handoff_to_a_new_cliff_first_seen_underfoot():
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(20):
        dx = 40 * i
        ts = frame(dx / 800, travel=dx, edge=710, end=880, other_gaps=((960, 2250),),
                   lamps=(800, 1060), vx=800)
        if i in (11, 12):
            ts = replace(ts, perception=replace(ts.perception,
                                                cliffs=tuple(g for g in ts.perception.cliffs if g.x1 != 960 - dx)))
        observer.observe(ts, "old_press" if i == 3 else "underfoot_press", i in (3, 13))
        if i >= 13:
            assert observer.cliff_spacing() is None
    observer.interrupt("settlement")

    earlier, later = observer.summary()["encounters"]
    assert earlier["presses"] == [{"ms": 150, "reason": "old_press"}]
    assert later["presses"] == [{"ms": 0, "reason": "underfoot_press"}]
    assert later["refusal"] == "entry_truncated"
    assert later["feature"] is None
    assert _sample("synthetic", later) is None



@pytest.mark.parametrize("sustained_entry", [True, False])
def test_expired_bank_needs_a_sustained_new_entry_for_history_only(sustained_entry):
    library = _adjacent_cliff_library()
    observer, horizon = LampObserver(VISION, library), LampHorizonTracker(VISION, library)
    forecast = CliffForecaster()
    for i in range(28):
        dx = 24 * i
        ts = frame(i / 30, travel=dx, edge=710, end=880, other_gaps=((1070, 2250),),
                   lamps=(790, 1165), vx=720)
        if i >= 5:
            gaps = tuple(g for g in ts.perception.cliffs if g.x1 == 1070 - dx)
            if not sustained_entry and i != 22:
                gaps = ()
            ts = replace(ts, perception=replace(ts.perception, cliffs=gaps))
        observer.observe(ts, "old_press" if i == 4 else "later_press", i in (4, 22))
        seen = horizon.update(ts)
        result = forecast.update(ts, seen)
        if i >= 19:
            assert observer.cliff_spacing() is None
            assert seen.spacing_px is None and seen.early_spacing_px is None
            assert result is None or result.spacing_px is None

    observer.interrupt("settlement")
    rows = observer.summary()["encounters"]
    if sustained_entry:
        earlier, later = rows
        assert earlier["presses"] == [{"ms": 133.33, "reason": "old_press"}]
        assert later["presses"] == [{"ms": 0.0, "reason": "later_press"}]
        assert later["feature"] is None and _sample("synthetic", later) is None
    else:
        [original] = rows
        assert original["presses"] == [
            {"ms": 133.33, "reason": "old_press"}, {"ms": 733.33, "reason": "later_press"},
        ]



@pytest.mark.parametrize("close", ["summary", "interrupt", "crossed"])
@pytest.mark.parametrize("overflow", [False, True])
def test_archive_only_handoff_keeps_input_without_a_detected_lamp(monkeypatch, close, overflow):
    if overflow:
        monkeypatch.setattr(lamp_layout, "_MAX_PRESSES", 0)
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(46 if close == "crossed" else 28):
        dx = 24 * i
        ts = frame(i / 30, travel=dx, edge=710, end=880, other_gaps=((1070, 1500),), lamps=(790,),
                   vx=720)
        if i >= 5:
            ts = replace(ts, perception=replace(ts.perception, cliffs=tuple(
                gap for gap in ts.perception.cliffs if gap.x1 == max(LEFT, 1070 - dx)
            )))
        if close == "crossed" and i == 45:
            ts = replace(ts, floor_contact=True)
        observer.observe(ts, "later_press", i == 22)

    [_, pending] = observer.summary()["encounters"]
    if close == "interrupt":
        observer.interrupt("settlement")
    if close == "crossed":
        assert pending["outcome"] == "crossed"

    [_, later] = observer.summary()["encounters"]
    assert later["presses"] == ([] if overflow else [{"ms": 0.0, "reason": "later_press"}])
    assert later["omitted_presses"] == int(overflow)
    assert later["observed"] == later["prediction"] == "unknown"
    assert later["lamps"] == [] and later["feature"] is None
    assert later["prediction_ms"] is None and _sample("synthetic", later) is None
    if close == "interrupt":
        assert later["end_reason"] == "settlement"


def test_verified_handoff_keeps_input_without_a_detected_lamp():
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(17):
        dx = i * 40
        ts = frame(dx / 800, travel=dx, edge=710, end=880, other_gaps=((960, 2250),), lamps=(800,), vx=800)
        if i in (11, 12):
            ts = replace(ts, perception=replace(ts.perception, cliffs=tuple(
                g for g in ts.perception.cliffs if g.x1 != 960 - dx
            )))
        observer.observe(ts, "underfoot_press", i == 13)

    [_, later] = observer.summary()["encounters"]
    assert later["presses"] == [{"ms": 0, "reason": "underfoot_press"}]
    assert later["lamps"] == [] and later["feature"] is None
    assert _sample("synthetic", later) is None


def test_ordinary_lampless_cliff_is_not_reported_just_for_an_input():
    observer = LampObserver(VISION, _adjacent_cliff_library())
    observer.observe(frame(0), "ordinary_press", True)
    observer.interrupt("settlement")
    assert observer.summary()["encounters"] == []


@pytest.mark.parametrize("gap_at_crossing", ["open", "behind", "missing", "short_disagreement"])
def test_bank_handoff_requires_uncontradicted_old_bank_at_crossing(gap_at_crossing):
    observer = LampObserver(VISION, _adjacent_cliff_library())
    horizon = LampHorizonTracker(VISION, _adjacent_cliff_library())
    forecast = CliffForecaster()
    contradicts = gap_at_crossing in ("open", "short_disagreement")
    for i in range(24):
        dx = 24 * i
        ts = frame(i / 30, travel=dx, edge=700, end=880 if i < 19 else 2400, lamps=(780,), vx=720)
        if i == 19:
            gaps, ground = {
                "open": ((CliffSegment(LEFT, RIGHT),), False),
                "behind": ((CliffSegment(LEFT, 880 - dx),), True),
                "missing": ((), True),
                "short_disagreement": ((CliffSegment(LEFT, 880 - dx),), False),
            }[gap_at_crossing]
            ts = replace(ts, perception=replace(ts.perception, cliffs=gaps, has_ground_under_player=ground))
        elif 20 <= i <= 22:
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        elif i == 23:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(680, RIGHT),),
                                                has_ground_under_player=True))
        observer.observe(ts, "old_press" if i == 4 else "later_press", i in (4, 23))
        seen = horizon.update(ts)
        result = forecast.update(ts, seen)
        if i == 23 and contradicts:
            assert seen.early_spacing_px is None and seen.spacing_px is None
            assert result is None or result.spacing_px is None
    observer.interrupt("settlement")

    rows = observer.summary()["encounters"]
    if contradicts:
        [original] = rows
        assert original["end_reason"] == "settlement"
        assert original["presses"] == [{"ms": 133.33, "reason": "old_press"}, {"ms": 766.67, "reason": "later_press"}]
        assert original["prediction_ms"] == 100
    else:
        earlier, later = rows
        assert earlier["end_reason"] == "separate_cliff"
        assert later["presses"] == [{"ms": 0, "reason": "later_press"}]
        assert later["lamps"] == [] and later["feature"] is None
    assert [lamp["offset_px"] for lamp in rows[0]["lamps"]] == [80]
    assert all(_sample("synthetic", row) is None for row in rows)



@pytest.mark.parametrize("entry_motion", [(0, 0, 0), (0, 0, 12), (0, 12, 12), (0, 12, 24)])
def test_fast_bank_confirmation_requires_both_unclipped_edges_to_move_together(entry_motion):
    observer = LampObserver(VISION, _adjacent_cliff_library())
    for i in range(12):
        dx = i * 24
        ts = frame(i / 30, travel=dx, edge=710, lamps=(790,), vx=720)
        if 5 <= i <= 7:
            step = i - 5
            ts = replace(ts, perception=replace(ts.perception,
                                                cliffs=(CliffSegment(590 - entry_motion[step], 755 - 12 * step),)))
        elif 8 <= i <= 10:
            ts = replace(ts, perception=replace(ts.perception, cliffs=()))
        elif i == 11:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(760, RIGHT),)))
        observer.observe(ts, "later_press", i == 11)
    observer.interrupt("settlement")

    rows = observer.summary()["encounters"]
    if entry_motion == (0, 12, 24):
        earlier, later = rows
        assert earlier["end_reason"] == "separate_cliff"
        assert later["presses"] == [{"ms": 0, "reason": "later_press"}]
    else:
        [original] = rows
        assert original["end_reason"] == "settlement"
        assert original["presses"] == [{"ms": 366.67, "reason": "later_press"}]
    assert len(rows[0]["lamps"]) == 1



@pytest.mark.parametrize(("edge", "move"), [(360, 12), (700, 0)])
def test_clipped_or_stationary_entrance_uses_timed_bank_confirmation(edge, move):
    timeline = lamp_layout._CliffTimeline(VISION)
    for i in range(7):
        ts = frame(i / 60, travel=i * move, edge=edge, end=820, vx=move * 60)
        view = timeline.update(ts, move if i else 0, 1 / 60 if i else 0)
        assert view is not None
        bank = timeline.verified_bank(view.start, view.edge)
        if i < 6:
            assert bank is None
        else:
            assert bank == ts.perception.cliffs[0].x2



@pytest.mark.parametrize(("contradiction", "preview"), [(37, False), (38, False), (39, True), (None, False)])
def test_bank_snapshot_rechecks_its_old_cliff_after_timeline_changes(contradiction, preview):
    library = _adjacent_cliff_library()
    observer, horizon = LampObserver(VISION, library), LampHorizonTracker(VISION, library)
    forecast = CliffForecaster()
    for i in range(46):
        ts = frame(i / 60, travel=12 * i, edge=700, end=880, lamps=(780,), vx=720)
        if i == contradiction:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(LEFT, RIGHT),),
                                                has_ground_under_player=False))
        elif preview and i == 38:
            # The timeline can open another registration while the recorder
            # still holds the history of the old cliff.
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(460, RIGHT),),
                                                has_ground_under_player=True))
        elif 37 <= i <= 44:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(), has_ground_under_player=False))
        elif i == 45:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(680, RIGHT),),
                                                has_ground_under_player=True))
        observer.observe(ts, "old_press" if i == 5 else "later_press", i in (5, 45))
        seen = horizon.update(ts)
        result = forecast.update(ts, seen)
        if contradiction is not None and i == 45:
            assert observer.cliff_spacing() is None
            assert seen.early_spacing_px is None and seen.spacing_px is None
            assert result is None or result.spacing_px is None
    observer.interrupt("settlement")
    rows = observer.summary()["encounters"]
    assert [lamp["offset_px"] for lamp in rows[0]["lamps"]] == [80]
    if contradiction is None:
        earlier, later = rows
        assert earlier["end_reason"] == "separate_cliff"
        assert earlier["presses"] == [{"ms": 83.33, "reason": "old_press"}]
        assert later["presses"] == [{"ms": 0, "reason": "later_press"}]
    else:
        [original] = rows
        assert original["end_reason"] == "settlement"
        assert original["presses"] == [{"ms": 83.33, "reason": "old_press"}, {"ms": 750, "reason": "later_press"}]
    assert all(_sample("synthetic", row) is None for row in rows)



def test_distinct_left_clipped_gap_cannot_contradict_a_bank_already_offscreen():
    timeline = lamp_layout._CliffTimeline(VISION)
    for i in range(45):
        dx = i * 12
        ts = frame(i / 60, travel=dx, edge=700, end=880, lamps=(780,), vx=720)
        if i >= 37:
            ts = replace(ts, perception=replace(ts.perception, cliffs=(), has_ground_under_player=False))
        timeline.update(ts, 12 if i else 0, 1 / 60 if i else 0)
    ts = frame(.75, travel=540, edge=700, end=880, lamps=(780,), vx=720)
    ts = replace(ts, perception=replace(ts.perception, cliffs=(CliffSegment(LEFT, RIGHT),),
                                        has_ground_under_player=False))

    new_view = timeline.update(ts, 12, 1 / 60)
    assert new_view is not None and new_view.start == ts.t
    assert timeline.verified_bank(0.0, 700 - 540) == 880 - 540



@pytest.mark.parametrize(("step", "edge", "near_edge", "hole_frame", "handoff", "hole_end"), [
    (24, 720, 1040, 13, 15, 396),
    (24, 720, 1040, 13, 15, 408),
    (12, 708, 1028, 25, 29, 396),
])
def test_left_clipped_hole_before_old_cliff_preserves_bank_for_handoff(
    step, edge, near_edge, hole_frame, handoff, hole_end,
):
    library = _adjacent_cliff_library()
    observer, horizon = LampObserver(VISION, library), LampHorizonTracker(VISION, library)
    forecast = CliffForecaster()
    for i in range(handoff + 7):
        dx = step * i
        ts = frame(dx / 720, travel=dx, edge=edge, end=edge + 84, other_gaps=((near_edge, 2250),),
                   lamps=(edge + 80, near_edge + 95), vx=720)
        if i == hole_frame:
            ts = replace(ts, perception=replace(ts.perception,
                                                cliffs=(CliffSegment(LEFT, hole_end), *ts.perception.cliffs)))
        elif step == 12 and hole_frame < i < handoff:
            ts = replace(ts, perception=replace(ts.perception,
                                                cliffs=tuple(g for g in ts.perception.cliffs if g.x1 == near_edge - dx)))
        observer.observe(ts, "old_press" if i == 4 else "new_press", i in (4, handoff))
        seen = horizon.update(ts)
        result = forecast.update(ts, seen)

    earlier, later = observer.summary()["encounters"]
    assert earlier["presses"] == [{"ms": round(4 * step / 720 * 1000, 2), "reason": "old_press"}]
    assert later["presses"] == [{"ms": 0.0, "reason": "new_press"}]
    assert later["feature"]["first_px"] == 95
    assert result is not None and result.spacing_px == (725, 725)
