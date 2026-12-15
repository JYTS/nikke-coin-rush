from dataclasses import FrozenInstanceError, replace

import pytest

from coinrush.bot.cliff_forecast import CliffForecast, CliffForecaster
from coinrush.bot.lamp_horizon import LampHorizon, LampHorizonTracker
from coinrush.bot.lamp_layout import LampFeature, LampObserver, LampSample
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
        expected = (725, 725) if i == 22 or 27 <= i <= 31 else None
        direct = observer.cliff_spacing()
        assert (direct[1] if direct else None) == expected
        assert result.spacing_px == expected

    [row] = observer.summary()["encounters"]
    assert row["prediction_ms"] == pytest.approx(733.33)
