import json
from dataclasses import replace

import pytest

from coinrush.bot import lamp_eval, lamp_layout
from coinrush.bot.config import BotConfig
from coinrush.bot.lamp_flight import read_release_flight, release_flight_metrics
from coinrush.bot.lamp_layout import LampFeature, LampObserver, LampSample, load_library, recommend
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import (
    BBox, Chandelier, CliffSegment, Collectible, FramePerception, GameState, Obstacle, PlayerState,
)


def frame(t, edge=600, bank=1460, lamps=(), *, feet=470, vy=0, grounded=False, coins=()):
    ground = not (edge <= 445 < bank)
    player = PlayerState(True, BBox(421, feet - 45, 469, feet), feet, grounded, False)
    gaps = (CliffSegment(max(372, edge), min(908, bank)),) if edge < 908 and bank > 372 else ()
    chandeliers = tuple(
        Chandelier(BBox(max(372, x - 73), 220, min(908, x + 73), 310), x, 310, x - 445)
        for x in lamps
    )
    p = FramePerception(GameState.PLAYING, 1.0, player, ground, gaps, None, (),
                        chandeliers, coins, 0.0)
    return TrackedState(t, p, 800.0, feet, vy, grounded, chandeliers, floor_contact=grounded)


def send(observer, *frames):
    for ts in frames:
        observer.observe(ts, "synthetic", False)


def flight_frame(t, center, *, ground=False, landed=False, lamps=(), vy=0):
    ts = frame(t, edge=550 if ground else 410, lamps=lamps, feet=int(center) + 25,
               grounded=landed, vy=vy)
    box = BBox(420, int(center) - 25, 470, int(center) + 25)
    player = replace(ts.perception.player, bbox=box if center else None, detected=bool(center))
    return replace(ts, perception=replace(ts.perception, player=player))


def release_flight(observer, t, *, older=430, recent=415, center=400, lamps=(), ground=False, sent=True):
    observer.observe(flight_frame(t - .113, older), "grapple_chandelier", True)
    observer.observe(flight_frame(t - .028, recent), "grapple_hold", False)
    observer.observe(flight_frame(t, center, lamps=lamps, ground=ground), "grapple_release", False,
                     space_released=sent)


def test_release_height_is_frozen_and_scores_only_trusted_centers_in_the_window():
    observer = LampObserver(VisionConfig())
    release_flight(observer, .2, lamps=(475, 690, 891))
    [pending] = observer.summary()["release_flight"]["events"]
    assert (pending["status"], pending["release_ms"], pending["y0_px"], pending["vx_px_s"]) == (
        "pending", 113, 400, 800,
    )
    assert pending["next_visible_lamp_px"] == 245
    assert pending["fixed_y_at_200ms_px"] == 364
    assert pending["height_y_at_200ms_px"] == pytest.approx(255.06)
    for dt, center in ((.045, 550), (.050, 350), (.10, 310), (.145, 0), (.17, 268),
                       (.235, 244), (.310, 235), (.33, 420)):
        send(observer, flight_frame(.2 + dt, center))
    [event] = observer.summary()["release_flight"]["events"]
    assert event["status"] == "scored"
    assert (event["reason"], event["samples"]) == ("window_complete", 5)
    assert event["fixed_mae_px"] == pytest.approx(97.3225)
    assert event["height_mae_px"] < 1
    assert event["next_visible_lamp_px"] == pending["next_visible_lamp_px"]
    assert event["height_y_at_200ms_px"] == pending["height_y_at_200ms_px"]


@pytest.mark.parametrize(("older", "recent", "center", "expected"), [
    (403, 411, 415, "no_recent_rise"),
    (400, 433, 400, "no_recent_rise"),
    (0, 411, 400, "hold_pose_untrusted"),
    (430, 415, 0, "release_pose_untrusted"),
])
def test_release_requires_recent_upward_motion_before_the_current_frame(older, recent, center, expected):
    observer = LampObserver(VisionConfig())
    release_flight(observer, .2, older=older, recent=recent, center=center)
    send(observer, flight_frame(.26, 354), flight_frame(.30, 310), flight_frame(.36, 275))
    [event] = observer.summary()["release_flight"]["events"]
    assert (event["status"], event["reason"], event["samples"]) == ("refused", expected, 0)
    assert event["height_y_at_200ms_px"] is None
    assert event["height_mae_px"] is None


def test_release_needs_real_input_and_a_cliff_and_cannot_use_hold_across_a_boundary():
    observer = LampObserver(VisionConfig())
    release_flight(observer, .2, ground=True)
    release_flight(observer, .4, sent=False)
    assert observer.summary()["release_flight"]["events"] == []
    observer.observe(flight_frame(.45, 410), "grapple_hold", False)
    observer.interrupt("focus_lost")
    observer.observe(flight_frame(.55, 390), "grapple_release", False, space_released=True)
    [event] = observer.summary()["release_flight"]["events"]
    assert event["reason"] == "hold_unobserved"


@pytest.mark.parametrize("stop", [
    "next_action", "landed", "detection_timeout", "frame_gap", "missing_frame", "paused",
    "focus_lost", "rush", "transition", "game_over_pending", "tail_end",
])
def test_release_interruptions_keep_partial_counts_without_assigning_error(stop):
    observer = LampObserver(VisionConfig())
    release_flight(observer, .2)
    send(observer, flight_frame(.26, 352), flight_frame(.31, 307))
    if stop == "next_action":
        observer.observe(flight_frame(.35, 279), "grapple_chandelier", True)
    elif stop == "landed":
        send(observer, flight_frame(.35, 534, ground=True, landed=True))
    elif stop == "detection_timeout":
        send(observer, flight_frame(.35, 0), flight_frame(.40, 256))
    elif stop == "frame_gap":
        send(observer, flight_frame(.47, 240))
    elif stop in ("rush", "transition", "game_over_pending"):
        ts = flight_frame(.35, 279)
        p = replace(ts.perception, is_rush=stop == "rush", is_transition=stop == "transition",
                    state=GameState.GAME_OVER_PENDING if stop == "game_over_pending" else GameState.PLAYING)
        send(observer, replace(ts, perception=p))
    else:
        observer.interrupt(stop)
    send(observer, flight_frame(.48, 245), flight_frame(.51, 241))
    assert observer.summary()["encounters"] == []
    flight = observer.summary()["release_flight"]
    [event] = flight["events"]
    assert (event["status"], event["reason"], event["samples"]) == ("insufficient_samples", stop, 2)
    assert event["fixed_mae_px"] is event["height_mae_px"] is None
    assert release_flight_metrics([flight])["scored_events"] == 0


def test_release_metrics_pair_models_and_weight_events_equally():
    observer = LampObserver(VisionConfig())
    release_flight(observer, .2)
    for offset, y in ((.06, 351), (.12, 295), (.18, 263)):
        send(observer, flight_frame(.2 + offset, y))
    observer.interrupt("focus_lost")
    release_flight(observer, 1)
    for offset, y in ((.05, 372), (.09, 359), (.13, 354), (.17, 357), (.21, 367), (.25, 386)):
        send(observer, flight_frame(1 + offset, y))
    observer.interrupt("tail_end")
    raw = observer.summary()["release_flight"]
    first, second = raw["events"]
    raw["events"].extend([{**first, "samples": True}, {**second, "fixed_mae_px": float("nan")}])
    parsed = read_release_flight(raw)
    metrics = release_flight_metrics([None, parsed])
    assert metrics["available_records"] == metrics["missing_records"] == 1
    assert metrics["invalid_entries"] == metrics["scored_events"] == 2
    assert metrics["scored_samples"] == 9
    assert metrics["fixed_mae_px"] == round((first["fixed_mae_px"] + second["fixed_mae_px"]) / 2, 4)
    assert metrics["height_mae_px"] == round((first["height_mae_px"] + second["height_mae_px"]) / 2, 4)
    assert metrics["wins"] == {"fixed": 1, "height": 1, "tie": 0}
    assert metrics["stop_reasons"] == {"focus_lost": 1, "tail_end": 1}


def test_release_eval_replays_confirmed_edges_with_legacy_digital_layout(tmp_path, monkeypatch, capsys):
    from coinrush.cli import main

    run = tmp_path / "runs" / "run-20261215-000000"
    run.mkdir(parents=True)
    meta = run / "meta.json"
    meta.write_text(json.dumps({"run_stats": {"lamp_evidence": {
        "schema_version": 1, "encounters": [], "omitted_encounters": 2,
    }}}), encoding="utf-8")
    trace = run / "bot_trace.csv"
    actions = [
        (0, 450, 0, "idle"), (.03, 430, 1, "grapple_chandelier"), (.10, 415, 1, "grapple_hold"),
        (.13, 400, 0, "grapple_release"), (.19, 342, 0, "air"), (.24, 302, 0, "air"),
        (.30, 268, 0, "air"), (.34, 255, 0, "grapple_release"), (.375, 245, 1, "grapple_chandelier"),
    ]
    trace.write_text("idx,t,space_down,reason\n" + "".join(
        f"{i},{t},{down},{reason}\n" for i, (t, _, down, reason) in enumerate(actions)
    ), encoding="utf-8")
    frames = [flight_frame(t, center, lamps=(650,)) for t, center, _, _ in actions]
    monkeypatch.setattr(lamp_eval, "_read_bgr_image", lambda path: frames[int(path.stem)].perception)
    monkeypatch.setattr(lamp_eval, "VisionDetector", lambda _vision: type("Detector", (), {"analyze": staticmethod(lambda frame: frame)})())
    monkeypatch.setattr(lamp_eval.PerceptionTracker, "update",
                        lambda _self, t, p: next(frame for frame in frames if frame.t == t))

    report, library = lamp_eval.evaluate_lamps(tmp_path, VisionConfig(), BotConfig())
    [row] = report["runs"]
    assert (row["source"], row["release_flight_source"]) == ("digital", "tail")
    assert (row["encounters"], row["omitted_encounters"], library) == ([], 2, ())
    assert row["release_flight_frames_used"] == len(actions)
    [event] = row["release_flight"]["events"]
    assert (event["status"], event["reason"], event["samples"]) == ("scored", "next_action", 4)
    assert report["release_flight"]["wins"] == {"fixed": 0, "height": 1, "tie": 0}
    args = ["lamp-eval", "--recordings-dir", str(tmp_path)]
    assert main(args) == 0
    assert "按高度胜 1" in capsys.readouterr().out
    assert main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["release_flight"] == report["release_flight"]
    assert set(run.iterdir()) == {trace, meta}


def sample(run, observed="multi", feature=None, delay=300):
    feature = feature or LampFeature(80, 310, frozenset(), frozenset())
    return LampSample(run, feature, observed, delay if observed == "multi" else None,
                      416 if observed == "multi" else None)


def test_prediction_freezes_before_second_lamp_and_is_independent_of_summary_calls():
    observer = LampObserver(VisionConfig(), tuple(sample(str(i), delay=290 + 10 * i) for i in range(3)))
    send(observer, frame(0, edge=720, lamps=(800,)), frame(.05, edge=680, lamps=(760,)),
         frame(.10, edge=640, lamps=(720,)))
    snapshot = observer.summary()
    initial = snapshot["encounters"][0]
    assert (initial["prediction"], initial["support"], initial["expected_next_ms"]) == ("multi", 3, 300)
    assert initial["observed"] == "unknown"
    assert initial["actual_next_ms"] is None
    initial["lamps"].clear()
    assert observer.summary()["encounters"][0]["lamps"]
    for i in range(3, 12):
        edge = 720 - 40 * i
        first = (edge + 80,) if edge + 80 >= 390 else ()
        second = (edge + 496,) if edge + 496 < 925 else ()
        send(observer, frame(i * .05, edge=edge, lamps=(*first, *second),
                             feet=390 if i > 8 else 470, vy=-680 if i > 8 else 675))
    observer.interrupt("tail_end")
    [final] = observer.summary()["encounters"]
    assert final["prediction"] == "multi"
    assert final["expected_next_ms"] == 300
    assert final["actual_next_ms"] == 300
    assert final["observed"] == "multi"
    assert final["outcome"] == "interrupted"
    json.dumps(observer.summary(), allow_nan=False)


def test_clipped_lamp_reacquisition_does_not_become_second_lamp():
    observer = LampObserver(VisionConfig())
    send(observer, frame(0, edge=820, lamps=(900,)), frame(.04, edge=788, lamps=(868,)),
         frame(.08, edge=756), frame(.12, edge=724, lamps=(804,)),
         frame(.16, edge=692, lamps=(772,)))
    observer.interrupt("tail_end")
    [encounter] = observer.summary()["encounters"]
    assert encounter["observed"] == "unknown"
    assert encounter["outcome"] == "interrupted"
    assert [lamp["offset_px"] for lamp in encounter["lamps"]] == [80]


def test_far_bank_and_measured_landing_confirm_crossing():
    observer = LampObserver(VisionConfig())
    for i in range(15):
        edge, bank = 684 - 32 * i, 900 - 32 * i
        x = edge + 80
        landing = bank < 438
        send(observer, frame(i * .04, edge, bank, (x,) if x > 375 else (),
                             feet=562 if landing else 430, grounded=landing))
    assert observer.summary()["encounters"][0]["outcome"] == "unknown"
    send(observer, frame(.60, 204, 420, feet=562, grounded=True))
    [encounter] = observer.summary()["encounters"]
    assert encounter["outcome"] == "crossed"
    assert encounter["observed"] == "single"
    assert encounter["prediction"] == "unknown"


def test_known_coin_grid_disambiguates_and_frames_cannot_vote_as_runs():
    cells = frozenset((x, y) for x in range(-4, 4) for y in range(4))
    gold = LampFeature(80, 310, cells, frozenset({("gold_coin", 0, 0)}))
    silver = LampFeature(80, 310, cells, frozenset({("silver_coin", 0, 0)}))
    unseen = LampFeature(80, 310, frozenset(), frozenset())
    rows = tuple(sample(str(i), feature=gold) for i in range(3))
    rows += (sample("s", "single", silver),)
    assert recommend(gold, rows)["prediction"] == "multi"
    assert recommend(gold, rows)["match_basis"] == "coin_grid"
    assert recommend(unseen, rows)["prediction"] == "unknown"
    same_run = tuple(sample("one", feature=gold) for _ in range(20))
    assert recommend(gold, same_run)["support"] == 1
    assert recommend(gold, same_run)["prediction"] == "unknown"
    conflicting_rows = (*rows, sample("0", "single", gold))
    assert recommend(gold, conflicting_rows)["refusal"] == "conflicting_samples"
    obscured_rows = (*rows, sample("obscured", "single", unseen))
    assert recommend(gold, obscured_rows)["refusal"] == "coin_grid_unobserved"
    assert recommend(silver, tuple(sample(str(i), "single", silver) for i in range(3)))[
        "refusal"] == "single_candidate"


def test_duplicate_timestamps_do_not_confirm_or_capture_action():
    observer = LampObserver(VisionConfig())
    ts = frame(0, lamps=(680,))
    send(observer, ts, ts)
    observer.observe(ts, "duplicate_press", True)
    [encounter] = observer.summary()["encounters"]
    assert encounter["lamps"] == []
    assert encounter["presses"] == []
    assert encounter["cutoff_ms"] is None


def test_laser_and_truncated_cliff_stay_distinct():
    observer = LampObserver(VisionConfig(), tuple(sample(str(i)) for i in range(3)))
    for i in range(3):
        ts = frame(i * .03, edge=1200, lamps=(690 - 24 * i,))
        laser = Obstacle("laser", BBox(600 - 24 * i, 545, 790 - 24 * i, 562), 155 - 24 * i)
        send(observer, replace(ts, perception=replace(ts.perception, obstacles=(laser,))))
    observer.interrupt("focus_lost")
    send(observer, frame(.15, edge=355, lamps=(680,)), frame(.18, edge=331, lamps=(656,)))
    observer.interrupt("end")
    laser, cliff = observer.summary()["encounters"]
    assert (laser["kind"], laser["refusal"]) == ("laser", "terrain_unsupported")
    assert (cliff["kind"], cliff["refusal"]) == ("cliff", "entry_truncated")


def test_coin_grid_excludes_player_occlusion_and_one_frame_hits():
    observer = LampObserver(VisionConfig())
    coin = Collectible("gold_coin", BBox(730, 381, 754, 405))
    send(observer, frame(0, edge=670, lamps=(750,), coins=(coin,)),
         frame(.04, edge=638, lamps=(718,)), frame(.08, edge=606, lamps=(686,)))
    feature = observer.summary()["encounters"][0]["feature"]
    assert feature["visible"]
    assert feature["coins"] == []
    assert [0, 5] not in feature["visible"]


def test_coin_grid_keeps_the_same_row_under_realistic_pixel_jitter():
    observer = LampObserver(VisionConfig())
    for i, cy in enumerate((360, 361)):
        x = 750 - 32 * i
        coin = Collectible("silver_coin", BBox(x - 5, cy - 12, x + 19, cy + 12))
        send(observer, frame(i * .04, edge=x - 80, lamps=(x,), coins=(coin,)))
    send(observer, frame(.08, edge=606, lamps=(686,)))
    [encounter] = observer.summary()["encounters"]
    assert encounter["feature"]["coins"] == [["silver_coin", 0, 4]]


def test_empty_coin_grids_cannot_resolve_geometry_conflict():
    cells = frozenset((x, y) for x in range(-4, 4) for y in range(4))
    empty = LampFeature(80, 310, cells, frozenset())
    gold = LampFeature(80, 310, cells, frozenset({("gold_coin", 0, 0)}))
    prior = tuple(sample(str(i), feature=empty) for i in range(3))
    assert recommend(empty, (*prior, sample("s", "single", gold)))["prediction"] == "unknown"


def test_library_validates_version_and_numbers(tmp_path):
    path = tmp_path / "lamp-layouts.json"
    assert load_library(path) is None
    row = sample("first")
    path.write_text(json.dumps({"schema_version": 1, "samples": [row.record()]}), encoding="utf-8")
    assert load_library(path) == (row,)
    for raw in (r'{"schema_version":true,"samples":[]}', r'{"schema_version":2,"samples":[]}',
                r'{"schema_version":1,"samples":[],"extra":NaN}',
                r'{"schema_version":1,"samples":[],"extra":1e999}', r'[]',
                '{"schema_version":1,"samples":[],"extra":' + "[" * 1500 + "]" * 1500 + '}',
                json.dumps({"schema_version": 1, "samples": [sample("bad", delay=1e308).record()]})):
        path.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError):
            load_library(path)


def test_scene_created_after_irregular_interval_anchors_to_current_edge():
    observer = LampObserver(VisionConfig())
    send(observer, frame(0, edge=1200), frame(.10, edge=700, lamps=(780,)),
         frame(.15, edge=660, lamps=(740,)), frame(.20, edge=620, lamps=(700,)))
    [encounter] = observer.summary()["encounters"]
    assert encounter["feature"]["first_px"] == 80


def test_extending_cliff_revokes_false_near_bank_without_losing_later_lamp():
    observer = LampObserver(VisionConfig())
    send(observer, frame(0, edge=720, bank=900, lamps=(800,)),
         frame(.04, edge=688, bank=868, lamps=(768,)),
         frame(.08, edge=656, bank=1496, lamps=(736,)),
         frame(.12, edge=624, bank=1464, lamps=(704,)))
    for i in range(4, 15):
        edge = 720 - 32 * i
        first = (edge + 80,) if edge + 80 >= 390 else ()
        later = (edge + 425,) if edge + 425 < 925 else ()
        send(observer, frame(i * .04, edge=edge, bank=edge + 840, lamps=(*first, *later)))
    [encounter] = observer.summary()["encounters"]
    assert encounter["observed"] == "multi"
    assert encounter["actual_next_ms"] > 0


def test_early_unobserved_entry_never_becomes_single_on_landing():
    observer = LampObserver(VisionConfig())
    for i in range(14):
        edge, bank = 520 - i * 32, 830 - i * 32
        later = (edge + 200,) if edge + 200 > 375 else ()
        send(observer, frame(i * .04, edge, bank, later, feet=562, grounded=bank < 438))
    [encounter] = observer.summary()["encounters"]
    assert encounter["observed"] == "unknown"
    assert encounter["outcome"] == "crossed"
    assert encounter["refusal"] == "entry_truncated"


def test_laser_precedes_more_distant_cliff_and_yields_on_ground_loss():
    observer = LampObserver(VisionConfig())
    for i in range(3):
        ts = frame(i * .04, edge=750 - i * 32, lamps=(675 - i * 32,))
        laser = Obstacle("laser", BBox(555 - 32 * i, 540, 735 - 32 * i, 560), 110 - 32 * i)
        send(observer, replace(ts, perception=replace(ts.perception, obstacles=(laser,))))
    send(observer, frame(.21, edge=434, lamps=(700,)), frame(.25, edge=402, lamps=(668,)))
    laser, cliff = observer.summary()["encounters"]
    assert (laser["kind"], laser["end_reason"]) == ("laser", "ground_lost")
    assert (cliff["kind"], cliff["refusal"]) == ("cliff", "entry_truncated")


def _visible_lamps(edge, *offsets):
    return tuple(edge + offset for offset in offsets if 375 < edge + offset < 920)


def _send_false_entry(observer, *, end, grounded):
    for i in range(end):
        standing = grounded and i >= 6
        send(observer, frame(
            i * .04, edge=399 if i == 0 else 1200, bank=496 if i == 0 else 1460,
            lamps=(610 - 32 * i,) if i < 5 else (), feet=562 if standing else 470, grounded=standing,
        ))


def test_stable_floor_ends_unconfirmed_cliff_before_new_two_lamp_cliff():
    observer = LampObserver(VisionConfig())
    _send_false_entry(observer, end=28, grounded=True)
    [earlier] = observer.summary()["encounters"]
    assert (earlier["outcome"], earlier["end_reason"]) == ("interrupted", "ground_reacquired")
    assert earlier["observed"] == "unknown"

    for i in range(29):
        edge = 884 - i * 32
        send(observer, frame((28 + i) * .04, edge, edge + 1150, _visible_lamps(edge, 389, 760)))
    observer.interrupt("end")
    earlier, later = observer.summary()["encounters"]
    assert [lamp["offset_px"] for lamp in earlier["lamps"]] == [211]
    assert [lamp["offset_px"] for lamp in later["lamps"]] == [389, 760]
    assert later["observed"] == "multi"
    assert later["entry_visible"] is True


def test_separated_cliff_starts_in_same_frame_without_measured_landing():
    observer = LampObserver(VisionConfig())
    _send_false_entry(observer, end=13, grounded=False)
    ts = frame(.52, edge=820, bank=1900, lamps=(900,))
    observer.observe(ts, "new_cliff_press", True)
    for i in range(1, 5):
        edge = 820 - i * 32
        send(observer, frame((13 + i) * .04, edge, edge + 1080, (edge + 80,)))
    earlier, later = observer.summary()["encounters"]
    assert (earlier["outcome"], earlier["end_reason"]) == ("interrupted", "separate_cliff")
    assert earlier["observed"] == "unknown"
    assert later["entry_visible"] is True
    assert later["presses"] == [{"ms": 0, "reason": "new_cliff_press"}]
    assert [lamp["offset_px"] for lamp in later["lamps"]] == [80]


@pytest.mark.parametrize("noise", ["brief_ground", "missed_frames", "interior_edge"])
def test_long_cliff_keeps_both_lamps_through_brief_terrain_noise(noise):
    observer = LampObserver(VisionConfig())
    for i in range(23):
        edge = 720 - i * 32
        ts = frame(i * .04, edge, edge + 1100, _visible_lamps(edge, 80, 496))
        if noise == "missed_frames" and i in (14, 15):
            continue
        false_ground = (noise == "brief_ground" and i in (13, 14)
                        or noise == "missed_frames" and i in (13, 16))
        if false_ground:
            noisy = frame(i * .04, edge=760, bank=1860, feet=562, grounded=True)
            ts = replace(noisy, valid_chandeliers=ts.valid_chandeliers)
        elif noise == "interior_edge" and 17 <= i <= 19:
            ts = replace(ts, perception=replace(
                ts.perception, cliffs=(CliffSegment(409 - (i - 17) * 12, 908),),
            ))
        send(observer, ts)
    observer.interrupt("end")
    [encounter] = observer.summary()["encounters"]
    assert encounter["observed"] == "multi"
    assert encounter["outcome"] == "interrupted"
    assert [lamp["offset_px"] for lamp in encounter["lamps"]] == [80, 496]


def test_adjacent_cliffs_keep_crossing_and_lamps_separate():
    observer = LampObserver(VisionConfig())
    for i in range(35):
        first, bank, second = 684 - i * 32, 900 - i * 32, 1030 - i * 32
        lamps = (*_visible_lamps(first, 80), *_visible_lamps(second, 80, 380))
        landed = bank < 438 <= second
        ts = frame(i * .04, first, bank, lamps, feet=562 if landed else 430, grounded=landed)
        if second < 908:
            p = ts.perception
            second_gap = CliffSegment(max(372, second), 908)
            ts = replace(ts, perception=replace(
                p, cliffs=(*p.cliffs, second_gap), has_ground_under_player=p.has_ground_under_player and second > 445,
            ))
        send(observer, ts)
    observer.interrupt("end")
    first, second = observer.summary()["encounters"]
    assert first["outcome"] == "crossed"
    assert [lamp["offset_px"] for lamp in first["lamps"]] == [80]
    assert second["observed"] == "multi"
    assert [lamp["offset_px"] for lamp in second["lamps"]] == [80, 380]


def test_laser_followed_by_long_cliff_keeps_separate_terrain():
    observer = LampObserver(VisionConfig())
    for i in range(36):
        edge, laser_x = 1000 - i * 32, 550 - i * 32
        lamps = (*_visible_lamps(laser_x, 85), *_visible_lamps(edge, 80, 420))
        ts = frame(i * .04, edge, edge + 1200, lamps)
        if laser_x + 165 > 376:
            laser = Obstacle("laser", BBox(max(372, laser_x), 540, laser_x + 165, 560), laser_x - 445)
            ts = replace(ts, perception=replace(ts.perception, obstacles=(laser,)))
        send(observer, ts)
    observer.interrupt("end")
    laser, cliff = observer.summary()["encounters"]
    assert (laser["kind"], laser["outcome"]) == ("laser", "crossed")
    assert [lamp["offset_px"] for lamp in laser["lamps"]] == [85]
    assert (cliff["kind"], cliff["observed"]) == ("cliff", "multi")
    assert [lamp["offset_px"] for lamp in cliff["lamps"]] == [80, 420]


def test_coin_contours_at_vertical_detector_edges_cannot_seed_later_lamps():
    observer = LampObserver(VisionConfig())
    for i in range(12):
        edge = 720 - 32 * i
        ts = frame(i * .04, edge=edge, lamps=(edge + 80,))
        # Multiple frames of both silhouettes scroll at exactly game speed.
        bogus = tuple(Chandelier(BBox(x - 73, top, x + 73, bottom), x, bottom, x - 445)
                      for x, top, bottom in ((edge + 455, 185, 257), (edge + 610, 306, 365))
                      if 445 < x < 850)
        lamps = (*ts.valid_chandeliers, *bogus)
        send(observer, replace(ts, valid_chandeliers=lamps))
    observer.interrupt("end")
    [encounter] = observer.summary()["encounters"]
    assert len(encounter["lamps"]) == 1
    assert encounter["observed"] == "unknown"
    assert encounter["actual_next_ms"] is None


def test_two_full_but_intermittent_lamp_shaped_coin_groups_are_not_a_later_lamp():
    observer = LampObserver(VisionConfig())
    for i in range(17):
        edge = 720 - 32 * i
        first = (edge + 80,) if edge + 80 > 390 else ()
        # These boxes have plausible single-frame height and width, but do not
        # establish a continuously scrolling track.
        impostor = (edge + 380,) if i in (9, 13) else ()
        send(observer, frame(i * .04, edge=edge, lamps=(*first, *impostor)))
    observer.interrupt("end")
    [encounter] = observer.summary()["encounters"]
    assert len(encounter["lamps"]) == 1
    assert encounter["observed"] == "unknown"


def test_encounter_and_press_caps_report_omissions(monkeypatch):
    monkeypatch.setattr(lamp_layout, "_MAX_ENCOUNTERS", 1)
    monkeypatch.setattr(lamp_layout, "_MAX_PRESSES", 2)
    observer = LampObserver(VisionConfig())
    for start in (0, 1):
        for i in range(4):
            observer.observe(frame(start + i * .04, edge=720 - i * 32, lamps=(800 - i * 32,)),
                             "recorded_press", True)
        if start:
            snap = observer.summary()
            assert snap["omitted_encounters"] == 1
            assert observer.summary() == snap
        observer.interrupt("cut")
    snap = observer.summary()
    assert snap["omitted_encounters"] == 1
    [encounter] = snap["encounters"]
    assert encounter["omitted_presses"] == 2
    assert len(encounter["presses"]) == 2


def test_oversized_conflicting_library_abstains_without_discarding_branches(monkeypatch):
    monkeypatch.setattr(lamp_layout, "_MAX_COIN_COMPARISONS", 3)
    prior = tuple(sample(str(i)) for i in range(3))
    result = recommend(prior[0].feature, (*prior, sample("s", "single")))
    assert result["refusal"] == "too_many_competing_samples"
    assert result["prediction"] == "unknown"


def test_shielded_leading_region_leaves_late_lamp_unknown_even_after_landing():
    feature = LampFeature(260, 310, frozenset(), frozenset())
    observer = LampObserver(VisionConfig(), tuple(sample(str(i), feature=feature) for i in range(3)))
    for i in range(21):
        edge, bank = 700 - i * 32, 1040 - i * 32
        x = edge + 260
        landing = bank < 438
        ts = frame(i * .04, edge, bank, (x,) if 375 < x < 925 else (),
                   feet=562 if landing else 430, grounded=landing)
        shielded = replace(ts.perception.player, shielded=True)
        send(observer, replace(ts, perception=replace(ts.perception, player=shielded)))
    [encounter] = observer.summary()["encounters"]
    assert encounter["outcome"] == "crossed"
    assert (encounter["prediction"], encounter["observed"]) == ("unknown", "unknown")
    assert encounter["refusal"] == "leading_lamp_unobserved"


def test_coin_alignment_matches_shifted_pattern_without_manufacturing_overlap():
    cells = frozenset((x, y) for x in range(-8, 9) for y in range(6))
    pattern = frozenset({("gold_coin", -3, 4), ("silver_coin", 0, 4),
                         ("gold_coin", 3, 5), ("silver_coin", 4, 3)})
    gold = LampFeature(80, 310, cells, pattern)
    shifted = replace(gold, coins=frozenset((kind, x + 1, y) for kind, x, y in pattern))
    rival = replace(gold, coins=frozenset({("silver_coin", 0, 0), ("gold_coin", 6, 5)}))
    rows = tuple(sample(str(i), feature=shifted) for i in range(3)) + (sample("s", "single", rival),)

    result = recommend(gold, rows)
    assert (result["prediction"], result["support"], result["match_basis"]) == ("multi", 3, "coin_grid")

    hidden = frozenset((x, y) for x, y in cells if x >= 6)
    partial = replace(rival, visible=hidden, coins=frozenset({("gold_coin", 6, 5)}))
    assert recommend(gold, (*rows[:3], sample("hidden", "single", partial)))["refusal"] == "coin_grid_unobserved"


def test_open_cliff_rechecks_conflict_after_cutoff_before_any_later_lamp():
    cells = frozenset((x, y) for x in range(-9, 9) for y in (0, 4, 5, 6, 7, 8, 9))
    pattern = frozenset(("gold_coin", x, 8) for x in (-4, -2, 0, 2, 4))
    feature = LampFeature(235, 310, cells, pattern)
    rows = tuple(replace(sample(str(i), feature=feature), next_px=720) for i in range(3))
    rival = replace(sample("s", "single", feature), bank_tail_px=250)

    def climb(observer, end, *, other=False):
        for i in range(end):
            edge = 690 - 24 * i
            x = edge + 235
            coins = tuple(Collectible(kind, BBox(round(x + col * 19.35) - 8, 507,
                                                round(x + col * 19.35) + 8, 523))
                          for kind, col, _ in pattern)
            lamps = (x, 860) if other and i == 11 else (x,)
            send(observer, frame(i * .03, edge, 1800, lamps, coins=coins))

    observer = LampObserver(VisionConfig(), (*rows, rival))
    climb(observer, 10)
    [initial] = observer.summary()["encounters"]
    assert initial["refusal"] == "conflicting_samples"
    assert observer.cliff_spacing() is None
    for i in range(10, 17):
        edge = 690 - 24 * i
        send(observer, frame(i * .03, edge, 1800, (edge + 235,)))
    [result] = observer.summary()["encounters"]
    assert 0 < result["cutoff_ms"] < result["prediction_ms"]
    assert result["feature"] == initial["feature"]
    assert result["observed"] == "unknown"
    assert result["match_basis"] == "coin_grid_open_cliff"
    assert observer.cliff_spacing() == (235, (720, 720), 3)
    reevaluated = lamp_eval._reevaluate(result, (*rows, rival))
    assert reevaluated["prediction_ms"] == result["prediction_ms"]
    send(observer, frame(.51, 282, 750, (517,)))
    assert observer.cliff_spacing() is None
    send(observer, frame(.54, 258, 1800, (493, 836)))
    assert observer.cliff_spacing() is None

    observer = LampObserver(VisionConfig(), (*rows, replace(rival, bank_tail_px=None)))
    climb(observer, 17)
    assert observer.cliff_spacing() is None

    observer = LampObserver(VisionConfig(), (*rows, rival))
    climb(observer, 14, other=True)
    assert observer.cliff_spacing() is None
    for i in range(14, 17):
        edge = 690 - 24 * i
        send(observer, frame(i * .03, edge, 1800, (edge + 235,)))
    assert observer.cliff_spacing() == (235, (720, 720), 3)


def test_coin_grid_keeps_repeatable_coins_through_one_missing_lamp_contour():
    observer = LampObserver(VisionConfig())
    for i in range(6):
        x = 880 - 32 * i
        coins = (Collectible("gold_coin", BBox(x - 8, 507, x + 8, 523)),) if i in (3, 4) else ()
        send(observer, frame(i * .04, edge=x - 80, lamps=() if i == 3 else (x,), coins=coins))
    [encounter] = observer.summary()["encounters"]
    assert encounter["feature"]["coins"] == [["gold_coin", 0, 8]]
    assert [0, 2] not in encounter["feature"]["visible"]


def test_saved_open_span_is_required_and_late_prediction_keeps_its_actual_lead():
    cells = frozenset((x, y) for x in range(-8, 9) for y in range(6))
    first = LampFeature(385, 310, cells, frozenset({("gold_coin", 0, 0)}))
    novel = replace(first, coins=frozenset({("silver_coin", 0, 0)}))
    singles = tuple(replace(sample(f"s-{i}", "single", first), bank_tail_px=270) for i in range(3))
    multi = tuple(replace(sample(str(i), feature=first, delay=700), next_px=680 + 35 * i)
                  for i in range(3))
    row = {
        "kind": "cliff", "outcome": "crossed", "observed": "multi", "feature": novel.record(),
        "cutoff_ms": 100, "actual_next_ms": 700, "far_edge_px": 1800,
    }
    assert lamp_eval._reevaluate(row, (*singles, *multi))["prediction"] == "unknown"
    row["open_cliff_bounds_version"] = 2
    row["open_cliff_checks"] = [[143, 270, 294], [220, 320, 344]]
    scored = lamp_eval._reevaluate(row, (*singles, *multi))
    assert scored["match_basis"] == "open_cliff_span"
    assert scored["prediction_ms"] == 220
    assert scored["support"] == 3
    assert scored["expected_next_px_range"] == [680, 750]
    assert lamp_eval._metrics([scored])["lead_median_ms"] == 580

    wide = (*multi[:2], replace(multi[2], next_px=900))
    unresolved = (*singles[:2], replace(singles[2], bank_tail_px=None))
    repeated = tuple(replace(single, run_id="one") for single in singles)
    for library in ((*singles, *wide), (*unresolved, *multi), (*repeated, *multi)):
        assert lamp_eval._reevaluate(row, library)["prediction"] == "unknown"

    malformed = {**row, "open_cliff_checks": [[220, 320, 344], [143, 270, 294]]}
    assert lamp_eval._reevaluate(malformed, (*singles, *multi))["prediction"] == "unknown"
    assert lamp_eval._metrics([{**scored, "actual_next_ms": 100}])["confirmed_multi"] == 0


def test_blank_coin_signature_needs_coverage_and_consistent_lamp_spacing():
    cells = frozenset((x, y) for x in range(-8, 9) for y in range(6))
    empty = LampFeature(385, 310, cells, frozenset())
    short_cliff = replace(sample("single", "single", empty), bank_tail_px=240)
    multi = tuple(replace(sample(str(i), feature=empty), next_px=680 + 20 * i) for i in range(3))
    row = {
        "kind": "cliff", "outcome": "crossed", "observed": "multi", "feature": empty.record(),
        "cutoff_ms": 100, "open_cliff_checks": [[200, 300, 324]],
    }

    assert lamp_eval._reevaluate(row, (*multi, short_cliff))["match_basis"] == "coin_grid_open_cliff"
    unseen = {**row, "feature": replace(empty, visible=frozenset()).record()}
    assert lamp_eval._reevaluate(unseen, (*multi, short_cliff))["prediction"] == "unknown"
    wide = (*multi[:2], replace(multi[2], next_px=900))
    assert lamp_eval._reevaluate(row, (*wide, short_cliff))["prediction"] == "unknown"
    assert LampSample.from_record(short_cliff.record()) == short_cliff


@pytest.mark.parametrize("later_frames", [(10,), (10, 11, 12), (7,), (2,)])
def test_template_recovers_after_transient_later_contour_but_never_backfills_cutoff(later_frames):
    feature = LampFeature(95, 310, frozenset(), frozenset())
    rows = tuple(replace(sample(str(i), feature=feature), next_px=585) for i in range(3))
    observer = LampObserver(VisionConfig(), rows)
    spacing = []
    for i in range(17):
        edge = 760 - 20 * i
        later_offset = 205 if later_frames == (2,) else 285
        lamps = (edge + 95, edge + later_offset) if i in later_frames else (edge + 95,)
        send(observer, frame(i * .025, edge, 2100, lamps))
        spacing.append(observer.cliff_spacing())

    [row] = observer.summary()["encounters"]
    if later_frames in ((2,), (7,)):
        assert row["refusal"] == "next_already_visible" and row["prediction_ms"] is None
        assert all(value is None for value in spacing)
        return
    assert spacing[9] == (95, (585, 585), 3)
    assert all(value is None for value in spacing[10:14])
    assert row["prediction_ms"] == row["cutoff_ms"]
    if later_frames == (10,):
        assert spacing[14:] == [(95, (585, 585), 3)] * 3
    else:
        assert all(value is None for value in spacing[14:])


@pytest.mark.parametrize("same_coin_pattern", [True, False])
def test_second_lamp_now_in_view_cannot_be_predicted_from_previous_shorter_span(same_coin_pattern):
    cells = frozenset((x, y) for x in range(-9, 9) for y in (0, 4, 5, 6, 7, 8, 9))
    kind = "gold_coin" if same_coin_pattern else "silver_coin"
    feature = LampFeature(235, 310, cells, frozenset((kind, x, 8) for x in (-4, -2, 0, 2, 4)))
    multi = tuple(replace(sample(str(i), feature=feature), next_px=341) for i in range(3))
    singles = tuple(replace(sample(f"s-{i}", "single", feature), bank_tail_px=275) for i in range(3))
    observer = LampObserver(VisionConfig(), (*multi, *singles))
    for i in range(16):
        edge = 690 - 24 * i
        x = edge + 235
        coins = tuple(Collectible("gold_coin", BBox(round(x + col * 19.35) - 8, 507,
                                                   round(x + col * 19.35) + 8, 523))
                      for _, col, _ in feature.coins)
        send(observer, frame(i * .03, edge, 1800, (x,), coins=coins))

    [row] = observer.summary()["encounters"]
    assert row["prediction"] == "unknown"
    assert row["open_cliff_checks"][-1] == [450, 319, 343]
    assert observer.cliff_spacing() is None
    assert lamp_eval._reevaluate(row, (*multi, *singles))["prediction"] == "unknown"

    for checks in ([[450, 319]], [[450, 319, 318]], [[450, 319, float("inf")]],
                   [[450, 319, True]], [[450, 319, 341]]):
        replay = {**row, "open_cliff_checks": checks}
        assert lamp_eval._reevaluate(replay, (*multi, *singles))["prediction"] == "unknown"
    replay = {**row, "open_cliff_checks": [[450, 319, 340]]}
    reevaluated = lamp_eval._reevaluate(replay, (*multi, *singles))
    assert reevaluated["prediction_ms"] == 450
    assert reevaluated["match_basis"] == ("coin_grid_open_cliff" if same_coin_pattern else "open_cliff_span")


@pytest.mark.parametrize(("spacing_px", "narrow_contour", "hidden", "predicted"),
                         [(720, False, False, True), (540, False, False, False),
                          (720, True, False, False), (720, False, True, True)])
def test_left_clipped_first_lamp_bounds_the_visible_span(spacing_px, narrow_contour, hidden, predicted):
    cells = frozenset((x, y) for x in range(-9, 9) for y in (0, 4, 5, 6, 7, 8, 9))
    pattern = frozenset(("gold_coin", x, 8) for x in (-4, -2, 0, 2, 4))
    feature = LampFeature(235, 310, cells, pattern)
    multi = tuple(replace(sample(str(i), feature=feature), next_px=spacing_px) for i in range(3))
    single = replace(sample("s", "single", feature), bank_tail_px=410 if hidden else 430)
    observer = LampObserver(VisionConfig(), (*multi, single))
    for i in range(24):
        edge = 690 - 24 * i
        x = edge + 235
        coins = tuple(Collectible("gold_coin", BBox(round(x + col * 19.35) - 8, 507,
                                                   round(x + col * 19.35) + 8, 523))
                      for _, col, _ in pattern)
        lamps = () if hidden and 17 <= i <= 19 else (x,)
        ts = frame(i * .03, edge, 1800, lamps, coins=coins)
        if narrow_contour and i == 23:
            [lamp] = ts.valid_chandeliers
            lamp = replace(lamp, bbox=replace(lamp.bbox, x2=lamp.bbox.x2 - 14))
            ts = replace(ts, valid_chandeliers=(lamp,), perception=replace(ts.perception, chandeliers=(lamp,)))
        send(observer, ts)
        if i < (22 if hidden else 23):
            assert observer.cliff_spacing() is None

    [row] = observer.summary()["encounters"]
    assert (row["prediction"] == "multi") is predicted
    if narrow_contour:
        assert row["open_cliff_checks"][-1][0] < 690
    elif hidden:
        assert row["open_cliff_checks"][-1] == [660, 451, 544.5]
    else:
        assert row["open_cliff_checks"][-1] == [690, 474, 568.5]
    assert lamp_eval._reevaluate(row, (*multi, single))["prediction"] == row["prediction"]


@pytest.mark.parametrize("deformation", ["short_right_edge", "height_jump"])
def test_deformed_anchor_cannot_create_open_cliff_prediction(deformation):
    cells = frozenset((x, y) for x in range(-9, 9) for y in (0, 4, 5, 6, 7, 8, 9))
    pattern = frozenset(("gold_coin", x, 8) for x in (-4, -2, 0, 2, 4))
    feature = LampFeature(235, 310, cells, pattern)
    multi = tuple(replace(sample(str(i), feature=feature), next_px=720) for i in range(3))
    clipped = deformation == "short_right_edge"
    single = replace(sample("s", "single", feature), bank_tail_px=433 if clipped else 250)
    observer = LampObserver(VisionConfig(), (*multi, single))
    for i in range(22 if clipped else 17):
        edge = 690 - 24 * i + (20 if i == 21 else 0)
        x = edge + 235
        coins = tuple(Collectible("gold_coin", BBox(round(x + col * 19.35) - 8, 507,
                                                   round(x + col * 19.35) + 8, 523))
                      for _, col, _ in pattern)
        ts = frame(i * .03, edge, 1800, (x,), coins=coins)
        if (clipped and i >= 20) or (not clipped and i >= 14):
            [lamp] = ts.valid_chandeliers
            box = (replace(lamp.bbox, x2=lamp.bbox.x2 - 20) if clipped
                   else replace(lamp.bbox, y2=lamp.bbox.y2 + 20))
            lamp = replace(lamp, bbox=box)
            ts = replace(ts, valid_chandeliers=(lamp,), perception=replace(ts.perception, chandeliers=(lamp,)))
        send(observer, ts)
        if not clipped and i in (14, 15):
            assert observer.cliff_spacing() is None
            [pending] = observer.summary()["encounters"]
            assert pending["prediction_ms"] is None
        if not clipped and i == 16:
            assert observer.cliff_spacing() == (235, (720, 720), 3)

    [row] = observer.summary()["encounters"]
    assert row["prediction_ms"] == (None if clipped else 480)
    assert lamp_eval._reevaluate(row, (*multi, single))["prediction_ms"] == row["prediction_ms"]
    if clipped:
        assert observer.cliff_spacing() is None

    if clipped:
        legacy = {k: v for k, v in row.items() if k != "open_cliff_bounds_version"}
        legacy["open_cliff_checks"] = [[630, 473, 496.5]]
        assert lamp_eval._reevaluate(legacy, (*multi, single))["prediction"] == "unknown"
