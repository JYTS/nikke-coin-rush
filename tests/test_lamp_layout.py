from dataclasses import replace
import json

import pytest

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
        edge, bank = 620 - 32 * i, 900 - 32 * i
        x = edge + 80
        landing = bank < 438
        send(observer, frame(i * .04, edge, bank, (x,) if x > 375 else (),
                             feet=562 if landing else 430, grounded=landing))
    assert observer.summary()["encounters"][0]["outcome"] == "unknown"
    send(observer, frame(.60, 140, 420, feet=562, grounded=True))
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
         frame(.04, edge=638, lamps=(718,)))
    feature = observer.summary()["encounters"][0]["feature"]
    assert feature["visible"]
    assert feature["coins"] == []
    assert [0, 5] not in feature["visible"]


def test_library_validates_version_and_numbers(tmp_path):
    path = tmp_path / "lamp-layouts.json"
    assert load_library(path) is None
    row = sample("first")
    path.write_text(json.dumps({"schema_version": 1, "samples": [row.record()]}), encoding="utf-8")
    assert load_library(path) == (row,)
    for raw in (r'{"schema_version":true,"samples":[]}', r'{"schema_version":2,"samples":[]}',
                r'{"schema_version":1,"samples":[],"extra":NaN}',
                r'{"schema_version":1,"samples":[],"extra":1e999}', r'[]'):
        path.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError):
            load_library(path)
