from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

import coinrush.bot.flight_log as flight_log

from coinrush.bot.flight_log import (
    FlightRecorder,
    RecordedEvent,
    TraceEntry,
    classify_death,
    save_run_artifacts,
    summarize_runs,
)
from coinrush.bot.policy import ActionDecision
from coinrush.bot.tracker import TrackedState
from coinrush.replay import load_session
from coinrush.vision.config import VisionConfig
from coinrush.vision.settlement import parse_ocr_lines
from coinrush.vision.types import (
    BBox,
    CliffSegment,
    FramePerception,
    GameState,
    Obstacle,
    PlayerState,
)


def _entry(
    t: float,
    state: GameState = GameState.PLAYING,
    hp: float = 0.8,
    has_ground: bool = True,
    cliffs: tuple[CliffSegment, ...] = (),
    obstacles: tuple[Obstacle, ...] = (),
    bot_state: str = "IDLE",
    space_down: bool = False,
) -> TraceEntry:
    p = FramePerception(
        state=state,
        hp_ratio=hp if state in (GameState.PLAYING, GameState.GAME_OVER_PENDING) else None,
        player=PlayerState(True, BBox(425, 505, 465, 560), 560.0, has_ground, False),
        has_ground_under_player=has_ground,
        cliffs=cliffs,
        next_cliff_dist_px=None,
        obstacles=obstacles,
        chandeliers=(),
        collectibles=(),
        infer_ms=2.0,
    )
    ts = TrackedState(t=t, perception=p, vx_px_s=600.0, eff_feet_y=560.0, vy_px_s=0.0, grounded=has_ground, valid_chandeliers=())
    dec = ActionDecision(desired_space_down=space_down, state=bot_state, reason="test")
    pf = np.full((720, 544, 3), 50, dtype=np.uint8)
    return TraceEntry(t=t, pf_bgr=pf, perception=p, ts=ts, decision=dec, space_down=space_down, grab_ms=4.5)


def test_classify_death_all_causes_and_ignores_game_over_pending() -> None:
    # 1. Cliff fall with recent grapple -> fell_in_cliff_after_grapple (even with GAME_OVER_PENDING tail)
    e_grapple = [
        _entry(10.0, hp=0.6, bot_state="GRAPPLING", space_down=True),
        _entry(10.6, hp=0.55, has_ground=False, cliffs=(CliffSegment(410, 600),)),
        _entry(12.0, state=GameState.GAME_OVER_PENDING, hp=0.0, has_ground=False),
    ]
    assert classify_death(e_grapple) == "fell_in_cliff_after_grapple"

    # 2. Direct cliff fall without grapple
    e_cliff = [_entry(5.0, hp=0.7, has_ground=False, cliffs=(CliffSegment(420, 580),))]
    assert classify_death(e_cliff) == "fell_in_cliff"

    # 3. Laser lethal hit from hp=0.17 (NOT misclassified as cliff!)
    laser = Obstacle("laser", BBox(390, 540, 490, 550), dist_px=-55.0)
    e_laser = [
        _entry(5.0, hp=0.17, has_ground=True, obstacles=(laser,)),
        _entry(5.04, hp=0.02, has_ground=True, obstacles=()),
    ]
    assert classify_death(e_laser) == "hit_laser_hp_zero"

    # 4. Table lethal hit from hp=0.16
    table = Obstacle("table", BBox(420, 530, 470, 560), dist_px=-25.0)
    e_table = [
        _entry(5.0, hp=0.16, has_ground=True, obstacles=(table,)),
        _entry(5.04, hp=0.02, has_ground=True, obstacles=()),
    ]
    assert classify_death(e_table) == "hit_table_hp_zero"

    # 5. HP drained naturally (both on ground and mid-swing over a cliff)
    e_drain = [
        _entry(5.0, hp=0.05, has_ground=True),
        _entry(5.04, hp=0.01, has_ground=True),
    ]
    assert classify_death(e_drain) == "hp_drained"

    e_swing_drain_1 = _entry(9.96, hp=0.01, has_ground=False, cliffs=(CliffSegment(372, 908),), bot_state="GRAPPLING", space_down=True)
    e_swing_drain_2 = _entry(10.0, hp=0.007, has_ground=False, cliffs=(CliffSegment(372, 908),), bot_state="GRAPPLING", space_down=True)
    e_swing_drain_2 = TraceEntry(
        t=e_swing_drain_2.t,
        pf_bgr=e_swing_drain_2.pf_bgr,
        perception=e_swing_drain_2.perception,
        ts=TrackedState(10.0, e_swing_drain_2.perception, 800.0, 479.0, 0.0, False, ()),
        decision=e_swing_drain_2.decision,
        space_down=True,
        grab_ms=4.5,
    )
    assert classify_death([e_swing_drain_1, e_swing_drain_2]) == "hp_drained"

    # 6. Sharp HP drop without detected obstacle -> hit_obstacle_hp_zero; empty -> unknown
    e_sharp = [
        _entry(5.0, hp=0.22, has_ground=True),
        _entry(5.04, hp=0.04, has_ground=True),
    ]
    assert classify_death(e_sharp) == "hit_obstacle_hp_zero"
    assert classify_death([]) == "unknown"

    # 7. FlightRecorder caps maxlen at 260
    rec_capped = FlightRecorder(maxlen=500)
    for i in range(270):
        rec_capped.append(_entry(float(i)))
    assert len(rec_capped) == 260


def test_save_run_artifacts_replay_compatible_and_decoupled_modes(tmp_path: Path) -> None:
    vcfg = VisionConfig()
    rec = FlightRecorder(maxlen=10)
    rec.append(_entry(100.0, space_down=True, bot_state="JUMP_TAP"))
    rec.append(_entry(100.05, space_down=False, bot_state="AIRBORNE"))

    settlement = parse_ocr_lines(["DIST 908", "COIN 1456", "SCORE 120520"])
    settle_canvas = np.full((720, 1280, 3), 240, dtype=np.uint8)
    stats = {"duration_s": 60.0, "frames": 2, "jumps": 1, "grapples": 0, "max_vx": 640.0, "avg_grab_ms": 4.5, "avg_infer_ms": 2.0}

    run_dir = save_run_artifacts(
        out_root=tmp_path,
        entries=rec.snapshot(),
        settlement_canvas=settle_canvas,
        vision_cfg=vcfg,
        settlement=settlement,
        death_cause="hp_drained",
        run_stats=stats,
        save_clip=True,
        save_csv=True,
    )
    assert run_dir is not None and run_dir.is_dir()
    assert (run_dir / "settlement.png").is_file()
    with (run_dir / "bot_trace.csv").open(encoding="utf-8", newline="") as f:
        first = next(csv.DictReader(f))
    assert first["eff_y"] == first["raw_y"] == "560.0"
    assert first["player_detected"] == "1"
    assert first["player_bbox"] == "425 505 465 560"
    assert first["vy"] == "0.0"
    assert first["is_rush"] == first["is_transition"] == "0"
    assert first["next_ch_dist"] == ""

    # Replay loader compatibility + 0-based relative timestamps
    sess = load_session(run_dir)
    assert len(sess.frames) == 2
    assert sess.frames[0].t == 0.0
    assert sess.frames[1].t == 0.05
    assert [(i.event, i.injected) for i in sess.inputs] == [("down", True), ("up", True)]
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["settlement"]["total_score"] == 120520
    assert meta["settlement"]["gold_coins"] == 561
    assert meta["settlement"]["silver_coins"] == 334

    # Decoupled: save_clip=False, save_csv=True, empty entries
    run_dir2 = save_run_artifacts(
        out_root=tmp_path,
        entries=[],
        settlement_canvas=None,
        vision_cfg=vcfg,
        settlement=parse_ocr_lines(["DIST 100", "COIN 50", "SCORE 5000"]),
        death_cause="unknown",
        run_stats=stats,
        save_clip=False,
        save_csv=True,
    )
    assert run_dir2 is None

    with (tmp_path / "runs.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["distance_m"] == "908"
    assert rows[0]["total_score"] == "120520"
    assert rows[1]["run_dir"] == ""
    assert rows[1]["total_score"] == ""
    rep = summarize_runs(tmp_path)
    assert rep["records"][1]["selected"]["raw_values"]["total_score"] == 5000
    assert rep["records"][1]["selected"]["confidence"] == "review"
    assert rep["max_total_score"] == 120520
    assert rep["coin_breakdown_count"] == 1
    assert rep["avg_gold_coins"] == 561.0
    assert rep["avg_silver_coins"] == 334.0


def test_save_run_artifacts_with_events_and_summarize_runs(tmp_path: Path) -> None:
    assert summarize_runs(tmp_path)["count"] == 0

    vcfg = VisionConfig()
    ev_entries = [_entry(10.0), _entry(10.02, hp=0.62)]
    events = [RecordedEvent(kind="damage_hit", run_t=10.0, detail={"delta": 0.18}, entries=ev_entries)]
    stats1 = {
        "duration_s": 50.0,
        "frames": 2,
        "jumps": 5,
        "grapples": 2,
        "damage_hits": 1,
        "grapple_whiffs": 0,
        "rush_entries": 1,
        "max_vx": 700.0,
        "avg_grab_ms": 4.0,
        "avg_infer_ms": 2.0,
    }
    rd1 = save_run_artifacts(
        out_root=tmp_path,
        entries=ev_entries,
        settlement_canvas=None,
        vision_cfg=vcfg,
        settlement=parse_ocr_lines(["DIST 800", "COIN 900", "SCORE 98020"]),
        death_cause="hp_drained",
        run_stats=stats1,
        save_clip=True,
        save_csv=True,
        events=events,
    )
    assert rd1 is not None
    ev_dir = rd1 / "events" / "00-damage_hit"
    assert (ev_dir / "meta.json").is_file()
    ev_sess = load_session(ev_dir)
    assert len(ev_sess.frames) == 2

    # Second run without event keys in meta.json + blank score in CSV
    save_run_artifacts(
        out_root=tmp_path,
        entries=[],
        settlement_canvas=None,
        vision_cfg=vcfg,
        settlement=parse_ocr_lines(["DIST 400"]),
        death_cause="fell_in_cliff",
        run_stats={"duration_s": 20.0, "frames": 2},
        save_clip=False,
        save_csv=True,
    )

    rep_all = summarize_runs(tmp_path)
    assert rep_all["count"] == 2
    assert rep_all["complete_count"] == 2
    assert rep_all["avg_distance_m"] == 800.0
    assert rep_all["scores_count"] == 1
    assert rep_all["death_count"] == 2
    assert rep_all["cliff_count"] == 1
    assert rep_all["zero_hit_count"] == 0
    assert rep_all["avg_total_score"] == 98020.0
    assert rep_all["hp_drained_count"] == 1
    assert rep_all["event_runs"] == 1
    assert rep_all["total_damage_hits"] == 1
    assert rep_all["total_rush_entries"] == 1

    rep_last1 = summarize_runs(tmp_path, last_n=1)
    assert rep_last1["count"] == 1
    assert rep_last1["avg_distance_m"] is None
    assert rep_last1["scores_count"] == 0
    assert rep_last1["event_runs"] == 0
    assert rep_last1["zero_hit_rate"] is None


def test_read_only_historical_report_preserves_inputs_and_filters_cohorts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    from coinrush.cli import main

    csv_path = tmp_path / "runs.csv"
    csv_path.write_text(
        "timestamp,run_dir,distance_m,coin_point,total_score,death_cause,duration_s,frames\n"
        "1,old,3064,,245040,hp_drained,106.2,2890\n"
        "2,short,1105,1224,135260,hp_drained,6.3,142\n"
        "3,takeover,1400,2000,180000,hp_drained,12,400\n"
        "4,,110,50,12000,hp_drained,,\n",
        encoding="utf-8",
    )
    for name, lines in (
        ("old", ["3064", "SCORE 245040"]),
        ("short", ["1105", "1224", "SCORE 135260"]),
        ("takeover", ["1400", "2000", "SCORE 180000"]),
    ):
        run_dir = tmp_path / name
        run_dir.mkdir()
        (run_dir / "meta.json").write_text(
            json.dumps({"settlement": {"raw_lines": lines}, "run_stats": {"damage_hits": 0}}),
            encoding="utf-8",
        )

    old_image = tmp_path / "old" / "settlement.png"
    ok, image = flight_log.cv2.imencode(".png", np.zeros((720, 1280, 3), dtype=np.uint8))
    assert ok
    old_image.write_bytes(image.tobytes())
    ocr_calls = []

    def fake_read(frame):
        ocr_calls.append(frame.shape)
        return parse_ocr_lines(["DIST 1854", "COIN 3064", "SCORE 245040"])

    monkeypatch.setattr(flight_log, "read_settlement", fake_read)
    before = {file: file.read_bytes() for file in tmp_path.rglob("*") if file.is_file()}
    assert summarize_runs(tmp_path)["scores_count"] == 0
    assert main(["run-report", "--recordings-dir", str(tmp_path), "--recheck-ocr", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert ocr_calls == [(720, 1280, 3)]
    assert report["count"] == 4
    assert report["complete_count"] == 1
    assert report["short_count"] == 1
    assert report["takeover_count"] == 2
    assert report["scores_count"] == 1
    assert report["median_total_score"] == 245040
    assert report["death_count"] == report["hp_drained_count"] == 1
    assert report["event_runs"] == report["zero_hit_count"] == 1
    old = report["records"][0]
    assert old["csv_raw"]["distance_m"] == "3064"
    assert old["csv_values"]["distance_m"] == 3064
    assert old["recorded"]["distance_m"] is None
    assert old["selected"]["distance_m"] == 1854
    assert old["selected"]["coin_point"] == 3064
    assert old["selected"]["gold_coins"] == 1108
    assert old["selected"]["silver_coins"] == 848
    assert old["selected_source"] == "settlement_image"
    assert "missing_timing" in report["records"][3]["completion"]["review_reasons"]
    assert main(["run-report", "--recordings-dir", str(tmp_path), "--recheck-ocr"]) == 0
    text_report = capsys.readouterr().out
    assert "金银币推算 1 局" in text_report
    assert "金币均值 1108.0 枚" in text_report
    assert "银币均值 848.0 枚" in text_report
    assert {file: file.read_bytes() for file in tmp_path.rglob("*") if file.is_file()} == before


def test_report_no_damage_goal_requires_observed_full_run_and_outcome(tmp_path: Path, capsys) -> None:
    from coinrush.cli import main

    outcomes = [
        ("hp_drained", {"start_observed": True, "damage_hits": 0}),
        ("fell_in_cliff", {"start_observed": True, "damage_hits": 0}),
        ("hp_drained", {"start_observed": True, "damage_hits": 2}),
        ("", {"start_observed": True, "damage_hits": 0}),
        ("hp_drained", {"start_observed": True}),
        ("hp_drained", {"start_observed": True, "damage_hits": -1}),
        ("hp_drained", {"start_observed": True, "damage_hits": False}),
        ("hp_drained", {"start_observed": True, "damage_hits": 0.0}),
        ("hp_drained", {"start_observed": True, "damage_hits": "unknown"}),
        ("hp_drained", {"damage_hits": 0}),
        ("hp_drained", {"start_observed": False, "damage_hits": 0}),
        ("hp_drained", None),
    ]
    with (tmp_path / "runs.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(("timestamp", "run_dir", "death_cause", "distance_m", "coin_point", "total_score"))
        for index, (cause, stats) in enumerate(outcomes):
            directory = f"run-{index}"
            writer.writerow((index, directory, cause, 800, 900, 98020))
            if stats is not None:
                run_dir = tmp_path / directory
                run_dir.mkdir()
                (run_dir / "meta.json").write_text(json.dumps({
                    "run_stats": {"duration_s": 50, "frames": 1550, **stats},
                    "settlement": {"raw_lines": ["DIST 800", "COIN 900", "SCORE 98020"]},
                }), encoding="utf-8")

    args = ["run-report", "--recordings-dir", str(tmp_path)]
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["count"] == 12
    assert report["complete_count"] == 10
    assert report["observed_starts_count"] == 9
    assert report["no_damage_hp_drained_count"] == 1
    assert report["no_damage_hp_drained_rate"] == 1 / 9
    assert report["no_damage_evidence_insufficient_count"] == 6
    assert [run["completion"]["status"] for run in report["records"][-3:]] == ["inferred", "review", "review"]

    assert main(args) == 0
    output = capsys.readouterr().out
    assert "整局无伤达标 1/9" in output
    assert "局内证据不足 6 局" in output
    assert "未纳入 3 局" in output


def test_report_no_damage_goal_with_empty_sample(tmp_path: Path, capsys) -> None:
    from coinrush.cli import main

    args = ["run-report", "--recordings-dir", str(tmp_path)]
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["observed_starts_count"] == 0
    assert report["no_damage_hp_drained_count"] == 0
    assert report["no_damage_hp_drained_rate"] is None
    assert report["no_damage_evidence_insufficient_count"] == 0
    assert main(args) == 0
    assert "整局无伤达标 0/0" in capsys.readouterr().out


def test_csv_only_artifacts_keep_provenance_and_config_hash(tmp_path: Path) -> None:
    snapshots = ({"policy": {"seed": 42}, "vision": True},
                 {"vision": True, "policy": {"seed": 42}},
                 {"vision": True, "policy": {"seed": 43}})
    for index, snapshot in enumerate(snapshots):
        save_run_artifacts(
            out_root=tmp_path,
            entries=[],
            settlement_canvas=None,
            vision_cfg=VisionConfig(),
            settlement=parse_ocr_lines(["DIST 800", "COIN 900", "SCORE 98020"]),
            death_cause="hp_drained",
            run_stats={"duration_s": 50, "frames": 1550, "start_observed": index != 2,
                       "config_snapshot": snapshot},
            save_clip=False,
        )
    report = summarize_runs(tmp_path)
    one, two, three = report["records"]
    assert one["config_sha256"] == two["config_sha256"] != three["config_sha256"]
    assert len(one["code_version"]["source_sha256"]) == 64
    assert report["observed_starts_count"] == 2
    assert report["takeover_count"] == 1
    files = list((tmp_path / "run-details").glob("*.json"))
    assert len(files) == 3
    assert all(json.loads(file.read_text(encoding="utf-8"))["run_stats"]["config_snapshot"] for file in files)


def test_report_revalidates_legacy_consistent_metadata(tmp_path: Path) -> None:
    (tmp_path / "runs.csv").write_text(
        "timestamp,run_dir,distance_m,coin_point,total_score,death_cause,duration_s,frames\n"
        "1,wrong,1350,2121,191995,hp_drained,73.50,2922\n"
        "2,ambiguous,1350,2121,181445,hp_drained,73.50,2922\n"
        "3,reverified,1350,2121,191995,hp_drained,73.50,2922\n",
        encoding="utf-8",
    )
    for name, scores in (
        ("wrong", [191995]),
        ("ambiguous", [181445, 181485]),
        ("reverified", [191995, 181445]),
    ):
        run_dir = tmp_path / name
        run_dir.mkdir()
        raw = {"distance_m": 1350, "coin_point": 2121, "total_score": scores[0]}
        (run_dir / "meta.json").write_text(json.dumps({
            "settlement": {
                **raw, "raw_values": raw, "confidence": "consistent", "review_reasons": [],
                "raw_lines": ["1350", "2121", *(f"SCORE {score}" for score in scores)],
            },
        }), encoding="utf-8")

    report = summarize_runs(tmp_path)
    wrong, ambiguous, reverified = report["records"]
    assert wrong["stored_confidence"] == "consistent"
    assert wrong["stored_raw_values"]["total_score"] == 191995
    assert wrong["selected"]["confidence"] == "review"
    assert wrong["selected"]["review_reasons"] == ["implausible_total_score"]
    assert ambiguous["selected"]["review_reasons"] == ["conflicting_score_candidates"]
    assert reverified["selected"]["confidence"] == "consistent"
    assert reverified["selected"]["raw_values"]["total_score"] == 191995
    assert reverified["selected"]["gold_coins"] == 896
    assert reverified["selected"]["silver_coins"] == 329
    assert report["scores_count"] == report["coin_breakdown_count"] == 1
    assert report["max_total_score"] == 181445
