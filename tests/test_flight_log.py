from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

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
from coinrush.vision.settlement import SettlementResult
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

    settlement = SettlementResult(distance_m=908, coin_point=1456, total_score=120520, raw_lines=("DIST 908",))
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
    assert (run_dir / "bot_trace.csv").is_file()

    # Replay loader compatibility + 0-based relative timestamps
    sess = load_session(run_dir)
    assert len(sess.frames) == 2
    assert sess.frames[0].t == 0.0
    assert sess.frames[1].t == 0.05
    assert [(i.event, i.injected) for i in sess.inputs] == [("down", True), ("up", True)]
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["settlement"]["total_score"] == 120520

    # Decoupled: save_clip=False, save_csv=True, empty entries
    run_dir2 = save_run_artifacts(
        out_root=tmp_path,
        entries=[],
        settlement_canvas=None,
        vision_cfg=vcfg,
        settlement=SettlementResult(100, 50, 5000, ()),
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
    assert rows[1]["total_score"] == "5000"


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
        settlement=SettlementResult(800, 900, 98000, ()),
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
        settlement=SettlementResult(400, None, None, ()),
        death_cause="fell_in_cliff",
        run_stats={"duration_s": 20.0, "frames": 1},
        save_clip=False,
        save_csv=True,
    )

    rep_all = summarize_runs(tmp_path)
    assert rep_all["count"] == 2
    assert rep_all["avg_distance_m"] == 600.0
    assert rep_all["avg_total_score"] == 98000.0
    assert rep_all["hp_drained_count"] == 1
    assert rep_all["event_runs"] == 1
    assert rep_all["total_damage_hits"] == 1
    assert rep_all["total_rush_entries"] == 1

    rep_last1 = summarize_runs(tmp_path, last_n=1)
    assert rep_last1["count"] == 1
    assert rep_last1["avg_distance_m"] == 400.0
