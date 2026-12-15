from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from coinrush import cli
from coinrush.bot.config import BotConfig
from coinrush.bot.flight_log import save_pickup_observation, summarize_runs
from coinrush.bot.pickup_stats import PickupStats
from coinrush.bot.rush_stats import RushStats
from coinrush.bot.tracker import TrackedState
from coinrush.vision.types import BBox, Collectible, FramePerception, GameState, PlayerState


def _frame(index: int, gold: int = 10, silver: int = 20) -> np.ndarray:
    canvas = np.zeros((720, 1280, 3), np.uint8)
    canvas[24, 368] = index % 255
    canvas[25:42, 601:728] = 255
    canvas[28:36, 607:616] = 70 + gold
    canvas[28:36, 691:700] = 70 + silver
    return canvas


def _item(x: int, y: int, kind: str = "chocolate") -> Collectible:
    return Collectible(kind, BBox(x - 10, y - 10, x + 10, y + 10))


def _observe(
    stats: PickupStats, index: int, *items: Collectible, hp: float = 0.5, rush: bool = False,
    transition: bool = False, pressed: bool = False, reason: str = "", frame: np.ndarray | None = None,
    timestamp: float | None = None, pickup_target: Collectible | None = None,
) -> None:
    t = index * 0.04 if timestamp is None else timestamp
    player = PlayerState(True, BBox(430, 421, 464, 490), 490, True, False)
    perc = FramePerception(GameState.PLAYING, hp, player, True, (), None, (), (), items, 0, rush, transition)
    ts = TrackedState(t, perc, 550, 490, 0, True, ())
    stats.observe(t, ts, reason, pressed, _frame(index) if frame is None else frame, pickup_target=pickup_target)


def _new_stats() -> PickupStats:
    return PickupStats(BotConfig(), 445)


def _one_chocolate(stats: PickupStats) -> dict:
    stats.interrupt("stopped")
    data = stats.summary(None)
    assert data["items"]["chocolate"]["visible"] == 1
    return data["tracks"][0]


@pytest.mark.parametrize(("hp_after", "outcome"), [(0.50, "possible"), (0.57, "confirmed")])
def test_pickup_deduplicates_and_requires_sustained_hp_for_confirmation(hp_after, outcome):
    s = _new_stats()
    target = _item(530, 450)
    _observe(s, 0, target, pressed=True, reason="jump_pickup", pickup_target=target)
    _observe(s, 1, _item(508, 450))
    _observe(s, 2)  # Occlusion, then the same trajectory reappears.
    _observe(s, 3, _item(464, 450))
    _observe(s, 4, hp=hp_after)
    _observe(s, 5, hp=hp_after, frame=_frame(4))  # A repeat cannot corroborate the HP gain.
    if outcome == "confirmed":
        assert s.summary(None)["items"]["chocolate"]["confirmed"] == 0
    _observe(s, 6, hp=hp_after)
    item = _one_chocolate(s)
    assert item["sightings"] == 3 and item["attempt_s"] == 0
    assert item["reachable_estimate"] and item["outcome"] == outcome


def test_sustained_hp_does_not_confirm_if_item_reappears():
    s = _new_stats()
    _observe(s, 0, _item(486, 450))
    _observe(s, 1, _item(464, 450))
    _observe(s, 2, hp=0.63)
    _observe(s, 3, hp=0.63)
    _observe(s, 4, _item(398, 450), hp=0.63)
    assert _one_chocolate(s)["outcome"] == "missed"


def test_visible_pass_proves_a_miss_but_lost_before_contact_is_unknown():
    s = _new_stats()
    for index, x in enumerate((530, 508, 486, 464, 442, 420, 398)):
        _observe(s, index, _item(x, 355), pressed=True, reason="jump_cliff")
    assert _one_chocolate(s)["reason"] == "passed_unattempted_reachable"

    s = _new_stats()
    _observe(s, 0, _item(530, 355))
    target = _item(508, 355)
    _observe(s, 1, target, reason="jump_pickup", pickup_target=target)  # The request was never sent.
    _observe(s, 2, timestamp=0.4, hp=0.95)
    item = _one_chocolate(s)
    assert item["outcome"] == "unknown" and item["reason"] == "frame_gap"
    assert item["attempt_s"] is None


@pytest.mark.parametrize("competing", [False, True])
def test_rush_corroborates_only_a_unique_blueprint_contact(competing):
    s = _new_stats()
    for index, x in enumerate((508, 486, 464)):
        pickups = [_item(x, 450, "blueprint")]
        if competing:
            pickups.append(_item(x, 478, "blueprint"))
        _observe(s, index, *pickups)
    _observe(s, 3, rush=True, transition=True)
    _observe(s, 4, rush=True)
    _observe(s, 5, rush=True)
    s.interrupt("focus_lost")
    data = s.summary(None)
    assert data["items"]["blueprint"]["confirmed"] == int(not competing)
    assert data["rush"]["observed_entry_count"] == 1
    round_ = data["rush"]["rounds"][0]
    assert round_["start_s"] == 0.16 and round_["end_s"] is None
    assert round_["unknown_reason"] == "focus_lost"


def _fake_rows(png: bytes) -> list[tuple[int, str]]:
    from coinrush.bot.rush_stats import _TILE_H

    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    rows = []
    for row in range(image.shape[0] // _TILE_H):
        scale = 2 + row % 2
        y = row * _TILE_H + 11 + 5 * scale
        x = 75 + row % 3 * 30 + 9 * scale
        count = int(image[y, x]) // 2 - 15
        rows.append((row * _TILE_H + 30, f"$ {count}"))
    return rows


@pytest.mark.parametrize("change_on_boundary", [False, True])
def test_rush_delta_uses_separate_stable_hud_boundaries(change_on_boundary):
    stats = RushStats()
    for i in range(3):
        stats.observe(i * 0.04, False, False, _frame(i))
    stats.observe(0.12, True, True, _frame(3))
    for i in range(4, 8):
        stats.observe(i * 0.04, True, False, _frame(i, 11 if change_on_boundary else 10, 20))
    for i in range(8, 12):
        stats.observe(i * 0.04, True, False, _frame(i, 21, 23))
    stats.observe(0.48, False, True, _frame(12))
    for i in range(13, 16):
        stats.observe(i * 0.04, False, False, _frame(i, 21, 23))
    result = stats.summary(_fake_rows)
    assert result["observed_entry_count"] == 1
    round_ = result["rounds"][0]
    assert round_["entry_window_s"] == [0.08, 0.16]
    assert round_["exit_window_s"] == [0.44, 0.52]
    assert round_["duration_s"] == 0.36
    if change_on_boundary:
        assert round_["delta"] is None and round_["unknown_reason"] == "boundary_counts_changed"
    else:
        assert round_["delta"] == {"gold": 11, "silver": 3, "coin_point": 25}
        assert round_["unknown_reason"] is None
    stats.discard_images()
    assert stats.summary(_fake_rows)["rounds"][0]["unknown_reason"] == "hud_worker_busy"


def _glyph_frame(index: int, gold: str, silver: str, *, clipped: bool = False) -> np.ndarray:
    canvas = _frame(index)
    canvas[25:42, 601:728] = 255
    for x, digits in ((605, gold), (689, silver)):
        for digit in digits:
            cv2.putText(canvas, digit, (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1)
            x += 6 if digit == "1" else 8
    if clipped:
        canvas[30:39, 641:650] = 20
    return canvas


@pytest.mark.parametrize(
    ("first_gold", "rush_gold", "ocr_overrides", "clipped", "expected"),
    [
        pytest.param("1718", "1718", {2: ("1718", "171B"), 3: ("171", "17")}, False, None, id="neighbor"),
        pytest.param("1718", "1719", {3: ("1718", "1718")}, False, "boundary_hud_unreadable", id="glyph-change"),
        pytest.param("1718", "1719", {}, False, "boundary_counts_changed", id="direct-conflict"),
        pytest.param("1718", "1718", dict.fromkeys(range(6), ("718", "718")), False,
                     "boundary_hud_unreadable", id="missing-leading-digit"),
        pytest.param("1718", "1718", dict.fromkeys(range(6), ("171B", "171B")), False,
                     "boundary_hud_unreadable", id="letters"),
        pytest.param("1718", "1718", {}, True, "boundary_hud_unreadable", id="clipped"),
        pytest.param("1818", "1718", {}, False, "non_monotonic_hud", id="counter-decreases"),
    ],
)
def test_rush_near_boundary_ocr_requires_matching_complete_digits(first_gold, rush_gold, ocr_overrides, clipped, expected):
    from coinrush.bot.rush_stats import _TILE_H

    stats = RushStats()
    counts = [(first_gold, "637")] + [("1718", "637")] * 2 + [(rush_gold, "637")] * 3 + [("1818", "639")] * 6
    for i, (gold, silver) in enumerate(counts):
        canvas = _glyph_frame(i, gold, silver, clipped=clipped and i == 3)
        stats.observe(i * 0.04, 3 <= i < 9, False, canvas)

    def read_rows(_png: bytes) -> list[tuple[int, str]]:
        return [
            ((i * 4 + tile) * _TILE_H + 30, f"$ {token}")
            for i, (gold, silver) in enumerate(counts)
            for tile, token in enumerate((*ocr_overrides.get(i, (gold, gold)), silver, silver))
        ]

    round_ = stats.summary(read_rows)["rounds"][0]
    assert round_["unknown_reason"] == expected
    if expected is None:
        assert round_["entry_hud"] == {"gold": 1718, "silver": 637}
        assert round_["delta"] == {"gold": 100, "silver": 2, "coin_point": 202}
    else:
        assert round_["delta"] is None


def test_duplicate_flash_and_slow_frames_do_not_bridge_an_episode():
    s = _new_stats()
    _observe(s, 0)
    _observe(s, 1)
    _observe(s, 2, rush=True)
    _observe(s, 3, rush=True, frame=_frame(2))
    assert s.rush.entry_count == 0
    _observe(s, 4, rush=True)
    _observe(s, 5, rush=True, timestamp=1)
    _observe(s, 6, rush=True, timestamp=1.04)
    _observe(s, 7, timestamp=1.08)
    _observe(s, 8, timestamp=1.12)
    s.interrupt("stopped")
    data = s.summary(None)
    assert data["duplicate_frames"] == 1
    assert data["rush"]["observed_entry_count"] == 1
    first, resumed = data["rush"]["rounds"]
    assert first["end_s"] is None and first["unknown_reason"] == "frame_gap"
    assert resumed["start_s"] is None and resumed["end_s"] == 1.08


def test_report_keeps_history_and_partial_observations_out_of_score_counts(tmp_path: Path, capsys):
    recorded = _new_stats().summary(None)
    for suffix, stats, events in (
        ("1", {"rush_entries": 3}, [{"kind": "rush_entry", "run_t": 4.5}, {"kind": "rush_entry", "run_t": "bad"}]),
        ("2", {"pickup_evidence": recorded}, []),
    ):
        run_dir = tmp_path / "runs" / f"run-{suffix}"
        run_dir.mkdir(parents=True)
        (run_dir / "meta.json").write_text(json.dumps({"run_stats": stats, "events": events}), encoding="utf-8")
    with (tmp_path / "runs.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["timestamp", "run_dir", "coin_point"])
        writer.writerows([["1", "runs/run-1", 9000], ["2", "runs/run-2", 10000]])
    save_pickup_observation(tmp_path, "focus_lost", recorded)
    assert "pickup_evidence" not in summarize_runs(tmp_path)["records"][0]
    assert cli.main(["run-report", "--pickups", "--json", "--recordings-dir", str(tmp_path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["count"] == 2 and len(data["unfinished_pickup_observations"]) == 1
    historical, new = [r["pickup_evidence"] for r in data["records"]]
    assert historical["items"] is None and historical["rush"]["reported_entry_count"] == 3
    assert historical["rush"]["rounds"] == [
        {"start_s": 4.5, "end_s": None, "duration_s": None, "delta": None, "unknown_reason": "historical_entry_only"},
    ]
    assert new == recorded
    assert cli.main(["run-report", "--pickups", "--recordings-dir", str(tmp_path)]) == 0
    assert "金币点未知" in capsys.readouterr().out
