from __future__ import annotations

import subprocess

import cv2
import numpy as np
import pytest

from coinrush.vision.settlement import (
    WinRtOcrBackend,
    _ocr_rows,
    _retry_ocr_rows,
    build_ocr_strip,
    is_settlement_ready,
    parse_ocr_lines,
    read_settlement,
)


def test_is_settlement_ready_detects_orange_restart_button() -> None:
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    assert is_settlement_ready(frame) is False

    # Bright golden/orange speed-line flash across bottom WITHOUT dark '返回' button must return False
    flash = np.full((720, 1280, 3), 30, dtype=np.uint8)
    cv2.rectangle(flash, (368, 120), (912, 700), (30, 165, 250), -1)
    assert is_settlement_ready(flash) is False

    # Blank white settlement card with orange halftone border & dark bottom (no black score rows yet) -> False
    blank_card = np.full((720, 1280, 3), 240, dtype=np.uint8)
    cv2.rectangle(blank_card, (650, 610), (770, 655), (20, 140, 245), -1)
    cv2.rectangle(blank_card, (510, 618), (625, 656), (50, 50, 50), -1)
    assert is_settlement_ready(blank_card) is False

    # Premature settlement card: DISTANCE/COIN POINT + orange halftone corner & card border (y>=645)
    # without faded-in '返回' interior, dark TOTAL SCORE banner, or yellow score digits -> False
    premature = np.full((720, 1280, 3), 240, dtype=np.uint8)
    cv2.rectangle(premature, (500, 395), (780, 458), (15, 15, 15), -1)
    cv2.rectangle(premature, (680, 635), (790, 668), (20, 140, 245), -1)  # orange corner dots
    cv2.rectangle(premature, (480, 646), (800, 660), (15, 15, 15), -1)    # bottom card border
    assert is_settlement_ready(premature) is False

    # Partial fade: TOTAL SCORE dark banner present, yellow digits still 0 -> False
    cv2.rectangle(frame, (650, 610), (770, 655), (20, 140, 245), -1)
    cv2.rectangle(frame, (510, 618), (625, 656), (50, 50, 50), -1)
    cv2.rectangle(frame, (500, 395), (780, 458), (15, 15, 15), -1)
    cv2.rectangle(frame, (500, 470), (780, 488), (20, 20, 20), -1)
    assert is_settlement_ready(frame) is False

    # Full settlement: add yellow TOTAL SCORE digits -> True
    cv2.rectangle(frame, (580, 496), (690, 518), (30, 220, 245), -1)
    assert is_settlement_ready(frame) is True


def test_is_settlement_ready_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError):
        is_settlement_ready(np.zeros((480, 640, 3), dtype=np.uint8))


def test_parse_ocr_lines_handles_confusables_and_truncates_unit_suffix() -> None:
    res = parse_ocr_lines(["DIST 908米", "COIN 1456", "SCORE 120520"])
    assert res.distance_m == 908
    assert res.coin_point == 1456
    assert res.total_score == 120520

    # Confusable 'H' in SCORE and 'S'/'B' in DIST; '米A' suffix after unit must be ignored!
    res2 = parse_ocr_lines(["DIST 658 米A", "COIN B77", "SCORE H 7870", "garbage line"])
    assert res2.distance_m == 658
    assert res2.coin_point == 877
    assert res2.total_score == 47870

    res_empty = parse_ocr_lines(["no numbers"])
    assert res_empty.distance_m is None
    assert res_empty.coin_point is None
    assert res_empty.total_score is None


def test_build_ocr_strip_and_read_settlement_with_fake_backend() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    strip = build_ocr_strip(frame)
    assert strip.ndim == 2
    assert strip.dtype == np.uint8

    class FakeOcrBackend:
        def __init__(self) -> None:
            self.called_with_png = False

        def recognize_png(self, png_bytes: bytes) -> list[str]:
            self.called_with_png = png_bytes.startswith(b"\x89PNG")
            return ["DIST 397*", "COIN 442", "SCORE H 7870"]

    backend = FakeOcrBackend()
    res = read_settlement(frame, backend=backend)
    assert backend.called_with_png is True
    assert res.distance_m == 397
    assert res.coin_point == 442
    assert res.total_score == 47870


def test_parse_ocr_lines_unanchored_positional_and_winrt_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    res = parse_ocr_lines(["908", "1456", "SCORE 120520"])
    assert (res.distance_m, res.coin_point, res.total_score) == (908, 1456, 120520)

    res3 = parse_ocr_lines(["397", "442", "47870"])
    assert (res3.distance_m, res3.coin_point, res3.total_score) == (397, 442, 47870)

    # Multi-view SCORE disambiguation + 'Y' -> '4' mapping + empty 'SCORE ' guard
    res_mv = parse_ocr_lines(["402", "451", "SCORE ", "SCORE 98915", "SCORE H8Y15"])
    assert (res_mv.distance_m, res_mv.coin_point, res_mv.total_score) == (402, 451, 48415)

    # A plausible digit substitution is still unsupported by these OCR readings.
    res_94 = parse_ocr_lines(["3191", "5371", "SCORE 929755", "SCORE 929755"])
    assert res_94.total_score == 929755
    assert res_94.confidence == "review"

    # Keep the parsed score in the review record when a field is missing.
    res_nc = parse_ocr_lines(["1012", "SCORE )362'-15", "SCORE 136295"])
    assert res_nc.total_score == 136295

    # Fallback to first valid SCORE candidate when distance/coin are missing
    res_fb = parse_ocr_lines(["SCORE 12345", "SCORE 67890"])
    assert res_fb.total_score == 12345

    backend = WinRtOcrBackend(timeout_s=0.5)

    def _raise_timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="powershell", timeout=0.5)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    assert backend.recognize_png(b"png") == []

    def _raise_oserror(*_args, **_kwargs):
        raise OSError("not found")

    monkeypatch.setattr(subprocess, "run", _raise_oserror)
    assert backend.recognize_png(b"png") == []

    class _FailProc:
        returncode = 1
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: _FailProc())
    assert backend.recognize_png(b"png") == []


def test_fails_closed_on_ambiguous_fields_and_unproven_score_repairs() -> None:
    lone = parse_ocr_lines(["3064", "SCORE 245040"])
    assert (lone.distance_m, lone.coin_point, lone.total_score) == (None, None, 245040)
    assert lone.confidence == "review"
    assert "ambiguous_field_rows" in lone.review_reasons

    corrupt = parse_ocr_lines(["998", "1549", "SCORE BOH6S", "SCORE 130%65"])
    assert corrupt.total_score == 80465
    assert corrupt.confidence == "review"
    assert "implausible_total_score" in corrupt.review_reasons

    corrected = parse_ocr_lines(["3191", "5371", "SCORE 929755", "SCORE 929755"])
    assert corrected.total_score == 929755
    assert corrected.raw_values == (3191, 5371, 929755)
    assert corrected.review_reasons == ("implausible_total_score",)
    assert corrected.gold_coins is corrected.silver_coins is None
    assert corrected.confidence == "review"

    disagree = parse_ocr_lines(["1074", "1560", "SCORE 133240", "SCORE 133240", "SCORE 138280"])
    assert "conflicting_score_candidates" in disagree.review_reasons
    assert disagree.confidence == "review"


def test_winrt_coordinates_keep_coin_row_when_distance_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = iter(("194\t3064\n300\tSCORE 245040\n440\t245040\n", ""))

    def recognize(*_args, **_kwargs):
        return subprocess.CompletedProcess("powershell", 0, stdout=next(outputs))

    monkeypatch.setattr(subprocess, "run", recognize)
    result = read_settlement(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert result.raw_lines == ("3064", "SCORE 245040", "245040")
    assert (result.distance_m, result.coin_point, result.total_score) == (None, 3064, 245040)
    assert result.review_reasons == ("missing_distance_m",)


def test_exact_rules_select_unique_ocr_combination_and_preserve_raw() -> None:
    result = parse_ocr_lines([
        "DIST 1360", "DIST 1363", "COIN 2274", "COIN 2273",
        "SCORE 183935", "SCORE 183935", "SCORE 183985",
    ])
    assert result.confidence == "consistent"
    assert (result.distance_m, result.coin_point, result.total_score) == (1363, 2273, 183985)
    assert (result.gold_coins, result.silver_coins) == (908, 457)
    assert result.raw_values == (1360, 2274, 183935)
    assert result.ocr_candidates == ((1360, 1363), (2274, 2273), (183935, 183985))

    disagreement = parse_ocr_lines(["DIST 100", "DIST 102", "COIN 101", "SCORE 12105"])
    assert disagreement.confidence == "review"
    assert disagreement.review_reasons == ("conflicting_distance_or_coin",)
    assert disagreement.gold_coins is disagreement.silver_coins is None


def test_winrt_uses_supplemental_crop_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    starts = np.cumsum([0, *(row.shape[0] for row in _retry_ocr_rows(frame, _ocr_rows(frame)))])
    supplemental = [(5, "3191*"), (6, "SCORE H29755")]
    primary = "194\t5371\n300\tSCORE 929755\n"
    retry = "".join(f"{starts[row] + 5}\t{line}\n" for row, line in supplemental)
    outputs = iter((primary, retry))
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess(
        "powershell", 0, stdout=next(outputs),
    ))

    result = read_settlement(frame)
    assert result.confidence == "consistent"
    assert (result.distance_m, result.coin_point, result.total_score) == (3191, 5371, 429755)
    assert result.raw_values == (3191, 5371, 929755)
    assert (result.gold_coins, result.silver_coins) == (2095, 1181)
    assert next(outputs, None) is None


def test_winrt_keeps_first_pass_when_readings_already_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = iter(("55\t1828\n194\t2513\n300\tSCORE 234885\n",))
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess(
        "powershell", 0, stdout=next(outputs),
    ))

    result = read_settlement(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert result.total_score == 234885
    assert result.confidence == "consistent"
    assert (result.gold_coins, result.silver_coins) == (988, 537)
