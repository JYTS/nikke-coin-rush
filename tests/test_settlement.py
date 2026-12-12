from __future__ import annotations

import cv2
import numpy as np
import pytest

from coinrush.vision.settlement import (
    build_ocr_strip,
    is_settlement_ready,
    parse_ocr_lines,
    read_settlement,
)


def test_is_settlement_ready_detects_orange_restart_button() -> None:
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    assert is_settlement_ready(frame) is False

    # Draw orange button in x=640..790, y=600..670 (BGR ~ (20, 140, 245))
    cv2.rectangle(frame, (650, 610), (770, 655), (20, 140, 245), -1)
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
