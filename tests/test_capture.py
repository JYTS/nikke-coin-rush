from __future__ import annotations

import logging

import numpy as np
import pytest
from mss.exception import ScreenShotError

import coinrush.capture as capture_mod
from coinrush.capture import (
    Capture,
    VirtualScreen,
    aspect_differs,
    client_to_norm,
    clip_rect_to_virtual_screen,
    is_near_uniform,
    norm_to_client,
    normalize_frame,
)
from coinrush.window import Rect


def test_coordinate_round_trip() -> None:
    nx, ny = client_to_norm(960, 540, client_w=1920, client_h=1080)
    assert nx == pytest.approx(640.0)
    assert ny == pytest.approx(360.0)

    cx, cy = norm_to_client(nx, ny, client_w=1920, client_h=1080)
    assert cx == pytest.approx(960.0)
    assert cy == pytest.approx(540.0)


def test_normalize_frame_shape() -> None:
    src = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out = normalize_frame(src, 1280, 720)
    assert out.shape == (720, 1280, 3)


def test_is_near_uniform() -> None:
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    assert is_near_uniform(black) is True

    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, size=(100, 100, 3), dtype=np.uint8)
    assert is_near_uniform(noisy) is False


def test_clip_rect_to_virtual_screen() -> None:
    vs = VirtualScreen(left=-1920, top=0, width=3840, height=1080)
    clipped, was_clipped = clip_rect_to_virtual_screen(Rect(-2000, -50, -1000, 500), vs)
    assert was_clipped is True
    assert clipped == Rect(-1920, 0, -1000, 500)

    inside, was_clipped_inside = clip_rect_to_virtual_screen(Rect(0, 0, 1280, 720), vs)
    assert was_clipped_inside is False
    assert inside == Rect(0, 0, 1280, 720)

    offscreen, was_clipped_off = clip_rect_to_virtual_screen(Rect(3000, 0, 4000, 500), vs)
    assert was_clipped_off is True
    assert offscreen is None


def test_aspect_differs() -> None:
    assert aspect_differs(1920, 1080) is False
    assert aspect_differs(1600, 900) is False
    assert aspect_differs(1280, 1024) is True


def test_coordinate_helpers_reject_non_positive_dims() -> None:
    with pytest.raises(ValueError):
        client_to_norm(10, 10, client_w=0, client_h=720)
    with pytest.raises(ValueError):
        client_to_norm(10, 10, client_w=1280, client_h=720, out_w=0)
    with pytest.raises(ValueError):
        norm_to_client(10, 10, client_w=0, client_h=720)
    with pytest.raises(ValueError):
        norm_to_client(10, 10, client_w=1280, client_h=720, out_h=-1)


def test_capture_grab_zero_offscreen_and_screenshot_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = Capture()
    assert cap.grab(Rect(0, 0, 0, 100)) is None

    monkeypatch.setattr(
        capture_mod,
        "get_virtual_screen",
        lambda: VirtualScreen(left=0, top=0, width=1920, height=1080),
    )
    assert cap.grab(Rect(3000, 0, 4000, 500)) is None

    class _FailingSct:
        def grab(self, _mon):
            raise ScreenShotError("desktop switch")

        def close(self) -> None:
            pass

    monkeypatch.setattr(cap, "_get_sct", lambda: _FailingSct())
    assert cap.grab(Rect(0, 0, 640, 360)) is None


def test_capture_normalize_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    cap = Capture()
    odd = np.zeros((1024, 1280, 3), dtype=np.uint8)
    with caplog.at_level(logging.WARNING, logger="coinrush.capture"):
        out1 = cap.normalize(odd, 1280, 720)
        out2 = cap.normalize(odd, 1280, 720)
    assert out1.shape == (720, 1280, 3)
    assert out2.shape == (720, 1280, 3)
    assert len([r for r in caplog.records if "纵横比" in r.message]) == 1
