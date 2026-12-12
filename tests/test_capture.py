from __future__ import annotations

import numpy as np
import pytest

from coinrush.capture import (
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
