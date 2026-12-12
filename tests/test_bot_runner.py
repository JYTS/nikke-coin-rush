from __future__ import annotations

import random
import threading

import cv2
import numpy as np
import pytest

import coinrush.capture as capture_mod
from coinrush.bot import BotConfig, BotPolicy, PerceptionTracker
from coinrush.bot.runner import BotRunner
from coinrush.capture import Capture, VirtualScreen
from coinrush.config import AppConfig, HumanizerConfig
from coinrush.hotkeys import HotkeyListener
from coinrush.humanizer import Humanizer
from coinrush.input import KeyController
from coinrush.window import Rect, WindowInfo
from tests.test_vision import _blank_frame, _draw_floor, _draw_hud, _draw_player


class FakeKeyBackend:
    def __init__(self) -> None:
        self.events: list[tuple[int, bool]] = []

    def send(self, scancode: int, up: bool) -> bool:
        self.events.append((scancode, up))
        return True


class FakeCapture:
    def __init__(self, frames: list[np.ndarray | None]) -> None:
        self._frames = frames
        self._idx = 0
        self.closed = False

    def grab_playfield_canvas(
        self,
        client_rect: Rect,
        x1: int,
        x2: int,
        out_w: int = 1280,
        out_h: int = 720,
    ) -> np.ndarray | None:
        if self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
            return f
        return self._frames[-1] if self._frames else None

    def close_thread(self) -> None:
        self.closed = True


class FakeWindowProvider:
    def __init__(self, wins: list[WindowInfo | None], fg_fn) -> None:
        self._wins = wins
        self._idx = 0
        self._fg_fn = fg_fn

    def find_window(self) -> WindowInfo | None:
        if self._idx < len(self._wins):
            w = self._wins[self._idx]
            self._idx += 1
            return w
        return self._wins[-1]

    def is_foreground(self, hwnd: int) -> bool:
        return self._fg_fn(hwnd)


def _win(hwnd: int = 0x100) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        pid=100,
        exe="nikke.exe",
        title="NIKKE",
        cls="UnityWndClass",
        visible=True,
        minimized=False,
        client_rect_screen=Rect(0, 0, 1280, 720),
    )


def _jump_frame() -> np.ndarray:
    f = _blank_frame()
    _draw_hud(f, hp_frac=0.8)
    _draw_floor(f, [(372, 908)])
    _draw_player(f, cx=445, cy=528, with_eyes=True, shield=False)
    cv2.rectangle(f, (500, 530), (545, 560), (25, 30, 210), -1)  # table at +55px -> triggers jump
    return f


def _settle_frame() -> np.ndarray:
    f = _blank_frame()
    cv2.rectangle(f, (480, 150), (800, 620), (245, 245, 245), -1)
    return f


def test_grab_playfield_canvas_partial_clip_preserves_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = Capture()
    monkeypatch.setattr(
        capture_mod,
        "get_virtual_screen",
        lambda: VirtualScreen(left=0, top=0, width=1920, height=1080),
    )

    class _FakeSct:
        def __init__(self) -> None:
            self.last_mon = None

        def grab(self, mon):
            self.last_mon = mon
            # Return solid green BGRA of requested monitor size
            arr = np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)
            arr[:, :, 1] = 200
            return arr

        def close(self) -> None:
            pass

    sct = _FakeSct()
    monkeypatch.setattr(cap, "_get_sct", lambda: sct)

    # 1883x1059 window starting at top=31 -> bottom=1090 (10px below 1080 virtual screen!)
    client = Rect(0, 31, 1883, 1090)
    canvas = cap.grab_playfield_canvas(client, x1=368, x2=912, out_w=1280, out_h=720)
    assert canvas is not None
    assert canvas.shape == (720, 1280, 3)
    assert sct.last_mon is not None
    assert sct.last_mon["height"] == 1049  # clipped 10px at bottom
    # Bottom ~7px of playfield must stay zeroed (un-stretched), while y=0..700 has green
    assert int(canvas[360, 640, 1]) == 200
    assert int(canvas[718, 640, 1]) == 0
    # Sidebars remain black
    assert int(canvas[360, 100, 1]) == 0


def test_runner_releases_keys_on_settlement_focus_loss_and_canvas_none() -> None:
    cfg = AppConfig()
    cfg.bot = BotConfig(target_fps=120, enable_human_jitter=False)
    active_hwnd = [0x100]
    fg = [True]

    hk = HotkeyListener("f8", "f9")
    hk._active = True  # active

    backend = FakeKeyBackend()
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: active_hwnd[0] != 0 and fg[0],
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )

    from coinrush.vision.detector import VisionDetector

    # Sequence: jump frame (presses SPACE), then settlement frame (releases SPACE), then None
    frames: list[np.ndarray | None] = [_jump_frame(), _settle_frame(), _jump_frame(), None]
    cap = FakeCapture(frames)
    wp = FakeWindowProvider([_win(0x100)], lambda h: fg[0] and h == 0x100)

    runner = BotRunner(
        capture_source=cap,
        window_provider=wp,
        key_controller=ctrl,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=active_hwnd,
    )

    def _stop_soon() -> None:
        import time

        time.sleep(0.12)
        hk.stop_event.set()

    t = threading.Thread(target=_stop_soon, daemon=True)
    t.start()
    rc = runner.run()
    t.join(timeout=2.0)

    assert rc == 0
    assert cap.closed is True
    assert ctrl.pressed_keys == set()
    # Must have emitted at least one down (False) followed by up (True)
    assert any(up is False for _, up in backend.events)
    assert backend.events[-1][1] is True


def test_runner_updates_active_hwnd_when_window_recreated() -> None:
    cfg = AppConfig()
    cfg.bot = BotConfig(target_fps=120, enable_human_jitter=False)
    active_hwnd = [0x100]

    hk = HotkeyListener("f8", "f9")
    hk._active = True

    backend = FakeKeyBackend()
    # Foreground hwnd is 0x200 (the new window!), NOT 0x100
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: active_hwnd[0] == 0x200,
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )

    from coinrush.vision.detector import VisionDetector

    runner = BotRunner(
        capture_source=FakeCapture([_jump_frame()]),
        window_provider=FakeWindowProvider([_win(0x200)], lambda h: h == 0x200),
        key_controller=ctrl,
        detector=VisionDetector(cfg.vision),
        tracker=PerceptionTracker(cfg.bot, cfg.vision),
        policy=BotPolicy(cfg.bot, ref_player_x=cfg.vision.ref_player_x, rng=random.Random(0)),
        hotkeys=hk,
        cfg=cfg,
        active_hwnd_box=active_hwnd,
    )

    def _stop_soon() -> None:
        import time

        time.sleep(0.08)
        hk.stop_event.set()

    t = threading.Thread(target=_stop_soon, daemon=True)
    t.start()
    runner.run()
    t.join(timeout=2.0)

    assert active_hwnd[0] == 0x200
    assert any(up is False for _, up in backend.events)
    assert ctrl.pressed_keys == set()
