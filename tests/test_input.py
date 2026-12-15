from __future__ import annotations

import ctypes
import random
from threading import Event, Thread
from unittest.mock import MagicMock

import pytest

from coinrush.config import HumanizerConfig
from coinrush.humanizer import Humanizer
from coinrush.input import (
    _INPUT,
    _KEYEVENTF_KEYUP,
    _KEYEVENTF_SCANCODE,
    _MOUSEEVENTF_LEFTDOWN,
    _MOUSEEVENTF_LEFTUP,
    SCANCODES,
    KeyController,
    SendInputKeyBackend,
    SendInputMouseBackend,
)


class FakeKeyBackend:
    def __init__(self, succeed: bool = True) -> None:
        self.succeed = succeed
        self.events: list[tuple[int, bool]] = []

    def send(self, scancode: int, up: bool) -> bool:
        self.events.append((scancode, up))
        return self.succeed


def _make_ctrl(fg: list[bool], succeed: bool = True) -> tuple[KeyController, FakeKeyBackend]:
    backend = FakeKeyBackend(succeed=succeed)
    hum = Humanizer(HumanizerConfig(enabled=False, tap_mean_ms=50.0), rng=random.Random(0))
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: fg[0],
        humanizer=hum,
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )
    return ctrl, backend


def test_down_refused_when_not_foreground() -> None:
    fg = [False]
    ctrl, backend = _make_ctrl(fg)
    assert ctrl.down("space") is False
    assert backend.events == []
    assert ctrl.pressed_keys == set()


def test_down_then_focus_lost_release_all_still_emits_up() -> None:
    fg = [True]
    ctrl, backend = _make_ctrl(fg)
    assert ctrl.down("space") is True
    assert ctrl.pressed_keys == {"space"}

    fg[0] = False
    ctrl.release_all()
    assert backend.events == [
        (SCANCODES["space"], False),
        (SCANCODES["space"], True),
    ]
    assert ctrl.pressed_keys == set()


def test_interrupt_after_native_keyboard_acceptance_is_released(monkeypatch) -> None:
    foreground = [True]
    ctrl, backend = _make_ctrl(foreground)
    send = backend.send

    def interrupt_after_send(scancode, up):
        accepted = send(scancode, up)
        if not up:
            foreground[0] = False
            raise KeyboardInterrupt
        return accepted

    monkeypatch.setattr(backend, "send", interrupt_after_send)
    with pytest.raises(KeyboardInterrupt):
        ctrl.down("space")
    assert ctrl.release_all()
    assert backend.events == [(SCANCODES["space"], False), (SCANCODES["space"], True)]


def test_up_always_sent_even_when_not_foreground() -> None:
    fg = [False]
    ctrl, backend = _make_ctrl(fg)
    assert ctrl.up("space") is True
    assert backend.events == [(SCANCODES["space"], True)]


def test_tap_and_hold_emit_down_then_up_even_if_focus_lost_mid_hold() -> None:
    fg = [True]
    backend = FakeKeyBackend()
    hum = Humanizer(HumanizerConfig(enabled=False, tap_mean_ms=50.0), rng=random.Random(0))

    def lose_focus_sleep(_s: float) -> None:
        fg[0] = False

    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: fg[0],
        humanizer=hum,
        sleep_fn=lose_focus_sleep,
        register_atexit=False,
    )
    dur = ctrl.hold(0.3, "space")
    assert dur is not None
    assert backend.events == [
        (SCANCODES["space"], False),
        (SCANCODES["space"], True),
    ]
    assert ctrl.pressed_keys == set()


def test_send_failure_does_not_mark_pressed() -> None:
    fg = [True]
    ctrl, _backend = _make_ctrl(fg, succeed=False)
    assert ctrl.down("space") is False
    assert ctrl.pressed_keys == set()


def test_tap_with_reaction_and_exception_cleanup() -> None:
    fg = [True]
    backend = FakeKeyBackend()
    sleeps: list[float] = []
    hum = Humanizer(
        HumanizerConfig(
            enabled=True,
            reaction_mean_ms=50.0,
            reaction_sd_ms=0.0,
            reaction_min_ms=50.0,
            reaction_max_ms=50.0,
            tap_mean_ms=70.0,
            tap_sd_ms=0.0,
            tap_min_ms=70.0,
            tap_max_ms=70.0,
        ),
        rng=random.Random(0),
    )
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: fg[0],
        humanizer=hum,
        sleep_fn=sleeps.append,
        register_atexit=False,
    )
    dur = ctrl.tap("space", use_reaction=True)
    assert dur is not None
    assert sleeps == [pytest.approx(0.05), pytest.approx(0.07)]
    assert backend.events == [(SCANCODES["space"], False), (SCANCODES["space"], True)]

    # Exception during sleep must still release key
    def boom_sleep(_s: float) -> None:
        raise RuntimeError("interrupted")

    ctrl2 = KeyController(
        backend=FakeKeyBackend(),
        is_foreground=lambda: True,
        humanizer=hum,
        sleep_fn=boom_sleep,
        register_atexit=False,
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        ctrl2.tap("space", use_reaction=False)
    assert ctrl2.pressed_keys == set()


def test_up_failure_keeps_tracked_until_release_all_succeeds() -> None:
    fg = [True]
    backend = FakeKeyBackend(succeed=True)
    ctrl = KeyController(
        backend=backend,
        is_foreground=lambda: fg[0],
        humanizer=Humanizer(HumanizerConfig(enabled=False)),
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )
    assert ctrl.down("space") is True
    backend.succeed = False
    assert ctrl.up("space") is False
    assert ctrl.pressed_keys == {"space"}

    backend.succeed = True
    ctrl.release_all()
    assert ctrl.pressed_keys == set()


def test_invalid_key_raises_value_error() -> None:
    ctrl, _ = _make_ctrl([True])
    with pytest.raises(ValueError, match="Unsupported key"):
        ctrl.down("enter")


def test_send_input_struct_size_and_backend_mock() -> None:
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(_INPUT) == 40

    backend = SendInputKeyBackend()
    captured: list[tuple[int, int, int]] = []

    def fake_send_input(count: int, pinputs, cbsize: int) -> int:
        assert count == 1
        assert cbsize == ctypes.sizeof(_INPUT)
        inp = ctypes.cast(pinputs, ctypes.POINTER(_INPUT)).contents
        captured.append((inp.type, inp.union.ki.wScan, inp.union.ki.dwFlags))
        return 1

    backend._user32 = MagicMock()
    backend._user32.SendInput.side_effect = fake_send_input

    assert backend.send(0x39, up=False) is True
    assert backend.send(0x39, up=True) is True
    assert captured == [
        (1, 0x39, _KEYEVENTF_SCANCODE),
        (1, 0x39, _KEYEVENTF_SCANCODE | _KEYEVENTF_KEYUP),
    ]

    backend._user32.SendInput.side_effect = lambda *_args: 0
    assert backend.send(0x39, up=False) is False


class FakeMouseBackend:
    def __init__(self, move_ok: bool = True, btn_ok: bool = True) -> None:
        self.move_ok = move_ok
        self.btn_ok = btn_ok
        self.moves: list[tuple[int, int]] = []
        self.buttons: list[bool] = []

    def move(self, x: int, y: int) -> bool:
        self.moves.append((x, y))
        return self.move_ok

    def left_button(self, up: bool) -> bool:
        self.buttons.append(up)
        return self.btn_ok


def test_interrupt_after_native_mouse_acceptance_is_released(monkeypatch) -> None:
    foreground = [True]
    mouse = FakeMouseBackend()
    ctrl = KeyController(
        FakeKeyBackend(), lambda: foreground[0], Humanizer(HumanizerConfig(enabled=False)),
        register_atexit=False, mouse_backend=mouse,
    )
    left_button = mouse.left_button

    def interrupt_after_send(up):
        accepted = left_button(up)
        if not up:
            foreground[0] = False
            raise KeyboardInterrupt
        return accepted

    monkeypatch.setattr(mouse, "left_button", interrupt_after_send)
    with pytest.raises(KeyboardInterrupt):
        ctrl.click_screen(715, 633)
    assert mouse.buttons == [False, True]
    assert ctrl.release_all()
    assert mouse.buttons == [False, True]


def test_slow_post_move_authorization_does_not_hold_release_lock() -> None:
    checking, finish_check, released = Event(), Event(), Event()
    key, mouse = FakeKeyBackend(), FakeMouseBackend()
    results = []

    def authorize_press(point):
        if point is None:
            return True
        checking.set()
        finish_check.wait(2.0)
        return False

    ctrl = KeyController(
        key, lambda: True, Humanizer(HumanizerConfig(enabled=False)), register_atexit=False,
        mouse_backend=mouse, authorize_press=authorize_press,
    )
    assert ctrl.down("space")
    clicking = Thread(target=lambda: results.append(ctrl.click_screen(715, 633)), daemon=True)

    def release():
        ctrl.release_all()
        released.set()

    releasing = Thread(target=release, daemon=True)
    clicking.start()
    try:
        assert checking.wait(0.5)
        releasing.start()
        assert released.wait(0.5)
        assert key.events == [(SCANCODES["space"], False), (SCANCODES["space"], True)]
    finally:
        finish_check.set()
        clicking.join(timeout=0.5)
        if releasing.ident is not None:
            releasing.join(timeout=0.5)
    assert results == [False]
    assert mouse.buttons == []


def test_final_cursor_check_catches_movement_during_window_check() -> None:
    mouse = FakeMouseBackend()
    cursor = [(715, 633)]
    authorized = Event()

    def authorize(point):
        if cursor[0] == point:
            authorized.set()
            return True
        return False

    def check_window():
        if authorized.is_set():
            cursor[0] = (730, 635)
        return True

    ctrl = KeyController(
        FakeKeyBackend(), check_window, Humanizer(HumanizerConfig(enabled=False)),
        register_atexit=False, mouse_backend=mouse, authorize_press=authorize,
        confirm_cursor=lambda x, y: cursor[0] == (x, y),
    )
    assert not ctrl.click_screen(715, 633)
    assert authorized.is_set()
    assert mouse.moves == [(715, 633)]
    assert mouse.buttons == []


def test_click_screen_foreground_short_circuit_and_unconditional_release() -> None:
    fg = [False]
    mb = FakeMouseBackend()
    hum = Humanizer(HumanizerConfig(enabled=False))

    # No mouse backend -> False
    ctrl_no_m = KeyController(FakeKeyBackend(), lambda: True, hum, sleep_fn=lambda _s: None, register_atexit=False)
    assert ctrl_no_m.click_screen(100, 200) is False

    # Not foreground -> refused
    ctrl = KeyController(
        FakeKeyBackend(), lambda: fg[0], hum, sleep_fn=lambda _s: None, register_atexit=False, mouse_backend=mb
    )
    assert ctrl.click_screen(100, 200) is False
    assert mb.moves == [] and mb.buttons == []

    # Move failure short-circuits before left_button(up=False)
    fg[0] = True
    mb.move_ok = False
    assert ctrl.click_screen(100, 200) is False
    assert mb.buttons == []

    # Focus lost mid-click -> left_button(up=True) still fires unconditionally
    mb.move_ok = True

    def _lose_fg(_s: float) -> None:
        fg[0] = False

    ctrl_fg = KeyController(
        FakeKeyBackend(), lambda: fg[0], hum, sleep_fn=_lose_fg, register_atexit=False, mouse_backend=mb
    )
    assert ctrl_fg.click_screen(715, 633, hold_s=0.05) is True
    assert mb.moves[-1] == (715, 633)
    assert mb.buttons == [False, True]

    # Failed mouse-up is retained and released on release_all()
    fg[0] = True
    mb2 = FakeMouseBackend()
    ctrl2 = KeyController(
        FakeKeyBackend(),
        lambda: fg[0],
        hum,
        sleep_fn=lambda _s: setattr(mb2, "btn_ok", False),
        register_atexit=False,
        mouse_backend=mb2,
    )
    assert ctrl2.click_screen(10, 20, hold_s=0.05) is True
    assert ctrl2._mouse_left_down is True
    mb2.btn_ok = True
    ctrl2.release_all()
    assert ctrl2._mouse_left_down is False
    assert mb2.buttons[-1] is True


def test_send_input_mouse_backend_mock() -> None:
    mb = SendInputMouseBackend()
    captured: list[tuple[int, int]] = []

    def fake_send_input(count: int, pinputs, cbsize: int) -> int:
        assert count == 1 and cbsize == ctypes.sizeof(_INPUT)
        inp = ctypes.cast(pinputs, ctypes.POINTER(_INPUT)).contents
        captured.append((inp.type, inp.union.mi.dwFlags))
        return 1

    mb._user32 = MagicMock()
    mb._user32.SetCursorPos.return_value = 1
    mb._user32.SendInput.side_effect = fake_send_input

    assert mb.move(500, 600) is True
    assert mb.left_button(up=False) is True
    assert mb.left_button(up=True) is True
    assert captured == [(0, _MOUSEEVENTF_LEFTDOWN), (0, _MOUSEEVENTF_LEFTUP)]
