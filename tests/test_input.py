from __future__ import annotations

import ctypes
import random
from unittest.mock import MagicMock

import pytest

from coinrush.config import HumanizerConfig
from coinrush.humanizer import Humanizer
from coinrush.input import (
    _INPUT,
    _KEYEVENTF_KEYUP,
    _KEYEVENTF_SCANCODE,
    SCANCODES,
    KeyController,
    SendInputKeyBackend,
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
