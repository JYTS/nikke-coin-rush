from __future__ import annotations

import random

from coinrush.config import HumanizerConfig
from coinrush.humanizer import Humanizer
from coinrush.input import SCANCODES, KeyController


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
    ctrl, backend = _make_ctrl(fg, succeed=False)
    assert ctrl.down("space") is False
    assert ctrl.pressed_keys == set()
