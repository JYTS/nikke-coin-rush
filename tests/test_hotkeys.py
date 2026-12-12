from __future__ import annotations

import threading

import pytest
from pynput import keyboard

from coinrush.hotkeys import HotkeyListener, parse_hotkey


def test_hotkey_ignores_injected_and_autorepeat() -> None:
    toggles: list[bool] = []
    stops: list[bool] = []
    hk = HotkeyListener(
        toggle_key="f8",
        stop_key="f9",
        on_toggle=toggles.append,
        on_stop=lambda: stops.append(True),
    )

    # Injected F8 must be ignored
    hk.handle_key_event(keyboard.Key.f8, pressed=True, injected=True)
    assert hk.is_active is False
    assert not hk.toggle_event.is_set()

    # Physical F8 press + auto-repeat press toggles only once
    hk.handle_key_event(keyboard.Key.f8, pressed=True, injected=False)
    hk.handle_key_event(keyboard.Key.f8, pressed=True, injected=False)
    assert hk.is_active is True
    assert toggles == [True]

    # Release and press again toggles back to False
    hk.handle_key_event(keyboard.Key.f8, pressed=False, injected=False)
    hk.handle_key_event(keyboard.Key.f8, pressed=True, injected=False)
    assert hk.is_active is False
    assert toggles == [True, False]

    # Injected F9 ignored; physical F9 triggers stop_event
    hk.handle_key_event(keyboard.Key.f9, pressed=True, injected=True)
    assert not hk.stop_event.is_set()
    hk.handle_key_event(keyboard.Key.f9, pressed=True, injected=False)
    assert hk.stop_event.is_set()
    assert stops == [True]


def test_parse_hotkey_and_keycode_case_insensitive() -> None:
    assert parse_hotkey("F8") == keyboard.Key.f8
    assert parse_hotkey("space") == keyboard.Key.space
    assert parse_hotkey("a") == keyboard.KeyCode.from_char("a")

    with pytest.raises(ValueError):
        parse_hotkey("")
    with pytest.raises(ValueError):
        parse_hotkey("name")
    with pytest.raises(ValueError):
        parse_hotkey("mro")
    with pytest.raises(ValueError):
        parse_hotkey("unknown_key")

    hk = HotkeyListener(toggle_key="a", stop_key="b")
    hk._on_press(keyboard.KeyCode.from_char("A"), injected=False)
    assert hk.is_active is True
    hk._on_release(keyboard.KeyCode.from_char("A"), injected=False)
    hk._on_press(keyboard.KeyCode.from_char("B"), injected=False)
    assert hk.stop_event.is_set()


def test_hotkey_listener_quick_start_stop_and_same_thread_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with HotkeyListener(toggle_key="f8", stop_key="f9") as hk:
        assert hk._listener is not None

    # Stopping from inside a callback running on the listener thread must not raise RuntimeError
    hk2 = HotkeyListener(toggle_key="f8", stop_key="f9")
    stopped = False

    class _SelfThreadFake(threading.Thread):
        def stop(self) -> None:
            nonlocal stopped
            stopped = True

        def join(self, timeout: float | None = None) -> None:
            raise AssertionError("join() must not be called when current_thread() is listener")

    dummy = _SelfThreadFake()
    hk2._listener = dummy  # type: ignore[assignment]
    monkeypatch.setattr(threading, "current_thread", lambda: dummy)
    hk2.stop()
    assert stopped is True
