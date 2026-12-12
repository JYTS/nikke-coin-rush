from __future__ import annotations

from pynput import keyboard

from coinrush.hotkeys import HotkeyListener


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
