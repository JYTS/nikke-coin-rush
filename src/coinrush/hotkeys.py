"""Global hotkey listener ignoring injected keys and auto-repeat."""

from __future__ import annotations

import threading
from typing import Callable

from pynput import keyboard


def parse_hotkey(name: str) -> keyboard.Key | keyboard.KeyCode:
    """Convert a hotkey name such as 'f8' or 'space' into a pynput key object."""
    norm = name.strip().lower()
    if not norm:
        raise ValueError("Hotkey name must not be empty")
    if norm in keyboard.Key.__members__:
        return keyboard.Key[norm]
    if len(norm) == 1:
        return keyboard.KeyCode.from_char(norm)
    raise ValueError(f"Unsupported hotkey name: {name!r}")


def _keys_equal(a: keyboard.Key | keyboard.KeyCode | None, b: keyboard.Key | keyboard.KeyCode) -> bool:
    if a is None:
        return False
    if a == b:
        return True
    if isinstance(a, keyboard.KeyCode) and isinstance(b, keyboard.KeyCode):
        if a.char and b.char:
            return a.char.lower() == b.char.lower()
    return False


class HotkeyListener:
    """Non-blocking global hotkey listener with toggle/stop events."""

    def __init__(
        self,
        toggle_key: str = "f8",
        stop_key: str = "f9",
        on_toggle: Callable[[bool], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        *,
        initially_active: bool = False,
    ) -> None:
        self._toggle_key = parse_hotkey(toggle_key)
        self._stop_key = parse_hotkey(stop_key)
        self._on_toggle_cb = on_toggle
        self._on_stop_cb = on_stop

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._active = initially_active
        self._pause_count = 0
        self._toggle_held = False
        self._stop_held = False

        self.toggle_event = threading.Event()
        self.stop_event = threading.Event()
        self._listener: keyboard.Listener | None = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def pause_count(self) -> int:
        """Count pauses even if a resume arrives before the runner's next tick."""
        with self._lock:
            return self._pause_count

    def _set_active_locked(self, active: bool) -> None:
        if self.stop_event.is_set() or active == self._active:
            return
        self._active = active
        if not active:
            self._pause_count += 1
        self.toggle_event.set()

    def set_active(self, active: bool) -> None:
        """Apply an explicit play/pause request from the GUI."""
        with self._lock:
            self._set_active_locked(active)

    def handle_key_event(
        self,
        key: keyboard.Key | keyboard.KeyCode | None,
        pressed: bool,
        injected: bool,
    ) -> None:
        """Process a key event (exposed for deterministic unit testing)."""
        if injected or key is None:
            return

        if _keys_equal(key, self._toggle_key):
            if pressed:
                with self._lock:
                    if self._toggle_held:
                        return
                    self._toggle_held = True
                    if self.stop_event.is_set():
                        return
                    self._set_active_locked(not self._active)
                    active_now = self._active
                if self._on_toggle_cb is not None:
                    self._on_toggle_cb(active_now)
            else:
                with self._lock:
                    self._toggle_held = False
            return

        if _keys_equal(key, self._stop_key):
            if pressed:
                with self._lock:
                    if self._stop_held:
                        return
                    self._stop_held = True
                self.stop_event.set()
                if self._on_stop_cb is not None:
                    self._on_stop_cb()
            else:
                with self._lock:
                    self._stop_held = False

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode | None, injected: bool = False) -> None:
        self.handle_key_event(key, pressed=True, injected=injected)

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode | None, injected: bool = False) -> None:
        self.handle_key_event(key, pressed=False, injected=injected)

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._listener is not None:
                return
            listener = keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            listener.start()
            listener.wait()
            self._listener = listener

    def stop(self) -> None:
        with self._lifecycle_lock:
            listener = self._listener
            self._listener = None
            with self._lock:
                self._toggle_held = False
                self._stop_held = False
        if listener is not None:
            listener.stop()
            if threading.current_thread() is not listener:
                listener.join(timeout=2.0)

    def __enter__(self) -> HotkeyListener:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
