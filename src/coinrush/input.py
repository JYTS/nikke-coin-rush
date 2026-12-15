"""Win32 SendInput keyboard controller with foreground safety for key-down."""

from __future__ import annotations

import atexit
import ctypes
import logging
import threading
import time
import weakref
from ctypes import wintypes
from typing import Callable, Protocol

from coinrush.humanizer import Humanizer

logger = logging.getLogger(__name__)

_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_SCANCODE = 0x0008
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004

SCANCODES: dict[str, int] = {
    "space": 0x39,
}

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


class KeyBackend(Protocol):
    def send(self, scancode: int, up: bool) -> bool: ...


class MouseBackend(Protocol):
    def move(self, x: int, y: int) -> bool: ...

    def left_button(self, up: bool) -> bool: ...


class SendInputMouseBackend:
    """Real Win32 mouse backend using SetCursorPos + SendInput left-button events."""

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self._user32.SetCursorPos.restype = wintypes.BOOL
        self._user32.SendInput.argtypes = [
            wintypes.UINT,
            ctypes.POINTER(_INPUT),
            ctypes.c_int,
        ]
        self._user32.SendInput.restype = wintypes.UINT

    def move(self, x: int, y: int) -> bool:
        ok = bool(self._user32.SetCursorPos(int(x), int(y)))
        if not ok:
            logger.error("SetCursorPos(%d, %d) failed (winerr=%d)", x, y, ctypes.get_last_error())
        return ok

    def left_button(self, up: bool) -> bool:
        flags = _MOUSEEVENTF_LEFTUP if up else _MOUSEEVENTF_LEFTDOWN
        inp = _INPUT(
            type=_INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(
                    dx=0,
                    dy=0,
                    mouseData=0,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        sent = int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
        if sent != 1:
            logger.error(
                "Mouse SendInput failed (up=%s, sent=%d, winerr=%d)",
                up,
                sent,
                ctypes.get_last_error(),
            )
            return False
        return True


class SendInputKeyBackend:
    """Real Win32 SendInput backend using hardware scancodes."""

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SendInput.argtypes = [
            wintypes.UINT,
            ctypes.POINTER(_INPUT),
            ctypes.c_int,
        ]
        self._user32.SendInput.restype = wintypes.UINT

    def send(self, scancode: int, up: bool) -> bool:
        flags = _KEYEVENTF_SCANCODE | (_KEYEVENTF_KEYUP if up else 0)
        inp = _INPUT(
            type=_INPUT_KEYBOARD,
            union=_INPUT_UNION(
                ki=_KEYBDINPUT(
                    wVk=0,
                    wScan=scancode,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        sent = int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
        if sent != 1:
            err = ctypes.get_last_error()
            logger.error(
                "SendInput failed (scancode=0x%X, up=%s, sent=%d, winerr=%d)",
                scancode,
                up,
                sent,
                err,
            )
            return False
        return True


def _resolve_scancode(key: str) -> int:
    code = SCANCODES.get(key.lower())
    if code is None:
        raise ValueError(f"Unsupported key name: {key!r}")
    return code


class KeyController:
    """High-level key controller ensuring key-down requires focus while key-up never blocks."""

    def __init__(
        self,
        backend: KeyBackend,
        is_foreground: Callable[[], bool],
        humanizer: Humanizer,
        sleep_fn: Callable[[float], None] = time.sleep,
        register_atexit: bool = True,
        mouse_backend: MouseBackend | None = None,
        *,
        authorize_press: Callable[[tuple[int, int] | None], bool] | None = None,
        confirm_cursor: Callable[[int, int], bool] | None = None,
    ) -> None:
        self._backend = backend
        self._is_foreground = is_foreground
        self._humanizer = humanizer
        self._sleep = sleep_fn
        self._mouse_backend = mouse_backend
        self._authorize_press = authorize_press
        self._confirm_cursor = confirm_cursor
        self._lock = threading.Lock()
        self._pressed: set[str] = set()
        self._mouse_left_down = False
        if register_atexit:
            ref = weakref.ref(self)

            def _cleanup() -> None:
                ctrl = ref()
                if ctrl is not None:
                    ctrl.release_all()

            atexit.register(_cleanup)

    @property
    def pressed_keys(self) -> set[str]:
        with self._lock:
            return set(self._pressed)

    def down(self, key: str = "space") -> bool:
        """Press ``key`` only if the game window is currently foreground."""
        sc = _resolve_scancode(key)
        if self._authorize_press is not None and not self._authorize_press(None):
            return False
        key = key.lower()
        with self._lock:
            if not self._is_foreground():
                logger.debug("Refusing key-down(%s): target window is not foreground", key)
                return False
            was_pressed = key in self._pressed
            # The native call can accept the event before Python receives its result.
            self._pressed.add(key)
            if self._backend.send(sc, up=False):
                return True
            if not was_pressed:
                self._pressed.discard(key)
            return False

    def up(self, key: str = "space") -> bool:
        """Release ``key`` unconditionally (never blocked by focus loss)."""
        sc = _resolve_scancode(key)
        with self._lock:
            ok = self._backend.send(sc, up=True)
            if ok:
                self._pressed.discard(key.lower())
            else:
                logger.warning("Failed to release key %s; keeping tracked for release_all()", key)
            return ok

    def release_all(self) -> bool:
        """Release tracked inputs regardless of focus and report whether any remain."""
        with self._lock:
            for key in list(self._pressed):
                sc = _resolve_scancode(key)
                if self._backend.send(sc, up=True):
                    self._pressed.discard(key)
                else:
                    logger.warning("release_all failed for key %s", key)
            if self._mouse_left_down and self._mouse_backend is not None:
                if self._mouse_backend.left_button(up=True):
                    self._mouse_left_down = False
                else:
                    logger.warning("release_all failed for left mouse button")
            return not self._pressed and not self._mouse_left_down

    def click_screen(self, x: int, y: int, hold_s: float = 0.05) -> bool:
        """Move and left-click ``(x, y)`` if foreground; release unconditionally."""
        mouse = self._mouse_backend
        if mouse is None:
            return False
        point = (int(x), int(y))
        authorize = self._authorize_press
        if authorize is not None:
            # Revalidate the actual click after the move, outside the release lock.
            if not self._is_foreground() or not mouse.move(*point) or not authorize(point):
                return False
        pending_release = False
        try:
            with self._lock:
                if not self._is_foreground():
                    return False
                if authorize is None and not mouse.move(*point):
                    return False
                if self._confirm_cursor is not None and not self._confirm_cursor(*point):
                    return False
                was_pressed = self._mouse_left_down
                pending_release = True
                self._mouse_left_down = True
                if not mouse.left_button(up=False):
                    self._mouse_left_down = was_pressed
                    pending_release = False
                    return False
            if hold_s > 0.0:
                self._sleep(hold_s)
        finally:
            if pending_release:
                with self._lock:
                    if self._mouse_left_down:
                        if mouse.left_button(up=True):
                            self._mouse_left_down = False
                        else:
                            logger.warning(
                                "Failed to release left mouse button; keeping tracked for release_all()"
                            )
        return True

    def tap(self, key: str = "space", use_reaction: bool = False) -> float | None:
        """Perform a humanized tap. Returns actual hold duration (s) or None if blocked."""
        if use_reaction:
            delay = self._humanizer.reaction_delay()
            if delay > 0.0:
                self._sleep(delay)
        hold_s = self._humanizer.tap_duration()
        t0 = time.perf_counter()
        if not self.down(key):
            return None
        try:
            if hold_s > 0.0:
                self._sleep(hold_s)
        finally:
            self.up(key)
        return time.perf_counter() - t0

    def hold(self, duration: float, key: str = "space", use_reaction: bool = False) -> float | None:
        """Hold ``key`` for jittered ``duration`` seconds. Returns actual hold (s) or None."""
        if use_reaction:
            delay = self._humanizer.reaction_delay()
            if delay > 0.0:
                self._sleep(delay)
        target_s = self._humanizer.jitter_hold(duration)
        t0 = time.perf_counter()
        if not self.down(key):
            return None
        try:
            if target_s > 0.0:
                self._sleep(target_s)
        finally:
            self.up(key)
        return time.perf_counter() - t0
