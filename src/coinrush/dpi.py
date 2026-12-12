"""DPI awareness setup (must be called before importing mss/cv2)."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from typing import Iterator

_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
_ERROR_ACCESS_DENIED = 5
_E_ACCESSDENIED = -2147024891  # 0x80070005 as signed 32-bit HRESULT

_AWARENESS_NAMES = {
    -1: "INVALID",
    0: "UNAWARE",
    1: "SYSTEM_AWARE",
    2: "PER_MONITOR_AWARE",
}


def set_dpi_awareness() -> str:
    """Enable Per-Monitor V2 DPI awareness on Windows.

    Must be invoked before any library (such as ``mss``) sets process DPI
    awareness internally. Returns a status string describing the result.
    """
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        fn = user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = wintypes.BOOL
        if fn(_PER_MONITOR_AWARE_V2):
            return "PER_MONITOR_AWARE_V2"
        err = ctypes.get_last_error()
        if err == _ERROR_ACCESS_DENIED:
            return "ALREADY_SET"
    except (AttributeError, OSError):
        pass

    try:
        shcore = ctypes.WinDLL("shcore")
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        hr = shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        if hr == 0:
            return "PER_MONITOR_AWARE"
        if hr == _E_ACCESSDENIED:
            return "ALREADY_SET"
    except (AttributeError, OSError):
        pass

    return "UNSUPPORTED"


def get_thread_dpi_awareness_name() -> str:
    """Return the current thread's DPI awareness mode name."""
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        get_ctx = user32.GetThreadDpiAwarenessContext
        get_ctx.argtypes = []
        get_ctx.restype = ctypes.c_void_p

        get_aware = user32.GetAwarenessFromDpiAwarenessContext
        get_aware.argtypes = [ctypes.c_void_p]
        get_aware.restype = ctypes.c_int

        ctx = get_ctx()
        try:
            eq = user32.AreDpiAwarenessContextsEqual
            eq.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            eq.restype = wintypes.BOOL
            if eq(ctx, _PER_MONITOR_AWARE_V2):
                return "PER_MONITOR_AWARE_V2"
        except AttributeError:
            pass

        val = int(get_aware(ctx))
        return _AWARENESS_NAMES.get(val, f"UNKNOWN({val})")
    except (AttributeError, OSError):
        return "UNKNOWN"


@contextmanager
def windows_timer_resolution_1ms() -> Iterator[None]:
    """Request 1ms Windows multimedia timer resolution while inside the block."""
    winmm = None
    active = False
    try:
        winmm = ctypes.WinDLL("winmm")
        winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
        winmm.timeBeginPeriod.restype = wintypes.UINT
        winmm.timeEndPeriod.argtypes = [wintypes.UINT]
        winmm.timeEndPeriod.restype = wintypes.UINT
        active = int(winmm.timeBeginPeriod(1)) == 0
    except (AttributeError, OSError):
        winmm = None
        active = False
    try:
        yield
    finally:
        if active and winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except (AttributeError, OSError):
                pass
