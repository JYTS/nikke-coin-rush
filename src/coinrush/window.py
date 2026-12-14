"""Windows window discovery, client-rect lookup, and elevation checks."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from dataclasses import dataclass
from typing import Protocol

from coinrush.config import WindowConfig

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION = 20
_ERROR_ACCESS_DENIED = 5
_ENUM_WINDOWS_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


class _TOKEN_ELEVATION_STRUCT(ctypes.Structure):
    _fields_ = [("TokenIsElevated", wintypes.DWORD)]


@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    pid: int
    exe: str
    title: str
    cls: str
    visible: bool
    minimized: bool
    client_rect_screen: Rect


class WindowBackend(Protocol):
    def enum_windows(self) -> list[WindowInfo]: ...

    def foreground_hwnd(self) -> int: ...

    def process_elevated(self, pid: int) -> bool | None: ...


class Win32WindowBackend:
    """Real Win32 ctypes backend for window enumeration and elevation checks."""

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

        self._user32.EnumWindows.argtypes = [_ENUM_WINDOWS_PROC, wintypes.LPARAM]
        self._user32.EnumWindows.restype = wintypes.BOOL
        self._user32.GetForegroundWindow.argtypes = []
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self._user32.IsWindowVisible.restype = wintypes.BOOL
        self._user32.IsIconic.argtypes = [wintypes.HWND]
        self._user32.IsIconic.restype = wintypes.BOOL
        self._user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self._user32.GetWindowTextLengthW.restype = ctypes.c_int
        self._user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self._user32.GetWindowTextW.restype = ctypes.c_int
        self._user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self._user32.GetClassNameW.restype = ctypes.c_int
        self._user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self._user32.GetClientRect.restype = wintypes.BOOL
        self._user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        self._user32.ClientToScreen.restype = wintypes.BOOL

        self._kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32.CloseHandle.restype = wintypes.BOOL
        self._kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL

        self._advapi32.OpenProcessToken.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.HANDLE),
        ]
        self._advapi32.OpenProcessToken.restype = wintypes.BOOL
        self._advapi32.GetTokenInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._advapi32.GetTokenInformation.restype = wintypes.BOOL

    def _query_exe_basename(self, pid: int) -> str:
        if pid <= 0:
            return ""
        hproc = self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not hproc:
            return ""
        try:
            buf_len = wintypes.DWORD(512)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            if self._kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(buf_len)):
                return os.path.basename(buf.value)
            return ""
        finally:
            self._kernel32.CloseHandle(hproc)

    def _get_client_rect_screen(self, hwnd: int) -> Rect:
        rc = wintypes.RECT()
        if not self._user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return Rect(0, 0, 0, 0)
        tl = wintypes.POINT(rc.left, rc.top)
        br = wintypes.POINT(rc.right, rc.bottom)
        if not self._user32.ClientToScreen(hwnd, ctypes.byref(tl)):
            return Rect(0, 0, 0, 0)
        if not self._user32.ClientToScreen(hwnd, ctypes.byref(br)):
            return Rect(0, 0, 0, 0)
        return Rect(int(tl.x), int(tl.y), int(br.x), int(br.y))

    def enum_windows(self) -> list[WindowInfo]:
        results: list[WindowInfo] = []

        def _callback(hwnd: int, _lparam: int) -> bool:
            try:
                visible = bool(self._user32.IsWindowVisible(hwnd))
                minimized = bool(self._user32.IsIconic(hwnd))
                pid_dw = wintypes.DWORD(0)
                self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_dw))
                pid = int(pid_dw.value)

                title_len = self._user32.GetWindowTextLengthW(hwnd)
                title = ""
                if title_len > 0:
                    tbuf = ctypes.create_unicode_buffer(title_len + 1)
                    self._user32.GetWindowTextW(hwnd, tbuf, title_len + 1)
                    title = tbuf.value

                cbuf = ctypes.create_unicode_buffer(256)
                self._user32.GetClassNameW(hwnd, cbuf, 256)
                cls = cbuf.value

                exe = self._query_exe_basename(pid) if visible else ""
                client_rect = (
                    self._get_client_rect_screen(hwnd)
                    if (visible and not minimized)
                    else Rect(0, 0, 0, 0)
                )
                results.append(
                    WindowInfo(
                        hwnd=int(hwnd),
                        pid=pid,
                        exe=exe,
                        title=title,
                        cls=cls,
                        visible=visible,
                        minimized=minimized,
                        client_rect_screen=client_rect,
                    )
                )
            except Exception:
                return True
            return True

        cb = _ENUM_WINDOWS_PROC(_callback)
        self._user32.EnumWindows(cb, 0)
        return results

    def foreground_hwnd(self) -> int:
        return int(self._user32.GetForegroundWindow() or 0)

    def process_elevated(self, pid: int) -> bool | None:
        if pid <= 0:
            return None
        hproc = self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not hproc:
            if ctypes.get_last_error() == _ERROR_ACCESS_DENIED:
                return True
            return None
        try:
            htoken = wintypes.HANDLE()
            if not self._advapi32.OpenProcessToken(hproc, _TOKEN_QUERY, ctypes.byref(htoken)):
                if ctypes.get_last_error() == _ERROR_ACCESS_DENIED:
                    return True
                return None
            try:
                elev = _TOKEN_ELEVATION_STRUCT()
                ret_len = wintypes.DWORD(0)
                ok = self._advapi32.GetTokenInformation(
                    htoken,
                    _TOKEN_ELEVATION,
                    ctypes.byref(elev),
                    ctypes.sizeof(elev),
                    ctypes.byref(ret_len),
                )
                if not ok:
                    return None
                return bool(elev.TokenIsElevated)
            finally:
                self._kernel32.CloseHandle(htoken)
        finally:
            self._kernel32.CloseHandle(hproc)


def is_user_admin() -> bool:
    """Return True if the current process has administrator privileges."""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def find_game_window(
    cfg: WindowConfig,
    backend: WindowBackend,
    current_pid: int | None = None,
) -> WindowInfo | None:
    """Find the best matching game window by process exe name (and optional exact title)."""
    own_pid = os.getpid() if current_pid is None else current_pid
    target_exe = cfg.process_name.strip().lower()
    matches: list[WindowInfo] = []

    for win in backend.enum_windows():
        if win.pid == own_pid:
            continue
        if not win.visible or win.minimized:
            continue
        if win.client_rect_screen.width <= 0 or win.client_rect_screen.height <= 0:
            continue
        if win.exe.lower() != target_exe:
            continue
        if cfg.title_exact is not None and win.title != cfg.title_exact:
            continue
        matches.append(win)

    if not matches:
        return None
    return max(matches, key=lambda w: w.client_rect_screen.area)


def diagnostic_candidates(
    backend: WindowBackend,
    needle: str = "nikke",
) -> list[WindowInfo]:
    """Return visible top-level windows whose exe or title contains ``needle``."""
    q = needle.lower()
    return [
        w
        for w in backend.enum_windows()
        if w.visible and (q in w.exe.lower() or q in w.title.lower())
    ]


def check_elevation(
    target: WindowInfo,
    backend: WindowBackend,
    current_is_admin: bool | None = None,
    *,
    require_known: bool = False,
) -> tuple[bool, str | None]:
    """Verify privilege compatibility with ``target``.

    Returns ``(ok, error_message)``. If the target process is elevated and the
    current process is not, returns ``(False, message)``.
    """
    is_admin = is_user_admin() if current_is_admin is None else current_is_admin
    target_elevated = backend.process_elevated(target.pid)
    if target_elevated is None and require_known:
        return False, "无法确认游戏进程权限，请重新打开游戏窗口后再试。"
    if target_elevated is True and not is_admin:
        return (
            False,
            f"目标进程 {target.exe} (PID={target.pid}) 以管理员权限运行，但当前脚本未以管理员运行。"
            "Windows UIPI 会静默拦截模拟按键和全局热键。请使用“以管理员身份运行”的终端重新启动脚本。",
        )
    return True, None
