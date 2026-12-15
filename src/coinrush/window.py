"""Windows window discovery, client-rect lookup, and elevation checks."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from dataclasses import dataclass, replace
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


class GuardedTargetError(RuntimeError):
    """The pinned target or its permissions can no longer be verified."""


class GuardedWindowProbe:
    """Check the pinned process, console desktop and window using read-only Win32 queries."""

    _TOKEN_INTEGRITY_LEVEL = 25
    _UOI_NAME = 2
    _DESKTOP_READOBJECTS = 0x0001
    _GA_ROOT = 2
    _MEDIUM_INTEGRITY = 0x2000

    def __init__(self, backend: Win32WindowBackend, target: WindowInfo) -> None:
        self._backend = backend
        self._target = target
        self._user32 = u = backend._user32
        self._kernel32 = k = backend._kernel32
        self._advapi32 = a = backend._advapi32
        filetime_ptr = ctypes.POINTER(wintypes.FILETIME)
        signatures = (
            (k.GetProcessTimes, [wintypes.HANDLE, filetime_ptr, filetime_ptr, filetime_ptr, filetime_ptr], wintypes.BOOL),
            (k.ProcessIdToSessionId, [wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            (k.WTSGetActiveConsoleSessionId, [], wintypes.DWORD),
            (a.GetSidSubAuthorityCount, [ctypes.c_void_p], ctypes.POINTER(ctypes.c_ubyte)),
            (a.GetSidSubAuthority, [ctypes.c_void_p, wintypes.DWORD], ctypes.POINTER(wintypes.DWORD)),
            (u.GetProcessWindowStation, [], wintypes.HANDLE),
            (u.OpenInputDesktop, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            (u.CloseDesktop, [wintypes.HANDLE], wintypes.BOOL),
            (u.GetUserObjectInformationW, [
                wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
            ], wintypes.BOOL),
            (u.WindowFromPoint, [wintypes.POINT], wintypes.HWND),
            (u.GetAncestor, [wintypes.HWND, wintypes.UINT], wintypes.HWND),
            (u.GetCursorPos, [ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
        )
        for func, argtypes, restype in signatures:
            func.argtypes = argtypes
            func.restype = restype

        self._owner = self._window_owner()
        self._process = self._process_identity(target.pid)
        current_process = self._process_identity(os.getpid())
        session = self._session_id(os.getpid())
        if (
            not self._owner[1] or self._owner[0] != target.pid or self._process is None
            or backend._query_exe_basename(target.pid).casefold() != target.exe.casefold()
            or not target.exe
        ):
            raise GuardedTargetError("无法确认游戏窗口的进程身份")
        ordinary_token = (self._MEDIUM_INTEGRITY, False)
        if current_process is None or current_process[1:] != ordinary_token or self._process[1:] != ordinary_token:
            raise GuardedTargetError("单局保护要求脚本与游戏均具有已确认的普通权限")
        if (
            session in (None, 0) or self._session_id(target.pid) != session
            or self._object_name(u.GetProcessWindowStation()) != "winsta0"
        ):
            raise GuardedTargetError("脚本与游戏须位于同一个本地交互会话")
        self._session = session

    def _window_owner(self) -> tuple[int, int]:
        pid = wintypes.DWORD()
        thread_id = self._user32.GetWindowThreadProcessId(self._target.hwnd, ctypes.byref(pid))
        return pid.value, int(thread_id)

    def _session_id(self, pid: int) -> int | None:
        session = wintypes.DWORD()
        if self._kernel32.ProcessIdToSessionId(pid, ctypes.byref(session)):
            return session.value
        return None

    def _object_name(self, handle: int | None) -> str | None:
        name = ctypes.create_unicode_buffer(256)
        needed = wintypes.DWORD()
        if handle and self._user32.GetUserObjectInformationW(
            handle, self._UOI_NAME, name, ctypes.sizeof(name), ctypes.byref(needed),
        ):
            return name.value.casefold()
        return None

    def _interactive(self) -> bool:
        if self._kernel32.WTSGetActiveConsoleSessionId() != self._session:
            return False
        desktop = self._user32.OpenInputDesktop(0, False, self._DESKTOP_READOBJECTS)
        if not desktop:
            return False
        try:
            return self._object_name(desktop) == "default"
        finally:
            self._user32.CloseDesktop(desktop)

    def _token_level(self, process: int) -> tuple[int, bool] | None:
        token = wintypes.HANDLE()
        if not self._advapi32.OpenProcessToken(process, _TOKEN_QUERY, ctypes.byref(token)):
            return None
        try:
            needed = wintypes.DWORD()
            read = self._advapi32.GetTokenInformation
            read(token, self._TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(needed))
            if not needed.value:
                return None
            data = ctypes.create_string_buffer(needed.value)
            if not read(token, self._TOKEN_INTEGRITY_LEVEL, data, len(data), ctypes.byref(needed)):
                return None
            elevation = _TOKEN_ELEVATION_STRUCT()
            if not read(token, _TOKEN_ELEVATION, ctypes.byref(elevation), ctypes.sizeof(elevation), ctypes.byref(needed)):
                return None
            # TOKEN_MANDATORY_LABEL starts with the SID pointer from SID_AND_ATTRIBUTES.
            sid = ctypes.cast(data, ctypes.POINTER(ctypes.c_void_p))[0]
            if sid:
                count = self._advapi32.GetSidSubAuthorityCount(sid)[0]
                if count:
                    level = self._advapi32.GetSidSubAuthority(sid, count - 1)[0]
                    return level, bool(elevation.TokenIsElevated)
            return None
        finally:
            self._kernel32.CloseHandle(token)

    def _process_identity(self, pid: int) -> tuple[int, int, bool] | None:
        process = self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not process:
            return None
        try:
            created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
            if not self._kernel32.GetProcessTimes(
                process, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user),
            ):
                return None
            level = self._token_level(process)
            if level is None:
                return None
            return (created.dwHighDateTime << 32) | created.dwLowDateTime, *level
        finally:
            self._kernel32.CloseHandle(process)

    def view(self) -> WindowInfo | None:
        target = self._target
        if self._window_owner() != self._owner or self._process_identity(target.pid) != self._process:
            raise GuardedTargetError("目标游戏窗口、进程身份或权限发生变化")
        hwnd = target.hwnd
        if not self.input_desktop_ready():
            return None
        rect = self._backend._get_client_rect_screen(hwnd)
        if rect.area <= 0 or self._backend.foreground_hwnd() != hwnd or self._window_owner() != self._owner:
            return None
        return replace(target, client_rect_screen=rect)

    def input_desktop_ready(self, expected_rect: Rect | None = None) -> bool:
        hwnd = self._target.hwnd
        return (
            self._backend.foreground_hwnd() == hwnd and self._interactive()
            and bool(self._user32.IsWindowVisible(hwnd)) and not self._user32.IsIconic(hwnd)
            and self._window_owner() == self._owner
            and (expected_rect is None or self._backend._get_client_rect_screen(hwnd) == expected_rect)
        )

    def dispatch_window_matches(self, expected_rect: Rect | None) -> bool:
        """Use only window metadata for the final check inside the input lock."""
        hwnd = self._target.hwnd
        return (
            expected_rect is not None and self._backend.foreground_hwnd() == hwnd
            and self._window_owner() == self._owner and self._backend._get_client_rect_screen(hwnd) == expected_rect
        )

    def owns_click_point(self, x: int, y: int) -> bool:
        hwnd = self._user32.WindowFromPoint(wintypes.POINT(x, y))
        return bool(hwnd and self._user32.GetAncestor(hwnd, self._GA_ROOT) == self._target.hwnd)

    def _cursor_near_click_point(self, x: int, y: int) -> wintypes.POINT | None:
        point = wintypes.POINT()
        if (
            self._user32.GetCursorPos(ctypes.byref(point))
            and abs(point.x - x) <= 2 and abs(point.y - y) <= 2
        ):
            return point
        return None

    def cursor_at_click_point(self, x: int, y: int) -> bool:
        point = self._cursor_near_click_point(x, y)
        return point is not None and self.owns_click_point(point.x, point.y)

    def cursor_position_matches(self, x: int, y: int) -> bool:
        return self._cursor_near_click_point(x, y) is not None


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
