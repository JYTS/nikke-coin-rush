"""Screen capture, virtual-screen clipping, normalization, and coordinate mapping."""

from __future__ import annotations

import ctypes
import logging
import threading
from dataclasses import dataclass

import cv2
import mss
import numpy as np
from mss.exception import ScreenShotError

from coinrush.window import Rect

logger = logging.getLogger(__name__)

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79


@dataclass(frozen=True)
class VirtualScreen:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


def get_virtual_screen() -> VirtualScreen:
    """Query the Windows virtual desktop bounding rectangle."""
    user32 = ctypes.windll.user32
    return VirtualScreen(
        left=int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)),
        top=int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)),
        width=int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)),
        height=int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)),
    )


def clip_rect_to_virtual_screen(rect: Rect, vs: VirtualScreen) -> tuple[Rect | None, bool]:
    """Clip ``rect`` to ``vs``. Returns ``(clipped_rect_or_none, was_clipped)``."""
    left = max(rect.left, vs.left)
    top = max(rect.top, vs.top)
    right = min(rect.right, vs.right)
    bottom = min(rect.bottom, vs.bottom)
    was_clipped = (left != rect.left) or (top != rect.top) or (right != rect.right) or (bottom != rect.bottom)
    if right <= left or bottom <= top:
        return None, True
    return Rect(left, top, right, bottom), was_clipped


def normalize_frame(
    frame: np.ndarray,
    out_w: int = 1280,
    out_h: int = 720,
) -> np.ndarray:
    """Resize BGR frame to ``(out_h, out_w, 3)`` using INTER_AREA."""
    h, w = frame.shape[:2]
    if w == out_w and h == out_h:
        return frame
    return cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)


def aspect_differs(w: int, h: int, target_w: int = 1280, target_h: int = 720, tol: float = 0.02) -> bool:
    """Return True if aspect ratio ``w/h`` differs from ``target_w/target_h`` by more than ``tol``."""
    if w <= 0 or h <= 0 or target_w <= 0 or target_h <= 0:
        return True
    actual = w / h
    target = target_w / target_h
    return abs(actual - target) / target > tol


def is_near_uniform(frame: np.ndarray, std_threshold: float = 3.0) -> bool:
    """Return True if a frame is near-uniform (e.g. black screen from exclusive fullscreen)."""
    return float(np.std(frame)) < std_threshold


def client_to_norm(
    x: float,
    y: float,
    client_w: int,
    client_h: int,
    out_w: int = 1280,
    out_h: int = 720,
) -> tuple[float, float]:
    """Convert client pixel coordinates to normalized ``out_w x out_h`` coordinates."""
    if client_w <= 0 or client_h <= 0 or out_w <= 0 or out_h <= 0:
        raise ValueError("client_w, client_h, out_w, and out_h must be > 0")
    return (x * out_w / client_w, y * out_h / client_h)


def norm_to_client(
    nx: float,
    ny: float,
    client_w: int,
    client_h: int,
    out_w: int = 1280,
    out_h: int = 720,
) -> tuple[float, float]:
    """Convert normalized ``out_w x out_h`` coordinates back to client pixel coordinates."""
    if client_w <= 0 or client_h <= 0 or out_w <= 0 or out_h <= 0:
        raise ValueError("client_w, client_h, out_w, and out_h must be > 0")
    return (nx * client_w / out_w, ny * client_h / out_h)


class Capture:
    """Thread-safe screen capture wrapper; each thread lazily owns its own mss instance."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._warn_lock = threading.Lock()
        self._warned_clip = False
        self._warned_aspect = False

    def _get_sct(self) -> mss.mss:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def close_thread(self) -> None:
        self._local.playfield_bgr = None
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            try:
                sct.close()
            finally:
                self._local.sct = None

    def grab(self, rect: Rect) -> np.ndarray | None:
        """Grab ``rect`` in screen coordinates as a BGR numpy array, or None if invalid/offscreen."""
        if rect.width <= 0 or rect.height <= 0:
            return None

        vs = get_virtual_screen()
        clipped, was_clipped = clip_rect_to_virtual_screen(rect, vs)
        if was_clipped:
            with self._warn_lock:
                should_warn = not self._warned_clip
                if should_warn:
                    self._warned_clip = True
            if should_warn:
                logger.warning(
                    "游戏窗口客户区超出虚拟桌面边界，已裁剪：%s -> %s",
                    rect,
                    clipped,
                )
        if clipped is None:
            return None

        monitor = {
            "left": clipped.left,
            "top": clipped.top,
            "width": clipped.width,
            "height": clipped.height,
        }
        try:
            raw = self._get_sct().grab(monitor)
        except ScreenShotError as exc:
            logger.warning("截图失败（可能处于锁屏/UAC/桌面切换状态）: %s", exc)
            return None
        bgra = np.asarray(raw)
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

    def normalize(self, frame: np.ndarray, out_w: int = 1280, out_h: int = 720) -> np.ndarray:
        """Normalize frame to ``out_w x out_h``, warning once if aspect differs >2%."""
        h, w = frame.shape[:2]
        if aspect_differs(w, h, out_w, out_h):
            with self._warn_lock:
                should_warn = not self._warned_aspect
                if should_warn:
                    self._warned_aspect = True
            if should_warn:
                logger.warning(
                    "窗口纵横比 (%dx%d) 与目标 (%dx%d) 偏差超过 2%%，画面将直接拉伸缩放。",
                    w,
                    h,
                    out_w,
                    out_h,
                )
        return normalize_frame(frame, out_w, out_h)

    def grab_playfield_canvas(
        self,
        client_rect: Rect,
        x1: int,
        x2: int,
        out_w: int = 1280,
        out_h: int = 720,
    ) -> np.ndarray | None:
        """Grab only the playfield sub-rect and place it into a reusable thread-local canvas.

        Note: The returned ``(out_h, out_w, 3)`` uint8 BGR array is a thread-local
        scratch buffer reused across calls on the same thread. Callers must not
        retain references across frames without copying.
        """
        if client_rect.width <= 0 or client_rect.height <= 0 or not (0 <= x1 < x2 <= out_w):
            return None

        if aspect_differs(client_rect.width, client_rect.height, out_w, out_h):
            with self._warn_lock:
                should_warn = not self._warned_aspect
                if should_warn:
                    self._warned_aspect = True
            if should_warn:
                logger.warning(
                    "窗口纵横比 (%dx%d) 与目标 (%dx%d) 偏差超过 2%%，画面将直接拉伸缩放。",
                    client_rect.width,
                    client_rect.height,
                    out_w,
                    out_h,
                )

        sx1 = max(client_rect.left, client_rect.left + int(round(x1 * client_rect.width / out_w)))
        sx2 = min(client_rect.right, client_rect.left + int(round(x2 * client_rect.width / out_w)))
        if sx2 <= sx1:
            return None
        sub_rect = Rect(sx1, client_rect.top, sx2, client_rect.bottom)

        vs = get_virtual_screen()
        clipped, was_clipped = clip_rect_to_virtual_screen(sub_rect, vs)
        if was_clipped:
            with self._warn_lock:
                should_warn = not self._warned_clip
                if should_warn:
                    self._warned_clip = True
            if should_warn:
                logger.warning(
                    "游戏视口子区域超出虚拟桌面边界，已按比例裁剪：%s -> %s",
                    sub_rect,
                    clipped,
                )
        if clipped is None:
            return None

        monitor = {
            "left": clipped.left,
            "top": clipped.top,
            "width": clipped.width,
            "height": clipped.height,
        }
        try:
            raw = self._get_sct().grab(monitor)
        except ScreenShotError as exc:
            logger.warning("局部截图失败（可能处于锁屏/UAC/桌面切换状态）: %s", exc)
            return None

        key = (out_h, out_w, x1, x2)
        canvas = getattr(self._local, "canvas", None)
        if canvas is None or getattr(self._local, "canvas_key", None) != key:
            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            self._local.canvas = canvas
            self._local.canvas_key = key

        dx1 = max(x1, min(x2, int(round((clipped.left - client_rect.left) * out_w / client_rect.width))))
        dx2 = max(dx1, min(x2, int(round((clipped.right - client_rect.left) * out_w / client_rect.width))))
        dy1 = max(0, min(out_h, int(round((clipped.top - client_rect.top) * out_h / client_rect.height))))
        dy2 = max(dy1, min(out_h, int(round((clipped.bottom - client_rect.top) * out_h / client_rect.height))))
        if dx2 <= dx1 or dy2 <= dy1:
            return None

        if was_clipped or dx1 != x1 or dx2 != x2 or dy1 != 0 or dy2 != out_h:
            canvas[:, x1:x2] = 0

        dst = canvas[dy1:dy2, dx1:dx2]
        bgra = np.asarray(raw)
        if bgra.shape[:2] == dst.shape[:2]:
            cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR, dst=dst)
        else:
            # Keep the original three-channel interpolation and overwrite the scratch
            # image on every grab. Resizing directly into the canvas avoids a copy.
            bgr = getattr(self._local, "playfield_bgr", None)
            if bgr is None or bgr.shape[:2] != bgra.shape[:2]:
                bgr = np.empty((*bgra.shape[:2], 3), dtype=np.uint8)
                self._local.playfield_bgr = bgr
            cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR, dst=bgr)
            cv2.resize(bgr, (dst.shape[1], dst.shape[0]), dst=dst, interpolation=cv2.INTER_LINEAR)
        return canvas
