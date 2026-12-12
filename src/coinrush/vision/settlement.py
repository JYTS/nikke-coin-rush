"""Settlement screen detection and Windows built-in OCR reader."""

from __future__ import annotations

import base64
import logging
import re
import subprocess
from dataclasses import dataclass
from typing import Protocol, Sequence

import cv2
import numpy as np

from coinrush.vision.config import VisionConfig

logger = logging.getLogger(__name__)

_CONFUSABLE_DIGITS = str.maketrans(
    {
        "H": "4",
        "h": "4",
        "A": "4",
        "O": "0",
        "o": "0",
        "D": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "S": "5",
        "s": "5",
        "B": "8",
        "Z": "2",
        "z": "2",
        "G": "6",
    }
)

_PS_OCR_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Foundation, ContentType = WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
$lang = [Windows.Globalization.Language]::new("en-US")
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) { exit 0 }
$b64 = [Console]::In.ReadToEnd().Trim()
if ([string]::IsNullOrEmpty($b64)) { exit 0 }
$bytes = [Convert]::FromBase64String($b64)
$ms = New-Object System.IO.MemoryStream(,$bytes)
try {
    $ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms)
    try {
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        foreach ($line in $res.Lines) { Write-Output $line.Text }
    } finally {
        $ras.Dispose()
    }
} finally {
    $ms.Dispose()
}
"""


@dataclass(frozen=True)
class SettlementResult:
    distance_m: int | None
    coin_point: int | None
    total_score: int | None
    raw_lines: tuple[str, ...] = ()


class OcrBackend(Protocol):
    def recognize_png(self, png_bytes: bytes) -> list[str]: ...


class WinRtOcrBackend:
    """Runs Windows built-in WinRT OCR via a hidden PowerShell process."""

    def __init__(self, timeout_s: float = 5.0) -> None:
        self._timeout_s = timeout_s

    def recognize_png(self, png_bytes: bytes) -> list[str]:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_OCR_SCRIPT],
                input=b64,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=self._timeout_s,
                creationflags=flags,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("WinRT OCR 调用失败: %s", exc)
            return []
        if proc.returncode != 0:
            logger.warning("WinRT OCR 返回非零状态 %d: %s", proc.returncode, proc.stderr.strip())
            return []
        return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _validate_frame(frame_bgr: np.ndarray) -> None:
    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.ndim != 3
        or frame_bgr.shape != (720, 1280, 3)
        or frame_bgr.dtype != np.uint8
    ):
        raise ValueError(
            f"Expected (720, 1280, 3) uint8 BGR frame, got shape={getattr(frame_bgr, 'shape', None)} dtype={getattr(frame_bgr, 'dtype', None)}"
        )


def is_settlement_ready(
    frame_bgr: np.ndarray,
    vision_cfg: VisionConfig | None = None,
) -> bool:
    """Return True when both orange '重新开始' and dark '返回' buttons are visible."""
    _validate_frame(frame_bgr)
    _ = vision_cfg
    roi = frame_bgr[600:670, 640:790]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (8, 160, 160), (24, 255, 255))
    if int(cv2.countNonZero(orange)) < 1800:
        return False
    ret_roi = frame_bgr[615:660, 505:630]
    ret_dark = float((cv2.cvtColor(ret_roi, cv2.COLOR_BGR2GRAY) < 85).mean())
    return ret_dark >= 0.45


def _clean_white_on_black(roi_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(up, 140, 255, cv2.THRESH_BINARY_INV)
    return cv2.copyMakeBorder(bw, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def _clean_yellow_score(roi_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, (14, 90, 150), (40, 255, 255))
    up = cv2.resize(yel, None, fx=2.4, fy=3.2, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(up, 110, 255, cv2.THRESH_BINARY_INV)
    col_has_ink = np.where((bw < 128).any(axis=0))[0]
    if col_has_ink.size > 0:
        bw = bw[:, max(0, int(col_has_ink[0]) - 8) : min(bw.shape[1], int(col_has_ink[-1]) + 10)]
    prefix = np.full((bw.shape[0], 220), 255, dtype=np.uint8)
    cv2.putText(prefix, "SCORE", (10, bw.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 5, cv2.LINE_AA)
    line = np.hstack([prefix, bw])
    return cv2.copyMakeBorder(line, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)


def build_ocr_strip(frame_bgr: np.ndarray) -> np.ndarray:
    """Crop, binarize, and stack DISTANCE / COIN POINT / TOTAL SCORE ROIs."""
    _validate_frame(frame_bgr)
    c_dist = _clean_white_on_black(frame_bgr[395:424, 710:770])
    c_coin = _clean_white_on_black(frame_bgr[428:458, 710:790])
    c_score = _clean_yellow_score(frame_bgr[493:523, 550:722])
    max_w = max(c_dist.shape[1], c_coin.shape[1], c_score.shape[1])

    def _pad_w(img: np.ndarray) -> np.ndarray:
        if img.shape[1] >= max_w:
            return img
        return cv2.copyMakeBorder(img, 0, 0, 0, max_w - img.shape[1], cv2.BORDER_CONSTANT, value=255)

    return np.vstack([_pad_w(c_dist), _pad_w(c_coin), _pad_w(c_score)])


def _extract_digits(tail: str) -> int | None:
    # Truncate unit suffix before mapping confusable letters
    cut = re.split(r"[米mM]", tail, maxsplit=1)[0]
    mapped = cut.translate(_CONFUSABLE_DIGITS)
    digits = re.sub(r"\D", "", mapped)
    return int(digits) if digits else None


def parse_ocr_lines(lines: Sequence[str]) -> SettlementResult:
    """Parse anchored or positional OCR lines into distance_m, coin_point, and total_score."""
    distance_m: int | None = None
    coin_point: int | None = None
    total_score: int | None = None
    unanchored: list[str] = []

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        m = re.match(r"^(DIST|COIN|SCORE)\b(.*)$", s, flags=re.IGNORECASE)
        if m:
            key = m.group(1).upper()
            val = _extract_digits(m.group(2))
            if key == "DIST" and distance_m is None:
                distance_m = val
            elif key == "COIN" and coin_point is None:
                coin_point = val
            elif key == "SCORE" and total_score is None:
                total_score = val
        else:
            head = re.split(r"[米mM]", s, maxsplit=1)[0]
            if any(ch.isdigit() for ch in head):
                unanchored.append(s)

    if distance_m is None and len(unanchored) >= 1:
        distance_m = _extract_digits(unanchored[0])
    if coin_point is None and len(unanchored) >= 2:
        coin_point = _extract_digits(unanchored[1])
    if total_score is None and len(unanchored) >= 3:
        total_score = _extract_digits(unanchored[2])

    return SettlementResult(
        distance_m=distance_m,
        coin_point=coin_point,
        total_score=total_score,
        raw_lines=tuple(lines),
    )


def read_settlement(
    frame_bgr: np.ndarray,
    backend: OcrBackend | None = None,
) -> SettlementResult:
    """Read settlement values from a 1280x720 BGR frame using ``backend``."""
    strip = build_ocr_strip(frame_bgr)
    ok, buf = cv2.imencode(".png", strip)
    if not ok:
        return SettlementResult(distance_m=None, coin_point=None, total_score=None, raw_lines=())
    ocr = backend if backend is not None else WinRtOcrBackend()
    lines = ocr.recognize_png(buf.tobytes())
    return parse_ocr_lines(lines)
