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
        "Y": "4",
        "y": "4",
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
    """Return True when TOTAL SCORE, DISTANCE/COIN rows, '返回', and '重新开始' are visible."""
    _validate_frame(frame_bgr)
    _ = vision_cfg
    roi = frame_bgr[600:670, 640:790]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (8, 160, 160), (24, 255, 255))
    if int(cv2.countNonZero(orange)) < 1800:
        return False
    # Check button interior vertically (612..642) to avoid false matches on card bottom border (>=645)
    ret_roi = frame_bgr[612:642, 512:635]
    ret_dark = float((cv2.cvtColor(ret_roi, cv2.COLOR_BGR2GRAY) < 100).mean())
    if ret_dark < 0.40:
        return False
    rows_roi = frame_bgr[395:458, 500:780]
    rows_dark = float((cv2.cvtColor(rows_roi, cv2.COLOR_BGR2GRAY) < 45).mean())
    if rows_dark < 0.55:
        return False
    tot_roi = frame_bgr[468:532, 495:785]
    tot_dark = float((cv2.cvtColor(tot_roi, cv2.COLOR_BGR2GRAY) < 85).mean())
    if tot_dark < 0.12:
        return False
    score_hsv = cv2.cvtColor(frame_bgr[493:523, 540:725], cv2.COLOR_BGR2HSV)
    score_yel = int(cv2.countNonZero(cv2.inRange(score_hsv, (14, 90, 150), (40, 255, 255))))
    return score_yel >= 150


def _clean_white_on_black(roi_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(up, 140, 255, cv2.THRESH_BINARY_INV)
    return cv2.copyMakeBorder(bw, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def _clean_yellow_score(
    roi_bgr: np.ndarray,
    fx: float = 2.4,
    fy: float = 3.2,
    shear: float = 0.0,
    dilate_k: int = 0,
) -> np.ndarray:
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, (14, 90, 150), (40, 255, 255))
    cols = np.where(yel.any(axis=0))[0]
    if cols.size == 0:
        return np.full((80, 220), 255, dtype=np.uint8)
    sub = yel[:, max(0, int(cols[0]) - 3) : min(roi_bgr.shape[1], int(cols[-1]) + 4)]
    up = cv2.resize(sub, None, fx=fx, fy=fy, interpolation=cv2.INTER_CUBIC)
    _, bin_y = cv2.threshold(up, 110, 255, cv2.THRESH_BINARY)
    if shear != 0.0:
        h, w = bin_y.shape
        pad_x = int(abs(shear) * h) + 10
        mat = np.float32([[1.0, shear, pad_x], [0.0, 1.0, 0.0]])
        bin_y = cv2.warpAffine(bin_y, mat, (w + 2 * pad_x, h), flags=cv2.INTER_LINEAR, borderValue=0)
        _, bin_y = cv2.threshold(bin_y, 100, 255, cv2.THRESH_BINARY)
    if dilate_k > 0:
        bin_y = cv2.dilate(bin_y, np.ones((dilate_k, dilate_k), np.uint8), iterations=1)
    dcols = np.where(bin_y.any(axis=0))[0]
    if dcols.size > 0:
        bin_y = bin_y[:, max(0, int(dcols[0]) - 8) : min(bin_y.shape[1], int(dcols[-1]) + 10)]
    bw = 255 - bin_y
    prefix = np.full((bw.shape[0], 220), 255, dtype=np.uint8)
    cv2.putText(prefix, "SCORE", (10, bw.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 5, cv2.LINE_AA)
    line = np.hstack([prefix, bw])
    return cv2.copyMakeBorder(line, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)


def build_ocr_strip(frame_bgr: np.ndarray) -> np.ndarray:
    """Crop, binarize, and stack DISTANCE / COIN POINT / 3-view TOTAL SCORE ROIs."""
    _validate_frame(frame_bgr)
    c_dist = _clean_white_on_black(frame_bgr[395:424, 710:770])
    c_coin = _clean_white_on_black(frame_bgr[428:458, 710:790])
    roi_s = frame_bgr[493:523, 540:725]
    s1 = _clean_yellow_score(roi_s, fx=2.4, fy=3.2, shear=0.0, dilate_k=0)
    s2 = _clean_yellow_score(roi_s, fx=3.0, fy=3.0, shear=-0.22, dilate_k=2)
    s3 = _clean_yellow_score(roi_s, fx=2.4, fy=3.2, shear=-0.16, dilate_k=0)
    rows = (c_dist, c_coin, s1, s2, s3)
    max_w = max(r.shape[1] for r in rows)

    def _pad_w(img: np.ndarray) -> np.ndarray:
        if img.shape[1] >= max_w:
            return img
        return cv2.copyMakeBorder(img, 0, 0, 0, max_w - img.shape[1], cv2.BORDER_CONSTANT, value=255)

    return np.vstack([_pad_w(r) for r in rows])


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
    score_candidates: list[int] = []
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
            elif key == "SCORE" and val is not None:
                score_candidates.append(val)
        else:
            head = re.split(r"[米mM]", s, maxsplit=1)[0]
            if any(ch.isdigit() for ch in head):
                unanchored.append(s)

    if distance_m is None and len(unanchored) >= 1:
        distance_m = _extract_digits(unanchored[0])
    if coin_point is None and len(unanchored) >= 2:
        coin_point = _extract_digits(unanchored[1])
    if score_candidates:
        if distance_m is not None:
            est = (
                distance_m * 100 + coin_point * 20
                if coin_point is not None
                else distance_m * 130
            )
            plausible = [v for v in score_candidates if v >= distance_m * 95]
            pool = plausible if plausible else score_candidates
            total_score = min(pool, key=lambda v: abs(v - est))
            # Stylized yellow leading '4' is occasionally misread as '9' (e.g. 429755 -> 929755)
            s_val = str(total_score)
            if total_score > est * 1.6 and len(s_val) >= 5 and s_val.startswith("9"):
                alt = int("4" + s_val[1:])
                if abs(alt - est) <= est * 0.25:
                    total_score = alt
        else:
            total_score = score_candidates[0]
    elif total_score is None and len(unanchored) >= 3:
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
