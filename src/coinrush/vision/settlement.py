"""Settlement screen detection and Windows built-in OCR reader."""

from __future__ import annotations

import base64
import logging
import re
import subprocess
from collections import Counter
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
        foreach ($line in $res.Lines) {
            $ys = @($line.Words | ForEach-Object { $_.BoundingRect.Y + $_.BoundingRect.Height / 2 })
            if ($ys.Count -gt 0) {
                $y = [int]($ys[0])
                Write-Output ("{0}`t{1}" -f $y, $line.Text)
            }
        }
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
    raw_values: tuple[int | None, int | None, int | None] | None = None
    confidence: str = "unverified"
    review_reasons: tuple[str, ...] = ()


class OcrBackend(Protocol):
    def recognize_png(self, png_bytes: bytes) -> list[str]: ...


class WinRtOcrBackend:
    """Runs Windows built-in WinRT OCR via a hidden PowerShell process."""

    def __init__(self, timeout_s: float = 5.0) -> None:
        self._timeout_s = timeout_s

    def recognize_png(self, png_bytes: bytes) -> list[str]:
        return [line for _, line in self.recognize_png_with_rows(png_bytes)]

    def recognize_png_with_rows(self, png_bytes: bytes) -> list[tuple[int, str]]:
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
        lines = []
        for output in proc.stdout.splitlines():
            y, sep, line = output.partition("\t")
            if sep and y.isdecimal() and line.strip():
                lines.append((int(y), line.strip()))
        return lines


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


def _ocr_rows(frame_bgr: np.ndarray) -> tuple[np.ndarray, ...]:
    _validate_frame(frame_bgr)
    c_dist = _clean_white_on_black(frame_bgr[395:424, 710:770])
    c_coin = _clean_white_on_black(frame_bgr[428:458, 710:790])
    roi_s = frame_bgr[493:523, 540:725]
    s1 = _clean_yellow_score(roi_s, fx=2.4, fy=3.2, shear=0.0, dilate_k=0)
    s2 = _clean_yellow_score(roi_s, fx=3.0, fy=3.0, shear=-0.22, dilate_k=2)
    s3 = _clean_yellow_score(roi_s, fx=2.4, fy=3.2, shear=-0.16, dilate_k=0)
    return c_dist, c_coin, s1, s2, s3


def build_ocr_strip(frame_bgr: np.ndarray) -> np.ndarray:
    """Crop, binarize, and stack DISTANCE / COIN POINT / 3-view TOTAL SCORE ROIs."""
    return _stack_rows(_ocr_rows(frame_bgr))


def _stack_rows(rows: tuple[np.ndarray, ...]) -> np.ndarray:
    max_w = max(r.shape[1] for r in rows)

    def _pad_w(img: np.ndarray) -> np.ndarray:
        if img.shape[1] >= max_w:
            return img
        return cv2.copyMakeBorder(img, 0, 0, 0, max_w - img.shape[1], cv2.BORDER_CONSTANT, value=255)

    return np.vstack([_pad_w(r) for r in rows])


_FIELD_LABEL = re.compile(
    r"^(DIST(?:ANCE)?|COIN(?:\s+POINT)?|(?:TOTAL\s+)?SCORE)\b\s*[:=]?\s*",
    re.IGNORECASE,
)
_DISTANCE_UNIT = re.compile(r"[米mM][^0-9]*$")
_FIELDS = ("distance_m", "coin_point", "total_score")


def _extract_digits(tail: str, *, distance_units: bool = False) -> int | None:
    if distance_units:
        tail = _DISTANCE_UNIT.sub("", tail)
    cut = tail.strip().rstrip("*").strip()
    mapped = "".join(cut.translate(_CONFUSABLE_DIGITS).split())
    if not re.fullmatch(r"[0-9]{1,10}|[0-9]{1,3}(?:,[0-9]{3}){1,2}", mapped):
        return None
    return int(mapped.replace(",", ""))


def _assess_values(
    values: tuple[list[int], list[int], list[int]],
    lines: Sequence[str],
    review_reasons: list[str],
) -> SettlementResult:
    distances, coins, scores = values
    raw = tuple(field[0] if field else None for field in values)
    distance, coin, score = raw
    for field, candidates in zip(_FIELDS, values):
        if not candidates:
            review_reasons.append(f"missing_{field}")
    if len(set(distances)) > 1 or len(set(coins)) > 1:
        review_reasons.append("conflicting_distance_or_coin")
    if distance is not None and coin is not None and scores:
        # Approximation observed in saved runs. Use it as a plausibility check,
        # never as a substitute for the number on the settlement screen.
        estimate = 100 * distance + 20 * coin
        tolerance = max(300, 0.12 * estimate)
        plausible = Counter(s for s in scores if abs(s - estimate) <= tolerance)
        if plausible:
            score = min(plausible, key=lambda s: (-plausible[s], abs(s - estimate)))
            if len(plausible) > 1 and list(plausible.values()).count(plausible[score]) > 1:
                review_reasons.append("conflicting_score_candidates")
        else:
            review_reasons.append("implausible_total_score")
            repairs = {
                int("4" + str(s)[1:]) for s in scores if s >= 90_000 and str(s).startswith("9")
            }
            near = [s for s in repairs if abs(s - estimate) <= max(300, 0.06 * estimate)]
            if len(near) == 1:
                score = near[0]
                review_reasons.append("inferred_score_correction")
    elif len(set(scores)) > 1:
        review_reasons.append("conflicting_score_candidates")

    return SettlementResult(
        distance, coin, score, tuple(lines), raw,
        "consistent" if not review_reasons else ("review" if any(values) else "missing"),
        tuple(review_reasons),
    )


def assess_stored_values(
    distance_m: int | None, coin_point: int | None, total_score: int | None,
) -> SettlementResult:
    """Preserve historical numbers when the original field evidence is unavailable."""
    values = (distance_m, coin_point, total_score)
    fields = tuple([value] if value is not None and value >= 0 else [] for value in values)
    return _assess_values(fields, (), ["missing_ocr_evidence"])


def parse_ocr_lines(lines: Sequence[str]) -> SettlementResult:
    """Parse legacy OCR text; an isolated unlabeled number has no field identity."""
    distances: list[int] = []
    coins: list[int] = []
    scores: list[int] = []
    unanchored: list[tuple[int, int, bool]] = []
    score_rows: list[int] = []
    for idx, raw in enumerate(lines):
        line = raw.strip()
        label = _FIELD_LABEL.match(line)
        if label:
            key = label[1].upper()
            value = _extract_digits(line[label.end():], distance_units=key.startswith("DIST"))
            field = distances if key.startswith("DIST") else coins if key.startswith("COIN") else scores
            if field is scores:
                score_rows.append(idx)
            if value is not None:
                field.append(value)
        elif (value := _extract_digits(line, distance_units=True)) is not None:
            unanchored.append((idx, value, bool(_DISTANCE_UNIT.search(line))))

    issues: list[str] = []
    if len(unanchored) == 2 and score_rows and unanchored[-1][0] < score_rows[0] and not distances and not coins:
        distances.append(unanchored[0][1])
        coins.append(unanchored[1][1])
        if unanchored[1][2]:
            issues.append("ambiguous_field_rows")
    elif len(unanchored) == 3 and not (distances or coins or score_rows):
        distances.append(unanchored[0][1])
        coins.append(unanchored[1][1])
        scores.append(unanchored[2][1])
        if any(row[2] for row in unanchored[1:]):
            issues.append("ambiguous_field_rows")
    else:
        distances.extend(value for _, value, has_unit in unanchored if has_unit)
        if any(not has_unit for _, _, has_unit in unanchored):
            issues.append("ambiguous_field_rows")
    return _assess_values((distances, coins, scores), lines, issues)


def read_settlement(
    frame_bgr: np.ndarray,
    backend: OcrBackend | None = None,
) -> SettlementResult:
    """Read settlement values from a 1280x720 BGR frame using the OCR row coordinates."""
    rows = _ocr_rows(frame_bgr)
    ok, buf = cv2.imencode(".png", _stack_rows(rows))
    if not ok:
        return parse_ocr_lines(())
    ocr = backend if backend is not None else WinRtOcrBackend()
    if not isinstance(ocr, WinRtOcrBackend):
        return parse_ocr_lines(ocr.recognize_png(buf.tobytes()))

    positioned = ocr.recognize_png_with_rows(buf.tobytes())
    cuts = np.cumsum([row.shape[0] for row in rows])
    by_row: list[list[int]] = [[] for _ in rows]
    for y, line in positioned:
        idx = int(np.searchsorted(cuts, y, side="right"))
        label = _FIELD_LABEL.match(line)
        value = _extract_digits(line[label.end():] if label else line, distance_units=idx == 0)
        if idx < len(rows) and value is not None and value not in by_row[idx]:
            by_row[idx].append(value)
    issues = ["conflicting_ocr_row"] if any(len(row) > 1 for row in by_row) else []
    distances, coins, *scores = by_row
    return _assess_values(
        (distances, coins, [value for row in scores for value in row]),
        [line for _, line in positioned],
        issues,
    )
