"""Read-only corroboration of a visible grapple in normal gameplay."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, FramePerception


@dataclass(frozen=True)
class GrappleContact:
    claw_x: int
    claw_y: int
    alternate_player: bool

    def follows(self, previous: GrappleContact) -> bool:
        return -90 <= self.claw_x - previous.claw_x <= 18 and abs(self.claw_y - previous.claw_y) <= 16


_OUTLINE = np.ones((7, 7), np.uint8)


def _nearby_player(hsv: np.ndarray, last: BBox, cfg: VisionConfig) -> BBox | None:
    x = max(cfg.playfield_x1, last.x1 - 25)
    y = max(cfg.player_y1, last.y1 - 56)
    roi = hsv[y:min(680, last.y2 + 50), x:min(cfg.playfield_x2, last.x2 + 28)]
    if roi.size == 0:
        return None
    dark = cv2.inRange(roi, (0, 0, 0), (180, 255, 45))
    hair = cv2.inRange(roi, (11, 25, 125), (42, 180, 255))
    skin = cv2.inRange(roi, (0, 0, 160), (180, 55, 255))
    body = cv2.bitwise_and(hair | skin, cv2.dilate(dark, _OUTLINE))
    shape = cv2.morphologyEx(body, cv2.MORPH_CLOSE, _OUTLINE)
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        left, top, width, height = cv2.boundingRect(contour)
        box = BBox(x + left, y + top, x + left + width, y + top + height)
        if not (
            28 <= width <= 90 and 34 <= height <= 120 and cv2.contourArea(contour) >= 800
            and abs(box.cx - last.cx) <= 40 and abs(box.cy - last.cy) <= 70
        ):
            continue
        cut = np.s_[top:top + height, left:left + width]
        if (
            cv2.countNonZero(dark[cut]) >= width * height * 0.14
            and cv2.countNonZero(hair[cut]) >= 240
            and cv2.countNonZero(skin[cut]) >= 110
        ):
            candidates.append(box)
    return min(candidates, key=lambda b: abs(b.cx - last.cx) + abs(b.cy - last.cy), default=None)


def _wire_connects(lines: np.ndarray, x0: int, y0: int, claw_x: int, claw_y: int, player: BBox) -> bool:
    for x1, y1, x2, y2 in lines:
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        x1, x2 = x1 + x0, x2 + x0
        y1, y2 = y1 + y0, y2 + y0
        if (
            y2 - y1 >= 95 and claw_y - 15 <= y1 <= claw_y + 72
            and player.y1 - 32 <= y2 <= player.y2 + 19 and player.x1 - 24 <= x2 <= player.x2 + 32
        ):
            claw_projection = x1 + (x2 - x1) * (claw_y - y1) / (y2 - y1)
            if abs(claw_projection - claw_x) <= 24:
                return True
    return False


def visible_grapple_contact(
    hsv: np.ndarray, perc: FramePerception, last: BBox | None, contact: GrappleContact | None, cfg: VisionConfig,
) -> GrappleContact | None:
    """Require a hooked claw near its lamp and a long line into the player's region."""
    x0 = cfg.playfield_x1
    claws = cv2.inRange(hsv[225:305, x0:cfg.playfield_x2], (107, 40, 48), (136, 210, 150))
    _, _, stats, centers = cv2.connectedComponentsWithStats(claws)
    candidates = []
    for (_, _, width, height, area), (x, y) in zip(stats[1:], centers[1:]):
        if not (140 <= area <= 850 and 9 <= width <= 43 and 10 <= height <= 43):
            continue
        cx, cy = int(round(x)) + x0, int(round(y)) + 225
        on_lamp = any(
            lamp.bbox.x1 - 20 <= cx <= lamp.bbox.x2 + 20 and lamp.bbox.y1 - 40 <= cy <= lamp.bbox.y2 + 12
            for lamp in perc.chandeliers
        )
        continues = contact is not None and GrappleContact(cx, cy, False).follows(contact)
        if on_lamp or continues:
            candidates.append((cx, cy))
    if not candidates:
        return None

    player = perc.player.bbox if perc.player.detected else None
    alternate = player is None or (last is not None and (
        abs(player.cy - last.cy) > 105 or abs(player.cx - last.cx) > 55
    ))
    if alternate:
        player = _nearby_player(hsv, last, cfg) if last is not None else None
    if player is None or player.y2 < 320:
        return None
    y0 = 211
    edges = cv2.Canny(hsv[y0:min(680, player.y2 + 24), x0:cfg.playfield_x2, 2], 35, 95)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 38, minLineLength=85, maxLineGap=9)
    if lines is None:
        return None
    for cx, cy in candidates:
        if _wire_connects(lines.reshape(-1, 4), x0, y0, cx, cy, player):
            return GrappleContact(cx, cy, alternate)
    return None
