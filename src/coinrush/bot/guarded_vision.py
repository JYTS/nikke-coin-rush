"""Positive visual evidence for short input-free phases of a guarded round."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from coinrush.bot.guarded_grapple import GrappleContact, visible_grapple_contact
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, FramePerception, GameState


@dataclass(frozen=True)
class GuardedSceneEvidence:
    full_hud: bool = False
    phase_confirmed: bool = False
    rush_flash: bool = False
    rush_roll: bool = False
    confirmed_fall: bool = False
    rush_exit_flash: bool = False
    grapple_contact: GrappleContact | None = None


def _full_game_hud(hsv: np.ndarray) -> bool:
    distance = cv2.inRange(hsv[13:60, 427:550], (12, 100, 145), (40, 255, 255))
    pause = cv2.inRange(hsv[15:58, 782:832], (12, 100, 145), (40, 255, 255))
    gold_counter = cv2.inRange(hsv[22:45, 599:647], (0, 0, 190), (180, 49, 255))
    silver_counter = cv2.inRange(hsv[22:45, 689:725], (0, 0, 190), (180, 49, 255))
    return (
        cv2.countNonZero(distance) >= 1800 and cv2.countNonZero(pause) >= 700
        and cv2.countNonZero(gold_counter) >= 370 and cv2.countNonZero(silver_counter) >= 320
    )


def _rush_timer(hsv: np.ndarray) -> bool:
    slot = hsv[85:94, 523:784]
    blue = cv2.inRange(slot, (86, 80, 95), (125, 255, 255)) != 0
    return float((blue | (slot[:, :, 2] < 95)).mean()) >= 0.88


def _rush_streaks(hsv: np.ndarray) -> bool:
    band = hsv[160:555, 382:899]
    gold = cv2.inRange(band, (9, 70, 180), (38, 255, 255))
    rows = (gold != 0).mean(axis=1) > 0.48
    return int(rows.sum()) >= 80 and sum(int(zone.sum()) >= 10 for zone in np.array_split(rows, 4)) >= 2


def _normal_hp_hud(hsv: np.ndarray, hp_ratio: float | None) -> bool:
    hp_label = cv2.inRange(hsv[64:81, 499:525], (0, 0, 190), (180, 60, 255))
    return (hp_ratio or 0.0) >= 0.03 and cv2.countNonZero(hp_label) >= 18


def is_low_cliff_player(perc: FramePerception, cfg: VisionConfig) -> bool:
    box = perc.player.bbox
    return (
        box is not None and perc.player.detected and not perc.is_rush and not perc.has_ground_under_player
        and perc.next_cliff_dist_px == 0 and box.y1 >= cfg.floor_surface_y - 8 and box.y2 >= cfg.player_y2
    )


def _continuous_cliff_descent(
    perc: FramePerception, previous: FramePerception, earlier: FramePerception | None, cfg: VisionConfig,
) -> bool:
    current, last = perc.player.bbox, previous.player.bbox
    if earlier is None or current is None or last is None or not is_low_cliff_player(perc, cfg):
        return False
    before = earlier.player.bbox
    if before is None or earlier.is_rush or earlier.has_ground_under_player or earlier.next_cliff_dist_px != 0:
        return False
    return (
        not previous.is_rush and not previous.has_ground_under_player and previous.next_cliff_dist_px == 0
        and 10 <= last.y1 - before.y1 <= 70 and last.cy - before.cy >= 8
        and last.y2 >= before.y2 and abs(last.cx - before.cx) <= 28
        and last.y2 >= cfg.floor_surface_y - 10 and 14 <= current.y1 - last.y1 <= 68
        and current.y2 - last.y2 >= 14 and abs(current.cx - last.cx) <= 28
        and any(c.x1 <= current.cx < c.x2 for c in perc.cliffs)
        and any(c.x1 <= last.cx < c.x2 for c in previous.cliffs)
    )


_OUTLINE_KERNEL = np.ones((7, 7), np.uint8)


def _has_avatar_shape(hsv: np.ndarray, patch: BBox, previous: BBox, *, fell: bool) -> bool:
    roi = hsv[patch.y1:patch.y2, patch.x1:patch.x2]
    if roi.size == 0:
        return False
    dark = cv2.inRange(roi, (0, 0, 0), (180, 255, 45))
    hair = cv2.inRange(roi, (11, 25, 125), (42, 180, 255))
    skin = cv2.inRange(roi, (0, 0, 160), (180, 55, 255))
    body = cv2.bitwise_and(hair | skin, cv2.dilate(dark, _OUTLINE_KERNEL))
    shape = cv2.morphologyEx(body, cv2.MORPH_CLOSE, _OUTLINE_KERNEL)
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cx = patch.x1 + x + w / 2
        bottom = patch.y1 + y + h
        if abs(cx - previous.cx) > 38:
            continue
        if fell:
            if not (30 <= w <= 82 and 28 <= h <= 80 and bottom >= previous.y2 + 16):
                continue
            if cv2.contourArea(contour) < 650:
                continue
        elif not (65 <= w <= 112 and 30 <= h <= 74 and w >= 1.25 * h and cv2.contourArea(contour) >= 1100):
            continue
        box = (slice(y, y + h), slice(x, x + w))
        area = w * h
        if (
            cv2.countNonZero(dark[box]) < 0.14 * area
            or cv2.countNonZero(hair[box]) < 0.16 * area
            or cv2.countNonZero(skin[box]) < 0.035 * area
        ):
            continue
        if fell:
            green = cv2.inRange(roi[box], (44, 55, 65), (82, 255, 255))
            if cv2.countNonZero(green) < 8:
                continue
        return True
    return False


def guarded_scene_evidence(
    canvas: np.ndarray, perc: FramePerception, previous: FramePerception | None, cfg: VisionConfig,
    *, check_rush_exit: bool = False, check_grapple: bool = False,
    prior_grapple: GrappleContact | None = None, earlier: FramePerception | None = None,
) -> GuardedSceneEvidence:
    """Inspect additional signs without replacing a failed primary player detection."""
    if perc.state != GameState.PLAYING:
        return GuardedSceneEvidence()
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
    if not _full_game_hud(hsv):
        return GuardedSceneEvidence()
    rush_hud = perc.is_rush and _rush_timer(hsv)
    normal_hud = not perc.is_rush and _normal_hp_hud(hsv, perc.hp_ratio)
    if check_rush_exit and normal_hud and _rush_streaks(hsv):
        return GuardedSceneEvidence(full_hud=True, rush_exit_flash=True)
    if perc.is_rush and (rush_hud or perc.is_rush_transition) and _rush_streaks(hsv):
        return GuardedSceneEvidence(full_hud=True, rush_flash=True)
    if perc.is_transition:
        return GuardedSceneEvidence(full_hud=True)
    last = previous.player.bbox if previous is not None else None
    if normal_hud and (check_grapple or is_low_cliff_player(perc, cfg) or not perc.player.detected):
        grapple = visible_grapple_contact(hsv, perc, last, prior_grapple, cfg)
        if grapple is not None:
            return GuardedSceneEvidence(full_hud=True, phase_confirmed=True, grapple_contact=grapple)
    if perc.player.detected:
        return GuardedSceneEvidence(
            full_hud=True, phase_confirmed=rush_hud or normal_hud,
            confirmed_fall=previous is not None and prior_grapple is None
            and _continuous_cliff_descent(perc, previous, earlier, cfg),
        )
    if previous is None or (last := previous.player.bbox) is None:
        return GuardedSceneEvidence(full_hud=True)
    if rush_hud and previous.is_rush:
        patch = BBox(
            max(cfg.playfield_x1, cfg.player_x1 - 24), max(cfg.player_y1, last.y1 - 56),
            min(cfg.playfield_x2, cfg.player_x2 + 18), min(cfg.player_y2, last.y2 + 52),
        )
        return GuardedSceneEvidence(full_hud=True, rush_roll=_has_avatar_shape(hsv, patch, last, fell=False))

    if (
        prior_grapple is None and not perc.is_rush and not previous.is_rush and not perc.has_ground_under_player
        and perc.next_cliff_dist_px == 0 and previous.next_cliff_dist_px == 0
        and last.y2 >= cfg.floor_surface_y + 18
    ):
        patch = BBox(
            max(cfg.playfield_x1, cfg.player_x1), cfg.player_y2 - 18,
            min(cfg.playfield_x2, cfg.player_x2 + 20), min(canvas.shape[0], cfg.player_y2 + 100),
        )
        return GuardedSceneEvidence(full_hud=True, confirmed_fall=_has_avatar_shape(hsv, patch, last, fell=True))

    return GuardedSceneEvidence(full_hud=True)
