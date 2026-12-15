"""Stateless pure-OpenCV perception pipeline for 1280x720 MADE IN RUSH frames."""

from __future__ import annotations

from dataclasses import replace
import time

import cv2
import numpy as np

from coinrush.vision.config import VisionConfig
from coinrush.vision.types import (
    BBox,
    Chandelier,
    CliffSegment,
    Collectible,
    FramePerception,
    GameState,
    Obstacle,
    PlayerState,
)

_KERNEL_5X5 = np.ones((5, 5), np.uint8)
_KERNEL_7X7 = np.ones((7, 7), np.uint8)
_KERNEL_9X9 = np.ones((9, 9), np.uint8)
_KERNEL_LASER = np.ones((5, 15), np.uint8)
_KERNEL_CHANDELIER = np.ones((15, 25), np.uint8)
_SHIELD_RADIUS_PX = 62
_SHIELD_MIN_CENTER_Y = 329
_SHIELD_MAX_CENTER_Y = 485
_SHIELD_TEMPLATE_CENTER = _SHIELD_RADIUS_PX + 3
_SHIELD_TEMPLATE_SIZE = _SHIELD_TEMPLATE_CENTER * 2 + 1
_SHIELD_TEMPLATE = cv2.circle(
    np.zeros((_SHIELD_TEMPLATE_SIZE, _SHIELD_TEMPLATE_SIZE), np.uint8),
    (_SHIELD_TEMPLATE_CENTER, _SHIELD_TEMPLATE_CENTER), _SHIELD_RADIUS_PX, 1, 2,
)
_SHIELD_TEMPLATE_MIN_SCORE = 0.16 * 255 * int(_SHIELD_TEMPLATE.sum())


def _overlaps(a: BBox, b: BBox) -> bool:
    return not (a.x2 <= b.x1 or b.x2 <= a.x1 or a.y2 <= b.y1 or b.y2 <= a.y1)


def _clamp_span(start: int, end: int, limit: int) -> tuple[int, int]:
    """Clamp [start, end) into [0, limit] so slice indices never wrap or invert."""
    s = max(0, min(limit, start))
    e = max(s, min(limit, end))
    return s, e


def _border_dark_frac(v_plane: np.ndarray, x: int, y: int, w: int, h: int, pad: int = 3) -> float:
    """Return fraction of dark outline pixels (V <= 35) in the outer ring around (x, y, w, h)."""
    ph, pw = v_plane.shape
    ox1 = max(0, x - pad)
    oy1 = max(0, y - pad)
    ox2 = min(pw, x + w + pad)
    oy2 = min(ph, y + h + pad)
    patch = v_plane[oy1:oy2, ox1:ox2]
    if patch.size == 0:
        return 0.0
    mask = np.ones(patch.shape, dtype=bool)
    ix1, iy1 = x - ox1, y - oy1
    ix2, iy2 = ix1 + w, iy1 + h
    if ix2 > ix1 and iy2 > iy1:
        mask[iy1:iy2, ix1:ix2] = False
    ring = patch[mask]
    if ring.size == 0:
        return 0.0
    return float((ring <= 35).mean())


def _has_joined_table_pattern(
    drape_band: np.ndarray,
    *,
    clipped_left: bool,
    clipped_right: bool,
) -> bool:
    # The raw mask has a dense red drape under each tabletop, about 39px apart.
    # A wide, solid red band has no distinct drapes.
    drape_columns = np.count_nonzero(drape_band, axis=0) >= 8
    edges = np.flatnonzero(np.diff(drape_columns, prepend=False, append=False))
    centers = [
        (start + end) // 2
        for start, end in edges.reshape(-1, 2)
        if 6 <= end - start <= 20
    ]
    if len(centers) < 2:
        return False

    # Ensure the drapes span the contour. At a playfield edge a drape may be cut off.
    return (
        centers[0] <= (44 if clipped_left else 36)
        and drape_band.shape[1] - centers[-1] <= (44 if clipped_right else 36)
        and all(35 <= right - left <= 43 for left, right in zip(centers, centers[1:]))
    )


class TerminalStateGuard:
    """Require a visible player on consecutive gameplay frames after possible death."""

    _RECOVERY_FRAMES = 3

    def __init__(self, target_fps: int) -> None:
        self._max_recovery_gap_s = max(0.15, 2.0 / max(1, target_fps))
        self._awaiting_recovery = False
        self._recovery_frames = 0
        self._last_recovery_t: float | None = None

    def interrupt(self) -> None:
        """Discard a partial confirmation when continuous observation is lost."""
        self._recovery_frames = 0
        self._last_recovery_t = None

    def update(self, t: float, perception: FramePerception) -> FramePerception:
        state = perception.state
        if state in (GameState.GAME_OVER_PENDING, GameState.SETTLEMENT):
            self._awaiting_recovery = True
            self.interrupt()
        elif state == GameState.COUNTDOWN:
            self._awaiting_recovery = False
            self.interrupt()
        elif self._awaiting_recovery:
            if state != GameState.PLAYING:
                self.interrupt()
            else:
                if perception.player.detected and not perception.is_transition:
                    if self._last_recovery_t is not None and (t - self._last_recovery_t) > self._max_recovery_gap_s:
                        self.interrupt()
                    self._recovery_frames += 1
                    self._last_recovery_t = t
                else:
                    self.interrupt()
                if self._recovery_frames < self._RECOVERY_FRAMES:
                    return replace(perception, state=GameState.GAME_OVER_PENDING)
                self._awaiting_recovery = False
        return perception


class VisionDetector:
    """Stateless rule-based detector operating on normalized 1280x720 uint8 BGR frames."""

    def __init__(self, cfg: VisionConfig | None = None) -> None:
        self._cfg = cfg if cfg is not None else VisionConfig()
        self._floor_close_kernel = np.ones((1, self._cfg.floor_close_width), np.uint8)

    @property
    def config(self) -> VisionConfig:
        return self._cfg

    def analyze(self, frame_bgr: np.ndarray) -> FramePerception:
        """Analyze a single ``(720, 1280, 3)`` uint8 BGR frame without cross-frame state."""
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape != (720, 1280, 3)
            or frame_bgr.dtype != np.uint8
        ):
            raise ValueError(
                f"Expected (720, 1280, 3) uint8 BGR frame, got shape={getattr(frame_bgr, 'shape', None)} dtype={getattr(frame_bgr, 'dtype', None)}"
            )

        t0 = time.perf_counter()
        cfg = self._cfg
        ox = cfg.playfield_x1
        pf_bgr = frame_bgr[:, ox : cfg.playfield_x2]
        pf_w = pf_bgr.shape[1]
        if pf_bgr.size == 0:
            return self._short_circuit(GameState.UNKNOWN, None, t0)

        # 1. Fast LOADING check on subsampled playfield
        mean_bgr, std_bgr = cv2.meanStdDev(pf_bgr[::4, ::4])
        if float(std_bgr.max()) < cfg.loading_std_threshold and float(mean_bgr.mean()) < 25.0:
            return self._short_circuit(GameState.LOADING, None, t0)

        # 2. Single HSV conversion of the 544x720 playfield (reused for SETTLEMENT + PLAYING)
        pf_hsv = cv2.cvtColor(pf_bgr, cv2.COLOR_BGR2HSV)

        if self._is_pause_dialog(pf_hsv, ox):
            return self._short_circuit(GameState.PAUSED, None, t0)

        # 3. SETTLEMENT check (low-saturation white panel + black '训练结果' top banner,
        #    or high pure-white coverage >= max(0.45, threshold) during card slide-in)
        sx1, sx2 = _clamp_span(480 - ox, 800 - ox, pf_w)
        settle_roi_hsv = pf_hsv[150:620, sx1:sx2]
        bx1, bx2 = _clamp_span(545 - ox, 735 - ox, pf_w)
        banner_bgr = pf_bgr[68:108, bx1:bx2]
        if settle_roi_hsv.size > 0:
            white_frac = float(((settle_roi_hsv[:, :, 1] <= 40) & (settle_roi_hsv[:, :, 2] >= 215)).mean())
            banner_dark = (
                float((cv2.cvtColor(banner_bgr, cv2.COLOR_BGR2GRAY) < 40).mean())
                if banner_bgr.size > 0
                else 0.0
            )
            if (white_frac > cfg.settlement_white_frac and banner_dark >= 0.45) or (
                white_frac >= max(0.45, cfg.settlement_white_frac)
            ):
                # An achromatic flash also brightens the margins outside the card.
                wide_roi = pf_hsv[150:620]
                wide_white = (wide_roi[:, :, 1] <= 40) & (wide_roi[:, :, 2] >= 215)
                if sx1 >= 16 and pf_w - sx2 >= 16 and float(wide_white.mean()) >= 0.90:
                    return self._short_circuit(GameState.PLAYING, None, t0, is_transition=True)
                return self._short_circuit(GameState.SETTLEMENT, None, t0)

        # 4. Top HUD presence check (yellow distance banner OR orange pause button)
        if not self._has_top_hud(pf_hsv, ox):
            return self._short_circuit(GameState.UNKNOWN, None, t0)

        # 5. HP ratio
        hp_ratio = self._read_hp_ratio(pf_hsv, ox)

        # 6. COUNTDOWN check (3-2-1-GO! film-reel box)
        if hp_ratio >= 0.95 and self._is_countdown(pf_hsv, ox):
            return self._short_circuit(GameState.COUNTDOWN, hp_ratio, t0)

        # 7. RUSH bonus mode & golden speed-line transition flash checks
        is_rush = self._is_rush_mode(pf_hsv, ox)
        is_transition = self._is_transition_flash(pf_hsv, ox)
        if is_transition:
            return FramePerception(
                state=GameState.PLAYING,
                hp_ratio=hp_ratio,
                player=PlayerState(detected=False, bbox=None, feet_y=None, on_ground=False, shielded=False),
                has_ground_under_player=True,
                cliffs=(),
                next_cliff_dist_px=None,
                obstacles=(),
                chandeliers=(),
                collectibles=(),
                infer_ms=(time.perf_counter() - t0) * 1000.0,
                is_rush=is_rush,
                is_transition=True,
                is_rush_transition=True,
            )

        state = GameState.PLAYING if is_rush else (GameState.GAME_OVER_PENDING if hp_ratio <= 0.01 else GameState.PLAYING)

        # 8. Ground & cliffs + Obstacles (skipped in RUSH mode: continuous neon floor, no cliffs/obstacles)
        if is_rush:
            has_ground_under_player, cliffs, next_cliff_dist_px = True, (), None
            obstacles, laser_bboxes = (), []
        else:
            has_ground_under_player, cliffs, next_cliff_dist_px = self._detect_ground_and_cliffs(
                pf_bgr, ox
            )
            obstacles, laser_bboxes = self._detect_obstacles(pf_hsv, ox)

        # 9. Chandeliers
        chandeliers = self._detect_chandeliers(pf_hsv, ox)

        # 10. Collectibles (coins & pickups)
        collectibles = self._detect_collectibles(pf_hsv, ox, chandeliers)

        # 11. Player (Ade) + shield bubble
        player = self._detect_player(
            pf_hsv,
            ox,
            has_ground_under_player=has_ground_under_player,
            laser_bboxes=laser_bboxes,
            collectibles=collectibles,
        )
        if state == GameState.PLAYING and not has_ground_under_player and chandeliers:
            shield_y, unboxed_y = self._shield_centers(
                pf_hsv, ox, player.bbox,
                allow_unboxed=any(cl.x1 <= cfg.ref_player_x < cl.x2 for cl in cliffs),
            )
            if shield_y is not None or unboxed_y is not None:
                player = replace(player, shield_center_y=shield_y, unboxed_shield_center_y=unboxed_y)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return FramePerception(
            state=state,
            hp_ratio=hp_ratio,
            player=player,
            has_ground_under_player=has_ground_under_player,
            cliffs=cliffs,
            next_cliff_dist_px=next_cliff_dist_px,
            obstacles=obstacles,
            chandeliers=chandeliers,
            collectibles=collectibles,
            infer_ms=infer_ms,
            is_rush=is_rush,
            is_transition=False,
            rush_ending=is_rush and self._rush_timer_nearly_empty(pf_hsv, ox),
        )

    @staticmethod
    def _short_circuit(
        state: GameState, hp_ratio: float | None, t0: float, *, is_transition: bool = False
    ) -> FramePerception:
        return FramePerception(
            state=state,
            hp_ratio=hp_ratio,
            player=PlayerState(detected=False, bbox=None, feet_y=None, on_ground=False, shielded=False),
            has_ground_under_player=False,
            cliffs=(),
            next_cliff_dist_px=None,
            obstacles=(),
            chandeliers=(),
            collectibles=(),
            infer_ms=(time.perf_counter() - t0) * 1000.0,
            is_transition=is_transition,
        )

    @staticmethod
    def _has_top_hud(pf_hsv: np.ndarray, ox: int) -> bool:
        pw = pf_hsv.shape[1]
        y1, y2 = 15, 75
        lx1, lx2 = _clamp_span(420 - ox, 560 - ox, pw)
        if lx2 > lx1:
            yellow = cv2.inRange(pf_hsv[y1:y2, lx1:lx2], (18, 160, 160), (34, 255, 255))
            if int(cv2.countNonZero(yellow)) >= 80:
                return True
        rx1, rx2 = _clamp_span(780 - ox, 835 - ox, pw)
        if rx2 > rx1:
            orange = cv2.inRange(pf_hsv[y1:y2, rx1:rx2], (8, 160, 160), (22, 255, 255))
            return int(cv2.countNonZero(orange)) >= 80
        return False

    def _read_hp_ratio(self, pf_hsv: np.ndarray, ox: int) -> float:
        cfg = self._cfg
        pw = pf_hsv.shape[1]
        hx1, hx2 = _clamp_span(cfg.hp_x1 - ox, cfg.hp_x2 - ox, pw)
        hy1, hy2 = _clamp_span(cfg.hp_y1, cfg.hp_y2, pf_hsv.shape[0])
        roi = pf_hsv[hy1:hy2, hx1:hx2]
        if roi.size == 0:
            return 0.0
        blue = cv2.inRange(roi, (95, 130, 140), (125, 255, 255))
        org1 = cv2.inRange(roi, (0, 140, 140), (22, 255, 255))
        org2 = cv2.inRange(roi, (168, 140, 140), (180, 255, 255))
        filled = cv2.bitwise_or(blue, cv2.bitwise_or(org1, org2))
        col_fill = (filled > 0).mean(axis=0) > 0.35
        return float(col_fill.mean())

    @staticmethod
    def _is_rush_mode(pf_hsv: np.ndarray, ox: int) -> bool:
        """Detect the large cyan blueprint RUSH badge at top-left of playfield."""
        rx1, rx2 = _clamp_span(440 - ox, 505 - ox, pf_hsv.shape[1])
        roi = pf_hsv[58:122, rx1:rx2]
        if roi.size == 0:
            return False
        cyan = cv2.inRange(roi, (85, 110, 140), (112, 255, 255))
        return int(cv2.countNonZero(cyan)) >= 700

    @staticmethod
    def _rush_timer_nearly_empty(pf_hsv: np.ndarray, ox: int) -> bool:
        # Ignore the blueprint icon over the left end of the bar. The remaining
        # 12 px are about one claw flight and a short pull before the scene ends.
        if ox > 514 or ox + pf_hsv.shape[1] < 790:
            return False
        x1, x2 = 514 - ox, 790 - ox
        slot = pf_hsv[85:93, x1:x2]
        border = pf_hsv[98:103, x1:x2, 2]
        if float((slot[:, :, 2] < 86).mean()) < 0.85 or float((border >= 86).mean()) < 0.18:
            return False
        blue = cv2.inRange(slot, (97, 120, 140), (123, 255, 255))
        return int(np.count_nonzero(np.count_nonzero(blue, axis=0) >= 4)) <= 2

    @staticmethod
    def _is_transition_flash(pf_hsv: np.ndarray, ox: int) -> bool:
        """Detect full-screen golden speed-line transition flash on RUSH entry/exit."""
        tx1, tx2 = _clamp_span(480 - ox, 800 - ox, pf_hsv.shape[1])
        roi = pf_hsv[150:620, tx1:tx2]
        if roi.size == 0:
            return False
        gold = cv2.inRange(roi, (10, 80, 200), (38, 255, 255))
        return float((gold > 0).mean()) >= 0.25

    @staticmethod
    def _is_pause_dialog(pf_hsv: np.ndarray, ox: int) -> bool:
        # The short pause card has a dark title at mid-screen and a white X on a
        # dark tile. The taller results card has its title at the top and no X.
        if ox > 475 or ox + pf_hsv.shape[1] < 821:
            return False
        close = pf_hsv[242:269, 789 - ox : 821 - ox]
        if float((close[:, :, 2] <= 85).mean()) < 0.50:
            return False
        close_white = (close[:, :, 1] <= 42) & (close[:, :, 2] >= 216)
        if float(close_white.mean()) < 0.08:
            return False
        title = pf_hsv[242:267, 596 - ox : 703 - ox, 2]
        if float((title <= 85).mean()) < 0.50:
            return False
        body = pf_hsv[275:400:3, 475 - ox : 805 - ox : 3]
        return float(((body[:, :, 1] <= 42) & (body[:, :, 2] >= 216)).mean()) >= 0.65

    def _is_countdown(self, pf_hsv: np.ndarray, ox: int) -> bool:
        pw = pf_hsv.shape[1]
        x1, x2 = _clamp_span(490 - ox, 790 - ox, pw)
        roi = pf_hsv[220:440, x1:x2]
        if roi.size == 0:
            return False
        blue = cv2.inRange(roi, (95, 110, 80), (122, 255, 255))
        yellow = cv2.inRange(roi, (18, 170, 160), (34, 255, 255))
        b_cnt = int(cv2.countNonZero(blue))
        y_cnt = int(cv2.countNonZero(yellow))
        if b_cnt < 500 or y_cnt < 500:
            return False
        return (b_cnt + y_cnt) / float(roi.shape[0] * roi.shape[1]) >= self._cfg.countdown_box_frac

    def _detect_ground_and_cliffs(
        self,
        pf_bgr: np.ndarray,
        ox: int,
    ) -> tuple[bool, tuple[CliffSegment, ...], float | None]:
        cfg = self._cfg
        pad = 4
        x_start = ox + pad
        band = pf_bgr[cfg.floor_y1 : cfg.floor_y2, pad : pf_bgr.shape[1] - pad]
        w = band.shape[1]
        if w <= 0:
            return False, (), None

        b = band[:, :, 0].astype(np.int16)
        g = band[:, :, 1].astype(np.int16)
        r = band[:, :, 2].astype(np.int16)
        carpet = (r > 110) & ((r - b) > 55) & ((r - g) > 55)
        col_has_floor = (carpet.mean(axis=0) >= 0.25).astype(np.uint8).reshape(1, w)
        closed = cv2.morphologyEx(col_has_floor, cv2.MORPH_CLOSE, self._floor_close_kernel).ravel()

        # Bridge narrow interior dropouts (<75px, e.g. heal/shield aura over floor) while
        # preserving edge-entering/exiting cliffs (>= min_cliff_width) at viewport borders.
        min_interior_cliff = max(cfg.min_cliff_width, 75)
        in_gap = False
        gap_start = 0
        for i, val in enumerate(closed):
            if val == 0 and not in_gap:
                in_gap = True
                gap_start = i
            elif val != 0 and in_gap:
                if gap_start > 0 and (i - gap_start) < min_interior_cliff:
                    closed[gap_start:i] = 1
                in_gap = False

        # Check ground under player
        rel_ref = cfg.ref_player_x - x_start
        p1 = max(0, rel_ref - 18)
        p2 = min(w, rel_ref + 19)
        has_ground_under_player = bool(p2 > p1 and closed[p1:p2].mean() >= 0.5)

        # Find contiguous False spans >= min_cliff_width
        cliffs: list[CliffSegment] = []
        in_gap = False
        gap_start = 0
        for i, val in enumerate(closed):
            if val == 0 and not in_gap:
                in_gap = True
                gap_start = i
            elif val != 0 and in_gap:
                if i - gap_start >= cfg.min_cliff_width:
                    cliffs.append(CliffSegment(x1=x_start + gap_start, x2=x_start + i))
                in_gap = False
        if in_gap and w - gap_start >= cfg.min_cliff_width:
            cliffs.append(CliffSegment(x1=x_start + gap_start, x2=x_start + w))

        next_dist: float | None = None
        for c in cliffs:
            if c.x2 > cfg.ref_player_x:
                next_dist = 0.0 if c.x1 <= cfg.ref_player_x else float(c.x1 - cfg.ref_player_x)
                break

        return has_ground_under_player, tuple(cliffs), next_dist

    def _detect_obstacles(
        self,
        pf_hsv: np.ndarray,
        ox: int,
    ) -> tuple[tuple[Obstacle, ...], list[BBox]]:
        cfg = self._cfg
        pad = 4
        x_start = ox + pad
        pw = pf_hsv.shape[1] - 2 * pad
        if pw <= 0:
            return (), []

        obstacles: list[Obstacle] = []
        laser_bboxes: list[BBox] = []

        # Green horizontal lasers
        ly1 = 525
        laser_roi = pf_hsv[ly1:568, pad : pad + pw]
        green = cv2.inRange(laser_roi, (48, 160, 150), (80, 255, 255))
        green_closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, _KERNEL_LASER)
        contours, _ = cv2.findContours(green_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= 25 and h >= 5:
                bbox = BBox(x_start + x, ly1 + y, x_start + x + w, ly1 + y + h)
                laser_bboxes.append(bbox)
                obstacles.append(
                    Obstacle(kind="laser", bbox=bbox, dist_px=float(bbox.x1 - cfg.ref_player_x))
                )

        # Red table obstacles (exclude laser stanchion red caps and red carpet at y>=565)
        ty1 = 515
        ty2 = min(563, cfg.floor_y1)
        if ty2 > ty1:
            table_roi = pf_hsv[ty1:ty2, pad : pad + pw]
            red1 = cv2.inRange(table_roi, (0, 145, 100), (10, 255, 255))
            red2 = cv2.inRange(table_roi, (170, 145, 100), (180, 255, 255))
            red = cv2.bitwise_or(red1, red2)
            for lb in laser_bboxes:
                lx1 = max(0, lb.x1 - 14 - x_start)
                lx2 = min(pw, lb.x2 + 14 - x_start)
                if lx2 > lx1:
                    red[:, lx1:lx2] = 0
            red_closed = cv2.morphologyEx(red, cv2.MORPH_CLOSE, _KERNEL_5X5)
            t_contours, _ = cv2.findContours(red_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in t_contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 28 or not 18 <= h <= 65 or cv2.contourArea(cnt) < 150:
                    continue
                if w > 95 and (
                    ty1 + y > 536
                    or not _has_joined_table_pattern(
                        red[543 - ty1 : 556 - ty1, x : x + w],
                        clipped_left=(x == 0),
                        clipped_right=(x + w == pw),
                    )
                ):
                    continue
                bbox = BBox(x_start + x, ty1 + y, x_start + x + w, ty1 + y + h)
                obstacles.append(
                    Obstacle(kind="table", bbox=bbox, dist_px=float(bbox.x1 - cfg.ref_player_x))
                )

        obstacles.sort(key=lambda o: o.bbox.x1)
        return tuple(obstacles), laser_bboxes

    def _detect_chandeliers(self, pf_hsv: np.ndarray, ox: int) -> tuple[Chandelier, ...]:
        cfg = self._cfg
        pad = 4
        x_start = ox + pad
        pw = pf_hsv.shape[1] - 2 * pad
        if pw <= 0:
            return ()

        y1, y2 = cfg.chandelier_y1, cfg.chandelier_y2
        roi = pf_hsv[y1:y2, pad : pad + pw]
        lamps = cv2.inRange(roi, (15, 15, 205), (42, 155, 255))
        outline = (roi[:, :, 2] <= 28).astype(np.uint8) * 255
        outline_dil = cv2.dilate(outline, _KERNEL_5X5)
        lamp_near_outline = cv2.bitwise_and(lamps, outline_dil)
        grouped = cv2.morphologyEx(lamp_near_outline, cv2.MORPH_CLOSE, _KERNEL_CHANDELIER)
        contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        chandeliers: list[Chandelier] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (55 <= w <= 165 and 45 <= h <= 160):
                continue
            lamp_px = int(cv2.countNonZero(lamps[y : y + h, x : x + w]))
            if lamp_px < 120:
                continue
            bbox = BBox(x_start + x, y1 + y, x_start + x + w, y1 + y + h)
            chandeliers.append(
                Chandelier(
                    bbox=bbox,
                    anchor_x=bbox.cx,
                    anchor_y=float(bbox.y2),
                    dist_px=bbox.cx - cfg.ref_player_x,
                )
            )
        chandeliers.sort(key=lambda c: c.bbox.x1)
        return tuple(chandeliers)

    def _detect_collectibles(
        self,
        pf_hsv: np.ndarray,
        ox: int,
        chandeliers: tuple[Chandelier, ...],
    ) -> tuple[Collectible, ...]:
        cfg = self._cfg
        pad = 4
        x_start = ox + pad
        pw = pf_hsv.shape[1] - 2 * pad
        if pw <= 0:
            return ()

        y1, y2 = 185, 565
        roi = pf_hsv[y1:y2, pad : pad + pw]
        v_plane = roi[:, :, 2]
        chand_boxes = [c.bbox for c in chandeliers]
        items: list[Collectible] = []

        # Gold coins (no morphological closing before contours)
        gold = cv2.inRange(roi, (16, 140, 130), (30, 255, 255))
        g_cnts, _ = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in g_cnts:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (22 <= w <= 48 and 22 <= h <= 48):
                continue
            ratio = w / float(h)
            if not (0.7 <= ratio <= 1.4):
                continue
            if cv2.contourArea(cnt) < 220:
                continue
            bbox = BBox(x_start + x, y1 + y, x_start + x + w, y1 + y + h)
            if any(_overlaps(bbox, cb) for cb in chand_boxes):
                continue
            if _border_dark_frac(v_plane, x, y, w, h) < 0.12:
                continue
            items.append(Collectible(kind="gold_coin", bbox=bbox))

        # Silver coins (no morphological closing before contours)
        silver = cv2.inRange(roi, (0, 0, 120), (180, 55, 235))
        s_cnts, _ = cv2.findContours(silver, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in s_cnts:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (22 <= w <= 48 and 22 <= h <= 48):
                continue
            ratio = w / float(h)
            if not (0.7 <= ratio <= 1.4):
                continue
            if cv2.contourArea(cnt) < 220:
                continue
            if _border_dark_frac(v_plane, x, y, w, h) < 0.15:
                continue
            bbox = BBox(x_start + x, y1 + y, x_start + x + w, y1 + y + h)
            items.append(Collectible(kind="silver_coin", bbox=bbox))

        # Shield pickup (purple glow)
        purple = cv2.inRange(roi, (130, 130, 130), (165, 255, 255))
        purple_closed = cv2.morphologyEx(purple, cv2.MORPH_CLOSE, _KERNEL_5X5)
        p_cnts, _ = cv2.findContours(purple_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in p_cnts:
            x, y, w, h = cv2.boundingRect(cnt)
            if 18 <= w <= 65 and 18 <= h <= 65 and cv2.contourArea(cnt) >= 180:
                items.append(
                    Collectible(kind="shield", bbox=BBox(x_start + x, y1 + y, x_start + x + w, y1 + y + h))
                )

        # Magnet pickup (co-located red + blue within one compact bbox)
        red1 = cv2.inRange(roi, (0, 160, 140), (10, 255, 255))
        red2 = cv2.inRange(roi, (170, 160, 140), (180, 255, 255))
        mag_red = cv2.bitwise_or(red1, red2)
        mag_blue = cv2.inRange(roi, (100, 160, 150), (125, 255, 255))
        mag_union = cv2.morphologyEx(cv2.bitwise_or(mag_red, mag_blue), cv2.MORPH_CLOSE, _KERNEL_7X7)
        m_cnts, _ = cv2.findContours(mag_union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        magnet_boxes: list[BBox] = []
        for cnt in m_cnts:
            x, y, w, h = cv2.boundingRect(cnt)
            if 20 <= w <= 65 and 20 <= h <= 65 and cv2.contourArea(cnt) >= 160:
                if (
                    int(cv2.countNonZero(mag_red[y : y + h, x : x + w])) >= 40
                    and int(cv2.countNonZero(mag_blue[y : y + h, x : x + w])) >= 40
                ):
                    mb = BBox(x_start + x, y1 + y, x_start + x + w, y1 + y + h)
                    magnet_boxes.append(mb)
                    items.append(Collectible(kind="magnet", bbox=mb))

        # Blueprint pickup (calibrated royal-blue compact scroll; excludes magnets & wide neon signs)
        bp_blue = cv2.inRange(roi, (104, 120, 130), (118, 255, 255))
        bp_closed = cv2.morphologyEx(bp_blue, cv2.MORPH_CLOSE, _KERNEL_5X5)
        bp_cnts, _ = cv2.findContours(bp_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in bp_cnts:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (16 <= w <= 28 and 18 <= h <= 34):
                continue
            bpx = int(cv2.countNonZero(bp_blue[y : y + h, x : x + w]))
            if bpx < 200 or (bpx / float(w * h)) < 0.42:
                continue
            if int(cv2.countNonZero(mag_red[y : y + h, x : x + w])) >= 20:
                continue
            if _border_dark_frac(v_plane, x, y, w, h) < 0.15:
                continue
            bbox = BBox(x_start + x, y1 + y, x_start + x + w, y1 + y + h)
            if any(_overlaps(bbox, mb) for mb in magnet_boxes):
                continue
            items.append(Collectible(kind="blueprint", bbox=bbox))

        # Chocolate pickup (calibrated neon-green glow + red wrapper core above laser band y < 525)
        choc_h = max(0, min(525, y2) - y1)
        if choc_h > 0:
            choc_roi = pf_hsv[y1 : y1 + choc_h, pad : pad + pw]
            choc_green = cv2.inRange(choc_roi, (52, 110, 110), (86, 255, 255))
            choc_red1 = cv2.inRange(choc_roi, (0, 140, 100), (12, 255, 255))
            choc_red2 = cv2.inRange(choc_roi, (168, 140, 100), (180, 255, 255))
            choc_red = cv2.bitwise_or(choc_red1, choc_red2)
            choc_closed = cv2.morphologyEx(choc_green, cv2.MORPH_CLOSE, _KERNEL_9X9)
            c_cnts, _ = cv2.findContours(choc_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in c_cnts:
                x, y, w, h = cv2.boundingRect(cnt)
                if not (22 <= w <= 56 and 22 <= h <= 56):
                    continue
                if (
                    int(cv2.countNonZero(choc_green[y : y + h, x : x + w])) >= 85
                    and int(cv2.countNonZero(choc_red[y : y + h, x : x + w])) >= 50
                ):
                    bbox = BBox(x_start + x, y1 + y, x_start + x + w, y1 + y + h)
                    if any(_overlaps(bbox, mb) for mb in magnet_boxes):
                        continue
                    items.append(Collectible(kind="chocolate", bbox=bbox))

        items.sort(key=lambda c: c.bbox.x1)
        return tuple(items)

    def _detect_player(
        self,
        pf_hsv: np.ndarray,
        ox: int,
        has_ground_under_player: bool,
        laser_bboxes: list[BBox],
        collectibles: tuple[Collectible, ...],
    ) -> PlayerState:
        cfg = self._cfg
        pw = pf_hsv.shape[1]
        ph = pf_hsv.shape[0]
        px1, px2 = _clamp_span(cfg.player_x1 - ox, cfg.player_x2 - ox, pw)
        py1, py2 = _clamp_span(cfg.player_y1, cfg.player_y2, ph)
        roi = pf_hsv[py1:py2, px1:px2]
        if roi.size == 0:
            return PlayerState(detected=False, bbox=None, feet_y=None, on_ground=False, shielded=False)
        roi_x0 = ox + px1

        # Orientation-invariant hair/skin + thick black cartoon outline
        hair = cv2.inRange(roi, (18, 55, 145), (36, 165, 255))
        skin = cv2.inRange(roi, (0, 0, 185), (180, 55, 255))
        body_colors = cv2.bitwise_or(hair, skin)
        outline = (roi[:, :, 2] <= 32).astype(np.uint8) * 255
        outline_dil = cv2.dilate(outline, _KERNEL_5X5)
        # Subtract lasers & coins overlapping player band before outline gating
        clean_body = body_colors.copy()
        for lb in laser_bboxes:
            lx1 = max(0, lb.x1 - roi_x0)
            lx2 = min(roi.shape[1], lb.x2 - roi_x0)
            ly1 = max(0, lb.y1 - py1)
            ly2 = min(roi.shape[0], lb.y2 - py1)
            if lx2 > lx1 and ly2 > ly1:
                clean_body[ly1:ly2, lx1:lx2] = 0
        for item in collectibles:
            cb = item.bbox
            cx1 = max(0, cb.x1 - roi_x0)
            cx2 = min(roi.shape[1], cb.x2 - roi_x0)
            cy1 = max(0, cb.y1 - py1)
            cy2 = min(roi.shape[0], cb.y2 - py1)
            if cx2 > cx1 and cy2 > cy1:
                clean_body[cy1:cy2, cx1:cx2] = 0

        # Suppress tutorial TAP/HOLD white-red / white-cyan popups
        pure_white = cv2.inRange(roi, (0, 0, 238), (180, 30, 255))
        tut_red1 = cv2.inRange(roi, (0, 170, 170), (10, 255, 255))
        tut_red2 = cv2.inRange(roi, (170, 170, 170), (180, 255, 255))
        tut_cyan = cv2.inRange(roi, (84, 150, 170), (104, 255, 255))
        tut_accent = cv2.dilate(
            cv2.bitwise_or(cv2.bitwise_or(tut_red1, tut_red2), tut_cyan),
            _KERNEL_5X5,
        )
        tut_mask = cv2.bitwise_and(pure_white, tut_accent)
        clean_body[tut_mask > 0] = 0

        player_mask = cv2.bitwise_and(clean_body, outline_dil)

        # Green eyes bonus (excluding lasers)
        eyes = cv2.inRange(roi, (52, 60, 65), (85, 255, 255))
        for lb in laser_bboxes:
            lx1 = max(0, lb.x1 - roi_x0)
            lx2 = min(roi.shape[1], lb.x2 - roi_x0)
            ly1 = max(0, lb.y1 - py1)
            ly2 = min(roi.shape[0], lb.y2 - py1)
            if lx2 > lx1 and ly2 > ly1:
                eyes[ly1:ly2, lx1:lx2] = 0

        def _pick_player_bbox(mask: np.ndarray, *, max_w: int, min_h: int, max_h: int, min_area: float) -> BBox | None:
            clustered = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL_5X5)
            contours, _ = cv2.findContours(clustered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            picked: BBox | None = None
            best_score = -1.0
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                area = cv2.contourArea(cnt)
                if not (16 <= w <= max_w and min_h <= h <= max_h and area >= min_area):
                    continue
                eye_px = int(cv2.countNonZero(eyes[y : y + h, x : x + w]))
                score = area + 6.0 * eye_px
                if score > best_score:
                    best_score = score
                    picked = BBox(
                        roi_x0 + x,
                        py1 + y,
                        roi_x0 + x + w,
                        py1 + y + h,
                    )
            return picked

        best_bbox = _pick_player_bbox(player_mask, max_w=90, min_h=20, max_h=135, min_area=150)

        if best_bbox is None:
            # Secondary fallback when heavily occluded or blinking: green eyes cluster
            eyes_closed = cv2.morphologyEx(eyes, cv2.MORPH_CLOSE, _KERNEL_7X7)
            e_cnts, _ = cv2.findContours(eyes_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_eye_area = 0.0
            for cnt in e_cnts:
                area = cv2.contourArea(cnt)
                if area >= 10 and area > best_eye_area:
                    x, y, w, h = cv2.boundingRect(cnt)
                    if w <= 35 and h <= 35:
                        best_eye_area = area
                        best_bbox = BBox(
                            max(roi_x0, roi_x0 + x - 14),
                            max(py1, py1 + y - 16),
                            min(roi_x0 + roi.shape[1], roi_x0 + x + w + 14),
                            min(py1 + roi.shape[0], py1 + y + h + 20),
                        )

        if best_bbox is None:
            # Tertiary fallback for post-damage blinking / bright coin aura where dark outline fades
            soft_outline = (roi[:, :, 2] <= 120).astype(np.uint8) * 255
            soft_dil = cv2.dilate(soft_outline, _KERNEL_5X5)
            soft_mask = cv2.bitwise_and(clean_body, soft_dil)
            best_bbox = _pick_player_bbox(soft_mask, max_w=85, min_h=22, max_h=115, min_area=160)

        if best_bbox is None:
            return PlayerState(detected=False, bbox=None, feet_y=None, on_ground=False, shielded=False)

        feet_y = float(best_bbox.y2)
        on_ground = has_ground_under_player and abs(feet_y - cfg.floor_surface_y) <= cfg.on_ground_tol_y
        shielded = self._has_shield_ring(pf_hsv, ox, best_bbox)
        return PlayerState(
            detected=True,
            bbox=best_bbox,
            feet_y=feet_y,
            on_ground=on_ground,
            shielded=shielded,
        )

    def _shield_centers(
        self, pf_hsv: np.ndarray, ox: int, bbox: BBox | None, *, allow_unboxed: bool,
    ) -> tuple[float | None, float | None]:
        cy = round(bbox.cy) if bbox is not None and _SHIELD_MIN_CENTER_Y <= bbox.cy <= _SHIELD_MAX_CENTER_Y else None
        if cy is None and not allow_unboxed:
            return None, None

        cx = self._cfg.ref_player_x - ox
        x1, x2 = _clamp_span(cx - 73, cx + 74, pf_hsv.shape[1])
        if x2 - x1 < _SHIELD_TEMPLATE_SIZE:
            return None, None

        wide_y1 = _SHIELD_MIN_CENTER_Y - _SHIELD_TEMPLATE_CENTER
        wide_y2 = _SHIELD_MAX_CENTER_Y + _SHIELD_TEMPLATE_CENTER + 1
        y1, y2 = wide_y1, wide_y2
        if cy is not None:
            local_y1, local_y2 = cy - 110, cy + 111
            y1, y2 = local_y1, local_y2
            if allow_unboxed:
                y1, y2 = min(y1, wide_y1), max(y2, wide_y2)

        # Both searches share the same cyan mask. Keep the original body
        # window and try the wider window only if the body fit fails.
        cyan = cv2.inRange(pf_hsv[y1:y2, x1:x2], (80, 48, 150), (105, 255, 255))
        if cy is not None:
            shield_y = self._match_shield_center(cyan[local_y1 - y1:local_y2 - y1], local_y1)
            if shield_y is not None:
                return shield_y, None
        if allow_unboxed:
            return None, self._match_shield_center(cyan[wide_y1 - y1:wide_y2 - y1], wide_y1, unboxed=True)
        return None, None

    @staticmethod
    def _match_shield_center(cyan: np.ndarray, y1: int, *, unboxed: bool = False) -> float | None:
        """Localize the upper shield arc even when the lower arc is occluded."""
        min_score = _SHIELD_TEMPLATE_MIN_SCORE * (2 if unboxed else 1)
        # Each nonzero pixel can contribute at most 255 to any match.
        if cv2.countNonZero(cyan) < max(150, int(min_score / 255)):
            return None
        scores = cv2.matchTemplate(cyan, _SHIELD_TEMPLATE, cv2.TM_CCORR)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < min_score:
            return None
        center = _SHIELD_TEMPLATE_CENTER
        upper_arc = cyan[y:y + center, x:x + _SHIELD_TEMPLATE_SIZE] * _SHIELD_TEMPLATE[:center]
        min_side_px = 90 if unboxed else 60
        if min(cv2.countNonZero(upper_arc[:, :center]), cv2.countNonZero(upper_arc[:, center:])) < min_side_px:
            return None
        return float(y1 + y + center)

    @staticmethod
    def _has_shield_ring(pf_hsv: np.ndarray, ox: int, bbox: BBox) -> bool:
        """Require cyan ring pixels in all 4 quadrants around the player center."""
        ph, pw = pf_hsv.shape[:2]
        cx = int(round(bbox.cx)) - ox
        cy = int(round(bbox.cy))
        r_outer = 76
        x1 = max(0, cx - r_outer)
        y1 = max(0, cy - r_outer)
        x2 = min(pw, cx + r_outer + 1)
        y2 = min(ph, cy + r_outer + 1)
        if x2 <= x1 or y2 <= y1:
            return False

        patch = pf_hsv[y1:y2, x1:x2]
        cyan = cv2.inRange(patch, (82, 130, 150), (106, 255, 255)) > 0
        if int(cyan.sum()) < 80:
            return False

        yy, xx = np.ogrid[y1:y2, x1:x2]
        dx = xx - cx
        dy = yy - cy
        r2 = dx * dx + dy * dy
        annulus = cyan & (r2 >= 46 * 46) & (r2 <= r_outer * r_outer)
        q_tl = int((annulus & (dx < 0) & (dy < 0)).sum())
        q_tr = int((annulus & (dx >= 0) & (dy < 0)).sum())
        q_bl = int((annulus & (dx < 0) & (dy >= 0)).sum())
        q_br = int((annulus & (dx >= 0) & (dy >= 0)).sum())
        return min(q_tl, q_tr, q_bl, q_br) >= 15
