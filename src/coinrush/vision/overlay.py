"""Visual debug overlay for FramePerception on 1280x720 BGR frames."""

from __future__ import annotations

import cv2
import numpy as np

from coinrush.vision.config import VisionConfig
from coinrush.vision.types import FramePerception, GameState


def draw_perception_overlay(
    frame_bgr: np.ndarray,
    perception: FramePerception,
    cfg: VisionConfig | None = None,
) -> np.ndarray:
    """Return an annotated copy of ``frame_bgr`` without mutating the input."""
    cfg = cfg if cfg is not None else VisionConfig()
    out = frame_bgr.copy()

    # Playfield borders
    cv2.line(out, (cfg.playfield_x1, 0), (cfg.playfield_x1, 720), (80, 140, 200), 1)
    cv2.line(out, (cfg.playfield_x2, 0), (cfg.playfield_x2, 720), (80, 140, 200), 1)
    cv2.line(out, (cfg.ref_player_x, 185), (cfg.ref_player_x, 580), (90, 90, 90), 1)

    if perception.state in (GameState.PLAYING, GameState.GAME_OVER_PENDING):
        # Ground & cliff strip along floor band
        x_start = cfg.playfield_x1 + 4
        x_end = cfg.playfield_x2 - 4
        cv2.line(out, (x_start, cfg.floor_y1), (x_end, cfg.floor_y1), (50, 220, 80), 2)
        for cliff in perception.cliffs:
            cv2.rectangle(out, (cliff.x1, cfg.floor_y1), (cliff.x2, cfg.floor_y2), (40, 40, 240), -1)
            cv2.putText(
                out,
                f"CLIFF {cliff.x2 - cliff.x1}",
                (cliff.x1 + 2, cfg.floor_y2 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (90, 90, 255),
                1,
                cv2.LINE_AA,
            )

        # Player
        pl = perception.player
        if pl.detected and pl.bbox is not None:
            p_color = (240, 220, 60) if pl.shielded else ((60, 240, 120) if pl.on_ground else (60, 200, 255))
            cv2.rectangle(out, (pl.bbox.x1, pl.bbox.y1), (pl.bbox.x2, pl.bbox.y2), p_color, 2)
            if pl.feet_y is not None:
                fy = int(round(pl.feet_y))
                cv2.line(out, (pl.bbox.x1, fy), (pl.bbox.x2, fy), (255, 255, 255), 2)
            tag = "ADE [SHIELD]" if pl.shielded else ("ADE [GND]" if pl.on_ground else "ADE [AIR]")
            cv2.putText(
                out,
                tag,
                (pl.bbox.x1, max(195, pl.bbox.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                p_color,
                1,
                cv2.LINE_AA,
            )

        # Obstacles
        for ob in perception.obstacles:
            o_color = (60, 255, 60) if ob.kind == "laser" else (40, 60, 255)
            cv2.rectangle(out, (ob.bbox.x1, ob.bbox.y1), (ob.bbox.x2, ob.bbox.y2), o_color, 2)
            cv2.putText(
                out,
                f"{ob.kind} {ob.dist_px:+.0f}",
                (ob.bbox.x1, max(195, ob.bbox.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                o_color,
                1,
                cv2.LINE_AA,
            )

        # Chandeliers
        for ch in perception.chandeliers:
            cv2.rectangle(out, (ch.bbox.x1, ch.bbox.y1), (ch.bbox.x2, ch.bbox.y2), (40, 220, 240), 2)
            ax, ay = int(round(ch.anchor_x)), int(round(ch.anchor_y))
            cv2.drawMarker(out, (ax, ay), (40, 220, 240), cv2.MARKER_CROSS, 12, 2)
            cv2.putText(
                out,
                f"CH {ch.dist_px:+.0f}",
                (ch.bbox.x1, max(195, ch.bbox.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (40, 220, 240),
                1,
                cv2.LINE_AA,
            )

        # Collectibles
        for col in perception.collectibles:
            if col.kind == "gold_coin":
                c_col = (40, 215, 255)
            elif col.kind == "silver_coin":
                c_col = (210, 210, 210)
            elif col.kind == "shield":
                c_col = (230, 80, 210)
            elif col.kind == "magnet":
                c_col = (255, 140, 60)
            else:
                c_col = (120, 255, 120)
            cv2.circle(out, (int(round(col.bbox.cx)), int(round(col.bbox.cy))), 6, c_col, 2)

    # Telemetry panel strictly in right static sidebar (x=916..1268)
    px1, py1, px2, py2 = 916, 12, 1268, 340
    cv2.rectangle(out, (px1, py1), (px2, py2), (18, 18, 18), -1)
    cv2.rectangle(out, (px1, py1), (px2, py2), (80, 80, 80), 1)

    hp_str = f"{perception.hp_ratio * 100:.1f}%" if perception.hp_ratio is not None else "-"
    cliff_str = f"{perception.next_cliff_dist_px:.0f}px" if perception.next_cliff_dist_px is not None else "-"
    pl = perception.player
    fy_str = f"{pl.feet_y:.0f}" if pl.feet_y is not None else "-"
    obs_str = ", ".join(f"{o.kind}({o.dist_px:+.0f})" for o in perception.obstacles[:2]) or "-"
    ch_str = ", ".join(f"{c.dist_px:+.0f}" for c in perception.chandeliers[:2]) or "-"
    n_gold = sum(1 for c in perception.collectibles if c.kind == "gold_coin")
    n_silv = sum(1 for c in perception.collectibles if c.kind == "silver_coin")
    n_items = len(perception.collectibles) - n_gold - n_silv

    mode_tag = " [TRANS]" if perception.is_transition else (" [RUSH]" if perception.is_rush else "")
    lines = [
        f"VISION  infer={perception.infer_ms:.2f} ms",
        f"State : {perception.state.value.upper()}{mode_tag}",
        f"HP    : {hp_str}",
        f"Player: {'OK' if pl.detected else 'MISS'}  y={fy_str}  gnd={int(pl.on_ground)}  shd={int(pl.shielded)}",
        f"Floor : under={int(perception.has_ground_under_player)}  cliffs={len(perception.cliffs)}  next={cliff_str}",
        f"Obs({len(perception.obstacles)}): {obs_str}",
        f"Chand({len(perception.chandeliers)}): {ch_str}",
        f"Coins : gold={n_gold}  silver={n_silv}  items={n_items}",
    ]
    for i, text in enumerate(lines):
        color = (100, 235, 130) if i == 0 else (230, 230, 230)
        cv2.putText(
            out,
            text,
            (px1 + 10, py1 + 28 + i * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    return out
