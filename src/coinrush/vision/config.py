"""Vision pipeline configuration (1280x720 normalized coordinate space)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VisionConfig:
    playfield_x1: int = 368
    playfield_x2: int = 912
    hp_x1: int = 493
    hp_y1: int = 81
    hp_x2: int = 784
    hp_y2: int = 95
    floor_y1: int = 565
    floor_y2: int = 576
    floor_surface_y: int = 562
    min_cliff_width: int = 24
    floor_close_width: int = 11
    player_x1: int = 400
    player_x2: int = 490
    player_y1: int = 190
    player_y2: int = 600
    ref_player_x: int = 445
    on_ground_tol_y: int = 14
    chandelier_y1: int = 185
    chandelier_y2: int = 365
    loading_std_threshold: float = 4.0
    settlement_white_frac: float = 0.35
    countdown_box_frac: float = 0.22
    enable_provisional_pickups: bool = False
