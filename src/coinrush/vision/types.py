"""Structured perception dataclasses and enums for Phase 1 & Phase 2."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GameState(Enum):
    LOADING = "loading"
    COUNTDOWN = "countdown"
    PLAYING = "playing"
    GAME_OVER_PENDING = "game_over_pending"
    PAUSED = "paused"
    SETTLEMENT = "settlement"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def h(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5


@dataclass(frozen=True)
class CliffSegment:
    x1: int
    x2: int


@dataclass(frozen=True)
class Obstacle:
    kind: str  # "laser" | "table"
    bbox: BBox
    dist_px: float


@dataclass(frozen=True)
class Chandelier:
    bbox: BBox
    anchor_x: float
    anchor_y: float
    dist_px: float


@dataclass(frozen=True)
class Collectible:
    kind: str  # "gold_coin" | "silver_coin" | "shield" | "magnet" | "chocolate" | "blueprint"
    bbox: BBox


@dataclass(frozen=True)
class PlayerState:
    detected: bool
    bbox: BBox | None
    feet_y: float | None
    on_ground: bool
    shielded: bool
    shield_center_y: float | None = None
    unboxed_shield_center_y: float | None = None


@dataclass(frozen=True)
class FramePerception:
    state: GameState
    hp_ratio: float | None
    player: PlayerState
    has_ground_under_player: bool
    cliffs: tuple[CliffSegment, ...]
    next_cliff_dist_px: float | None
    obstacles: tuple[Obstacle, ...]
    chandeliers: tuple[Chandelier, ...]
    collectibles: tuple[Collectible, ...]
    infer_ms: float
    is_rush: bool = False
    is_transition: bool = False
    rush_ending: bool = False  # Recognized timer is nearly empty.
    is_rush_transition: bool = False  # Golden flash detected after confirming the game HUD.
