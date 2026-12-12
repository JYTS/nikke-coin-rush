"""Offline rule-based vision perception for MADE IN RUSH."""

from __future__ import annotations

from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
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

__all__ = [
    "BBox",
    "Chandelier",
    "CliffSegment",
    "Collectible",
    "FramePerception",
    "GameState",
    "Obstacle",
    "PlayerState",
    "VisionConfig",
    "VisionDetector",
]
