"""Extract and look up visual-only cliff trajectories from one local video."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from coinrush.bot.success_routes import (
    RouteQuery,
    _MAX_FRAME_GAP_S,
    _MAX_SCENE_S,
    _Shore,
    _approaching_gap,
    _distance,
    _valid_query,
)
from coinrush.bot.tracker import PerceptionTracker, TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import VisionDetector
from coinrush.vision.types import GameState

_SCHEMA_VERSION = 3
_MAX_NEIGHBORS = 3
_MAX_LEAD_PX = 300
_MAX_POSES = 96
_MAX_LIBRARY_BYTES = 8 * 1024 * 1024
_MIN_POSE_INTERVAL_S = 0.085


@dataclass(frozen=True)
class VisualPose:
    at_s: float
    player_x: float
    feet_y: float
    vy_px_s: float
    grounded: bool
    feature: RouteQuery | None


@dataclass(frozen=True)
class VisualRoute:
    route_id: str
    video_start_s: float
    landing_at_s: float
    confirmed_at_s: float
    video_confirmed_s: float
    obstacles: tuple[str, ...]
    poses: tuple[VisualPose, ...]


@dataclass(frozen=True)
class VisualLibrary:
    source_id: str
    video_fps: float
    decoded_frames: int
    analyzed_frames: int
    visible_encounters: int
    routes: tuple[VisualRoute, ...]
    trusted_spans: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class VisualReference:
    route_id: str
    video_reference_s: float
    landing_in_s: float
    distance: float
    poses: tuple[VisualPose, ...]


@dataclass(frozen=True)
class VisualMatches:
    source_id: str
    status: str
    source_support: int
    references: tuple[VisualReference, ...] = ()


def _visual_query(query: RouteQuery) -> RouteQuery:
    # The video can distinguish grounded approach from air. It has no release clock.
    phase = "approach" if query.phase == "approach" else "first_hook"
    return replace(query, phase=phase, since_release_s=None)


def query_visual(
    library: VisualLibrary, query: RouteQuery, *, query_source_id: str, query_at_s: float | None = None,
    limit: int = _MAX_NEIGHBORS,
) -> VisualMatches:
    """Return weak visual references from this source with no action suggestions."""
    if not 1 <= limit <= _MAX_NEIGHBORS:
        raise ValueError("candidate limit must be between 1 and 3")
    if not isinstance(query_source_id, str) or not query_source_id.strip():
        raise ValueError("query source identity is required")
    same_source = query_source_id.strip().casefold() == library.source_id.casefold()
    if same_source and (query_at_s is None or not math.isfinite(query_at_s) or query_at_s < 0):
        raise ValueError("a valid video timestamp is required for a same-source query")
    if not _valid_query(query):
        return VisualMatches(library.source_id, "fallback", 0)
    query = _visual_query(query)
    neighbors = []
    for route in library.routes:
        if same_source:
            assert query_at_s is not None
            if not route.video_confirmed_s < query_at_s:
                continue
        best = None
        for pose in route.poses:
            if pose.at_s < route.landing_at_s and pose.feature is not None:
                distance = _distance(query, pose.feature)
                if distance is not None and (best is None or distance < best[0]):
                    best = distance, pose.at_s
        if best is not None:
            distance, t = best
            neighbors.append(VisualReference(
                route.route_id, round(route.video_start_s + t, 4),
                round(route.landing_at_s - t, 4), round(distance, 3),
                tuple(replace(p, at_s=round(p.at_s - t, 4), feature=None) for p in route.poses if p.at_s >= t),
            ))
    if not neighbors:
        return VisualMatches(library.source_id, "fallback", 0)
    neighbors.sort(key=lambda match: (match.distance, match.video_reference_s))
    return VisualMatches(library.source_id, "weak_visual", 1, tuple(neighbors[:limit]))


def _observe_visual_shore(shore: _Shore, ts: TrackedState, cfg: VisionConfig) -> None:
    p = ts.perception
    y = p.player.feet_y if p.player.detected else None
    shore.observe(ts.t, p, y, p.has_ground_under_player, ts.grounded and p.player.on_ground,
                  cfg, ts.vx_px_s)


def _video_routes(states: Iterable[TrackedState | None], cfg: VisionConfig) -> tuple[tuple[VisualRoute, ...], int]:
    routes = []
    encounters = 0
    shore = None
    start = None
    previous = None
    poses = []
    obstacles = set()
    for ts in states:
        if ts is None:
            shore = start = previous = None
            continue
        t, p = ts.t, ts.perception
        interrupted = p.state != GameState.PLAYING or p.is_rush or p.is_transition
        discontinuous = previous is not None and not 0 < t - previous <= _MAX_FRAME_GAP_S
        if interrupted or discontinuous or (start is not None and t - start > _MAX_SCENE_S):
            shore = start = None
        previous = t
        if interrupted:
            continue
        gap = _approaching_gap(p, cfg.ref_player_x)
        if shore is not None:
            _observe_visual_shore(shore, ts, cfg)
            if shore.lost_bank:
                shore = start = None
        if shore is None:
            if gap is None or gap.x1 > cfg.ref_player_x + _MAX_LEAD_PX:
                continue
            encounters += 1
            shore, start, poses, obstacles = _Shore(), t, [], set()
            _observe_visual_shore(shore, ts, cfg)
        assert start is not None
        observed_y = p.player.feet_y if p.player.detected else None
        obstacles.update(o.kind for o in p.obstacles)
        if (observed_y is not None and p.player.bbox is not None
                and (not poses or t - start - poses[-1].at_s >= _MIN_POSE_INTERVAL_S)):
            phase = "approach" if ts.grounded else "first_hook"
            feature = RouteQuery.from_tracked(ts, phase, vision=cfg)
            poses.append(VisualPose(round(t - start, 4), p.player.bbox.cx, observed_y,
                                    round(ts.vy_px_s, 2), ts.grounded, feature))
        if shore.confirmed(t):
            assert shore.landed is not None
            if any(pose.feature is not None for pose in poses):
                routes.append(VisualRoute(
                    f"scene-{encounters:03}", round(start, 4), round(shore.landed - start, 4),
                    round(t - start, 4), t, tuple(sorted(obstacles)), tuple(poses),
                ))
            shore = start = None
        elif (not shore.on_gap and gap is None and p.has_ground_under_player) or len(poses) >= _MAX_POSES:
            shore = start = None
    return tuple(routes), encounters


def _normalize(frame: np.ndarray, top_crop_px: int | None = None) -> np.ndarray:
    h, w = frame.shape[:2]
    top = max(0, h - round(w * 9 / 16)) if top_crop_px is None else top_crop_px
    if not 0 <= top < h:
        raise ValueError("top crop is outside the decoded picture")
    return cv2.resize(frame[top:, :], (1280, 720), interpolation=cv2.INTER_LINEAR)


def _verify_spans(continuous: bool, spans: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
    if continuous == bool(spans):
        raise ValueError("declare one continuous unedited source or provide verified source spans")
    ordered = tuple(sorted(spans))
    until = 0.0
    for start, stop in ordered:
        if not (math.isfinite(start) and math.isfinite(stop) and 0 <= until <= start < stop):
            raise ValueError("trusted spans must be finite, ordered, and nonoverlapping")
        until = stop
    return ordered


def _timed_frames(
    capture: cv2.VideoCapture, stride: int, spans: tuple[tuple[float, float], ...], counts: list[int],
) -> Iterator[tuple[float, np.ndarray] | None]:
    intervals = spans or ((0.0, math.inf),)
    active = None
    previous_t = None
    index = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frame_number = counts[0]
        counts[0] += 1
        t = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000
        if not math.isfinite(t) or t < 0 or (previous_t is not None and t <= previous_t):
            raise ValueError("video is missing strictly increasing presentation timestamps")
        jumped = previous_t is not None and t - previous_t > _MAX_FRAME_GAP_S
        previous_t = t
        while index < len(intervals) and t >= intervals[index][1]:
            index += 1
        selected = index if index < len(intervals) and intervals[index][0] <= t else None
        if jumped or active != selected:
            yield None
        active = selected
        if selected is not None and frame_number % stride == 0:
            counts[1] += 1
            yield t, image


def _video_states(
    capture: cv2.VideoCapture, fps: float, cfg: VisionConfig, top_crop_px: int | None,
    spans: tuple[tuple[float, float], ...], counts: list[int],
) -> Iterator[TrackedState | None]:
    detector = VisionDetector(cfg)
    tracker = PerceptionTracker(vision_cfg=cfg)
    stride = max(1, round(fps / 20))
    for frame in _timed_frames(capture, stride, spans, counts):
        if frame is None:
            tracker.reset()
            yield None
        else:
            t, image = frame
            p = detector.analyze(_normalize(image, top_crop_px))
            yield tracker.update(t, p)


def extract_visual_routes(
    path: Path, *, continuous: bool = False, trusted_spans: tuple[tuple[float, float], ...] = (),
    top_crop_px: int | None = None, vision: VisionConfig | None = None,
) -> VisualLibrary:
    """Read a local unedited video or independently verified continuous spans."""
    spans = _verify_spans(continuous, trusted_spans)
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError("expected a local video file")
    cfg = vision or VisionConfig()
    with path.open("rb") as f:
        source = hashlib.file_digest(f, "sha256").hexdigest()
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not capture.isOpened() or not math.isfinite(fps) or fps < 12:
            raise ValueError("unable to read a video at 12 FPS or more")
        counts = [0, 0]
        routes, seen = _video_routes(_video_states(capture, fps, cfg, top_crop_px, spans, counts), cfg)
    finally:
        capture.release()
    if not counts[1]:
        raise ValueError("video contained no analyzable frames in the trusted source")
    return VisualLibrary(source, round(fps, 5), *counts, seen, routes, spans)


def _record(library: VisualLibrary) -> dict:
    record = asdict(library)
    for route in record["routes"]:
        for pose in route["poses"]:
            feature = pose["feature"]
            if feature is not None:
                feature["phase"] = "approach" if pose["grounded"] else "airborne"
    return {"schema_version": _SCHEMA_VERSION, "evidence": "video_visual", **record}


def load_visual_library(path: Path) -> VisualLibrary:
    """Load the visual-only schema produced by the local video CLI."""
    with path.open("rb") as f:
        raw = f.read(_MAX_LIBRARY_BYTES + 1)
    if len(raw) > _MAX_LIBRARY_BYTES:
        raise ValueError("visual library is too large")
    doc = json.loads(raw)
    try:
        if doc.pop("schema_version") != _SCHEMA_VERSION or doc.pop("evidence") != "video_visual":
            raise ValueError("unsupported visual library schema")
        routes = []
        for route in doc["routes"]:
            poses = []
            for pose in route["poses"]:
                feature = pose["feature"]
                if feature is not None:
                    feature["phase"] = "approach" if feature["phase"] == "approach" else "first_hook"
                    for key in ("coins", "obstacles"):
                        feature[key] = tuple(tuple(cell) for cell in feature[key])
                    pose["feature"] = RouteQuery(**feature)
                poses.append(VisualPose(**pose))
            if len(poses) > _MAX_POSES:
                raise ValueError("too many poses for one visual route")
            routes.append(VisualRoute(**{**route, "obstacles": tuple(route["obstacles"]), "poses": tuple(poses)}))
        doc["trusted_spans"] = tuple(tuple(span) for span in doc["trusted_spans"])
        return VisualLibrary(**{**doc, "routes": tuple(routes)})
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed visual library") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--continuous", action="store_true", help="confirm the entire source is continuous and unedited")
    source.add_argument("--trusted-span", nargs=2, action="append", type=float, metavar=("START", "END"),
                        help="verified continuous video interval in seconds, repeatable")
    parser.add_argument("--top-crop-px", type=int, help="override the automatic top crop")
    parser.add_argument("--archive-root", type=Path, action="append", default=[],
                        help="protect a custom source archive from output, repeatable")
    parser.add_argument("--output", type=Path, help="write a new visual-only JSON library")
    args = parser.parse_args()
    output = args.output.resolve() if args.output else None
    source_path = args.video.resolve()
    protected = {source_path.parent, args.video.parent.resolve(), Path("recordings").resolve(),
                 *(root.resolve() for root in args.archive_root)}
    for source in (args.video.absolute(), source_path):
        protected.update(parent.resolve() for parent in source.parents if parent.name.casefold() == "recordings")
    if output is not None and (
        any(output.is_relative_to(root) for root in protected)
        or any(parent.name.casefold() == "recordings" for path in (args.output.absolute(), output)
               for parent in path.parents)
    ):
        parser.error("the library must be outside the source video directory and recording archives")
    try:
        library = extract_visual_routes(source_path, continuous=args.continuous,
                                        trusted_spans=tuple(tuple(span) for span in args.trusted_span or ()),
                                        top_crop_px=args.top_crop_px)
        data = json.dumps(_record(library), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if output is not None:
            if len(data.encode("utf-8")) + 1 > _MAX_LIBRARY_BYTES:
                parser.error("visual library is too large")
            with output.open("x", encoding="utf-8") as f:
                f.write(data + "\n")
        else:
            print(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
