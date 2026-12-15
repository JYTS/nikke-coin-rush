import json
from dataclasses import replace

import numpy as np

from coinrush.bot.success_routes_video import (
    VisualLibrary,
    _normalize,
    _record,
    _video_routes,
    load_visual_library,
    query_visual,
)
from coinrush.bot.tracker import TrackedState
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, FramePerception, GameState, PlayerState

_CFG = VisionConfig()


def _tracked(i, gap, y, floor, grounded):
    lamp = Chandelier(BBox(580, 226, 726, 332), 653, 274, 208)
    player = PlayerState(True, BBox(425, int(y) - 44, 469, int(y)), y, grounded, False)
    p = FramePerception(GameState.PLAYING, 0.65, player, floor, (gap,) if gap else (),
                        max(0, gap.x1 - _CFG.ref_player_x) if gap else None, (), (lamp,), (), 0)
    return TrackedState(i * 0.04, p, 710, y, 0.0 if grounded else -200, grounded, (lamp,))


def _video_crossing():
    return [
        *(_tracked(i, CliffSegment(610 - i * 22, 908), 558 if i < 2 else 460, True, i < 2) for i in range(7)),
        *(_tracked(i, CliffSegment(372, 908 - (i - 7) * 34), 380 if i < 18 else 480,
                   i >= 21, False) for i in range(7, 22)),
        *(_tracked(i, None, 558, True, True) for i in range(22, 27)),
    ]


def test_auto_crop_removes_title_bar_before_normalizing():
    frame = np.full((720, 1246, 3), 120, dtype=np.uint8)
    frame[:19] = 254
    cropped = _normalize(frame)
    assert cropped.shape == (720, 1280, 3)
    assert np.all(cropped == 120)
    assert _normalize(frame, top_crop_px=0)[0, 0, 0] == 254


def test_video_requires_contiguous_observed_landing():
    frames = _video_crossing()
    (route,), seen = _video_routes(frames, _CFG)
    assert seen == 1 and route.landing_at_s == 0.88
    assert route.confirmed_at_s >= 1.0
    assert _video_routes(frames[:22], _CFG)[0] == ()
    cut = replace(frames[20], perception=replace(frames[20].perception, state=GameState.LOADING))
    assert _video_routes([*frames[:20], cut, *frames[21:]], _CFG)[0] == ()


def test_visual_reference_has_one_source_and_no_recorded_actions(tmp_path):
    (route,), seen = _video_routes(_video_crossing(), _CFG)
    second = replace(route, route_id="scene-002", video_start_s=6)
    lib = VisualLibrary("one-source", 30, 27, 27, seen, (route, second))
    path = tmp_path / "visual.json"
    payload = _record(lib)
    path.write_text(json.dumps(payload), encoding="utf-8")
    phases = {p["feature"]["phase"] for p in payload["routes"][0]["poses"] if p["feature"] is not None}
    assert phases == {"approach", "airborne"}
    assert "actions" not in payload["routes"][0]

    loaded = load_visual_library(path)
    q = next(p.feature for p in route.poses if p.feature and not p.grounded)
    result = query_visual(loaded, replace(q, phase="relay", since_release_s=0.25))
    assert result.status == "weak_visual"
    assert result.source_support == 1 and len(result.references) == 2
    assert all(ref.poses[0].at_s == 0 and ref.landing_in_s > 0 for ref in result.references)
    unmatched = query_visual(loaded, replace(q, speed_px_s=1050))
    assert unmatched.status == "fallback" and unmatched.source_support == 0
