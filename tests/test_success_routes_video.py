import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from coinrush.bot.success_routes_video import (
    VisualLibrary,
    _normalize,
    _record,
    _timed_frames,
    _verify_spans,
    _video_routes,
    load_visual_library,
    main,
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
    assert route.video_confirmed_s in {frame.t for frame in frames}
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
    result = query_visual(loaded, replace(q, phase="relay", since_release_s=0.25), query_source_id="prior-run-other")
    assert result.status == "weak_visual"
    assert result.source_support == 1 and len(result.references) == 2
    assert all(ref.poses[0].at_s == 0 and ref.landing_in_s > 0 for ref in result.references)
    unmatched = query_visual(loaded, replace(q, speed_px_s=1050), query_source_id="prior-run-other")
    assert unmatched.status == "fallback" and unmatched.source_support == 0


def test_same_video_query_waits_until_an_earlier_complete_route_is_observed():
    (route,), seen = _video_routes(_video_crossing(), _CFG)
    later = replace(route, route_id="scene-002", video_start_s=8, video_confirmed_s=8 + route.video_confirmed_s)
    library = VisualLibrary("visual-source-id", 30, 27, 27, seen, (route, later))
    point = next(pose for pose in route.poses if pose.feature is not None)
    with pytest.raises(ValueError, match="video timestamp"):
        query_visual(library, point.feature, query_source_id=library.source_id)
    with pytest.raises(ValueError, match="source identity"):
        query_visual(library, point.feature, query_source_id="")
    assert query_visual(library, point.feature, query_source_id=library.source_id,
                        query_at_s=route.video_confirmed_s).status == "fallback"
    references = query_visual(library, point.feature, query_source_id=library.source_id,
                              query_at_s=route.video_confirmed_s + 0.04).references
    assert [reference.route_id for reference in references] == [route.route_id]



def test_same_video_confirmation_uses_absolute_pts_without_rounding(tmp_path):
    (route,), seen = _video_routes(_video_crossing(), _CFG)
    confirmation_pts = 38 / 30
    route = replace(route, video_start_s=round(4 / 30, 4), confirmed_at_s=round(34 / 30, 4),
                    video_confirmed_s=confirmation_pts)
    library = VisualLibrary("one-video", 30, 39, 20, seen, (route,))
    path = tmp_path / "visual.json"
    path.write_text(json.dumps(_record(library)), encoding="utf-8")
    loaded = load_visual_library(path)
    point = next(pose for pose in route.poses if pose.feature is not None)
    assert query_visual(loaded, point.feature, query_source_id=library.source_id,
                        query_at_s=confirmation_pts).status == "fallback"
    assert query_visual(loaded, point.feature, query_source_id=library.source_id,
                        query_at_s=39 / 30).status == "weak_visual"


class _FakeCapture:
    def __init__(self, timestamps_ms):
        self.timestamps = iter(timestamps_ms)
        self.ms = None

    def read(self):
        self.ms = next(self.timestamps, None)
        return self.ms is not None, np.zeros((10, 12, 3), np.uint8)

    def get(self, _):
        return self.ms


def test_pts_jump_and_explicit_span_boundary_split_continuity():
    capture = _FakeCapture((0, 40, 80, 120, 300, 340))
    counts = [0, 0]
    frames = _timed_frames(capture, 1, ((0., 0.08), (0.08, 1.)), counts)
    assert [entry[0] if entry else None for entry in frames] == [
        None, 0.0, 0.04, None, 0.08, 0.12, None, 0.3, 0.34,
    ]
    assert counts == [6, 6]
    with pytest.raises(ValueError, match="presentation timestamps"):
        list(_timed_frames(_FakeCapture((0, 40, 40)), 2, (), [0, 0]))
    with pytest.raises(ValueError, match="continuous unedited source"):
        _verify_spans(False, ())
    with pytest.raises(ValueError, match="nonoverlapping"):
        _verify_spans(False, ((1., 2.), (1.5, 3.)))


@pytest.mark.parametrize("target", ["source_directory", "custom_archive", "named_archive"])
def test_video_cli_protects_resolved_source_paths(tmp_path, monkeypatch, capsys, target):
    archive = tmp_path / ("ReCoRdInGs" if target == "named_archive" else "external-archive")
    source = archive / "clips"
    source.mkdir(parents=True)
    video = source / "capture.mp4"
    video.touch()
    outdir = source if target == "source_directory" else archive
    output = outdir / "relative" / ".." / "routes.json"
    archive_args = ["--archive-root", str(archive)] if target == "custom_archive" else []
    monkeypatch.setattr(sys, "argv", ["visual", str(video), "--continuous", *archive_args, "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "outside the source video directory" in capsys.readouterr().err
    assert not (outdir / "routes.json").exists()


@pytest.mark.parametrize("named_alias", ["source", "output"])
def test_video_cli_protects_lexical_recordings_ancestor(tmp_path, monkeypatch, capsys, named_alias):
    archive = tmp_path / "physical-store"
    clips = archive / "clips"
    clips.mkdir(parents=True)
    real_video = clips / "capture.mp4"
    real_video.touch()
    ancestor_alias = tmp_path / "recordings"
    video = ancestor_alias / "clips" / real_video.name if named_alias == "source" else real_video
    output = ancestor_alias / "routes.json" if named_alias == "output" else archive / "routes.json"
    resolve = Path.resolve

    def resolve_archive_alias(path, *args, **kwargs):
        if path.is_relative_to(ancestor_alias):
            path = archive / path.relative_to(ancestor_alias)
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_archive_alias)
    monkeypatch.setattr(sys, "argv", ["visual", str(video), "--continuous", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "outside the source video directory" in capsys.readouterr().err
    assert not (archive / "routes.json").exists()
