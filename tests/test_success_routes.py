import json
import sys
from collections import Counter
from dataclasses import asdict, replace

import pytest

from coinrush.bot.success_routes import (
    RouteQuery,
    SuccessRouteIndex,
    _Observation,
    _extract_timeline,
    extract_routes,
    load_index,
    main,
    walk_forward,
)
from coinrush.bot.tracker import TrackedState
from coinrush.sim.cliff_rebuild import _Capture, _timelines
from coinrush.vision.config import VisionConfig
from coinrush.vision.types import BBox, Chandelier, CliffSegment, Collectible, FramePerception, GameState, PlayerState

_CFG = VisionConfig()
_RUN = "run-20261215-221740"


def _frame(
    i, gap, y, *, ground=False, contact=False, reason="hold_none", down=False, terminal=False,
    clip="tail",
):
    lamp = Chandelier(BBox(575, 226, 721, 336), 648, 280, 203)
    p = FramePerception(
        GameState.GAME_OVER_PENDING if terminal else GameState.PLAYING,
        0.5, PlayerState(y is not None, None, y, contact, False), ground, (gap,) if gap else (),
        max(0, gap.x1 - _CFG.ref_player_x) if gap else None, (), (lamp,),
        (Collectible("gold_coin", BBox(633, 462, 651, 480)),), 0,
    )
    row = {
        "vx": "740", "vy": "750" if y is not None and y > 580 else "-320",
        "eff_y": str(y), "has_ground": str(int(ground)), "grounded": str(int(contact)),
        "space_down": str(int(down)), "hp_ratio": "0.5000", "next_ch_dist": "203",
        "game_state": p.state.value, "reason": reason,
    }
    return _Observation(i * 0.04, p, row, frozenset({clip}))


def _crossing():
    frames = [
        _frame(0, CliffSegment(625, 908), 562, ground=True, contact=True),
        _frame(1, CliffSegment(590, 908), 562, ground=True, contact=True, reason="jump_cliff", down=True),
        _frame(2, CliffSegment(558, 908), 501, ground=True, reason="tap_hold", down=True),
        _frame(3, CliffSegment(523, 908), 444, ground=True, reason="tap_release"),
        _frame(4, CliffSegment(482, 908), 424, ground=True),
        _frame(5, CliffSegment(435, 908), 432, reason="grapple_chandelier", down=True),
    ]
    ys = [466, 520, 503, 475, 441, 411, 367, 339, 316, 294, 283, 299, 340, 387, 470, 533, 559]
    for i, y in enumerate(ys, 6):
        edge = 901 - (i - 6) * 33
        frames.append(_frame(i, CliffSegment(372, edge), y, ground=edge <= 445,
                             contact=edge <= 445 and i == 22,
                             reason="grapple_hold" if i < 14 else "grapple_release" if i == 14 else "hold_none",
                             down=i < 14))
    for i in range(23, 28):
        frames.append(_frame(i, None, 562, ground=True, contact=True))
    return frames


def _landed(run_id=_RUN):
    routes = _extract_timeline(_crossing(), run_id, _CFG, "")
    assert len(routes) == 1
    return routes[0]


def test_same_cliff_requires_visible_bank_and_sustained_landing():
    frames = _crossing()
    route = _landed()
    assert route.outcome == "landed"
    assert route.evidence.bank_crossed
    assert route.evidence.landed_at_s == 0.88
    assert route.evidence.confirmed_at_s >= 1.00
    assert route.evidence.lift_at_s == (0.20,)
    assert [p.query.phase for p in route.checkpoints] == ["approach", "first_hook"]
    assert [a.kind for a in route.actions] == ["jump", "jump_release", "hook", "release"]
    assert route.actions[2].unique_visible_target

    (clipped,) = _extract_timeline(frames[:22], _RUN, _CFG, "fell_in_cliff")
    assert clipped.evidence.bank_crossed and clipped.evidence.lift_at_s
    assert clipped.outcome == "incomplete"
    (one_floor_frame,) = _extract_timeline(frames[:23], _RUN, _CFG, "")
    assert one_floor_frame.outcome == "incomplete"


def test_failure_requires_terminal_and_observed_fall_in_the_same_gap():
    gap = CliffSegment(372, 908)
    frames = _crossing()[:6] + [
        _frame(6, gap, 548, down=True),
        _frame(7, gap, 594, down=True),
        _frame(8, gap, None, terminal=True),
    ]
    (route,) = _extract_timeline(frames, _RUN, _CFG, "fell_in_cliff_after_grapple")
    assert route.outcome == "fell"
    for modified, cause in (
        (frames[:-1], "fell_in_cliff"),
        (frames[:-1] + [replace(frames[-1], clips=frozenset({"00-grapple_whiff"}))], "fell_in_cliff"),
        (frames, "unknown"),
        (frames[:7] + [_frame(7, gap, 550, down=True), frames[8]], "fell_in_cliff"),
    ):
        (partial,) = _extract_timeline(modified, _RUN, _CFG, cause)
        assert partial.outcome == "incomplete"


def test_recorded_nearest_lamp_is_ambiguous_when_a_second_lamp_can_intercept():
    frames = _crossing()
    fired = frames[5]
    rival = Chandelier(BBox(420, 226, 526, 336), 438, 280, -7)
    frames[5] = replace(fired, p=replace(fired.p, chandeliers=(rival, *fired.p.chandeliers)))
    route, = _extract_timeline(frames, _RUN, _CFG, "")
    hook = next(action for action in route.actions if action.kind == "hook")
    assert hook.lamp_px == 203
    assert not hook.unique_visible_target


def test_later_perception_does_not_change_earlier_query_features():
    frames = _crossing()
    (partial,) = _extract_timeline(frames[:7], _RUN, _CFG, "")
    complete = _landed()
    assert partial.checkpoints == complete.checkpoints
    first = frames[0]
    ts = TrackedState(first.t, first.p, 740, first.y, -320, True, first.p.chandeliers)
    assert RouteQuery.from_tracked(ts, "approach") == complete.checkpoints[0].query


def test_candidate_votes_exclude_future_same_second_and_duplicate_encounters(tmp_path):
    landed = _landed()
    q = landed.checkpoints[1].query
    old = replace(landed, run_id="run-20261215-221739")
    same_second = replace(landed, run_id=_RUN + "-2", route_id="cliff-002")
    failed = replace(old, route_id="cliff-001", outcome="fell")
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"schema_version": 1, "routes": [
        asdict(r) for r in (landed, same_second, old, old, failed)
    ]}), encoding="utf-8")
    index = load_index(path)
    assert index.query(q, before_group="20261215-221739").status == "fallback"
    earlier = index.query(q, before_group="20261215-221740")
    assert (earlier.success_support, earlier.failure_support, earlier.status) == (1, 1, "uncertain")
    assert earlier.candidates[0].actions[0].at_s == 0.0
    assert earlier.candidates[0].actions[0].kind == "hook"
    later = index.query(q, before_group="20261215-221741", limit=1)
    assert later.success_support == 2 and len(later.candidates) == 1
    weak = index.query(replace(q, speed_px_s=1150), before_group="20261215-221741")
    assert weak.status == "fallback" and not weak.candidates

    report = walk_forward((old, same_second, landed), "20261215-221740")
    assert report["train_groups"] == report["test_groups"] == 1
    assert all(q["match"]["success_support"] == 1 for q in report["queries"])


def test_success_candidates_require_own_hook_lift_and_matched_release():
    route = _landed()
    q = route.checkpoints[1].query
    for weakened in (
        replace(route, evidence=replace(route.evidence, lift_at_s=())),
        replace(route, actions=route.actions[:-1]),
        replace(route, outcome="incomplete"),
    ):
        result = SuccessRouteIndex((weakened,)).query(q, before_group="20261215-221741")
        assert not result.candidates


def test_aligned_clip_frames_count_as_one_encounter(tmp_path):
    frames = _crossing()
    source = [_Capture(tmp_path / str(i), i * 40000, bytes([i]), {}) for i in range(len(frames))]
    event = [replace(frame, us=frame.us - 160000) for frame in source[4:12]]
    counters = Counter()
    (timeline,) = _timelines({"tail": source, "00-grapple_whiff": event}, counters)
    routes = _extract_timeline(
        (replace(frames[cap.us // 40000], clips=frozenset(clips)) for cap, clips in timeline),
        _RUN, _CFG, "fell_in_cliff",
    )
    assert counters["duplicate_frames"] == 8
    assert len(routes) == 1 and routes[0].outcome == "landed"
    assert routes[0].evidence.clips == ("00-grapple_whiff", "tail")


def test_invalid_cutoff_and_out_of_range_limit():
    index = SuccessRouteIndex(())
    query = _landed().checkpoints[0].query
    with pytest.raises(ValueError):
        index.query(query, before_group="20261232-221740")
    with pytest.raises(ValueError):
        index.query(query, before_group="20261215-221740", limit=4)


def test_legacy_capture_recovers_motion_from_causal_tracking():
    frames = []
    for frame in _crossing():
        row = dict(frame.row)
        vy = float(row.pop("vy"))
        row.pop("next_ch_dist")
        replayed = TrackedState(frame.t, frame.p, 740, frame.y, vy, frame.floor, frame.p.chandeliers)
        frames.append(replace(frame, row=row, replayed=replayed))
    (route,) = _extract_timeline(frames, _RUN, _CFG, "")
    assert route.evidence.reconstructed and route.evidence.lift_at_s == (0.20,)
    query = route.checkpoints[-1].query
    assert query.vy_px_s == -320 and query.lamp_px == 203
    match = SuccessRouteIndex((route,)).query(query, before_group="20261215-221741")
    assert match.candidates[0].reconstructed
    recorded_no_lamp = replace(frames[5], row={**frames[5].row, "next_ch_dist": ""})
    assert recorded_no_lamp.lamp is None


def test_candidate_stops_at_landing_even_if_confirmation_records_a_new_jump():
    route = _landed()
    after_bank = replace(route.actions[0], at_s=0.96)
    route = replace(route, actions=(*route.actions, after_bank))
    query = route.checkpoints[0].query
    (candidate,) = SuccessRouteIndex((route,)).query(query, before_group="20261215-221741").candidates
    assert [a.kind for a in candidate.actions] == ["jump", "jump_release", "hook", "release"]


def test_crossing_a_short_bank_in_the_air_starts_a_separate_encounter():
    frames = _crossing()[:22]
    frames.extend(
        _frame(i, CliffSegment(372, edge), y, ground=edge <= 445, contact=contact)
        for i, edge, y, contact in (
            (22, 680, 382, False),
            (23, 625, 390, False),
            (24, 572, 416, False),
            (25, 520, 465, False),
            (26, 472, 504, False),
            (27, 438, 550, True),
            (28, 413, 558, True),
            (29, 391, 560, True),
            (30, 376, 562, True),
            (31, 370, 562, True),
        )
    )
    first, *remaining = _extract_timeline(frames, _RUN, _CFG, "")
    assert first.evidence.bank_crossed and first.outcome == "incomplete"
    assert first.evidence.end == "bank_contact_lost"
    assert len(remaining) == 1 and remaining[0].outcome == "landed"
    assert remaining[0].evidence.landed_at_s == pytest.approx(0.20)


def test_approach_candidate_rejects_jump_release_with_unknown_press():
    (route,) = _extract_timeline(_crossing()[1:], _RUN, _CFG, "")
    assert route.outcome == "landed" and route.actions[0].kind == "jump_release"
    point = route.checkpoints[0]
    assert point.query.phase == "approach"
    result = SuccessRouteIndex((route,)).query(point.query, before_group="20261215-221741")
    assert result.status == "fallback" and not result.candidates


@pytest.mark.parametrize("corruption", ["reversed", "event_name", "nan", "negative_time", "missing_feet"])
def test_library_rejects_invalid_action_values(tmp_path, corruption):
    row = asdict(_landed())
    actions = list(row["actions"])
    if corruption == "reversed":
        actions.reverse()
    elif corruption == "event_name":
        actions[0]["kind"] = "keyboard_press"
    elif corruption == "nan":
        actions[0]["vy_px_s"] = float("nan")
    elif corruption == "negative_time":
        actions[0]["at_s"] = -0.1
    else:
        actions[0]["feet_y"] = None
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"schema_version": 1, "routes": [{**row, "actions": actions}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid recorded route actions"):
        load_index(path)


def test_broken_run_meta_is_counted_and_other_runs_continue(tmp_path):
    first = tmp_path / "run-20261215-221739"
    second = tmp_path / _RUN
    first.mkdir()
    second.mkdir()
    (first / "meta.json").write_text("{broken", encoding="utf-8")
    (second / "meta.json").write_text('{"death_cause":"fell_in_cliff"}', encoding="utf-8")
    _, coverage = extract_routes(tmp_path, [first, second])
    assert coverage["runs"] == 2 and coverage["invalid_run_metadata"] == 1


def test_output_directory_excludes_explicit_external_run(tmp_path, monkeypatch, capsys):
    run = tmp_path / "external" / _RUN
    run.mkdir(parents=True)
    output = run / "routes.json"
    monkeypatch.setattr(sys, "argv", ["routes", "--recordings-dir", str(tmp_path / "recordings"),
                                     "--library", str(output), str(run)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "input run directories" in capsys.readouterr().err
    assert not output.exists()


def test_floor_positive_samples_cannot_bridge_an_unobserved_short_cliff():
    frames = _crossing()[:21]
    bank = frames[-1]
    frames[-1] = replace(bank, p=replace(bank.p, cliffs=(*bank.p.cliffs, CliffSegment(457, 537))))
    for i in range(6):
        frame = _frame(23 + i, None, 558, ground=True, contact=True)
        frames.append(replace(frame, t=bank.t + 0.11 + 0.04 * i))
    (route,) = _extract_timeline(frames, _RUN, _CFG, "")
    assert route.evidence.bank_crossed
    assert route.outcome == "incomplete" and route.evidence.end == "bank_contact_lost"


def test_approach_requires_jump_even_if_both_jump_edges_were_missing():
    frames = [frame for i, frame in enumerate(_crossing()) if i not in (0, 3)]
    (route,) = _extract_timeline(frames, _RUN, _CFG, "")
    assert route.outcome == "landed"
    assert [a.kind for a in route.actions] == ["hook", "release"]
    approach, hook = route.checkpoints
    index = SuccessRouteIndex((route,))
    assert index.query(approach.query, before_group="20261215-221741").status == "fallback"
    assert index.query(hook.query, before_group="20261215-221741").candidates


def test_recorded_hook_release_at_landing_closes_the_old_hook():
    frames = _crossing()
    for i in range(14, 23):
        frame = frames[i]
        row = {**frame.row, "reason": "grapple_release" if i == 22 else "grapple_hold",
               "space_down": "0" if i == 22 else "1"}
        frames[i] = replace(frame, row=row)
    (route,) = _extract_timeline(frames, _RUN, _CFG, "")
    point = route.checkpoints[0]
    (candidate,) = SuccessRouteIndex((route,)).query(point.query, before_group="20261215-221741").candidates
    assert candidate.actions[-1].kind == "release"
    assert candidate.actions[-1].at_s == candidate.landing_in_s


def test_hook_on_the_first_frame_of_the_second_gap_goes_to_that_encounter():
    frames = _crossing()[:22]
    gap = CliffSegment(372, 908)
    frames.extend([
        _frame(22, gap, 398, reason="grapple_chandelier", down=True),
        _frame(23, gap, 431, reason="grapple_hold", down=True),
        _frame(24, gap, 461, reason="grapple_release"),
    ])
    first, second = _extract_timeline(frames, _RUN, _CFG, "")
    assert first.evidence.end == "bank_contact_lost"
    assert [a.kind for a in first.actions] == ["jump", "jump_release", "hook", "release"]
    assert [a.kind for a in second.actions] == ["hook", "release"]
    assert second.actions[0].at_s == second.checkpoints[0].at_s == 0.0
    assert second.checkpoints[0].query.phase == "relay"
    assert second.checkpoints[0].query.since_release_s == pytest.approx(0.32)


def test_two_adjacent_gaps_cannot_share_a_bank_crossing_before_floor_returns():
    frame0 = _frame(0, CliffSegment(372, 530), 380)
    frame1 = _frame(1, CliffSegment(372, 492), 400)
    frame2 = _frame(2, CliffSegment(372, 456), 427)
    frame2 = replace(frame2, p=replace(frame2.p, cliffs=(*frame2.p.cliffs, CliffSegment(466, 541))))
    frames = [frame0, frame1, frame2]
    for i in range(6):
        frame = _frame(5 + i, CliffSegment(372, 435) if i == 0 else None, 558, ground=True, contact=True)
        row = {**frame.row, "vx": "922"}
        frames.append(replace(frame, t=frame2.t + 0.115 + 0.04 * i, row=row))

    (route,) = _extract_timeline(frames, _RUN, _CFG, "")
    assert route.evidence.bank_seen
    assert not route.evidence.bank_crossed
    assert route.outcome == "incomplete" and route.evidence.end == "bank_contact_lost"


def test_landing_and_new_jump_reset_the_previous_airborne_release():
    frames = _crossing()[:27]
    frames.extend([
        _frame(27, CliffSegment(590, 908), 562, ground=True, contact=True, reason="jump_cliff", down=True),
        _frame(28, CliffSegment(548, 908), 470, ground=True, reason="tap_release"),
        _frame(29, CliffSegment(521, 908), 436, ground=True, reason="grapple_chandelier", down=True),
    ])
    first, second = _extract_timeline(frames, _RUN, _CFG, "")
    assert first.outcome == "landed"
    query = second.checkpoints[-1].query
    assert query.phase == "first_hook" and query.since_release_s is None


def test_interrupted_airborne_history_cannot_supply_a_hook_phase():
    gap = CliffSegment(372, 908)
    frames = _crossing()[:18]
    for i in range(23, 26):
        frames.append(_frame(i, gap, 408, reason="grapple_chandelier" if i == 24 else "hold_none",
                             down=i >= 24))
    first, second = _extract_timeline(frames, _RUN, _CFG, "")
    assert first.evidence.end == "frame_gap"
    assert [a.kind for a in second.actions] == ["hook"]
    assert second.checkpoints == ()


def test_a_next_boundary_can_reassociate_after_one_missing_sample():
    frames = _crossing()
    for i, distance in zip(range(17, 26), (285, None, 219, 186, 153, 120, 87, 54, 21), strict=True):
        if distance is not None:
            frame = frames[i]
            next_edge = _CFG.ref_player_x + distance
            frames[i] = replace(frame, p=replace(frame.p, cliffs=(*frame.p.cliffs, CliffSegment(next_edge, next_edge + 80))))
    (route,) = _extract_timeline(frames, _RUN, _CFG, "")
    assert route.outcome == "landed"
    assert route.evidence.landed_at_s == pytest.approx(0.88)
