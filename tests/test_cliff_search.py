import json
import random
from dataclasses import replace

import pytest

from coinrush import cli
from coinrush.bot.lamp_layout import LampFeature, LampSample
from coinrush.sim import cliff_search as search
from coinrush.sim.physics import SimObstacle


def _write_cases(tmp_path, rows, **metadata):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({
        "schema_version": 1, "experiment": "cliff-rebuild", "cases": rows, **metadata,
    }), encoding="utf-8")
    return path


def _reconstructed(name="short", **values):
    return {
        "name": name, "first_lead_px": 89, "offsets_px": [0, 443, 886], "fps": 38,
        "speed_px_s": 823, "landing_gap_px": 220, "observed_count": 2, "bank_observed": False,
        "run_id": "run-fixture", "clip": "events/00-grapple_whiff", **values,
    }


@pytest.mark.parametrize(("change", "message"), [
    ({"offsets_px": [1, 440]}, "offsets_px"),
    ({"offsets_px": [0, 440, 440]}, "offsets_px"),
    ({"offsets_px": list(range(9))}, "offsets_px"),
    ({"offsets_px": [0, True]}, "offsets_px"),
    ({"first_lead_px": True}, "first_lead_px"),
    ({"fps": 38.0}, "fps"),
    ({"speed_px_s": 0}, "speed_px_s"),
    ({"landing_gap_px": -1}, "landing_gap_px"),
    ({"observed_count": 4}, "observed_count"),
    ({"bank_observed": 1}, "bank_observed"),
    ({"run_id": r"D:\recordings\run-fixture"}, "run_id"),
    ({"clip": "/tmp/run-fixture"}, "clip"),
])
def test_reconstruction_contract_rejects_invalid_case(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        search.load_cases(_write_cases(tmp_path, [_reconstructed(**change)]))


def test_reconstruction_rejects_missing_fields_versions_and_duplicate_labels(tmp_path):
    row = _reconstructed()
    del row["clip"]
    with pytest.raises(ValueError, match="clip"):
        search.load_cases(_write_cases(tmp_path, [row]))
    with pytest.raises(ValueError, match="schema_version"):
        search.load_cases(_write_cases(tmp_path, [_reconstructed()], schema_version=True))
    with pytest.raises(ValueError, match="名称重复"):
        search.load_cases(_write_cases(tmp_path, [_reconstructed(), _reconstructed()]))


def test_cliff_search_cli_pairs_reconstructed_endings_and_holds_out_matching_library(tmp_path, capsys, monkeypatch):
    cases = _write_cases(tmp_path, [
        _reconstructed(lag_ms=99, detach_dist_px=1, geometry="partial"),
        _reconstructed("long", offsets_px=[0, 443, 886, 1329]),
        _reconstructed("other", run_id="run-other", first_lead_px=94),
    ], skipped=[{"reason": "fixture"}])
    feature = LampFeature(89, 290, frozenset(), frozenset())
    library = tmp_path / "lamp-library.json"
    library.write_text(json.dumps({
        "schema_version": 1,
        "samples": [LampSample(run_id, feature, "multi", 532, 443).record()
                    for run_id in ("run-fixture", "run-other", "run-external")],
    }), encoding="utf-8")

    def reject_config(*args, **kwargs):
        pytest.fail("cliff-search must not load the live configuration")

    monkeypatch.setattr(cli, "load_config", reject_config)
    assert cli.main([
        "cliff-search", "--cases-json", str(cases), "--case", "short", "--case", "long",
        "--train-seed", "1200", "--val-seed", "3401", "--lamp-library", str(library), "--json",
    ]) == 0
    report = json.loads(capsys.readouterr().out)

    assert report["experiment"] == "cliff-search"
    assert report["input"]["excluded_cases"] == 1
    assert report["input"]["selected_reconstructed_runs"] == ["run-fixture"]
    assert report["input"]["distinct_selected_worlds"] == 2
    assert report["library"]["used_samples"] == 1
    assert report["library"]["excluded_same_run_samples"] == 2
    assert report["cases"][0]["observed_count"] == 2
    assert report["cases"][0]["lag_ms"] == search.ASSUMED_LAG_MS
    assert report["cases"][0]["detach_dist_px"] == search.ASSUMED_DETACH_DIST_PX
    assert report["cases"][0]["train_results"][0]["seed"] == 1200
    assert [case["validation"][0]["seed"] for case in report["cases"]] == [3401, 3401]
    assert "library_reference" in report["cases"][0]["validation"][0]
    group, = report["prefix_groups"]
    assert group["distinct_layouts"] == 2
    assert group["source_runs"] == ["run-fixture"]
    assert group["common_uninjured_landing_verified"]
    assert {"short", "long"} == {row["case"] for row in group["validation_results"]}
    for pair in group["prefix_comparisons"]:
        assert pair["first_different_input_frame"] == pair["equal_input_frames"] > 0
        assert pair["first_action_mismatch_frame"] is None


def test_launch_override_changes_physics_and_keeps_default_assumptions(capsys):
    assert cli.main([
        "cliff-search", "--case", "shared-4", "--train-seed", "1200", "--val-seed", "3401", "--launch", "905", "--json",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    case = next(case for case in search.DEFAULT_CASES if case.name == "shared-4")
    row, = report["cases"]
    assert report["launch_override_px_s"] == row["swing_launch_px_s"] == 905
    assert report["reconstructed_physics_assumptions"]["swing_launch_vy_px_s"] == -905
    assert row["validation"][0]["baseline"]["caught_lamps"] != search.simulate(case, 3401).report()["caught_lamps"]
    assert case.swing_launch_px_s == 520


def test_batch_accepts_120_cases_and_retains_source_counts():
    base = search.DEFAULT_CASES[0]
    batch = tuple(
        replace(base, name=f"fixture-{i}", source="reconstructed", run_id=f"run-fixture-{i % 77}")
        for i in range(120)
    )
    report = search.compare(batch)
    assert len(report["cases"]) == report["input"]["selected_cases"] == 120
    assert report["input"]["excluded_cases"] == 0
    assert len(report["input"]["selected_reconstructed_runs"]) == 77
    assert report["input"]["distinct_selected_worlds"] == 1
    assert report["train_candidates"][0]["paired_trials"] == report["validation"]["paired_trials"] == 240


def test_large_prefix_group_comparison_covers_every_layout(monkeypatch):
    monkeypatch.setattr(search, "_MAX_ALL_PAIRS_LAYOUTS", 2)
    base = search.DEFAULT_CASES[0]
    cases = tuple(replace(base, name=f"bank-{gap}", landing_gap_px=gap) for gap in (220, 285, 340))
    report = search.compare(cases, (1200,), (3401,))
    group, = report["prefix_groups"]
    pairs = group["prefix_comparisons"]
    assert group["prefix_comparison_method"] == "adjacent_input_sequences"
    assert report["prefix_invariants_passed"]
    assert {pair["left_case"] for pair in pairs} | {pair["right_case"] for pair in pairs} == {case.name for case in cases}
    assert all(row["selected"]["space_up_frames"] for row in group["validation_results"])

    replay = search._replay_frames

    def divergent_replay(case, seed, timing):
        frames = replay(case, seed, timing)
        first, action = frames[0]
        if case == cases[1]:
            frames[0] = replace(first, t=first.t + 0.001), action
        elif case == cases[2]:
            frames[0] = first, not action
        return frames

    monkeypatch.setattr(search, "_replay_frames", divergent_replay)
    _, pairs = search._compare_prefix_group(cases, (3401,), search._BASELINE)
    mismatch, = [pair for pair in pairs if pair["first_action_mismatch_frame"] is not None]
    assert mismatch["first_action_mismatch_frame"] == 0
    assert {mismatch["left_case"], mismatch["right_case"]} == {cases[0].name, cases[2].name}


def test_edges_and_substep_results_move_with_timing():
    case = next(case for case in search.DEFAULT_CASES if case.name == "shared-4")
    baseline = search.simulate(case, 1200)
    early = search.simulate(case, 1200, search.Timing("early", "early", "early"))
    late = search.simulate(case, 1200, search.Timing("late", "late", "late"))

    assert early == search.simulate(case, 1200, search.Timing("early", "early", "early"))
    assert early.jumps[0].x_px < baseline.jumps[0].x_px < late.jumps[0].x_px < search.CLIFF_START_X
    assert early.attempts[1].pressed.frame < baseline.attempts[1].pressed.frame
    assert early.releases[0].kind == "input"
    assert early.releases[0].tick.frame < baseline.releases[0].tick.frame
    assert early.report()["caught_lamps"] == [1, 2, 3, 4]
    for hook in early.attempts:
        assert hook.resolution == "caught"
        assert hook.resolved.t_s > hook.pressed.t_s
        edge_index = next(i for i, edge in enumerate(early.space_edges) if edge.tick == hook.pressed)
        assert early.space_edges[edge_index].down
        assert early.space_edges[edge_index].visible_lamp_distances_px
        assert not early.space_edges[edge_index - 1].down
    baseline_1201 = search.simulate(case, 1201)
    late_1201 = search.simulate(case, 1201, search.Timing("late", "late", "late"))
    assert baseline_1201.landed and late_1201.bank_shortfall_px > 0
    assert late_1201.outcome == "fell_in_cliff_after_grapple"
    assert search._difference(baseline_1201, late_1201)["new_cliff_fall"]


@pytest.mark.parametrize("on_far_bank", [False, True])
def test_firing_and_touching_ground_in_one_substep_resolves_attempt(on_far_bank):
    case = search.DEFAULT_CASES[0]
    world = search._SearchWorld(case, random.Random(0))
    world.world_x = world.bank_x - 1 if on_far_bank else 10
    world.on_ground = False
    world.player_y = search._VISION.floor_surface_y - 1
    world.player_vy = 400

    world.step(0.003, True)

    attempt, = world.hooks
    assert world.on_ground and world.done == on_far_bank
    assert attempt.resolution == "landed_before_catch"
    assert attempt.resolved.t_s > attempt.pressed.t_s


def test_search_distinguishes_missed_shore_from_damage_and_reports_bounded_upper_limit():
    case = next(case for case in search.DEFAULT_CASES if case.name == "shared-4")
    unreachable = replace(case, name="far-bank", landing_gap_px=2000)
    laser = SimObstacle("laser", 80, 140, 420, 570)
    injured = search.simulate(replace(case, obstacles=(laser,)), 1200)
    assert injured.landed and not injured.uninjured and injured.damage_hits == 1

    report = search.compare((case, unreachable), (1200,), (3401,))
    far_bank = report["cases"][1]
    assert far_bank["offline_train_upper_bound"][0]["none_rescued"]
    pair = far_bank["validation"][0]
    assert pair["delta"]["unsaved"]
    assert pair["selected"]["bank_shortfall_px"] > 0
    assert not report["prefix_groups"][0]["common_uninjured_landing_verified"]


def test_no_silent_sampling_or_seed_overlap(monkeypatch):
    case = search.DEFAULT_CASES[0]

    def reject_sim(*args, **kwargs):
        pytest.fail("invalid batches must be rejected before simulation")

    monkeypatch.setattr(search, "simulate", reject_sim)
    with pytest.raises(ValueError, match="不能重叠"):
        search.compare((case,), (1,), (1,))
    with pytest.raises(ValueError, match="互不重复"):
        search.compare((case,), (1, 1), (2,))
    with pytest.raises(ValueError, match="找不到指定场景"):
        search.compare((case,), names=("missing",))
    with pytest.raises(ValueError, match="排除了指定场景"):
        search.compare((case,), names=(case.name,), lamp_counts=(4,))
    with pytest.raises(ValueError, match="上限为"):
        search.compare(tuple(replace(case, name=f"case-{i}") for i in range(search.MAX_SELECTED_CASES + 1)))
    with pytest.raises(ValueError, match="超出单场仿真范围"):
        search.compare((replace(case, fps=241),))
    with pytest.raises(ValueError, match="仿真预算"):
        search.compare(tuple(replace(case, name=f"slow-{i}", fps=240, landing_gap_px=6500) for i in range(48)))
