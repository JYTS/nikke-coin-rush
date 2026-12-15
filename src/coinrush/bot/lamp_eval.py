"""Read-only walk-forward evaluation of chandelier encounters by recorded run."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import groupby
from pathlib import Path
from statistics import median

from coinrush.bot.config import BotConfig
from coinrush.bot.fault_eval import _load_trace, _read_bgr_image, discover_run_dirs
from coinrush.bot.flight_log import _csv_only_meta
from coinrush.bot.lamp_flight import read_release_flight, release_flight_metrics
from coinrush.bot.lamp_layout import (
    MAX_LIBRARY_BYTES, MAX_LIBRARY_SAMPLES, MAX_SCENE_MS, SCHEMA_VERSION,
    LampFeature, LampObserver, LampSample, _CLIPPED_EDGE_ERROR_PX, _MAX_OPEN_CHECK_S, _MAX_OPEN_CHECKS,
    _OPEN_CLIFF_BOUNDS_VERSION, _OpenCliffSpan, _match_layout,
)
from coinrush.bot.tracker import PerceptionTracker
from coinrush.vision.config import VisionConfig
from coinrush.vision.detector import TerminalStateGuard, VisionDetector

_STAMP = "%Y%m%d-%H%M%S"


@dataclass(frozen=True)
class _Run:
    run_id: str
    stamp: str
    meta: Path
    clip: Path | None = None


def _timestamp(value: str) -> str:
    return datetime.fromisoformat(value).astimezone().strftime(_STAMP)


def _runs(root: Path, through: str | None) -> list[_Run]:
    runs = [_Run(path.name, path.name[4:19], path / "meta.json", path)
            for path in discover_run_dirs(root / "runs", through=through or "99999999-999999")]
    # CSV-only runs can contribute when the recorder included a lamp summary.
    # Abandoned observations may be fragments of the same later completed run.
    csv_path = root / "runs.csv"
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            stamps = {row["timestamp"] for row in csv.DictReader(handle)
                      if row.get("timestamp") and not row.get("run_dir")}
        for stamp in stamps:
            try:
                path = _csv_only_meta(root, stamp)
                runs.append(_Run("csv:" + stamp, _timestamp(stamp), path))
            except ValueError:
                continue
    return sorted((run for run in runs if through is None or run.stamp <= through),
                  key=lambda run: (run.stamp, run.run_id))


def _meta(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _saved_encounters(meta: dict) -> tuple[list[dict], int, dict | None] | None:
    stats = meta.get("run_stats")
    evidence = stats.get("lamp_evidence") if isinstance(stats, dict) else None
    if (not isinstance(evidence, dict) or type(evidence.get("schema_version")) is not int
            or evidence["schema_version"] != SCHEMA_VERSION):
        return None
    rows = evidence.get("encounters")
    if not isinstance(rows, list):
        return None
    # Keep the source intact, including an explicitly empty live observation.
    # Reject damaged payloads instead of silently training from a partial run.
    for row in rows:
        if (not isinstance(row, dict) or row.get("kind") not in ("cliff", "laser")
                or row.get("observed") not in ("multi", "single", "unknown")
                or row.get("outcome") not in ("crossed", "interrupted", "unknown")):
            return None
        if row.get("refusal") is not None and not isinstance(row["refusal"], str):
            return None
        for key in ("actual_next_ms", "cutoff_ms"):
            value = row.get(key)
            if value is not None and (type(value) not in (float, int) or not 0 <= value <= MAX_SCENE_MS):
                return None
    try:
        json.dumps(rows, allow_nan=False)
    except (ValueError, OverflowError, RecursionError):
        return None
    omitted = evidence.get("omitted_encounters", 0)
    if type(omitted) is not int or omitted < 0:
        return None
    flight = read_release_flight(evidence["release_flight"]) if "release_flight" in evidence else None
    return rows, omitted, flight


def _numeric(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _tail_encounters(run: Path, detector: VisionDetector, vision: VisionConfig, bot: BotConfig,
                     library: tuple[LampSample, ...]) -> tuple[dict, int, int]:
    trace = _load_trace(run / "bot_trace.csv")
    tracker = PerceptionTracker(bot, vision)
    terminal = TerminalStateGuard(bot.target_fps)
    observer = LampObserver(vision, library)
    prev_index = -1
    prev_t = -1.0
    prev_down = None
    used = skipped = 0
    for idx, row in sorted(trace.items()):
        t = _numeric(row.get("t"))
        path = run / "frames" / f"{idx:06d}.jpg"
        image = _read_bgr_image(path) if t is not None and t > prev_t else None
        if image is None or idx != prev_index + 1:
            observer.interrupt("missing_frame")
            terminal.interrupt()
            tracker.reset()
            prev_down = None
        prev_index = idx
        if image is None:
            skipped += 1
            continue
        prev_t = t
        p = terminal.update(t, detector.analyze(image))
        p = replace(p, is_rush=p.is_rush or row.get("is_rush") == "1",
                    is_transition=p.is_transition or row.get("is_transition") == "1")
        ts = tracker.update(t, p)
        recorded_vx = _numeric(row.get("vx"))
        if recorded_vx is not None and bot.min_vx_px_s <= recorded_vx <= bot.max_vx_px_s:
            ts = replace(ts, vx_px_s=recorded_vx)
        down = row.get("space_down")
        observer.observe(
            ts, row.get("reason") or "", down == "1" and prev_down == "0",
            space_released=down == "0" and prev_down == "1",
        )
        prev_down = down
        used += 1
    observer.interrupt("tail_end")
    return observer.summary(), used, skipped


def _feature(row: dict) -> LampFeature | None:
    if (row.get("kind") != "cliff"
            or row.get("refusal") in ("next_already_visible", "leading_lamp_unobserved")
            or row.get("cutoff_ms") is None or row.get("feature") is None):
        return None
    try:
        return LampFeature.from_record(row["feature"])
    except (TypeError, KeyError, ValueError, OverflowError):
        return None


def _sample(run_id: str, row: dict) -> LampSample | None:
    feature = _feature(row)
    observed = row.get("observed")
    if feature is None or row.get("first_lamp_conflict"):
        return None
    if observed == "single" and row.get("outcome") == "crossed":
        bank = _numeric(row.get("far_edge_px")) if row.get("complete_scan") is True else None
        tail = bank - feature.first_px if bank is not None else 0.0
        return LampSample(run_id, feature, observed, None, None, tail if 0.01 <= tail <= 10_000 else None)
    if observed == "multi":
        try:
            return LampSample.from_record({
                "run_id": run_id, "feature": feature.record(), "observed": observed,
                "next_ms": row.get("actual_next_ms"), "next_px": row.get("next_offset_px"),
            })
        except (TypeError, KeyError, ValueError):
            return None
    return None


def _open_cliff_checks(row: dict) -> tuple[tuple[float, _OpenCliffSpan], ...]:
    checks = row.get("open_cliff_checks")
    version = row.get("open_cliff_bounds_version", 1)
    if (type(version) is not int or version not in (1, _OPEN_CLIFF_BOUNDS_VERSION)
            or not isinstance(checks, list) or len(checks) > _MAX_OPEN_CHECKS):
        return ()
    readings = []
    cutoff = row["cutoff_ms"]
    last_ms, last_px = cutoff - 1, 0.0
    for check in checks:
        if (not isinstance(check, list) or len(check) not in (2, 3)
                or any(type(x) not in (float, int) for x in check)):
            return ()
        ms, px = check[:2]
        if not (last_ms < ms and cutoff <= ms <= cutoff + _MAX_OPEN_CHECK_S * 1000
                and last_px < px <= 10_000):
            return ()
        last_ms, last_px = ms, px
        if len(check) == 2:
            # Legacy readings lack the current-frame visibility bound.
            continue
        visible_px = check[2]
        if not px <= visible_px <= 10_000:
            return ()
        if version == 1:
            # Old triples did not identify left-clipped sightings.
            px -= _CLIPPED_EDGE_ERROR_PX
            visible_px += _CLIPPED_EDGE_ERROR_PX
        if px > 0:
            readings.append((ms, _OpenCliffSpan(px, visible_px)))
    return tuple(readings)


def _reevaluate(row: dict, library: tuple[LampSample, ...]) -> dict:
    feature = _feature(row)
    if feature is not None:
        match = _match_layout(feature, library)
        result = match.predict()
        prediction_ms = row["cutoff_ms"] if result["prediction"] == "multi" else None
        if prediction_ms is None:
            for ms, span in _open_cliff_checks(row):
                late = match.predict(span)
                if late["prediction"] == "multi":
                    result, prediction_ms = late, ms
                    break
        return {**row, **result, "prediction_ms": prediction_ms}
    return {
        **row, "prediction": "unknown", "support": 0, "expected_next_ms": None,
        "expected_next_ms_range": None, "expected_next_px_range": None, "match_basis": None,
        "refusal": row.get("refusal") or "cutoff_unobserved", "prediction_ms": None,
    }


def _metrics(rows: list[dict]) -> dict:
    errors = []
    lead = []
    labels: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    refusals: Counter[str] = Counter()
    for row in rows:
        observed, prediction = row["observed"], row["prediction"]
        labels[observed] += 1
        outcomes[row["outcome"]] += 1
        actual, expected = row.get("actual_next_ms"), row.get("expected_next_ms")
        cutoff, prediction_ms = row.get("cutoff_ms"), row.get("prediction_ms")
        elapsed = prediction_ms - cutoff if prediction_ms is not None and cutoff is not None else 0.0
        if prediction == "unknown":
            refusals[row["refusal"] or "unknown"] += 1
        elif actual is not None and actual <= elapsed:
            refusals["prediction_after_next"] += 1
        else:
            labels["predicted_multi"] += 1
            label = "unknown" if row.get("first_lamp_conflict") else observed
            labels["predicted_multi_observed_" + label] += 1
            if actual is not None and expected is not None:
                lead.append(round(actual - elapsed, 2))
                errors.append(abs(expected - actual))
    return {
        "encounters": len(rows), "predicted_multi": labels["predicted_multi"],
        "observed_multi": labels["multi"], "observed_single": labels["single"],
        "observed_unknown": labels["unknown"], "confirmed_multi": labels["predicted_multi_observed_multi"],
        "false_multi": labels["predicted_multi_observed_single"],
        "unverified_multi": labels["predicted_multi_observed_unknown"],
        "missed_multi": labels["multi"] - labels["predicted_multi_observed_multi"],
        "outcomes": dict(outcomes), "refusals": dict(refusals),
        "timed_predictions": len(errors), "lead_median_ms": median(lead) if lead else None,
        "error_median_ms": median(errors) if errors else None, "error_max_ms": max(errors, default=None),
    }


def evaluate_lamps(root: Path, vision: VisionConfig, bot: BotConfig, *,
                   through: str | None = None, last_n: int | None = None
                   ) -> tuple[dict, tuple[LampSample, ...]]:
    if through is not None:
        try:
            canonical = datetime.strptime(through, _STAMP).strftime(_STAMP)
        except ValueError:
            canonical = ""
        if canonical != through or not through:
            raise ValueError("--through 需要 YYYYMMDD-HHMMSS 格式")
    if last_n is not None and last_n <= 0:
        raise ValueError("--last 必须大于 0")
    root = root.resolve()
    if root.name == "runs":
        root = root.parent
    runs = _runs(root, through)
    runs = [run for run in runs if run.clip is not None or _saved_encounters(_meta(run.meta)) is not None]
    if last_n is not None:
        runs = runs[-last_n:]
    detector = VisionDetector(vision)
    training: list[LampSample] = []
    reports = []
    # Take one immutable training snapshot per timestamp. A directory suffix
    # distinguishes clips recorded in the same second but implies no order.
    for _, batch in groupby(runs, key=lambda run: run.stamp):
        earlier = tuple(training)
        for run in batch:
            saved = _saved_encounters(_meta(run.meta))
            used = skipped = 0
            flight_used = flight_skipped = 0
            if saved is not None:
                encounters, omitted, flight = saved
                rows = [_reevaluate(row, earlier) for row in encounters]
                source = "digital"
                flight_source = "digital" if flight is not None else "unavailable"
                if flight is None and run.clip is not None:
                    tail, flight_used, flight_skipped = _tail_encounters(run.clip, detector, vision, bot, ())
                    if flight_used:
                        flight = tail["release_flight"]
                        flight_source = "tail"
            elif run.clip is not None:
                tail, used, skipped = _tail_encounters(run.clip, detector, vision, bot, earlier)
                rows, omitted = tail["encounters"], tail["omitted_encounters"]
                source = "tail" if used else "unavailable"
                flight, flight_source = (tail["release_flight"] if used else None), source
                flight_used, flight_skipped = used, skipped
            else:
                continue
            samples = [sample for row in rows if (sample := _sample(run.run_id, row)) is not None]
            reports.append({
                "run_id": run.run_id, "source": source, "earlier_runs": len({row.run_id for row in earlier}),
                "frames_used": used, "frames_skipped": skipped, "samples": len(samples),
                "encounters": rows, "omitted_encounters": omitted,
                "release_flight": flight, "release_flight_source": flight_source,
                "release_flight_frames_used": flight_used, "release_flight_frames_skipped": flight_skipped,
            })
            training.extend(samples)
    all_rows = [row for report in reports for row in report["encounters"]]
    return {
        "schema_version": SCHEMA_VERSION, "runs": reports,
        "sources": dict(Counter(report["source"] for report in reports)),
        "omitted_encounters": sum(report["omitted_encounters"] for report in reports),
        "training_samples": len(training), "training_runs": len({sample.run_id for sample in training}),
        "release_flight": release_flight_metrics(report["release_flight"] for report in reports),
        **{kind: _metrics([row for row in all_rows if row["kind"] == kind]) for kind in ("cliff", "laser")},
    }, tuple(training)


def export_library(path: Path, recordings: Path, samples: tuple[LampSample, ...]) -> None:
    root = recordings.resolve()
    if root.name == "runs":
        root = root.parent
    if path.resolve().is_relative_to(root):
        raise ValueError("吊灯库须导出到录制目录之外")
    if len(samples) > MAX_LIBRARY_SAMPLES:
        raise ValueError(f"吊灯库超过 {MAX_LIBRARY_SAMPLES} 条样本，请缩小录制范围")
    data = {"schema_version": SCHEMA_VERSION, "samples": [sample.record() for sample in samples]}
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode("utf-8")) > MAX_LIBRARY_BYTES:
        raise ValueError("吊灯库超过 4 MiB，请缩小录制范围")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
