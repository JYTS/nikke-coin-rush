"""Compare second-hook input frames in the offline cliff simulator."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from coinrush.sim.cliff_search import Hook, _SearchWorld


@dataclass(frozen=True, slots=True)
class RelayAttempt:
    """Report the actual physics outcome for a single rising edge."""

    input_frame: int
    outcome: Literal["too_early", "key_held", "target_caught", "other_caught", "whiff", "ended", "pending"]
    hook: Hook | None = None


def compare_relay_frames(
    world: _SearchWorld,
    target_lamp_id: int,
    frame_intervals_s: Sequence[float],
    *,
    cooldown_s: float = 0.0,
) -> tuple[RelayAttempt, RelayAttempt]:
    """Fork one simulated post-catch pose and press now or after one frame.

    The caller supplies the actual frame durations to compare, including
    enough follow-up frames for the claw to resolve. A pending attempt
    reports when the supplied horizon ended first. Cooldown is the time
    still owed at the snapshot, measured from the input controller's
    release. The two branches use the same durations and original state.
    """
    intervals = tuple(frame_intervals_s)
    if len(intervals) < 2 or any(not math.isfinite(dt) or dt <= 0.0 for dt in intervals):
        raise ValueError("at least two positive finite frame intervals are required")
    if not math.isfinite(cooldown_s):
        raise ValueError("cooldown must be finite")
    if world.done or world.on_ground or world.grapple_phase != "IDLE" or len(world.hooks) != 1:
        raise ValueError("expected a free-flight snapshot after the first catch")
    first = world.hooks[0]
    if first.resolution != "caught" or first.lamp_id == target_lamp_id:
        raise ValueError("expected a target different from the first caught lamp")

    now = _press(world, target_lamp_id, intervals, cooldown_s, skip=0)
    after_one = _press(world, target_lamp_id, intervals, cooldown_s, skip=1)
    return now, after_one


def _press(
    world: _SearchWorld, target: int, intervals: tuple[float, ...], cooldown_s: float, *, skip: int,
) -> RelayAttempt:
    frame = world.frame + skip
    if cooldown_s > sum(intervals[:skip]) + 1e-9:
        return RelayAttempt(frame, "too_early")
    branch = copy.deepcopy(world)
    if skip:
        branch.step(intervals[0], False)
        branch.frame += 1
    if branch.done or branch.on_ground:
        return RelayAttempt(frame, "ended")
    if branch.prev_space_down:
        return RelayAttempt(frame, "key_held")

    for dt in intervals[skip:]:
        branch.step(dt, True)
        branch.frame += 1
        if len(branch.hooks) > 1:
            hook = branch.hooks[-1]
            if hook.resolution == "caught":
                return RelayAttempt(frame, "target_caught" if hook.lamp_id == target else "other_caught", hook)
            if hook.resolution == "whiff":
                return RelayAttempt(frame, "whiff", hook)
            if hook.resolution != "pending" or branch.done:
                return RelayAttempt(frame, "ended", hook)
        if branch.done:
            return RelayAttempt(frame, "ended")
    return RelayAttempt(frame, "pending", branch.hooks[-1])
