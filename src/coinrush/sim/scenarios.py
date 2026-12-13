"""Procedural and curated 2D level generators for closed-loop simulation."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from itertools import count

from coinrush.sim.physics import SimChandelier, SimCliff, SimCollectible, SimObstacle


@dataclass(frozen=True)
class ScenarioTrack:
    name: str
    cliffs: tuple[SimCliff, ...]
    obstacles: tuple[SimObstacle, ...]
    chandeliers: tuple[SimChandelier, ...]
    collectibles: tuple[SimCollectible, ...]
    length_px: float


def make_flat_safe_scenario(length_px: float = 80_000.0) -> ScenarioTrack:
    """Flat hazard-free track for baseline HP-drain and physics tests."""
    return ScenarioTrack(
        name="flat_safe",
        cliffs=(),
        obstacles=(),
        chandeliers=(),
        collectibles=(),
        length_px=length_px,
    )


def make_cliff_chandelier_scenario(
    cliff_x1: float = 360.0,
    cliff_w: float = 280.0,
    ch_offset_from_cliff_x1: float = 200.0,
) -> ScenarioTrack:
    """Single cliff paired with one overhead chandelier."""
    ch = SimChandelier(
        cid=1,
        world_x1=cliff_x1 + ch_offset_from_cliff_x1,
        world_x2=cliff_x1 + ch_offset_from_cliff_x1 + 146.0,
    )
    return ScenarioTrack(
        name="cliff_chandelier",
        cliffs=(SimCliff(cliff_x1, cliff_x1 + cliff_w),),
        obstacles=(),
        chandeliers=(ch,),
        collectibles=(),
        length_px=cliff_x1 + cliff_w + 1200.0,
    )


def make_laser_chandelier_scenario(
    laser_x1: float = 420.0,
    laser_w: float = 240.0,
    ch_x1: float = 450.0,
) -> ScenarioTrack:
    """Wide ground laser covered by an overhead chandelier."""
    return ScenarioTrack(
        name="laser_chandelier",
        cliffs=(),
        obstacles=(SimObstacle("laser", laser_x1, laser_x1 + laser_w, 540.0, 552.0),),
        chandeliers=(SimChandelier(cid=1, world_x1=ch_x1, world_x2=ch_x1 + 146.0),),
        collectibles=(),
        length_px=laser_x1 + laser_w + 1200.0,
    )


def make_chained_chandelier_scenario(
    cliff_x1: float = 400.0,
    cliff_w: float = 640.0,
) -> ScenarioTrack:
    """Wide open cliff requiring two chained chandelier grapples."""
    ch1 = SimChandelier(cid=1, world_x1=cliff_x1 + 145.0, world_x2=cliff_x1 + 291.0)
    ch2 = SimChandelier(cid=2, world_x1=cliff_x1 + 455.0, world_x2=cliff_x1 + 601.0)
    return ScenarioTrack(
        name="chained_chandelier",
        cliffs=(SimCliff(cliff_x1, cliff_x1 + cliff_w),),
        obstacles=(),
        chandeliers=(ch1, ch2),
        collectibles=(),
        length_px=cliff_x1 + cliff_w + 1200.0,
    )


def generate_scenario(seed: int, length_px: float = 125_000.0) -> ScenarioTrack:
    """Deterministically generate a mixed platform/obstacle/chandelier track."""
    rng = random.Random(seed)
    cliffs: list[SimCliff] = []
    obstacles: list[SimObstacle] = []
    chandeliers: list[SimChandelier] = []
    collectibles: list[SimCollectible] = []
    cid = 1
    col_id = 1
    cursor = 480.0

    while cursor < length_px:
        # Harder/wider gaps appear more often further down the track; spacing scales with vx ramp
        progress = min(1.0, cursor / 90_000.0)
        spacing_scale = 1.0 + 0.55 * progress
        choice = rng.choices(
            ("table", "laser_ch", "cliff_single", "cliff_chain"),
            weights=(0.24, 0.28, 0.28, 0.20 + 0.14 * progress),
            k=1,
        )[0]

        if choice == "table":
            tw = rng.uniform(42.0, 58.0)
            obstacles.append(SimObstacle("table", cursor, cursor + tw, 528.0, 562.0))
            if rng.random() < 0.4:
                collectibles.append(
                    SimCollectible(col_id, "gold_coin", cursor + 5.0, cursor + 33.0, 415.0, 443.0)
                )
                col_id += 1
            cursor += tw + rng.uniform(360.0, 520.0) * spacing_scale

        elif choice == "laser_ch":
            lw = rng.uniform(180.0, 290.0)
            obstacles.append(SimObstacle("laser", cursor, cursor + lw, 540.0, 552.0))
            ch_x1 = cursor + rng.uniform(25.0, max(35.0, lw - 125.0))
            chandeliers.append(SimChandelier(cid, ch_x1, ch_x1 + 146.0))
            cid += 1
            if rng.random() < 0.35:
                kind = rng.choice(("gold_coin", "chocolate", "shield"))
                collectibles.append(
                    SimCollectible(col_id, kind, ch_x1 + 45.0, ch_x1 + 75.0, 385.0, 415.0)
                )
                col_id += 1
            cursor += lw + rng.uniform(380.0, 540.0) * spacing_scale

        elif choice == "cliff_single":
            if rng.random() < 0.78:
                cw = rng.uniform(200.0, 330.0)
                cliffs.append(SimCliff(cursor, cursor + cw))
                ch_x1 = cursor + rng.uniform(115.0, max(125.0, cw - 70.0))
                chandeliers.append(SimChandelier(cid, ch_x1, ch_x1 + 146.0))
                cid += 1
            else:
                cw = rng.uniform(125.0, 175.0)
                cliffs.append(SimCliff(cursor, cursor + cw))
            cursor += cw + rng.uniform(380.0, 540.0) * spacing_scale

        else:  # cliff_chain
            gap1 = rng.uniform(250.0, 310.0)
            cw = gap1 + rng.uniform(290.0, 380.0)
            cliffs.append(SimCliff(cursor, cursor + cw))
            ch1_x1 = cursor + rng.uniform(115.0, 165.0)
            ch2_x1 = ch1_x1 + gap1 + rng.uniform(15.0, 55.0)
            chandeliers.append(SimChandelier(cid, ch1_x1, ch1_x1 + 146.0))
            cid += 1
            chandeliers.append(SimChandelier(cid, ch2_x1, ch2_x1 + 146.0))
            cid += 1
            if rng.random() < 0.45:
                collectibles.append(
                    SimCollectible(col_id, "chocolate", ch1_x1 + 170.0, ch1_x1 + 200.0, 355.0, 385.0)
                )
                col_id += 1
            cursor += cw + rng.uniform(400.0, 560.0) * spacing_scale

    return ScenarioTrack(
        name=f"gen_{seed}",
        cliffs=tuple(cliffs),
        obstacles=tuple(obstacles),
        chandeliers=tuple(chandeliers),
        collectibles=tuple(collectibles),
        length_px=length_px,
    )


def generate_scoring_scenario(seed: int, length_px: float = 125_000.0) -> ScenarioTrack:
    """Add seeded scoring opportunities without consuming the terrain RNG."""
    track = generate_scenario(seed, length_px)
    rng = random.Random(f"scoring-normal:{seed}")
    collectibles = list(track.collectibles)
    ids = count(max((c.cid for c in collectibles), default=0) + 1)

    def add(kind: str, x: float, y: float) -> None:
        collectibles.append(SimCollectible(next(ids), kind, x, x + 18.0, y, y + 18.0))

    x = 230.0
    while x + 145.0 < length_px:
        for i in range(4):
            add("silver_coin", x + 38.0 * i, 520.0)
        high_y = rng.choice((290.0, 420.0, 440.0))
        for i in range(4):
            add("gold_coin", x + 42.0 * i, high_y)
        x += rng.uniform(440.0, 610.0)

    x = 420.0
    while x + 18.0 < length_px:
        kind = rng.choice(("blueprint", "blueprint", "chocolate"))
        y = rng.choice((410.0, 435.0, 435.0, 520.0))
        add(kind, x, y)
        x += rng.uniform(850.0, 1_450.0)

    return replace(track, collectibles=tuple(collectibles))


def generate_rush_scenario(seed: int, round_number: int, length_px: float) -> ScenarioTrack:
    """Build a flat bonus track with separate ground, jump and chandelier routes."""
    rng = random.Random(f"scoring-rush:{seed}:{round_number}")
    collectibles: list[SimCollectible] = []
    chandeliers: list[SimChandelier] = []
    x = 170.0
    while x < length_px:
        mid_y = rng.choice((400.0, 435.0, 460.0))
        for i in range(10):
            px = x + 40.0 * i
            if px + 16.0 >= length_px:
                break
            for kind, y in (("silver_coin", 520.0), ("gold_coin", mid_y), ("gold_coin", 300.0)):
                collectibles.append(SimCollectible(len(collectibles) + 1, kind, px, px + 16.0, y, y + 16.0))
        if rng.random() < 0.7 and x + 334.0 < length_px:
            chandeliers.append(SimChandelier(len(chandeliers) + 1, x + 188.0, x + 334.0))
        x += rng.uniform(500.0, 660.0)
    return ScenarioTrack(f"rush_{seed}_{round_number}", (), (), tuple(chandeliers), tuple(collectibles), length_px)
