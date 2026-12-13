"""Scoring rules shared by settlement validation and simulation."""

_POINTS_PER_GOLD = 2
_SCORE_PER_GOLD = 50
_SCORE_PER_SILVER = 5


def coin_points(gold: int, silver: int) -> int:
    return _POINTS_PER_GOLD * gold + silver


def total_score(distance_m: int, gold: int, silver: int) -> int:
    return 100 * distance_m + _SCORE_PER_GOLD * gold + _SCORE_PER_SILVER * silver


def coin_breakdown(distance_m: int, points: int, score: int) -> tuple[int, int] | None:
    """Return the unique nonnegative integer (gold, silver) solution, if any."""
    if any(type(value) is not int or value < 0 for value in (distance_m, points, score)):
        return None
    gain_per_gold = _SCORE_PER_GOLD - _POINTS_PER_GOLD * _SCORE_PER_SILVER
    gold, remainder = divmod(score - total_score(distance_m, 0, points), gain_per_gold)
    silver = points - coin_points(gold, 0)
    return (gold, silver) if remainder == 0 and gold >= 0 and silver >= 0 else None
