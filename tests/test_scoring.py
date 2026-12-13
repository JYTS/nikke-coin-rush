import pytest

from coinrush.scoring import coin_breakdown, coin_points, total_score


@pytest.mark.parametrize(("distance", "gold", "silver", "points", "score"), [
    (1350, 896, 329, 2121, 181445),
    (1153, 752, 428, 1932, 155040),
    (1363, 908, 457, 2273, 183985),
    (3191, 2095, 1181, 5371, 429755),
    (998, 573, 403, 1549, 130465),
    (1854, 1108, 848, 3064, 245040),
    (2095, 1186, 689, 3061, 272245),
    (2271, 1390, 869, 3649, 300945),
    (1828, 988, 537, 2513, 234885),
    (418, 249, 153, 651, 55015),
    (4660, 4155, 1158, 9468, 679540),
    (0, 0, 0, 0, 0),
    (1, 0, 3, 3, 115),
    (1, 3, 0, 6, 250),
])
def test_scoring_rules(distance, gold, silver, points, score):
    assert coin_points(gold, silver) == points
    assert total_score(distance, gold, silver) == score
    assert coin_breakdown(distance, points, score) == (gold, silver)


@pytest.mark.parametrize(("distance", "points", "score"), [
    (1350, 2121, 191995),  # A fractional gold count.
    (1153, 1932, 155090),
    (1, 100, 560),       # Negative gold count.
    (1, 1, 145),         # Negative silver count.
    (-1, 0, 0),
    (0, -1, 0),
    (0, 0, -1),
])
def test_rejects_invalid_breakdown(distance, points, score):
    assert coin_breakdown(distance, points, score) is None
