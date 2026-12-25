import numpy as np
import pandas as pd

from methods import LEADS, areas_of, bar, grade, limits_for, scores_of


def table_of(rng, count):
    return pd.DataFrame({"date": "d", "buoy": np.arange(count).astype(str), "day": np.resize(LEADS, count),
                         "mobility_km": rng.uniform(5, 100, count), "spread": rng.uniform(5, 100, count),
                         "opus_east": rng.normal(0, 30, count), "opus_north": rng.normal(0, 30, count)})


def test_bar_takes_the_ninth_of_ten():
    assert bar(np.arange(1, 20), 0.9) == 18
    assert bar([1, 2, 3], 0.9) == np.inf


def test_calibrated_circle_covers_new_buoys():
    rng = np.random.default_rng(1)
    method = {"kind": "circle", "pin": "opus", "by": "movement", "power": 0.0}
    first, second = table_of(rng, 20000), table_of(rng, 20000)
    limits = limits_for(method, scores_of(method, first, None), first, 0.9)
    assert abs(grade(method, second, None, limits).inside.mean() - 0.9) < 0.01


def test_circle_area_uses_the_scaled_radius():
    rng = np.random.default_rng(2)
    table = table_of(rng, 5)
    method = {"kind": "circle", "pin": "opus", "by": "spread", "power": 1.0}
    shapes = {"root": np.eye(2) * table.spread.to_numpy()[:, None, None]}
    np.testing.assert_allclose(areas_of(method, table, shapes, dict.fromkeys(map(str, LEADS), 2.0)), np.pi * (2 * table.spread) ** 2)


def test_full_ellipse_follows_the_cloud_axes():
    table = table_of(np.random.default_rng(3), 5)
    root = np.linalg.cholesky(np.array([[900.0, 200.0], [200.0, 100.0]]))
    shapes = {"root": np.repeat(root[None], 5, axis=0)}
    method = {"kind": "ellipse", "pin": "opus", "by": "spread", "power": 1.0}
    offset = table[["opus_east", "opus_north"]].to_numpy()
    expected = np.sqrt(np.einsum("ni,ij,nj->n", offset, np.linalg.inv(root @ root.T), offset))
    np.testing.assert_allclose(scores_of(method, table, shapes), expected)
    np.testing.assert_allclose(areas_of(method, table, shapes, dict.fromkeys(map(str, LEADS), 1.0)), np.pi * np.sqrt(np.linalg.det(root @ root.T)))


def test_even_limits_hold_for_every_speed():
    rng = np.random.default_rng(4)
    first, second = table_of(rng, 60000), table_of(rng, 60000)
    for table in (first, second):
        table["opus_east"] *= table.mobility_km / 30
    method = {"kind": "circle", "pin": "opus", "by": "movement", "power": 0.0, "even": True}
    limits = limits_for(method, scores_of(method, first, None), first, 0.9)
    covered = grade(method, second, None, limits).groupby("speed").inside.mean()
    assert len(limits) == 15 and (covered - 0.9).abs().max() < 0.015


def test_missing_cloud_uses_calibration_spread_not_test_median():
    table = table_of(np.random.default_rng(5), 4)
    table["spread"] = [100.0, 200.0, 300.0, 400.0]
    shapes = {"root": np.full((4, 2, 2), np.nan)}
    method = {"kind": "circle", "pin": "opus", "by": "spread", "power": 1.0}
    a1 = areas_of(method, table, shapes, dict.fromkeys(map(str, LEADS), 1.0), default_spread=25.0)
    table["spread"] = [1.0, 2.0, 3.0, 4.0]
    a2 = areas_of(method, table, shapes, dict.fromkeys(map(str, LEADS), 1.0), default_spread=25.0)
    np.testing.assert_allclose(a1, np.pi * 25.0 ** 2)
    np.testing.assert_allclose(a1, a2)


def test_equal_day_interval_matches_by_day_weighting():
    from grade import interval
    # Day 2 has 100 rows (1.0), Day 10 has 10 rows (0.0); equal-day mean is 0.5 for every date
    rows = pd.DataFrame({
        "date": ["d1"] * 110 + ["d2"] * 110,
        "day": [2] * 100 + [10] * 10 + [2] * 100 + [10] * 10,
        "inside": [1.0] * 100 + [0.0] * 10 + [1.0] * 100 + [0.0] * 10,
    })
    lo, hi = interval(rows, "inside", equal_days=True)
    assert abs(lo - 0.5) < 1e-12 and abs(hi - 0.5) < 1e-12
