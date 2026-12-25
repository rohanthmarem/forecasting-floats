import numpy as np
from scipy.stats import chi2

from shapes import MASSES, Cloud, to_degrees, to_km


def normal_places(rng, count, deviations=(60, 25), at=(40.0, -30.0)):
    return to_degrees(rng.standard_normal((count, 2)) * deviations, *at)


def test_projection_round_trip():
    rng = np.random.default_rng(1)
    points = rng.uniform(-500, 500, (200, 2))
    places = to_degrees(points, 45, -20)
    np.testing.assert_allclose(to_km(places[:, 0], places[:, 1], 45, -20), points, atol=1e-6)


def test_projection_preserves_area():
    lat = np.r_[np.linspace(40, 42, 400), np.full(400, 42), np.linspace(42, 40, 400), np.full(400, 40)]
    lon = np.r_[np.full(400, -30), np.linspace(-30, -27, 400), np.full(400, -27), np.linspace(-27, -30, 400)]
    x, y = to_km(lat, lon, 38, -33).T
    outline = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
    exact = 6371.0088 ** 2 * np.radians(3) * (np.sin(np.radians(42)) - np.sin(np.radians(40)))
    assert abs(outline / exact - 1) < 1e-4


def test_area_matches_a_known_ellipse():
    rng = np.random.default_rng(2)
    cloud = Cloud(normal_places(rng, 2000))
    exact = np.pi * chi2.ppf(0.9, 2) * 60 * 25
    found = np.interp(0.9, MASSES, cloud.areas())
    assert abs(found / exact - 1) < 0.15


def test_honest_cloud_covers_nine_in_ten():
    rng = np.random.default_rng(3)
    hits = []
    for _ in range(400):
        places = normal_places(rng, 2001)
        hits.append(Cloud(places[:2000]).level(*places[2000]) <= 0.9)
    assert 0.86 < np.mean(hits) < 0.95


def test_split_cloud_leaves_the_gap_empty():
    rng = np.random.default_rng(4)
    points = rng.standard_normal((2000, 2)) * 12 + np.where(rng.random(2000) < 0.5, -100, 100)[:, None] * [1, 0]
    cloud = Cloud(to_degrees(points, 40, -30))
    assert cloud.level(40, -30) > 0.95
    assert cloud.level(*to_degrees(np.array([[100.0, 0.0]]), 40, -30)[0]) < 0.6


def test_distant_place_is_outside():
    rng = np.random.default_rng(5)
    assert Cloud(normal_places(rng, 2000)).level(10, 10) == 1.0
