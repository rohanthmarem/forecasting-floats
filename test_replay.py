import numpy as np
import pytest

from tracks import CUTOFF, Track, load_tracks, eligible, history, DAY, HOUR
from replay import points, distances, observe, grade


def test_rules_table_4():
    error = [[1.2, 3.4, 6.3, 4.2, 1.8], [5.1, 17.4, 16.1, 8.5, 1.9], [8.2, 16.4, 34.2, 16.1, .5]]
    awards = points(np.array(error))
    np.testing.assert_array_equal(awards, [[5, 10, 10, 20, 100], [2, 0, 1, 10, 100], [1, 0, 0, 0, 0]])
    assert awards.sum() == 259


def test_rules_table_3():
    errors = np.repeat(np.array([[0], [4], [8], [16], [32.01]]), 5, axis=1)
    np.testing.assert_array_equal(points(errors), [[5, 10, 25, 50, 100], [2, 4, 10, 20, 40],
                                                   [1, 2, 5, 10, 20], [0, 0, 1, 2, 5], [0, 0, 0, 0, 0]])
    with pytest.raises(ValueError):
        points(np.array([[1, 2, 3, 4, np.nan]]))


def test_spherical_distance_across_date_line():
    assert distances(np.array([179.5+0j]), np.array([-179.5+0j]))[0] == pytest.approx(111.195, abs=.002)


def test_linear_interpolation_and_missing_transmissions():
    track = Track(np.array([0, 4, 11])*HOUR, np.array([1+2j, 5+10j, 6+11j]))
    assert observe(track, HOUR) == 2+4j
    assert observe(track, 8*HOUR) is None
    assert observe(track, 12*HOUR) is None
    assert observe(track, 12*HOUR, "last") == 6+11j


def test_four_prior_days_and_cutoff():
    times = np.arange(-96, 24, 2)*HOUR
    track = Track(times, np.full(len(times), -50+40j))
    past = history({"A": track}, 0)["A"]
    assert len(past.t) == 48
    assert max(past.t) < 0
    assert eligible(past, 0)
    assert not eligible(Track(past.t[1:], past.z[1:]), 0)


def test_training_release():
    tracks = load_tracks("data/training.csv")
    assert len(tracks) == 90
    assert sum(len(x.t) for x in tracks.values()) == 42150
    assert max(x.t[-1] for x in tracks.values()) == CUTOFF-38
    assert {k for k, x in tracks.items() if not eligible(x, CUTOFF)} == {"SPOT-010057", "SPOT-1166"}


def test_invalid_predictions_rejected():
    ts = np.arange(-100, 242)*HOUR
    track = Track(ts, np.full(len(ts), -50+40j))
    with pytest.raises(ValueError):
        grade({"A": track}, {}, 0)
    with pytest.raises(ValueError):
        grade({"A": track}, {"A": np.full(5, np.nan)}, 0)
    assert grade({"A": track}, {"A": np.full(5, -50+40j)}, 0).points.sum() == 190
