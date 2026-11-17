import numpy as np
import pandas as pd
from conftest import toy_trips

from bluebikes_demand.data import aggregate_hourly
from bluebikes_demand.features import build_design, haversine_matrix, neighbor_matrix


def test_haversine_one_degree_latitude():
    d = haversine_matrix(np.array([42.0, 43.0]), np.array([-71.0, -71.0]))
    # One degree of latitude on a sphere of radius R is R * pi / 180.
    np.testing.assert_allclose(d[0, 1], 6_371_008.8 * np.pi / 180, rtol=1e-12)
    assert d[0, 0] == 0


def test_neighbor_matrix_excludes_self_and_far():
    lat = np.array([42.0, 42.001, 42.1])  # ~111 m apart, then ~11 km
    a = neighbor_matrix(lat, np.full(3, -71.0), radius_m=500)
    np.testing.assert_array_equal(a, [[0, 1, 0], [1, 0, 0], [0, 0, 0]])


def test_design_uses_previous_hour():
    panel = aggregate_hourly(toy_trips())
    d = build_design(panel, radius_m=500)
    # Target A at 09:00: own lag = A at 08:00 = 2; neighbour B inactive at 08:00.
    row = np.flatnonzero(
        (d.station == 0) & (d.time == pd.Timestamp("2026-03-02 09:00"))
    )[0]
    assert d.own_lag[row] == 2 and d.y[row] == 0
    # Target A at 10:00: neighbour B at 09:00 had 1 departure.
    row = np.flatnonzero(
        (d.station == 0) & (d.time == pd.Timestamp("2026-03-02 10:00"))
    )[0]
    assert d.neighbors[row] == 1 and d.y[row] == 1
