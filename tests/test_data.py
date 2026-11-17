import numpy as np
from conftest import toy_trips

from bluebikes_demand.data import aggregate_hourly, load_panel, save_panel


def test_aggregate_fills_zeros_and_active_span():
    panel = aggregate_hourly(toy_trips())
    assert list(panel.stations) == ["A", "B"]
    np.testing.assert_array_equal(panel.counts, [[2, 0], [0, 1], [1, 0], [0, 1]])
    np.testing.assert_array_equal(panel.active[:, 1], [False, True, True, True])


def test_parquet_round_trip(tmp_path):
    panel = aggregate_hourly(toy_trips())
    save_panel(panel, tmp_path / "p")
    back = load_panel(tmp_path / "p")
    np.testing.assert_array_equal(back.counts, panel.counts)
    np.testing.assert_array_equal(back.active, panel.active)
    np.testing.assert_allclose(back.lat, panel.lat)
