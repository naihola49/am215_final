import numpy as np
import pandas as pd
from conftest import make_design

from bluebikes_demand.baseline import HistoricalAverageBaseline


def test_baseline_is_slot_average_of_earlier_hours():
    mondays = pd.date_range("2026-03-02 08:00", periods=4, freq="7D")
    train = make_design(mondays[:2], [0, 0], [2, 4])
    test = make_design(mondays[2:], [0, 0], [9, 100])
    frozen = HistoricalAverageBaseline(expanding=False).fit(train).predict(test)
    np.testing.assert_allclose(frozen, [3.0, 3.0])
    exp = HistoricalAverageBaseline(expanding=True).fit(train).predict(test)
    # 3rd Monday: mean(2,4)=3; 4th Monday: mean(2,4,9)=5 -- never its own value 100.
    np.testing.assert_allclose(exp, [3.0, 5.0])


def test_baseline_unseen_slot_falls_back_to_station_mean():
    train = make_design(["2026-03-02 08:00", "2026-03-02 09:00"], [0, 0], [2, 6])
    test = make_design(["2026-03-03 15:00"], [0], [1])
    np.testing.assert_allclose(
        HistoricalAverageBaseline().fit(train).predict(test), [4.0]
    )
