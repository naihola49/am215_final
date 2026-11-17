import numpy as np
import pandas as pd
import pytest

from bluebikes_demand.features import Design

SEED = 20261116


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def simulate_design(
    rng: np.random.Generator,
    n_stations: int = 8,
    n_days: int = 28,
    delta: float = 0.3,
) -> tuple[Design, np.ndarray]:
    """Draw Y from the model itself with known parameters."""
    times = pd.date_range(
        "2026-03-02", periods=24 * n_days, freq="h"
    )  # starts on a Monday
    alpha = rng.normal(0.0, 0.5, n_stations)
    beta = np.r_[0.0, 0.8 * np.sin(2 * np.pi * np.arange(1, 24) / 24)]
    gamma = np.r_[0.0, rng.normal(0.0, 0.2, 6)]
    t_idx, s_idx = np.meshgrid(
        np.arange(len(times)), np.arange(n_stations), indexing="ij"
    )
    t_idx, s_idx = t_idx.ravel(), s_idx.ravel()
    tt = times[t_idx]
    hour = np.asarray(tt.hour)
    dow = np.asarray(tt.day_of_week)
    neighbors = rng.poisson(5.0, len(t_idx)).astype(float)
    eta = alpha[s_idx] + beta[hour] + gamma[dow] + delta * np.log1p(neighbors)
    y = rng.poisson(np.exp(eta))
    d = Design(
        y=y,
        station=s_idx,
        hour=hour,
        dow=dow,
        time=tt,
        neighbors=neighbors,
        own_lag=np.zeros(len(y)),
    )
    theta = np.r_[alpha, beta[1:], gamma[1:], delta]
    return d, theta


def make_design(times, station, y) -> Design:
    """Small hand-written Design with no covariates."""
    times = pd.DatetimeIndex(times)
    n = len(y)
    return Design(
        y=np.asarray(y),
        station=np.asarray(station),
        hour=np.asarray(times.hour),
        dow=np.asarray(times.day_of_week),
        time=times,
        neighbors=np.zeros(n),
        own_lag=np.zeros(n),
    )


def toy_trips() -> pd.DataFrame:
    """Five trips at two stations ~111 m apart over four hours."""
    return pd.DataFrame(
        {
            "started_at": pd.to_datetime(
                [
                    "2026-03-02 08:05",
                    "2026-03-02 08:50",
                    "2026-03-02 10:10",
                    "2026-03-02 09:30",
                    "2026-03-02 11:00",
                ]
            ),
            "start_station_id": pd.array(["A", "A", "A", "B", "B"], dtype="string"),
            "start_lat": [42.0, 42.0, 42.0, 42.001, 42.001],
            "start_lng": [-71.0] * 5,
        }
    )
