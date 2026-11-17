r"""Historical-average baseline (no model).

The baseline prediction for station ``i`` at an hour with day of week ``k`` and
hour of day ``h`` is

.. math:: B_i(k, h) = \frac{1}{|T|} \sum_{t \in T} Y_{i,t},

where ``T`` is the set of earlier hours at station ``i`` that fall on weekday
``k`` at hour ``h``. It fits nothing: it is a table of slot averages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bluebikes_demand.features import Design


class HistoricalAverageBaseline:
    """Slot average :math:`B_i(k, h)` over earlier hours.

    Parameters
    ----------
    expanding : bool, default True
        If ``True``, the prediction for an hour in the evaluation set averages
        *every* earlier same-slot hour, including earlier evaluation hours
        (the Milestone 2 definition, "every earlier Monday 8-9 AM"). It never
        uses the hour being predicted or anything after it. If ``False``, the
        table is frozen at the end of the training data.
    """

    def __init__(self, expanding: bool = True) -> None:
        self.expanding = expanding
        self._history: pd.DataFrame | None = None
        self._table: pd.Series | None = None
        self._station_mean: pd.Series | None = None

    @staticmethod
    def _frame(d: Design) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "station": d.station,
                "dow": d.dow,
                "hour": d.hour,
                "time": d.time,
                "y": d.y,
            }
        )

    def fit(self, train: Design) -> HistoricalAverageBaseline:
        """Store the training history and its slot averages.

        Parameters
        ----------
        train : Design

        Returns
        -------
        HistoricalAverageBaseline
            ``self``.
        """
        hist = self._frame(train)
        self._history = hist
        self._table = hist.groupby(["station", "dow", "hour"])["y"].mean()
        self._station_mean = hist.groupby("station")["y"].mean()
        return self

    def predict(self, test: Design) -> np.ndarray:
        """Predict each row of ``test`` from strictly earlier hours.

        Slots never seen before fall back to the station's training mean, and
        stations never seen to 0.

        Parameters
        ----------
        test : Design

        Returns
        -------
        numpy.ndarray
            Predicted departures, shape ``(len(test),)``.
        """
        if self._history is None or self._table is None or self._station_mean is None:
            raise RuntimeError("call fit() first")
        new = self._frame(test)
        fallback = new["station"].map(self._station_mean).fillna(0.0).to_numpy()
        if not self.expanding:
            idx = pd.MultiIndex.from_frame(new[["station", "dow", "hour"]])
            pred = self._table.reindex(idx).to_numpy()
            return np.where(np.isnan(pred), fallback, pred)

        both = pd.concat([self._history.assign(_test=False), new.assign(_test=True)])
        both["_row"] = np.r_[np.full(len(self._history), -1), np.arange(len(new))]
        both = both.sort_values("time", kind="stable")
        g = both.groupby(["station", "dow", "hour"])["y"]
        prior_sum = g.cumsum() - both["y"]
        prior_n = g.cumcount()
        mean = (prior_sum / prior_n.where(prior_n > 0)).to_numpy()
        is_test = both["_test"].to_numpy()
        out = np.empty(len(new))
        out[both["_row"].to_numpy()[is_test]] = mean[is_test]
        return np.where(np.isnan(out), fallback, out)
