# Next-hour Bluebikes demand (AM215 final project)

Ansh Gadodia and Molonai Hola

Can we predict a Bluebikes station's departures in the next hour to within one
standard deviation of the actual count? We fit a Poisson log-linear model

$$
Y_{i,t+1} \sim \text{Poisson}(\lambda_{i,t+1}),\qquad
\log\lambda_{i,t+1} = \alpha_i + \beta_h + \gamma_k + \delta\,\log(1 + N_{i,t})
$$

(station level, hour of day, day of week, and departures in the current hour at
other stations within radius $r$). We compare it with a no-model baseline: the
average of every earlier hour in the same weekday and hour slot at that station.
Both are scored by MAE and by the share of predictions within one historical
standard deviation of the truth.

The same mean is also fit as NB2, with variance $\lambda + a\lambda^2$, at the
1000 m radius already chosen for the Poisson model and with the station's own
lag included. October 2026 is the holdout.

```bash
uv run python -m bluebikes_demand.negbin_run --out results_nb
```

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
git clone https://github.com/naihola49/am215_final.git
cd am215_final
uv sync            # creates .venv from the committed uv.lock
git config core.hooksPath .githooks   # optional: run ruff before every push
```

## Data

Download the monthly trip files `202510-bluebikes-tripdata` through
`202610-bluebikes-tripdata` (zip or csv) from <https://bluebikes.com/system-data>
into `data/raw/`. `data/` is git-ignored. The first run aggregates them to a
station-by-hour panel cached as Parquet in `data/processed/`.

## Quick start

```bash
uv run bluebikes-fit --raw data/raw --out results --seed 215
```

This chooses the neighbour radius $r$ on September 2026, refits on Oct 2025 to
Sep 2026, scores October 2026, and writes `results/results.json` (metrics with
day-block bootstrap 95% intervals), `results/coefficients_*.csv` and
`results/radius_selection.csv`. All randomness goes through
`numpy.random.default_rng(seed)`; the seed is logged and stored in the results.

From Python:

```python
from bluebikes_demand.features import build_design
from bluebikes_demand.model import PoissonDemandModel
from bluebikes_demand.baseline import HistoricalAverageBaseline
```

## Development

```bash
uv run pytest        # tests (verification against closed forms and statsmodels)
uv run ruff check .  # lint
uv run ty check      # types
uv run pdoc bluebikes_demand --docformat numpy --math -o docs/_build   # HTML docs
```

Every change to `main` goes through a pull request that the other member reviews
and merges after CI passes.

## Layout

```
src/bluebikes_demand/
  data.py      trip files -> station x hour count panel (Parquet cache)
  features.py  hour/weekday, neighbour counts N_{i,t}, own lag
  baseline.py  historical slot-average baseline B_i(k, h)
  model.py     Poisson GLM and NB2, Newton fit, model-based and day-clustered SEs
  negbin_run.py  NB2 on the October holdout, comparison figures
  metrics.py   MAE, one-sigma hit rate, paired day-block bootstrap
  cli.py       end-to-end run
tests/         pytest suite
eda/           exploratory analysis and assumption checks
```

## License

MIT, see `LICENSE`.
