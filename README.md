# Forecasting Daily Road Collisions in Great Britain

A group forecasting project on the Department for Transport's STATS19 road safety data. We forecast the number of reported road collisions
in Great Britain each day, 1 to 28 days ahead, and compare four different kinds of forecasting model against simple baselines.

## How the work is split

The brief asks for some work to be done together and some individually, and the repository follows that split.

- **Together:** one shared notebook for the data exploration, task definition, validation and evaluation strategy, and the final group model comparison and discussion
  (`Data loading + Model comparison.ipynb`).
- **Individually:** each member builds, tunes and evaluates one baseline and one model, with a different model type for each person (notebooks `01`-`04`).

`CONTRIBUTIONS.md` sets out exactly who did what.

| Member | Baseline | Model | Notebook |
|---|---|---|---|
| Hassan | Weekly seasonal naive | Dynamic harmonic regression with ARIMA errors | `01_hassan_dhr_arima.ipynb` |
| Sher | Naive | ETS / Holt-Winters | `02_sher_ets.ipynb` |
| Maryam | 4-week seasonal average | SARIMA | `03_maryam_sarima.ipynb` |
| Kethan | Yearly seasonal naive | Gradient boosting | `04_kethan_gradient_boosting.ipynb` |

## Results on the test period (26 origins × 28 days, 2024-2025)

| Method | Member | MAE | RMSE | MASE | 80% / 95% coverage | Winkler (95%) |
|---|---|---|---|---|---|---|
| **DHR-ARIMA** | Hassan | **28.3** | **35.6** | **0.76** | 81% / 96% | **168.5** |
| Gradient boosting | Kethan | 28.4 | 35.6 | 0.76 | 69% / 87% | 191.9 |
| SARIMA | Maryam | 34.0 | 44.3 | 0.91 | 87% / 97% | 231.2 |
| ETS | Sher | 38.7 | 51.0 | 1.03 | 85% / 96% | 275.7 |

The four baselines and the full discussion are in Sections 10-11 of `Data loading + Model comparison.ipynb` and in the report.

## Repository layout

```
notebooks/
  Data loading + Model comparison.ipynb   shared: EDA, task definition, evaluation strategy, model comparison and discussion
  01_hassan_dhr_arima.ipynb                   Hassan
  02_sher_ets.ipynb                           Sher
  03_maryam_sarima.ipynb                      Maryam
  04_kethan_gradient_boosting.ipynb           Kethan
src/traffic/        the evaluation code we agreed on (data loaders, rolling-origin backtest, metrics, charts)
tests/              unit tests for src/traffic
data/
  raw/              DfT documentation (raw CSVs are not in git; see data/README.md)
  processed/        daily and weekly series, COVID dates, backtest origins
output/
  group/            figures and tables from the shared group notebook
  hassan/ sher/ maryam/ kethan/   each member's figures, tables and saved test forecasts
report/             the written report (Word)
CONTRIBUTIONS.md    who did what
```

## Running it

```bash
uv venv .venv --python 3.13
uv pip install --python .venv -r requirements.txt
.venv/bin/python -m pytest          # checks the shared evaluation code
.venv/bin/jupyter lab               # run `Data loading + Model comparison.ipynb` (Sections 1-9), then 01-04 in any order, then Sections 10-11
```

Sections 1-9 of `Data loading + Model comparison.ipynb` need the raw collision CSVs in `data/raw/` (see `data/README.md`). Everything else (notebooks `01`-`04` and Section 10 onwards of `Data loading + Model comparison.ipynb`) runs from `data/processed/` and `output/`, so a fresh clone
can run them straight away. Hassan's notebook takes about 15 minutes because of its tuning, and the others take a minute or two.
The notebooks run fits in parallel with 12 processes. Change `N_JOBS` if your machine has fewer cores.

## Data licence

Contains public sector information licensed under the Open Government Licence v3.0. Source: Department for Transport.
