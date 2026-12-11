# Who did what

The project has two halves, as the brief asks. The collaborative half (EDA, task definition and the evaluation strategy) lives in one shared
notebook that all four of us worked on and signed off. The individual half is four separate notebooks, one each, with four different model types.

## At a glance

| | Hassan | Sher | Maryam | Kethan |
|---|---|---|---|---|
| **Shared EDA sections led** | 5 Decomposition, transformation, outliers · 6 Stationarity and ACF/PACF · 7 Problem definition (draft) · 8 Evaluation strategy and shared code | 1 Loading and data quality · 3 Building the daily/weekly series | 2 Long-run trend, CRASH severity break, provisional-2026 lag | 3.1 Regional series · 4 Seasonality and holiday effects |
| **Individual notebook** | `01_hassan_dhr_arima.ipynb` | `02_sher_ets.ipynb` | `03_maryam_sarima.ipynb` | `04_kethan_gradient_boosting.ipynb` |
| **Baseline (one)** | Weekly seasonal naive | Naive (last value) | 4-week seasonal average | Yearly seasonal naive (lag 364) |
| **Model (one)** | Dynamic harmonic regression with ARIMA errors | ETS / Holt-Winters | SARIMA | Gradient boosting (scikit-learn) |
| **Model family** | Regression with ARIMA errors | Exponential smoothing | Box-Jenkins ARIMA | Machine learning |
| **Difficulty** | Most involved | Simple | Simple | Simple |
| **Output folder** | `output/hassan/` | `output/sher/` | `output/maryam/` | `output/kethan/` |
| **Report section** | Part B, section B1 | Part B, section B2 | Part B, section B3 | Part B, section B4 |

Hassan's model is the most complex of the four: about 60 parameters, a two-stage tuning process and explicit holiday and COVID terms. It is
also the best performer overall. The other three are intentionally lighter models with small, easy-to-explain tuning grids.

## Shared work (everyone)

These pieces belong to the whole group. Every member reviewed and agreed them.

| File / folder | What it is | Main author |
|---|---|---|
| `notebooks/Data loading + Model comparison.ipynb` | The single shared notebook: EDA, task definition, agreed validation and evaluation strategy | All (section leads above) |
| `src/traffic/` | The agreed evaluation code: data loaders, rolling-origin backtest, metrics, standard charts, method registry | Hassan |
| `tests/test_evaluation.py` | Unit tests for the evaluation code | Hassan |
| `notebooks/Data loading + Model comparison.ipynb` | Side-by-side comparison of all eight methods and the group discussion | All |
| `output/group/` | Figures and tables from the two group notebooks | All |
| `data/processed/`, `data/README.md` | Processed series and the data licence note | Sher |
| `README.md`, `requirements.txt`, `CONTRIBUTIONS.md` | Repository documentation | All |
| `report/` Part A and Part C | Group sections of the written report | All |

## Shared EDA notebook, section by section

| Section in `Data loading + Model comparison.ipynb` | Lead | Why this split |
|---|---|---|
| 1. Loading the raw data and 1.1 data-quality checks | Sher | Straightforward data handling: scanning the files, missing values, duplicates |
| 2. Long-run trend and structural changes, 2.1 provisional 2026 | Maryam | Descriptive plots and two clear findings (CRASH break, reporting lag) |
| 3. Building the daily and weekly series | Sher | Aggregation and saving the processed files |
| 3.1 Regional series | Kethan | One indexed chart and a short interpretation |
| 4. Seasonality and 4.1 holiday effects | Kethan | Weekday, month and hour profiles plus a holiday table |
| 5. Decomposition, transformation, 5.1 outliers | Hassan | MSTL, variance analysis and the robust outlier screen: the more technical part |
| 6. Stationarity and ACF/PACF | Hassan | ADF/KPSS and ACF/PACF interpretation |
| 7. Problem definition | All (drafted by Hassan) | Agreed together |
| 8. Agreed validation and evaluation strategy | All (implemented by Hassan) | Agreed together, then coded once in `src/traffic/` |
| 9. Summary of preprocessing | All | |

## Individual work

Each individual notebook follows the same layout: baseline, model, tuning on the 2023 validation origins, the 2024-2025 test, then interpretation
and a personal reflection.

**Hassan - dynamic harmonic regression with ARIMA errors** (`01_hassan_dhr_arima.ipynb`)
Log daily collisions regressed on weekday dummies, K yearly Fourier pairs, holiday dummies and COVID interventions, with ARIMA errors.
Tuning is in two stages: an AIC/BIC search over K and the ARIMA order, then a validation backtest between the shortlisted specifications.
The selected model is K = 20 with ARIMA(0,1,3)×(0,0,1)₇ errors.

**Sher - ETS / Holt-Winters** (`02_sher_ets.ipynb`)
Exponential smoothing with a weekly seasonal state. Four specifications (additive on the log scale or multiplicative on counts, with or without a damped
trend) are compared on the validation origins.

**Maryam - SARIMA** (`03_maryam_sarima.ipynb`)
Seasonal ARIMA with one weekly seasonal difference, as suggested by the shared stationarity analysis. An AIC grid picks a shortlist of three,
and the validation backtest picks the winner.

**Kethan - gradient boosting** (`04_kethan_gradient_boosting.ipynb`)
scikit-learn's histogram gradient boosting on calendar, holiday, COVID and lag-28+ features, so one model can forecast all 28 days directly.
An 8-point grid is tuned on the validation origins, and quantile-loss models provide the intervals.

## Commit plan for the GitHub repository

Each person commits their own files from their own GitHub account. A section of the shared notebook is committed together with the data,
figures and tables it creates. In order:

1. **Hassan:** the project setup (`README.md`, `requirements.txt`, `pytest.ini`, `.gitignore`, `src/traffic/`, `tests/`, `data/README.md`)
   and the opening of the shared notebook.
2. **Sher:** sections 1 and 3 of the shared notebook, with `data/processed/` and the figures and tables those sections create.
3. **Maryam:** section 2 of the shared notebook, with its figures and tables.
4. **Kethan:** sections 3.1 and 4 of the shared notebook, with their figures and tables.
5. **Hassan:** sections 5-9 of the shared notebook, with their figures, tables and `data/processed/backtest_origins.csv`.
6. **Each member:** their own individual notebook and `output/<name>/`.
7. **Hassan, after agreeing it together:** `Data loading + Model comparison.ipynb` and its figures and tables, the report and this file.
