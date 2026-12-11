# Data

## Source and licence

Department for Transport, *Road Safety Data* (STATS19): reported personal-injury road collisions in Great Britain.
https://findtransportdata.dft.gov.uk/dataset/road-safety-data (also listed on data.gov.uk as "Road Safety Data")

The data is published under the **Open Government Licence v3.0**
(https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/), which allows us to copy and share it as long as we credit the source:

> Contains public sector information licensed under the Open Government Licence v3.0. Source: Department for Transport.

## What is in this repository

| Folder | Contents | In git? |
|---|---|---|
| `raw/` | The two DfT documentation files (data guide 2025, severity-adjustment guidance) | Yes |
| `raw/*.csv` | The raw collision, casualty and vehicle CSVs, 1979-2025 and provisional 2026 | **No**: each is 0.9-1.7 GB, which is over GitHub's 100 MB file limit |
| `processed/` | The daily and weekly national series, COVID periods and backtest origins, all built by the shared group notebook | Yes |

## Getting the raw files

Download these two files from the DfT page above and save them in `data/raw/` with their original names:

- `dft-road-casualty-statistics-collision-1979-latest-published-year.csv`
- `dft-road-casualty-statistics-collision-provisional-2026.csv`

You only need them to re-run Sections 1-9 of the shared notebook (`Data loading + Model comparison.ipynb`). The four individual notebooks and the
model comparison section (Section 10 onwards) only use `processed/` and `output/`, so they run straight from a fresh clone.
