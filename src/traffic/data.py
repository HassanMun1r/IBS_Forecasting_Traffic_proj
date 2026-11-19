"""Paths, processed-data loaders and calendar facts agreed in the shared EDA notebook."""
from pathlib import Path

import holidays
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUT = ROOT / "output"

RAW_COLLISIONS = RAW / "dft-road-casualty-statistics-collision-1979-latest-published-year.csv"
RAW_COLLISIONS_PROVISIONAL = RAW / "dft-road-casualty-statistics-collision-provisional-2026.csv"
DATA_GUIDE = RAW / "dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx"

HORIZON = 28                                   # agreed forecast horizon (days)
TRAIN_START = pd.Timestamp("2015-01-01")       # agreed start of every training window
ENGLAND_HOLIDAYS = holidays.country_holidays("GB", subdiv="ENG", years=range(2015, 2027))


def output_dirs(owner: str) -> dict[str, Path]:
    """Folders for one owner ("group", "hassan", "sher", "maryam" or "kethan"); created if missing."""
    base = OUTPUT / owner
    dirs = {"figures": base / "figures", "tables": base / "tables", "forecasts": base / "forecasts"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def load_daily() -> pd.Series:
    """National daily collision counts, 1 Jan 2015 - 31 Dec 2025 (float, daily frequency, no gaps)."""
    df = pd.read_csv(PROCESSED / "daily_collisions_2015_2025.csv", parse_dates=["date"], index_col="date")
    y = df["collisions"].asfreq("D").astype(float)
    if y.isna().any() or y.index[0] != TRAIN_START:
        raise ValueError("daily series is incomplete; re-run the shared EDA notebook")
    return y


def load_origins() -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """(validation origins in 2023, test origins in 2024-2025) as agreed by the group."""
    o = pd.read_csv(PROCESSED / "backtest_origins.csv", parse_dates=["origin"])
    return list(o.loc[o.role == "validation", "origin"]), list(o.loc[o.role == "test", "origin"])


def load_covid_periods() -> pd.DataFrame:
    """COVID-19 restriction periods (England dates) with columns period, start, end."""
    return pd.read_csv(PROCESSED / "covid_periods.csv", parse_dates=["start", "end"])


def load_provisional_daily() -> pd.Series:
    """Provisional 2026 daily counts. Incomplete after June 2026 (reporting lag), so only January is used as a check."""
    s = pd.read_csv(PROCESSED / "provisional_daily_2026.csv", parse_dates=["date"], index_col="date")["collisions"]
    return s.astype(float)
