"""Agreed evaluation protocol: rolling-origin backtest and metrics shared by every member.

A forecaster is any function ``forecast_fn(y_train, index) -> (frame, converged)`` where ``frame`` is indexed by the
forecast dates and has columns ``f`` (point forecast), ``lo80``, ``hi80``, ``lo95`` and ``hi95`` on the original count scale.
"""
import time
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from .data import HORIZON

Forecaster = Callable[[pd.Series, pd.DatetimeIndex], tuple[pd.DataFrame, bool]]
REQUIRED_COLUMNS = ("f", "lo80", "hi80", "lo95", "hi95")
MASE_WINDOW = 730  # days of training data used to scale MASE (keeps the COVID period out of the scale by 2023)


def mase_scale(y_train: pd.Series, window: int = MASE_WINDOW) -> float:
    """In-sample MAE of the weekly seasonal-naive one-step forecast over the last ``window`` training days."""
    return float((y_train - y_train.shift(7)).iloc[-window:].abs().mean())


def winkler(y, lo, hi, alpha: float):
    """Interval (Winkler) score: width plus a 2/alpha penalty for every unit the actual falls outside."""
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def summarise(df: pd.DataFrame) -> pd.Series:
    """All agreed metrics for a long forecast frame with columns y, f, scale, lo80, hi80, lo95, hi95."""
    e = df["y"] - df["f"]
    return pd.Series({
        "MAE": e.abs().mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "sMAPE_%": (200 * e.abs() / (df["y"].abs() + df["f"].abs())).mean(),
        "MASE": (e.abs() / df["scale"]).mean(),
        "Bias (mean error)": e.mean(),
        "Coverage_80_%": 100 * ((df["y"] >= df["lo80"]) & (df["y"] <= df["hi80"])).mean(),
        "Coverage_95_%": 100 * ((df["y"] >= df["lo95"]) & (df["y"] <= df["hi95"])).mean(),
        "Winkler_95": winkler(df["y"], df["lo95"], df["hi95"], 0.05).mean(),
    })


def normal_intervals(f: np.ndarray, sd: np.ndarray, floor: float = 0.0) -> dict[str, np.ndarray]:
    """80% and 95% normal intervals around point forecasts ``f`` with standard deviations ``sd``."""
    out = {}
    for level, tag in ((0.80, "80"), (0.95, "95")):
        z = stats.norm.ppf(0.5 + level / 2)
        out[f"lo{tag}"], out[f"hi{tag}"] = np.maximum(f - z * sd, floor), f + z * sd
    return out


def _run_one(forecast_fn: Forecaster, y: pd.Series, origin: pd.Timestamp, horizon: int):
    y_train = y[: origin - pd.Timedelta(days=1)]
    idx = pd.date_range(origin, periods=horizon, freq="D")
    t0 = time.perf_counter()
    fc, converged = forecast_fn(y_train, idx)
    secs = time.perf_counter() - t0
    missing = [c for c in REQUIRED_COLUMNS if c not in fc.columns]
    if missing or len(fc) != horizon:
        raise ValueError(f"forecaster returned {len(fc)} rows / missing columns {missing}")
    fc = fc.loc[:, list(REQUIRED_COLUMNS)].copy()
    fc.index = idx
    fc["origin"], fc["h"] = origin, np.arange(1, horizon + 1)
    return fc, {"origin": origin, "fit_s": secs, "converged": bool(converged)}


def backtest(forecast_fn: Forecaster, y: pd.Series, origins: list[pd.Timestamp], model: str, *,
             role: str = "test", horizon: int = HORIZON, n_jobs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window rolling-origin backtest.

    At each origin the forecaster sees only data up to the day before the origin, and forecasts ``horizon`` days.
    Returns (long forecast frame, per-origin timing/convergence frame).
    """
    jobs = Parallel(n_jobs=n_jobs)(delayed(_run_one)(forecast_fn, y, o, horizon) for o in origins)
    out = pd.concat([fc for fc, _ in jobs]).rename_axis("date").reset_index()
    out["y"] = y.reindex(out["date"]).to_numpy()
    out["scale"] = out["origin"].map({o: mase_scale(y[: o - pd.Timedelta(days=1)]) for o in origins})
    out["model"], out["role"] = model, role
    if out["y"].isna().any():
        raise ValueError("forecast dates fall outside the observed series")
    timing = pd.DataFrame([t for _, t in jobs]).assign(model=model, role=role)
    return out, timing


def horizon_band(h: pd.Series) -> pd.Series:
    """Agreed horizon bands for reporting."""
    return pd.cut(h, [0, 7, 14, 28], labels=["1-7 days", "8-14 days", "15-28 days"])


def metrics_by(fc: pd.DataFrame, by) -> pd.DataFrame:
    return fc.groupby(by, observed=True).apply(summarise, include_groups=False)


def mae_per_origin(fc: pd.DataFrame) -> pd.DataFrame:
    return fc.assign(ae=(fc.y - fc.f).abs()).groupby(["origin", "model"])["ae"].mean().unstack()


def weekly_totals(fc: pd.DataFrame) -> pd.DataFrame:
    """Sum the daily forecasts into four weekly totals per origin and score them (MAE and MAPE)."""
    wk = fc.assign(week=(fc.h - 1) // 7 + 1).groupby(["model", "origin", "week"])[["y", "f"]].sum().reset_index()
    wk["ae"] = (wk.y - wk.f).abs()
    wk["ape"] = 100 * wk["ae"] / wk.y
    return wk.groupby(["week", "model"]).agg(MAE=("ae", "mean"), MAPE_pct=("ape", "mean")).unstack("model")


def paired_wilcoxon(per_origin: pd.DataFrame, model: str, baseline: str):
    """One-sided paired Wilcoxon signed-rank test that ``model`` has lower per-origin MAE than ``baseline``."""
    return stats.wilcoxon(per_origin[model], per_origin[baseline], alternative="less")
