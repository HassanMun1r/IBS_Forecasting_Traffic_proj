"""Unit tests for the group-agreed evaluation code (run with: .venv/bin/python -m pytest tests)."""
import numpy as np
import pandas as pd
import pytest

from traffic.evaluation import backtest, mase_scale, normal_intervals, summarise, winkler


def _frame(**cols):
    return pd.DataFrame(cols)


def test_winkler_inside_and_outside():
    assert winkler(np.array([100.0]), 80.0, 130.0, 0.05)[0] == pytest.approx(50.0)
    # 10 below the lower bound -> width 50 + (2/0.05) * 10
    assert winkler(np.array([70.0]), 80.0, 130.0, 0.05)[0] == pytest.approx(450.0)


def test_summarise_hand_computed():
    df = _frame(y=[100.0, 200.0], f=[110.0, 190.0], scale=[10.0, 10.0], lo80=[90.0, 201.0], hi80=[120.0, 210.0],
                lo95=[80.0, 150.0], hi95=[130.0, 250.0])
    s = summarise(df)
    assert s["MAE"] == pytest.approx(10.0)
    assert s["RMSE"] == pytest.approx(10.0)
    assert s["MASE"] == pytest.approx(1.0)
    assert s["Bias (mean error)"] == pytest.approx(0.0)
    assert s["Coverage_80_%"] == pytest.approx(50.0)
    assert s["Coverage_95_%"] == pytest.approx(100.0)


def test_mase_scale_uses_weekly_naive():
    y = pd.Series(np.tile([1.0, 2, 3, 4, 5, 6, 7], 3) + np.repeat([0.0, 1, 2], 7),
                  index=pd.date_range("2024-01-01", periods=21))
    assert mase_scale(y) == pytest.approx(1.0)


def test_normal_intervals_are_ordered_and_floored():
    iv = normal_intervals(np.array([5.0]), np.array([10.0]))
    assert iv["lo95"][0] == 0.0 and iv["lo95"][0] <= iv["lo80"][0] <= 5.0 <= iv["hi80"][0] <= iv["hi95"][0]


def _last_value(y_train, idx):
    f = np.full(len(idx), y_train.iloc[-1])
    return pd.DataFrame({"f": f, **normal_intervals(f, np.ones(len(idx)))}, index=idx), True


def test_backtest_has_no_lookahead_and_right_shape():
    y = pd.Series(np.arange(100.0), index=pd.date_range("2024-01-01", periods=100))
    origins = [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01")]
    fc, timing = backtest(_last_value, y, origins, "naive", horizon=7)
    assert len(fc) == 14 and set(fc["h"]) == set(range(1, 8))
    for o in origins:   # the forecast equals the last value strictly before the origin
        assert (fc.loc[fc.origin == o, "f"] == y[o - pd.Timedelta(days=1)]).all()
    assert (fc["y"] == y.reindex(fc["date"]).to_numpy()).all()
    assert timing["converged"].all()


def test_backtest_rejects_bad_forecaster():
    y = pd.Series(np.arange(50.0), index=pd.date_range("2024-01-01", periods=50))
    bad = lambda y_train, idx: (pd.DataFrame({"f": np.zeros(len(idx))}, index=idx), True)  # noqa: E731
    with pytest.raises(ValueError):
        backtest(bad, y, [pd.Timestamp("2024-02-01")], "bad", horizon=7)
