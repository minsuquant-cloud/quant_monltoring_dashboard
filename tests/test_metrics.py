"""성과지표 정확성 + 3년 rolling NaN 처리."""

import numpy as np
import pandas as pd

from quantdash import metrics


def test_cagr_known():
    # 연 10% 정확히: 252일 동안 (1.1)^(1/252)-1 일별
    daily = (1.1) ** (1 / 252) - 1
    r = pd.Series([daily] * 252)
    assert abs(metrics.cagr(r) - 0.10) < 1e-6


def test_max_drawdown_known():
    # +100% 후 -50% → MDD = -50%
    r = pd.Series([1.0, -0.5])
    assert abs(metrics.max_drawdown(r) - (-0.5)) < 1e-9


def test_sharpe_zero_vol():
    r = pd.Series([0.01] * 100)
    assert np.isnan(metrics.sharpe_ratio(r))


def test_rolling_returns_nan_when_short():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 100))
    out = metrics.rolling_metrics(r, window_years=3)
    # 100 < 756 → 전부 NaN, 예외 없이
    assert out["roll_sharpe"].isna().all()


def test_rolling_populated_when_long():
    r = pd.Series(np.random.default_rng(0).normal(0.0003, 0.01, 900))
    out = metrics.rolling_metrics(r, window_years=3)
    assert out["roll_sharpe"].notna().sum() > 0


def test_summary_has_required_keys():
    r = pd.Series(np.random.default_rng(1).normal(0.0003, 0.01, 400))
    s = metrics.summary(r)
    for k in ("총누적수익률", "CAGR", "연환산변동성", "MDD", "Sharpe"):
        assert k in s
