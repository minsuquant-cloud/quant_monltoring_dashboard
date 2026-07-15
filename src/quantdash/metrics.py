"""[요청 6] 성과지표 — 누적수익·CAGR·변동성·MDD·Sharpe + 3년 rolling.

⚠️ 연환산: 일별 수익률 가정, 연 252거래일. Sharpe는 '관측단위당' 값에 √252를 곱한다.
⚠️ 3년 rolling(756거래일) 미만 구간은 정의상 NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
ROLL_WINDOW = 756  # 3년


def cumulative_return(r: pd.Series) -> float:
    r = r.dropna()
    if r.empty:
        return np.nan
    return float((1 + r).prod() - 1)


def cagr(r: pd.Series) -> float:
    r = r.dropna()
    years = len(r) / TRADING_DAYS
    if years <= 0:
        return np.nan
    growth = (1 + r).prod()
    if growth <= 0:
        return -1.0  # 자본 전멸
    return float(growth ** (1 / years) - 1)


def annual_volatility(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) < 2:
        return np.nan
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def max_drawdown(r: pd.Series) -> float:
    r = r.dropna()
    if r.empty:
        return np.nan
    cum = (1 + r).cumprod()
    return float((cum / cum.cummax() - 1).min())


def drawdown_series(r: pd.Series) -> pd.Series:
    cum = (1 + r.fillna(0)).cumprod()
    return cum / cum.cummax() - 1


def max_drawdown_duration(r: pd.Series) -> int:
    """최대 낙폭 회복까지의 최장 구간(거래일 수)."""
    r = r.dropna()
    if r.empty:
        return 0
    cum = (1 + r).cumprod()
    peak = cum.cummax()
    underwater = cum < peak
    longest = cur = 0
    for uw in underwater.to_numpy():
        cur = cur + 1 if uw else 0
        longest = max(longest, cur)
    return int(longest)


def sharpe_ratio(r: pd.Series, rf: float = 0.0) -> float:
    r = r.dropna()
    if len(r) < 2:
        return np.nan
    excess = r - rf / TRADING_DAYS
    sd = excess.std(ddof=1)
    if sd < 1e-12 or np.isnan(sd):  # 사실상 무변동 → 정의 불가
        return np.nan
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS))


def sortino_ratio(r: pd.Series, rf: float = 0.0) -> float:
    r = r.dropna()
    if len(r) < 2:
        return np.nan
    excess = r - rf / TRADING_DAYS
    downside = excess[excess < 0].std(ddof=1)
    if downside < 1e-12 or np.isnan(downside):
        return np.nan
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS))


def calmar_ratio(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    c = cagr(r)
    if mdd is None or np.isnan(mdd) or mdd == 0:
        return np.nan
    return float(c / abs(mdd))


def summary(r: pd.Series) -> dict:
    """요구 지표 전항목."""
    return {
        "총누적수익률": cumulative_return(r),
        "CAGR": cagr(r),
        "연환산변동성": annual_volatility(r),
        "MDD": max_drawdown(r),
        "MDD회복일수": max_drawdown_duration(r),
        "Sharpe": sharpe_ratio(r),
        "Sortino": sortino_ratio(r),
        "Calmar": calmar_ratio(r),
    }


def rolling_metrics(r: pd.Series, window_years: int = 3) -> pd.DataFrame:
    """3년 rolling 지표. 데이터 부족 시 전 구간 NaN을 반환(예외 대신)."""
    w = int(TRADING_DAYS * window_years)
    out = pd.DataFrame(index=r.index)
    if len(r) < w:
        for c in ("roll_cum", "roll_cagr", "roll_vol", "roll_sharpe", "roll_mdd"):
            out[c] = np.nan
        return out

    out["roll_cum"] = r.rolling(w).apply(lambda x: (1 + x).prod() - 1, raw=True)
    out["roll_cagr"] = (1 + out["roll_cum"]) ** (1 / window_years) - 1
    out["roll_vol"] = r.rolling(w).std(ddof=1) * np.sqrt(TRADING_DAYS)
    out["roll_sharpe"] = (
        r.rolling(w).mean() / r.rolling(w).std(ddof=1)
    ) * np.sqrt(TRADING_DAYS)

    def _mdd(x):
        c = (1 + pd.Series(x)).cumprod()
        return (c / c.cummax() - 1).min()

    out["roll_mdd"] = r.rolling(w).apply(_mdd, raw=True)
    return out
