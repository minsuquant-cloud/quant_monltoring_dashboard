"""Momentum / oscillator signals (ids 13-26).

Momentum signals read the *rate* and *strength* of price change.  Some are used
directionally (momentum continuation), others as overbought/oversold mean
reversion; each docstring states which.  All logic is causal and returns
positions in ``{-1, 0, 1}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .registry import register


@register(13, "RSI", "momentum", period=14, low=30, high=70)
def rsi(df: pd.DataFrame) -> pd.Series:
    """Mean-reversion RSI: long when oversold (<30), short when overbought
    (>70), holding until the midline (50) is recovered.  Rationale: extreme
    relative strength tends to snap back toward the mean."""
    r = ind.rsi(df["close"], 14)
    return ind.band_reversion(
        enter_long=r < 30,
        enter_short=r > 70,
        exit_long=r > 50,
        exit_short=r < 50,
    )


@register(14, "MACD", "momentum", fast=12, slow=26, signal=9)
def macd(df: pd.DataFrame) -> pd.Series:
    """MACD line vs signal line: long while MACD>signal, short while below.
    Rationale: the histogram sign tracks whether short-term momentum is
    accelerating above or below its own trend."""
    macd_line, signal_line, _ = ind.macd(df["close"], 12, 26, 9)
    pos = ind.zeros(df)
    pos[macd_line > signal_line] = 1.0
    pos[macd_line < signal_line] = -1.0
    return pos.where(signal_line.notna(), 0.0).fillna(0.0)


@register(15, "Stochastic", "momentum", k=14, d=3)
def stochastic(df: pd.DataFrame) -> pd.Series:
    """Stochastic %K/%D reversion: long from oversold (<20) on a bullish %K/%D
    cross, short from overbought (>80).  Rationale: when the close hugs the
    bottom of its range and turns up, a bounce is likely."""
    k, d = ind.stochastic(df, 14, 3)
    return ind.band_reversion(
        enter_long=(k < 20) & (k > d),
        enter_short=(k > 80) & (k < d),
        exit_long=k > 50,
        exit_short=k < 50,
    )


@register(16, "Stoch RSI", "momentum", period=14, k=3, d=3)
def stoch_rsi(df: pd.DataFrame) -> pd.Series:
    """Stochastic of the RSI -- a hyper-sensitive oscillator.  Long when it
    lifts off oversold (<0.2), short when it rolls over from overbought (>0.8).
    Rationale: normalising RSI within its own range surfaces turning points
    earlier than raw RSI."""
    r = ind.rsi(df["close"], 14)
    rmin = r.rolling(14, min_periods=14).min()
    rmax = r.rolling(14, min_periods=14).max()
    stochrsi = (r - rmin) / (rmax - rmin).replace(0.0, np.nan)
    k = stochrsi.rolling(3, min_periods=3).mean()
    pos = pd.Series(np.nan, index=df.index, dtype=float)
    pos[k < 0.2] = 1.0
    pos[k > 0.8] = -1.0
    return pos.ffill().fillna(0.0)


@register(17, "CCI", "momentum", period=20, thresh=100)
def cci(df: pd.DataFrame) -> pd.Series:
    """Commodity Channel Index breakout: long above +100, short below -100.
    Rationale: readings beyond +/-100 mark unusually strong directional thrust
    that often continues in the near term."""
    c = ind.cci(df, 20)
    pos = ind.zeros(df)
    pos[c > 100.0] = 1.0
    pos[c < -100.0] = -1.0
    return pos.fillna(0.0)


@register(18, "Williams %R", "momentum", period=14)
def williams_r(df: pd.DataFrame) -> pd.Series:
    """Williams %R reversion: long from oversold (<-80), short from overbought
    (>-20).  Rationale: like the stochastic, an inverted range position that
    fades extremes back toward the middle of the range."""
    wr = ind.williams_r(df, 14)
    return ind.band_reversion(
        enter_long=wr < -80.0,
        enter_short=wr > -20.0,
        exit_long=wr > -50.0,
        exit_short=wr < -50.0,
    )


@register(19, "ROC", "momentum", period=12)
def roc(df: pd.DataFrame) -> pd.Series:
    """Rate-of-Change momentum: long when ROC>0, short when ROC<0.  Rationale:
    positive multi-bar returns tend to persist over short horizons (momentum
    continuation)."""
    r = ind.roc(df["close"], 12)
    return ind.clip_position(r)


@register(20, "TSI", "momentum", long=25, short=13, signal=13)
def tsi(df: pd.DataFrame) -> pd.Series:
    """True Strength Index vs its signal line.  Long while TSI>signal, short
    while below.  Rationale: double smoothing of momentum yields a clean,
    low-noise trend/momentum read with fewer whipsaws."""
    pc = df["close"].diff()
    double = ind.ema(ind.ema(pc, 25), 13)
    double_abs = ind.ema(ind.ema(pc.abs(), 25), 13)
    tsi_val = 100.0 * double / double_abs.replace(0.0, np.nan)
    signal = ind.ema(tsi_val, 13)
    pos = ind.zeros(df)
    pos[tsi_val > signal] = 1.0
    pos[tsi_val < signal] = -1.0
    return pos.where(signal.notna(), 0.0).fillna(0.0)


@register(21, "Awesome Oscillator", "momentum", fast=5, slow=34)
def awesome_oscillator(df: pd.DataFrame) -> pd.Series:
    """Bill Williams' AO: SMA(5) minus SMA(34) of the median price.  Long when
    AO>0, short when AO<0.  Rationale: compares near-term to broader market
    momentum; a positive gap means bulls are gaining."""
    median = (df["high"] + df["low"]) / 2.0
    ao = ind.sma(median, 5) - ind.sma(median, 34)
    return ind.clip_position(ao)


@register(22, "Ultimate Oscillator", "momentum", s1=7, s2=14, s3=28)
def ultimate_oscillator(df: pd.DataFrame) -> pd.Series:
    """Larry Williams' Ultimate Oscillator across three timeframes.  Long above
    the 50 midline, short below.  Rationale: blending short/medium/long buying
    pressure avoids the false divergences of single-period oscillators."""
    close = df["close"]
    prev_close = close.shift(1)
    bp = close - pd.concat([df["low"], prev_close], axis=1).min(axis=1)
    tr = ind.true_range(df)

    def _avg(n: int) -> pd.Series:
        return bp.rolling(n, min_periods=n).sum() / tr.rolling(n, min_periods=n).sum().replace(0.0, np.nan)

    uo = 100.0 * (4 * _avg(7) + 2 * _avg(14) + _avg(28)) / 7.0
    pos = ind.zeros(df)
    pos[uo > 50.0] = 1.0
    pos[uo < 50.0] = -1.0
    return pos.where(uo.notna(), 0.0).fillna(0.0)


@register(23, "Momentum", "momentum", period=10)
def momentum(df: pd.DataFrame) -> pd.Series:
    """Raw price momentum over 10 bars: long if price is higher than 10 bars
    ago, short otherwise.  Rationale: the simplest expression of the momentum
    anomaly -- winners keep winning over short horizons."""
    m = ind.momentum(df["close"], 10)
    return ind.clip_position(m)


@register(24, "Coppock", "momentum", roc1=14, roc2=11, wma=10)
def coppock(df: pd.DataFrame) -> pd.Series:
    """Coppock Curve: WMA of two summed ROCs, long when positive.  Rationale: a
    long-horizon momentum gauge originally built to time major bottoms; a
    positive curve signals recovering long-term momentum."""
    c = df["close"]
    curve = ind.wma(ind.roc(c, 14) + ind.roc(c, 11), 10)
    return ind.clip_position(curve)


@register(25, "KST", "momentum", signal=9)
def kst(df: pd.DataFrame) -> pd.Series:
    """Pring's Know Sure Thing vs its signal line.  Long while KST>signal.
    Rationale: summing four differently-smoothed ROCs captures momentum across
    multiple cycles, so its cross is a robust regime signal."""
    c = df["close"]
    rcma1 = ind.sma(ind.roc(c, 10), 10)
    rcma2 = ind.sma(ind.roc(c, 15), 10)
    rcma3 = ind.sma(ind.roc(c, 20), 10)
    rcma4 = ind.sma(ind.roc(c, 30), 15)
    kst_val = rcma1 + 2 * rcma2 + 3 * rcma3 + 4 * rcma4
    signal = ind.sma(kst_val, 9)
    pos = ind.zeros(df)
    pos[kst_val > signal] = 1.0
    pos[kst_val < signal] = -1.0
    return pos.where(signal.notna(), 0.0).fillna(0.0)


@register(26, "Fisher Transform", "momentum", period=10)
def fisher_transform(df: pd.DataFrame) -> pd.Series:
    """Ehlers' Fisher Transform of the normalised median price vs its trigger
    (prior value).  Long while Fisher>trigger.  Rationale: the transform makes
    price turning points sharp and near-Gaussian, so crosses are crisp."""
    median = (df["high"] + df["low"]) / 2.0
    n = 10
    low = median.rolling(n, min_periods=n).min()
    high = median.rolling(n, min_periods=n).max()
    rng = (high - low).replace(0.0, np.nan)
    raw = 2.0 * ((median - low) / rng) - 1.0
    raw = raw.clip(-0.999, 0.999).fillna(0.0)
    # Ehlers applies a recursive smoothing to the normalised value.
    value = raw.ewm(alpha=0.33, adjust=False).mean().clip(-0.999, 0.999)
    fisher = 0.5 * np.log((1.0 + value) / (1.0 - value))
    fisher = fisher.ewm(alpha=0.5, adjust=False).mean()
    trigger = fisher.shift(1)
    pos = ind.zeros(df)
    pos[fisher > trigger] = 1.0
    pos[fisher < trigger] = -1.0
    # Only active once the normalising window has filled.
    return pos.where(rng.notna(), 0.0).fillna(0.0)
