"""Composite / multi-indicator signals (ids 43-50).

Composite signals combine several indicators so that independent forms of
evidence -- trend, momentum, volatility and volume -- must agree before a
position is taken.  Requiring confluence reduces false signals at the cost of
some responsiveness.  All logic is causal and returns positions in
``{-1, 0, 1}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .registry import register


@register(43, "RSI+MACD Confluence", "composite", rsi=14, fast=12, slow=26, signal=9)
def rsi_macd_confluence(df: pd.DataFrame) -> pd.Series:
    """Go long only when RSI>50 *and* MACD>signal (both momentum gauges agree
    up); short when both agree down.  Rationale: pairing a bounded oscillator
    with an unbounded trend/momentum line filters out one-off false readings."""
    close = df["close"]
    r = ind.rsi(close, 14)
    macd_line, signal_line, _ = ind.macd(close, 12, 26, 9)
    pos = ind.zeros(df)
    pos[(r > 50.0) & (macd_line > signal_line)] = 1.0
    pos[(r < 50.0) & (macd_line < signal_line)] = -1.0
    return pos.where(signal_line.notna() & r.notna(), 0.0).fillna(0.0)


@register(44, "Trend+Momentum Filter", "composite", ema=200, roc=20)
def trend_momentum_filter(df: pd.DataFrame) -> pd.Series:
    """Trade momentum only in the direction of the long-term trend: long when
    price>EMA200 and ROC>0, short when price<EMA200 and ROC<0.  Rationale: the
    trend filter blocks counter-trend momentum trades that fade quickly."""
    close = df["close"]
    trend = ind.ema(close, 200)
    mom = ind.roc(close, 20)
    pos = ind.zeros(df)
    pos[(close > trend) & (mom > 0)] = 1.0
    pos[(close < trend) & (mom < 0)] = -1.0
    return pos.where(trend.notna(), 0.0).fillna(0.0)


@register(45, "BB+RSI Reversion", "composite", bb=20, rsi=14)
def bb_rsi_reversion(df: pd.DataFrame) -> pd.Series:
    """Mean reversion requiring two confirmations: buy when price is below the
    lower Bollinger band *and* RSI is oversold; sell the mirror.  Flatten at the
    midline.  Rationale: demanding both a price and a momentum extreme avoids
    catching falling knives on band touches alone."""
    close = df["close"]
    lower, mid, upper = ind.bollinger(close, 20, 2.0)
    r = ind.rsi(close, 14)
    return ind.band_reversion(
        enter_long=(close < lower) & (r < 35.0),
        enter_short=(close > upper) & (r > 65.0),
        exit_long=close >= mid,
        exit_short=close <= mid,
    )


@register(46, "Triple Screen", "composite", ema=26, macd_fast=12, macd_slow=26, stoch=14)
def triple_screen(df: pd.DataFrame) -> pd.Series:
    """Elder's Triple Screen: the weekly-proxy tide (MACD histogram slope) sets
    the allowed direction, and an oscillator (stochastic) pullback times entry
    with the tide.  Rationale: trade only with the larger trend but enter on a
    counter-trend dip for a better price."""
    close = df["close"]
    macd_line, signal_line, hist = ind.macd(close, 12, 26, 9)
    tide_up = hist > 0
    tide_down = hist < 0
    k, d = ind.stochastic(df, 14, 3)
    pos = ind.zeros(df)
    # With an up tide, buy the oscillator dip; with a down tide, sell the rally.
    pos[tide_up & (k < 40.0)] = 1.0
    pos[tide_down & (k > 60.0)] = -1.0
    return pos.where(hist.notna() & k.notna(), 0.0).fillna(0.0)


@register(47, "ADX-gated MACD", "composite", adx=14, adx_min=20, fast=12, slow=26)
def adx_gated_macd(df: pd.DataFrame) -> pd.Series:
    """MACD crossover, but only when ADX confirms a trending market (ADX>20).
    Rationale: MACD whipsaws in ranges; gating it by trend strength keeps the
    signal active only when directional follow-through is likely."""
    close = df["close"]
    macd_line, signal_line, _ = ind.macd(close, 12, 26, 9)
    _, _, adx = ind.dmi(df, 14)
    trending = adx > 20.0
    pos = ind.zeros(df)
    pos[trending & (macd_line > signal_line)] = 1.0
    pos[trending & (macd_line < signal_line)] = -1.0
    return pos.where(adx.notna(), 0.0).fillna(0.0)


@register(48, "SuperTrend+RSI", "composite", atr=10, mult=3.0, rsi=14)
def supertrend_rsi(df: pd.DataFrame) -> pd.Series:
    """Take the SuperTrend regime only when RSI does not contradict it: long in
    an uptrend unless RSI is already overbought, short in a downtrend unless
    oversold.  Rationale: the trend gives direction while RSI avoids chasing an
    exhausted move."""
    _, direction = ind.supertrend(df, 10, 3.0)
    r = ind.rsi(df["close"], 14)
    pos = ind.zeros(df)
    pos[(direction > 0) & (r < 75.0)] = 1.0
    pos[(direction < 0) & (r > 25.0)] = -1.0
    return pos.where(r.notna(), 0.0).fillna(0.0)


@register(49, "Golden Cross + Volume", "composite", fast=50, slow=200, vol=20)
def golden_cross_volume(df: pd.DataFrame) -> pd.Series:
    """Golden/Death cross confirmed by volume: hold long after a 50/200 golden
    cross, short after a death cross, but only while volume runs above its
    average (participation).  Rationale: a moving-average cross backed by heavy
    volume is far more likely to mark a durable regime change."""
    close = df["close"]
    fast, slow = ind.sma(close, 50), ind.sma(close, 200)
    regime = ind.hold_position(
        ind.crossover(fast, slow), ind.crossunder(fast, slow)
    )
    vol_ok = df["volume"] > ind.sma(df["volume"], 20)
    pos = regime.where(vol_ok, 0.0)
    return pos.where(slow.notna(), 0.0).fillna(0.0)


@register(50, "Multi-Indicator Vote", "composite", n=5)
def multi_indicator_vote(df: pd.DataFrame) -> pd.Series:
    """Democratic ensemble: five independent indicators (EMA trend, RSI, MACD,
    CCI, CMF) each cast a +/-1 vote; take the net-majority side.  Rationale:
    averaging diverse, weakly-correlated signals cancels idiosyncratic noise and
    keeps only the consensus view."""
    close = df["close"]
    v_trend = ind.clip_position(ind.ema(close, 20) - ind.ema(close, 50))
    r = ind.rsi(close, 14)
    v_rsi = pd.Series(np.where(r > 50.0, 1.0, np.where(r < 50.0, -1.0, 0.0)), index=df.index)
    macd_line, signal_line, _ = ind.macd(close, 12, 26, 9)
    v_macd = ind.clip_position(macd_line - signal_line)
    v_cci = ind.clip_position(ind.cci(df, 20))
    v_cmf = ind.clip_position(ind.cmf(df, 20))
    votes = (
        v_trend.fillna(0.0)
        + v_rsi.fillna(0.0)
        + v_macd.fillna(0.0)
        + v_cci.fillna(0.0)
        + v_cmf.fillna(0.0)
    )
    # Require a clear majority (net >= 2 votes) to take a position.
    pos = ind.zeros(df)
    pos[votes >= 2.0] = 1.0
    pos[votes <= -2.0] = -1.0
    return pos.fillna(0.0)
