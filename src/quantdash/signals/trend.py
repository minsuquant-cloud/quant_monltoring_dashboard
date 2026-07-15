"""Trend-following signals (ids 1-12).

Trend signals bet that price moves persist: once a directional regime is
established they go with it and hold until the regime flips.  All logic is
causal and returns positions in ``{-1, 0, 1}``.
"""

from __future__ import annotations

import pandas as pd

from . import indicators as ind
from .registry import register


@register(1, "SuperTrend", "trend", atr_period=10, mult=3.0)
def supertrend(df: pd.DataFrame) -> pd.Series:
    """Follow the ATR-band trailing regime: long in an uptrend, short in a
    downtrend.  Rationale: an adaptive stop that respects volatility keeps you
    on the right side of persistent moves while filtering minor noise."""
    _, direction = ind.supertrend(df, n=10, mult=3.0)
    return direction.fillna(0.0)


@register(2, "EMA Ribbon", "trend", fast=8, mid=21, slow=55)
def ema_ribbon(df: pd.DataFrame) -> pd.Series:
    """Fan of three EMAs; long when fully stacked up (fast>mid>slow), short when
    fully stacked down.  Rationale: alignment across horizons confirms a trend
    shared by short- and long-term participants."""
    c = df["close"]
    f, m, s = ind.ema(c, 8), ind.ema(c, 21), ind.ema(c, 55)
    pos = ind.zeros(df)
    pos[(f > m) & (m > s)] = 1.0
    pos[(f < m) & (m < s)] = -1.0
    return pos.fillna(0.0)


@register(3, "Ichimoku", "trend", conversion=9, base=26, span_b=52)
def ichimoku(df: pd.DataFrame) -> pd.Series:
    """Ichimoku Kumo (cloud) trend: long when price is above both leading spans
    and the conversion line leads the base line; short in the mirror case.
    Rationale: the cloud is a dynamic support/resistance zone summarising
    multi-window equilibrium.  Spans are shifted forward (causal)."""
    high, low, close = df["high"], df["low"], df["close"]
    conv = (high.rolling(9, min_periods=9).max() + low.rolling(9, min_periods=9).min()) / 2.0
    base = (high.rolling(26, min_periods=26).max() + low.rolling(26, min_periods=26).min()) / 2.0
    span_a = ((conv + base) / 2.0).shift(26)
    span_b = ((high.rolling(52, min_periods=52).max() + low.rolling(52, min_periods=52).min()) / 2.0).shift(26)
    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)
    pos = ind.zeros(df)
    pos[(close > cloud_top) & (conv > base)] = 1.0
    pos[(close < cloud_bot) & (conv < base)] = -1.0
    return pos.fillna(0.0)


@register(4, "MA Crossover", "trend", fast=50, slow=200)
def ma_crossover(df: pd.DataFrame) -> pd.Series:
    """Classic dual-SMA crossover held as a state: long while fast>slow, short
    while fast<slow.  Rationale: the workhorse trend filter -- a rising fast
    average over a slow one marks improving average price."""
    c = df["close"]
    fast, slow = ind.sma(c, 50), ind.sma(c, 200)
    pos = ind.zeros(df)
    pos[fast > slow] = 1.0
    pos[fast < slow] = -1.0
    return pos.where(fast.notna() & slow.notna(), 0.0).fillna(0.0)


@register(5, "ADX DMI", "trend", period=14, adx_min=25)
def adx_dmi(df: pd.DataFrame) -> pd.Series:
    """Directional Movement with an ADX strength gate: trade the dominant DI
    only when ADX>25.  Rationale: +DI/-DI give direction, ADX confirms the
    trend is strong enough to be worth following."""
    plus_di, minus_di, adx = ind.dmi(df, 14)
    strong = adx > 25.0
    pos = ind.zeros(df)
    pos[strong & (plus_di > minus_di)] = 1.0
    pos[strong & (minus_di > plus_di)] = -1.0
    return pos.fillna(0.0)


@register(6, "Parabolic SAR", "trend", af_step=0.02, af_max=0.2)
def parabolic_sar(df: pd.DataFrame) -> pd.Series:
    """Long when the close is above the Parabolic SAR stop, short when below.
    Rationale: an accelerating trailing stop that stays with a trend but exits
    quickly once price pierces it."""
    sar = ind.parabolic_sar(df, 0.02, 0.2)
    return ind.clip_position(df["close"] - sar)


@register(7, "Donchian Channel", "trend", period=20)
def donchian_channel(df: pd.DataFrame) -> pd.Series:
    """Turtle-style breakout: go long on a new 20-bar high, short on a new
    20-bar low, and hold until the opposite breakout.  Rationale: breakouts of
    prior ranges tend to initiate sustained trends."""
    lower, _, upper = ind.donchian(df, 20)
    entry_long = df["close"] > upper
    entry_short = df["close"] < lower
    return ind.hold_position(entry_long, entry_short)


@register(8, "Aroon", "trend", period=25)
def aroon(df: pd.DataFrame) -> pd.Series:
    """Aroon Up/Down crossover: long when Aroon Up>Down (recent highs dominate),
    short otherwise, but only when one side is convincingly high.  Rationale:
    the recency of extremes reveals which side is in control."""
    up, down = ind.aroon(df, 25)
    pos = ind.zeros(df)
    pos[(up > down) & (up > 50.0)] = 1.0
    pos[(down > up) & (down > 50.0)] = -1.0
    return pos.fillna(0.0)


@register(9, "HMA Trend", "trend", period=20)
def hma_trend(df: pd.DataFrame) -> pd.Series:
    """Trade the slope of a Hull moving average: long while HMA is rising, short
    while falling.  Rationale: the HMA's low lag makes its slope a fast, clean
    read on trend direction."""
    h = ind.hma(df["close"], 20)
    return ind.clip_position(h.diff())


@register(10, "TEMA Trend", "trend", period=20)
def tema_trend(df: pd.DataFrame) -> pd.Series:
    """Long when price is above a rising TEMA, short when below a falling TEMA.
    Rationale: the triple-EMA removes lag so price/line separation is a timely
    trend signal rather than a delayed one."""
    t = ind.tema(df["close"], 20)
    slope = t.diff()
    pos = ind.zeros(df)
    pos[(df["close"] > t) & (slope > 0)] = 1.0
    pos[(df["close"] < t) & (slope < 0)] = -1.0
    return pos.fillna(0.0)


@register(11, "Vortex", "trend", period=14)
def vortex(df: pd.DataFrame) -> pd.Series:
    """Vortex Indicator crossover: long while VI+ > VI-, short while VI- > VI+.
    Rationale: the relative vortex movements capture the tug-of-war between up
    and down trends and flag regime changes on the cross."""
    vi_plus, vi_minus = ind.vortex(df, 14)
    pos = ind.zeros(df)
    pos[vi_plus > vi_minus] = 1.0
    pos[vi_minus > vi_plus] = -1.0
    return pos.where(vi_plus.notna(), 0.0).fillna(0.0)


@register(12, "LinReg Slope", "trend", period=20)
def linreg_slope(df: pd.DataFrame) -> pd.Series:
    """Sign of a rolling linear-regression slope of price.  Rationale: a least
    squares fit is a noise-robust estimate of the prevailing drift; its sign is
    the trend direction."""
    slope = ind.linreg_slope(df["close"], 20)
    return ind.clip_position(slope)
