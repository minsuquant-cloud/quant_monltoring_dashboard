"""Volatility-based signals (ids 27-34).

These signals use the *dispersion* of price -- bands, channels and regime
gauges -- either to fade stretched moves (mean reversion) or to trade breakouts
out of quiet ranges.  All logic is causal and returns positions in
``{-1, 0, 1}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .registry import register


@register(27, "Bollinger Bands", "volatility", period=20, k=2.0)
def bollinger_bands(df: pd.DataFrame) -> pd.Series:
    """Bollinger mean reversion: long when the close pierces the lower band,
    short when it pierces the upper band, flatten on a return to the midline.
    Rationale: +/-2 sigma excursions are statistically stretched and tend to
    revert toward the moving average."""
    close = df["close"]
    lower, mid, upper = ind.bollinger(close, 20, 2.0)
    return ind.band_reversion(
        enter_long=close < lower,
        enter_short=close > upper,
        exit_long=close >= mid,
        exit_short=close <= mid,
    )


@register(28, "Keltner Channels", "volatility", period=20, k=2.0)
def keltner_channels(df: pd.DataFrame) -> pd.Series:
    """Keltner breakout: long on a close above the upper ATR channel, short
    below the lower, held until the opposite break.  Rationale: closing outside
    an ATR envelope signals a volatility expansion in that direction."""
    close = df["close"]
    lower, _, upper = ind.keltner(df, 20, 2.0, 10)
    return ind.hold_position(close > upper, close < lower)


@register(29, "TTM Squeeze", "volatility", period=20, bb_k=2.0, kc_k=1.5)
def ttm_squeeze(df: pd.DataFrame) -> pd.Series:
    """TTM Squeeze momentum: while the Bollinger Bands sit inside the Keltner
    Channels (a 'squeeze') stay flat; when the squeeze releases, trade the sign
    of a linear-regression momentum of price vs its recent mean.  Rationale:
    low-volatility coils precede directional expansion; the momentum sign picks
    the side."""
    close = df["close"]
    bl, _, bu = ind.bollinger(close, 20, 2.0)
    kl, _, ku = ind.keltner(df, 20, 1.5, 20)
    squeeze_on = (bl > kl) & (bu < ku)
    # De-trended momentum a la TTM: close minus average of Donchian mid & SMA.
    highest = df["high"].rolling(20, min_periods=20).max()
    lowest = df["low"].rolling(20, min_periods=20).min()
    ref = ((highest + lowest) / 2.0 + ind.sma(close, 20)) / 2.0
    mom = ind.linreg_slope(close - ref, 20)
    pos = ind.zeros(df)
    # Take a directional position only once the squeeze has released.
    active = ~squeeze_on
    pos[active & (mom > 0)] = 1.0
    pos[active & (mom < 0)] = -1.0
    return pos.where(mom.notna(), 0.0).fillna(0.0)


@register(30, "Chandelier Exit", "volatility", period=22, mult=3.0)
def chandelier_exit(df: pd.DataFrame) -> pd.Series:
    """Chandelier Exit trend: a long stop hangs ATR-multiples below the highest
    high and a short stop above the lowest low; regime flips when the close
    crosses a stop.  Rationale: a volatility-scaled trailing stop keeps you in
    trends while defining a clean reversal point."""
    n, mult = 22, 3.0
    atr_n = ind.atr(df, n)
    highest = df["high"].rolling(n, min_periods=n).max()
    lowest = df["low"].rolling(n, min_periods=n).min()
    long_stop = highest - mult * atr_n
    short_stop = lowest + mult * atr_n
    close = df["close"]
    entry_long = close > short_stop.shift(1)
    entry_short = close < long_stop.shift(1)
    return ind.hold_position(entry_long, entry_short)


@register(31, "ATR Bands", "volatility", period=20, mult=2.0)
def atr_bands(df: pd.DataFrame) -> pd.Series:
    """SMA +/- ATR band breakout: long above the upper band, short below the
    lower, held to the opposite side.  Rationale: like Keltner but centred on a
    simple MA -- a straightforward volatility-normalised breakout filter."""
    close = df["close"]
    mid = ind.sma(close, 20)
    band = 2.0 * ind.atr(df, 20)
    upper, lower = mid + band, mid - band
    return ind.hold_position(close > upper, close < lower)


@register(32, "Bollinger %B", "volatility", period=20, k=2.0)
def bollinger_percent_b(df: pd.DataFrame) -> pd.Series:
    """%B mean reversion: %B<0 means price is below the lower band (buy), %B>1
    above the upper (sell); flatten as %B returns through 0.5.  Rationale: %B
    normalises where price sits within the bands, giving a clean reversion
    trigger independent of price level."""
    close = df["close"]
    lower, _, upper = ind.bollinger(close, 20, 2.0)
    width = (upper - lower).replace(0.0, np.nan)
    percent_b = (close - lower) / width
    return ind.band_reversion(
        enter_long=percent_b < 0.0,
        enter_short=percent_b > 1.0,
        exit_long=percent_b >= 0.5,
        exit_short=percent_b <= 0.5,
    )


@register(33, "StdDev Channel", "volatility", period=20, k=2.0)
def stddev_channel(df: pd.DataFrame) -> pd.Series:
    """Standard-deviation channel breakout around a rising/falling regression
    line: long when price breaks above the upper channel while the line slopes
    up, short in the mirror case.  Rationale: combines trend (regression slope)
    with a volatility-scaled breakout for higher-conviction entries."""
    close = df["close"]
    n = 20
    mid = ind.sma(close, n)
    sd = ind.stdev(close, n)
    slope = ind.linreg_slope(close, n)
    upper, lower = mid + 2.0 * sd, mid - 2.0 * sd
    pos = ind.zeros(df)
    pos[(close > upper) & (slope > 0)] = 1.0
    pos[(close < lower) & (slope < 0)] = -1.0
    return pos.where(sd.notna(), 0.0).fillna(0.0)


@register(34, "HV Regime", "volatility", period=20, lookback=100)
def hv_regime(df: pd.DataFrame) -> pd.Series:
    """Historical-volatility regime filter: in calm regimes (HV below its own
    rolling median) follow the EMA trend; in turbulent regimes stand aside.
    Rationale: trend-following pays best when volatility is contained, so a vol
    gate improves the risk-adjusted trend signal."""
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    hv = log_ret.rolling(20, min_periods=20).std(ddof=0) * np.sqrt(252.0)
    hv_median = hv.rolling(100, min_periods=20).median()
    calm = hv < hv_median
    trend = ind.clip_position(ind.ema(close, 20) - ind.ema(close, 50))
    pos = trend.where(calm, 0.0)
    return pos.fillna(0.0)
