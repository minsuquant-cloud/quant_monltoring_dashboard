"""Volume-based signals (ids 35-42).

Volume signals judge conviction: price moves backed by volume are treated as
more trustworthy.  They track accumulation/distribution and money flow to
confirm or fade price action.  All logic is causal and returns positions in
``{-1, 0, 1}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .registry import register


@register(35, "VWAP Cross", "volume", period=20)
def vwap_cross(df: pd.DataFrame) -> pd.Series:
    """Rolling-VWAP cross: long while price trades above the volume-weighted
    average price, short below.  Rationale: VWAP is the average participant's
    cost basis; trading above it means buyers are in profit and in control."""
    vwap = ind.rolling_vwap(df, 20)
    return ind.clip_position(df["close"] - vwap)


@register(36, "OBV Trend", "volume", period=20)
def obv_trend(df: pd.DataFrame) -> pd.Series:
    """On-Balance-Volume trend: long when OBV is above its own EMA, short below.
    Rationale: rising cumulative signed volume shows accumulation leading price;
    the EMA cross times the shift in flow."""
    obv = ind.obv(df)
    obv_ema = ind.ema(obv, 20)
    pos = ind.zeros(df)
    pos[obv > obv_ema] = 1.0
    pos[obv < obv_ema] = -1.0
    return pos.where(obv_ema.notna(), 0.0).fillna(0.0)


@register(37, "MFI", "volume", period=14, low=20, high=80)
def mfi(df: pd.DataFrame) -> pd.Series:
    """Money Flow Index reversion: long from oversold (<20), short from
    overbought (>80), flatten at the midline.  Rationale: a volume-weighted RSI
    -- extremes backed by money flow mark exhaustion more reliably than price
    alone."""
    m = ind.money_flow_index(df, 14)
    return ind.band_reversion(
        enter_long=m < 20.0,
        enter_short=m > 80.0,
        exit_long=m > 50.0,
        exit_short=m < 50.0,
    )


@register(38, "Chaikin Money Flow", "volume", period=20)
def chaikin_money_flow(df: pd.DataFrame) -> pd.Series:
    """Chaikin Money Flow sign: long when CMF>0 (buying pressure), short when
    CMF<0.  Rationale: CMF sums where closes finish within their bars weighted
    by volume, gauging net accumulation over the window."""
    n = 20
    mfv = ind.money_flow_multiplier(df) * df["volume"]
    vol_sum = df["volume"].rolling(n, min_periods=n).sum().replace(0.0, np.nan)
    c = mfv.rolling(n, min_periods=n).sum() / vol_sum
    pos = ind.zeros(df)
    pos[c > 0.0] = 1.0
    pos[c < 0.0] = -1.0
    return pos.where(c.notna(), 0.0).fillna(0.0)


@register(39, "Accum/Dist", "volume", period=20)
def accum_dist(df: pd.DataFrame) -> pd.Series:
    """Accumulation/Distribution line vs its EMA: long when the A/D line leads
    its average, short when it lags.  Rationale: a rising A/D line reveals
    accumulation (volume flowing in on up-closes) that tends to precede price."""
    ad = (ind.money_flow_multiplier(df) * df["volume"]).cumsum()
    ad_ema = ind.ema(ad, 20)
    pos = ind.zeros(df)
    pos[ad > ad_ema] = 1.0
    pos[ad < ad_ema] = -1.0
    return pos.where(ad_ema.notna(), 0.0).fillna(0.0)


@register(40, "Force Index", "volume", period=13)
def force_index(df: pd.DataFrame) -> pd.Series:
    """Elder Force Index sign: long when the EMA-smoothed force is positive,
    short when negative.  Rationale: combining the size of a price move with its
    volume measures the true power behind the move."""
    fi = ind.force_index(df, 13)
    return ind.clip_position(fi)


@register(41, "Ease of Movement", "volume", period=14)
def ease_of_movement(df: pd.DataFrame) -> pd.Series:
    """Ease of Movement sign: long when price rises on light volume (EMV>0),
    short when it falls easily.  Rationale: EoM rewards moves that need little
    volume to travel, flagging the path of least resistance."""
    emv = ind.ease_of_movement(df, 14)
    return ind.clip_position(emv)


@register(42, "Volume Oscillator", "volume", fast=5, slow=20)
def volume_oscillator(df: pd.DataFrame) -> pd.Series:
    """Volume Oscillator gated by price direction: when short-term volume
    exceeds long-term volume (expansion), trade in the direction of the day's
    price change.  Rationale: rising volume validates the prevailing move;
    thinning volume withholds a position."""
    vol = df["volume"]
    vo = ind.ema(vol, 5) - ind.ema(vol, 20)
    price_dir = np.sign(df["close"].diff())
    expanding = vo > 0
    pos = ind.zeros(df)
    pos[expanding & (price_dir > 0)] = 1.0
    pos[expanding & (price_dir < 0)] = -1.0
    return pos.where(vo.notna(), 0.0).fillna(0.0)
