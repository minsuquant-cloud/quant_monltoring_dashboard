"""Reusable technical-analysis indicator primitives.

This module provides pure ``pandas``/``numpy`` implementations of the building
blocks used by the signal library (no ``talib`` or other external
dependencies).  Everything here is written to be *causal*: a value at bar ``t``
only depends on information available up to and including bar ``t``.  No
``center=True`` rolling windows and no forward shifts are used.

Smoothing conventions
---------------------
Several classic indicators are defined with a specific smoothing:

* ``ema``  -> exponential moving average (``adjust=False``), used by MACD, TEMA...
* ``sma``  -> simple moving average.
* ``wma``  -> linearly weighted moving average (used by the Hull MA).
* ``rma``  -> Wilder's smoothing (a.k.a. RMA / SMMA), ``alpha = 1/n``.  This is
  the *correct* smoothing for RSI, ATR, ADX/DMI and MFI -- using a plain SMA
  there would give subtly wrong, non-canonical values.

All functions tolerate short input: when the requested window is longer than
the series, pandas simply returns leading ``NaN`` values which the signal
layer converts into a flat (zero) position.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Moving averages / smoothing
# ---------------------------------------------------------------------------
def sma(s: pd.Series, n: int) -> pd.Series:
    """Simple moving average over ``n`` bars."""
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    """Exponential moving average (recursive form, ``adjust=False``).

    Reacts faster than an SMA to recent prices, which is why it is the
    canonical smoother for MACD-style momentum indicators.
    """
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing / running moving average (``alpha = 1/n``).

    This is the smoothing J. Welles Wilder used for RSI, ATR and ADX.  It is an
    EMA with ``alpha = 1/n`` (equivalently ``span = 2n - 1``) and gives more
    inertia than a same-length EMA.
    """
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def wma(s: pd.Series, n: int) -> pd.Series:
    """Linearly weighted moving average (weights ``1..n``).

    Puts more weight on recent bars; the primitive behind the Hull MA.
    """
    weights = np.arange(1, n + 1, dtype=float)

    def _dot(x: np.ndarray) -> float:
        return float(np.dot(x, weights) / weights.sum())

    return s.rolling(n, min_periods=n).apply(_dot, raw=True)


def hma(s: pd.Series, n: int) -> pd.Series:
    """Hull moving average.

    ``HMA = WMA( 2*WMA(n/2) - WMA(n), sqrt(n) )``.  Designed by Alan Hull to be
    fast *and* smooth, greatly reducing lag versus a plain MA.
    """
    half = max(1, int(n // 2))
    sqrt_n = max(1, int(np.sqrt(n)))
    raw = 2.0 * wma(s, half) - wma(s, n)
    return wma(raw, sqrt_n)


def tema(s: pd.Series, n: int) -> pd.Series:
    """Triple exponential moving average (Mulloy).

    ``TEMA = 3*EMA1 - 3*EMA2 + EMA3``.  A lag-reduced trend line that hugs price
    more closely than a single EMA while remaining smooth.
    """
    e1 = ema(s, n)
    e2 = ema(e1, n)
    e3 = ema(e2, n)
    return 3.0 * e1 - 3.0 * e2 + e3


# ---------------------------------------------------------------------------
# Range / volatility primitives
# ---------------------------------------------------------------------------
def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range: max of high-low, |high-prev_close|, |low-prev_close|."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average True Range using Wilder's RMA smoothing."""
    return rma(true_range(df), n)


def stdev(s: pd.Series, n: int) -> pd.Series:
    """Rolling sample standard deviation."""
    return s.rolling(n, min_periods=n).std(ddof=0)


# ---------------------------------------------------------------------------
# Oscillators
# ---------------------------------------------------------------------------
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder).

    Ratio of average gains to average losses, smoothed with RMA.  Ranges 0-100;
    canonical overbought/oversold thresholds are 70/30.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = rma(gain, n)
    avg_loss = rma(loss, n)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 (pure up move) RSI is 100; handled via the NaN above.
    out = out.where(avg_loss != 0.0, 100.0)
    out = out.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return out


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line and histogram.

    ``MACD = EMA(fast) - EMA(slow)``; the signal is an EMA of the MACD line and
    the histogram is their difference.  A classic trend/momentum hybrid.
    """
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def stochastic(
    df: pd.DataFrame, k: int = 14, d: int = 3
) -> tuple[pd.Series, pd.Series]:
    """Stochastic oscillator ``%K`` (raw) and ``%D`` (SMA of %K).

    Locates the close within the recent high-low range; high readings mean the
    close is near the top of its range.
    """
    low_n = df["low"].rolling(k, min_periods=k).min()
    high_n = df["high"].rolling(k, min_periods=k).max()
    rng = (high_n - low_n).replace(0.0, np.nan)
    percent_k = 100.0 * (df["close"] - low_n) / rng
    percent_d = percent_k.rolling(d, min_periods=d).mean()
    return percent_k, percent_d


def cci(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Commodity Channel Index.

    Deviation of the typical price from its SMA, scaled by mean absolute
    deviation.  Measures how far price has strayed from its statistical mean.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    ma = tp.rolling(n, min_periods=n).mean()
    mad = tp.rolling(n, min_periods=n).apply(
        lambda x: np.mean(np.abs(x - x.mean())), raw=True
    )
    return (tp - ma) / (0.015 * mad.replace(0.0, np.nan))


def williams_r(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Williams %R: an inverted stochastic ranging from -100 to 0."""
    high_n = df["high"].rolling(n, min_periods=n).max()
    low_n = df["low"].rolling(n, min_periods=n).min()
    rng = (high_n - low_n).replace(0.0, np.nan)
    return -100.0 * (high_n - df["close"]) / rng


def roc(close: pd.Series, n: int = 12) -> pd.Series:
    """Rate of Change: percentage price change over ``n`` bars."""
    return 100.0 * (close / close.shift(n) - 1.0)


def momentum(close: pd.Series, n: int = 10) -> pd.Series:
    """Raw momentum: price now minus price ``n`` bars ago."""
    return close - close.shift(n)


def money_flow_index(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Money Flow Index -- a volume-weighted RSI.

    Uses raw (money) flow = typical price * volume, split into positive and
    negative buckets by the direction of the typical price.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    mf = tp * df["volume"]
    direction = tp.diff()
    pos_mf = mf.where(direction > 0, 0.0)
    neg_mf = mf.where(direction < 0, 0.0)
    pos_sum = pos_mf.rolling(n, min_periods=n).sum()
    neg_sum = neg_mf.rolling(n, min_periods=n).sum()
    mfr = pos_sum / neg_sum.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + mfr))
    out = out.where(neg_sum != 0.0, 100.0)
    return out


# ---------------------------------------------------------------------------
# Directional movement / trend strength
# ---------------------------------------------------------------------------
def dmi(
    df: pd.DataFrame, n: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Directional Movement Index: ``+DI``, ``-DI`` and ``ADX`` (Wilder).

    ``+DI``/``-DI`` measure up/down directional pressure; ADX (their smoothed,
    normalised spread) measures *trend strength* regardless of direction.
    """
    high, low = df["high"], df["low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )
    tr = true_range(df)
    atr_n = rma(tr, n)
    plus_di = 100.0 * rma(plus_dm, n) / atr_n.replace(0.0, np.nan)
    minus_di = 100.0 * rma(minus_dm, n) / atr_n.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (
        (plus_di + minus_di).replace(0.0, np.nan)
    )
    adx = rma(dx, n)
    return plus_di, minus_di, adx


def aroon(df: pd.DataFrame, n: int = 25) -> tuple[pd.Series, pd.Series]:
    """Aroon Up / Aroon Down.

    Measure how recently the highest high / lowest low occurred within the
    window.  Aroon Up near 100 means a very recent high (strong uptrend).
    """
    def _since_high(x: np.ndarray) -> float:
        return float(np.argmax(x[::-1]))

    def _since_low(x: np.ndarray) -> float:
        return float(np.argmin(x[::-1]))

    periods_since_high = df["high"].rolling(n + 1, min_periods=n + 1).apply(
        _since_high, raw=True
    )
    periods_since_low = df["low"].rolling(n + 1, min_periods=n + 1).apply(
        _since_low, raw=True
    )
    aroon_up = 100.0 * (n - periods_since_high) / n
    aroon_down = 100.0 * (n - periods_since_low) / n
    return aroon_up, aroon_down


def vortex(df: pd.DataFrame, n: int = 14) -> tuple[pd.Series, pd.Series]:
    """Vortex Indicator ``VI+`` and ``VI-``.

    Built from the distance between the current high/low and the prior low/high,
    normalised by true range.  Crossovers flag the start of a new trend.
    """
    high, low = df["high"], df["low"]
    vm_plus = (high - low.shift(1)).abs()
    vm_minus = (low - high.shift(1)).abs()
    tr = true_range(df)
    tr_sum = tr.rolling(n, min_periods=n).sum().replace(0.0, np.nan)
    vi_plus = vm_plus.rolling(n, min_periods=n).sum() / tr_sum
    vi_minus = vm_minus.rolling(n, min_periods=n).sum() / tr_sum
    return vi_plus, vi_minus


def linreg_slope(s: pd.Series, n: int = 20) -> pd.Series:
    """Rolling slope of a linear regression fit over ``n`` bars.

    A smooth, statistically grounded proxy for trend direction: positive slope
    == rising fitted line.
    """
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    x_dev = x - x_mean
    denom = float(np.dot(x_dev, x_dev))

    def _slope(y: np.ndarray) -> float:
        return float(np.dot(x_dev, y - y.mean()) / denom)

    return s.rolling(n, min_periods=n).apply(_slope, raw=True)


# ---------------------------------------------------------------------------
# Channels / bands
# ---------------------------------------------------------------------------
def bollinger(
    close: pd.Series, n: int = 20, k: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands: middle SMA plus/minus ``k`` standard deviations."""
    mid = sma(close, n)
    sd = stdev(close, n)
    upper = mid + k * sd
    lower = mid - k * sd
    return lower, mid, upper


def keltner(
    df: pd.DataFrame, n: int = 20, k: float = 2.0, atr_n: int = 10
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Keltner Channels: EMA of close plus/minus ``k`` * ATR."""
    mid = ema(df["close"], n)
    rng = atr(df, atr_n)
    upper = mid + k * rng
    lower = mid - k * rng
    return lower, mid, upper


def donchian(
    df: pd.DataFrame, n: int = 20
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Donchian Channel: rolling highest high / lowest low / midline.

    The window is shifted by one bar so a breakout is measured against the
    *prior* ``n`` bars (causal, no self-inclusion of the breakout bar).
    """
    upper = df["high"].rolling(n, min_periods=n).max().shift(1)
    lower = df["low"].rolling(n, min_periods=n).min().shift(1)
    mid = (upper + lower) / 2.0
    return lower, mid, upper


# ---------------------------------------------------------------------------
# Volume indicators
# ---------------------------------------------------------------------------
def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume: running total of volume signed by price change.

    A cumulative measure of buying/selling pressure (Granville).
    """
    direction = np.sign(df["close"].diff().fillna(0.0))
    return (direction * df["volume"]).cumsum()


def ad_line(df: pd.DataFrame) -> pd.Series:
    """Accumulation/Distribution line (Chaikin).

    Weights each bar's volume by the Money Flow Multiplier -- where the close
    sits within the bar's range -- and accumulates it.
    """
    high, low, close = df["high"], df["low"], df["close"]
    rng = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / rng
    mfm = mfm.fillna(0.0)
    mfv = mfm * df["volume"]
    return mfv.cumsum()


def money_flow_multiplier(df: pd.DataFrame) -> pd.Series:
    """Close Location Value in ``[-1, 1]`` -- where the close sits in the bar.

    ``+1`` = close at the high, ``-1`` = close at the low.  When the close lands
    exactly at the bar midpoint (CLV == 0) the intrabar location is neutral, so
    we fall back to the sign of the close-to-close change to preserve a usable
    flow direction on such (degenerate) bars.
    """
    high, low, close = df["high"], df["low"], df["close"]
    rng = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / rng
    mfm = mfm.fillna(0.0)
    fallback = np.sign(close.diff().fillna(0.0))
    return mfm.where(mfm != 0.0, fallback)


def cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Chaikin Money Flow: ``n``-bar sum of money-flow volume over volume."""
    high, low, close = df["high"], df["low"], df["close"]
    rng = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / rng
    mfm = mfm.fillna(0.0)
    mfv = mfm * df["volume"]
    vol_sum = df["volume"].rolling(n, min_periods=n).sum().replace(0.0, np.nan)
    return mfv.rolling(n, min_periods=n).sum() / vol_sum


def force_index(df: pd.DataFrame, n: int = 13) -> pd.Series:
    """Elder's Force Index: EMA of price change * volume."""
    raw = df["close"].diff() * df["volume"]
    return ema(raw, n)


def ease_of_movement(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Ease of Movement (Arms): how easily price moves per unit of volume."""
    high, low = df["high"], df["low"]
    distance = ((high + low) / 2.0) - ((high.shift(1) + low.shift(1)) / 2.0)
    box_ratio = (df["volume"] / 1e8) / (high - low).replace(0.0, np.nan)
    emv = distance / box_ratio.replace(0.0, np.nan)
    return emv.rolling(n, min_periods=n).mean()


def rolling_vwap(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Rolling volume-weighted average price over ``n`` bars.

    A moving fair-value benchmark: price above VWAP == buyers in control.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = (tp * df["volume"]).rolling(n, min_periods=n).sum()
    vol = df["volume"].rolling(n, min_periods=n).sum().replace(0.0, np.nan)
    return pv / vol


# ---------------------------------------------------------------------------
# Path-dependent indicators (recursive; single O(n) loop each)
# ---------------------------------------------------------------------------
def supertrend(
    df: pd.DataFrame, n: int = 10, mult: float = 3.0
) -> tuple[pd.Series, pd.Series]:
    """SuperTrend line and its direction (``+1`` uptrend, ``-1`` downtrend).

    An ATR-banded trailing stop that flips regime when price closes through the
    opposite band.  Returns ``(line, direction)``.
    """
    hl2 = (df["high"] + df["low"]) / 2.0
    rng = atr(df, n)
    upper_basic = hl2 + mult * rng
    lower_basic = hl2 - mult * rng
    close = df["close"].to_numpy()
    ub = upper_basic.to_numpy()
    lb = lower_basic.to_numpy()

    length = len(df)
    final_ub = np.full(length, np.nan)
    final_lb = np.full(length, np.nan)
    direction = np.ones(length)
    st = np.full(length, np.nan)

    for i in range(length):
        if i == 0 or np.isnan(ub[i]) or np.isnan(lb[i]):
            final_ub[i] = ub[i]
            final_lb[i] = lb[i]
            direction[i] = 1.0
            st[i] = np.nan
            continue
        # Tighten the bands (trailing-stop behaviour).
        if np.isnan(final_ub[i - 1]):
            final_ub[i] = ub[i]
        elif ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = ub[i]
        else:
            final_ub[i] = final_ub[i - 1]

        if np.isnan(final_lb[i - 1]):
            final_lb[i] = lb[i]
        elif lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = lb[i]
        else:
            final_lb[i] = final_lb[i - 1]

        prev_dir = direction[i - 1]
        if close[i] > final_ub[i]:
            direction[i] = 1.0
        elif close[i] < final_lb[i]:
            direction[i] = -1.0
        else:
            direction[i] = prev_dir
        st[i] = final_lb[i] if direction[i] > 0 else final_ub[i]

    return (
        pd.Series(st, index=df.index),
        pd.Series(direction, index=df.index),
    )


def parabolic_sar(
    df: pd.DataFrame, af_step: float = 0.02, af_max: float = 0.2
) -> pd.Series:
    """Parabolic SAR (Wilder) -- returns the SAR level per bar.

    A parabolic trailing stop that accelerates toward price the longer a trend
    persists; price crossing the SAR flags a potential reversal.
    """
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    length = len(df)
    sar = np.full(length, np.nan)
    if length == 0:
        return pd.Series(sar, index=df.index)

    # Initialise on the first bar.
    trend_up = True
    af = af_step
    ep = high[0]
    sar[0] = low[0]

    for i in range(1, length):
        prev_sar = sar[i - 1]
        cur = prev_sar + af * (ep - prev_sar)
        if trend_up:
            # SAR cannot exceed the last two lows.
            cur = min(cur, low[i - 1], low[i - 2] if i >= 2 else low[i - 1])
            if low[i] < cur:
                # Reversal to downtrend.
                trend_up = False
                cur = ep
                ep = low[i]
                af = af_step
            else:
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:
            cur = max(cur, high[i - 1], high[i - 2] if i >= 2 else high[i - 1])
            if high[i] > cur:
                trend_up = True
                cur = ep
                ep = high[i]
                af = af_step
            else:
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)
        sar[i] = cur

    return pd.Series(sar, index=df.index)


# ---------------------------------------------------------------------------
# Helpers shared by the signal layer
# ---------------------------------------------------------------------------
def zeros(df: pd.DataFrame) -> pd.Series:
    """Return an all-zero float position series aligned to ``df.index``."""
    return pd.Series(0.0, index=df.index)


def crossover(a: pd.Series, b: pd.Series) -> pd.Series:
    """Boolean series: ``True`` on bars where ``a`` crosses above ``b``."""
    return (a > b) & (a.shift(1) <= b.shift(1))


def crossunder(a: pd.Series, b: pd.Series) -> pd.Series:
    """Boolean series: ``True`` on bars where ``a`` crosses below ``b``."""
    return (a < b) & (a.shift(1) >= b.shift(1))


def hold_position(entry_long: pd.Series, entry_short: pd.Series) -> pd.Series:
    """Convert discrete long/short entry events into a held position series.

    Given boolean ``entry_long`` / ``entry_short`` event masks, produce a
    ``{-1, 0, 1}`` series that stays in the last signalled direction until the
    opposite event fires (state machine, forward-filled -- still causal).
    """
    state = pd.Series(np.nan, index=entry_long.index, dtype=float)
    state[entry_long.fillna(False)] = 1.0
    state[entry_short.fillna(False)] = -1.0
    return state.ffill().fillna(0.0)


def clip_position(s: pd.Series) -> pd.Series:
    """Coerce any numeric series to a clean ``{-1, 0, 1}`` float position."""
    return np.sign(s).fillna(0.0).astype(float)


def band_reversion(
    enter_long: pd.Series,
    enter_short: pd.Series,
    exit_long: pd.Series,
    exit_short: pd.Series,
) -> pd.Series:
    """Stateful mean-reversion position from boolean event masks.

    Enter long on ``enter_long`` (from oversold), enter short on
    ``enter_short`` (from overbought), and flatten to zero when the
    corresponding ``exit_*`` mask fires (typically a midline recovery).  The
    result stays in ``{-1, 0, 1}`` and is fully causal (a forward scan over
    already-observed masks).
    """
    el = enter_long.fillna(False).to_numpy()
    es = enter_short.fillna(False).to_numpy()
    xl = exit_long.fillna(False).to_numpy()
    xs = exit_short.fillna(False).to_numpy()
    n = len(el)
    out = np.zeros(n)
    state = 0.0
    for i in range(n):
        if state == 1.0 and xl[i]:
            state = 0.0
        elif state == -1.0 and xs[i]:
            state = 0.0
        if es[i]:
            state = -1.0
        elif el[i]:
            state = 1.0
        out[i] = state
    return pd.Series(out, index=enter_long.index)
