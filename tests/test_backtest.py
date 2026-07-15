"""룩어헤드 차단 — 치명적 항목이므로 코드레벨로 검증한다."""

import numpy as np
import pandas as pd

from quantdash.backtest import count_trades, run_backtest


def test_position_is_shifted(sample_df):
    """t봉 포지션은 t+1봉 수익률에만 곱해져야 한다(미래정보 누출 금지)."""
    pos = pd.Series(0.0, index=sample_df.index)
    # 마지막 봉에만 강한 신호를 준다. shift(1) 때문에 그 봉의 수익률에는 영향이 없어야 함.
    pos.iloc[-1] = 1.0
    r = run_backtest(sample_df, pos, fee=0, slippage=0)
    # 마지막 봉 순수익률은 0이어야 함(직전 포지션이 0이므로)
    assert abs(r.iloc[-1]) < 1e-12


def test_engine_shift_neutralizes_same_bar_signal(sample_df):
    """같은 봉 종가에서 관측한 수익률 부호를 신호로 써도, 엔진의 shift(1) 때문에
    그 봉의 수익을 포착할 수 없어야 한다(같은 봉 정보 체결 금지).

    비교: shift 없이 같은 봉에 곱하면 |ret| 합으로 폭발하지만, 엔진은 그러면 안 된다.
    """
    ret = sample_df["close"].pct_change()
    signal = np.sign(ret).fillna(0)  # "오늘 오르면 롱" (오늘 종가에 관측)
    r_engine = run_backtest(sample_df, signal, fee=0, slippage=0)  # 엔진이 shift(1)
    cheat = (signal * ret).dropna()  # 같은 봉 체결(룩어헤드) = |ret|
    # 엔진 결과는 룩어헤드 버전보다 압도적으로 작아야 함
    assert (1 + r_engine).prod() < (1 + cheat).prod() / 100


def test_costs_reduce_returns(sample_df):
    pos = pd.Series(np.where(np.arange(len(sample_df)) % 5 < 2, 1.0, -1.0), index=sample_df.index)
    r_free = run_backtest(sample_df, pos, fee=0, slippage=0)
    r_cost = run_backtest(sample_df, pos, fee=0.001, slippage=0.001)
    assert (1 + r_cost).prod() < (1 + r_free).prod()


def test_count_trades_nonneg(sample_df):
    pos = pd.Series(np.sign(np.sin(np.arange(len(sample_df)) / 7)), index=sample_df.index)
    assert count_trades(pos) >= 0
