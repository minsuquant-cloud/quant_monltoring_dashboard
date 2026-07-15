"""주식 수 기반 체결 엔진 — 거래비용·부분체결·자금관리 검증."""

import numpy as np
import pandas as pd

from quantdash.backtest import CostModel, simulate_position


def _flat_df(n=10, price=100.0, volume=1e9):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {"open": price, "high": price * 1.01, "low": price * 0.99,
         "close": price, "volume": float(volume)},
        index=idx,
    )


def test_round_trip_loses_to_costs_on_flat_price():
    """가격이 일정해도 매수총비용>매도순수취 이므로 왕복 시 현금이 줄어야 한다."""
    df = _flat_df(6)
    pos = pd.Series([1, 1, 0, 0, 0, 0], index=df.index, dtype=float)
    cost = CostModel(slippage=0.001, fee=0.001, tax=0.0025,
                     max_fill_ratio=1.0, initial_capital=100_000)
    res = simulate_position(df, pos, cost)
    assert res.trades == 1
    assert res.shares.iloc[-1] == 0.0          # 전량 청산
    assert res.cash.iloc[-1] < cost.initial_capital  # 비용 손실


def test_sell_tax_only_reduces_proceeds():
    """거래세는 매도 시에만 차감 → tax>0이 tax=0보다 최종 현금이 적어야 한다."""
    df = _flat_df(6)
    pos = pd.Series([1, 1, 0, 0, 0, 0], index=df.index, dtype=float)
    base = dict(slippage=0.001, fee=0.001, max_fill_ratio=1.0, initial_capital=100_000)
    with_tax = simulate_position(df, pos, CostModel(tax=0.0025, **base))
    no_tax = simulate_position(df, pos, CostModel(tax=0.0, **base))
    assert with_tax.cash.iloc[-1] < no_tax.cash.iloc[-1]


def test_partial_fill_carryover():
    """저거래량 → 한 봉 10% 상한에 걸려 여러 봉에 걸쳐 체결되고 이월이 기록된다."""
    df = _flat_df(10, volume=1000)              # cap = floor(0.1*1000) = 100주/봉
    pos = pd.Series(1.0, index=df.index)        # 계속 롱
    cost = CostModel(slippage=0.001, fee=0.001, tax=0.0,
                     max_fill_ratio=0.10, initial_capital=10_000_000)
    res = simulate_position(df, pos, cost)
    assert res.unfilled_events > 0              # 이월 발생
    # 매 체결봉 100주씩 → 단조 증가, 목표 대량은 미달
    filled = res.shares.to_numpy()
    assert filled[-1] > filled[1]               # 누적 매수
    assert np.all(np.diff(filled) >= 0)         # 감소 없음(롱 유지)


def test_no_short_selling():
    """현금계좌 가정 — 숏 신호(-1)는 플랫으로 처리, 보유주식이 음수가 되면 안 된다."""
    df = _flat_df(10)
    pos = pd.Series(-1.0, index=df.index)
    res = simulate_position(df, pos, CostModel())
    assert (res.shares >= 0).all()
    assert res.shares.iloc[-1] == 0.0
    assert res.trades == 0


def test_exit_cancels_remaining_buy():
    """청산 신호 시 잔여 매수 취소 → 목표 대량을 다 못 채우고 매도로 전환."""
    df = _flat_df(12, volume=1000)              # cap 100주/봉, 목표는 수만 주
    pos = pd.Series([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], index=df.index, dtype=float)
    cost = CostModel(slippage=0.001, fee=0.001, tax=0.0025,
                     max_fill_ratio=0.10, initial_capital=10_000_000)
    res = simulate_position(df, pos, cost)
    # 매수는 3봉만 진행되어 최대 ~300주 → 목표(수만) 대비 극소, 취소 확인
    assert res.shares.max() < 1000
    assert res.shares.iloc[-1] == 0.0           # 결국 전량 매도
    assert res.trades == 1


def test_relong_during_sell_cancels_sell_no_full_dump():
    """매도 진행 중 재-롱 신호 → 매도 취소·보유 유지 후 톱업. 전량 덤프-재매수 금지."""
    df = _flat_df(12, volume=1000)              # cap 100주/봉 → 매도가 여러 봉에 걸침
    #        롱(0~2) → 청산(3) → 재롱(4~)  ⇒ 매도 1봉만 진행되고 다시 매수 재개
    pos = pd.Series([1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], index=df.index, dtype=float)
    cost = CostModel(slippage=0.001, fee=0.001, tax=0.0025,
                     max_fill_ratio=0.10, initial_capital=10_000_000)
    res = simulate_position(df, pos, cost)
    s = res.shares.astype(int).tolist()
    # 청산 신호는 bar4에 반영(1봉 300→200), 재롱은 bar5부터 → 0까지 덤프되면 안 됨
    assert min(s[4:]) >= 200                     # 전량 청산(0) 발생 안 함
    assert s[-1] > s[4]                           # 이후 다시 누적(톱업)


def test_equity_is_cash_plus_holdings():
    """자금관리: equity = cash + shares×close 회계 항등식."""
    df = _flat_df(8, volume=1e9)
    df = df.assign(close=np.linspace(100, 110, len(df)))
    pos = pd.Series(1.0, index=df.index)
    res = simulate_position(df, pos, CostModel(max_fill_ratio=1.0))
    recon = res.cash + res.shares * df["close"]
    assert np.allclose(res.equity.to_numpy(), recon.to_numpy())
