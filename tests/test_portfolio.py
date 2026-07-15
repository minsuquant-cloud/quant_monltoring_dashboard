"""적합도 점수 단조성 + 비용 반영 벤치마크 검증."""

import pandas as pd

from quantdash.backtest import CostModel, benchmark_returns, buy_and_hold
from quantdash.portfolio import fitness_score


def test_robust_fitness_monotonic_no_negative_median_inversion():
    """음수 중앙값 구간에서도 win_ratio가 높을수록 점수가 높아야 한다(순위 역전 금지)."""
    agg = pd.DataFrame(
        {
            "median_excess": [0.1, 0.1, -0.1, -0.1],
            "win_ratio":     [0.9, 0.5, 0.4, 0.1],
        },
        index=["A", "B", "C", "D"],
    )
    s = fitness_score(agg, mode="robust")
    assert s["A"] > s["B"] > s["C"] > s["D"]
    # 핵심: 둘 다 음수 중앙값이지만 win_ratio 높은 C가 D보다 높아야 함(구버전은 반대였음)
    assert s["C"] > s["D"]


def test_robust_fitness_rewards_both_dimensions():
    """중앙값·win_ratio 각각 단조 증가."""
    base = pd.DataFrame({"median_excess": [0.0, 0.0, 0.2], "win_ratio": [0.2, 0.6, 0.6]},
                        index=["lowwin", "highwin", "highboth"])
    s = fitness_score(base, mode="robust")
    assert s["highwin"] > s["lowwin"]      # win_ratio↑
    assert s["highboth"] > s["highwin"]    # median↑


def test_benchmark_returns_pays_costs_vs_costless():
    """엔진 B&H(benchmark_returns)는 비용을 물어 무비용 buy_and_hold보다 누적이 낮아야 한다."""
    idx = pd.bdate_range("2020-01-01", periods=30)
    px = pd.Series(range(100, 130), index=idx, dtype=float)  # 상승 추세
    df = pd.DataFrame({"open": px, "high": px * 1.01, "low": px * 0.99,
                       "close": px, "volume": 1e9}, index=idx)
    cost = CostModel(slippage=0.001, fee=0.001, tax=0.0025, max_fill_ratio=1.0)
    eng_cum = (1 + benchmark_returns(df, cost)).prod()
    free_cum = (1 + buy_and_hold(df)).prod()
    assert eng_cum < free_cum
