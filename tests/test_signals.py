"""시그널 레지스트리 계약 검증 — 50개, 포지션 ∈ {-1,0,1}, 무NaN, 무룩어헤드."""

import numpy as np
import pandas as pd

from quantdash.signals import get_registry


def test_exactly_50_signals():
    reg = get_registry()
    assert len(reg) == 50
    ids = sorted(a.id for a in reg.values())
    assert ids == list(range(1, 51))


def test_positions_valid_range(sample_df):
    reg = get_registry()
    for name, algo in reg.items():
        pos = algo.fn(sample_df)
        assert isinstance(pos, pd.Series), name
        assert pos.index.equals(sample_df.index), name
        assert not pos.isna().any(), f"{name} returned NaN"
        vals = set(np.unique(pos.to_numpy()))
        assert vals.issubset({-1.0, 0.0, 1.0}), f"{name} bad values {vals}"


def test_signals_causal_on_prefix(sample_df):
    """앞 200봉만으로 계산한 포지션이, 전체로 계산한 포지션의 앞 200봉과 일치해야 한다.

    (미래 데이터가 과거 포지션을 바꾸면 리페인팅 = 룩어헤드).
    """
    reg = get_registry()
    prefix = sample_df.iloc[:200]
    for name, algo in reg.items():
        full = algo.fn(sample_df).iloc[:200]
        part = algo.fn(prefix)
        # 부동소수 허용오차로 비교
        assert np.allclose(full.to_numpy(), part.to_numpy(), atol=1e-9), f"{name} repaints"


def test_short_input_no_crash():
    idx = pd.bdate_range("2020-01-01", periods=5)
    tiny = pd.DataFrame(
        {"open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0, "volume": 1e6}, index=idx
    )
    reg = get_registry()
    for name, algo in reg.items():
        pos = algo.fn(tiny)
        assert len(pos) == len(tiny), name
        assert not pos.isna().any(), name
