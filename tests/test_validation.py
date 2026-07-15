"""통계 게이트 — 다중검정 보정의 방향성 검증."""

import numpy as np
import pandas as pd

from quantdash import validation


def test_deflated_sharpe_drops_with_trials():
    """같은 Sharpe라도 시행 횟수가 늘면 DSR은 낮아져야 한다."""
    dsr_1 = validation.deflated_sharpe(0.06, 0.04, n_trials=1, n_obs=756)
    dsr_5000 = validation.deflated_sharpe(0.06, 0.04, n_trials=5000, n_obs=756)
    assert dsr_1 > dsr_5000
    assert dsr_5000 < 0.5  # 5,000회면 신뢰도 붕괴


def test_expected_max_sharpe_increases_with_trials():
    sr0_100 = validation.expected_max_sharpe(0.04, 100)
    sr0_5000 = validation.expected_max_sharpe(0.04, 5000)
    assert sr0_5000 > sr0_100 > 0


def test_pbo_flags_noise_as_overfit():
    """엣지 없는 무작위 전략은 IS 최적이 OOS에서 유지되지 않으므로 PBO가 높아야 한다.

    (PBO는 '과최적화 확률' — 노이즈를 낮게(견고하다고) 판정하면 안 된다.)
    """
    rng = np.random.default_rng(0)
    mat = pd.DataFrame(rng.normal(0, 0.01, (500, 20)))
    pbo = validation.pbo_cscv(mat, n_splits=10)
    assert 0.0 <= pbo <= 1.0
    assert pbo > 0.3  # 노이즈를 견고하다고 오판(낮은 PBO)하지 않음


def test_trial_sharpe_std_is_daily_scale():
    """DSR용 sr_std는 '일간' Sharpe 표준편차(연환산 ÷ √252)여야 한다.

    누적 excess std를 잘못 쓰면 값이 ~100배 커져 SR₀가 폭발하고 DSR이 항상 0이 된다.
    """
    rng = np.random.default_rng(0)
    # 연환산 Sharpe가 대략 -1..2 범위로 흩어진 500개 시행
    is_res = pd.DataFrame({"sharpe": rng.normal(0.3, 0.6, 500)})
    sr_std = validation.trial_sharpe_std(is_res)
    # 일간 스케일이면 0.6/√252 ≈ 0.038 → 0.1 미만이어야 함
    assert 0.0 < sr_std < 0.1
    # 이 스케일에서는 SR0가 상식적(≈0.1)이고 DSR이 0~1로 판별력을 가진다
    sr0 = validation.expected_max_sharpe(sr_std, 5000)
    assert 0.05 < sr0 < 0.5
    dsr = validation.deflated_sharpe(0.08, sr_std, 5000, 756)
    assert 0.0 < dsr < 1.0


def test_trial_sharpe_std_handles_missing():
    assert np.isnan(validation.trial_sharpe_std(pd.DataFrame({"x": [1, 2]})))
    assert np.isnan(validation.trial_sharpe_std(pd.DataFrame({"sharpe": [1.0]})))


def test_random_benchmark_percentile_bounds():
    idx = pd.bdate_range("2015-01-01", periods=300)
    rng = np.random.default_rng(0)
    data = {}
    for i in range(20):
        c = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
        data[f"S{i}"] = pd.DataFrame(
            {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
             "volume": np.full(len(idx), 1e6)}, index=idx
        )
    bench = validation.random_benchmark(list(data), data, n_symbols=5, n_trials=100,
                                        oos_start="2015-01-01", oos_end="2016-01-01", seed=1)
    pct = validation.gate_random_percentile(bench["median"], bench)
    assert 0.0 <= pct <= 1.0
