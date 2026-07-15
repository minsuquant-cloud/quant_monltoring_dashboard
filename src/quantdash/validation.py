"""[요청 5] 통계 게이트 4종 — 다중검정 보정.

문제의 규모: 100종목 × 50알고리즘 = 5,000회 시행. 유의수준 5%면 순수 노이즈로도 250개가 "유의".
따라서 성과가 우연인지 정량 판정해야 한다.

| 게이트 | 판정 | 통과 기준 |
| G1 Deflated Sharpe | 시행 횟수 반영 후에도 유의한가 | DSR > 0.95 |
| G2 랜덤 벤치마크     | 무작위 선택보다 나은가 | 랜덤 분포 상위 5% |
| G3 PBO (CSCV)       | IS 최적이 OOS 중앙값 이하로 떨어질 확률 | PBO < 0.5 |
| G4 OOS 열화율        | IS 대비 OOS 성과 하락폭 | degradation > -50% |

참조: Bailey & López de Prado (2014, 2015), White (2000).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .backtest import buy_and_hold

EULER_MASCHERONI = 0.5772156649015329


# ─────────────────────────── G1: Deflated Sharpe ───────────────────────────
def expected_max_sharpe(sr_std: float, n_trials: int) -> float:
    """N회 시행 시 순수 노이즈에서 기대되는 최대 Sharpe (SR₀).

    Bailey & López de Prado. sr_std는 시행 간 Sharpe 표준편차(관측단위당).
    """
    if n_trials < 2 or sr_std <= 0:
        return 0.0
    g = EULER_MASCHERONI
    z1 = norm.ppf(1 - 1.0 / n_trials)
    z2 = norm.ppf(1 - 1.0 / (n_trials * np.e))
    return float(sr_std * ((1 - g) * z1 + g * z2))


def deflated_sharpe(
    sr: float,
    sr_std: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """시행 횟수를 반영해 할인한 Sharpe의 신뢰도(0~1).

    ⚠️ sr, sr_std는 '관측단위당'(일간) 값. 연환산 값을 넣으면 안 된다.
    """
    if n_obs < 2 or np.isnan(sr):
        return np.nan
    sr0 = expected_max_sharpe(sr_std, n_trials)
    den = np.sqrt(max(1e-12, 1 - skew * sr + ((kurt - 1) / 4) * sr**2))
    num = (sr - sr0) * np.sqrt(n_obs - 1)
    return float(norm.cdf(num / den))


def trial_sharpe_std(is_results: pd.DataFrame, trading_days: int = 252) -> float:
    """DSR용 '시행 간 Sharpe 분산' — 일간 Sharpe 표준편차.

    ⚠️ is_results['sharpe']는 **연환산** Sharpe이므로 √252로 나눠 일간 단위로 맞춘다.
       (deflated_sharpe의 sr·sr_std는 관측단위당=일간 단위여야 함).
       누적 초과수익(excess)의 표준편차를 쓰면 단위가 100배가량 커져 SR₀가 폭발,
       DSR이 항상 0으로 붕괴하므로 반드시 Sharpe 분산을 써야 한다.
    """
    if "sharpe" not in is_results:
        return float("nan")
    daily = is_results["sharpe"].dropna() / (trading_days**0.5)
    if len(daily) < 2:
        return float("nan")
    return float(daily.std(ddof=1))


# ─────────────────────────── G2: 랜덤 벤치마크 ───────────────────────────
def random_benchmark(
    all_symbols: list[str],
    data: dict[str, pd.DataFrame],
    n_symbols: int = 10,
    n_trials: int = 1000,
    oos_start: str | None = None,
    oos_end: str | None = None,
    seed: int = 42,
) -> dict:
    """무작위 n종목(B&H) 포트폴리오 n_trials개의 OOS 누적수익 분포.

    우리 포트폴리오가 이 분포의 상위 5%에 못 들면 선택에 엣지가 없다.

    ⚡ 성능: 각 종목의 OOS B&H 일별수익률을 루프 밖에서 **한 번만** 계산해
       (dates × symbols) 행렬로 정렬한 뒤, 매 시행은 컬럼 샘플링 + numpy 평균으로만
       처리한다. 기존 구현은 시행마다 slice+buy_and_hold를 재계산해
       n_trials×n_symbols배 느렸다(120종목·10포트폴리오에서 사실상 정지).
       결과는 동일하다: 동일가중 일별수익률의 OOS 누적수익 분포.
    """
    rng = np.random.default_rng(seed)
    pool = [s for s in all_symbols if s in data]
    # 종목별 OOS B&H 일별수익률을 한 번만 계산해 하나의 행렬로 정렬(dates × symbols).
    series: dict[str, pd.Series] = {}
    for s in pool:
        d = data[s].loc[oos_start:oos_end]
        if not d.empty:
            series[s] = buy_and_hold(d)
    if not series:
        return {"distribution": np.array([]), "p95": np.nan, "median": np.nan}
    values = pd.concat(series, axis=1).to_numpy(dtype=float)
    n_cols = values.shape[1]
    n_symbols = min(n_symbols, n_cols)
    idx = np.arange(n_cols)
    dist = np.empty(n_trials)
    for t in range(n_trials):
        picks = rng.choice(idx, n_symbols, replace=False)
        sub = values[:, picks]
        # 결측(정렬 공백)은 제외한 동일가중 평균 — pandas .mean(axis=1)와 동일 의미.
        cnt = np.count_nonzero(~np.isnan(sub), axis=1)
        pf = np.where(cnt > 0, np.nansum(sub, axis=1) / np.maximum(cnt, 1), 0.0)
        dist[t] = float(np.prod(1.0 + pf) - 1.0)
    return {
        "distribution": dist,
        "p95": float(np.percentile(dist, 95)) if dist.size else np.nan,
        "median": float(np.median(dist)) if dist.size else np.nan,
    }


def gate_random_percentile(our_return: float, bench: dict) -> float:
    """우리 수익률의 랜덤 분포 내 백분위(0~1)."""
    dist = bench["distribution"]
    if dist.size == 0:
        return np.nan
    return float((dist < our_return).mean())


# ─────────────────────────── G3: PBO (CSCV) ───────────────────────────
def pbo_cscv(perf_matrix: pd.DataFrame, n_splits: int = 10) -> float:
    """CSCV 과최적화 확률 (Bailey et al. 2015).

    perf_matrix: (시점 블록) × (전략) 수익률 행렬. 컬럼=전략, 행=시점.
    반환: IS 최적 전략이 OOS에서 중앙값 이하로 떨어질 확률. > 0.5면 위험.
    """
    if perf_matrix.shape[1] < 2 or len(perf_matrix) < n_splits:
        return np.nan
    # np.array_split은 DataFrame을 ndarray로 바꾸므로 위치 인덱스로 분할해 DataFrame 유지
    bounds = np.array_split(np.arange(len(perf_matrix)), n_splits)
    blocks = [perf_matrix.iloc[b] for b in bounds]
    logits = []
    for combo in combinations(range(n_splits), n_splits // 2):
        is_idx = list(combo)
        oos_idx = [i for i in range(n_splits) if i not in combo]
        is_perf = pd.concat([blocks[i] for i in is_idx]).sum()
        oos_perf = pd.concat([blocks[i] for i in oos_idx]).sum()
        best = is_perf.idxmax()
        rank = oos_perf.rank(pct=True)[best]
        rank = float(np.clip(rank, 1e-6, 1 - 1e-6))
        logits.append(np.log(rank / (1 - rank)))
    return float((np.array(logits) <= 0).mean())


def build_perf_matrix(
    data: dict[str, pd.DataFrame],
    symbols: list[str],
    symbol_algo_map: dict,
    start: str,
    end: str,
    cost=None,
) -> pd.DataFrame:
    """PBO용 (시점 × 전략) 행렬. 각 종목-알고리즘 조합을 하나의 '전략'으로 본다."""
    from .backtest import DEFAULT_COST, simulate_position

    cost = cost or DEFAULT_COST
    cols = {}
    for s in symbols:
        if s not in data:
            continue
        d = data[s].loc[start:end]
        if d.empty:
            continue
        algo = symbol_algo_map[s]
        cols[s] = simulate_position(d, algo.fn(d), cost).returns
    if not cols:
        return pd.DataFrame()
    return pd.concat(cols, axis=1).dropna(how="all")


# ─────────────────────────── 통합 리포트 ───────────────────────────
def validation_report(
    is_returns: dict[str, pd.Series],
    oos_returns: dict[str, pd.Series],
    perf_matrices: dict[str, pd.DataFrame],
    all_symbols: list[str],
    data: dict[str, pd.DataFrame],
    sr_std_daily: float,
    n_trials: int = 5000,
    n_random: int = 1000,
    pbo_splits: int = 10,
    oos_start: str | None = None,
    oos_end: str | None = None,
    seed: int = 42,
    dsr_threshold: float = 0.95,
    random_pctile: float = 0.95,
    pbo_threshold: float = 0.5,
    degradation_threshold: float = -0.5,
) -> pd.DataFrame:
    """포트폴리오별 4-게이트 통합 판정표."""
    rows = []
    for pf, oos_ret in oos_returns.items():
        is_ret = is_returns.get(pf, pd.Series(dtype=float))
        n = int(pf[3:]) if pf.startswith("top") else 10

        # G1 Deflated Sharpe (일간). sr_d, sr_std_daily 모두 '일간' Sharpe 단위여야 함.
        sr_d = oos_ret.mean() / oos_ret.std(ddof=1) if oos_ret.std(ddof=1) else np.nan
        dsr = deflated_sharpe(sr_d, sr_std_daily, n_trials, len(oos_ret))

        # G2 랜덤 벤치마크
        bench = random_benchmark(all_symbols, data, n, n_random, oos_start, oos_end, seed)
        our_oos_cum = float((1 + oos_ret).prod() - 1)
        pctile = gate_random_percentile(our_oos_cum, bench)

        # G3 PBO
        pm = perf_matrices.get(pf, pd.DataFrame())
        pbo = pbo_cscv(pm, pbo_splits) if not pm.empty else np.nan

        # G4 열화율
        is_cum = float((1 + is_ret).prod() - 1) if len(is_ret) else np.nan
        if is_cum and not np.isnan(is_cum) and abs(is_cum) > 1e-9:
            deg = our_oos_cum / is_cum - 1 if is_cum > 0 else (our_oos_cum - is_cum)
        else:
            deg = np.nan

        g1 = bool(dsr > dsr_threshold) if not np.isnan(dsr) else False
        g2 = bool(pctile >= random_pctile) if not np.isnan(pctile) else False
        g3 = bool(pbo < pbo_threshold) if not np.isnan(pbo) else False
        g4 = bool(deg > degradation_threshold) if not np.isnan(deg) else False

        rows.append(
            {
                "portfolio": pf,
                "OOS_누적": round(our_oos_cum, 4),
                "IS_누적": round(is_cum, 4) if not np.isnan(is_cum) else np.nan,
                "G1_DSR": round(dsr, 3) if not np.isnan(dsr) else np.nan,
                "G1_pass": g1,
                "G2_pctile": round(pctile, 3) if not np.isnan(pctile) else np.nan,
                "G2_pass": g2,
                "G3_PBO": round(pbo, 3) if not np.isnan(pbo) else np.nan,
                "G3_pass": g3,
                "G4_열화율": round(deg, 3) if not np.isnan(deg) else np.nan,
                "G4_pass": g4,
                "VERDICT": g1 and g2 and g3 and g4,
            }
        )
    return pd.DataFrame(rows)
