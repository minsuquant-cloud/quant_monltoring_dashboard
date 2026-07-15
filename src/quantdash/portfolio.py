"""[요청 3·4] 포트폴리오 생성 — excess 집계 → 적합도 → top10~top100.

적합도의 두 정의:
- naive  (요청 사양): max(excess) — "이 종목에서 이긴 알고리즘의 성과". ⚠️ 5,000회 중 복권 당첨자 찾기.
- robust (권장):      median(excess) × win_ratio — "이 종목이 TA에 구조적으로 반응하나".

핵심 통찰: win_ratio(50개 중 몇 %가 B&H를 이겼나)가 진짜 신호다. 단일 알고리즘의 운에 의존하지 않는다.
"""

from __future__ import annotations

import pandas as pd


def aggregate_by_symbol(is_results: pd.DataFrame) -> pd.DataFrame:
    """종목별로 50개 알고리즘 성과를 집계한다."""
    df = is_results.dropna(subset=["excess"]).copy()
    if df.empty:
        return pd.DataFrame()

    def _best_algo(x: pd.DataFrame) -> str:
        return x.loc[x["excess"].idxmax(), "algo"]

    g = df.groupby("symbol")
    agg = pd.DataFrame(
        {
            "best_excess": g["excess"].max(),
            "median_excess": g["excess"].median(),
            "mean_excess": g["excess"].mean(),
            "win_ratio": g["excess"].apply(lambda x: float((x > 0).mean())),
            "excess_std": g["excess"].std(ddof=1),
            "bh_return": g["bh_return"].first(),
            "n_algos": g["excess"].size,
        }
    )
    agg["best_algo"] = g.apply(_best_algo, include_groups=False)
    return agg


def fitness_score(agg: pd.DataFrame, mode: str = "robust") -> pd.Series:
    """적합도 점수. mode ∈ {'naive','robust'}.

    robust: '중앙값 초과수익'과 'win_ratio'의 **백분위 순위 평균**(0~1).
      - 두 지표 모두에 대해 단조 증가 → 부호에 무관하게 일관.
      - 이전의 `median_excess × win_ratio`는 중앙값이 음수인 구간에서 순위가 역전됐다
        (더 일관된 종목이 더 낮은 점수). 순위 평균은 이 병리를 제거한다.
    """
    if agg.empty:
        return pd.Series(dtype=float)
    if mode == "naive":
        return agg["best_excess"]
    if mode == "robust":
        rank_median = agg["median_excess"].rank(pct=True)
        rank_win = agg["win_ratio"].rank(pct=True)
        return ((rank_median + rank_win) / 2.0).rename("fitness")
    raise ValueError(f"알 수 없는 적합도 모드: {mode!r}")


def build_portfolios(
    agg: pd.DataFrame,
    mode: str = "robust",
    sizes: list[int] | None = None,
) -> dict[str, list[str]]:
    """top-N 포트폴리오 구성. 기본 top10~top100."""
    sizes = sizes or list(range(10, 101, 10))
    score = fitness_score(agg, mode).sort_values(ascending=False)
    ranked = score.index.tolist()
    return {f"top{n}": ranked[:n] for n in sizes if n <= len(ranked)}


def symbol_algo_map(agg: pd.DataFrame, registry: dict) -> dict[str, object]:
    """각 종목 → IS에서 확정된 best_algo의 Algo 객체.

    OOS에서 이 매핑을 그대로 사용한다(재선택 금지).
    """
    out = {}
    for sym, row in agg.iterrows():
        name = row["best_algo"]
        if name in registry:
            out[sym] = registry[name]
    return out


def equal_weight(symbols: list[str]) -> pd.Series:
    """동일가중. 적합도 가중은 편향을 증폭하므로 비권장."""
    n = len(symbols)
    return pd.Series(1 / n if n else 0.0, index=symbols)
