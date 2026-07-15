"""[요청 6] IS/OOS 구분 시계열 차트 + IS vs OOS 비교표.

시각 정직성: y축 절단 없음, IS/OOS를 음영·경계선으로 명확히 구분.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import setup_korean_font
from .metrics import ROLL_WINDOW, summary


def performance_chart(
    returns: pd.Series,
    split_date: str,
    title: str,
    save_path: str | Path,
    benchmark: pd.Series | None = None,
) -> Path:
    """일별 누적성과 + drawdown + 3년 rolling Sharpe (IS/OOS 구분)."""
    import matplotlib.pyplot as plt

    setup_korean_font()
    returns = returns.dropna()
    equity = (1 + returns).cumprod()
    split = pd.Timestamp(split_date)

    fig, axes = plt.subplots(
        3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]}
    )

    # (1) 누적성과
    ax = axes[0]
    ax.plot(equity.index, equity.values, lw=1.6, color="#1f77b4", label="포트폴리오")
    if benchmark is not None:
        b = benchmark.dropna()
        ax.plot((1 + b).cumprod().index, (1 + b).cumprod().values,
                lw=1.2, color="gray", ls="--", label="Buy & Hold")
    if equity.index[0] <= split <= equity.index[-1]:
        ax.axvspan(split, equity.index[-1], color="orange", alpha=0.10, zorder=0)
        ax.axvline(split, color="red", ls="--", lw=1.8, zorder=3)
        y_top = ax.get_ylim()[1]
        ax.text(split, y_top * 0.98, " OOS 시작", color="red", fontsize=10,
                va="top", fontweight="bold")
        y_lo = ax.get_ylim()[0]
        mid_is = equity.index[0] + (split - equity.index[0]) / 2
        mid_oos = split + (equity.index[-1] - split) / 2
        ax.text(mid_is, y_lo, "IS (In-Sample)", ha="center", fontsize=11,
                color="#1f77b4", fontweight="bold")
        ax.text(mid_oos, y_lo, "OOS (Out-of-Sample)", ha="center", fontsize=11,
                color="darkorange", fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("누적 성과 (배수)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    # (2) Drawdown
    dd = equity / equity.cummax() - 1
    axes[1].fill_between(dd.index, dd.values, 0, color="crimson", alpha=0.4)
    if equity.index[0] <= split <= equity.index[-1]:
        axes[1].axvline(split, color="red", ls="--", lw=1.5)
    axes[1].set_ylabel("Drawdown")
    axes[1].grid(alpha=0.3)

    # (3) 3년 rolling Sharpe
    rs = (returns.rolling(ROLL_WINDOW).mean() / returns.rolling(ROLL_WINDOW).std(ddof=1)) * np.sqrt(252)
    axes[2].plot(rs.index, rs.values, color="green", lw=1.2)
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].axhline(1, color="gray", ls=":", lw=0.8)
    if equity.index[0] <= split <= equity.index[-1]:
        axes[2].axvline(split, color="red", ls="--", lw=1.5)
    axes[2].set_ylabel("3Y Rolling\nSharpe")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def is_oos_table(returns: pd.Series, split_date: str) -> pd.DataFrame:
    """IS / OOS / 전체 지표 비교표.

    읽는 법: OOS의 CAGR·Sharpe가 IS의 절반 미만이면 과최적화 신호.
    """
    split = pd.Timestamp(split_date)
    return pd.DataFrame(
        {
            "IS": summary(returns.loc[:split]),
            "OOS": summary(returns.loc[split:]),
            "전체": summary(returns),
        }
    ).T
