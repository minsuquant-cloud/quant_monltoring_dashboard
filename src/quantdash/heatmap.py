"""[요청 7] 월별 수익률 히트맵 — IS/OOS를 테두리로 구분."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import setup_korean_font


def monthly_heatmap(
    returns: pd.Series,
    split_date: str,
    title: str,
    save_path: str | Path,
) -> Path:
    """연×월 수익률 히트맵. IS=테두리 없음, OOS=주황 테두리, 전환월=빨강 점선◆."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    setup_korean_font()
    returns = returns.dropna()
    split = pd.Timestamp(split_date)

    monthly = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    dfm = pd.DataFrame(
        {
            "year": monthly.index.year,
            "month": monthly.index.month,
            "ret": monthly.values,
            "date": monthly.index,
        }
    )
    pivot = dfm.pivot(index="year", columns="month", values="ret")
    dates = dfm.pivot(index="year", columns="month", values="date")

    fig, ax = plt.subplots(figsize=(14, max(5, len(pivot) * 0.55)))
    sns.heatmap(
        pivot * 100,
        annot=True,
        fmt=".1f",
        center=0,
        cmap="RdYlGn",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "월 수익률 (%)"},
        ax=ax,
        annot_kws={"fontsize": 8},
    )

    for i, year in enumerate(pivot.index):
        for j, month in enumerate(pivot.columns):
            d = dates.loc[year, month]
            if pd.isna(d):
                continue
            m_start = pd.Timestamp(year=int(year), month=int(month), day=1)
            m_end = m_start + pd.offsets.MonthEnd(0)
            if m_start >= split:  # 완전 OOS
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False,
                             edgecolor="darkorange", lw=2.5, zorder=5))
            elif m_start <= split <= m_end:  # 전환월
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False,
                             edgecolor="red", lw=3, ls="--", zorder=6))
                ax.text(j + 0.5, i + 0.18, "◆", ha="center", va="center",
                        color="red", fontsize=8, zorder=7)

    ax.set_title(
        f"{title}\n(테두리 없음 = IS │ 주황 테두리 = OOS │ 빨강 점선◆ = 전환월)",
        fontsize=13, fontweight="bold", pad=15,
    )
    ax.set_xlabel("월")
    ax.set_ylabel("연도")
    ax.set_xticklabels([f"{m}월" for m in pivot.columns], rotation=0)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
