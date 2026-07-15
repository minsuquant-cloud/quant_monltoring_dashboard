"""[Phase 8] Streamlit 대시보드.

실행: uv run streamlit run src/quantdash/dashboard.py

파이프라인이 생성한 outputs/reports/*.csv 와 outputs/charts, outputs/heatmaps 를 읽어
검증 게이트·포트폴리오·성과·히트맵을 브라우저에서 확인한다.
게이트 미통과 포트폴리오의 차트는 '참고용'으로 명확히 표시한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from quantdash.config import (  # noqa: E402
    CHARTS_DIR,
    HEATMAPS_DIR,
    REPORTS_DIR,
    load_settings,
)
from quantdash.universe import available_universes  # noqa: E402

st.set_page_config(page_title="퀀트 모니터링 대시보드", layout="wide")


def _read_csv(name: str) -> pd.DataFrame | None:
    f = REPORTS_DIR / name
    if f.exists():
        return pd.read_csv(f)
    return None


cfg = load_settings()

with st.sidebar:
    st.header("① 유니버스")
    choices = available_universes() or ["sp500"]
    src = st.selectbox("소스 (config/universe/*.json)", choices,
                       index=choices.index(cfg.universe_default) if cfg.universe_default in choices else 0)
    st.caption("🔒 로드 시 ≥100종목 제약 검증")
    st.number_input("최소 평균거래량", value=int(cfg.filter_min_avg_volume), step=100_000)

    st.header("② 분석 기간")
    st.text(f"IS: {cfg.is_start} ~ {cfg.is_end}")
    st.text(f"OOS: {cfg.oos_start} ~ {cfg.oos_end}")

    st.header("④ 적합도 모드")
    mode_label = st.radio("모드", ["robust (권장)", "naive (요청사양)"])
    mode = "robust" if mode_label.startswith("robust") else "naive"

    st.divider()
    st.markdown(
        "**실행 방법**\n\n파이프라인을 먼저 실행하세요:\n\n"
        "```\nuv run python scripts/run_pipeline.py --universe " + src + "\n```"
    )

st.title("🔬 퀀트 모니터링 대시보드")
st.caption("TradingView Top50 알고리즘 · IS/OOS 검증 · 다중검정 보정(DSR/PBO/랜덤)")

tabs = st.tabs(["🔒 검증 게이트", "📦 포트폴리오", "📈 성과 차트", "🗓️ 히트맵", "🧾 원본 데이터"])

# ── 검증 게이트
with tabs[0]:
    st.subheader("🔒 통계 검증 게이트")
    st.warning("게이트를 통과하지 못한 포트폴리오의 차트는 **참고용**입니다 — 과최적화를 정당화하지 않습니다.")
    report = _read_csv(f"validation_{mode}.csv")
    if report is None:
        st.info("아직 결과가 없습니다. 사이드바의 명령으로 파이프라인을 실행하세요.")
    else:
        def _hl(row):
            color = "background-color:#1b4332;color:white" if row.get("VERDICT") else "background-color:#5a1e1e;color:white"
            return [color] * len(row)

        st.dataframe(report.style.apply(_hl, axis=1), use_container_width=True)
        n_pass = int(report["VERDICT"].sum())
        st.metric("게이트 전체 통과 포트폴리오", f"{n_pass} / {len(report)}")
        if n_pass == 0:
            st.error(
                "모든 포트폴리오가 게이트를 탈락했습니다. 이것은 실패가 아니라 **유효한 발견**입니다 — "
                "'50개 알고리즘으로 종목을 선별해도 B&H를 이기지 못한다'는 정직한 결론입니다."
            )
        with st.expander("게이트 정의"):
            st.markdown(
                "- **G1 Deflated Sharpe** > 0.95 — 시행 횟수 반영 후에도 유의한가\n"
                "- **G2 랜덤 백분위** ≥ 0.95 — 무작위 종목선택 분포의 상위 5%\n"
                "- **G3 PBO** < 0.5 — IS 최적이 OOS 중앙값 이하로 떨어질 확률\n"
                "- **G4 열화율** > -50% — IS 대비 OOS 성과 하락폭"
            )

# ── 포트폴리오
with tabs[1]:
    st.subheader(f"📦 포트폴리오 구성 ({mode})")
    pf = _read_csv(f"portfolios_{mode}.csv")
    metrics = _read_csv(f"metrics_{mode}.csv")
    if metrics is not None:
        st.markdown("**포트폴리오별 성과지표 (전체 기간)**")
        st.dataframe(metrics, use_container_width=True)
    if pf is not None:
        st.markdown("**구성종목**")
        st.dataframe(pf, use_container_width=True)
    if pf is None and metrics is None:
        st.info("결과 없음 — 파이프라인을 먼저 실행하세요.")

# ── 성과 차트
with tabs[2]:
    st.subheader(f"📈 IS/OOS 성과 차트 ({mode})")
    imgs = sorted(CHARTS_DIR.glob(f"perf_{mode}_*.png"))
    if not imgs:
        st.info("차트 없음 — 파이프라인을 실행하세요(--no-charts 없이).")
    for img in imgs:
        st.image(str(img), caption=img.stem, use_container_width=True)

# ── 히트맵
with tabs[3]:
    st.subheader(f"🗓️ 월별 수익률 히트맵 ({mode})")
    imgs = sorted(HEATMAPS_DIR.glob(f"heatmap_{mode}_*.png"))
    if not imgs:
        st.info("히트맵 없음 — 파이프라인을 실행하세요.")
    for img in imgs:
        st.image(str(img), caption=img.stem, use_container_width=True)

# ── 원본 데이터
with tabs[4]:
    st.subheader("🧾 원본 리포트")
    for name in ["quality_report.csv", "is_results.csv", "symbol_aggregate.csv"]:
        df = _read_csv(name)
        if df is not None:
            st.markdown(f"**{name}** ({len(df)}행)")
            st.dataframe(df.head(200), use_container_width=True)
