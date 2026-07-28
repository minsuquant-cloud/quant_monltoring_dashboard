"""전체 파이프라인 — 데이터 → IS → 포트폴리오 → OOS → 게이트 → 차트/히트맵.

실행:
    uv run python scripts/run_pipeline.py --config config/settings.toml
    uv run python scripts/run_pipeline.py --universe kospi200
    uv run python scripts/run_pipeline.py --offline            # 네트워크 없이 합성 데이터

산출물: outputs/reports/*.csv, outputs/charts/*.png, outputs/heatmaps/*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 한글 콘솔 깨짐 방지 — 직접 실행(uv run) 시에도 UTF-8 출력 보장
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

# src/ 를 import 경로에 추가 (설치 없이 실행 가능)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from quantdash import backtest, portfolio, validation  # noqa: E402
from quantdash.backtest import CostModel  # noqa: E402
from quantdash.charts import is_oos_table, performance_chart  # noqa: E402
from quantdash.config import REPORTS_DIR, ensure_dirs, load_settings  # noqa: E402
from quantdash.data_loader import fetch_ohlcv  # noqa: E402
from quantdash.heatmap import monthly_heatmap  # noqa: E402
from quantdash.metrics import summary  # noqa: E402
from quantdash.signals import get_registry  # noqa: E402
from quantdash.universe import filter_universe, load_universe  # noqa: E402


def log(msg: str) -> None:
    print(f"[pipeline] {msg}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description="퀀트 모니터링 파이프라인")
    p.add_argument("--config", default=str(ROOT / "config" / "settings.toml"))
    p.add_argument("--universe", default=None,
                   help="config/universe/{name}.json 선택. 미지정 시 settings.toml의 기본값. ≥100종목 자동 검증.")
    p.add_argument("--offline", action="store_true",
                   help="네트워크 없이 결정론적 합성 데이터 사용(재현/데모).")
    p.add_argument("--mode", default=None, choices=["robust", "naive"],
                   help="적합도 모드 하나만 실행(기본: settings.toml의 양쪽 모두).")
    p.add_argument("--no-charts", action="store_true", help="차트/히트맵 생략(빠른 검증).")
    p.add_argument("--limit", type=int, default=None, help="유니버스 앞 N종목만(개발용).")
    args = p.parse_args()

    cfg = load_settings(args.config)
    ensure_dirs()
    offline = args.offline or cfg.offline
    uni_name = args.universe or cfg.universe_default
    modes = [args.mode] if args.mode else cfg.fitness_modes

    # ── Phase 1: 유니버스 (🔒 ≥100종목 강제)
    spec = load_universe(uni_name)
    tickers = spec["tickers"]
    if args.limit:
        tickers = tickers[: args.limit]
    log(f"유니버스 '{spec.get('name', uni_name)}' 로드: {len(tickers)}종목 (offline={offline})")

    # 거래비용·체결·자금 모델 (유니버스 execution 블록이 settings.toml 기본값을 덮어씀)
    defaults = CostModel(
        slippage=cfg.slippage, fee=cfg.fee, tax=cfg.tax,
        max_fill_ratio=cfg.max_fill_ratio, initial_capital=cfg.initial_capital,
    )
    cost = CostModel.from_spec(spec.get("execution"), defaults=defaults)
    log(f"거래비용: 슬리피지 {cost.slippage:.3%} · 수수료 {cost.fee:.3%} · "
        f"거래세 {cost.tax:.3%} · 체결상한 {cost.max_fill_ratio:.0%}/봉")

    # ── Phase 0: 데이터
    log("데이터 수집 중...")
    data = fetch_ohlcv(tickers, cfg.is_start, cfg.oos_end, offline=offline,
                       synthetic_seed=cfg.synthetic_seed)
    log(f"수집 완료: {len(data)}종목")

    enforce = not args.limit  # limit 개발 모드에서는 100 강제 해제
    # 유니버스 JSON의 filter 블록이 settings.toml보다 우선 (execution 블록과 같은 규칙).
    # 예: 한국 유니버스는 min_avg_volume(주 수 기준)이 미국 기준과 달라야 한다.
    fspec = spec.get("filter", {})
    kept, qreport = filter_universe(
        data,
        int(fspec.get("min_days", cfg.filter_min_days)),
        float(fspec.get("min_avg_volume", cfg.filter_min_avg_volume)),
        float(fspec.get("min_price", cfg.filter_min_price)),
        enforce_min=enforce,
    )
    # 저가주 판정 보강: filter_universe의 min_price는 수정주가 기준이라 과거 분할이
    # 소급 반영돼 왜곡된다. 로컬 데이터가 있는 한국 티커는 **미수정 종가**로 재판정
    # (상폐 부검이 확정한 저가주 신호는 미수정가 기준 — quant_lab run_delisting_screen).
    from quantdash import local_kr

    min_px = float(fspec.get("min_price", cfg.filter_min_price))
    dropped_raw = []
    for t in list(kept):
        if local_kr.has(t):
            raw = local_kr.raw_close_last(t)
            if raw == raw and raw < min_px:      # NaN 아님 & 하한 미달
                kept.remove(t)
                dropped_raw.append(t)
                qreport.loc[t, ["passed", "reasons"]] = [
                    False, f"저가주(미수정 {raw:,.0f}<{min_px:,.0f})"]
    if dropped_raw:
        log(f"미수정가 저가주 재판정 제외: {len(dropped_raw)}종목")

    qreport.to_csv(REPORTS_DIR / "quality_report.csv", encoding="utf-8-sig")
    data = {t: data[t] for t in kept}
    log(f"필터 통과: {len(kept)}종목 → outputs/reports/quality_report.csv")

    # ── Phase 2: IS 분석 (종목 × 50 알고리즘)
    registry = get_registry()
    log(f"시그널 레지스트리: {len(registry)}개 알고리즘")
    log("IS 백테스트 실행 중...")
    is_res = backtest.run_is_analysis(
        data, registry, cfg.is_start, cfg.is_end, cost
    )
    is_res.to_csv(REPORTS_DIR / "is_results.csv", index=False, encoding="utf-8-sig")
    err_rate = (is_res["error"] != "").mean() if len(is_res) else 1.0
    unfilled_total = int(is_res["unfilled_events"].sum()) if "unfilled_events" in is_res else 0
    log(f"IS 결과 {len(is_res)}행, 에러율 {err_rate:.1%}, "
        f"부분체결 이월 {unfilled_total}건 → outputs/reports/is_results.csv")

    # ── Phase 3: 집계
    agg = portfolio.aggregate_by_symbol(is_res)
    agg.to_csv(REPORTS_DIR / "symbol_aggregate.csv", encoding="utf-8-sig")
    # DSR용 시행 간 Sharpe 분산(일간 단위). 누적 excess std가 아니라 Sharpe std여야 함.
    sr_std_daily = validation.trial_sharpe_std(is_res)

    n_trials = len(data) * len(registry)  # 실제 시행 횟수

    # ── Phase 4~7: 모드별
    for mode in modes:
        log(f"===== 적합도 모드: {mode} =====")
        pfs = portfolio.build_portfolios(agg, mode=mode, sizes=cfg.portfolio_sizes)
        sa_map = portfolio.symbol_algo_map(agg, registry)

        # 구성종목 저장
        rows = [{"portfolio": k, "n": len(v), "symbols": ",".join(v)} for k, v in pfs.items()]
        pd.DataFrame(rows).to_csv(
            REPORTS_DIR / f"portfolios_{mode}.csv", index=False, encoding="utf-8-sig"
        )

        # IS/OOS 포트폴리오 수익률
        is_returns, oos_returns, perf_matrices, full_returns = {}, {}, {}, {}
        for pf, syms in pfs.items():
            is_returns[pf] = backtest.portfolio_returns(
                data, syms, sa_map, cfg.is_start, cfg.is_end, cost
            )
            oos_returns[pf] = backtest.portfolio_returns(
                data, syms, sa_map, cfg.oos_start, cfg.oos_end, cost
            )
            full_returns[pf] = backtest.portfolio_returns(
                data, syms, sa_map, cfg.is_start, cfg.oos_end, cost
            )
            perf_matrices[pf] = validation.build_perf_matrix(
                data, syms, sa_map, cfg.oos_start, cfg.oos_end, cost
            )

        # ── Phase 5: 게이트
        log("통계 게이트 판정 중...")
        report = validation.validation_report(
            is_returns, oos_returns, perf_matrices, list(data.keys()), data,
            sr_std_daily, n_trials=n_trials, n_random=cfg.random_benchmark_trials,
            pbo_splits=cfg.pbo_splits, oos_start=cfg.oos_start, oos_end=cfg.oos_end,
            seed=cfg.seed, dsr_threshold=cfg.dsr_threshold, random_pctile=cfg.random_pctile,
            pbo_threshold=cfg.pbo_threshold, degradation_threshold=cfg.degradation_threshold,
        )
        report.to_csv(REPORTS_DIR / f"validation_{mode}.csv", index=False, encoding="utf-8-sig")
        n_pass = int(report["VERDICT"].sum()) if len(report) else 0
        log(f"게이트 통과 포트폴리오: {n_pass}/{len(report)} → outputs/reports/validation_{mode}.csv")

        # ── Phase 6 지표표
        metric_rows = []
        for pf, r in full_returns.items():
            s = summary(r)
            s["portfolio"] = pf
            metric_rows.append(s)
        pd.DataFrame(metric_rows).to_csv(
            REPORTS_DIR / f"metrics_{mode}.csv", index=False, encoding="utf-8-sig"
        )

        # ── Phase 6·7 차트/히트맵 (대표 포트폴리오 top10, top50, top100)
        if not args.no_charts:
            from quantdash.config import CHARTS_DIR, HEATMAPS_DIR

            targets = [t for t in ("top10", "top50", "top100") if t in full_returns]
            for pf in targets:
                r = full_returns[pf]
                if r.empty:
                    continue
                bh = backtest.portfolio_returns(
                    data, pfs[pf], {s: _BHAlgo() for s in pfs[pf]},
                    cfg.is_start, cfg.oos_end, cost,   # 동일 비용 B&H (excess와 일관)
                )
                performance_chart(
                    r, cfg.split_date, f"{pf} ({mode}) 누적성과",
                    CHARTS_DIR / f"perf_{mode}_{pf}.png", benchmark=bh,
                )
                monthly_heatmap(
                    r, cfg.split_date, f"{pf} ({mode}) 월별 수익률",
                    HEATMAPS_DIR / f"heatmap_{mode}_{pf}.png",
                )
                is_oos_table(r, cfg.split_date).to_csv(
                    REPORTS_DIR / f"is_oos_{mode}_{pf}.csv", encoding="utf-8-sig"
                )
            log(f"차트/히트맵 저장: {targets}")

    log("파이프라인 완료.")
    return 0


class _BHAlgo:
    """Buy&Hold를 Algo 인터페이스로 감싸는 벤치마크(항상 롱)."""

    category = "benchmark"

    @staticmethod
    def fn(df: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=df.index)


if __name__ == "__main__":
    raise SystemExit(main())
