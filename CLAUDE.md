# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 개요

퀀트 모니터링 대시보드(`quantdash`) — 100종목 이상 유니버스 × 50개 TradingView 알고리즘을 IS/OOS로 백테스트하고, 4종 통계 게이트(G1 Deflated Sharpe, G2 랜덤 벤치마크, G3 PBO/CSCV, G4 OOS 열화율)로 다중검정에 의한 과최적화를 걸러내는 시스템. 결과는 Streamlit 대시보드로 확인한다. 핵심 가치는 "화려한 IS 성과가 통계적으로 우연임을 시스템이 스스로 증명"하는 것.

## 실행 환경

- **uv 기반, Python 3.12 pin** (`.python-version`, `uv.lock`). 이 레포는 자체 `.venv`를 사용한다 — 모든 명령은 `uv run` 또는 레포의 런처 스크립트로 실행할 것.
- pytest/ruff는 `dev` optional 그룹 — 테스트는 `uv run --extra dev pytest` 형태가 필요하다(그냥 `pytest`는 not found).

## 자주 쓰는 명령어

```powershell
uv sync                                                        # 의존성 설치 (최초 1회)
uv run python scripts/run_pipeline.py --offline --limit 30 --no-charts   # 네트워크 없이 스모크 테스트
uv run python scripts/run_pipeline.py                          # 실전 실행 (yfinance, 기본 sp500)
uv run python scripts/run_pipeline.py --universe kospi200      # 유니버스 교체
uv run streamlit run src/quantdash/dashboard.py                # 대시보드
uv run --extra dev pytest -q                                   # 테스트 (35개)
uv run --extra dev ruff check .                                # 린트
```

런처 스크립트(`run.bat` / `run.ps1` / `run.sh`)는 위 명령의 축약: 첫 인자가 유니버스 이름이고 `dashboard`·`test`는 특수 명령. 추가 flag는 그대로 전달된다 (`run.bat kospi200 --offline`).

주요 flag: `--offline`(결정론적 합성 데이터), `--mode robust|naive`(기본 둘 다), `--limit N`(개발용, 100종목 제약 임시 해제), `--no-charts`.

## 아키텍처

파이프라인 단방향 흐름 (`scripts/run_pipeline.py`가 오케스트레이션):

```
data_loader → universe → backtest(+signals/) → portfolio → validation → metrics/charts/heatmap → outputs/ → dashboard
```

- **대시보드는 파이프라인의 산출물(`outputs/reports/*.csv` 등)을 읽을 뿐**이다. 파이프라인을 먼저 돌리지 않으면 대시보드가 비어 있다.
- **시그널 레지스트리 패턴** (`src/quantdash/signals/`): 각 모듈(trend/momentum/volatility/volume/composite)의 함수가 `@register(id, name, category, **params)` 데코레이터로 전역 `REGISTRY`에 등록되고, 백테스트 엔진이 `get_registry()`로 50개 전부를 순회한다. 새 알고리즘 추가 = 해당 카테고리 모듈에 함수 하나 + 데코레이터. 시그널은 `df -> pd.Series` (포지션 {-1,0,1}) 계약을 따르며 **미래 참조(`center=True`, 미래 shift) 금지** — `tests/test_signals.py`가 리페인팅을 코드레벨로 검증한다.
- **룩어헤드 차단이 전역 불변식**: 모든 포지션은 `shift(1)` 후 체결. 관련 로직 수정 시 반드시 테스트로 확인.
- **백테스트는 주식 수 기반 이벤트 시뮬레이터** (`backtest.py`): 단순 수익률 복리가 아니라 현금/보유 회계 + 주당 거래비용(슬리피지·수수료·매도 거래세) + 거래량 10% 부분체결(미달분 다음 봉 이월). 벤치마크 B&H도 동일 엔진·동일 비용으로 시뮬해 `excess`에서 비용이 상쇄됨.
- **설정 외부화**: 모든 파라미터는 `config/settings.toml`(기간·게이트 임계값·비용 기본값)과 `config/universe/*.json`(유니버스별 `execution` 블록이 settings.toml보다 우선). 코드에 하드코딩하지 말 것.
- **🔒 최소 100종목 하드 제약**: `universe.py`의 `load_universe()`가 로드 시점에 `ValueError`로 강제. `settings.toml`의 `min_symbols`와 `universe.py`의 `MIN_SYMBOLS`는 동일해야 한다.
- 거래세는 시장별로 다름: `sp500.json` tax=0.0, `kospi200.json` tax=0.0025.
- `scripts/run_pipeline.py`는 `sys.path`에 `src/`를 직접 추가하므로 설치 없이 실행 가능. 콘솔 한글 깨짐 방지를 위해 UTF-8 재설정 코드가 진입점에 있음.

## 산출물

```
outputs/reports/    is_results.csv, symbol_aggregate.csv, portfolios_{mode}.csv,
                    validation_{mode}.csv, metrics_{mode}.csv, quality_report.csv
outputs/charts/     perf_{mode}_{topN}.png
outputs/heatmaps/   heatmap_{mode}_{topN}.png
data/raw/           yfinance parquet 캐시
```

## 문서

- `README.md` — 설계 원칙·게이트·비용 모델 요약
- `QuickStart.md` — 5분 실행 가이드·flag·문제 해결
- `quant-dashboard-plan.md` — 설계·통계 근거 상세
