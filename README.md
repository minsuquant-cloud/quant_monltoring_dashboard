# 퀀트 모니터링 대시보드

📄 **초보자용 → [QuickStart.md](QuickStart.md) (5분 실행 가이드)** · 설계·통계 근거 → [quant-dashboard-plan.md](quant-dashboard-plan.md)

---

## 핵심 설계 원칙

- **100종목 × 50알고리즘 = 5,000회 시행** → 순수 노이즈로도 250개가 "유의". 그래서 **통계 게이트 4종**으로 우연을 걸러냅니다.

- **적합도 = 구조적 성질**: `max(excess)`(복권 당첨자 찾기)가 아니라 `median_excess`와 `win_ratio`의 **백분위 순위 평균**(이 종목이 TA에 반응하나)을 기본으로 씁니다(두 지표에 단조 증가 → 음수 중앙값 구간의 순위 역전 방지). 두 모드를 모두 실행해 OOS에서 비교합니다.

- **룩어헤드 차단**: 모든 포지션은 `shift(1)` 후 체결. 시그널 레이어는 `center=True`/미래 shift 금지 계약을 따르고, 테스트가 리페인팅을 코드레벨로 검증합니다.

- **사실적 체결**: 단순 수익률 복리가 아니라 **주식 수 기반 현금/보유 회계**. 주당 거래비용(슬리피지·수수료·매도 거래세)과 **거래량 10% 부분체결**(미달분 다음 봉 이월)을 모델링합니다. 현금계좌 가정이라 공매도는 없고 숏 신호는 플랫으로 처리합니다.

---

## 빠른 시작 (Windows + uv)

> 단계별 설명·flag·문제 해결은 **[QuickStart.md](QuickStart.md)** 참조.

### 런처 스크립트 (권장)

OS별 런처로 짧게 실행합니다. 첫 인자는 **유니버스 이름**, `dashboard`·`test`는 특수 명령입니다.

| 하려는 일 | cmd | PowerShell | Unix |
|---|---|---|---|
| 기본 유니버스 실행 | `run.bat` | `./run.ps1` | `./run.sh` |
| 유니버스 지정 | `run.bat kospi200` | `./run.ps1 kospi200` | `./run.sh kospi200` |
| 대시보드 | `run.bat dashboard` | `./run.ps1 dashboard` | `./run.sh dashboard` |
| 테스트 | `run.bat test` | `./run.ps1 test` | `./run.sh test` |

추가 flag는 그대로 전달됩니다: `run.bat kospi200 --offline`, `./run.sh --offline --limit 30`.
(최초 1회 `uv sync` 필요 · Unix는 `chmod +x run.sh`)

### 직접 실행 (런처 없이)

```powershell
# 1) 의존성 설치 (Python 3.12 pin, lock 파일 생성)
uv sync

# 2) 오프라인 스모크 테스트 — 네트워크 없이 합성 데이터로 전체 파이프라인 검증
uv run python scripts/run_pipeline.py --offline --limit 30 --no-charts

# 3) 실제 실행 (yfinance 다운로드, 기본 유니버스 sp500.json ≥100종목)
uv run python scripts/run_pipeline.py

# 4) 유니버스 교체 (🔒 실행 시 flag)
uv run python scripts/run_pipeline.py --universe kospi200

# 5) 대시보드
uv run streamlit run src/quantdash/dashboard.py

# 테스트 (dev 그룹에 pytest 포함 → --extra dev 필요)
uv run --extra dev pytest -q
```

---

## 유니버스 (요청 1)

- 유니버스는 `config/universe/*.json` 으로 관리합니다. 실행 시 `--universe <name>` flag로 선택합니다.
- **🔒 최소 100종목 제약**: `load_universe()` 가 로드 시점에 강제합니다. 100종목 미만 JSON은 `ValueError`로 거부됩니다(어떤 파일도 하한을 100 아래로 낮출 수 없음).
- 기본 제공: `sp500.json`(130), `kospi200.json`(120), `custom.json`(템플릿 — 채우기 전엔 거부됨).
- 새 유니버스 생성: `uv run python scripts/build_universe.py --source sp500 --out config/universe/sp500.json --top 150`

```json
{
  "name": "...", "min_symbols": 100,
  "execution": { "slippage": 0.001, "fee": 0.001, "tax": 0.0025, "max_fill_ratio": 0.10, "initial_capital": 10000000 },
  "tickers": ["AAPL", "MSFT", "..."]
}
```

- `execution` 블록으로 유니버스별 거래비용·체결을 지정합니다(없으면 `settings.toml [backtest]` 기본값).
- 거래세(`tax`)는 시장별로 다릅니다 — **미국 `sp500.json` = 0.0**, **한국 `kospi200.json` = 0.0025**.

---

## 거래비용 · 체결 · 자금관리

`backtest.py`는 주식 수 기반 이벤트 시뮬레이터입니다.

- **거래비용(주당)**: 매수 총비용 = `시가 × (1+슬리피지) × (1+수수료)`, 매도 순수취 = `시가 × (1−슬리피지) × (1−수수료−거래세)`. 슬리피지는 양방향 불리, 거래세는 매도만.
- **부분체결**: 한 봉 체결 ≤ `거래량 × 10%`, 미달분은 다음 봉 이월(`unfilled_events` 집계). 청산 신호 시 잔여 매수 취소 → 전량 매도 전환.
- **자금관리**: `equity = cash + shares × close`, 수익률 = `equity.pct_change()` (단순 복리 아님).
- **공정 벤치마크**: `excess`의 B&H(`benchmark_returns`)도 **동일 엔진·동일 비용**으로 시뮬 → 진입 지연·비용·유동성 현금 drag가 양쪽에 동일 적용돼 `excess`에서 상쇄되고 순수 타이밍 우위만 남습니다(랜덤 벤치마크 G2만 보수적 무비용).
- 파라미터는 유니버스 JSON `execution` 또는 `settings.toml [backtest]`. 상세 공식은 [계획서 Phase 2.5](quant-dashboard-plan.md).

---

## 파이프라인 단계

| Phase | 모듈 | 산출물 |
|---|---|---|
| 0 데이터 | `data_loader.py` | parquet 캐시, 품질 리포트 (`offline` 합성 폴백 지원) |
| 1 유니버스 | `universe.py` | ≥100종목, 유동성·가격 필터 |
| 2 IS 분석 | `backtest.py`, `signals/` | `is_results.csv` (종목×50알고리즘, `trades`·`unfilled_events` 포함) |
| 3 집계 | `portfolio.py` | `symbol_aggregate.csv` (excess/win_ratio) |
| 4 포트폴리오 | `portfolio.py` | `portfolios_{mode}.csv` (top10~top100, naive+robust) |
| 5 OOS + 게이트 | `validation.py` | `validation_{mode}.csv` (G1~G4) |
| 6 지표·차트 | `metrics.py`, `charts.py` | `metrics_{mode}.csv`, `perf_*.png`, `is_oos_*.csv` |
| 7 히트맵 | `heatmap.py` | `heatmap_*.png` (IS/OOS 구분) |
| 8 대시보드 | `dashboard.py` | Streamlit |

### 검증 게이트

| 게이트 | 통과 기준 |
|---|---|
| G1 Deflated Sharpe | DSR > 0.95 (시행 횟수 반영) |
| G2 랜덤 벤치마크 | 랜덤 1,000개 분포 상위 5% |
| G3 PBO (CSCV) | PBO < 0.5 |
| G4 OOS 열화율 | degradation > -50% |

---

## 검증 상태 / 예시 결과

`uv run --extra dev pytest -q` → **35 passed** (룩어헤드 차단·유니버스 제약·지표 정확성·게이트 방향성·시그널 계약·거래비용/부분체결/자금관리·적합도 단조성·DSR 스케일).

`--offline --limit 120` (robust 모드, 합성 데이터) 실행 결과 일부 — **게이트가 과최적화를 정상적으로 탈락시킵니다**:

| 포트폴리오 | IS 누적 | OOS 누적 | G1 DSR | G2 백분위 | G3 PBO | G4 열화율 | 판정 |
|---|---|---|---|---|---|---|---|
| top10 | 27.74 | 1.59 | 0.00 ❌ | 0.999 ✅ | 0.345 ✅ | −0.94 ❌ | **탈락** |
| top30 | 9.01 | 0.75 | 0.00 ❌ | 0.951 ✅ | 0.083 ✅ | −0.92 ❌ | **탈락** |
| top100 | 4.47 | 0.39 | 0.00 ❌ | 0.013 ❌ | 0.079 ✅ | −0.91 ❌ | **탈락** |

**읽는 법**: IS 누적수익률은 화려하지만(top10 = +2,774%) **OOS에서 급락**하고, G1 DSR=0(5,000회 시행 반영 시 신뢰도 붕괴) · G4 열화율 −90%대가 이를 정량적으로 포착합니다. 즉 "IS 성과는 다중검정으로 부풀려진 것"이라는 결론을 시스템이 스스로 증명합니다. 이것이 이 프로젝트의 핵심 가치입니다.

> ⚠️ 위 수치는 **결정론적 합성 데이터**(`--offline`)에서 나온 것으로, 실제 시장 성과가 아니라 파이프라인·게이트의 동작을 재현 가능하게 보여주기 위한 것입니다.

---

## 프로젝트 구조

```
README.md QuickStart.md quant-dashboard-plan.md   # 개요 / 5분 실행 / 설계·통계 근거
run.bat run.ps1 run.sh                              # OS별 런처 (universe|dashboard|test)
pyproject.toml .python-version uv.lock              # 재현 가능한 환경
config/
  settings.toml            # 기간·파라미터·게이트 임계값 (재현성)
  universe/*.json          # 유니버스 정의 (--universe로 선택)
src/quantdash/
  config.py universe.py data_loader.py
  signals/                 # registry + 50개 알고리즘 (trend/momentum/volatility/volume/composite)
  backtest.py portfolio.py validation.py metrics.py charts.py heatmap.py dashboard.py
scripts/
  run_pipeline.py build_universe.py
tests/                     # 룩어헤드·제약·지표·게이트·시그널 계약
outputs/                   # charts / heatmaps / reports (gitignore)
```

