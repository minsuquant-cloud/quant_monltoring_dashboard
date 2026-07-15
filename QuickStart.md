# QuickStart — 5분 안에 실행하기

퀀트 모니터링 대시보드를 처음 실행하는 사람을 위한 최소 가이드입니다.
자세한 설계·통계 근거는 [README.md](README.md)와 [quant-dashboard-plan.md](quant-dashboard-plan.md)를 보세요.

> 환경: **Windows 10/11 + [uv](https://astral.sh/uv) + Python 3.12**. macOS/Linux도 동일 명령으로 동작합니다.

---

## ⚡ 런처 스크립트 실행방법 

| 작업 | Windows (cmd) | PowerShell | Linux/macOS |
|---|---|---|---|
| 기본 유니버스로 실행 | `run.bat` | `./run.ps1` | `./run.sh` |
| 유니버스 지정 | `run.bat kospi200` | `./run.ps1 kospi200` | `./run.sh kospi200` |
| 대시보드 | `run.bat dashboard` | `./run.ps1 dashboard` | `./run.sh dashboard` |
| 테스트 | `run.bat test` | `./run.ps1 test` | `./run.sh test` |

- 추가 flag는 그대로 전달됩니다: `run.bat kospi200 --offline` / `./run.sh --offline --limit 30`
- 런처는 UTF-8 콘솔 출력을 자동 설정하고, 실행 위치와 무관하게 프로젝트 폴더에서 동작합니다.
- macOS/Linux는 최초 1회 실행 권한 부여: `chmod +x run.sh`
- (설치 단계 `uv sync`는 아래 1번 참조 — 최초 1회 필요)

아래 0~5번은 런처가 실제로 실행하는 명령을 그대로 설명합니다.

---

## 0. uv 설치 (최초 1회)

```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
uv --version   # 설치 확인
```

## 1. 의존성 설치

프로젝트 폴더에서:

```powershell
uv sync
```

- `.python-version`에 따라 Python 3.12를 자동으로 준비하고, `uv.lock`으로 정확한 버전을 고정합니다(재현성).
- 테스트/린트 도구까지 설치하려면: `uv sync --extra dev`

## 2. 네트워크 없이 먼저 검증 (권장)

인터넷·yfinance 없이 **결정론적 합성 데이터**로 전체 파이프라인이 도는지 확인합니다:

```powershell
uv run python scripts/run_pipeline.py --offline --limit 120
```

끝나면 `outputs/` 아래에 리포트·차트·히트맵이 생깁니다(아래 4번 참조).

빠르게 배선만 확인하려면 차트를 생략:

```powershell
uv run python scripts/run_pipeline.py --offline --limit 30 --no-charts
```

## 3. 실제 데이터로 실행

기본 유니버스(`config/universe/sp500.json`, 130종목)를 yfinance로 내려받아 실행합니다:

```powershell
uv run python scripts/run_pipeline.py
```

유니버스를 바꾸려면 `--universe` flag를 씁니다(🔒 로드 시 100종목 제약 자동 검증):

```powershell
uv run python scripts/run_pipeline.py --universe kospi200
```

> 런처 사용 시: `run.bat kospi200` (cmd) · `./run.ps1 kospi200` · `./run.sh kospi200`

## 4. 결과 확인 — 대시보드

```powershell
uv run streamlit run src/quantdash/dashboard.py
```

> 런처 사용 시: `run.bat dashboard` · `./run.ps1 dashboard` · `./run.sh dashboard`

브라우저에서 5개 탭을 확인합니다:

| 탭 | 내용 |
|---|---|
| 🔒 검증 게이트 | 포트폴리오별 G1~G4 통과 여부 (통과=초록/탈락=빨강) |
| 📦 포트폴리오 | top10~top100 구성종목 + 성과지표 |
| 📈 성과 차트 | IS/OOS 구분 누적성과·드로다운·3Y rolling Sharpe |
| 🗓️ 히트맵 | 월별 수익률 (OOS는 주황 테두리) |
| 🧾 원본 데이터 | 품질 리포트·IS 결과·집계 |

> 대시보드는 파이프라인이 만든 `outputs/`를 읽습니다. **먼저 2번 또는 3번을 실행**하세요.

## 5. 테스트 (선택)

```powershell
uv run --extra dev pytest -q
```

> 런처 사용 시: `run.bat test` · `./run.ps1 test` · `./run.sh test`

35개 테스트가 룩어헤드 차단·유니버스 제약·지표 정확성·게이트 방향성·시그널 계약·거래비용/부분체결/자금관리·적합도 단조성·DSR 스케일을 검증합니다.

---

## 자주 쓰는 flag

| flag | 의미 |
|---|---|
| `--universe <name>` | `config/universe/{name}.json` 선택 (기본: `sp500`) |
| `--offline` | 네트워크 없이 합성 데이터 사용 (재현/데모) |
| `--mode robust\|naive` | 적합도 모드 하나만 실행 (기본: 둘 다) |
| `--limit N` | 유니버스 앞 N종목만 (개발용, 100제약 임시 해제) |
| `--no-charts` | 차트/히트맵 생략 (빠른 검증) |

## 산출물 위치

```
outputs/reports/    quality_report.csv, is_results.csv, symbol_aggregate.csv,
                    portfolios_{mode}.csv, validation_{mode}.csv, metrics_{mode}.csv
outputs/charts/     perf_{mode}_{topN}.png       (IS/OOS 구분 시계열)
outputs/heatmaps/   heatmap_{mode}_{topN}.png    (월별 히트맵)
```

## 문제 해결

| 증상 | 해결 |
|---|---|
| `program not found: pytest` | `uv run --extra dev pytest` (dev 그룹 필요) |
| 유니버스 `ValueError ... 제약 위반` | 해당 JSON의 `tickers`가 100개 미만. 보강하거나 다른 유니버스 사용 |
| yfinance 다운로드 실패/느림 | `--offline`로 먼저 검증, 또는 재실행(캐시가 `data/raw/`에 쌓임) |
| 한글 폰트 깨짐 | Windows는 맑은 고딕 자동 사용. 콘솔은 `chcp 65001` |
| 차트 탭이 비어 있음 | `--no-charts` 없이 파이프라인을 먼저 실행 |
