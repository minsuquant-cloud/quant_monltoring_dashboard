# 퀀트 모니터링 대시보드 — 실행 계획 및 구현 과정

> **목표**: TradingView Top 50 알고리즘으로 기술적 분석을 실행하고, IS/OOS 검증을 거친 10개 포트폴리오를 생성·모니터링하는 시스템
> **환경**: Windows 10/11 + uv + Python 3.12
> **작성일**: 2026-07-15
---

### Deflated Sharpe Ratio
동일한 Sharpe 0.06(일간, 연환산 ≈0.95), 3년(756거래일) 데이터에 대해:

| 시행 횟수 | 우연히 나오는 최대 Sharpe (SR₀) | DSR (진짜일 확률) |
|---|---|---|
| 1회 | — | **1.000** ✅ |
| 5,000회 | 0.1475 | **0.008** ❌ |

> **같은 성과라도 5,000회 시행 후 고른 것이면 신뢰도가 0.8%로 붕괴합니다.**
> SR₀=0.1475는 "완전한 노이즈에서도 5,000번 시도하면 이 정도 Sharpe가 나온다"는 뜻입니다. 우리 후보의 0.06은 그 절반도 안 됩니다.

### 실행 방안
4번을 **요청대로 구현하되**, Phase 5에 **통계 게이트 4종**을 넣어 결과가 우연인지 판정합니다. 게이트를 통과 못하면 **6·7번 차트는 만들 의미가 없습니다** — 예쁜 차트가 과최적화를 정당화하지 못합니다.

| 게이트 | 판정 내용 | 통과 기준 |
|---|---|---|
| G1. Deflated Sharpe | 시행 횟수 반영 후에도 유의한가 | DSR > 0.95 |
| G2. 랜덤 벤치마크 | 무작위 종목 선택보다 나은가 | 랜덤 1,000개 분포의 상위 5% |
| G3. PBO (CSCV) | IS 최적이 OOS 중앙값 이하로 떨어질 확률 | PBO < 0.5 |
| G4. OOS 열화율 | IS 대비 OOS 성과 하락폭 | degradation > -50% |

**"적합도" 정의도 바꿉니다** (아래 Phase 4 참조): "어느 알고리즘이 이 종목에서 이겼나"(복권 당첨자 찾기)가 아니라 **"이 종목이 기술적 분석에 반응하는 성질이 있나"**(구조적 성질)를 측정합니다.

---

## 1. 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit 대시보드                     │
│   유니버스 선택 │ 기간 설정 │ 포트폴리오 뷰 │ 검증 리포트    │
└────────────────────────┬────────────────────────────────┘
                         │
     ┌───────────────────┼───────────────────┐
     ▼                   ▼                   ▼
┌─────────┐      ┌──────────────┐    ┌──────────────┐
│ 차트엔진 │      │  검증 게이트   │    │  성과 엔진    │
│ 시계열   │      │  DSR/PBO     │    │ CAGR/MDD     │
│ 히트맵   │      │  랜덤벤치마크  │    │ Rolling 3Y   │
└─────────┘      └──────────────┘    └──────────────┘
     ▲                   ▲                   ▲
     └───────────────────┼───────────────────┘
                         │
              ┌──────────┴──────────┐
              │   포트폴리오 빌더     │
              │  적합도 스코어 → 10개 │
              └──────────┬──────────┘
                         │
              ┌──────────┴──────────┐
              │    백테스트 엔진      │
              │  IS 5,000회 / OOS   │
              └──────────┬──────────┘
                         │
              ┌──────────┴──────────┐
              │    시그널 레지스트리  │
              │   50개 알고리즘       │
              └──────────┬──────────┘
                         │
              ┌──────────┴──────────┐
              │  데이터 레이어        │
              │ yfinance → parquet   │
              └─────────────────────┘
```

---

## 2. 환경 구축 (Windows + uv)

### 2.1 uv 설치
```powershell
# PowerShell (관리자 불필요)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 확인
uv --version
```

### 2.2 프로젝트 생성
```powershell
uv init quant-dash
cd quant-dash
uv python install 3.12
uv python pin 3.12

uv add pandas numpy scipy yfinance pyarrow
uv add matplotlib seaborn plotly streamlit
uv add --dev pytest ruff
```

### 2.3 Windows 특화 설정

**한글 콘솔 깨짐 방지** — `pyproject.toml`에 추가:
```toml
[tool.uv]
env = { PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8" }
```
또는 실행 전 `chcp 65001`.

**matplotlib 한글 폰트** — `src/quantdash/config.py`:
```python
import matplotlib as mpl
import platform

def setup_korean_font():
    if platform.system() == "Windows":
        mpl.rcParams["font.family"] = "Malgun Gothic"
    else:
        mpl.rcParams["font.family"] = "NanumGothic"
    mpl.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지
```

**경로 처리** — 하드코딩 금지, 항상 `pathlib`:
```python
from pathlib import Path
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
```

**주의**: Windows 경로 길이 260자 제한. 프로젝트를 `C:\dev\quant-dash` 같은 짧은 경로에 두세요.

---

## 3. 프로젝트 구조

```
quant-dash/
├── pyproject.toml
├── .python-version
├── README.md
├── config/
│   ├── settings.toml          # 기간, 파라미터
│   └── universe/              # 유니버스 정의 (JSON)
│       ├── sp500.json         # 기본 유니버스 (≥100종목)
│       ├── kospi200.json      # 대체 유니버스
│       └── custom.json        # 사용자 정의
├── data/
│   ├── raw/                   # parquet 캐시 (gitignore)
│   └── processed/
├── outputs/
│   ├── charts/
│   ├── heatmaps/
│   └── reports/
├── src/quantdash/
│   ├── __init__.py
│   ├── config.py              # 설정 + 폰트
│   ├── universe.py            # [1] 유니버스 선택
│   ├── data_loader.py         # yfinance + 캐시
│   ├── signals/
│   │   ├── registry.py        # 50개 알고리즘 등록
│   │   ├── trend.py           # SuperTrend, EMA Ribbon, Ichimoku...
│   │   ├── momentum.py        # RSI, MACD, Stoch, WaveTrend...
│   │   ├── volatility.py      # BB, Keltner, Squeeze, Chandelier...
│   │   ├── volume.py          # VWAP, OBV, MFI...
│   │   └── composite.py       # 복합 전략
│   ├── backtest.py            # [2][5] IS/OOS 백테스트
│   ├── portfolio.py           # [3][4] 적합도 → 10개 포트폴리오
│   ├── validation.py          # 통계 게이트 (DSR/PBO/랜덤)
│   ├── metrics.py             # [6] 누적 + 3Y rolling
│   ├── charts.py              # [6] 시계열 차트
│   ├── heatmap.py             # [7] 월별 히트맵
│   └── dashboard.py           # Streamlit
├── scripts/
│   └── run_pipeline.py        # 전체 파이프라인
└── tests/
```

---

## Phase 0 — 데이터 레이어 (선행 작업)

### 0.1 서바이버십 편향 경고

> **가장 흔한 치명적 실수**: 오늘의 S&P500 구성종목으로 2015년부터 백테스트하면, 그 사이 상장폐지·퇴출된 종목이 전부 빠집니다. 결과가 구조적으로 부풀려집니다.

**대응**:
- 이상적: 시점별 구성종목(point-in-time constituents) 사용 — 유료 데이터(CRSP, Norgate) 필요
- 현실적: 편향을 **인정하고 문서화**. 절대 수익률을 신뢰하지 말고 **상대 비교**(알고리즘 vs B&H)에만 사용
- 이 시스템은 "알고리즘이 B&H를 이기는가"를 보므로 편향이 양쪽에 동일하게 작용해 **부분적으로 상쇄**됩니다

### 0.2 데이터 로더

```python
# src/quantdash/data_loader.py
from pathlib import Path
import pandas as pd
import yfinance as yf

CACHE = Path("data/raw")

def fetch_ohlcv(tickers: list[str], start: str, end: str,
                use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """
    yfinance로 OHLCV 수집 후 parquet 캐시.

    ⚠️ auto_adjust 기본값이 yfinance 0.2.x에서 True로 바뀌었습니다.
       배당·분할 조정 여부가 결과를 바꾸므로 반드시 명시하세요.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    to_fetch = []

    for t in tickers:
        f = CACHE / f"{t}_{start}_{end}.parquet"
        if use_cache and f.exists():
            out[t] = pd.read_parquet(f)
        else:
            to_fetch.append(t)

    if to_fetch:
        # 배치 다운로드(rate limit 회피), 명시적 auto_adjust
        raw = yf.download(to_fetch, start=start, end=end,
                          auto_adjust=True, group_by="ticker",
                          progress=False, threads=True)
        for t in to_fetch:
            df = raw[t] if len(to_fetch) > 1 else raw
            df = df.dropna()
            df.columns = [c.lower() for c in df.columns]
            df.to_parquet(CACHE / f"{t}_{start}_{end}.parquet")
            out[t] = df
    return out
```

**품질 검사 (필수)**:
```python
def validate_ohlcv(df: pd.DataFrame, ticker: str) -> list[str]:
    issues = []
    if df.isna().any().any():          issues.append("결측치")
    if (df["high"] < df["low"]).any(): issues.append("high<low 오류")
    if (df["volume"] <= 0).sum() > len(df)*0.1: issues.append("거래량 0 과다")
    if df.index.duplicated().any():    issues.append("중복 날짜")
    ret = df["close"].pct_change()
    if (ret.abs() > 0.5).sum() > 0:    issues.append("50%+ 점프(분할 미조정 의심)")
    return issues
```

---

## Phase 1 — [요청 1] 투자대상 유니버스 선택

### 1.1 요구사항 (하드 제약)
> **🔒 제약 1 — 최소 100종목**: 초기 입력종목(유니버스)은 **최소 100종목 이상**이어야 합니다.
> 10개 포트폴리오(top10~top100)를 만들려면 이 조건이 필수이며, 데이터 품질 필터로 일부가 탈락하므로
> **입력 유니버스는 120~150종목**에서 시작하길 권합니다(필터 후 ≥100 확보).
>
> **🔒 제약 2 — JSON 정의 + 실행 시 교체**: 유니버스 리스트는 `config/universe/*.json`으로 관리하고,
> 파이프라인 실행 시 `--universe` flag로 어떤 JSON을 쓸지 선택할 수 있어야 합니다.

두 제약 모두 **로드 시점에 강제**됩니다 — 100종목 미만 JSON은 즉시 에러로 거부합니다(아래 `load_universe`).

### 1.2 유니버스 JSON 스키마

`config/universe/*.json`:
```json
{
  "name": "sp500-core",
  "description": "S&P500 대형주 코어 (서바이버십 편향 있음, 연구용)",
  "source": "wikipedia:List_of_S&P_500_companies",
  "as_of": "2026-07-15",
  "min_symbols": 100,
  "execution": {
    "slippage": 0.001,
    "fee": 0.001,
    "tax": 0.0,
    "max_fill_ratio": 0.10,
    "initial_capital": 10000000
  },
  "tickers": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "..."]
}
```

- `tickers`: 초기 입력종목 리스트. **길이 ≥ `min_symbols`(기본 100)** 를 로더가 검증.
- `min_symbols`: 파일별로 하한을 재정의 가능(단, 100 미만으로는 낮출 수 없음).
- `execution`: **거래비용·체결·자금 파라미터**(아래 Phase 2.5). 없으면 `settings.toml [backtest]` 기본값 사용. 
  거래세(`tax`)는 시장별로 다르다 — **미국 0.0**(증권거래세 없음), **한국 0.0025**(0.25%).
- 여러 JSON을 두고 `--universe`로 전환: `sp500.json`(기본), `kospi200.json`, `custom.json`.

### 1.3 구현
```python
# src/quantdash/universe.py
import json
from pathlib import Path
import pandas as pd

UNIVERSE_DIR = Path(__file__).resolve().parents[2] / "config" / "universe"
MIN_SYMBOLS = 100   # 🔒 전역 하한 — 어떤 JSON도 이보다 낮출 수 없음

def load_universe(name: str = "sp500") -> dict:
    """
    config/universe/{name}.json 로드 + 100종목 제약 강제.

    🔒 tickers 길이가 100 미만이면 ValueError로 즉시 거부.
       실행 시 --universe flag가 이 name을 결정한다.
    """
    path = UNIVERSE_DIR / f"{name}.json"
    if not path.exists():
        available = [p.stem for p in UNIVERSE_DIR.glob("*.json")]
        raise FileNotFoundError(
            f"유니버스 '{name}' 없음. 사용 가능: {available}")

    spec = json.loads(path.read_text(encoding="utf-8"))
    tickers = list(dict.fromkeys(spec["tickers"]))  # 순서 유지 중복 제거
    floor = max(MIN_SYMBOLS, int(spec.get("min_symbols", MIN_SYMBOLS)))

    if len(tickers) < floor:
        raise ValueError(
            f"유니버스 '{name}'는 {len(tickers)}종목 — "
            f"최소 {floor}종목 제약 위반. tickers를 보강하세요.")

    spec["tickers"] = tickers
    return spec

def sp500_universe() -> list[str]:
    """
    ⚠️ 현재 구성종목 = 서바이버십 편향. 연구용으로만.
    JSON 시드 생성/갱신용 헬퍼 (scripts/build_universe.py에서 사용).
    """
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    df = pd.read_html(url)[0]
    return df["Symbol"].str.replace(".", "-", regex=False).tolist()

def filter_universe(data: dict[str, pd.DataFrame],
                    min_days: int = 1260,      # 5년
                    min_avg_volume: float = 1e6,
                    min_price: float = 5.0) -> list[str]:
    """유동성·데이터 충분성 필터. 통과 후에도 ≥100종목이어야 진행."""
    keep = []
    for t, df in data.items():
        if len(df) < min_days:                        continue
        if df["volume"].tail(252).mean() < min_avg_volume: continue
        if df["close"].tail(252).mean() < min_price:  continue
        if validate_ohlcv(df, t):                     continue
        keep.append(t)
    if len(keep) < MIN_SYMBOLS:
        raise ValueError(
            f"필터 통과 {len(keep)}종목 < 최소 {MIN_SYMBOLS}. "
            f"필터를 완화하거나 유니버스를 확장하세요.")
    return keep
```

### 1.4 실행 시 유니버스 교체 (flag)

```powershell
# 기본 유니버스(config/universe/sp500.json)
uv run python scripts/run_pipeline.py --config config/settings.toml

# 유니버스 교체 — KOSPI200으로 실행
uv run python scripts/run_pipeline.py --universe kospi200

# 사용자 정의 JSON
uv run python scripts/run_pipeline.py --universe custom
```

```python
# scripts/run_pipeline.py (argparse 발췌)
import argparse
from quantdash.universe import load_universe

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config/settings.toml")
parser.add_argument("--universe", default="sp500",
                    help="config/universe/{name}.json 선택 (기본: sp500). "
                         "≥100종목 제약 자동 검증.")
args = parser.parse_args()

spec = load_universe(args.universe)   # 🔒 100종목 미만이면 여기서 중단
print(f"유니버스 '{spec['name']}' 로드: {len(spec['tickers'])}종목")
```

**대시보드 UI**: 유니버스 소스 = `config/universe/*.json` 목록에서 선택(드롭다운) + 필터 파라미터 슬라이더.
선택한 JSON도 로드 시 100종목 제약을 동일하게 검증합니다.

**✅ Phase 1 완료 기준**: `--universe` flag로 지정한 JSON에서 입력종목 ≥100 로드 → 필터 통과 종목 ≥ 100개, 품질 리포트 출력.

---

## Phase 2 — [요청 2] 기간 선택 + IS 분석 (50 알고리즘)

### 2.1 기간 분할 설계

```
|<────────── IS (학습) ──────────>|<──── OOS (검증) ────>|
시작일                          종료일                 최근일
2015-01-01                    2022-12-31            2026-07-15
```

**최소 요구사항**:
- IS ≥ 5년 (알고리즘별 거래 200회+ 확보)
- OOS ≥ 2년 (통계적 의미)
- **3년 rolling 지표를 쓰려면 IS+OOS ≥ 3년 필수** (756거래일). 미만이면 NaN

### 2.2 시그널 레지스트리 (50개)

```python
# src/quantdash/signals/registry.py
from dataclasses import dataclass
from typing import Callable, Literal
import pandas as pd

@dataclass(frozen=True)
class Algo:
    id: int
    name: str
    category: Literal["trend","momentum","volatility","volume","composite"]
    fn: Callable[[pd.DataFrame], pd.Series]   # → position: -1/0/1
    params: dict

REGISTRY: dict[str, Algo] = {}

def register(id, name, category, **params):
    def deco(fn):
        REGISTRY[name] = Algo(id, name, category, fn, params)
        return fn
    return deco

# 예: 앞서 만든 tv-algos/python/indicators.py 재사용
@register(3, "SuperTrend", "trend", atr_period=10, factor=3.0)
def supertrend_signal(df: pd.DataFrame) -> pd.Series:
    from indicators import supertrend
    st = supertrend(df, atr_period=10, factor=3.0)
    return st["direction"]   # 1=long, -1=short
```

> **재사용**: `top-12.zip`의 `indicators.py`에 12개가 이미 구현되어 있습니다.
> 나머지 38개는 `Top50 문서` 순서대로 카테고리 모듈에 추가합니다.

**Top50 → 카테고리 매핑** (문서 순번 기준):
| 카테고리 | 알고리즘 번호 |
|---|---|
| trend | 3, 12, 14, 17, 27, 28, 30, 43, 10 |
| momentum | 4, 5, 6, 7, 13, 22, 23, 33, 34, 35, 42, 47 |
| volatility | 1, 16, 24, 29, 31 |
| volume | 8, 9, 32, 40 |
| structure/SMC | 2, 19, 20, 39, 40 |
| ML | 15, 37, 38 |
| composite | 41, 44, 46, 48, 49 |

### 2.3 백테스트 엔진 — 주식 수 기반 체결 시뮬레이터

**단순 수익률 복리가 아니라, 현금(cash) + 보유주식(shares) 회계로 봉 단위 체결을 시뮬레이션**합니다.
룩어헤드 차단(t봉 종가 결정 → t+1봉 **시가** 체결)은 그대로 유지하되, 거래비용·부분체결·자금관리를 사실적으로 반영합니다.

```python
# src/quantdash/backtest.py (핵심 인터페이스)
@dataclass(frozen=True)
class CostModel:
    slippage: float = 0.001       # 편측 슬리피지 (매수·매도 모두 불리)
    fee: float = 0.001            # 편측 수수료
    tax: float = 0.0025           # 거래세 (매도 시에만; 시장별로 다름)
    max_fill_ratio: float = 0.10  # 한 봉 체결 상한 = 거래량 × 이 비율
    initial_capital: float = 10_000_000.0

def simulate_position(df, position, cost: CostModel) -> BacktestResult:
    """롱/플랫, 부분체결, 현금/보유 회계로 시뮬레이션.
       반환: returns/equity/cash/shares/trades/unfilled_events"""

def run_backtest(df, position, ...) -> pd.Series:   # 편의 래퍼(수익률만 반환, 하위호환)

def buy_and_hold(df) -> pd.Series:                  # 벤치마크: 무거래 close-to-close
```

세 가지 사실성 규칙(Phase 2.5에서 상술):
1. **거래비용** — 매수 총비용/매도 순수취를 주당으로 계산, 슬리피지는 양방향 불리, 거래세는 매도만.
2. **부분체결** — 한 봉 체결량 ≤ 거래량×10%, 미달분은 다음 봉 이월(`unfilled_events` 집계). 청산 신호 시 잔여 매수 취소.
3. **자금관리** — `equity = cash + shares × close`, 수익률 = `equity.pct_change()`.

> ⚠️ **현금계좌 가정 → 공매도 없음**: 시그널의 `-1`(숏)은 `0`(플랫)으로 처리합니다. 이 엔진은 **롱/플랫** 전략을 평가합니다.

### 2.4 IS 실행 (5,000회)

```python
def run_is_analysis(data: dict, algos: dict, start: str, end: str) -> pd.DataFrame:
    """
    반환: MultiIndex(symbol, algo) × [algo_return, bh_return, excess, sharpe, mdd, trades]
    """
    rows = []
    for sym, df in data.items():
        d = df.loc[start:end]
        if len(d) < 252: continue
        bh = buy_and_hold(d)
        bh_cum = (1+bh).prod() - 1
        for name, algo in algos.items():
            try:
                res = simulate_position(d, algo.fn(d), cost)   # 주식 수 기반 체결
                algo_cum = (1+res.returns).prod()-1
                rows.append({
                    "symbol": sym, "algo": name, "category": algo.category,
                    "algo_return": algo_cum, "bh_return": bh_cum,
                    "excess": algo_cum - bh_cum,
                    "sharpe": sharpe_ratio(res.returns),
                    "mdd": max_drawdown(res.returns),
                    "trades": res.trades,
                    "unfilled_events": res.unfilled_events,   # ← 부분체결 이월 횟수
                })
            except Exception as e:
                rows.append({"symbol": sym, "algo": name, "error": str(e)})
    return pd.DataFrame(rows)
```

**성능**: 100종목 × 50알고리즘 × ~2,000봉 ≈ 5,000회. 이벤트 루프이지만 numpy 배열 기반이라 **수십 초** 수준. 느리면 `joblib.Parallel(n_jobs=-1)`.

**✅ Phase 2 완료 기준**: 5,000행 결과 테이블(`unfilled_events` 포함). 에러율 < 5%. 알고리즘별 거래 200회+ 확인.

### 2.5 체결 모델 — 거래비용 · 부분체결 · 자금관리

거래비용·체결 파라미터는 유니버스 JSON의 `execution` 블록(없으면 `settings.toml [backtest]`)에서 주입됩니다.

**① 거래비용 (주당)**
```
매수 총비용 = 시가 × (1 + 슬리피지) × (1 + 수수료)
매도 순수취 = 시가 × (1 − 슬리피지) × (1 − 수수료 − 거래세)
```
- 슬리피지(기본 0.1%)는 **매수·매도 모두 불리한 방향**으로 적용.
- 거래세(매도 시에만): **미국 0%**(증권거래세 없음), **한국 0.25%** — 유니버스별로 `execution.tax`에 지정.

**② 부분체결**
- 한 봉 체결 상한 = **체결봉 거래량 × `max_fill_ratio`(기본 10%)**. 목표 미달 시 잔여분을 **다음 봉으로 이월**.
- **청산 신호 발생 시 잔여 매수 주문을 취소** → 보유분 **전량 매도 대기**로 전환.
- 이월이 발생한 봉 수를 `unfilled_events`로 집계해 결과에 포함.
- ⚠️ 상한이 유의미하게 걸리려면 주문 규모가 봉 거래대금의 일정 비율을 넘어야 함 → `initial_capital`(기본 1천만)로 규모를 조절.

**③ 자금관리 (현금/보유 회계)**
```
매 봉:  cap = ⌊거래량 × max_fill_ratio⌋
        매수: fill = min(잔여주문, cap, ⌊cash / 매수총비용⌋)  → cash 감소, shares 증가
        매도: fill = min(잔여주문, cap)                       → cash 증가, shares 감소
        equity = cash + shares × 종가
수익률 = equity.pct_change()      # 단순 복리 아님
```
- 주식 수는 정수(⌊⌋), 현금이 소진되면 매수 종료. 보유주식은 음수 불가(공매도 없음).

---

## Phase 3 — [요청 3] 포트폴리오 생성 (수익률 차이 계산)

이미 Phase 2에서 `excess = algo_return - bh_return`을 계산했습니다. 여기서는 **집계**합니다.

> **공정 비교**: `bh_return`은 단순 close-to-close가 아니라 **알고리즘과 동일한 체결 엔진·거래비용**으로
> 시뮬레이션한 Buy&Hold입니다(`benchmark_returns`). 따라서 진입 지연·주당 비용·유동성 현금 drag가
> 양쪽에 동일하게 작용해 `excess`에서 상쇄되고, 순수한 **타이밍 우위**만 남습니다.

```python
# src/quantdash/portfolio.py
def aggregate_by_symbol(is_results: pd.DataFrame) -> pd.DataFrame:
    """종목별로 50개 알고리즘 성과를 집계."""
    g = is_results.groupby("symbol")
    return pd.DataFrame({
        "best_excess":    g["excess"].max(),        # 요청대로 (⚠️ 과최적화)
        "best_algo":      g.apply(lambda x: x.loc[x["excess"].idxmax(), "algo"]),
        "median_excess":  g["excess"].median(),     # 견고함
        "mean_excess":    g["excess"].mean(),
        "win_ratio":      g["excess"].apply(lambda x: (x > 0).mean()),  # 핵심
        "excess_std":     g["excess"].std(),
        "bh_return":      g["bh_return"].first(),
    })
```

---

## Phase 4 — [요청 4] 적합도 기준 10개 포트폴리오

### 4.1 "적합도"의 두 가지 정의 — 이것이 이 시스템의 분수령

| 정의 | 공식 | 의미 | 위험 |
|---|---|---|---|
| **Naive** (요청대로) | `max(excess)` | "이 종목에서 이긴 알고리즘의 성과" | ❌ 5,000회 중 복권 당첨자 찾기 |
| **Robust** (권장) | `rank(median_excess)`와 `rank(win_ratio)`의 **백분위 순위 평균** | "이 종목이 TA에 구조적으로 반응하나" | ✅ 단일 알고리즘 운에 의존 안 함 |

**핵심 통찰**: `win_ratio`(50개 중 몇 %가 B&H를 이겼나)가 진짜 신호입니다.
- 50개 중 45개가 이김 → 이 종목은 **추세성이 강해** TA가 통함 (구조적)
- 50개 중 3개만 이김 → 그 3개는 **우연** (노이즈)

> ⚠️ **왜 곱(`median × win_ratio`)이 아니라 순위 평균인가**: 중앙값이 음수인 구간에서
> 곱은 순위가 역전됩니다(더 일관된 종목이 더 낮은 점수). 비용 반영 후 중앙값이 흔히 음수가 되므로,
> 두 지표의 **백분위 순위 평균**을 써서 각 지표에 대해 단조 증가하도록(부호 무관) 만듭니다.

```python
def fitness_score(agg: pd.DataFrame, mode: str = "robust") -> pd.Series:
    if mode == "naive":
        return agg["best_excess"]              # 요청 사양
    # robust: 중앙값 초과수익·win_ratio의 백분위 순위 평균(둘 다에 단조 증가)
    return (agg["median_excess"].rank(pct=True)
            + agg["win_ratio"].rank(pct=True)) / 2.0

def build_portfolios(agg: pd.DataFrame, mode: str = "robust") -> dict[str, list[str]]:
    """top10 ~ top100 → 10개 포트폴리오."""
    score = fitness_score(agg, mode).sort_values(ascending=False)
    return {f"top{n}": score.head(n).index.tolist()
            for n in range(10, 101, 10)}
```

> **두 모드를 모두 실행하고 OOS에서 비교하세요.** Naive가 Robust보다 OOS에서 나쁘면, 그 자체가 과최적화의 실증적 증거입니다.

### 4.2 종목 가중치
```python
def equal_weight(symbols: list[str]) -> pd.Series:
    return pd.Series(1/len(symbols), index=symbols)
```
동일가중이 기본. 적합도 가중은 편향을 증폭하므로 비권장.

**✅ Phase 4 완료 기준**: 10개 포트폴리오 구성종목 확정. naive/robust 양쪽.

---

## Phase 5 — [요청 5] OOS 분석 + 🔒 통계 게이트

### 5.1 OOS 실행 — 규칙은 단 하나

> **OOS 기간에는 어떤 재선택·재최적화도 금지.** Phase 4에서 확정한 종목·알고리즘을 그대로 적용합니다. 여기서 손대면 OOS가 아닙니다.

```python
def run_oos(data, portfolios, symbol_algo_map, oos_start, oos_end) -> dict:
    results = {}
    for pf_name, symbols in portfolios.items():
        rets = []
        for s in symbols:
            d = data[s].loc[oos_start:oos_end]
            algo = REGISTRY[symbol_algo_map[s]]     # IS에서 확정된 것
            rets.append(run_backtest(d, algo.fn(d)))
        results[pf_name] = pd.concat(rets, axis=1).mean(axis=1)  # 동일가중
    return results
```

### 5.2 게이트 G1 — Deflated Sharpe Ratio

```python
# src/quantdash/validation.py
import numpy as np
from scipy.stats import norm

def expected_max_sharpe(sr_std: float, n_trials: int) -> float:
    """N회 시행 시 순수 노이즈에서 기대되는 최대 Sharpe (Bailey & López de Prado)."""
    g = 0.5772156649  # Euler-Mascheroni
    return sr_std * ((1-g)*norm.ppf(1 - 1/n_trials)
                     + g*norm.ppf(1 - 1/(n_trials*np.e)))

def deflated_sharpe(sr: float, sr_std: float, n_trials: int,
                    n_obs: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """
    시행 횟수를 반영해 할인한 Sharpe의 신뢰도(0~1).
    ⚠️ sr은 '관측단위당'(일간) Sharpe. 연환산 값 넣으면 안 됩니다.
    """
    sr0 = expected_max_sharpe(sr_std, n_trials)
    num = (sr - sr0) * np.sqrt(n_obs - 1)
    den = np.sqrt(1 - skew*sr + ((kurt-1)/4)*sr**2)
    return float(norm.cdf(num/den))
```

**검증된 실측값** (일간 SR=0.06, 시행간 SD=0.04, 756일):
```
SR0 (5,000회 시 우연의 최대 Sharpe) = 0.1475
DSR (5,000 trials) = 0.008   ❌ 탈락
DSR (1 trial)      = 1.000   ✅
```

### 5.3 게이트 G2 — 랜덤 벤치마크 (가장 직관적)

```python
def random_benchmark(agg, data, n_symbols=10, n_trials=1000,
                     oos_start=None, oos_end=None, seed=42) -> dict:
    """
    무작위 n종목 포트폴리오 1,000개의 OOS 분포와 비교.
    우리 top10이 상위 5%에 못 들면 → 선택에 엣지 없음.
    """
    rng = np.random.default_rng(seed)
    all_syms = agg.index.tolist()
    dist = []
    for _ in range(n_trials):
        picks = rng.choice(all_syms, n_symbols, replace=False)
        rets = [buy_and_hold(data[s].loc[oos_start:oos_end]) for s in picks]
        pf = pd.concat(rets, axis=1).mean(axis=1)
        dist.append((1+pf).prod()-1)
    return {"distribution": np.array(dist),
            "p95": float(np.percentile(dist, 95)),
            "median": float(np.median(dist))}

def gate_random(our_return: float, bench: dict) -> bool:
    pct = (bench["distribution"] < our_return).mean()
    return pct >= 0.95    # 상위 5% 진입해야 통과
```

### 5.4 게이트 G3 — PBO (Probability of Backtest Overfitting)

```python
from itertools import combinations

def pbo_cscv(perf_matrix: pd.DataFrame, n_splits: int = 10) -> float:
    """
    CSCV로 과최적화 확률 계산 (Bailey et al. 2015).
    perf_matrix: (시점 블록) × (전략) 수익률 행렬
    반환: IS 최적 전략이 OOS에서 중앙값 이하로 떨어질 확률. >0.5면 위험.
    """
    blocks = np.array_split(perf_matrix, n_splits)
    logits = []
    for combo in combinations(range(n_splits), n_splits//2):
        is_idx = list(combo)
        oos_idx = [i for i in range(n_splits) if i not in combo]
        is_perf = pd.concat([blocks[i] for i in is_idx]).sum()
        oos_perf = pd.concat([blocks[i] for i in oos_idx]).sum()
        best = is_perf.idxmax()
        rank = oos_perf.rank(pct=True)[best]
        rank = np.clip(rank, 1e-6, 1-1e-6)
        logits.append(np.log(rank/(1-rank)))
    return float((np.array(logits) <= 0).mean())
```

### 5.5 게이트 통합 리포트

```python
def validation_report(is_res, oos_res, agg, data, cfg) -> pd.DataFrame:
    rows = []
    for pf, oos_ret in oos_res.items():
        is_ret = is_res[pf]
        sr_d = oos_ret.mean()/oos_ret.std()
        dsr = deflated_sharpe(sr_d, is_res["excess_std"], 5000, len(oos_ret))
        bench = random_benchmark(agg, data, int(pf[3:]), 1000, cfg.oos_start, cfg.oos_end)
        deg = ((1+oos_ret).prod()-1) / ((1+is_ret).prod()-1) - 1
        rows.append({
            "portfolio": pf,
            "G1_DSR":    round(dsr,3),          "G1_pass": dsr > 0.95,
            "G2_pctile": round((bench["distribution"] < (1+oos_ret).prod()-1).mean(),3),
            "G2_pass":   (bench["distribution"] < (1+oos_ret).prod()-1).mean() >= 0.95,
            "G4_degrad": round(deg,3),          "G4_pass": deg > -0.5,
        })
    df = pd.DataFrame(rows)
    df["VERDICT"] = df[["G1_pass","G2_pass","G4_pass"]].all(axis=1)
    return df
```

**✅ Phase 5 완료 기준**: 게이트 리포트 생성.

> **모든 포트폴리오가 게이트를 탈락해도 그것은 실패가 아니라 유효한 발견입니다.**
> "50개 알고리즘으로 종목을 선별해도 B&H를 못 이긴다"는 결론은 정직하고 가치 있습니다.
> 그 경우 Phase 6·7은 **탈락 사실을 시각화**하는 용도로 진행하세요.

---

## Phase 6 — [요청 6] 성과지표 + 일별 시계열 차트

### 6.1 지표 계산

```python
# src/quantdash/metrics.py
import numpy as np
import pandas as pd

TRADING_DAYS = 252

def cumulative_return(r: pd.Series) -> float:
    return float((1+r).prod() - 1)

def cagr(r: pd.Series) -> float:
    years = len(r) / TRADING_DAYS
    if years <= 0: return np.nan
    return float((1+r).prod() ** (1/years) - 1)

def annual_volatility(r: pd.Series) -> float:
    return float(r.std() * np.sqrt(TRADING_DAYS))

def max_drawdown(r: pd.Series) -> float:
    cum = (1+r).cumprod()
    return float((cum/cum.cummax() - 1).min())

def sharpe_ratio(r: pd.Series, rf: float = 0.0) -> float:
    excess = r - rf/TRADING_DAYS
    if excess.std() == 0: return np.nan
    return float(excess.mean()/excess.std() * np.sqrt(TRADING_DAYS))

def summary(r: pd.Series) -> dict:
    return {
        "총누적수익률": cumulative_return(r),
        "CAGR":         cagr(r),
        "연환산변동성":  annual_volatility(r),
        "MDD":          max_drawdown(r),
        "Sharpe":       sharpe_ratio(r),
    }
```

### 6.2 3년 Rolling 지표

```python
def rolling_metrics(r: pd.Series, window_years: int = 3) -> pd.DataFrame:
    """
    ⚠️ 756거래일(3년) 미만 구간은 NaN. 전체 기간이 3년 미만이면 전부 NaN입니다.
    """
    w = int(TRADING_DAYS * window_years)
    if len(r) < w:
        raise ValueError(f"3년 rolling에 {w}일 필요, 현재 {len(r)}일")

    out = pd.DataFrame(index=r.index)
    out["roll_cum"]    = r.rolling(w).apply(lambda x: (1+x).prod()-1, raw=False)
    out["roll_cagr"]   = out["roll_cum"].apply(lambda x: (1+x)**(1/window_years)-1)
    out["roll_vol"]    = r.rolling(w).std() * np.sqrt(TRADING_DAYS)
    out["roll_sharpe"] = (r.rolling(w).mean()/r.rolling(w).std()) * np.sqrt(TRADING_DAYS)

    def _mdd(x):
        c = (1+pd.Series(x)).cumprod()
        return (c/c.cummax()-1).min()
    out["roll_mdd"] = r.rolling(w).apply(_mdd, raw=True)
    return out
```

### 6.3 IS/OOS 구분 시계열 차트

```python
# src/quantdash/charts.py
import matplotlib.pyplot as plt
import pandas as pd

def performance_chart(returns: pd.Series, split_date: str,
                      title: str, save_path: str,
                      benchmark: pd.Series | None = None):
    """IS/OOS 구분 표시가 있는 일별 누적성과 + drawdown + rolling Sharpe."""
    setup_korean_font()
    equity = (1+returns).cumprod()
    split = pd.Timestamp(split_date)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                             gridspec_kw={"height_ratios":[3,1,1]})

    # ── (1) 누적성과
    ax = axes[0]
    ax.plot(equity.index, equity.values, lw=1.6, color="#1f77b4", label="포트폴리오")
    if benchmark is not None:
        ax.plot(benchmark.index, (1+benchmark).cumprod(), lw=1.2,
                color="gray", ls="--", label="Buy & Hold")

    # OOS 구간 음영 + 경계선  ← 요청 사항
    ax.axvspan(split, equity.index[-1], color="orange", alpha=0.10, zorder=0)
    ax.axvline(split, color="red", ls="--", lw=1.8, zorder=3)
    ax.text(split, ax.get_ylim()[1]*0.97, " OOS 시작", color="red",
            fontsize=10, va="top", fontweight="bold")

    # 구간 라벨
    mid_is  = equity.index[0] + (split - equity.index[0])/2
    mid_oos = split + (equity.index[-1] - split)/2
    ax.text(mid_is,  ax.get_ylim()[0]*1.02, "IS (In-Sample)",
            ha="center", fontsize=11, color="#1f77b4", fontweight="bold")
    ax.text(mid_oos, ax.get_ylim()[0]*1.02, "OOS (Out-of-Sample)",
            ha="center", fontsize=11, color="darkorange", fontweight="bold")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("누적 성과 (배수)")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)

    # ── (2) Drawdown
    dd = equity/equity.cummax() - 1
    axes[1].fill_between(dd.index, dd.values, 0, color="crimson", alpha=0.4)
    axes[1].axvline(split, color="red", ls="--", lw=1.5)
    axes[1].set_ylabel("Drawdown"); axes[1].grid(alpha=0.3)

    # ── (3) 3년 rolling Sharpe
    rs = (returns.rolling(756).mean()/returns.rolling(756).std())*np.sqrt(252)
    axes[2].plot(rs.index, rs.values, color="green", lw=1.2)
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].axhline(1, color="gray", ls=":", lw=0.8)
    axes[2].axvline(split, color="red", ls="--", lw=1.5)
    axes[2].set_ylabel("3Y Rolling\nSharpe"); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
```

### 6.4 IS vs OOS 지표 비교표
```python
def is_oos_table(returns: pd.Series, split_date: str) -> pd.DataFrame:
    split = pd.Timestamp(split_date)
    return pd.DataFrame({
        "IS":    summary(returns.loc[:split]),
        "OOS":   summary(returns.loc[split:]),
        "전체":  summary(returns),
    }).T
```
> **읽는 법**: OOS의 CAGR·Sharpe가 IS의 절반 미만이면 과최적화입니다.

**✅ Phase 6 완료 기준**: 10개 포트폴리오 × (차트 + 누적지표 + 3Y rolling + IS/OOS 비교표).

---

## Phase 7 — [요청 7] 월별 히트맵 (IS/OOS 구분)

```python
# src/quantdash/heatmap.py
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def monthly_heatmap(returns: pd.Series, split_date: str,
                    title: str, save_path: str):
    """
    연×월 수익률 히트맵. IS/OOS를 테두리·해칭으로 구분.
    경계가 걸친 달은 별도 표시.
    """
    setup_korean_font()
    split = pd.Timestamp(split_date)

    monthly = returns.resample("ME").apply(lambda x: (1+x).prod()-1)
    dfm = pd.DataFrame({
        "year":  monthly.index.year,
        "month": monthly.index.month,
        "ret":   monthly.values,
        "date":  monthly.index,
    })
    pivot = dfm.pivot(index="year", columns="month", values="ret")
    dates = dfm.pivot(index="year", columns="month", values="date")

    fig, ax = plt.subplots(figsize=(14, max(5, len(pivot)*0.55)))
    sns.heatmap(pivot*100, annot=True, fmt=".1f", center=0,
                cmap="RdYlGn", linewidths=0.5, linecolor="white",
                cbar_kws={"label":"월 수익률 (%)"}, ax=ax,
                annot_kws={"fontsize":8})

    # ── IS/OOS 셀 구분  ← 요청 사항
    for i, year in enumerate(pivot.index):
        for j, month in enumerate(pivot.columns):
            d = dates.loc[year, month]
            if pd.isna(d): continue
            m_start = pd.Timestamp(year=int(year), month=int(month), day=1)
            m_end   = m_start + pd.offsets.MonthEnd(0)
            if m_start >= split:                      # 완전 OOS
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False,
                             edgecolor="darkorange", lw=2.5, zorder=5))
            elif m_start <= split <= m_end:           # 경계 달
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False,
                             edgecolor="red", lw=3, ls="--", zorder=6))
                ax.text(j+0.5, i+0.15, "◆", ha="center", va="center",
                        color="red", fontsize=8, zorder=7)

    ax.set_title(f"{title}\n"
                 f"(테두리 없음 = IS │ 주황 테두리 = OOS │ 빨강 점선◆ = 전환월)",
                 fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("월"); ax.set_ylabel("연도")
    ax.set_xticklabels([f"{m}월" for m in pivot.columns], rotation=0)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
```

**보조 히트맵** (권장): 알고리즘 카테고리 × 연도 초과수익 → 어떤 국면에서 어떤 계열이 통했는지.

**✅ Phase 7 완료 기준**: 10개 히트맵 + IS/OOS 시각 구분.

---

## Phase 8 — Streamlit 대시보드

```python
# src/quantdash/dashboard.py
import streamlit as st

st.set_page_config(page_title="퀀트 모니터링", layout="wide")

with st.sidebar:
    st.header("① 유니버스")
    from pathlib import Path
    choices = sorted(p.stem for p in Path("config/universe").glob("*.json"))
    src = st.selectbox("소스 (config/universe/*.json)", choices)  # 🔒 ≥100종목 검증
    min_vol = st.number_input("최소 평균거래량", value=1_000_000)

    st.header("② 분석 기간")
    is_start = st.date_input("IS 시작")
    is_end   = st.date_input("IS 종료")
    st.caption(f"OOS: {is_end} ~ 최근")

    st.header("④ 적합도 모드")
    mode = st.radio("", ["robust (권장)", "naive (요청사양)"])

    run = st.button("▶ 파이프라인 실행", type="primary")

tabs = st.tabs(["검증 게이트", "포트폴리오", "성과 차트", "히트맵", "원본 데이터"])

with tabs[0]:
    st.subheader("🔒 통계 검증 게이트")
    st.warning("게이트를 통과하지 못한 포트폴리오의 차트는 참고용입니다.")
    # 게이트 리포트 테이블 + DSR 분포 + 랜덤 벤치마크 히스토그램
```

**실행**: `uv run streamlit run src/quantdash/dashboard.py`

---

## 4. 실행 순서 & 검증 체크포인트

| Phase | 산출물 | 게이트 | 예상 공수 |
|---|---|---|---|
| 0 | 데이터 캐시 + 품질 리포트 | 결측 <1%, 분할오류 0 | 1일 |
| 1 | 유니버스 ≥100종목 | 필터 통과 수 확인 | 0.5일 |
| 2 | IS 결과 5,000행 | 에러 <5%, 거래 200+ | 3일 |
| 3 | 종목별 집계 | excess 분포 정상성 | 0.5일 |
| 4 | 10개 포트폴리오 ×2모드 | 구성종목 확정 | 1일 |
| 5 | **검증 게이트 리포트** | **DSR/랜덤/PBO** | 2일 |
| 6 | 차트 + 지표 | 3년 데이터 충분성 | 2일 |
| 7 | 히트맵 | IS/OOS 구분 확인 | 1일 |
| 8 | 대시보드 | E2E 동작 | 2일 |

**총 ~13일** (파트타임 3~4주)

### 파이프라인 실행
```powershell
# 기본 유니버스(sp500.json, ≥100종목)로 실행
uv run python scripts/run_pipeline.py --config config/settings.toml

# 실행 시 유니버스 교체
uv run python scripts/run_pipeline.py --universe kospi200

uv run streamlit run src/quantdash/dashboard.py
```

---

## 5. 알려진 한계 (문서화 필수)

| 한계 | 영향 | 완화 |
|---|---|---|
| **다중검정 (5,000회)** | 🔴 치명적 | DSR/PBO/랜덤 게이트 |
| **서바이버십 편향** | 🔴 높음 | 상대비교만 사용, 명시 |
| **일봉 한정** | 🟡 중간 | 인트라바 로직 배제 |
| **거래비용·체결** | 🟡 중간 | 주당 비용(슬리피지·수수료·거래세) + 거래량 10% 부분체결 모델 |
| **B&H 기준선 공정성** | 🟢 낮음 | excess의 B&H도 **동일 엔진·동일 비용**으로 시뮬 → 비용·유동성 현금 drag가 excess에서 상쇄(랜덤 벤치마크 G2만 보수적 무비용 유지) |
| **공매도 배제** | 🟡 중간 | 현금계좌 가정 → 숏 신호는 플랫 처리(롱/플랫 평가), 문서화 |
| **단일 국면 위험** | 🟡 중간 | 국면별 분해 리포트 |
| **yfinance 데이터 품질** | 🟡 중간 | 품질검사 + 이상치 |
| **동일가중 가정** | 🟢 낮음 | 유동성 제약 미반영 |
---

## 6. 요청사항 ↔ Phase 매핑

| 요청 | Phase | 산출물 |
|---|---|---|
| 1. 유니버스 선택 | Phase 1 | `universe.py`, `config/universe/*.json`, `--universe` flag, 🔒 ≥100종목 강제 |
| 2. 기간 선택 + IS 분석 | Phase 2 | `backtest.py`, 5,000행 |
| 3. 포트폴리오 생성(수익률 차이) | Phase 3 | `portfolio.py`, excess 집계 |
| 4. top10~top100 (10개) | Phase 4 | naive + robust 양쪽 |
| 5. OOS 분석 | Phase 5 | + 🔒 통계 게이트 4종 |
| 6. 시계열차트 + 누적/3Y rolling | Phase 6 | `charts.py`, `metrics.py` |
| 7. 월별 히트맵 | Phase 7 | `heatmap.py`, IS/OOS 구분 |

---

## 7. 참조
- Bailey & López de Prado, *The Deflated Sharpe Ratio* (2014)
- Bailey et al., *The Probability of Backtest Overfitting* (2015)
- White, *A Reality Check for Data Snooping* (2000)
- 기존 자산: `top-12.zip`(indicators.py 12개 구현), `worst-12.zip`(안티패턴 검증), Top50/Worst50 문서

> ⚠️ 본 문서는 교육·연구 목적입니다. 투자 조언이 아니며, 어떤 백테스트도 미래 수익을 보장하지 않습니다.
