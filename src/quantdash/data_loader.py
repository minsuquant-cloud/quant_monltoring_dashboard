"""데이터 레이어 — yfinance 수집 + parquet 캐시 + 품질검사 + 오프라인 합성 폴백.

⚠️ 서바이버십 편향: 현재 구성종목으로 과거를 백테스트하므로 절대수익은 부풀려진다.
   이 시스템은 알고리즘 vs Buy&Hold의 *상대* 비교만 신뢰한다(편향이 양쪽에 동일 작용).

⚠️ auto_adjust: yfinance 0.2.x부터 기본 True. 배당·분할 조정 여부가 결과를 바꾸므로
   명시적으로 auto_adjust=True를 지정한다(캐시 파일명에도 조정 여부를 각인).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DIR

_COLS = ["open", "high", "low", "close", "volume"]


def validate_ohlcv(df: pd.DataFrame, ticker: str = "") -> list[str]:
    """OHLCV 정합성 검사. 문제 목록을 반환(빈 리스트 = 정상)."""
    issues: list[str] = []
    if df.empty:
        return ["빈 데이터"]
    if not set(_COLS).issubset(df.columns):
        return [f"컬럼 누락: {set(_COLS) - set(df.columns)}"]
    if df[_COLS].isna().any().any():
        issues.append("결측치")
    # 부동소수점 허용오차: auto_adjust(배당·분할 조정) 계산은 close가 high/low를
    # 기계입실론(≈1e-16) 수준으로 벗어나게 만들 수 있다. 실제 데이터 오류는 %대이므로
    # 가격 대비 1e-8 허용오차로 반올림 티끌만 흡수하고 진짜 오류는 그대로 잡는다.
    tol = df["close"].abs() * 1e-8
    if ((df["low"] - df["high"]) > tol).any():
        issues.append("high<low 오류")
    if ((df["close"] - df["high"]) > tol).any() or ((df["low"] - df["close"]) > tol).any():
        issues.append("close가 high/low 범위 밖")
    if (df["volume"] <= 0).sum() > len(df) * 0.1:
        issues.append("거래량 0 과다")
    if df.index.duplicated().any():
        issues.append("중복 날짜")
    if not df.index.is_monotonic_increasing:
        issues.append("날짜 비정렬")
    ret = df["close"].pct_change()
    if (ret.abs() > 0.5).sum() > 0:
        issues.append("50%+ 점프(분할 미조정 의심)")
    return issues


def _cache_path(ticker: str, start: str, end: str) -> Path:
    safe = ticker.replace("/", "_")
    return RAW_DIR / f"{safe}_{start}_{end}_adj.parquet"


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    keep = [c for c in _COLS if c in df.columns]
    df = df[keep].dropna()
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


def fetch_ohlcv(
    tickers: list[str],
    start: str,
    end: str,
    use_cache: bool = True,
    offline: bool = False,
    synthetic_seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """OHLCV 수집 후 parquet 캐시.

    offline=True 이면 네트워크 없이 결정론적 합성 데이터를 생성한다(재현 가능한 테스트/데모용).
    실패한 티커는 결과 dict에서 제외된다.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}

    if offline:
        for i, t in enumerate(tickers):
            out[t] = synthetic_ohlcv(t, start, end, seed=synthetic_seed + i)
        return out

    # 로컬 한국주식 데이터셋 우선 (상장폐지 종목 포함·네트워크 불필요).
    # 데이터셋 없는 PC에서는 has()가 전부 False → 기존 yfinance 경로 그대로.
    from . import local_kr

    remaining: list[str] = []
    for t in tickers:
        if local_kr.has(t):
            df = local_kr.load_ohlcv(t, start, end)
            if not df.empty:
                out[t] = df
                continue
        remaining.append(t)
    tickers = remaining

    to_fetch: list[str] = []
    for t in tickers:
        f = _cache_path(t, start, end)
        if use_cache and f.exists():
            out[t] = pd.read_parquet(f)
        else:
            to_fetch.append(t)

    if to_fetch:
        import yfinance as yf

        raw = yf.download(
            to_fetch,
            start=start,
            end=end,
            auto_adjust=True,  # 명시 — 배당·분할 조정
            group_by="ticker",
            progress=False,
            threads=True,
        )
        for t in to_fetch:
            try:
                df = raw[t] if len(to_fetch) > 1 else raw
                df = _clean(df)
                if df.empty:
                    continue
                df.to_parquet(_cache_path(t, start, end))
                out[t] = df
            except (KeyError, ValueError):
                continue
    return out


def synthetic_ohlcv(
    ticker: str, start: str, end: str, seed: int = 42
) -> pd.DataFrame:
    """결정론적 합성 OHLCV (오프라인 재현용).

    티커별로 서로 다른 드리프트·변동성·추세성을 부여해, 일부 종목은 추세추종에
    반응하고 일부는 노이즈가 되도록 설계한다(win_ratio 분포가 의미를 갖게 함).
    """
    idx = pd.bdate_range(start=start, end=end)
    n = len(idx)
    if n == 0:
        return pd.DataFrame(columns=_COLS)

    rng = np.random.default_rng(seed)
    # 티커 특성: 드리프트/변동성/추세 지속성(AR 계수)
    mu = rng.normal(0.0003, 0.0004)          # 일간 기대수익
    sigma = rng.uniform(0.008, 0.025)        # 일간 변동성
    phi = rng.uniform(-0.05, 0.25)           # 수익률 자기상관(양수=추세성)

    eps = rng.normal(0, sigma, n)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = mu + phi * r[i - 1] + eps[i]
    close = 50 * np.exp(np.cumsum(r))

    # OHLC 구성 (당일 고저 스프레드)
    spread = np.abs(rng.normal(0, sigma, n)) * close
    open_ = close * (1 + rng.normal(0, sigma * 0.3, n))
    high = np.maximum.reduce([open_, close]) + spread * 0.5
    low = np.minimum.reduce([open_, close]) - spread * 0.5
    vol = rng.integers(1_000_000, 8_000_000, n).astype(float)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )
    return df
