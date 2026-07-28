"""로컬 한국주식 데이터셋 백엔드 (D:\\data — FnGuide 12.5년 + _live 융합).

왜 필요한가
-----------
yfinance 유니버스는 '지금 살아남은 종목'뿐이라 서바이버십 편향이 있다
(data_loader 머리글의 경고가 그것). 이 백엔드는 상장폐지 종목까지 포함된
로컬 데이터셋을 읽어 그 편향을 제거한다 — 4,267종목 × 12.5년, 네트워크 불필요.

원칙: 레포끼리 import하지 않는다. 공용 데이터 루트(D:\\data)의 parquet 파일이
인터페이스다 (tech_dashboard·quant_lab과 같은 계약). 데이터셋이 없는 PC에서는
`available()=False`라 기존 yfinance 경로가 그대로 동작한다.

가격은 수정주가(auto_adjust=True와 동일 의미), 거래량은 pykrx 정의(정규장).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

_LIVE = Path(r"D:/data/_live")
_SNAP = Path(r"D:/data/_derived")
ROOT = Path(os.environ.get(
    "QUANT_DATA_DERIVED",
    _LIVE if (_LIVE / "price_adj_close.parquet").exists() else _SNAP))

_FIELDS = {"open": "price_adj_open", "high": "price_adj_high",
           "low": "price_adj_low", "close": "price_adj_close",
           "volume": "price_volume"}


def available() -> bool:
    return (ROOT / "price_adj_close.parquet").exists()


def strip_code(ticker: str) -> str:
    """'005930.KS' → '005930'. 접미사 없으면 6자리 패딩만."""
    return str(ticker).upper().replace(".KS", "").replace(".KQ", "").zfill(6)


@lru_cache(maxsize=8)
def _field(name: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / f"{_FIELDS[name]}.parquet")


def has(ticker: str) -> bool:
    return available() and strip_code(ticker) in _field("close").columns


@lru_cache(maxsize=1)
def _raw_close() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "price_close.parquet")


def raw_close_last(ticker: str) -> float:
    """최근 미수정 종가 — 저가주 판정용 (수정가는 과거 분할이 소급 반영돼 왜곡)."""
    code = strip_code(ticker)
    raw = _raw_close()
    if code not in raw.columns:
        return float("nan")
    s = raw[code].dropna()
    return float(s.iloc[-1]) if len(s) else float("nan")


def load_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """소문자 open/high/low/close/volume — data_loader `_COLS` 계약과 동일."""
    code = strip_code(ticker)
    out = {}
    for col in _FIELDS:
        f = _field(col)
        if code not in f.columns:
            return pd.DataFrame()
        out[col] = f[code]
    df = pd.DataFrame(out).loc[str(start):str(end)]
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0)
    return df
