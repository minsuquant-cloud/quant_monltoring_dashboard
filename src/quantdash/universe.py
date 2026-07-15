"""[요청 1] 투자대상 유니버스 선택.

🔒 제약 1 — 최소 100종목: 초기 입력종목(유니버스)은 100종목 이상이어야 한다.
   10개 포트폴리오(top10~top100)를 만들려면 필수이며, 로드 시점에 강제한다.
🔒 제약 2 — JSON 정의 + 실행 시 교체: 유니버스는 config/universe/*.json으로 관리하고
   실행 시 --universe flag로 선택한다.
"""

from __future__ import annotations

import json

import pandas as pd

from .config import UNIVERSE_DIR
from .data_loader import validate_ohlcv

MIN_SYMBOLS = 100  # 🔒 전역 하한 — 어떤 JSON도 이보다 낮출 수 없음


def available_universes() -> list[str]:
    """config/universe/*.json 목록(확장자 제외)."""
    if not UNIVERSE_DIR.exists():
        return []
    return sorted(p.stem for p in UNIVERSE_DIR.glob("*.json"))


def load_universe(name: str = "sp500") -> dict:
    """config/universe/{name}.json 로드 + 100종목 제약 강제.

    🔒 tickers 길이가 하한(기본 100) 미만이면 ValueError로 즉시 거부한다.
    """
    path = UNIVERSE_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"유니버스 '{name}' 없음. 사용 가능: {available_universes()}"
        )

    spec = json.loads(path.read_text(encoding="utf-8"))
    if "tickers" not in spec:
        raise ValueError(f"유니버스 '{name}': 'tickers' 필드 없음")

    tickers = list(dict.fromkeys(str(t).strip() for t in spec["tickers"] if str(t).strip()))
    floor = max(MIN_SYMBOLS, int(spec.get("min_symbols", MIN_SYMBOLS)))

    if len(tickers) < floor:
        raise ValueError(
            f"유니버스 '{name}'는 {len(tickers)}종목 — "
            f"최소 {floor}종목 제약 위반. tickers를 보강하세요."
        )

    spec["tickers"] = tickers
    spec.setdefault("name", name)
    return spec


def filter_universe(
    data: dict[str, pd.DataFrame],
    min_days: int = 1260,
    min_avg_volume: float = 1e6,
    min_price: float = 5.0,
    enforce_min: bool = True,
) -> tuple[list[str], pd.DataFrame]:
    """유동성·데이터 충분성 필터.

    반환: (통과 티커 리스트, 품질 리포트 DataFrame).
    enforce_min=True 이면 통과 종목이 MIN_SYMBOLS 미만일 때 ValueError.
    """
    keep: list[str] = []
    report_rows = []
    for t, df in data.items():
        issues = validate_ohlcv(df, t)
        n = len(df)
        avg_vol = float(df["volume"].tail(252).mean()) if n else 0.0
        avg_px = float(df["close"].tail(252).mean()) if n else 0.0

        reasons = []
        if n < min_days:
            reasons.append(f"데이터부족({n}<{min_days})")
        if avg_vol < min_avg_volume:
            reasons.append("저유동성")
        if avg_px < min_price:
            reasons.append("저가주")
        if issues:
            reasons.append("품질:" + ",".join(issues))

        passed = not reasons
        if passed:
            keep.append(t)
        report_rows.append(
            {
                "symbol": t,
                "days": n,
                "avg_volume": avg_vol,
                "avg_price": avg_px,
                "passed": passed,
                "reasons": "; ".join(reasons),
            }
        )

    report = pd.DataFrame(report_rows).set_index("symbol") if report_rows else pd.DataFrame()

    if enforce_min and len(keep) < MIN_SYMBOLS:
        raise ValueError(
            f"필터 통과 {len(keep)}종목 < 최소 {MIN_SYMBOLS}. "
            f"필터를 완화하거나 유니버스를 확장하세요."
        )
    return keep, report
