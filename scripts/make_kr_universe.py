"""scripts/make_kr_universe.py — 시점정합 한국 유니버스 생성 (kr_offline.json)

서바이버십 편향 제거가 목적이므로 종목 선정은 **2015-01-02 시점 정보만** 쓴다:
  - 그 시점까지 가격 관측 120일 이상
  - 그 시점 직전 60일 평균 거래대금 상위 200종목 (유동성)
  - 상폐 위험 플래그 제외: 미수정 종가<1,000원 OR 최근 250일 무거래 10%+
    (quant_lab run_delisting_screen 검증: 향후 1년 나쁜 죽음 재현율 87%)
  - 우선주 제외 (코드 끝자리 ≠ 0)

이렇게 뽑으면 **이후 상장폐지된 종목도 당시 기준으로 포함**된다 — 그게 핵심이다.
접미사(.KS/.KQ)는 2015년 유니버스 스냅샷의 시장 정보로 붙인다(로컬 백엔드는
접미사를 무시하므로, 데이터셋 없는 PC의 yfinance 폴백용).

    uv run python scripts/make_kr_universe.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA = Path(r"D:/data/_derived")
OUT = Path(__file__).resolve().parent.parent / "config" / "universe" / "kr_offline.json"

AS_OF = "2015-01-02"
TOP_N = 200


def main() -> int:
    adj = pd.read_parquet(DATA / "price_adj_close.parquet").loc[:AS_OF]
    raw = pd.read_parquet(DATA / "price_close.parquet").loc[:AS_OF]
    vol = pd.read_parquet(DATA / "price_volume.parquet").loc[:AS_OF]
    vt = pd.read_parquet(DATA / "price_value_traded.parquet").loc[:AS_OF]
    uni = pd.read_parquet(DATA / "universe.parquet")
    uni = uni[uni["year"] == 2015]
    uni["code6"] = uni["코드"].astype(str).str.replace("A", "", regex=False).str.zfill(6)
    market = uni.set_index("code6")["상장된 시장"]

    enough = adj.notna().sum() >= 120
    ordinary = pd.Series(adj.columns.str.endswith("0"), index=adj.columns)  # 우선주 제외
    common = adj.iloc[-1].notna() & enough & ordinary
    # 상폐 위험 플래그 (as-of)
    halt = (((vol == 0) | vol.isna()) & adj.notna()).iloc[-250:].mean()
    risky = (raw.ffill().iloc[-1] < 1000) | (halt > 0.10)
    pool = common & ~risky.fillna(True)

    liq = vt.iloc[-60:].mean()[pool[pool].index].dropna()
    picks = liq.nlargest(TOP_N).index.tolist()

    def suffix(c: str) -> str:
        m = str(market.get(c, ""))
        return f"{c}.KQ" if "KOSDAQ" in m.upper() or "코스닥" in m else f"{c}.KS"

    spec = {
        "name": "kr-offline-pit",
        "description": (f"{AS_OF} 시점 유동성 상위 {TOP_N} (시점정합 — 이후 상폐 종목 "
                        "포함, 상폐위험 플래그 제외). 로컬 D:\\data 백엔드용."),
        "source": f"D:/data FnGuide PIT as of {AS_OF}",
        "as_of": AS_OF,
        "min_symbols": 100,
        "execution": {
            "slippage": 0.001, "fee": 0.001, "tax": 0.0025,
            "max_fill_ratio": 0.10, "initial_capital": 10000000,
            "_note": "kospi200.json과 동일 — 한국 거래세 0.25%",
        },
        "filter": {
            "min_days": 1260, "min_avg_volume": 10000, "min_price": 500,
            "_note": ("한국 기준 오버라이드: 거래량은 주 수라 고가주 배려(1만주), "
                      "가격 하한 500원(저가주=상폐위험과 정합)"),
        },
        "tickers": [suffix(c) for c in picks],
    }
    OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    n_kq = sum(t.endswith(".KQ") for t in spec["tickers"])
    print(f"생성: {OUT.name} — {len(picks)}종목 (KS {len(picks) - n_kq} / KQ {n_kq})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
