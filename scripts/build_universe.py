"""유니버스 JSON 생성/갱신 헬퍼.

    uv run python scripts/build_universe.py --source sp500 --out config/universe/sp500.json --top 150

⚠️ Wikipedia 현재 구성종목 = 서바이버십 편향. 연구/교육용으로만 사용.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sp500_tickers() -> list[str]:
    import pandas as pd

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    df = pd.read_html(url)[0]
    return df["Symbol"].str.replace(".", "-", regex=False).tolist()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="sp500", choices=["sp500"])
    p.add_argument("--out", required=True)
    p.add_argument("--top", type=int, default=150, help="상위 N종목만(≥100 권장).")
    p.add_argument("--as-of", default="2026-07-15")
    args = p.parse_args()

    if args.source == "sp500":
        tickers = sp500_tickers()[: args.top]
    else:
        raise SystemExit(f"미지원 소스: {args.source}")

    if len(tickers) < 100:
        raise SystemExit(f"수집 {len(tickers)}종목 < 100. --top을 늘리세요.")

    spec = {
        "name": f"{args.source}-core",
        "description": f"{args.source} 상위 {len(tickers)}종목 (서바이버십 편향 있음, 연구용)",
        "source": "wikipedia:List_of_S&P_500_companies",
        "as_of": args.as_of,
        "min_symbols": 100,
        "tickers": tickers,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"저장: {out} ({len(tickers)}종목)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
