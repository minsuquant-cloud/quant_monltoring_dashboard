"""[요청 2·5] 백테스트 엔진 — 주식 수 기반 체결 시뮬레이터.

🔒 룩어헤드/리페인팅 차단 규약:
   1) 포지션은 t봉 종가에서 결정 → t+1봉 **시가**에 체결 (position.shift(1))
   2) 시그널 함수 내부에서 center=True 롤링·미래 shift 금지(signals 레이어 계약)

💰 거래비용 (주당):
   매수 총비용 = 시가 × (1 + 슬리피지) × (1 + 수수료)
   매도 순수취 = 시가 × (1 − 슬리피지) × (1 − 수수료 − 거래세)
   - 슬리피지는 매수·매도 모두 불리한 방향
   - 거래세는 매도 시에만 차감 (시장별로 다름 → 유니버스 JSON의 execution.tax)

📦 부분체결:
   - 한 봉 체결 상한 = 체결봉 거래량 × max_fill_ratio(기본 10%)
   - 목표 미달 시 잔여분을 다음 봉으로 이월 → unfilled_events 증가
   - 청산 신호 발생 시 잔여 매수 주문 취소 → 전량 매도 대기 전환

🏦 자금관리:
   단순 수익률 복리가 아니라 현금(cash) + 보유주식(shares) 회계.
   equity = cash + shares × close, 수익률 = equity.pct_change().

⚠️ 현금계좌 가정이므로 공매도 없음: 시그널의 -1(숏)은 0(플랫)으로 처리한다.
   따라서 이 엔진은 롱/플랫 전략을 평가한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import max_drawdown, sharpe_ratio


@dataclass(frozen=True)
class CostModel:
    """거래비용·체결·자금 파라미터. 유니버스 JSON의 execution 블록에서 주입된다."""

    slippage: float = 0.001       # 편측 슬리피지 (매수·매도 모두 불리)
    fee: float = 0.001            # 편측 수수료
    tax: float = 0.0025           # 거래세 (매도 시에만)
    max_fill_ratio: float = 0.10  # 한 봉 체결 상한 = 거래량 × 이 비율
    initial_capital: float = 10_000_000.0

    @classmethod
    def from_spec(cls, spec: dict | None, defaults: CostModel | None = None) -> CostModel:
        base = defaults or cls()
        d = spec or {}
        return cls(
            slippage=float(d.get("slippage", base.slippage)),
            fee=float(d.get("fee", base.fee)),
            tax=float(d.get("tax", base.tax)),
            max_fill_ratio=float(d.get("max_fill_ratio", base.max_fill_ratio)),
            initial_capital=float(d.get("initial_capital", base.initial_capital)),
        )


@dataclass
class BacktestResult:
    """단일 종목 시뮬레이션 결과."""

    returns: pd.Series       # 일별 equity 수익률
    equity: pd.Series        # cash + shares×close
    cash: pd.Series
    shares: pd.Series
    trades: int              # 진입(매수 개시) 횟수
    unfilled_events: int     # 부분체결 이월 발생 횟수


DEFAULT_COST = CostModel()


def simulate_position(
    df: pd.DataFrame, position: pd.Series, cost: CostModel = DEFAULT_COST
) -> BacktestResult:
    """주식 수 기반 이벤트 시뮬레이션 (롱/플랫, 부분체결, 현금/보유 회계).

    포지션은 t봉 종가에서 결정되어 t+1봉 시가에 체결된다(shift(1)).
    """
    idx = df.index
    n = len(idx)
    if n == 0:
        empty = pd.Series(dtype=float)
        return BacktestResult(empty, empty, empty, empty, 0, 0)

    open_ = df["open"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)

    # 롱/플랫 목표: t봉 신호(>0)를 t+1봉에 적용 (shift(1))
    tgt = position.reindex(idx).fillna(0).to_numpy(dtype=float)
    desired = np.zeros(n, dtype=np.int8)
    if n > 1:
        desired[1:] = (tgt[:-1] > 0).astype(np.int8)

    slip, fee, tax, mfr = cost.slippage, cost.fee, cost.tax, cost.max_fill_ratio
    buy_mult = (1.0 + slip) * (1.0 + fee)          # 매수 주당 총비용 배수
    sell_mult = (1.0 - slip) * (1.0 - fee - tax)   # 매도 주당 순수취 배수

    cash = float(cost.initial_capital)
    shares = 0.0
    order_side = 0   # 0=없음, +1=매수, -1=매도
    order_qty = 0.0

    equity = np.empty(n)
    cash_arr = np.empty(n)
    shares_arr = np.empty(n)
    unfilled = 0
    trades = 0

    for i in range(n):
        o = open_[i]

        # 1) 상태 전이 → 주문 갱신
        if desired[i] == 1:
            # 롱 원함: 매도 진행 중이면 취소(재-롱) 후, 잔여 현금으로 매수(신규 진입/톱업)
            if order_side == -1:
                order_side, order_qty = 0, 0.0
            if order_side == 0:
                bcost = o * buy_mult
                q = np.floor(cash / bcost) if bcost > 0 else 0.0
                if q > 0:
                    order_side = 1
                    order_qty = q
                    if shares == 0.0:      # 신규 진입만 거래로 집계(톱업 제외)
                        trades += 1
        else:
            # 플랫 원함: 잔여 매수 취소 → 전량 매도 대기로 전환
            if order_side == 1:
                order_side = 0
                order_qty = 0.0
            if shares > 0.0 and order_side != -1:
                order_side = -1
                order_qty = shares

        # 2) 부분체결 (한 봉 상한 = 거래량 × mfr)
        cap = np.floor(mfr * vol[i]) if vol[i] > 0 else 0.0
        if order_side == 1 and order_qty > 0:
            bcost = o * buy_mult
            affordable = np.floor(cash / bcost) if bcost > 0 else 0.0
            if affordable <= 0:
                order_side, order_qty = 0, 0.0   # 현금 소진 → 매수 종료
            else:
                fill = min(order_qty, cap, affordable)
                if fill > 0:
                    cash -= fill * bcost
                    shares += fill
                    order_qty -= fill
                if order_qty > 0:
                    unfilled += 1               # 잔여분 다음 봉 이월
                else:
                    order_side = 0
        elif order_side == -1 and order_qty > 0:
            scost = o * sell_mult
            fill = min(order_qty, cap)
            if fill > 0:
                cash += fill * scost
                shares -= fill
                order_qty -= fill
            if order_qty > 0:
                unfilled += 1
            else:
                order_side = 0

        equity[i] = cash + shares * close[i]
        cash_arr[i] = cash
        shares_arr[i] = shares

    eq = pd.Series(equity, index=idx, name="equity")
    ret = eq.pct_change().fillna(0.0).rename("ret")
    return BacktestResult(
        returns=ret,
        equity=eq,
        cash=pd.Series(cash_arr, index=idx, name="cash"),
        shares=pd.Series(shares_arr, index=idx, name="shares"),
        trades=trades,
        unfilled_events=unfilled,
    )


def run_backtest(
    df: pd.DataFrame,
    position: pd.Series,
    fee: float = DEFAULT_COST.fee,
    slippage: float = DEFAULT_COST.slippage,
    tax: float = DEFAULT_COST.tax,
    max_fill_ratio: float = DEFAULT_COST.max_fill_ratio,
    initial_capital: float = DEFAULT_COST.initial_capital,
    cost: CostModel | None = None,
) -> pd.Series:
    """편의 래퍼 — 시뮬레이션 후 일별 수익률만 반환(하위호환)."""
    if cost is None:
        cost = CostModel(
            slippage=slippage, fee=fee, tax=tax,
            max_fill_ratio=max_fill_ratio, initial_capital=initial_capital,
        )
    return simulate_position(df, position, cost).returns


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    """단순 벤치마크: 무비용·완전투자 close-to-close 수익률.

    랜덤 벤치마크(G2)의 보수적 기준선으로만 사용한다(비용 없는 B&H를 이겨야 통과 → 더 엄격).
    """
    r = df["close"].pct_change().fillna(0)
    r.name = "bh"
    return r


def benchmark_returns(df: pd.DataFrame, cost: CostModel = DEFAULT_COST) -> pd.Series:
    """Buy & Hold을 **동일 체결 엔진·동일 비용**으로 시뮬레이션한 일별 수익률.

    알고리즘과 똑같은 진입 지연·주당 거래비용·거래량 10% 부분체결(유동성 현금 drag)을
    겪으므로, excess = algo − benchmark 에서
      · 비용이 양쪽에 동일하게 반영되고(무비용 baseline 편향 제거)
      · 유동성으로 인한 현금 drag가 상쇄된다(저유동성 종목 체계적 불이익 제거).
    """
    pos = pd.Series(1.0, index=df.index)
    return simulate_position(df, pos, cost).returns


def count_trades(position: pd.Series) -> int:
    """신호 기반 회전 횟수(근사). 상세 진입 횟수는 BacktestResult.trades 참조."""
    pos = position.shift(1).fillna(0).clip(-1, 1)
    return int(pos.diff().abs().fillna(pos.abs()).sum() / 2)


def run_is_analysis(
    data: dict[str, pd.DataFrame],
    algos: dict,
    start: str,
    end: str,
    cost: CostModel = DEFAULT_COST,
    min_bars: int = 252,
) -> pd.DataFrame:
    """IS 구간 전수 백테스트 (종목 × 알고리즘).

    반환 컬럼: symbol, algo, category, algo_return, bh_return, excess,
              sharpe, mdd, trades, unfilled_events, error
    """
    rows = []
    for sym, df in data.items():
        d = df.loc[start:end]
        if len(d) < min_bars:
            continue
        # B&H도 동일 엔진·동일 비용으로 → excess에서 비용·유동성 drag 상쇄(공정 비교)
        bh = benchmark_returns(d, cost)
        bh_cum = float((1 + bh).prod() - 1)
        for name, algo in algos.items():
            try:
                res = simulate_position(d, algo.fn(d), cost)
                algo_cum = float((1 + res.returns).prod() - 1)
                rows.append(
                    {
                        "symbol": sym,
                        "algo": name,
                        "category": algo.category,
                        "algo_return": algo_cum,
                        "bh_return": bh_cum,
                        "excess": algo_cum - bh_cum,
                        "sharpe": sharpe_ratio(res.returns),
                        "mdd": max_drawdown(res.returns),
                        "trades": res.trades,
                        "unfilled_events": res.unfilled_events,
                        "error": "",
                    }
                )
            except Exception as e:  # noqa: BLE001 — 개별 실패는 격리
                rows.append(
                    {
                        "symbol": sym,
                        "algo": name,
                        "category": getattr(algo, "category", ""),
                        "algo_return": np.nan,
                        "bh_return": bh_cum,
                        "excess": np.nan,
                        "sharpe": np.nan,
                        "mdd": np.nan,
                        "trades": 0,
                        "unfilled_events": 0,
                        "error": str(e),
                    }
                )
    return pd.DataFrame(rows)


def portfolio_returns(
    data: dict[str, pd.DataFrame],
    symbols: list[str],
    symbol_algo_map: dict[str, object],
    start: str,
    end: str,
    cost: CostModel = DEFAULT_COST,
) -> pd.Series:
    """동일가중 포트폴리오 일별 수익률.

    각 종목의 주식 수 기반 equity 곡선을 만들어 일별 수익률을 동일가중 평균한다.
    IS에서 확정된 알고리즘을 그대로 적용(OOS 재선택 금지).
    """
    cols = []
    for s in symbols:
        if s not in data:
            continue
        d = data[s].loc[start:end]
        if d.empty:
            continue
        algo = symbol_algo_map[s]
        res = simulate_position(d, algo.fn(d), cost)
        cols.append(res.returns.rename(s))
    if not cols:
        return pd.Series(dtype=float)
    mat = pd.concat(cols, axis=1)
    return mat.mean(axis=1).rename("portfolio")
