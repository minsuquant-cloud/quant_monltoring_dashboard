"""설정 로딩 + 경로 + matplotlib 한글 폰트.

모든 실행 파라미터는 config/settings.toml에 외부화되어 있고,
경로는 하드코딩하지 않고 pathlib으로 프로젝트 루트 기준 상대경로를 계산한다(재현성).
"""

from __future__ import annotations

import platform
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# 프로젝트 루트: src/quantdash/config.py -> parents[2]
ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
UNIVERSE_DIR = CONFIG_DIR / "universe"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
HEATMAPS_DIR = OUTPUTS_DIR / "heatmaps"
REPORTS_DIR = OUTPUTS_DIR / "reports"

DEFAULT_SETTINGS = CONFIG_DIR / "settings.toml"


def ensure_dirs() -> None:
    """산출물·캐시 디렉터리를 보장한다."""
    for d in (RAW_DIR, PROCESSED_DIR, CHARTS_DIR, HEATMAPS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    """settings.toml의 타입 안전 뷰."""

    universe_default: str
    min_symbols: int
    filter_min_days: int
    filter_min_avg_volume: float
    filter_min_price: float
    is_start: str
    is_end: str
    oos_end: str
    fee: float
    slippage: float
    tax: float
    max_fill_ratio: float
    initial_capital: float
    portfolio_sizes: list[int]
    fitness_modes: list[str]
    n_trials: int
    random_benchmark_trials: int
    pbo_splits: int
    seed: int
    dsr_threshold: float
    random_pctile: float
    pbo_threshold: float
    degradation_threshold: float
    offline: bool
    synthetic_seed: int
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def split_date(self) -> str:
        """IS/OOS 경계 = is_end."""
        return self.is_end

    @property
    def oos_start(self) -> str:
        return self.is_end


def load_settings(path: str | Path = DEFAULT_SETTINGS) -> Settings:
    """settings.toml을 로드해 Settings로 반환."""
    path = Path(path)
    with path.open("rb") as f:
        cfg = tomllib.load(f)

    uni = cfg["universe"]
    filt = uni["filter"]
    per = cfg["period"]
    bt = cfg["backtest"]
    pf = cfg["portfolio"]
    val = cfg["validation"]
    gates = val["gates"]
    data = cfg.get("data", {})

    return Settings(
        universe_default=uni["default"],
        min_symbols=int(uni["min_symbols"]),
        filter_min_days=int(filt["min_days"]),
        filter_min_avg_volume=float(filt["min_avg_volume"]),
        filter_min_price=float(filt["min_price"]),
        is_start=per["is_start"],
        is_end=per["is_end"],
        oos_end=per["oos_end"],
        fee=float(bt["fee"]),
        slippage=float(bt["slippage"]),
        tax=float(bt.get("tax", 0.0025)),
        max_fill_ratio=float(bt.get("max_fill_ratio", 0.10)),
        initial_capital=float(bt.get("initial_capital", 10_000_000)),
        portfolio_sizes=[int(x) for x in pf["sizes"]],
        fitness_modes=list(pf["fitness_modes"]),
        n_trials=int(val["n_trials"]),
        random_benchmark_trials=int(val["random_benchmark_trials"]),
        pbo_splits=int(val["pbo_splits"]),
        seed=int(val["seed"]),
        dsr_threshold=float(gates["dsr_threshold"]),
        random_pctile=float(gates["random_pctile"]),
        pbo_threshold=float(gates["pbo_threshold"]),
        degradation_threshold=float(gates["degradation_threshold"]),
        offline=bool(data.get("offline", False)),
        synthetic_seed=int(data.get("synthetic_seed", 42)),
        raw=cfg,
    )


def setup_korean_font() -> None:
    """matplotlib 한글 폰트 설정 (OS별). 마이너스 기호 깨짐 방지 포함."""
    import matplotlib as mpl

    if platform.system() == "Windows":
        mpl.rcParams["font.family"] = "Malgun Gothic"
    elif platform.system() == "Darwin":
        mpl.rcParams["font.family"] = "AppleGothic"
    else:
        mpl.rcParams["font.family"] = "NanumGothic"
    mpl.rcParams["axes.unicode_minus"] = False
