"""🔒 유니버스 100종목 제약 강제 검증."""

import json

import pytest

from quantdash import universe


def test_min_symbols_constant():
    assert universe.MIN_SYMBOLS == 100


def test_load_sp500_ok():
    spec = universe.load_universe("sp500")
    assert len(spec["tickers"]) >= 100
    assert len(spec["tickers"]) == len(set(spec["tickers"]))  # 중복 제거됨


def test_custom_template_rejected():
    """3종목 템플릿은 제약 위반으로 거부되어야 한다."""
    with pytest.raises(ValueError, match="제약 위반"):
        universe.load_universe("custom")


def test_missing_universe_raises():
    with pytest.raises(FileNotFoundError):
        universe.load_universe("does_not_exist_xyz")


def test_load_enforces_floor(tmp_path, monkeypatch):
    d = tmp_path / "universe"
    d.mkdir()
    (d / "tiny.json").write_text(
        json.dumps({"name": "tiny", "min_symbols": 5, "tickers": ["A", "B", "C"]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(universe, "UNIVERSE_DIR", d)
    # min_symbols=5로 낮춰도 전역 하한 100이 우선
    with pytest.raises(ValueError):
        universe.load_universe("tiny")
