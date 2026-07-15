import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def sample_df():
    idx = pd.bdate_range("2015-01-01", periods=800)
    rng = np.random.default_rng(0)
    close = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx))))
    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.002, len(idx))),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(2_000_000, 6_000_000, len(idx)).astype(float),
        },
        index=idx,
    )
