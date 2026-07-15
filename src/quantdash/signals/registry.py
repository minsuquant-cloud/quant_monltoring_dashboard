"""Signal registry: the ``Algo`` record, the ``register`` decorator and the
global ``REGISTRY`` that the backtest engine iterates over.

Each signal module decorates its functions with ``@register(...)``; importing
the module (which ``load_all`` does) runs the decorators and populates
``REGISTRY``.  ``load_all`` is idempotent, and ``get_registry`` is the public
entry point that guarantees everything is loaded before returning the dict.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import pandas as pd

Category = Literal["trend", "momentum", "volatility", "volume", "composite"]


@dataclass(frozen=True)
class Algo:
    """A registered trading signal.

    Attributes
    ----------
    id:       unique integer identifier (1..50).
    name:     unique human-readable name.
    category: one of trend/momentum/volatility/volume/composite.
    fn:       ``df -> pd.Series`` of positions in ``{-1, 0, 1}``.
    params:   the indicator parameters the signal was registered with.
    """

    id: int
    name: str
    category: str
    fn: Callable[[pd.DataFrame], pd.Series]
    params: dict


REGISTRY: dict[str, Algo] = {}


def register(id, name, category, **params):
    """Decorator that adds the wrapped function to ``REGISTRY`` under ``name``."""

    def deco(fn):
        REGISTRY[name] = Algo(id, name, category, fn, params)
        return fn

    return deco


_LOADED = False


def load_all() -> None:
    """Import every signal module so their ``@register`` decorators run.

    Idempotent: repeated calls are cheap no-ops once modules are imported.
    """
    global _LOADED
    if _LOADED:
        return
    # Importing the modules triggers registration as a side effect.
    from . import composite, momentum, trend, volatility, volume  # noqa: F401

    _LOADED = True


def get_registry() -> dict[str, Algo]:
    """Return the populated ``REGISTRY`` (loading all modules first)."""
    load_all()
    return REGISTRY
