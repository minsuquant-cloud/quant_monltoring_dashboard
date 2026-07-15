"""Technical-analysis signal library for the quant backtesting engine.

Public surface: the populated ``REGISTRY`` plus the ``Algo`` record type, the
``register`` decorator and the ``load_all`` / ``get_registry`` helpers.
"""

from __future__ import annotations

from .registry import REGISTRY, Algo, get_registry, load_all, register

__all__ = ["REGISTRY", "Algo", "register", "load_all", "get_registry"]
