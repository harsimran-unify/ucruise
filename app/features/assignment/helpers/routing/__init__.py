"""
routing — the road-distance service (see docs/route-optimization-research.md).

One interface for road distances, engines in explicit fallback order.
Today the chain is cached haversine only: the Google Routes matrix engine
was removed on 2026-12-07 — its probe failed in every environment and the
element budget declined every real-size matrix — and the system's route
quality never depended on it. Recoverable from git history if a road
engine is ever wanted (see docs/route-optimization-research.md).

Config (app/core/config.py, "routing" block) decides engine order and
cache path.
"""

import logging
import os
import threading
from typing import Optional

from app.core.config import get_config

from .base import HaversineEngine
from .cache import PointDistanceCache
from .chain import RoutingChain

logger = logging.getLogger(__name__)

__all__ = ["get_routing_chain"]

_CHAIN_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "cache", "point_distances.json")

_chain_lock = threading.Lock()
_chain: Optional[RoutingChain] = None


def _load_routing_config() -> dict:
    defaults = {
        "engines": ["haversine"],
        "cache_enabled": True,
        "cache_max_entries": 50000,
        "max_reasonable_ratio": 3.0,
    }
    # Values come from the cached config.json via app.core.config — the only
    # module that opens the file.
    defaults.update(get_config().get("routing") or {})
    return defaults


def get_routing_chain() -> RoutingChain:
    """Process-wide chain, built from config.json once."""
    global _chain
    if _chain is not None:
        return _chain
    with _chain_lock:
        if _chain is not None:
            return _chain

        cfg = _load_routing_config()
        engines: list = []
        for name in cfg["engines"]:
            if name == "haversine":
                engines.append(HaversineEngine())
            else:
                logger.warning(f"routing engine '{name}' is not available in "
                               "this build — ignoring (haversine stays the "
                               "fallback)")

        cache = None
        if cfg["cache_enabled"]:
            cache = PointDistanceCache(
                path=_CHAIN_CACHE_PATH,
                max_entries=cfg["cache_max_entries"])

        _chain = RoutingChain(engines, cache=cache,
                              max_ratio=cfg["max_reasonable_ratio"])
        return _chain
