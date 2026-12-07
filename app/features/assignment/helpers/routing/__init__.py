"""
routing — the road-distance service (see docs/route-optimization-research.md).

One interface for road distances, engines in explicit fallback order:
    Google Routes matrix (billed per element)
    ->  haversine (always available, last resort)

Config (app/core/config.py, "routing" block) decides engine order and cache
path. GOOGLE_MAPS_API_KEY comes from the environment (.env).
"""

import os
import threading
from typing import Optional

from app.core.config import get_config

from .base import HaversineEngine, RoutingEngine, haversine_km, validate_road_distance
from .cache import PointDistanceCache
from .chain import RoutingChain

__all__ = [
    "RoutingEngine", "HaversineEngine", "RoutingChain", "PointDistanceCache",
    "haversine_km", "validate_road_distance", "get_routing_chain",
]

_CHAIN_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "cache", "point_distances.json")

_chain_lock = threading.Lock()
_chain: Optional[RoutingChain] = None


def _load_routing_config() -> dict:
    defaults = {
        "engines": ["google", "haversine"],
        "google_element_budget": 1000,
        "google_min_request_interval_s": 0.1,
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
            if name == "google":
                from .google_matrix import engine_from_env
                engine = engine_from_env(element_budget=cfg["google_element_budget"])
                if engine is not None:
                    engine._min_interval = cfg["google_min_request_interval_s"]
                    engines.append(engine)
            elif name == "haversine":
                engines.append(HaversineEngine())

        cache = None
        if cfg["cache_enabled"]:
            cache = PointDistanceCache(
                path=_CHAIN_CACHE_PATH,
                max_entries=cfg["cache_max_entries"])

        _chain = RoutingChain(engines, cache=cache,
                              max_ratio=cfg["max_reasonable_ratio"])
        return _chain
