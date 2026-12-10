"""
routing — the road-distance service (see docs/route-optimization-research.md).

One interface for road distances, engines in explicit fallback order.
Engines: OSRM (in-process via osrm-bindings, dataset built off-server by
app/features/assignment/dataset_builder — gated by routing.osrm.enabled,
the flip switch after the 20-pair spot check) with cached haversine
always last. The Google Routes matrix engine was removed on 2026-12-07
(probe failures + element budget); OSRM fills that same slot with zero
per-call cost.

Config (app/core/config.py, "routing" block) decides engine order and
cache path.
"""

import logging
import os
import threading
from pathlib import Path
from typing import Optional

from app.core.config import get_config, osrm_dataset_path, PROJECT_ROOT

from .engine import HaversineEngine, RoutingChain
from .osrm import OsrmEngine
from .cache import PointDistanceCache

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
        "osrm": {},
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
            elif name == "osrm":
                osrm_cfg = cfg.get("osrm") or {}
                if not osrm_cfg.get("enabled"):
                    logger.warning("routing engine 'osrm' is configured but "
                                   "disabled (routing.osrm.enabled=false) - "
                                   "haversine stays active")
                    continue
                # Anchor a relative dataset_path to the project root — a raw
                # relative path would depend on uvicorn's CWD and silently
                # probe/load nothing on a server that starts elsewhere.
                _raw_dp = osrm_cfg.get("dataset_path")
                _dp = Path(_raw_dp) if _raw_dp else osrm_dataset_path()
                engines.append(OsrmEngine(
                    dataset_path=str(_dp if _dp.is_absolute()
                                     else PROJECT_ROOT / _dp),
                    snap_radius_m=osrm_cfg.get("snap_radius_m", 200.0),
                    max_table_locations=osrm_cfg.get("max_table_locations", 10000),
                    algorithm=osrm_cfg.get("algorithm", "MLD")))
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
