"""
Road-distance machinery (Phase 1 of the solver-migration plan).

haversine_km is the project's single haversine; RoutingEngine is the
pluggable engine contract (availability probe, stats, never-raise
wrappers) and HaversineEngine its always-available straight-line
implementation; RoutingChain resolves queries through engines in config
order — haversine always last. All public methods return
kilometers; engines convert from their native units internally.

The OSRM engine (routing/osrm.py) sits in front of haversine in the chain;
the Google Routes matrix engine was removed 2026-12-07 (probe failures +
element budget; recoverable from git history —
docs/route-optimization-research.md documents the engine pattern).
"""

import math
import threading
import time
from typing import List, Optional, Tuple


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers (same convention as the legacy
    algorithm.base.base.haversine_distance this module replaced)."""
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def validate_road_distance(road_km: float, straight_km: float,
                           max_ratio: float = 3.0) -> float:
    """Reject road distances that are implausible vs the straight line.
    Mirrors RoadNetwork._validate_distance_result."""
    if road_km is None or road_km <= 0:
        return straight_km
    if straight_km > 0 and road_km / straight_km > max_ratio:
        return straight_km
    return road_km


# Travel-time fallback speed when no road engine can answer: the same
# ~30 km/h tricity-average assumption the ordering layer always used.
AVG_FALLBACK_KMH = 30.0


def km_to_minutes(km: float) -> float:
    return km / AVG_FALLBACK_KMH * 60.0


class RoutingEngine:
    """Base class for road-distance engines."""

    name = "base"

    def __init__(self):
        self._available: Optional[bool] = None
        self._probed_at = 0.0
        self._probe_lock = threading.Lock()
        # Observability counters (thread-safe reads are approximate; exact
        # values only matter for reporting, not correctness).
        self._stats_lock = threading.Lock()
        self.stats = {"requests": 0, "successes": 0, "elements": 0, "failures": 0}

    # -- subclass contract -------------------------------------------------

    def _point_distance_km(self, lat1: float, lon1: float,
                           lat2: float, lon2: float) -> Optional[float]:
        """Road distance km for one ordered pair, or None if unroutable."""
        raise NotImplementedError

    def _matrix_km(self, coords: List[Tuple[float, float]]) -> List[List[Optional[float]]]:
        """Full NxN distance matrix in km (None where unroutable)."""
        raise NotImplementedError

    def _matrix_min(self, coords: List[Tuple[float, float]]) -> List[List[Optional[float]]]:
        """Full NxN travel-time matrix in minutes (None where unroutable)."""
        raise NotImplementedError

    def _point_duration_min(self, lat1: float, lon1: float,
                            lat2: float, lon2: float) -> Optional[float]:
        """Travel time in minutes for one ordered pair, or None."""
        raise NotImplementedError

    def _route_path(self, latlons: List[Tuple[float, float]]):
        """The actual road path for an ordered stop list:
        ([(lat, lon), ...], km, minutes) or None when the engine cannot
        produce one (straight-line has no roads)."""
        return None

    def _probe_available(self) -> bool:
        """Cheap availability check, no caching required."""
        raise NotImplementedError

    # -- public API (availability probing + stats live here) ----------------

    def is_available(self, probe_ttl_s: float = 30.0) -> bool:
        now = time.time()
        if self._available is not None and now - self._probed_at < probe_ttl_s:
            return self._available
        with self._probe_lock:
            # Re-check under the lock: another thread may have probed already.
            if self._available is not None and time.time() - self._probed_at < probe_ttl_s:
                return self._available
            try:
                self._available = bool(self._probe_available())
            except Exception:
                self._available = False
            self._probed_at = time.time()
            return self._available

    def point_distance_km(self, lat1: float, lon1: float,
                          lat2: float, lon2: float) -> Optional[float]:
        if not self.is_available():
            return None
        with self._stats_lock:
            self.stats["requests"] += 1
        try:
            km = self._point_distance_km(lat1, lon1, lat2, lon2)
        except Exception:
            km = None
        with self._stats_lock:
            if km is None:
                self.stats["failures"] += 1
            else:
                self.stats["successes"] += 1
        return km

    def matrix_km(self, coords: List[Tuple[float, float]]) -> List[List[Optional[float]]]:
        if not coords:
            return []
        if not self.is_available():
            return [[None] * len(coords) for _ in coords]
        with self._stats_lock:
            self.stats["requests"] += 1
            self.stats["elements"] += len(coords) * len(coords)
        try:
            return self._matrix_km(coords)
        except Exception:
            return [[None] * len(coords) for _ in coords]

    def matrix_min(self, coords: List[Tuple[float, float]]) -> List[List[Optional[float]]]:
        if not coords:
            return []
        if not self.is_available():
            return [[None] * len(coords) for _ in coords]
        with self._stats_lock:
            self.stats["requests"] += 1
            self.stats["elements"] += len(coords) * len(coords)
        try:
            return self._matrix_min(coords)
        except Exception:
            return [[None] * len(coords) for _ in coords]

    def matrix_both(self, coords: List[Tuple[float, float]]):
        """(km_matrix, min_matrix) in one engine pass when the engine can
        answer both annotations together (OSRM: one Table call). Engines
        that cannot simply run their two matrix methods — same result, no
        harm. Never raises (wraps the never-raise matrix methods)."""
        return self.matrix_km(coords), self.matrix_min(coords)

    def point_duration_min(self, lat1: float, lon1: float,
                           lat2: float, lon2: float) -> Optional[float]:
        if not self.is_available():
            return None
        with self._stats_lock:
            self.stats["requests"] += 1
        try:
            minutes = self._point_duration_min(lat1, lon1, lat2, lon2)
        except Exception:
            minutes = None
        with self._stats_lock:
            if minutes is None:
                self.stats["failures"] += 1
            else:
                self.stats["successes"] += 1
        return minutes

    def route_path(self, latlons: List[Tuple[float, float]]):
        if not self.is_available():
            return None
        try:
            return self._route_path(latlons)
        except Exception:
            return None

    def get_stats(self) -> dict:
        with self._stats_lock:
            return {"name": self.name, **dict(self.stats)}


class HaversineEngine(RoutingEngine):
    """Straight-line fallback. Always available; not a road estimate."""

    name = "haversine"

    def _probe_available(self) -> bool:
        return True

    def _point_distance_km(self, lat1, lon1, lat2, lon2):
        return haversine_km(lat1, lon1, lat2, lon2)

    def _matrix_km(self, coords):
        return [
            [haversine_km(a[0], a[1], b[0], b[1]) for b in coords]
            for a in coords
        ]

    # Straight-line travel-time estimates (no roads involved): the same
    # constant-speed assumption the ordering layer carried before real
    # durations existed.
    def _matrix_min(self, coords):
        return [
            [km_to_minutes(haversine_km(a[0], a[1], b[0], b[1])) for b in coords]
            for a in coords
        ]

    def _point_duration_min(self, lat1, lon1, lat2, lon2):
        return km_to_minutes(haversine_km(lat1, lon1, lat2, lon2))


# ================== ROUTING CHAIN ==================

# Ordered engines with an explicit, observable fallback order. Unlike the
# codebase's usual silent fallbacks, the chain records WHICH engine
# answered every lookup (per-entry in the disk cache, plus aggregate
# stats), so a degraded run ("everything is haversine") is visible instead
# of hidden.
class RoutingChain:
    def __init__(self, engines: List[RoutingEngine], cache=None,
                 max_ratio: float = 3.0):
        # Engines in priority order; a haversine engine must always be last.
        if not engines or not isinstance(engines[-1], HaversineEngine):
            engines = list(engines) + [HaversineEngine()]
        self.engines = engines
        self.cache = cache
        self.max_ratio = max_ratio

    # -- single pair ----------------------------------------------------------

    def point_distance_km(self, lat1: float, lon1: float,
                          lat2: float, lon2: float) -> float:
        """Road distance km for one ordered pair. Never returns None: the
        final fallback is haversine."""
        if self.cache is not None:
            hit = self.cache.get(lat1, lon1, lat2, lon2)
            if hit is not None:
                return hit["km"]

        straight = haversine_km(lat1, lon1, lat2, lon2)
        for engine in self.engines:
            km = engine.point_distance_km(lat1, lon1, lat2, lon2)
            if km is not None:
                km = validate_road_distance(km, straight, self.max_ratio)
                if self.cache is not None:
                    self.cache.put(lat1, lon1, lat2, lon2, km, engine.name)
                return km
        return straight

    # -- matrix -----------------------------------------------------------------

    def matrix_km(self, coords: List[Tuple[float, float]]) -> List[List[float]]:
        """NxN matrix. Cells the best available engine couldn't route fall
        back row-wise to the next engine, ultimately haversine."""
        n = len(coords)
        if n == 0:
            return []
        result = [[None] * n for _ in range(n)]
        for engine in self.engines:
            if all(result[i][j] is not None
                   for i in range(n) for j in range(n)):
                break
            # Engines answer in full matrices, so ask once and accept the
            # cost for the cells that get filled.
            matrix = engine.matrix_km(coords)
            for i in range(n):
                for j in range(n):
                    if result[i][j] is None and matrix[i][j] is not None:
                        result[i][j] = validate_road_distance(
                            matrix[i][j],
                            haversine_km(*coords[i], *coords[j]),
                            self.max_ratio)
        return result

    def matrix_min(self, coords: List[Tuple[float, float]]) -> List[List[float]]:
        """NxN travel-time matrix in minutes — same row-wise fallback as
        matrix_km; cells no road engine could answer get the constant-speed
        straight-line estimate. Durations are not ratio-validated (there is
        no plausible-vs check for time)."""
        n = len(coords)
        if n == 0:
            return []
        result: List[List[Optional[float]]] = [[None] * n for _ in range(n)]
        for engine in self.engines:
            missing = any(result[i][j] is None
                          for i in range(n) for j in range(n))
            if not missing:
                break
            matrix = engine.matrix_min(coords)
            for i in range(n):
                for j in range(n):
                    if result[i][j] is None and matrix[i][j] is not None:
                        result[i][j] = matrix[i][j]
        for i in range(n):
            for j in range(n):
                if result[i][j] is None:
                    result[i][j] = km_to_minutes(haversine_km(*coords[i], *coords[j]))
        return result

    def matrix_both(self, coords: List[Tuple[float, float]]):
        """(km, minutes) matrices in one pass: engines that answer both
        annotations together (OSRM — one Table call) fill both matrices per
        engine round trip; the same row-wise fallback and haversine-last
        rules as the separate matrix methods apply. Durations are not
        ratio-validated."""
        n = len(coords)
        if n == 0:
            return [], []
        km_result: List[List[Optional[float]]] = [[None] * n for _ in range(n)]
        min_result: List[List[Optional[float]]] = [[None] * n for _ in range(n)]
        for engine in self.engines:
            if engine.name == "haversine":
                break  # the straight-line fill below IS the haversine engine
            if all(km_result[i][j] is not None and min_result[i][j] is not None
                   for i in range(n) for j in range(n)):
                break
            km_m, min_m = engine.matrix_both(coords)
            for i in range(n):
                for j in range(n):
                    if km_result[i][j] is None and km_m[i][j] is not None:
                        km_result[i][j] = validate_road_distance(
                            km_m[i][j],
                            haversine_km(*coords[i], *coords[j]),
                            self.max_ratio)
                    if min_result[i][j] is None and min_m[i][j] is not None:
                        min_result[i][j] = min_m[i][j]
        for i in range(n):
            for j in range(n):
                if km_result[i][j] is None:
                    km_result[i][j] = haversine_km(*coords[i], *coords[j])
                if min_result[i][j] is None:
                    min_result[i][j] = km_to_minutes(haversine_km(*coords[i], *coords[j]))
        return km_result, min_result

    def point_duration_min(self, lat1: float, lon1: float,
                           lat2: float, lon2: float) -> float:
        """Travel time in minutes for one ordered pair. Never returns None:
        the final fallback is the constant-speed straight-line estimate."""
        for engine in self.engines:
            minutes = engine.point_duration_min(lat1, lon1, lat2, lon2)
            if minutes is not None:
                return minutes
        return km_to_minutes(haversine_km(lat1, lon1, lat2, lon2))

    def route_path(self, latlons: List[Tuple[float, float]]):
        """The actual road path for an ordered stop list —
        ([(lat, lon), ...], km, minutes) — or None when no engine can
        produce one (e.g. haversine-only chain)."""
        for engine in self.engines:
            if engine.name == "haversine":
                break  # straight lines are not road paths
            path = engine.route_path(latlons)
            if path is not None:
                return path
        return None

    # -- introspection -----------------------------------------------------------

    def best_engine_name(self) -> str:
        """Name of the best engine that is actually up right now (haversine
        always qualifies). Feeds metadata.distance_source so a run reports
        which distance source it really used."""
        for engine in self.engines:
            if engine.name == "haversine" or engine.is_available():
                return engine.name
        return "haversine"

    def get_stats(self) -> List[dict]:
        return [e.get_stats() for e in self.engines]

    def save_cache(self):
        if self.cache is not None:
            self.cache.save()
