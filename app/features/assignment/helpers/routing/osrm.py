"""
OSRM engine — in-process road distances via osrm-bindings (decided
2026-12-10). Fills the engine slot that held only haversine since the
Google matrix engine was removed.

The osrm-bindings package (>= 26.10.0, Linux/macOS wheels; a main
dependency since 2026-12-10 — Windows gets the pinned dev wheel that
bundles the CLI tools) loads a preprocessed .osrm dataset INSIDE this
process — no HTTP server, no Docker. The dataset is built by
app/features/assignment/dataset_builder/build_dataset.py (Geofabrik
extract -> pyosmium carve -> python -m osrm extract/partition/customize)
and deployed as the folder named by routing.osrm.dataset_path. Datasets
are PLATFORM-LOCKED (tar.hpp stamps the build OS): build on the same
platform that serves them — prod builds on the server.

Behavior:
  - matrix: one Table call (annotations=distance, meters) -> km matrix.
    Coordinates OSRM cannot snap within snap_radius_m produce null cells,
    which the RoutingChain fills row-wise from the next engine (haversine)
    — degradation is visible in the returned matrix, never silent.
  - snapping: every coordinate is pre-snapped via the Nearest service
    (in-process, ~sub-ms), cached per raw coordinate for the process
    lifetime. Snaps beyond snap_radius_m are flagged (snap_flags stat +
    one warning per unique coordinate) — Indian residential geocodes are
    routinely 10-100 m off a road; haversine absorbed that silently, this
    engine surfaces it.
  - sanity: road/straight ratios above the config max are counted
    (ratio_flags stat); the chain's validate_road_distance already replaces
    such cells with the straight-line value.
  - engine access is serialized behind a lock: queries are milliseconds,
    and this keeps the single in-process engine safely single-flight.

Everything goes through RoutingEngine's never-raise wrappers: any failure
(import missing, dataset corrupt, table error) yields a None matrix and
the chain falls back to haversine. metadata.distance_source then reads
"haversine", so a degraded run is observable.
"""

import logging
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

from app.core.config import osrm_dataset_path

from .engine import RoutingEngine, haversine_km

logger = logging.getLogger(__name__)


def _decode_polyline5(encoded: str) -> List[Tuple[float, float]]:
    """Google/OSRM encoded-polyline (precision 5) -> [(lat, lon), ...].
    Stdlib only; used when the bindings return the default polyline
    geometry instead of geojson."""
    coords: List[Tuple[float, float]] = []
    index = lat = lng = 0
    while index < len(encoded):
        for acc in ("lat", "lng"):
            result = shift = 0
            while True:
                b = ord(encoded[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if (result & 1) else (result >> 1)
            if acc == "lat":
                lat += delta
            else:
                lng += delta
        coords.append((lat / 1e5, lng / 1e5))
    return coords


class OsrmEngine(RoutingEngine):
    """RoutingEngine over an in-process OSRM dataset (osrm-bindings)."""

    name = "osrm"

    def __init__(self, dataset_path: Optional[str] = None,
                 snap_radius_m: float = 200.0,
                 max_table_locations: int = 10000,
                 algorithm: str = "MLD"):
        super().__init__()
        self._dataset_path = str(dataset_path or osrm_dataset_path())
        self._snap_radius_m = float(snap_radius_m)
        self._max_table_locations = int(max_table_locations)
        self._algorithm = str(algorithm)        # dataset flavor: MLD (our builder) or CH
        self._client = None                      # osrm.OSRM, loaded lazily once
        self._client_failed: Optional[Exception] = None   # load failed once -> engine off
        self._client_lock = threading.Lock()
        self._call_lock = threading.Lock()       # serialize engine queries
        self._snap_lock = threading.Lock()
        self._snapped: dict = {}                 # (lat, lon) -> (lat, lon) | None
        self.stats.update({"table_calls": 0, "route_calls": 0,
                           "snap_flags": 0, "ratio_flags": 0})

    # -- availability -------------------------------------------------------

    def _probe_available(self) -> bool:
        """Cheap check: dataset files present + bindings importable + the
        dataset actually loaded at least once. The dataset itself is loaded
        lazily on first query (it can take a moment and ~GBs of RAM). 26.x
        toolchains don't write the base .osrm marker file — its .properties
        sibling is the marker. Once a load attempt has FAILED, the engine
        stays down for the process lifetime (files existing is not enough;
        a restart after fixing re-arms it)."""
        if self._client_failed is not None:
            return False
        base = Path(self._dataset_path)
        if not (base.exists()
                or (base.parent / (base.name + ".properties")).exists()):
            return False
        try:
            import osrm  # noqa: F401
        except ImportError:
            return False
        return True

    def _get_client(self):
        with self._client_lock:
            if self._client is not None:
                return self._client
            if self._client_failed is not None:
                return None          # already tried once and failed — never retry
            import osrm
            logger.warning(f"🛣️ OSRM engine loading dataset "
                           f"{self._dataset_path} (one-time, in-process)")
            # max_locations_distance_table defaults to 100 upstream —
            # raise it so shift-scale matrices pass in one call. The
            # algorithm must match the dataset flavor (our builder
            # produces MLD via partition + customize); shared memory
            # must be OFF (we load files, not an osrm-datastore).
            try:
                try:
                    self._client = osrm.OSRM(
                        storage_config=self._dataset_path,
                        algorithm=self._algorithm,
                        use_shared_memory=False,
                        max_locations_distance_table=self._max_table_locations,
                        max_locations_viaroute=self._max_table_locations)
                except TypeError:
                    # Older signature: path-only constructor.
                    self._client = osrm.OSRM(self._dataset_path)
                logger.warning("🛣️ OSRM dataset loaded — road distances active")
            except Exception as e:
                # One load attempt per process: cache the failure, log the
                # real cause with traceback (a per-call silent retry would
                # mean haversine everywhere while the log spams "loading").
                self._client_failed = e
                # Invalidate any cached probe hit (30s TTL) so distance_source
                # reports haversine immediately, not after the TTL lapses.
                with self._stats_lock:
                    self._available = False
                    self._probed_at = time.time()
                logger.error(
                    f"🛣️ OSRM dataset failed to load — engine OFF for this "
                    f"process, haversine serves everything (fix the cause "
                    f"and restart): {e}", exc_info=True)
                return None
            return self._client

    # -- binding adapters -----------------------------------------------------
    #
    # osrm-bindings wheels differ in strictness: the 26.10 dev wheels route
    # every annotations assignment through an osrm_ext.TableAnnotationsType
    # enum built from a NAME string (see _set_annotations — combined requests
    # ride the "all" name), while older/other builds accept raw (lon, lat)
    # tuples and plain strings everywhere. Both verified forms are covered;
    # failures degrade through the base class to haversine, never crash a
    # request.

    @staticmethod
    def _wrap_coords(lonlat_list: List[Tuple[float, float]]):
        import osrm
        if hasattr(osrm, "Coordinate"):
            try:
                return [osrm.Coordinate((lon, lat)) for lon, lat in lonlat_list]
            except Exception:
                pass
        return [tuple(p) for p in lonlat_list]

    # Annotation-name mapping applied BEFORE any setter attempt: the wheel's
    # TableAnnotationsType enum has no combined name, so the combined request
    # rides "all" (distances + durations + extras). Feeding the setter a
    # non-name string makes nanobind print a conversion diagnostic to stderr
    # AND silently keep the old annotation value.
    _ANNOTATION_NAME_MAP = {"duration,distance": "all"}

    @staticmethod
    def _set_annotations(params, annotation: str = "distance") -> None:
        import osrm
        # Attempt ONE clean conversion with a valid enum name — never a
        # raw combined string (that fails noisily and leaves the default
        # annotation in place, which the response check below would then
        # reject). Fallbacks cover wheels whose setter wants the enum type.
        name = OsrmEngine._ANNOTATION_NAME_MAP.get(annotation, annotation)
        try:
            params.annotations = name
            return
        except Exception:
            pass
        try:
            from osrm import osrm_ext
            params.annotations = osrm_ext.TableAnnotationsType(name)
        except Exception:
            pass  # keep whatever the params carry; the response check
                  # below fails loudly and the chain degrades gracefully

    # -- snapping -------------------------------------------------------------

    def _snap_all(self, coords: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Nearest-snapped coordinates for every input, cached per raw
        coordinate. Unsnappable-beyond-radius inputs keep their raw value
        (OSRM still snaps internally as best effort) and are flagged once."""
        import osrm

        client = self._get_client()
        out: List[Tuple[float, float]] = []
        with self._snap_lock:
            for lat, lon in coords:
                key = (round(lat, 6), round(lon, 6))
                if key in self._snapped:
                    out.append(self._snapped[key] or (lat, lon))
                    continue

                snapped = None
                try:
                    params = osrm.NearestParameters(
                        coordinates=self._wrap_coords([(lon, lat)]),
                        radiuses=[self._snap_radius_m])
                    with self._call_lock:
                        res = client.Nearest(params)
                    waypoints = res["waypoints"] if "waypoints" in res else None
                    if waypoints:
                        wp = waypoints[0]
                        loc = wp["location"]        # [lon, lat]
                        dist_m = wp["distance"]     # meters input -> snapped
                        snapped = (float(loc[1]), float(loc[0]))
                        if dist_m is not None and float(dist_m) > self._snap_radius_m:
                            with self._stats_lock:
                                self.stats["snap_flags"] += 1
                            logger.debug(
                                f"🛣️ OSRM snap beyond radius: ({lat:.6f}, {lon:.6f}) "
                                f"-> {float(dist_m):.0f} m away (bad pin?) - raw "
                                "coordinate kept")
                except Exception as e:
                    logger.debug(f"🛣️ OSRM nearest-snap failed for "
                                 f"({lat:.6f}, {lon:.6f}): {e}")
                    snapped = None

                if snapped is None:
                    with self._stats_lock:
                        self.stats["snap_flags"] += 1

                self._snapped[key] = snapped
                out.append(snapped or (lat, lon))
        return out

    # -- matrix -----------------------------------------------------------------

    def _table_response(self, coords: List[Tuple[float, float]], annotation: str):
        """One Table call over the snapped coordinates with the given
        annotations string; returns the raw response dict. Raises on
        failure — callers degrade through the RoutingEngine wrappers."""
        import osrm

        n = len(coords)
        if n > self._max_table_locations:
            raise ValueError(f"OSRM table of {n}x{n} exceeds "
                             f"max_table_locations={self._max_table_locations}")

        client = self._get_client()
        snapped = self._snap_all(coords)

        params = osrm.TableParameters(
            coordinates=self._wrap_coords([(lon, lat) for (lat, lon) in snapped]),
            radiuses=[self._snap_radius_m] * n)
        self._set_annotations(params, annotation)
        with self._call_lock:
            res = client.Table(params)
        with self._stats_lock:
            self.stats["table_calls"] += 1
        return res

    @staticmethod
    def _require(res: dict, key: str, what: str) -> None:
        if key not in res:
            raise RuntimeError(f"OSRM table response has no {what} "
                               f"(code={'ok' if 'code' not in res else res['code']})")

    def _parse_km_table(self, res: dict, coords: List[Tuple[float, float]]):
        """distances (meters) -> km matrix with ratio flagging; None cells
        pass through for the chain to fill."""
        n = len(coords)
        table = res["distances"]
        km: List[List[Optional[float]]] = []
        flagged = 0
        for i in range(n):
            row = table[i]
            out_row: List[Optional[float]] = []
            for j in range(n):
                cell = row[j] if j < len(row) else None
                if cell is None:
                    out_row.append(None)            # chain fills haversine
                    continue
                road = float(cell) / 1000.0
                straight = haversine_km(*coords[i], *coords[j])
                if straight > 0 and road / straight > self._ratio_warn_threshold:
                    flagged += 1
                out_row.append(road)
            km.append(out_row)
        if flagged:
            with self._stats_lock:
                self.stats["ratio_flags"] += flagged
            logger.debug(f"🛣️ OSRM matrix: {flagged} cell(s) exceed the "
                         f"road/straight ratio sanity bound "
                         f"({self._ratio_warn_threshold:.1f}x) - check those pins")
        return km

    def _parse_min_table(self, res: dict, n: int):
        """durations (seconds) -> minutes matrix; None cells pass through."""
        table = res["durations"]
        return [[None if (cell := row[j] if j < len(row) else None) is None
                 else float(cell) / 60.0
                 for j in range(n)] for row in table]

    def _matrix_km(self, coords: List[Tuple[float, float]]) -> List[List[Optional[float]]]:
        res = self._table_response(coords, "distance")
        self._require(res, "distances", "distances")
        return self._parse_km_table(res, coords)

    # OSRM road/straight ratios above this are counted as suspicious (the
    # chain's validate_road_distance still gates cells at the config max).
    _ratio_warn_threshold = 3.0

    def _point_distance_km(self, lat1: float, lon1: float,
                           lat2: float, lon2: float) -> Optional[float]:
        """Single pair via a 2x2 table (in-process: microseconds)."""
        matrix = self._matrix_km([(lat1, lon1), (lat2, lon2)])
        return matrix[0][1]

    # -- travel time (minutes) -------------------------------------------------

    def _matrix_min(self, coords: List[Tuple[float, float]]) -> List[List[Optional[float]]]:
        """NxN travel-time matrix in MINUTES via one Table call
        (annotations=duration, seconds -> minutes). Same snapping and
        degradation rules as _matrix_km: unroutable cells stay None."""
        res = self._table_response(coords, "duration")
        self._require(res, "durations", "durations")
        return self._parse_min_table(res, len(coords))

    def matrix_both(self, coords: List[Tuple[float, float]]):
        """(km, minutes) matrices from ONE Table call
        (annotations=duration,distance — one engine round trip instead of
        two for the coordinates every run needs anyway). Any failure
        (a wheel that rejects the combined annotation string, an unexpected
        response shape) falls back to the two-call default."""
        try:
            res = self._table_response(coords, "duration,distance")
            self._require(res, "distances", "distances")
            self._require(res, "durations", "durations")
            return (self._parse_km_table(res, coords),
                    self._parse_min_table(res, len(coords)))
        except Exception as e:
            logger.debug(f"🛣️ OSRM combined-annotation table unavailable "
                         f"({e}); falling back to two Table calls")
            return super().matrix_both(coords)

    def _point_duration_min(self, lat1: float, lon1: float,
                            lat2: float, lon2: float) -> Optional[float]:
        """Single pair via a 2x2 duration table."""
        matrix = self._matrix_min([(lat1, lon1), (lat2, lon2)])
        return matrix[0][1]

    # -- the actual road path (Route service) -----------------------------------

    def _route_path(self, latlons: List[Tuple[float, float]]):
        """The road path the cab will actually drive for an ordered stop list:
        returns ([(lat, lon), ...], km, minutes) or None on failure. This is
        the polyline of real roads — for the dashboard and corridor analysis —
        not straight segments between stops."""
        import osrm

        if len(latlons) < 2:
            return None
        client = self._get_client()
        snapped = self._snap_all(latlons)

        params = osrm.RouteParameters(
            coordinates=self._wrap_coords([(lon, lat) for (lat, lon) in snapped]),
            radiuses=[self._snap_radius_m] * len(snapped))
        try:
            params.geometries = "geojson"
        except Exception:
            pass  # older wheels keep the default (encoded polyline)
        with self._call_lock:
            res = client.Route(params)
        routes = res.get("routes") if isinstance(res, dict) else None
        if not routes:
            raise RuntimeError("OSRM route response has no routes")

        with self._stats_lock:
            self.stats["route_calls"] += 1

        r = routes[0]
        geom = r.get("geometry")
        if isinstance(geom, dict) and geom.get("coordinates"):
            path = [(float(c[1]), float(c[0])) for c in geom["coordinates"]]
        elif isinstance(geom, str) and geom:
            path = _decode_polyline5(geom)
        else:
            path = [(lat, lon) for lat, lon in snapped]
        return path, float(r.get("distance") or 0) / 1000.0, \
            float(r.get("duration") or 0) / 60.0
