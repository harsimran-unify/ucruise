"""
Central configuration for ucruise.

Single source of truth for:
  - project-root-anchored paths (config.json, .env, output files under
    outputs/, dashboard candidates) — every consumer resolves through here
    so the server behaves identically regardless of CWD,
  - .env credentials for the external data API,
  - the config.json document itself (cached; the file lives in app/core/
    beside this loader — no other module opens it),
  - office coordinates (API payload -> config.json -> documented fallback),
  - the solver block (with defaults).

Plain stdlib + python-dotenv on purpose: the project pins pydantic<2 and
pydantic-settings is a v2-only package.
"""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# app/core/config.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# config.json lives beside this loader (moved from the project root):
# data colocated with its only reader.
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
ENV_PATH = PROJECT_ROOT / ".env"
OUTPUT_DIR = PROJECT_ROOT / "outputs"  # gitignored; created on first save
MAIN_OUTPUT_FILE = OUTPUT_DIR / "drivers_and_routes.json"
# Bare filename format string — consumers call .format(mode=...) and the
# result is joined with OUTPUT_DIR by save_standardized_response.
SOLVER_OUTPUT_FMT = "drivers_and_routes_solver_{mode}.json"
# Harness-only combined result (localTesting/local_server.py); never written by prod code.
ALL_OUTPUT_FILE = OUTPUT_DIR / "drivers_and_routes_all.json"
VISUALIZE_CANDIDATES = (
    PROJECT_ROOT / "localTesting" / "visualize.html",
    PROJECT_ROOT / "visualize.html",
)
OFFICE_FALLBACK = (30.6810489, 76.7260711)  # documented office fallback

SOLVER_DEFAULTS = {
    "enabled": True,
    "runtime_seconds": 3.0,
    "seed": 1,
    "drop_penalty_km": 40.0,
    "vehicle_fixed_cost_km": 6.0,
    "profiles": {},
    "stop": None,        # {"kind": "no_improvement", ...} -> reproducible solves
    "prefilter": None,   # {"min_fleet_size", "max_driver_office_km"} -> dormant pre-filter
}
# Per-profile knobs. "required" is the assignment-policy flag (decided
# 2026-12-10): required profiles assign everyone when the fleet can seat
# them (2026-12-02 policy); the optional profile (road_aware) lets
# the solver drop users whose pickup costs more than the drop penalty.
# "rescue_dropped" (decided 2026-12-10) runs the rescue pass: users the
# zigzag guard dropped get DIRECT routes on idle cabs — unassigned only
# when cabs run out. Optional "max_rescue_km" caps a rescue route's km.
# "zigzag_base_km" (+ "zigzag_ratio", decided 2026-12-11) turns the flat
# drop penalty into a per-user prize: base + ratio × the user's own road
# distance to the office — near users tolerate only small detours, far
# users keep a realistic tolerance. Profiles without the key keep the flat
# penalty; the audit + rescue yank uses the same tolerance.
SOLVER_PROFILE_DEFAULT = {"drop_penalty_km": 40.0, "vehicle_fixed_cost_km": 6.0,
                          "required": True, "rescue_dropped": False,
                          "zigzag_base_km": None, "zigzag_ratio": 0.0}


def ensure_env_loaded() -> None:
    """Load .env from the project root (idempotent); raise if it is missing."""
    if not ENV_PATH.exists():
        raise FileNotFoundError(f".env file not found at {ENV_PATH}")
    load_dotenv(ENV_PATH)


def api_credentials() -> "tuple[str, str]":
    """(API_URL, API_AUTH_TOKEN) from .env; raises when either is unset."""
    ensure_env_loaded()
    url = os.getenv("API_URL")
    token = os.getenv("API_AUTH_TOKEN")
    if not url or not token:
        raise ValueError("Both API_URL and API_AUTH_TOKEN must be set in .env")
    return url, token


@lru_cache(maxsize=1)
def get_config() -> dict:
    """The parsed config.json document; {} when unreadable."""
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Could not read config.json ({e}); using defaults")
        return {}


def office_coordinates(data: dict = None) -> "tuple[float, float]":
    """Office coordinates: API payload company -> config.json -> fallback."""
    company = (data or {}).get("company") or {}
    for lat_key, lon_key in (("latitude", "longitude"), ("lat", "lng")):
        try:
            lat = company.get(lat_key)
            lon = company.get(lon_key)
            if lat is not None and lon is not None:
                return float(lat), float(lon)
        except (TypeError, ValueError):
            pass
    cfg = get_config()
    try:
        return float(cfg["office_latitude"]), float(cfg["office_longitude"])
    except (KeyError, TypeError, ValueError):
        return OFFICE_FALLBACK


def solver_config() -> dict:
    """The solver block with defaults applied."""
    cfg = dict(SOLVER_DEFAULTS)
    cfg.update(get_config().get("solver") or {})
    return cfg


def solver_profile(mode: str) -> dict:
    """Per-mode profile (drop penalty / vehicle fixed cost) with defaults."""
    profile = dict(SOLVER_PROFILE_DEFAULT)
    profile.update((solver_config().get("profiles") or {}).get(mode) or {})
    return profile


def solver_enabled() -> bool:
    return bool(solver_config().get("enabled", False))


def osrm_dataset_path() -> "Path":
    """OSRM dataset base file (tricity.osrm) — routing.osrm.dataset_path
    from config.json; project-root-anchored when relative, so CWD never
    matters (same rule as every other path)."""
    cfg = (get_config().get("routing") or {}).get("osrm") or {}
    raw = cfg.get("dataset_path") or "osrm-data/tricity.osrm"
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p
