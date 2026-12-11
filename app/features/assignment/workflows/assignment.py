"""
Assignment workflow — the single orchestration file (Medicraft pattern).

Owns everything around the algorithms so routes.py stays HTTP glue and the
services (services/) stay pure algorithms:

  /assign-drivers flow:
    fetch once from the external API -> dispatch (safety=1 overrides
    everything, else the solver profile is picked from ride-settings
    priority) -> validate -> run the solver/safety service -> stamp
    pricebooks (pricebook zone nearest the farthest user) -> build the
    standardized response -> save output files + log metrics.

The four legacy per-profile entry points (run_solver_*_assignment) are kept
here as thin wrappers so the localTesting harness keeps working; the
dispatch table itself calls solver.run_solver_assignment(mode=...) directly.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

from app.core import config
from app.infrastructure.logging.logger import get_logger
from app.features.assignment.helpers.data.external_api import load_env_and_fetch_data
from app.features.assignment.helpers.data.input_validation import validate_input_data
from app.features.assignment.helpers.ordering.solver import get_solver_optimizer
from app.features.assignment.helpers.pricebook.calculator import calculate_pricebook_id
from app.features.assignment.helpers.data.output_builder import (
    build_standard_response,
    create_error_response,
    log_response_metrics,
    save_standardized_response,
)
from app.features.assignment.services import safety, solver

# ride_settings priority -> solver profile mode
PRIORITY_MODES = {
    1: "capacity_optimization",
    2: "balanced_optimization",
    3: "road_aware_route_optimization",
}

logger = get_logger()


# ---- shared steps -----------------------------------------------------------

def _finalize(result: Dict[str, Any],
              data: Dict[str, Any],
              optimization_mode: str,
              parameter: int,
              string_param: str,
              choice: str,
              started: float,
              per_mode_file: bool) -> Dict[str, Any]:
    """Service result -> standardized response. Stamps price_book_id on
    every route (the one pricebook rule), builds the payload via the
    response schema, saves the per-profile output file for solver arms, and
    logs metrics. The main output file is written by the dispatch on
    success."""
    routes = result["routes"]
    office = config.office_coordinates(data)
    for route in routes:
        route["price_book_id"] = calculate_pricebook_id(
            route=route, data=data,
            company_lat=office[0], company_lon=office[1], logger=logger)

    response = build_standard_response(
        status="true",
        execution_time=time.time() - started,
        routes=routes,
        unassigned_users=result["unassigned_users"],
        unassigned_drivers=result["unassigned_drivers"],
        optimization_mode=optimization_mode,
        parameter=parameter,
        company=data.get("company"),
        shift=data.get("shift"),
        string_param=string_param,
        choice=choice,
        metadata=result["metadata"],
    )
    if per_mode_file:
        save_standardized_response(
            response, config.SOLVER_OUTPUT_FMT.format(mode=result["mode"]))
    log_response_metrics(response, optimization_mode)
    return response


def _order_pickups(routes: List[Dict[str, Any]],
                   office: Tuple[float, float],
                   matrices: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Pickup-sequencing step, shared by every arm: the solver TSP over the
    routing chain — the only optimizer (the Google Directions layer was
    removed 2026-12-07). Costs are sliced from the solve's prebuilt
    distance matrices when available (2026-12-11 perf fix — no OSRM
    re-queries; the per-pair path remains the fallback), so sequences are
    computed fresh every run and ordering costs ~1-2s even at 667 users.
    Never breaks an assignment: on failure routes keep their solve order."""
    if not routes:
        return routes
    try:
        optimizer = get_solver_optimizer()
        ordered = optimizer.optimize_routes(routes, office[0], office[1],
                                            matrices=matrices)
        ok = sum(1 for r in ordered if r.get("ordering_source") == "solver_tsp")
        logger.info(f"Solver TSP ordering: {ok} routes ordered, "
                    f"{len(ordered) - ok} kept in solver-assigned order")
        return ordered
    except Exception as order_error:
        logger.warning(f"Ordering step skipped ({order_error}); "
                       "keeping solver sequences")
        return routes


# ---- /assign-drivers flow ---------------------------------------------------

def run_assignment(source_id: str,
                   parameter: int = 1,
                   string_param: str = "",
                   choice: str = "") -> Dict[str, Any]:
    """The /assign-drivers orchestration: fetch once, dispatch, finalize."""
    # Handle empty choice parameter
    if not choice or choice.strip() == "":
        choice = " "  # Use space instead of empty string

    started = time.time()
    mode = "unknown"  # set at dispatch below; pre-initialized so the outer guard can log it
    logger.info(f"📥 Assignment request: source_id={source_id} parameter={parameter} "
                f"string_param='{string_param}' choice='{choice}'")
    try:
        # Fetch once for mode selection; only data-fetch failures fall back
        # to the default profile run (which re-fetches and surfaces the
        # error as a standard failed response).
        data: Optional[Dict[str, Any]] = None
        try:
            data = load_env_and_fetch_data(source_id, parameter, string_param, choice)
        except Exception as api_error:
            logger.warning(f"⚠️ External API fetch failed ({api_error}); "
                           "falling back to default profile", exc_info=True)

        if data is not None and data.get("safety", 0) == 1:
            # Safety flag overrides everything: the same PyVRP solve as the
            # profiles, plus a post-solve gender-pairing repair pass (the
            # pairing rule itself is not expressible in PyVRP's model).
            logger.info("🔒 SAFETY FLAG DETECTED (safety=1) - Running safety algorithm (override)")
            return _run_safety_arm(source_id, parameter, string_param, choice,
                                   data, started)

        priority = None
        if data is not None:
            ride_settings = data.get("ride_settings", {}) or {}
            priority = ride_settings.get("pic_priority")
            if priority is None:
                priority = ride_settings.get("drop_priority")

        # Mode merge (2026-12-10): the former route_efficiency profile was
        # identical to road_aware_route_optimization — one efficiency mode
        # remains, and the default arm runs it too.
        mode = PRIORITY_MODES.get(priority, "road_aware_route_optimization")
        logger.info(f"🧩 Priority {priority} → solver profile: {mode}")

        try:
            if data is None:
                data = load_env_and_fetch_data(source_id, parameter, string_param, choice)
            validate_input_data(data)
            result = solver.run_solver_assignment(source_id, parameter,
                                                  string_param, choice,
                                                  mode=mode, data=data)
            office = config.office_coordinates(data)
            result["routes"] = _order_pickups(result["routes"], office,
                                              matrices=result.get("distance_matrices"))
        except Exception as run_error:
            logger.error(f"❌ Solver assignment failed (source_id={source_id}, "
                         f"mode={mode}): {run_error}", exc_info=True)
            return create_error_response(
                error_message=f"Solver assignment failed: {run_error}",
                execution_time=time.time() - started,
                optimization_mode=mode,
                parameter=parameter,
                string_param=string_param,
                choice=choice,
            )

        response = _finalize(result, data, mode, parameter, string_param,
                             choice, started, per_mode_file=True)
        save_standardized_response(response, config.MAIN_OUTPUT_FILE)
        return response

    except Exception as e:
        # Last-resort guard: never let orchestration errors escape as HTTP 500
        logger.error(f"❌ Assignment failed (source_id={source_id}, "
                     f"mode={mode}): {e}", exc_info=True)
        return create_error_response(
            error_message=f"Assignment failed: {e}",
            execution_time=time.time() - started,
            optimization_mode="error",
            parameter=parameter,
            string_param=string_param,
            choice=choice,
        )


def _run_safety_arm(source_id: str,
                    parameter: int,
                    string_param: str,
                    choice: str,
                    data: Dict[str, Any],
                    started: float) -> Dict[str, Any]:
    try:
        validate_input_data(data)
        result = safety.run_safety_assignment_simplified(
            source_id, parameter, string_param, choice, data=data)
        office = config.office_coordinates(data)
        matrices = result.get("distance_matrices")
        result["routes"] = _order_pickups(result["routes"], office,
                                          matrices=matrices)
        result = safety.apply_male_first_sequencing(result, data, office,
                                                    matrices=matrices)
    except Exception as run_error:
        logger.error(f"❌ Safety assignment failed (source_id={source_id}): "
                     f"{run_error}", exc_info=True)
        return create_error_response(
            error_message=f"Safety assignment failed: {run_error}",
            execution_time=time.time() - started,
            optimization_mode="safety_optimization",
            parameter=parameter,
            string_param=string_param,
            choice=choice,
        )
    response = _finalize(result, data, "safety_optimization", parameter,
                         string_param, choice, started, per_mode_file=False)
    save_standardized_response(response, config.MAIN_OUTPUT_FILE)
    return response


# ---- legacy per-profile entry points (localTesting harness) -----------------

def run_safety_assignment(source_id: str, parameter: int = 1,
                          string_param: str = "",
                          choice: str = "",
                          data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Safety profile run bypassing dispatch (baseline harness entry point):
    fetch/validate + safety service + finalize into a standard response."""
    started = time.time()
    try:
        if data is None:
            data = load_env_and_fetch_data(source_id, parameter, string_param, choice)
        validate_input_data(data)
        result = safety.run_safety_assignment_simplified(
            source_id, parameter, string_param, choice, data=data)
        office = config.office_coordinates(data)
        matrices = result.get("distance_matrices")
        result["routes"] = _order_pickups(result["routes"], office,
                                          matrices=matrices)
        result = safety.apply_male_first_sequencing(result, data, office,
                                                    matrices=matrices)
    except Exception as run_error:
        logger.error(f"❌ Safety assignment failed (source_id={source_id}): "
                     f"{run_error}", exc_info=True)
        return create_error_response(
            error_message=f"Safety assignment failed: {run_error}",
            execution_time=time.time() - started,
            optimization_mode="safety_optimization",
            parameter=parameter,
            string_param=string_param,
            choice=choice,
        )
    return _finalize(result, data, "safety_optimization", parameter,
                     string_param, choice, started, per_mode_file=False)


def _run_solver_profile(source_id: str,
                        parameter: int,
                        string_param: str,
                        choice: str,
                        mode: str,
                        data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Run one solver profile directly (bypasses dispatch). Kept for the
    baseline harness / ALGORITHM_MODES tables."""
    started = time.time()
    try:
        if data is None:
            data = load_env_and_fetch_data(source_id, parameter, string_param, choice)
        validate_input_data(data)
        result = solver.run_solver_assignment(source_id, parameter,
                                              string_param, choice,
                                              mode=mode, data=data)
        office = config.office_coordinates(data)
        result["routes"] = _order_pickups(result["routes"], office,
                                          matrices=result.get("distance_matrices"))
    except Exception as run_error:
        logger.error(f"❌ Solver assignment failed (source_id={source_id}, "
                     f"mode={mode}): {run_error}", exc_info=True)
        return create_error_response(
            error_message=f"Solver assignment failed: {run_error}",
            execution_time=time.time() - started,
            optimization_mode=mode,
            parameter=parameter,
            string_param=string_param,
            choice=choice,
        )
    return _finalize(result, data, mode, parameter, string_param, choice,
                     started, per_mode_file=True)


def run_solver_route_efficiency_assignment(source_id: str, parameter: int = 1,
                                           string_param: str = "",
                                           choice: str = "",
                                           data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Deprecated alias (2026-12-10 mode merge): route_efficiency was
    identical to road_aware_route_optimization and merged into it."""
    return _run_solver_profile(source_id, parameter, string_param, choice,
                               mode="road_aware_route_optimization", data=data)


def run_solver_capacity_assignment(source_id: str, parameter: int = 1,
                                   string_param: str = "",
                                   choice: str = "",
                                   data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _run_solver_profile(source_id, parameter, string_param, choice,
                               mode="capacity_optimization", data=data)


def run_solver_balance_assignment(source_id: str, parameter: int = 1,
                                  string_param: str = "",
                                  choice: str = "",
                                  data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _run_solver_profile(source_id, parameter, string_param, choice,
                               mode="balanced_optimization", data=data)


def run_solver_road_assignment(source_id: str, parameter: int = 1,
                               string_param: str = "",
                               choice: str = "",
                               data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _run_solver_profile(source_id, parameter, string_param, choice,
                               mode="road_aware_route_optimization", data=data)
