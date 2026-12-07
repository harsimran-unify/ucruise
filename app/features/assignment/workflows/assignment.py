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
from app.features.assignment.helpers.ordering.route_cache import apply_cached_orders
from app.features.assignment.helpers.ordering.solver_optimizer import get_solver_optimizer
from app.features.assignment.helpers.pricebook.calculator import calculate_pricebook_id
from app.features.assignment.helpers.response.builder import (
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

MAIN_OUTPUT_FILE = "drivers_and_routes.json"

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
            response, f"drivers_and_routes_solver_{result['mode']}.json")
    log_response_metrics(response, result["mode"])
    return response


def _order_pickups(routes: List[Dict[str, Any]],
                   source_id: str,
                   algorithm_name: str,
                   office: Tuple[float, float]) -> List[Dict[str, Any]]:
    """Pickup-sequencing step, shared by every arm: cached orders where
    available, else the solver TSP over the routing chain — the only
    optimizer (the Google Directions layer was removed 2026-12-07).
    Never breaks an assignment: on failure routes keep their solve order."""
    if not routes:
        return routes
    try:
        if config.route_ordering_config().get("enable_route_cache"):
            routes = apply_cached_orders(routes, source_id, algorithm_name)
            logger.info(f"Applied cached pickup orders for company "
                        f"'{source_id}' ({algorithm_name})")
        to_order = [r for r in routes if r.get("ordering_source") != "cached"]
        if not to_order:
            return routes
        optimizer = get_solver_optimizer()
        ordered = optimizer.optimize_routes(to_order, office[0], office[1])
        ok = sum(1 for r in ordered if r.get("ordering_source") == "solver_tsp")
        logger.info(f"Solver TSP ordering: {ok} routes ordered, "
                    f"{len(ordered) - ok} kept in solver-assigned order")
        try:
            optimizer.save_cache()
        except Exception as cache_error:
            logger.warning(f"Could not save routing distance cache: {cache_error}")
        cached = [r for r in routes if r.get("ordering_source") == "cached"]
        return cached + ordered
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
    try:
        # Fetch once for mode selection; only data-fetch failures fall back
        # to the default profile run (which re-fetches and surfaces the
        # error as a standard failed response).
        data: Optional[Dict[str, Any]] = None
        try:
            data = load_env_and_fetch_data(source_id, parameter, string_param, choice)
        except Exception as api_error:
            print(f"⚠️ API error, using default algorithm: {api_error}")

        if data is not None and data.get("safety", 0) == 1:
            # Safety flag overrides everything: the same PyVRP solve as the
            # profiles, plus a post-solve gender-pairing repair pass (the
            # pairing rule itself is not expressible in PyVRP's model).
            print("🔒 SAFETY FLAG DETECTED (safety=1) - Running safety algorithm (override)")
            return _run_safety_arm(source_id, parameter, string_param, choice,
                                   data, started)

        priority = None
        if data is not None:
            ride_settings = data.get("ride_settings", {}) or {}
            priority = ride_settings.get("pic_priority")
            if priority is None:
                priority = ride_settings.get("drop_priority")

        print(f"🤖 Detected algorithm priority: {priority}")
        mode = PRIORITY_MODES.get(priority, "route_efficiency")
        print(f"🧩 Using SOLVER profile: {mode}")

        try:
            if data is None:
                data = load_env_and_fetch_data(source_id, parameter, string_param, choice)
            validate_input_data(data)
            result = solver.run_solver_assignment(source_id, parameter,
                                                  string_param, choice,
                                                  mode=mode, data=data)
            office = config.office_coordinates(data)
            result["routes"] = _order_pickups(result["routes"], source_id,
                                              "solver", office)
        except Exception as run_error:
            return create_error_response(
                error_message=f"Solver assignment failed: {run_error}",
                execution_time=time.time() - started,
                optimization_mode=mode,
                parameter=parameter,
                string_param=string_param,
                choice=choice,
            )

        # Save the per-profile file with the canonical mode label first,
        # then apply the historical endpoint label for the default arm
        # before writing the main file (legacy on-disk behavior).
        response = _finalize(result, data, mode, parameter, string_param,
                             choice, started, per_mode_file=True)
        if mode == "route_efficiency":
            response["optimization_mode"] = "route_efficiency_default"
        save_standardized_response(response, MAIN_OUTPUT_FILE)
        return response

    except Exception as e:
        # Last-resort guard: never let orchestration errors escape as HTTP 500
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
        result["routes"] = _order_pickups(result["routes"], source_id,
                                          "safety", office)
        result = safety.apply_male_first_sequencing(result, data, office)
    except Exception as run_error:
        return create_error_response(
            error_message=f"Safety assignment failed: {run_error}",
            execution_time=time.time() - started,
            optimization_mode="female_safety",
            parameter=parameter,
            string_param=string_param,
            choice=choice,
        )
    response = _finalize(result, data, "female_safety", parameter,
                         string_param, choice, started, per_mode_file=False)
    response["optimization_mode"] = "safety_optimization"
    save_standardized_response(response, MAIN_OUTPUT_FILE)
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
        result["routes"] = _order_pickups(result["routes"], source_id,
                                          "safety", office)
        result = safety.apply_male_first_sequencing(result, data, office)
    except Exception as run_error:
        return create_error_response(
            error_message=f"Safety assignment failed: {run_error}",
            execution_time=time.time() - started,
            optimization_mode="female_safety",
            parameter=parameter,
            string_param=string_param,
            choice=choice,
        )
    return _finalize(result, data, "female_safety", parameter, string_param,
                     choice, started, per_mode_file=False)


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
        result["routes"] = _order_pickups(result["routes"], source_id,
                                          "solver", office)
    except Exception as run_error:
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
    return _run_solver_profile(source_id, parameter, string_param, choice,
                               mode="route_efficiency", data=data)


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
