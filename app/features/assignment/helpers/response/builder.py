"""
Response builder — the ONE response module.

Assembles the standardized assignment response through the response schemas
(schemas/assignment_response.py — they own field order, None-filling, and
coordinate normalization), then saves it to the output directory and logs
run metrics. Called by the assignment workflow (workflows/assignment.py).
"""

import json
import logging
import os

from app.core.config import OUTPUT_DIR
from app.features.assignment.schemas.assignment_response import AssignmentResponse

logger = logging.getLogger(__name__)

# Field names for dict-level access on already-built responses
STATUS = "status"
EXECUTION_TIME = "execution_time"
DATA = "data"
UNASSIGNED_USERS = "unassignedUsers"
UNASSIGNED_DRIVERS = "unassignedDrivers"


def build_standard_response(status,
                            execution_time,
                            routes,
                            unassigned_users,
                            unassigned_drivers,
                            optimization_mode,
                            parameter,
                            company=None,
                            shift=None,
                            string_param=None,
                            choice=None,
                            metadata=None):
    """Build the standardized response dict via the response schema.

    Route numbers are stamped here (routes 1..n, each assigned user carries
    its route's number, unassigned entries None); schema validation raises
    on malformed payloads — callers turn that into a standard error
    response.
    """
    numbered_routes = []
    for i, route in enumerate(routes if routes else [], 1):
        route = dict(route)
        route["route_no"] = i
        users = [dict(u) for u in (route.get("assigned_users") or [])]
        for u in users:
            u["route_no"] = i
        route["assigned_users"] = users
        numbered_routes.append(route)

    unassigned_users = [dict(u) for u in (unassigned_users or [])]
    for u in unassigned_users:
        u.setdefault("route_no", None)
    unassigned_drivers = [dict(d) for d in (unassigned_drivers or [])]
    for d in unassigned_drivers:
        d.setdefault("route_no", None)

    response = AssignmentResponse(
        status=status,
        execution_time=execution_time,
        data=numbered_routes,
        unassignedUsers=unassigned_users,
        unassignedDrivers=unassigned_drivers,
        optimization_mode=optimization_mode,
        parameter=parameter,
        company=company,
        shift=shift,
        string_param=string_param,
        choice=choice,
        metadata=metadata,
    )
    return response.dict_omit_absent_optionals()


def create_error_response(error_message,
                          execution_time=0.0,
                          optimization_mode="unknown",
                          parameter=0,
                          string_param=None,
                          choice=None,
                          company=None,
                          shift=None):
    """Standardized failure payload (empty data, error metadata)."""
    logger.error(f"Algorithm error: {error_message}")
    return build_standard_response(
        status="false",
        execution_time=execution_time,
        routes=[],
        unassigned_users=[],
        unassigned_drivers=[],
        optimization_mode=optimization_mode,
        parameter=parameter,
        company=company,
        shift=shift,
        string_param=string_param,
        choice=choice,
        metadata={
            "error_type": "algorithm_error",
            "error_message": error_message,
        },
    )


def save_standardized_response(response_data, filename="drivers_and_routes.json"):
    """Save a standardized response into the project output directory."""
    try:
        # Relative filenames always land in the project root regardless of CWD
        path = filename if os.path.isabs(filename) else os.path.join(OUTPUT_DIR, filename)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(response_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Standardized response saved to {path}")
    except Exception as e:
        logger.error(f"Failed to save response to {filename}: {e}")


def log_response_metrics(response_data, algorithm_name):
    """Log status / timing / counts / assignment rate for a built response."""
    if not isinstance(response_data, dict):
        return

    try:
        route_count = len(response_data.get(DATA, []))
        unassigned_user_count = len(response_data.get(UNASSIGNED_USERS, []))
        unassigned_driver_count = len(response_data.get(UNASSIGNED_DRIVERS, []))
        execution_time = response_data.get(EXECUTION_TIME, 0)
        status = response_data.get(STATUS, "unknown")

        logger.info(f"Algorithm {algorithm_name} metrics:")
        logger.info(f"  Status: {status}")
        logger.info(f"  Execution time: {execution_time:.3f}s")
        logger.info(f"  Routes: {route_count}")
        logger.info(f"  Unassigned users: {unassigned_user_count}")
        logger.info(f"  Unassigned drivers: {unassigned_driver_count}")

        # Calculate assignment rate
        total_users = unassigned_user_count
        assigned_users = sum(len(route.get('assigned_users', [])) for route in response_data.get(DATA, []))
        total_users += assigned_users

        if total_users > 0:
            assignment_rate = (assigned_users / total_users) * 100
            logger.info(f"  Assignment rate: {assignment_rate:.1f}%")

    except Exception as e:
        logger.error(f"Error logging metrics for {algorithm_name}: {e}")
