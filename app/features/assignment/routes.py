"""
Assignment endpoints (HTTP glue): /assign-drivers (workflow-dispatched),
/routes (last saved result), /visualize (dashboard). All orchestration
lives in workflows/assignment.py.
"""

import json
import os

from fastapi import APIRouter
from fastapi.responses import FileResponse, HTMLResponse

from app.core import config
from app.features.assignment.workflows.assignment import run_assignment
from app.infrastructure.logging.logger import get_logger

logger = get_logger()

router = APIRouter()


@router.post("/assign-drivers/{source_id}/{parameter}/{string_param}/{choice}")
def assign_drivers(source_id: str, parameter: int, string_param: str,
                   choice: str):
    # All orchestration (fetch, dispatch, finalize, save) is in the workflow;
    # it never raises — failures come back as standard failed responses.
    return run_assignment(source_id, parameter, string_param, choice)


@router.get("/routes")
def get_routes():
    # Read the main route file written by the last assignment run
    if os.path.exists(config.MAIN_OUTPUT_FILE):
        try:
            with open(config.MAIN_OUTPUT_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Handle both old format (list) and new standardized format (object with data)
                if isinstance(data, list):
                    # Old format - return directly
                    return FileResponse(str(config.MAIN_OUTPUT_FILE),
                                        media_type="application/json")
                elif isinstance(data, dict) and "data" in data:
                    # Standardized format — return the FULL payload (routes +
                    # unassignedUsers/unassignedDrivers/metadata/company/...),
                    # not just the data array: consumers (incl. the dashboard's
                    # single-mode fallback) read the unassigned pools and the
                    # office from it. "message" kept for the old wrapper shape.
                    out = dict(data)
                    out.setdefault(
                        "message", "Data loaded from drivers_and_routes.json")
                    return out
                else:
                    return {
                        "status": "true",
                        "data": [],
                        "message": "No valid data found in drivers_and_routes.json"
                    }
        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"Error reading drivers_and_routes.json: {e}",
                         exc_info=True)

    # Return empty but valid response
    return {
        "status": "false",
        "message": "No valid routes data available. Run assignment first.",
        "data": []
    }


@router.post("/route-paths")
def post_route_paths(payload: dict):
    """The road path each cab will actually drive, for the routes posted in
    the request body: OSRM Route service polylines over [driver home ->
    ordered pickups -> office]. The dashboard POSTs the routes it is
    showing (no saved-file dependency, works for every mode). Additive
    endpoint — the /routes contract is untouched. A route whose path cannot
    be computed (no road engine) comes back with "path": null and the
    dashboard falls back to straight lines."""
    from app.features.assignment.helpers.routing import get_routing_chain

    routes_in = (payload or {}).get("routes") or []
    if not isinstance(routes_in, list) or not routes_in:
        return {"status": "false", "message": "No routes in request.",
                "routes": []}
    try:
        # Office resolution mirrors the assignment flow: an explicit
        # "office" (or the payload's "company") wins, else config.json's
        # office — the config fallback alone can disagree with the office
        # the assignment actually used when the company carries its own
        # coordinates.
        office_probe = dict(payload or {})
        if "company" not in office_probe and office_probe.get("office"):
            office_probe["company"] = office_probe["office"]
        office = config.office_coordinates(office_probe)
        chain = get_routing_chain()
        out = []
        for route in routes_in:
            if not isinstance(route, dict):
                continue
            users = route.get("assigned_users") or []
            try:
                users = sorted(users, key=lambda u: u.get("pickup_order") or 0)
                latlons = [(float(route["latitude"]), float(route["longitude"]))]
                latlons += [(float(u["latitude"]), float(u["longitude"]))
                            for u in users]
                latlons.append(office)
            except (KeyError, TypeError, ValueError):
                continue  # skip routes with unusable coordinates
            path = chain.route_path(latlons)
            entry = {"driver_id": route.get("driver_id"), "path": None,
                     "km": None, "minutes": None}
            if path is not None:
                polyline, km, minutes = path
                # thin the polyline for the wire: every ~5th point is plenty
                # for a map overlay (keeps the payload small); always keep the
                # exact final point, without duplicating it when the stride
                # already landed on it
                thin = polyline[::5]
                if not thin or thin[-1] != polyline[-1]:
                    thin.append(polyline[-1])
                entry.update({"path": [[round(a, 6), round(b, 6)]
                                       for a, b in thin],
                              "km": round(km, 1), "minutes": round(minutes, 1)})
            out.append(entry)
        return {"status": "true", "distance_source": chain.best_engine_name(),
                "routes": out}
    except Exception as e:
        logger.error(f"route-paths failed: {e}", exc_info=True)
        return {"status": "false", "message": f"route-paths failed: {e}",
                "routes": []}


@router.get("/visualize", response_class=HTMLResponse)
def get_visualization():
    # Check for visualize.html in localTesting folder first, then root
    for candidate in config.VISUALIZE_CANDIDATES:
        if candidate.exists():
            return FileResponse(str(candidate))
    return HTMLResponse(content="""
    <html>
    <head><title>Visualization Not Available</title></head>
    <body style='font-family: Arial, sans-serif; text-align: center; padding: 50px;'>
        <h1>🚗 Driver Routes Dashboard</h1>
        <p>Visualization file not found. Please run assignment algorithm first.</p>
        <p><a href="/routes">View Route Data</a> | <a href="/health">Health Check</a></p>
    </body>
    </html>
    """)
