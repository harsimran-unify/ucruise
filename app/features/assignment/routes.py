"""
Assignment endpoints (HTTP glue): /assign-drivers (workflow-dispatched),
/routes (last saved result), /visualize (dashboard), and the pickup-order
endpoints /pickup_order + /pickup_orderV2 (merged from the former
pickup_order feature). All orchestration lives in
workflows/assignment.py.
"""

import json
import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from app.core import config
from app.features.assignment.helpers.pickup_order.transforms import (
    transform_internal_to_v2_format,
    transform_routes_to_google_format,
    transform_v2_to_internal_format,
)
from app.features.assignment.schemas.pickup_order import (
    DataPayload,
    DriverWithRoutes,
    RecalculatePickupOrderRequest,
    RecalculatePickupOrderRequestV2,
    RecalculatePickupOrderResponse,
    RecalculatePickupOrderResponseV2,
    RouteV2,
)
from app.features.assignment.workflows.assignment import (
    apply_pickup_ordering,
    run_assignment,
)

router = APIRouter()


@router.post("/assign-drivers/{source_id}/{parameter}/{string_param}/{choice}")
def assign_drivers(source_id: str, parameter: int, string_param: str,
                   choice: str):
    # All orchestration (fetch, dispatch, finalize, save) is in the workflow;
    # it never raises — failures come back as standard failed responses.
    return run_assignment(source_id, parameter, string_param, choice)


def _ordering_error_detail(e: Exception) -> str:
    """Map ordering-layer failures to API-style details."""
    msg = str(e).lower()
    if "api key" in msg:
        return "Google Maps API key not configured or invalid"
    if "quota" in msg or "rate limit" in msg:
        return "Google Maps API quota exceeded or rate limited"
    return f"Ordering layer error: {str(e)}"


@router.post(
    "/pickup_order",
    summary="Pickup Order",
    description="Recalculate pickup orders for drivers with assigned users via the ordering layer"
)
async def pickup_order(request: RecalculatePickupOrderRequest):
    """
    Recalculate pickup orders for drivers with assigned users via the
    ordering layer. Updates pickup_order field while preserving all other
    data.
    """
    try:
        print(f"🚗 Starting pickup order recalculation for {len(request.data.routes)} drivers")

        # Validate input
        if not request.data.routes:
            raise HTTPException(status_code=400, detail="No routes provided in request")

        # Extract office coordinates from company data
        office_lat = request.data.company.latitude
        office_lon = request.data.company.longitude

        print(f"📍 Office coordinates: {office_lat}, {office_lon}")

        # Transform Pydantic models to dictionary format, then order via the
        # ordering layer (workflow step)
        transformed_routes = transform_routes_to_google_format(request.data.routes)
        optimized_routes = apply_pickup_ordering(
            transformed_routes, office_lat, office_lon, request.data.company.id)

        # Convert back to Pydantic models
        response_routes = []
        for route_dict in optimized_routes:
            # Remove ordering_source field if present
            route_dict.pop('ordering_source', None)
            response_routes.append(DriverWithRoutes(**route_dict))

        response_data = DataPayload(
            company=request.data.company,
            routes=response_routes
        )

        # Generate optimization summary
        total_users = sum(len(route.assigned_users) for route in response_routes)
        optimization_summary = {
            "total_drivers": len(response_routes),
            "total_users": total_users,
            "ordering_layer_used": True,
            "office_coordinates": {
                "latitude": office_lat,
                "longitude": office_lon
            }
        }

        print(f"✅ Pickup order recalculation successful")
        print(f"   - Total drivers: {len(response_routes)}")
        print(f"   - Total users: {total_users}")

        return RecalculatePickupOrderResponse(
            status="true",
            message="Pickup orders recalculated successfully via the ordering layer",
            data=response_data,
            optimization_summary=optimization_summary
        )

    except HTTPException:
        raise

    except Exception as e:
        print(f"❌ Error in pickup order recalculation: {str(e)}")
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=503,
            detail=_ordering_error_detail(e)
        )


@router.post(
    "/pickup_orderV2",
    summary="Pickup Order V2 (Simplified)",
    description="Recalculate pickup orders via the ordering layer with a simplified data structure"
)
async def pickup_order_v2(request: RecalculatePickupOrderRequestV2):
    """
    Recalculate pickup orders via the ordering layer with a simplified data
    structure. V2 API with fewer fields - only essential data required for
    optimization. Flat structure without nested 'data' field.
    """
    try:
        print(f"🚗 Starting pickup order V2 recalculation for {len(request.routes)} drivers")

        # Validate input
        if not request.routes:
            raise HTTPException(status_code=400, detail="No routes provided in request")

        # Extract office coordinates from company data
        office_lat = request.company.latitude
        office_lon = request.company.longitude

        print(f"📍 Office coordinates: {office_lat}, {office_lon}")

        # Transform V2 format to internal format, then order via the
        # ordering layer (workflow step; no company_id in V2)
        transformed_routes = transform_v2_to_internal_format(request.routes)
        optimized_routes = apply_pickup_ordering(
            transformed_routes, office_lat, office_lon, None)

        # Transform back to V2 simplified format
        v2_routes = transform_internal_to_v2_format(optimized_routes)
        response_routes = [RouteV2(**route) for route in v2_routes]

        # Log summary
        total_users = sum(len(route.assigned_users) for route in response_routes)
        print(f"✅ Pickup order V2 recalculation successful")
        print(f"   - Total drivers: {len(response_routes)}")
        print(f"   - Total users: {total_users}")

        return RecalculatePickupOrderResponseV2(
            status="true",
            message="Pickup orders recalculated successfully via the ordering layer (V2)",
            company=request.company,
            routes=response_routes
        )

    except HTTPException:
        raise

    except Exception as e:
        print(f"❌ Error in pickup order V2 recalculation: {str(e)}")
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=503,
            detail=_ordering_error_detail(e)
        )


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
                    # New standardized format - return the data array
                    return {
                        "status": "true",
                        "data": data["data"] if data["data"] else [],
                        "message": "Data loaded from drivers_and_routes.json"
                    }
                else:
                    return {
                        "status": "true",
                        "data": [],
                        "message": "No valid data found in drivers_and_routes.json"
                    }
        except (json.JSONDecodeError, Exception) as e:
            print(f"Error reading drivers_and_routes.json: {e}")

    # Return empty but valid response
    return {
        "status": "false",
        "message": "No valid routes data available. Run assignment first.",
        "data": []
    }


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
