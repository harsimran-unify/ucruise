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
            logger.error(f"Error reading drivers_and_routes.json: {e}",
                         exc_info=True)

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
