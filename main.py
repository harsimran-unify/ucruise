"""
ucruise entry point — FastAPI app, router registration, logging session.

Run from the project root:  uv run uvicorn main:app --host 0.0.0.0 --port 5000
"""

import sys
from contextlib import asynccontextmanager

# Force UTF-8 stdio BEFORE any app import: this codebase logs emoji, which
# crashes with UnicodeEncodeError when stdout is a cp1252 pipe/redirect (or
# ASCII under LANG=C). The logger reconfigures stdout too, in case it is
# used without this entry point; this also covers stderr.
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    sys.stderr.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.infrastructure.logging.logger import start_session
from app.features.assignment.routes import router as assignment_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Logging goes to stdout (uvicorn.log in production via the deploy
    # redirect; the console in dev). start_session() only ensures the
    # session logger exists — no log files are managed anymore.
    start_session()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(assignment_router)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/")
def root():
    return {
        "message":
        "Driver Assignment API with Multiple Optimization Modes",
        "endpoints": [
            "/assign-drivers/{source_id}/{parameter}/{string_param}/{choice}",
            "/routes", "/visualize", "/health"
        ],
        "optimization_modes": {
            "automatic_detection":
            "System automatically selects the solver profile based on API ride_settings priority; safety=1 always runs the dedicated safety pipeline",
            "priority_1":
            "Capacity Optimization (solver profile: capacity_optimization) - high vehicle fixed cost consolidates into fewer, fuller vehicles",
            "priority_2":
            "Balanced Optimization (solver profile: balanced_optimization) - middle fixed cost, assigns everyone with moderate consolidation",
            "priority_3":
            "Road-Aware Routing (solver profile: road_aware_route_optimization) - smooth direct routes, road-distance matrix via the routing engine chain",
            "default":
            "Road-Aware Routing (solver profile: road_aware_route_optimization) - same profile as priority 3; route_efficiency was merged into it (2026-12-10)"
        },
        "usage":
        "Solver profile is automatically selected from API ride_settings priority value"
    }
