"""
Route Ordering Module

The pickup-sequencing primitive: the solver TSP optimizer. The ordering
step itself is orchestrated by the workflow
(workflows/assignment.py::_order_pickups). Ordering is free — no API
calls; costs come sliced from the solve's prebuilt km+minute matrices,
with the routing chain (OSRM -> haversine) as the per-pair fallback.
"""

from .solver import SolverPickupOptimizer, get_solver_optimizer

__all__ = [
    "SolverPickupOptimizer",
    "get_solver_optimizer",
]
