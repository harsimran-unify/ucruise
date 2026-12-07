"""
Route Ordering Module

The pickup-sequencing primitive: the solver TSP optimizer. The ordering
step itself is orchestrated by the workflow
(workflows/assignment.py::_order_pickups). Ordering is free — no API
calls; distances come from the routing chain (Google Routes matrix ->
haversine, cached).
"""

from .solver_optimizer import SolverPickupOptimizer, get_solver_optimizer

__all__ = [
    "SolverPickupOptimizer",
    "get_solver_optimizer",
]
