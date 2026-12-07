"""
Route Ordering Module

Pickup-sequencing primitives: the solver TSP optimizer and the per-company
order cache. The cached -> TSP chain is orchestrated by the workflow
(workflows/assignment.py::_order_pickups), not here. Ordering itself is
free — distances come from the routing chain (Google Routes matrix ->
haversine).
"""

from .route_cache import RouteCache, get_route_cache, apply_cached_orders
from .solver_optimizer import SolverPickupOptimizer, get_solver_optimizer

__all__ = [
    "RouteCache",
    "get_route_cache",
    "apply_cached_orders",
    "SolverPickupOptimizer",
    "get_solver_optimizer",
]
