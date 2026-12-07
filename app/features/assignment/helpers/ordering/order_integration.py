"""
Order Integration Module

Applies pickup sequencing to assigned routes: cached orders where available,
else the solver TSP (solver_optimizer.py) over the routing chain. The solver
TSP is the only optimizer — the Google Directions path was removed
(2026-12-07; it was per-call billed and, via the old config bug, silently
primary). Distances still come from the routing chain (Google Routes matrix
-> haversine).
"""

from typing import Any, Dict, List

from app.core import config as app_config
from app.infrastructure.logging.logger import get_logger

from .route_cache import RouteCache, apply_cached_orders
from .solver_optimizer import get_solver_optimizer

logger = get_logger()


class OrderIntegration:
    """Applies cached / solver-TSP pickup ordering to route results"""

    def __init__(self, config: Dict[str, Any] = None, db_name: str = None, algorithm_name: str = "base"):
        self.config = config or self._load_config()
        self.db_name = db_name or "default"
        self.algorithm_name = algorithm_name
        self.cache_enabled = self.config.get("route_ordering", {}).get("enable_route_cache", False)
        # Solver TSP over the routing chain: free, cached, correct geometry
        # (driver start -> pickups -> office).
        try:
            self.solver_optimizer = get_solver_optimizer()
        except Exception as e:
            logger.warning(f"Solver pickup optimizer unavailable ({e})")
            self.solver_optimizer = None

        self.cache = RouteCache(self.db_name, self.algorithm_name) if self.cache_enabled else None

        if not self.cache_enabled:
            logger.info(f"Route ordering cache is disabled via configuration - solver TSP ordering runs fresh each time")
        else:
            logger.info(f"Route ordering cache is enabled for company '{self.db_name}' algorithm '{self.algorithm_name}'")

        logger.info(f"Order integration initialized for company '{self.db_name}' algorithm '{self.algorithm_name}' - "
                    f"Cache: {self.cache_enabled}, Optimizer: solver_tsp")

    def _load_config(self) -> Dict[str, Any]:
        """Route-ordering configuration via app.core.config (the only module
        that opens config.json)."""
        return {"route_ordering": app_config.route_ordering_config()}

    def apply_optimal_ordering(self, routes: List[Dict[str, Any]], office_lat: float, office_lon: float) -> List[Dict[str, Any]]:
        """
        Apply optimal pickup ordering: cached orders where available, then
        solver TSP for everything the cache did not answer.

        Args:
            routes: List of route dictionaries with assigned_users
            office_lat, office_lon: Office coordinates

        Returns:
            Enhanced routes with pickup_order applied to each user
        """
        if not routes:
            logger.info("No routes to optimize")
            return routes

        logger.info(f"Applying optimal ordering to {len(routes)} routes for company '{self.db_name}'")

        # Step 1: cached orders where available
        if self.cache_enabled:
            routes = apply_cached_orders(routes, self.db_name, self.algorithm_name)
            logger.info("Applied cached orders to routes")

        # Step 2: solver TSP for everything not answered by the cache
        to_order = [
            route for route in routes
            if route.get("ordering_source") != "cached"
        ]
        if not to_order:
            logger.info("All routes have cached orders, no ordering needed")
            return routes

        if self.solver_optimizer is None:
            logger.warning("Solver optimizer unavailable - returning routes in solver-assigned order")
            return routes

        try:
            ordered = self.solver_optimizer.optimize_routes(to_order, office_lat, office_lon)
            ok = [r for r in ordered if r.get("ordering_source") == "solver_tsp"]
            failed = [r for r in ordered if r.get("ordering_source") != "solver_tsp"]
            logger.info(f"Solver TSP ordering: {len(ok)} routes ordered, "
                        f"{len(failed)} kept in solver-assigned order")
            try:
                self.solver_optimizer.save_cache()
            except Exception as e:
                logger.warning(f"Could not save routing distance cache: {e}")
            cached_routes = [r for r in routes if r.get("ordering_source") == "cached"]
            return cached_routes + ordered
        except Exception as e:
            logger.error(f"Solver TSP ordering failed ({e}); returning routes unordered")
            return routes

    def get_ordering_stats(self) -> Dict[str, Any]:
        """Get statistics about the ordering system"""
        stats = {
            "cache_enabled": self.cache_enabled,
            "optimizer": "solver_tsp",
        }
        if self.cache:
            stats["cache_stats"] = self.cache.get_cache_stats()
        return stats


# Global integration instances per company and algorithm
_order_integrations = {}


def get_order_integration(config: Dict[str, Any] = None, db_name: str = None, algorithm_name: str = "base") -> OrderIntegration:
    """Get company and algorithm-specific order integration instance"""
    global _order_integrations
    db_name = db_name or "default"
    integration_key = f"{db_name}_{algorithm_name}"

    if integration_key not in _order_integrations:
        _order_integrations[integration_key] = OrderIntegration(config, db_name, algorithm_name)
    return _order_integrations[integration_key]


def apply_route_ordering(routes: List[Dict[str, Any]], office_lat: float, office_lon: float,
                        config: Dict[str, Any] = None, db_name: str = None, algorithm_name: str = "base") -> List[Dict[str, Any]]:
    """
    Convenience function to apply optimal pickup ordering to routes

    Args:
        routes: List of route dictionaries
        office_lat, office_lon: Office coordinates
        config: Optional configuration dictionary
        db_name: Company database name for caching
        algorithm_name: Algorithm name for cache separation

    Returns:
        Enhanced routes with pickup_order applied
    """
    integration = get_order_integration(config, db_name, algorithm_name)
    return integration.apply_optimal_ordering(routes, office_lat, office_lon)
