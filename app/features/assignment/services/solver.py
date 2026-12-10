"""
Solver service — the assignment algorithm core (Phase 3 of the
solver-migration plan). See docs/route-optimization-research.md and
docs/solver-migration-report.md.

One global PyVRP solve; every mode is a profile of the same model:

  - Every driver is a vehicle type with capacity (seats), starting at their
    own depot (home coordinates) and ending at the shared office depot —
    PyVRP 0.14+ supports per-vehicle-type start/end depots natively.
  - Every user is a client with demand 1 seat and a prize equal to
    the profile's drop penalty. Per-profile assignment policy ("required"
    flag, decided 2026-12-10): required profiles mark every client
    REQUIRED when the fleet can seat everyone (nobody dropped); optional
    profiles let the solver drop a user whose pickup costs more than the
    prize (smooth routes over coverage). When capacity is genuinely
    insufficient, every profile falls back to optional — required clients
    with too few seats would make the instance infeasible.
  - Distances come from the routing helpers (helpers/routing): the Google
    matrix engine when enabled, cached haversine otherwise.
  - Profiles (app/core/config.json "solver".profiles) differ by vehicle
    fixed cost, drop penalty, and the required flag:
      capacity_optimization         - high fixed cost, required: fewest,
                                      fullest cabs, everyone assigned
      balanced_optimization         - middle fixed cost, required: everyone
                                      assigned, moderate consolidation
      route_efficiency              - low fixed cost, optional: smooth
                                      direct routes, more cabs fine, users
                                      may stay unassigned
      road_aware_route_optimization - route_efficiency twin; the road
                                      matrix applies when a road engine
                                      is enabled
  - Rescue pass (decided 2026-12-10): profiles with "rescue_dropped": true
    (route_efficiency spec) never leave a user behind while an idle cab
    exists — users dropped by the zigzag guard get their own DIRECT routes
    on idle cabs in a second solve; a user stays unassigned only when no
    idle cab can seat them (or the optional max_rescue_km cap trips).
    Zigzag (route shape) and coverage (assigned vs not) are separate
    decisions.
  - Pickup ordering is applied by the workflow (workflows/assignment.py)
    on top of the returned routes — ordering is orchestration, not part
    of the solve.

Orchestration lives in workflows/assignment.py (Medicraft pattern): this
module receives an already-fetched + validated API payload and returns the
assignment result (routes + unassigned pools + metadata). It never fetches,
never saves files, and does not stamp pricebooks — the workflow owns those
steps.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

from app.core import config
from app.infrastructure.logging.logger import get_logger
from app.features.assignment.helpers.routing import get_routing_chain

logger = get_logger()


def _driver_seats(driver: Dict[str, Any]) -> int:
    raw = driver.get("capacity")
    try:
        seats = int(raw) if raw is not None else 4
    except (TypeError, ValueError):
        seats = 4
    return max(1, seats)


def _user_records(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    users = []
    for u in data.get("users") or []:
        try:
            users.append({
                "user_id": str(u.get("id", "")),
                "latitude": float(u["latitude"]),
                "longitude": float(u["longitude"]),
                "office_distance": float(u.get("office_distance") or 0.0),
                "first_name": u.get("first_name"),
                "last_name": u.get("last_name"),
                "email": u.get("email"),
                "phone": u.get("phone"),
                "address": u.get("address"),
                "employee_shift": u.get("employee_shift"),
                "shift_type": u.get("shift_type"),
            })
        except (KeyError, TypeError, ValueError):
            logger.warning(f"Skipping user with unusable fields: {u.get('id')}")
    return users


def _driver_records(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "drivers" in data:
        pool = (data["drivers"].get("driversUnassigned") or [])
    else:
        pool = data.get("driversUnassigned") or []
    drivers = []
    seen = set()
    for d in pool:
        try:
            did = str(d.get("id", ""))
            if did in seen:
                continue  # duplicates are allowed upstream; one vehicle each
            seen.add(did)
            drivers.append({
                "driver_id": did,
                "vehicle_id": str(d.get("vehicle_id", "") or ""),
                "latitude": float(d["latitude"]),
                "longitude": float(d["longitude"]),
                "capacity": _driver_seats(d),
                "first_name": d.get("first_name"),
                "last_name": d.get("last_name"),
                "email": d.get("email"),
                "vehicle_name": d.get("vehicle_name"),
                "vehicle_no": d.get("vehicle_no"),
                "chasis_no": d.get("chasis_no"),
                "color": d.get("color"),
                "registration_no": d.get("registration_no"),
                "shift_type_id": d.get("shift_type_id"),
                "office_distance": d.get("office_distance"),
                "phone": d.get("phone"),
                "address": d.get("address"),
                "employee_shift": d.get("employee_shift"),
                "shift_type": d.get("shift_type"),
            })
        except (KeyError, TypeError, ValueError):
            logger.warning(f"Skipping driver with unusable fields: {d.get('id')}")
    return drivers


def solve_instance(users: List[Dict[str, Any]],
                   drivers: List[Dict[str, Any]],
                   office: Tuple[float, float],
                   profile: Dict[str, Any],
                   runtime_seconds: float,
                   seed: int,
                   km_matrix: Optional[List[List[float]]] = None
                   ) -> Tuple[List[List[int]], List[int]]:
    """Global solve. Returns (routes_as_client_index_lists, dropped_client_idxs).

    Each route is ordered pickups for the driver whose vehicle-type index
    matches the route's position in the returned list (index = driver idx).

    Assignment policy (per-profile "required" flag, decided 2026-12-10):
    required profiles keep the assign-all rule — when the fleet can
    physically seat every user, all clients are REQUIRED and nobody is
    dropped. Optional profiles treat users as OPTIONAL clients with
    prize = drop penalty: a user whose pickup costs more than the prize
    stays unassigned (route_efficiency spec — smooth routes over
    coverage). When capacity is genuinely insufficient every profile goes
    optional, so the solver drops the least-attractive (farthest) users
    instead of failing on an infeasible instance.
    """
    from pyvrp import Model
    from pyvrp.stop import MaxRuntime

    n_users = len(users)
    if not users or not drivers:
        return [], list(range(n_users))

    total_seats = sum(int(d.get("capacity") or 0) for d in drivers)
    capacity_ok = total_seats >= n_users
    # Per-profile assignment policy ("required" flag, decided 2026-12-10):
    # required profiles (capacity, balanced, safety) keep the assign-all
    # rule; optional profiles (route_efficiency, road_aware) let the solver
    # drop users whose pickup costs more than the drop penalty. Capacity
    # insufficiency always forces optional (required clients with too few
    # seats would be infeasible).
    profile_required = bool(profile.get("required",
                                        config.SOLVER_PROFILE_DEFAULT["required"]))
    assign_all = capacity_ok and profile_required

    drop_penalty_m = int(round(profile.get("drop_penalty_km",
                                            config.SOLVER_PROFILE_DEFAULT["drop_penalty_km"]) * 1000))
    fixed_cost_m = int(round(profile.get("vehicle_fixed_cost_km",
                                         config.SOLVER_PROFILE_DEFAULT["vehicle_fixed_cost_km"]) * 1000))

    # Distance matrix over users + drivers + office, via the RoutingChain
    # (cached haversine now; road distances when an engine is enabled).
    # Callers that already built the matrix (the safety pipeline shares it
    # with its repair pass) can pass it in to skip the rebuild.
    coords = [(u["latitude"], u["longitude"]) for u in users] + \
             [(d["latitude"], d["longitude"]) for d in drivers] + [office]
    if km_matrix is None:
        chain = get_routing_chain()
        km_matrix = chain.matrix_km(coords)
    matrix = [[0 if i == j else max(1, int(round((km or 0.0) * 1000)))
               for j, km in enumerate(row)] for i, row in enumerate(km_matrix)]
    office_idx = n_users + len(drivers)

    mod = Model()
    locs = [mod.add_location(lon, lat) for lat, lon in coords]  # x=lon, y=lat

    office_depot = mod.add_depot(location=locs[office_idx], name="office")
    home_depots = [mod.add_depot(location=locs[n_users + d], name=f"home_{d}")
                   for d in range(len(drivers))]

    clients = []
    for i, u in enumerate(users):
        clients.append(mod.add_client(
            location=locs[i], delivery=1, required=assign_all,
            prize=drop_penalty_m, name=f"u_{u['user_id']}"))
    if assign_all:
        logger.info(f"🧩 Fleet capacity {total_seats} >= {n_users} users: "
                    "assigning everyone (no drops)")
    elif capacity_ok:
        logger.info(f"🧩 Fleet capacity {total_seats} >= {n_users} users, "
                    f"profile allows drops (prize {drop_penalty_m / 1000:.0f} km): "
                    "users may stay unassigned for smoother routes")

    for d, depot in enumerate(home_depots):
        mod.add_vehicle_type(
            num_available=1, capacity=drivers[d]["capacity"],
            start_depot=depot, end_depot=office_depot,
            fixed_cost=fixed_cost_m, name=f"d_{drivers[d]['driver_id']}")

    for i, a in enumerate(locs):
        for j, b in enumerate(locs):
            if i == j:
                mod.add_edge(a, b, distance=0)
            else:
                mod.add_edge(a, b, distance=matrix[i][j])

    res = mod.solve(stop=MaxRuntime(runtime_seconds), seed=seed, display=False)

    routes: List[List[int]] = [[] for _ in drivers]
    visited = set()
    for route in res.best.routes():
        driver_idx = route.vehicle_type()
        if 0 <= driver_idx < len(routes):
            stops = [a.idx for a in route if a.is_client()]
            routes[driver_idx] = stops
            visited.update(stops)
    dropped = [i for i in range(n_users) if i not in visited]
    return routes, dropped


def solve_with_rescue(users: List[Dict[str, Any]],
                      drivers: List[Dict[str, Any]],
                      office: Tuple[float, float],
                      profile: Dict[str, Any],
                      runtime_seconds: float,
                      seed: int,
                      km_matrix: Optional[List[List[float]]] = None
                      ) -> Tuple[List[List[int]], List[int], Dict[str, int]]:
    """Pass-1 solve + optional rescue pass (decided 2026-12-10).

    Pass 1 is the plain solve_instance (profile knobs: zigzag guard via the
    drop penalty, consolidation via the fixed cost). Profiles with
    "rescue_dropped": true then run a SECOND solve for the users pass 1
    dropped: idle cabs only, clients required, zero fixed cost, huge prize —
    every rescued user gets a DIRECT route (cab home -> pickups -> office);
    the solver pairs nearby dropped users onto one cab only when that is
    the cheaper direct option. Users stay unassigned only when no idle cab
    can seat them (capacity exhausted) or the optional "max_rescue_km"
    profile cap trips.

    Returns (routes_by_driver, dropped, rescue_stats) — same route format
    as solve_instance, plus stats for metadata:
      {"re_routed": n, "still_unassigned": n, "cabs_used": n}
    """
    n_users, n_drivers = len(users), len(drivers)
    if km_matrix is None:
        chain = get_routing_chain()
        coords = [(u["latitude"], u["longitude"]) for u in users] + \
                 [(d["latitude"], d["longitude"]) for d in drivers] + [office]
        km_matrix = chain.matrix_km(coords)

    routes_by_driver, dropped = solve_instance(
        users, drivers, office, profile, runtime_seconds, seed,
        km_matrix=km_matrix)

    stats = {"re_routed": 0, "still_unassigned": len(dropped), "cabs_used": 0}
    if not dropped or not profile.get(
            "rescue_dropped", config.SOLVER_PROFILE_DEFAULT["rescue_dropped"]):
        return routes_by_driver, dropped, stats

    dropped_idxs = sorted(dropped)
    used = {d for d, stops in enumerate(routes_by_driver) if stops}
    idle = [d for d in range(n_drivers) if d not in used]
    if not idle:
        logger.info(f"🛟 Rescue pass skipped: {len(dropped_idxs)} user(s) "
                    "dropped but no idle cab remains")
        return routes_by_driver, dropped, stats

    logger.info(f"🛟 Rescue pass: {len(dropped_idxs)} dropped user(s), "
                f"{len(idle)} idle cab(s) — direct routes")

    rescue_users = [users[i] for i in dropped_idxs]
    rescue_drivers = [drivers[d] for d in idle]
    office_idx = n_users + n_drivers
    idx_map = dropped_idxs + idle + [office_idx]
    sub_matrix = [[km_matrix[a][b] for b in idx_map] for a in idx_map]

    # Required clients + zero fixed cost + huge prize: serve everyone who
    # fits (pairing nearby users when cheaper), drop only on real capacity
    # shortage. The tiny instance converges fast — cap its runtime.
    rescue_profile = {"drop_penalty_km": 100000.0,
                      "vehicle_fixed_cost_km": 0.0,
                      "required": True}
    rescue_routes, rescue_dropped = solve_instance(
        rescue_users, rescue_drivers, office, rescue_profile,
        min(float(runtime_seconds), 1.0), seed, km_matrix=sub_matrix)

    max_rescue_km = profile.get("max_rescue_km")
    still_dropped = {dropped_idxs[i] for i in rescue_dropped}
    for pos, stops in enumerate(rescue_routes):
        if not stops:
            continue
        d = idle[pos]
        global_stops = [dropped_idxs[i] for i in stops]
        if max_rescue_km is not None:
            home = n_users + d
            km = km_matrix[home][global_stops[0]]
            for a, b in zip(global_stops, global_stops[1:]):
                km += km_matrix[a][b]
            km += km_matrix[global_stops[-1]][office_idx]
            if km > float(max_rescue_km):
                logger.warning(f"🛟 Rescue route on {drivers[d]['driver_id']} "
                               f"exceeds max_rescue_km ({km:.1f} > "
                               f"{float(max_rescue_km)}) - users stay unassigned")
                still_dropped.update(global_stops)
                continue
        routes_by_driver[d] = global_stops
        stats["re_routed"] += len(global_stops)
        stats["cabs_used"] += 1

    final_dropped = sorted(still_dropped)
    stats["still_unassigned"] = len(final_dropped)
    logger.info(f"🛟 Rescue done: {stats['re_routed']} user(s) on direct "
                f"routes ({stats['cabs_used']} cab(s)), "
                f"{len(final_dropped)} still unassigned")
    return routes_by_driver, final_dropped, stats


def run_solver_assignment(source_id: str,
                          parameter: int = 1,
                          string_param: str = "",
                          choice: str = "",
                          mode: str = "route_efficiency",
                          data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One solver run for the given profile mode.

    `data` is REQUIRED — the workflow (workflows/assignment.py) fetches and
    validates it. Returns the raw assignment result; the workflow stamps
    pricebooks, builds the standard response, and saves files. Raises on
    failure (the workflow converts that into a standard error response).
    """
    label = mode  # labels == config solver.profiles keys (canonical mode names)
    logger.debug(f"🧩 Starting SOLVER assignment ({mode}) for {source_id}")

    if not data:
        raise ValueError("No data returned by the external API")

    cfg = config.solver_config()
    profile = config.solver_profile(mode)

    users = _user_records(data)
    drivers = _driver_records(data)
    office = config.office_coordinates(data)
    if not users or not drivers:
        raise ValueError(f"Empty instance: {len(users)} users, {len(drivers)} drivers")

    t0 = time.time()
    routes_by_driver, dropped, rescue_stats = solve_with_rescue(
        users, drivers, office, profile,
        float(cfg.get("runtime_seconds", 3.0)), int(cfg.get("seed", 1)))
    solve_seconds = time.time() - t0
    logger.info(f"🧩 PyVRP solved in {solve_seconds:.2f}s: "
                f"{len(users) - len(dropped)} assigned, {len(dropped)} dropped")

    routes: List[Dict[str, Any]] = []
    used_drivers = set()
    for d_idx, stops in enumerate(routes_by_driver):
        if not stops:
            continue
        d = drivers[d_idx]
        used_drivers.add(d_idx)
        assigned = []
        for rank, c_idx in enumerate(stops, 1):
            u = dict(users[c_idx])
            u["pickup_order"] = rank
            assigned.append(u)
        routes.append({
            "driver_id": d["driver_id"],
            "vehicle_id": d["vehicle_id"],
            "latitude": d["latitude"],
            "longitude": d["longitude"],
            "capacity": d["capacity"],
            "first_name": d.get("first_name"),
            "last_name": d.get("last_name"),
            "email": d.get("email"),
            "vehicle_name": d.get("vehicle_name"),
            "vehicle_no": d.get("vehicle_no"),
            "chasis_no": d.get("chasis_no"),
            "color": d.get("color"),
            "registration_no": d.get("registration_no"),
            "shift_type_id": d.get("shift_type_id"),
            "assigned_users": assigned,
        })

    unassigned_users = [dict(users[i]) for i in dropped]
    unassigned_drivers = [dict(drivers[d_idx])
                          for d_idx in range(len(drivers))
                          if d_idx not in used_drivers]

    metadata = {
        "engine": "pyvrp",
        "profile": profile,
        "solve_seconds": round(solve_seconds, 3),
        "distance_source": get_routing_chain().best_engine_name(),
        "rescue": rescue_stats,
    }
    return {
        "mode": label,
        "routes": routes,
        "unassigned_users": unassigned_users,
        "unassigned_drivers": unassigned_drivers,
        "metadata": metadata,
        "company": data.get("company"),
        "shift": data.get("shift"),
    }


def solver_enabled() -> bool:
    return config.solver_enabled()
