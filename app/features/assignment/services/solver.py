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
  - Distances come from the routing helpers (helpers/routing): OSRM when
    the engine is up, haversine otherwise.
  - Profiles (app/core/config.json "solver".profiles) differ by vehicle
    fixed cost, drop penalty, and the required flag:
      capacity_optimization         - high fixed cost, required: fewest,
                                      fullest cabs, everyone assigned
      balanced_optimization         - middle fixed cost, required: everyone
                                      assigned, moderate consolidation
      road_aware_route_optimization - THE efficiency mode (the former
                                      route_efficiency profile merged into
                                      it, 2026-12-10): zero fixed cost,
                                      optional, rescue pass
  - Rescue pass (decided 2026-12-10): profiles with "rescue_dropped": true
    (road_aware spec) never leave a user behind while an idle cab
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
    seen = set()
    for u in data.get("users") or []:
        try:
            uid = str(u.get("id", ""))
            if uid in seen:
                # Mirror the driver rule: duplicates are skipped, one seat each
                # (a duplicated user would otherwise take two seats, collide
                # in the ordering layer's user_idx map, and collapse a safety
                # route through its id->index rebuild).
                logger.warning(f"Skipping duplicate user id: {uid}")
                continue
            seen.add(uid)
            users.append({
                "user_id": uid,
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


def _solve_stop(runtime_seconds: float, stop_cfg: Optional[Dict[str, Any]]):
    """PyVRP stop criterion. Default stays the wall-clock MaxRuntime; when
    the solver config sets "stop": {"kind": "no_improvement", ...} the solve
    ends after that many non-improving iterations (seed-reproducible across
    machines — a pure time stop finds different solutions on different
    hardware), with a generous MaxRuntime backstop."""
    from pyvrp.stop import MaxRuntime, MultipleCriteria, NoImprovement
    if stop_cfg and stop_cfg.get("kind") == "no_improvement":
        return MultipleCriteria([
            NoImprovement(int(stop_cfg.get("max_iterations", 300))),
            MaxRuntime(float(stop_cfg.get("max_runtime_seconds", runtime_seconds))),
        ])
    return MaxRuntime(runtime_seconds)


def solve_instance(users: List[Dict[str, Any]],
                   drivers: List[Dict[str, Any]],
                   office: Tuple[float, float],
                   profile: Dict[str, Any],
                   runtime_seconds: float,
                   seed: int,
                   km_matrix: Optional[List[List[float]]] = None,
                   stop_cfg: Optional[Dict[str, Any]] = None
                   ) -> Tuple[List[List[int]], List[int]]:
    """Global solve. Returns (routes_as_client_index_lists, dropped_client_idxs).

    Each route is ordered pickups for the driver whose vehicle-type index
    matches the route's position in the returned list (index = driver idx).

    Assignment policy (per-profile "required" flag, decided 2026-12-10):
    required profiles keep the assign-all rule — when the fleet can
    physically seat every user, all clients are REQUIRED and nobody is
    dropped. Optional profiles treat users as OPTIONAL clients: a user
    whose pickup costs more than their prize stays unassigned (road_aware
    spec — smooth routes over coverage). When capacity is genuinely
    insufficient every profile goes optional, so the solver drops the
    least-attractive (farthest) users instead of failing on an infeasible
    instance.

    Scaled zigzag guard (decided 2026-12-11): a profile carrying
    "zigzag_base_km" (+ optional "zigzag_ratio") gives each client an
    INDIVIDUAL prize — base + ratio × their own road distance to the
    office — instead of one flat number for everyone. Near users tolerate
    only small detours (their routes stay tight chains or they are dropped
    to the rescue pass for a solo direct cab); far users keep a realistic
    tolerance. Profiles without the keys keep the flat drop_penalty_km.
    """
    from pyvrp import Model

    n_users = len(users)
    if not users or not drivers:
        return [], list(range(n_users))

    total_seats = sum(int(d.get("capacity") or 0) for d in drivers)
    capacity_ok = total_seats >= n_users
    # Per-profile assignment policy ("required" flag, decided 2026-12-10):
    # required profiles (capacity, balanced, safety) keep the assign-all
    # rule; the optional profile (road_aware) lets the solver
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
    zig_base = profile.get("zigzag_base_km",
                           config.SOLVER_PROFILE_DEFAULT.get("zigzag_base_km"))
    zig_ratio = float(profile.get("zigzag_ratio",
                                  config.SOLVER_PROFILE_DEFAULT.get("zigzag_ratio") or 0.0))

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

    # Per-client prizes (scaled zigzag guard) — computed from the same
    # matrix the solve consumes, so each user's tolerance is their own
    # base + ratio × road-direct.
    prizes_m: List[int] = []
    if zig_base is not None:
        for i in range(n_users):
            direct_km = float(km_matrix[i][office_idx] or 0.0)
            prizes_m.append(max(1, int(round(
                (float(zig_base) + zig_ratio * direct_km) * 1000))))
        if not assign_all:
            logger.info(f"🧩 Scaled zigzag guard: prize = {float(zig_base):.0f} km "
                        f"+ {zig_ratio:.1f} × road-direct (per user)")
    else:
        prizes_m = [drop_penalty_m] * n_users

    mod = Model()
    locs = [mod.add_location(lon, lat) for lat, lon in coords]  # x=lon, y=lat

    office_depot = mod.add_depot(location=locs[office_idx], name="office")
    home_depots = [mod.add_depot(location=locs[n_users + d], name=f"home_{d}")
                   for d in range(len(drivers))]

    clients = []
    for i, u in enumerate(users):
        clients.append(mod.add_client(
            location=locs[i], delivery=1, required=assign_all,
            prize=prizes_m[i], name=f"u_{u['user_id']}"))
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

    res = mod.solve(stop=_solve_stop(runtime_seconds, stop_cfg),
                    seed=seed, display=False)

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


def _audit_routes(routes_by_driver: List[List[int]],
                  n_users: int, n_drivers: int,
                  km_matrix: List[List[float]],
                  tol_base: float, tol_ratio: float,
                  users: List[Dict[str, Any]],
                  drivers: List[Dict[str, Any]]) -> List[int]:
    """Detour audit (decided 2026-12-11): for every user in a multi-user
    route, the marginal detour — the km their stop adds to the tour
    (telescoping decomposition of route length) — versus the scaled
    tolerance base + ratio × their road-direct to the office. Users above
    tolerance are removed from their route and returned; a route emptied
    entirely stays empty (its driver becomes idle for the rescue pass).
    Solo routes are skipped: a direct cab has no zigzag by construction."""
    office_idx = n_users + n_drivers
    yanked: List[int] = []
    for d, stops in enumerate(routes_by_driver):
        if len(stops) < 2:
            continue
        seq = [n_users + d] + stops + [office_idx]
        removed: List[int] = []
        for k, u in enumerate(stops):
            prev, nxt = seq[k], seq[k + 2]
            marginal = (km_matrix[prev][u] + km_matrix[u][nxt]
                        - km_matrix[prev][nxt])
            tol = tol_base + tol_ratio * float(km_matrix[u][office_idx] or 0.0)
            if marginal > tol:
                removed.append(u)
                logger.info(
                    f"🛣️ Detour audit: user {users[u]['user_id']} yanked "
                    f"from {drivers[d]['driver_id']} (marginal detour "
                    f"{marginal:.1f} km > tolerance {tol:.1f} km)")
        if removed:
            routes_by_driver[d] = [s for s in stops if s not in removed]
            yanked.extend(removed)
    return yanked


def _restore_yanked(routes_by_driver: List[List[int]],
                    yanked: List[int],
                    unseated: set,
                    orig_pos: Dict[int, Tuple[int, int]]) -> List[int]:
    """Put yanked users the rescue could not seat back into their original
    route at their original position. Returns the restored user indices."""
    restored: List[int] = []
    for u in sorted(yanked):
        if u in unseated and u in orig_pos:
            d, pos = orig_pos[u]
            routes_by_driver[d].insert(min(pos, len(routes_by_driver[d])), u)
            unseated.discard(u)
            restored.append(u)
    if restored:
        logger.info(f"🛟 Restore: {len(restored)} yanked user(s) returned to "
                    "their original routes (no free cab could seat them)")
    return restored


def solve_with_rescue(users: List[Dict[str, Any]],
                      drivers: List[Dict[str, Any]],
                      office: Tuple[float, float],
                      profile: Dict[str, Any],
                      runtime_seconds: float,
                      seed: int,
                      km_matrix: Optional[List[List[float]]] = None,
                      stop_cfg: Optional[Dict[str, Any]] = None
                      ) -> Tuple[List[List[int]], List[int], Dict[str, Any]]:
    """Pass-1 solve + detour audit + rescue pass (decided 2026-12-10/11).

    Pass 1 is the plain solve_instance (zigzag guard via per-client prizes,
    consolidation via the fixed cost). Profiles with "rescue_dropped": true
    then run the DETOUR AUDIT (decided 2026-12-11): for every user still in
    a multi-user route, their marginal detour — the km their stop adds to
    the tour — is compared against the same scaled tolerance the prize used
    (base + ratio × road-direct). Users above tolerance are YANKED from the
    route into the rescue pool: zigzag (route shape) and coverage (assigned
    vs not) are separate decisions, and a user whose shared route wanders
    gets their own DIRECT cab instead of staying in a detour. The rescue
    solve then gives the dropped/yanked pool direct routes on idle cabs —
    nearby dropped users share only when that is the cheaper direct option.
    Users stay unassigned only when no idle cab can seat them (capacity
    exhausted) or the optional "max_rescue_km" profile cap trips. The audit
    needs the scaled keys ("zigzag_base_km"); flat-prize profiles skip it.

    Returns (routes_by_driver, dropped, rescue_stats) — same route format
    as solve_instance, plus stats for metadata:
      {"re_routed", "still_unassigned", "cabs_used", "yanked",
       "route_detours": [{"driver_id", "route_km", "detour_km"}, ...]}
    """
    n_users, n_drivers = len(users), len(drivers)
    if km_matrix is None:
        chain = get_routing_chain()
        coords = [(u["latitude"], u["longitude"]) for u in users] + \
                 [(d["latitude"], d["longitude"]) for d in drivers] + [office]
        km_matrix = chain.matrix_km(coords)

    routes_by_driver, dropped = solve_instance(
        users, drivers, office, profile, runtime_seconds, seed,
        km_matrix=km_matrix, stop_cfg=stop_cfg)

    stats: Dict[str, Any] = {"re_routed": 0, "still_unassigned": len(dropped),
                             "cabs_used": 0, "yanked": 0, "restored": 0}
    if not profile.get(
            "rescue_dropped", config.SOLVER_PROFILE_DEFAULT["rescue_dropped"]):
        stats["still_unassigned"] = len(dropped)
        _stamp_route_detours(routes_by_driver, drivers, n_users, n_drivers,
                             km_matrix, stats)
        return routes_by_driver, dropped, stats

    office_idx = n_users + n_drivers
    zig_base = profile.get("zigzag_base_km",
                           config.SOLVER_PROFILE_DEFAULT.get("zigzag_base_km"))
    zig_ratio = float(profile.get("zigzag_ratio",
                                  config.SOLVER_PROFILE_DEFAULT.get("zigzag_ratio") or 0.0))

    # Where every user rode BEFORE the audit — the restore guarantee (below)
    # returns yanked users here when the rescue cannot seat them.
    orig_pos = {u: (d, p)
                for d, stops in enumerate(routes_by_driver)
                for p, u in enumerate(stops)}

    # -- detour audit: yank zigzaggy users out of shared routes --------------
    yanked: List[int] = []
    if zig_base is not None:
        yanked = _audit_routes(routes_by_driver, n_users, n_drivers,
                               km_matrix, float(zig_base), zig_ratio,
                               users, drivers)
        if yanked:
            logger.info(f"🛣️ Detour audit: {len(yanked)} user(s) yanked to "
                        "the rescue pool for direct cabs")
        stats["yanked"] = len(yanked)

    all_dropped = sorted(set(dropped) | set(yanked))
    stats["still_unassigned"] = len(all_dropped)
    if not all_dropped:
        _stamp_route_detours(routes_by_driver, drivers, n_users, n_drivers,
                             km_matrix, stats)
        return routes_by_driver, all_dropped, stats

    dropped_idxs = sorted(all_dropped)
    used = {d for d, stops in enumerate(routes_by_driver) if stops}
    idle = [d for d in range(n_drivers) if d not in used]
    if not idle:
        # Restore guarantee (decided 2026-12-11): yanked users had a feasible
        # route — with no free cab they go back rather than become unassigned
        # (coverage beats smoothness in every profile).
        restored = _restore_yanked(routes_by_driver, yanked,
                                   set(dropped_idxs), orig_pos)
        stats["restored"] = len(restored)
        final_dropped = sorted(set(dropped_idxs) - set(restored))
        stats["still_unassigned"] = len(final_dropped)
        _stamp_route_detours(routes_by_driver, drivers, n_users, n_drivers,
                             km_matrix, stats)
        return routes_by_driver, final_dropped, stats

    logger.info(f"🛟 Rescue pass: {len(dropped_idxs)} dropped user(s), "
                f"{len(idle)} idle cab(s) — direct routes")

    rescue_users = [users[i] for i in dropped_idxs]
    rescue_drivers = [drivers[d] for d in idle]
    office_idx = n_users + n_drivers
    # idle holds driver POSITIONS (0..m-1); the matrix indexes drivers at
    # n_users + d. Slice the sub-matrix over [dropped users..., idle drivers'
    # REAL matrix rows..., office] — raw positions would map each idle driver
    # onto some user's row and the rescue would pick cabs by garbage
    # distances (fixed 2026-12-11).
    idx_map = dropped_idxs + [n_users + d for d in idle] + [office_idx]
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

    # Restore guarantee (decided 2026-12-11): yanked users the rescue could
    # not seat (no cab / max_rescue_km trip) return to their original route
    # instead of becoming unassigned.
    restored = _restore_yanked(routes_by_driver, yanked, still_dropped, orig_pos)
    stats["restored"] = len(restored)
    final_dropped = sorted(still_dropped)
    stats["still_unassigned"] = len(final_dropped)
    _stamp_route_detours(routes_by_driver, drivers, n_users, n_drivers,
                         km_matrix, stats)
    logger.info(f"🛟 Rescue done: {stats['re_routed']} user(s) on direct "
                f"routes ({stats['cabs_used']} cab(s)), "
                f"{len(final_dropped)} still unassigned")
    return routes_by_driver, final_dropped, stats


def _stamp_route_detours(routes_by_driver: List[List[int]],
                         drivers: List[Dict[str, Any]],
                         n_users: int, n_drivers: int,
                         km_matrix: List[List[float]],
                         stats: Dict[str, Any]) -> None:
    """Per-route road-detour score for metadata: route length minus the
    straight home->office drive. Telescoping equals the sum of every
    member's marginal detour, so this is 'how many km the pickups added to
    this cab's commute' — the number behind 'is this road efficient?'."""
    if n_drivers == 0:
        return
    office_idx = n_users + n_drivers
    detours = []
    for d, stops in enumerate(routes_by_driver):
        if not stops:
            continue
        seq = [n_users + d] + stops + [office_idx]
        route_km = sum(km_matrix[a][b] for a, b in zip(seq, seq[1:]))
        detours.append({
            "driver_id": drivers[d]["driver_id"],
            "route_km": round(route_km, 1),
            "detour_km": round(route_km - float(km_matrix[n_users + d][office_idx] or 0.0), 1),
        })
    if detours:
        stats["route_detours"] = detours


def _prefilter_drivers(drivers: List[Dict[str, Any]],
                       office: Tuple[float, float],
                       max_office_km: float) -> Tuple[List[Dict[str, Any]], int]:
    """Driver-pool pre-filter (decided 2026-12-11, dormant for small fleets):
    one cheap Table call (drivers + office) answers every driver's road
    distance to the office; drivers beyond max_office_km are excluded BEFORE
    the big N×N matrix is built. For a 2000-driver company this keeps the
    matrix inside max_table_locations and the solve tractable; below the
    fleet-size trigger this never runs. Pruned drivers are log-only — they
    were never candidates, so they do not appear as unassigned."""
    if not drivers:
        return drivers, 0
    chain = get_routing_chain()
    coords = [office] + [(d["latitude"], d["longitude"]) for d in drivers]
    km = chain.matrix_km(coords)
    kept: List[Dict[str, Any]] = []
    pruned = 0
    for j, d in enumerate(drivers, start=1):
        to_office = max(float(km[0][j] or 0.0), float(km[j][0] or 0.0))
        if to_office > max_office_km:
            pruned += 1
            logger.info(f"🪶 Pre-filter: driver {d['driver_id']} excluded "
                        f"({to_office:.0f} km road from office > "
                        f"{max_office_km:.0f} km cap)")
        else:
            kept.append(d)
    if pruned:
        logger.info(f"🪶 Pre-filter: {pruned} driver(s) pruned, "
                    f"{len(kept)} kept for the solve")
    return kept, pruned


def _data_quality_summary(chain, before: Dict[str, dict]) -> Optional[Dict[str, int]]:
    """Per-run OSRM data-quality delta from the engines' counters (decided
    2026-12-11: per-event warnings are DEBUG; each run logs ONE line with
    the counts). Returns {"snap_failed_pins": n, "ratio_flagged_cells": n}
    or None when this run had no quality issues."""
    delta: Dict[str, int] = {}
    for s in chain.get_stats():
        b = before.get(s.get("name"), {})
        for key, label in (("snap_flags", "snap_failed_pins"),
                           ("ratio_flags", "ratio_flagged_cells")):
            d = int(s.get(key) or 0) - int(b.get(key) or 0)
            if d > 0:
                delta[label] = delta.get(label, 0) + d
    if not delta:
        return None
    parts = []
    if delta.get("snap_failed_pins"):
        parts.append(f"{delta['snap_failed_pins']} pin(s) could not snap to a "
                     "road (haversine fallback for their pairs)")
    if delta.get("ratio_flagged_cells"):
        parts.append(f"{delta['ratio_flagged_cells']} cell(s) exceeded the "
                     "3.0x road/straight ratio bound (straight-line used)")
    logger.warning(f"🛣️ OSRM data quality this run: " + "; ".join(parts))
    return delta


def _distance_matrices(users: List[Dict[str, Any]],
                       drivers: List[Dict[str, Any]],
                       office: Tuple[float, float]) -> Dict[str, Any]:
    """km + travel-minute matrices over [users..., drivers..., office], built
    ONCE and sliced per route by the ordering layer (2026-12-11 perf fix:
    ordering used to re-query OSRM per pair — ~170s of the 233s wall on a
    667-user run; slicing the prebuilt matrix cuts that to ~1-2s). The
    ordering layer falls back to per-pair queries when this is absent or a
    route's users/driver cannot be resolved to matrix indices."""
    chain = get_routing_chain()
    coords = [(u["latitude"], u["longitude"]) for u in users] + \
             [(d["latitude"], d["longitude"]) for d in drivers] + [office]
    # ONE engine round trip for both matrices (OSRM answers distance+duration
    # in a single Table call; engines that can't combine fall back to two).
    km, mins = chain.matrix_both(coords)
    return {
        "km": km,
        "min": mins,
        "user_idx": {u["user_id"]: i for i, u in enumerate(users)},
        "driver_idx": {d["driver_id"]: len(users) + i
                       for i, d in enumerate(drivers)},
        "office_idx": len(users) + len(drivers),
    }


def run_solver_assignment(source_id: str,
                          parameter: int = 1,
                          string_param: str = "",
                          choice: str = "",
                          mode: str = "road_aware_route_optimization",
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

    # OSRM data-quality counters are captured before any chain use this run
    # (pre-filter included) so the summary line counts THIS run only.
    chain_stats_before = {s.get("name"): dict(s)
                          for s in get_routing_chain().get_stats()}

    # Driver-pool pre-filter (dormant below the fleet-size trigger).
    prefilter_meta = None
    pre_cfg = cfg.get("prefilter") or {}
    if len(drivers) >= int(pre_cfg.get("min_fleet_size", 10**9)):
        drivers, pruned = _prefilter_drivers(
            drivers, office, float(pre_cfg.get("max_driver_office_km", 80.0)))
        prefilter_meta = {"pruned": pruned, "kept": len(drivers),
                          "min_fleet_size": int(pre_cfg.get("min_fleet_size", 10**9)),
                          "max_office_km": float(pre_cfg.get("max_driver_office_km", 80.0))}
        if not drivers:
            raise ValueError("Pre-filter excluded every driver "
                             "(max_driver_office_km too tight?)")

    # Distance matrices built once for BOTH the solve and the ordering layer
    # (solve consumes the km matrix; the workflow's ordering step slices
    # both per route instead of re-querying OSRM per pair).
    matrices = _distance_matrices(users, drivers, office)

    t0 = time.time()
    routes_by_driver, dropped, rescue_stats = solve_with_rescue(
        users, drivers, office, profile,
        float(cfg.get("runtime_seconds", 3.0)), int(cfg.get("seed", 1)),
        km_matrix=matrices["km"], stop_cfg=cfg.get("stop"))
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
    if prefilter_meta is not None:
        metadata["prefilter"] = prefilter_meta
    quality = _data_quality_summary(get_routing_chain(), chain_stats_before)
    if quality is not None:
        metadata["data_quality"] = quality
    return {
        "mode": label,
        "routes": routes,
        "unassigned_users": unassigned_users,
        "unassigned_drivers": unassigned_drivers,
        "metadata": metadata,
        "distance_matrices": matrices,
        "company": data.get("company"),
        "shift": data.get("shift"),
    }
