"""
Safety pipeline — PyVRP solve + gender-pairing repair pass.

Phase 1 reuses the exact solver core the four profiles use
(solver_pipeline.solve_instance): drivers are vehicle types (capacity,
home start depot, office end depot), users are clients, distances come
from the RoutingChain (OSRM / Google / cached haversine). This replaces
the former hand-rolled DBSCAN-cluster -> rescue -> merge heuristic chain
(haversine-only, ~2700 lines, with dataset-specific hacks); assignment
quality now matches the solver profiles.

Phase 2 enforces the one rule PyVRP cannot express — every route that
carries a female must carry >= min_male_required males — as a post-solve
repair pass over the solver's routes:

  swap    a female from an unsafe route trades seats with a male from a
          route that stays safe after donating him (both keep riding)
  move    a female relocates to a route that already has enough males
          and a spare seat
  insert  an unassigned (solver-dropped) male takes a spare seat on an
          unsafe route; an unassigned female takes a spare seat on a
          route that is/will-stay safe
  demote  females on any route still unsafe after repair become
          unassigned (safety over assignment); emptied routes release
          their driver back to the unassigned pool

Candidates are ranked by added route distance over the km matrix already
built for the solve; the cheapest feasible candidate is applied first,
repeated until no route violates.

Sequencing rule (decided 2026-12-03): a female is never the FIRST pickup.
With a single drop (the office) nobody leaves the cab mid-route, so a male
in pickup position 1 is aboard for every later boarding — each female then
rides with a male already on the vehicle instead of alone with the driver.
Enforced after the ordering layer; the cheapest male is promoted to the
front and pickup_order re-stamped.

Unknown/missing gender users are NEVER assigned — they go straight to
unassignedUsers (decided 2026-12-03). The former hardcoded first-name
fallback for gender detection is gone: gender comes only from the API's
`gender` field, case-insensitive "female"/"male".

Config (config.json -> mode_configs.female_safety_optimization):
  min_male_required_for_female_safety   males required alongside any
                                        female on a route (default 1)
  allow_female_only_assignment          permit female-only routes
                                        (default false)

Solver profile: config.json -> solver.profiles.safety (unknown profile
names fall back to SOLVER_PROFILE_DEFAULT, same as the other modes).
"""

import time
from typing import Any, Dict, List, Optional, Tuple

from app.core import config
from app.infrastructure.logging.logger import get_logger
from app.infrastructure.ordering.order_integration import get_order_integration
from app.infrastructure.source_api import load_env_and_fetch_data
from app.features.assignment.helpers.data_access import validate_input_data
from app.features.assignment.helpers.pricebook.pricebook_calculator import calculate_pricebook_id
from app.features.assignment.helpers.response_builder import (
    build_standard_response,
    create_error_response,
    log_response_metrics,
    save_standardized_response,
)
# Same-package reuse of the solver core (records, global solve).
from app.features.assignment.services.solver_pipeline import (
    _driver_records,
    _user_records,
    solve_instance,
)

logger = get_logger()

SAFETY_PROFILE_NAME = "safety"
SAFETY_OUTPUT_FILE = "drivers_and_routes.json"


# ================== CONFIGURATION ==================

def _pairing_config() -> Tuple[int, bool]:
    """(min_male_required, allow_female_only) from mode_configs."""
    cfg = config.get_config()
    safety_cfg = (cfg.get("mode_configs") or {}).get("female_safety_optimization") or {}
    try:
        min_male = max(0, int(safety_cfg.get("min_male_required_for_female_safety", 1)))
    except (TypeError, ValueError):
        min_male = 1
    allow_female_only = bool(safety_cfg.get("allow_female_only_assignment", False))
    return min_male, allow_female_only


def _gender_map(data: Dict[str, Any]) -> Dict[str, str]:
    """user_id -> 'female' | 'male'; anything else (unknown/missing/empty)
    is absent from the map, which means the user is never assigned."""
    gmap: Dict[str, str] = {}
    for u in data.get("users") or []:
        uid = str(u.get("id", ""))
        gender = str(u.get("gender") or "").strip().lower()
        if gender in ("female", "male"):
            gmap[uid] = gender
    return gmap


# ================== GENDER-PAIRING REPAIR ==================

def repair_gender_pairing(
    routes_by_driver: List[List[int]],
    dropped: List[int],
    genders: List[str],
    capacities: List[int],
    km_matrix: List[List[float]],
    n_users: int,
    min_male: int,
    allow_female_only: bool,
) -> Tuple[List[List[int]], set, List[int], Dict[str, int]]:
    """Enforce the min-male pairing rule on the solver's routes.

    Returns (routes_by_driver, remaining_dropped_set, demoted_user_idxs,
    stats). User indices refer to the assignable-users list the matrix was
    built over; route index d corresponds to drivers[d].
    """
    stats = {"swaps": 0, "moves": 0, "inserts": 0, "demoted_females": 0}
    dropped_set = set(dropped)
    demoted: List[int] = []
    office_idx = n_users + len(capacities)

    def females(stops: List[int]) -> List[int]:
        return [i for i in stops if genders[i] == "female"]

    def males(stops: List[int]) -> List[int]:
        return [i for i in stops if genders[i] == "male"]

    def unsafe(stops: List[int]) -> bool:
        return (len(females(stops)) > 0
                and len(males(stops)) < min_male
                and not allow_female_only)

    def route_km(stops: List[int], d: int) -> float:
        """driver home -> stops in order -> office (driver->office constant
        leg excluded; it is identical for every candidate)."""
        if not stops:
            return 0.0
        home = n_users + d
        total = km_matrix[home][stops[0]]
        for a, b in zip(stops, stops[1:]):
            total += km_matrix[a][b]
        return total + km_matrix[stops[-1]][office_idx]

    def best_insertion(stops: List[int], d: int, u: int) -> Tuple[float, List[int]]:
        """(added km, new stop order) for inserting u at the cheapest position."""
        base = route_km(stops, d)
        best_delta, best_stops = float("inf"), list(stops)
        for p in range(len(stops) + 1):
            cand = stops[:p] + [u] + stops[p:]
            delta = route_km(cand, d) - base
            if delta < best_delta:
                best_delta, best_stops = delta, cand
        return best_delta, best_stops

    max_iterations = 8 * n_users + 32
    for _ in range(max_iterations):
        violating = [d for d in range(len(capacities))
                     if routes_by_driver[d] and unsafe(routes_by_driver[d])]

        # Re-seat dropped females into compatible routes — worth doing even
        # when nothing violates (e.g. allow_female_only with spare seats).
        for f in sorted(dropped_set):
            if genders[f] != "female":
                continue
            best: Optional[Tuple[float, int, List[int]]] = None
            for t in range(len(capacities)):
                t_stops = routes_by_driver[t]
                if len(t_stops) >= capacities[t]:
                    continue
                if not allow_female_only and len(males(t_stops)) < min_male:
                    continue
                delta, new_stops = best_insertion(t_stops, t, f)
                if best is None or delta < best[0]:
                    best = (delta, t, new_stops)
            if best is not None:
                routes_by_driver[best[1]] = best[2]
                dropped_set.discard(f)
                stats["inserts"] += 1
                logger.info(f"🛡️ Repair: inserted unassigned female #{f} "
                            f"into route {best[1]} (+{best[0]:.2f} km)")

        if not violating:
            break

        candidates: List[Tuple[float, str, tuple]] = []

        # swap: female out of an unsafe route, male in from a donor route
        for r in violating:
            r_stops = routes_by_driver[r]
            if len(males(r_stops)) + 1 < min_male:
                continue  # one male won't fix this route (min_male > 1)
            for u in females(r_stops):
                r_without = [x for x in r_stops if x != u]
                for t in range(len(capacities)):
                    if t == r:
                        continue
                    t_stops = routes_by_driver[t]
                    # donor must still satisfy the rule after donating one male
                    if len(males(t_stops)) - 1 < min_male:
                        continue
                    for m in males(t_stops):
                        t_without = [x for x in t_stops if x != m]
                        delta_r, r_new = best_insertion(r_without, r, m)
                        delta_t, t_new = best_insertion(t_without, t, u)
                        cost = delta_r + delta_t
                        candidates.append((cost, "swap", (r_new, t_new, r, t)))

        # move: female -> route that already has enough males and a spare seat
        for r in violating:
            for u in females(routes_by_driver[r]):
                for t in range(len(capacities)):
                    if t == r:
                        continue
                    t_stops = routes_by_driver[t]
                    if len(males(t_stops)) < min_male:
                        continue
                    if len(t_stops) >= capacities[t]:
                        continue
                    delta, new_stops = best_insertion(t_stops, t, u)
                    candidates.append((delta, "move", (new_stops, t, u, r)))

        # insert: unassigned male takes a spare seat on an unsafe route
        for r in violating:
            r_stops = routes_by_driver[r]
            if len(r_stops) >= capacities[r]:
                continue
            for m in sorted(dropped_set):
                if genders[m] != "male":
                    continue
                delta, new_stops = best_insertion(r_stops, r, m)
                candidates.append((delta, "insert_male", (new_stops, r, m)))

        if not candidates:
            break

        cost, kind, payload = min(candidates, key=lambda c: c[0])
        if kind == "swap":
            r_new, t_new, r, t = payload
            routes_by_driver[r], routes_by_driver[t] = r_new, t_new
            stats["swaps"] += 1
            logger.info(f"🛡️ Repair: swapped female into route {t} / male "
                        f"into route {r} (+{cost:.2f} km)")
        elif kind == "move":
            new_stops, t, u, r = payload
            routes_by_driver[t] = new_stops
            routes_by_driver[r] = [x for x in routes_by_driver[r] if x != u]
            stats["moves"] += 1
            logger.info(f"🛡️ Repair: moved female #{u} from route {r} "
                        f"to route {t} (+{cost:.2f} km)")
        else:  # insert_male
            new_stops, r, m = payload
            routes_by_driver[r] = new_stops
            dropped_set.discard(m)
            stats["inserts"] += 1
            logger.info(f"🛡️ Repair: inserted unassigned male #{m} into "
                        f"route {r} (+{cost:.2f} km)")

    # Final sweep — demote females from any route still unsafe (safety over
    # assignment). With min_male=1 violating routes are all-female, so they
    # empty out and their driver is released.
    for d in range(len(capacities)):
        stops = routes_by_driver[d]
        if stops and unsafe(stops):
            still_unsafe = females(stops)
            demoted.extend(still_unsafe)
            stats["demoted_females"] += len(still_unsafe)
            routes_by_driver[d] = males(stops)  # keeps any males when min_male > 1
            logger.warning(f"🛡️ Repair: route {d} still unsafe after repair - "
                           f"demoted {len(still_unsafe)} female(s) to unassigned")

    return routes_by_driver, dropped_set, demoted, stats


# ================== SEQUENCING RULE ==================

def enforce_male_first_pickup(routes: List[Dict[str, Any]],
                              genders_by_id: Dict[str, str],
                              id_to_idx: Dict[str, int],
                              driver_idx_by_id: Dict[str, int],
                              km_matrix: List[List[float]],
                              n_users: int) -> int:
    """Safety sequencing rule (decided 2026-12-03): a female is never the
    FIRST pickup. Nobody leaves the cab mid-route (single drop = office),
    so a male in position 1 is aboard for every later pickup — each female
    then boards with a male already on the vehicle, not alone with the
    driver.

    Runs AFTER the ordering layer (which optimizes pure distance and may
    put a female first). For each mixed route whose first pickup is female,
    the male whose move to the front adds the fewest km is promoted; the
    remaining stops keep their optimized relative order. pickup_order is
    re-stamped 1..n. Returns the number of routes reordered.
    """
    office_idx = n_users + len(driver_idx_by_id)

    def route_km(home_idx: int, stops: List[int]) -> float:
        if not stops:
            return 0.0
        total = km_matrix[home_idx][stops[0]]
        for a, b in zip(stops, stops[1:]):
            total += km_matrix[a][b]
        return total + km_matrix[stops[-1]][office_idx]

    reordered = 0
    for route in routes:
        users = route.get("assigned_users") or []
        if len(users) < 2:
            continue
        gs = [genders_by_id.get(str(u.get("user_id"))) for u in users]
        if "female" not in gs or "male" not in gs or gs[0] == "male":
            continue

        stops = [id_to_idx[str(u.get("user_id"))] for u in users]
        home_idx = n_users + driver_idx_by_id.get(str(route.get("driver_id")), 0)
        best_km, best_order = None, None
        for p, s in enumerate(stops):
            if gs[p] != "male":
                continue
            cand = [s] + [x for i, x in enumerate(stops) if i != p]
            km = route_km(home_idx, cand)
            if best_km is None or km < best_km:
                best_km, best_order = km, cand
        if best_order is None:
            continue

        by_idx = {id_to_idx[str(u.get("user_id"))]: u for u in users}
        route["assigned_users"] = [by_idx[s] for s in best_order]
        for rank, u in enumerate(route["assigned_users"], 1):
            u["pickup_order"] = rank
        reordered += 1
        logger.info(f"🛡️ Sequencing: route {route.get('driver_id')} first "
                    f"pickup moved to a male (+{best_km:.2f} km route)")

    return reordered


# ================== MAIN ENTRY POINT ==================

def run_safety_assignment_simplified(source_id: str,
                                     parameter: int = 1,
                                     string_param: str = "",
                                     choice: str = "",
                                     data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Safety mode: PyVRP solve (gender-blind) + gender-pairing repair.

    `data` may carry an already-fetched API payload (the HTTP dispatch
    fetches once for mode selection); when omitted the payload is fetched.
    """
    start_time = time.time()
    logger.info(f"🛡️ Starting SAFETY assignment (solver + repair) for {source_id}")

    try:
        if data is None:
            data = load_env_and_fetch_data(source_id, parameter, string_param, choice)
        if not data:
            raise ValueError("No data returned by the external API")
        validate_input_data(data)

        cfg = config.solver_config()
        profile = config.solver_profile(SAFETY_PROFILE_NAME)
        min_male, allow_female_only = _pairing_config()
        logger.info(f"🛡️ Pairing rule: every route with a female needs "
                    f">= {min_male} male(s) "
                    f"(allow_female_only={allow_female_only})")

        all_users = _user_records(data)
        drivers = _driver_records(data)
        office = config.office_coordinates(data)
        if not all_users or not drivers:
            raise ValueError(f"Empty instance: {len(all_users)} users, "
                             f"{len(drivers)} drivers")

        # Gender partition — unknown/missing gender is never assigned.
        gmap = _gender_map(data)
        assignable: List[Dict[str, Any]] = []
        genders: List[str] = []
        unassigned_users: List[Dict[str, Any]] = []
        for u in all_users:
            g = gmap.get(u["user_id"])
            if g in ("female", "male"):
                assignable.append(u)
                genders.append(g)
            else:
                logger.warning(f"🛡️ User {u['user_id']}: unknown/missing "
                               f"gender - never assigned (safety policy)")
                unassigned_users.append(dict(u))

        n = len(assignable)
        solve_seconds = 0.0
        routes_by_driver: List[List[int]] = [[] for _ in drivers]
        dropped: set = set(range(n))
        km_matrix: Optional[List[List[float]]] = None
        stats: Dict[str, int] = {"swaps": 0, "moves": 0, "inserts": 0,
                                 "demoted_females": 0,
                                 "male_first_reorders": 0}

        female_count = genders.count("female")
        male_count = n - female_count

        if n == 0 or (female_count > 0 and male_count == 0
                      and not allow_female_only):
            # Nobody to solve, or females that can never satisfy the rule.
            logger.warning(f"🛡️ No viable assignment: {n} assignable users "
                           f"(females={female_count}, males={male_count})")
            unassigned_users.extend(dict(u) for u in assignable)
            assignable = []
            dropped = set()
        else:
            # Same matrix the solve uses, shared with the repair pass.
            from app.infrastructure.routing import get_routing_chain
            chain = get_routing_chain()
            coords = [(u["latitude"], u["longitude"]) for u in assignable] + \
                     [(d["latitude"], d["longitude"]) for d in drivers] + [office]
            km_matrix = chain.matrix_km(coords)

            t0 = time.time()
            routes_by_driver, dropped_list = solve_instance(
                assignable, drivers, office, profile,
                float(cfg.get("runtime_seconds", 3.0)),
                int(cfg.get("seed", 1)), km_matrix=km_matrix)
            solve_seconds = time.time() - t0
            logger.info(f"🛡️ PyVRP solved in {solve_seconds:.2f}s: "
                        f"{n - len(dropped_list)} assigned, "
                        f"{len(dropped_list)} dropped")

            routes_by_driver, dropped, demoted, stats = repair_gender_pairing(
                routes_by_driver, dropped_list, genders,
                [d["capacity"] for d in drivers], km_matrix, n,
                min_male, allow_female_only)
            if demoted:
                unassigned_users.extend(dict(assignable[i]) for i in demoted)
            logger.info(f"🛡️ Repair done: {stats['swaps']} swaps, "
                        f"{stats['moves']} moves, {stats['inserts']} inserts, "
                        f"{stats['demoted_females']} demoted")

        routes: List[Dict[str, Any]] = []
        used_drivers = set()
        for d_idx, stops in enumerate(routes_by_driver):
            if not stops:
                continue
            d = drivers[d_idx]
            used_drivers.add(d_idx)
            assigned = []
            for rank, c_idx in enumerate(stops, 1):
                u = dict(assignable[c_idx])
                u["pickup_order"] = rank
                assigned.append(u)
            route = {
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
            }
            route["price_book_id"] = calculate_pricebook_id(
                route=route, data=data,
                company_lat=office[0], company_lon=office[1], logger=logger)
            routes.append(route)

        # Everyone still dropped by the solver joins the unassigned pool.
        unassigned_users.extend(dict(assignable[i]) for i in sorted(dropped))
        unassigned_drivers = [dict(drivers[d_idx])
                              for d_idx in range(len(drivers))
                              if d_idx not in used_drivers]

        # Road-truth ordering on top of the final sequences (same layer the
        # solver profiles use; "safety" keeps its own ordering cache).
        try:
            integration = get_order_integration(db_name=source_id,
                                                algorithm_name="safety")
            routes = integration.apply_optimal_ordering(
                routes, office[0], office[1])
        except Exception as order_error:
            logger.warning(f"Ordering layer skipped ({order_error}); "
                           "keeping solver sequences")

        # Safety sequencing: no female is ever the first pickup on a mixed
        # route (a male boards first and stays aboard for every pickup).
        if routes and assignable and km_matrix is not None:
            id_to_idx = {str(u["user_id"]): i
                         for i, u in enumerate(assignable)}
            driver_idx_by_id = {d["driver_id"]: i
                                for i, d in enumerate(drivers)}
            stats["male_first_reorders"] = enforce_male_first_pickup(
                routes, gmap, id_to_idx, driver_idx_by_id, km_matrix, n)

        assigned_total = sum(len(r["assigned_users"]) for r in routes)
        logger.info(f"🛡️ Safety assignment complete: {len(routes)} routes, "
                    f"{assigned_total} assigned, "
                    f"{len(unassigned_users)} unassigned")

        execution_time = time.time() - start_time
        response = build_standard_response(
            status="true",
            execution_time=execution_time,
            routes=routes,
            unassigned_users=unassigned_users,
            unassigned_drivers=unassigned_drivers,
            optimization_mode="female_safety",
            parameter=parameter,
            company=data.get("company"),
            shift=data.get("shift"),
            string_param=string_param,
            choice=choice,
            metadata={
                "engine": "pyvrp+safety_repair",
                "profile": profile,
                "solve_seconds": round(solve_seconds, 3),
                "distance_source": "routing_chain",
                "pairing": {
                    "min_male_required": min_male,
                    "allow_female_only": allow_female_only,
                },
                "repair": stats,
            },
        )
        save_standardized_response(response, SAFETY_OUTPUT_FILE)
        log_response_metrics(response, "female_safety")
        return response

    except Exception as e:
        logger.error(f"Safety assignment failed: {e}", exc_info=True)
        return create_error_response(
            error_message=f"Safety assignment failed: {e}",
            execution_time=time.time() - start_time,
            optimization_mode="female_safety",
            parameter=parameter,
            string_param=string_param,
            choice=choice,
        )


def run_assignment_safety(source_id: str, parameter: int = 1,
                          string_param: str = "", choice: str = "",
                          data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Alias kept for the localTesting harness and dispatch table."""
    return run_safety_assignment_simplified(source_id, parameter,
                                            string_param, choice, data=data)
