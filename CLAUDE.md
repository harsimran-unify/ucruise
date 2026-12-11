# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A FastAPI service (ucruise) that assigns office-commute users to drivers, optimizes the routes, and sequences pickups. Users/drivers come from an external API; fine-grained pickup ordering is a TSP over the routing chain (cached haversine — the Google matrix engine was removed 2026-12-07).

One assignment engine: a **PyVRP global solve** (per-mode profiles) plus a safety mode that reuses that same solver core with a post-solve gender-pairing repair pass. The layering follows the MedicraftAI layout: **routes = HTTP glue, workflows = orchestration, services = algorithms, schemas = pydantic contracts, helpers = shared support** — one feature package (`app/features/assignment/`), no cross-feature imports.

## Commands

The project uses **uv** (see `pyproject.toml`, `.python-version`). All Python commands go through `uv run`:

```powershell
uv sync                                                # first setup / after dep changes
uv run uvicorn main:app --host 0.0.0.0 --port 5000 --reload   # from project root
```

Local end-to-end harness — scripts are CWD-independent (each derives the project root from its own location), so run them from anywhere. Layout: `localTesting/scripts/` (harness + validators), `localTesting/tests/` (unit/smoke tests), `localTesting/baseline/` (goldens + baseline metrics), `localTesting/captures/` (API captures); see `localTesting/README.md`. `run_and_view.py` starts the server, triggers an assignment, prints analytics, and opens the dashboard:

```powershell
uv run python localTesting/scripts/run_and_view.py [--source-id X --parameter 1 --string-param "Evening shift" --choice " "]
uv run python localTesting/tests/test_analysis.py    # direct in-process test, no HTTP layer; captures to localTesting/captures/
uv run python localTesting/scripts/baseline_metrics.py [--only <mode>]  # runs safety + all four solver profiles, writes localTesting/baseline/*.json
uv run python localTesting/scripts/validate_routing.py [--pairs 20]     # road-distance spot check per engine
uv run python localTesting/tests/test_solver_ordering.py              # unit test (ordering TSP)
uv run python localTesting/tests/test_solver_pipeline.py              # unit test (synthetic PyVRP instances)
uv run python localTesting/tests/test_safety_pipeline.py              # unit test (gender-pairing repair pass)
uv run python localTesting/tests/test_safety_e2e.py                   # smoke test (safety pipeline, synthetic payload)
```

**Response-parity checking:** `localTesting/baseline/golden_*.json` hold legacy-pipeline reference payloads (gitignored — they contain user PII, never commit). **They are frozen artifacts: the legacy pipeline they reference was deleted (2026-12-10), so new goldens can no longer be generated** — treat them as immutable reference data. Compare the solver outputs against them with:

```powershell
uv run python localTesting/scripts/diff_parity.py localTesting/baseline/golden_capacity.json outputs/drivers_and_routes_solver_capacity_optimization.json
```

(par files: golden_capacity ↔ `outputs/drivers_and_routes_solver_capacity_optimization.json`, golden_balance ↔ `..._balanced_optimization.json`, golden_road ↔ `..._road_aware_route_optimization.json`. The diff tolerates the solver's additive keys — top-level `metadata` and the per-route ordering metrics.)

There is no test suite or linter (an httpx dev-dependency enables FastAPI's TestClient for ad-hoc checks). Verification is manual: inspect the API response, the log output (stdout — in production `tail -f uvicorn.log`, in dev the console), and the dashboard at `http://localhost:5000/visualize` (served from `localTesting/visualize.html` — its ALGORITHM sidebar loads `/routes-all`, switches per-mode results in memory, and triggers `/reset-all` + one `/assign-one/{mode}/...` call per mode on the local_server wrapper; `/assign-drivers-all` still exists but the UI doesn't call it). Note: `localTesting/` is gitignored — dashboard/harness fixes don't reach the server copy automatically.

Key endpoints: `POST /assign-drivers/{source_id}/{parameter}/{string_param}/{choice}` (main assignment), `GET /routes` (last result — the full saved payload incl. unassigned pools/metadata), `GET /health`. The former `/pickup_order` + `/pickup_orderV2` endpoints were removed (2026-12-07) — pickup sequencing now happens only inside the assignment flow via the ordering layer. Locally only: `localTesting/local_server.py` wraps `main:app` with `/assign-drivers-all` (fetches once, then runs safety + all four solver profiles CONCURRENTLY on the same data — the runners accept `data=` and share a 60s fetch-once memo), `/assign-one/{mode}/...` (one mode, same memo, merged into the combined file; every runner is a standardized workflow entry point), `/reset-all`, and `/routes-all` — run via `localTesting/scripts/run_and_view.py`; never deployed.

## Configuration

- `.env` at project root (gitignored): `API_URL`, `API_AUTH_TOKEN` (external data API), `GOOGLE_MAPS_API_KEY` (currently unused — the Google matrix engine was removed 2026-12-07; kept in case a road engine returns).
- `config.json` lives in **`app/core/`**, beside its only reader `app/core/config.py` (`git mv`'d from the project root). Contents: `office_latitude/longitude`, `mode_configs.female_safety_optimization` (`min_male_required_for_female_safety`, `allow_female_only_assignment`), `solver` (runtime_seconds, seed, drop_penalty_km, vehicle_fixed_cost_km, `profiles` per mode incl. `safety` — each profile: `drop_penalty_km`, `vehicle_fixed_cost_km`, `required`, `rescue_dropped`, optional `max_rescue_km`), `routing` (`engines: ["osrm", "haversine"]`, cache settings, `osrm` sub-block: `enabled` — **the flip gate, false until the 20-pair spot check passes** (see docs/osrm-setup.md), `dataset_path`, `snap_radius_m`, `max_table_locations`). The former `solver.enabled` gate was removed (2026-12-11): the legacy pipeline it once switched to is gone, and nothing reads the flag. There is no `route_ordering` block — solver TSP is the only ordering optimizer and has no order cache.. All paths/config resolve through `app/core/config.py` (project-root-anchored via `__file__`, so CWD no longer matters) — **no other module opens config.json**.
- The legacy clustering/merging knobs are gone with the legacy pipelines.

## Assignment flow (main.py → workflows/assignment.py)

1. `POST /assign-drivers/...` (in `app/features/assignment/routes.py`) is HTTP glue: it calls the **workflow** `workflows/assignment.py::run_assignment`, which fetches users/drivers once via `load_env_and_fetch_data` (`helpers/data/external_api.py` — a GET to `{API_URL}/{source_id}/{parameter}/{string_param}/{choice}` with a Bearer token).
2. Dispatch (workflow):
   - `safety == 1` in the API response overrides everything → `services/safety.py` — the same PyVRP solve as the profiles (gender-blind) plus a post-solve gender-pairing repair pass (swap/move/insert users until every route carrying a female has ≥ `min_male_required` males; females on still-unsafe routes are demoted to unassigned) and a male-first sequencing rule (a female is never the first pickup — the first male stays aboard for every later boarding; decided 2026-12-03). Unknown/missing-gender users are never assigned (decided 2026-12-03; the old hardcoded first-name fallback is gone)
   - otherwise `ride_settings.pic_priority` (falling back to `drop_priority`): 1 → `capacity_optimization`, 2 → `balanced_optimization`, anything else → `road_aware_route_optimization` (2026-12-10 mode merge: the former `route_efficiency` profile was identical and merged into `road_aware_route_optimization`; the `route_efficiency_default` default-arm label is gone — default-priority responses now carry the road_aware label)
3. Services return raw results (routes + unassigned pools + metadata). The workflow stamps `price_book_id` (pricebook zone nearest the farthest assigned user — `helpers/pricebook/calculator.py`), builds the standardized payload through the pydantic schemas (`schemas/assignment_response.py` — field declaration order = JSON key order), saves `outputs/drivers_and_routes.json` (+ per-profile `outputs/drivers_and_routes_solver_{mode}.json`), and logs metrics. `GET /routes` reads the main file back.
4. `metadata` carries `engine/profile/solve_seconds/distance_source` (distance_source = the routing chain's best available engine — always `haversine` since the Google matrix removal). Output files are UTF-8.

## Structure (MedicraftAI layout — one feature)

```
main.py                                   FastAPI app + single router + lifespan (log session start); entry point "main:app"
app/core/
  config.py                               paths, .env credentials, config.json (cached), office coords, solver accessor
  config.json                             per-deployment values (moved beside its loader)
app/infrastructure/
  logging/logger.py                       session logger (stdout-only: INFO checkpoints to the console /
                                          uvicorn.log in prod; root WARNING handler covers handler-less
                                          module loggers; no log files are written)
  helpers → (none left: external_api moved under the feature)
app/features/assignment/
  routes.py                               HTTP glue: /assign-drivers, /routes, /visualize
  workflows/assignment.py                 THE orchestrator: fetch, dispatch, validate, pickup ordering (+ safety
                                          male-first sequencing), pricebook stamping, response build/save,
                                          legacy per-profile entry points for the harness
  schemas/
    assignment_response.py                pydantic v2 response contract (Route / AssignedUser / UnassignedUser /
                                          UnassignedDriver / AssignmentResponse)
  services/
    solver.py                             PyVRP global solve (`run_solver_assignment`, `solve_instance`) — pure algorithm
    safety.py                             same solve + gender-pairing repair pass + male-first sequencing — pure algorithm
  helpers/
    data/input_validation.py              validate_input_data (the input gatekeeper)
    data/external_api.py                  external API client (Bearer GET)
    data/output_builder.py                assembles payloads via schemas; saves outputs/drivers_and_routes*.json; logs metrics
    pricebook/calculator.py               pricebook nearest the farthest user → price_book_id (defaults to 1 on any gap)
    routing/                              distance chain: OSRM engine (in-process osrm-bindings, dataset built by
                                          dataset_builder/, gated by routing.osrm.enabled — see docs/osrm-setup.md)
                                          with cached haversine always last; (__init__, engine, osrm, cache)
    ordering/                             pickup sequencing: solver.py (TSP — the only optimizer); the ordering
                                          step is the workflow's _order_pickups (no order cache — TSP is free)
```

No `__init__.py` at `app/` top levels (implicit namespace packages); `routing/`, `ordering/` keep theirs; `pricebook/` and the other helper folders are namespace packages.

## Routing distances (helpers/routing/)

Engine chain, haversine always last: the **OSRM engine** (`osrm.py`, in-process via `osrm-bindings` — a main dependency since 2026-12-10, no extra needed: stable wheel on Linux/macOS, pinned dev wheel on Windows which bundles the CLI tools) answers distance matrices, **duration matrices** (`matrix_min`/`point_duration_min` — real travel minutes) and **Route-service road paths** (`route_path` — the polyline a cab will actually drive, for the dashboard's `POST /route-paths`) from a preprocessed dataset in `osrm-data/` (gitignored); **`routing.osrm.enabled` flipped to true on 2026-12-10 after the 20-pair spot check passed** (UC_unifytechsolutions Morning Shift: mean road/haversine ratio 1.39, median 1.34, 0/20 flagged — see `validate_routing.py`); see **docs/osrm-setup.md** for the full runbook. The dataset is built off-server by `app/features/assignment/dataset_builder/build_dataset.py` (default: Geofabrik northern-zone extract ~215 MB, md5-verified — carve/copy variants via flags) — a manual, user-triggered job. **OSRM datasets are platform-locked** (tar.hpp stamps the build OS; Windows-built files refuse to load on Linux): prod builds its own dataset ON the server (the Linux wheel bundles the CLI tools, `osmium` is a main dep) — copying a folder across platforms silently yields a haversine server. Prod received only the finished folder until the 2026-12-10 incident proved the rule. Any engine failure degrades per-cell to haversine, visible via `metadata.distance_source` ("osrm" vs "haversine") — a dataset that fails to LOAD at construction gets exactly one attempt per process, logs the real exception with traceback, then stays off (no per-call retries, `distance_source` flips to haversine immediately; the dataset path is anchored to the project root, not uvicorn's CWD). The disk routing cache is retired (see Caches). The Google matrix engine was removed 2026-12-07 (recoverable from git); OSRM fills that same slot with zero per-call cost.

## Caches

- Routing distance cache: **RETIRED 2026-12-10** (`routing.cache_enabled: false` — decided after prod served pre-OSRM haversine entries to the ordering TSP; every distance is now computed fresh each run). The `PointDistanceCache` code stays but is never constructed; if it is ever re-enabled, its lookup must first gain the engine-stamp guard (serve an entry only when its stamp matches the engine that would answer now — the cache module docstring has predicted this guard since its inception). `helpers/routing/cache/point_distances.json` (gitignored, holds PII) can be deleted wherever it exists.
- Runtime outputs land in **`outputs/`** (gitignored, auto-created on first save): `drivers_and_routes.json` (read back by `GET /routes`), per-profile `drivers_and_routes_solver_{mode}.json`, and the harness-only `drivers_and_routes_all.json` (written by `localTesting/local_server.py`). Filenames are defined once in `app/core/config.py` (`MAIN_OUTPUT_FILE`, `SOLVER_OUTPUT_FMT`, `ALL_OUTPUT_FILE`).
- The whole-result algorithm cache (`routesCache/`) was legacy-only and deleted.

## Pickup ordering (workflow step — helpers/ordering/)

Solver TSP only — the Google Directions optimizer was removed (2026-12-07; per-call billed, and until that day the old config bug made it silently primary), and the per-company order cache went with it: ordering is free (no API — it computes over the routing chain), so `_order_pickups` (workflows/assignment.py) runs the TSP fresh every run over the routing chain (starts from the driver, ends at the office); routes the TSP can't order keep their solver-assigned order (`ordering_source: solver_failed`/`solver_skipped`). Since 2026-12-11 the TSP cost is **travel time**, not km, and the costs are **sliced from the solve's prebuilt km+minute matrices** (`_distance_matrices` in `services/solver.py` — both matrices from ONE combined Table call (`annotations=duration,distance`; two calls if a wheel rejects the combined string) via `RoutingChain.matrix_both`, passed through the workflow as `result["distance_matrices"]`; the per-pair OSRM path is only the fallback for unresolvable ids): the 667-user UC_anubakshi balanced run went **233s → 53s** (ordering alone was 168s of per-pair re-queries). `route_duration_min`/`sequence_min_saved_vs_input` are real and, since 2026-12-11, actually emitted on every route in the response payload (they are declared on the `Route` schema; previously pydantic's extra-field ignore silently dropped them). OSRM per-event warnings are DEBUG: each run emits ONE `🛣️ OSRM data quality` line with the counts (snap-failed pins, ratio-flagged cells — from engine-counter deltas) and `metadata.data_quality` carries the same numbers. The dashboard's road lines come from the additive `POST /route-paths` endpoint (OSRM Route service polylines incl. the driver-home leg, any stop count, no Google billing) with the Google JS Directions renderer as fallback. Services stay pure — solver = solve, safety = solve + gender repair — and the safety male-first rule (`safety.apply_male_first_sequencing`) also runs in the workflow, after ordering.

## Solver pipeline (services/solver.py)

One PyVRP global solve: drivers are vehicle types (capacity, start depot = home, end depot = office), users are clients, distances from `helpers/routing/`. **Assignment policy is per-profile** via a `required` flag in each `solver.profiles` entry (decided 2026-12-10): required profiles (capacity, balanced, safety) keep the 2026-12-02 rule — when total fleet capacity >= user count, every client is REQUIRED and nobody is dropped; optional profiles (route_efficiency, road_aware) treat users as optional clients with prize = drop penalty — the solver may leave a user unassigned when their pickup costs more than the prize (smooth routes over coverage). Mode spec (2026-12-10, extended 2026-12-11): capacity = fewest fullest cabs (required, no zigzag guard — untouched by decision); balanced = everyone assigned, moderate consolidation + the scaled zigzag guard at a looser tolerance (rescue_dropped, zigzag 12/0.6); road_aware = THE efficiency mode — smooth direct routes, cab cost zero, unassigned tolerated (optional, zigzag 6/0.4); safety = required + gender repair, and since 2026-12-11 the same guard/rescue at balanced's tolerance (solve_with_rescue inside the safety pipeline, gender-blind; the repair pass still owns the min-male rule afterwards). Four modes total: the former `route_efficiency` profile was identical to road_aware and merged into it (2026-12-10); road_aware's matrix becomes road-true when an engine lands in the routing chain. When capacity is genuinely insufficient, every profile falls back to optional (required clients with too few seats would be infeasible) and the solver drops the farthest users instead of failing. **Outlier rescue pass** (`solve_with_rescue`, decided 2026-12-10): profiles with `rescue_dropped: true` (road_aware) run a second solve for users the zigzag guard dropped — idle cabs only, clients required, zero fixed cost, huge prize — so each gets a DIRECT route (nearby dropped users share a cab only when that's the cheaper direct option); a user stays unassigned only when no idle cab can seat them or the optional `max_rescue_km` cap trips. Rationale: zigzag (route shape) and coverage (assigned vs not) are separate decisions — a far user gets their own direct cab, not a detour through someone's route and not a silent drop. **Scaled zigzag guard + detour audit** (decided 2026-12-11): profiles with `zigzag_base_km` (+ `zigzag_ratio`; road_aware ships 6.0/0.4) give each client an INDIVIDUAL prize — base + ratio × their own road-direct to the office — instead of a flat drop_penalty_km (near users tolerate only small detours; the flat 40 km prize was why near routes wandered). `solve_with_rescue` then runs the **detour audit**: every user in a multi-user route whose marginal detour (the km their stop adds to the tour) exceeds the same tolerance is yanked into the rescue pool for a direct cab; solo routes are exempt (no zigzag by construction). `metadata.rescue` carries `yanked` + `restored` + `route_detours` (per-route `route_km`/`detour_km` — the number behind "is this road efficient?"). **Restore guarantee** (decided 2026-12-11): a yanked user the rescue could not seat (no idle cab, or the `max_rescue_km` cap tripped) is returned to their original route at their original position — a displaced user never becomes unassigned, in any profile (coverage beats smoothness; that is what keeps the required modes 13/13). **Stop criterion**: `solver.stop: {"kind": "no_improvement", "max_iterations", "max_runtime_seconds"}` (active in config) ends the solve after N non-improving iterations with a MaxRuntime backstop — seeded solves are reproducible across machines, unlike pure wall-clock stops (the MaxRuntime lottery showed as server≠local partitions). **Driver pre-filter** (dormant): `solver.prefilter` (`min_fleet_size` 50, `max_driver_office_km` 80) prunes drivers beyond the road-km cap in one cheap Table call BEFORE the big matrix — built for the 2000-fleet companies, a no-op below the trigger. The safety mode calls `solve_instance` directly (sharing the km matrix) and then enforces the min-male pairing rule in a repair pass — see `services/safety.py`. The per-profile entry points the harness calls live in `workflows/assignment.py`.

## Gotchas

- `uvicorn main:app` must stay the entry point (localTesting's scripts/run_and_view.py and deployment rely on it).
- `string_param` can contain spaces (e.g. `Evening shift`) — URL-encode it when calling the API.
- `pydantic` is on **v2** (migrated from v1 on 2026-12-11: `root_validator(pre=True)` → `model_validator(mode="before")`, `.dict()` → `.model_dump()`; no `pydantic-settings`). Field declaration order = JSON key order remains load-bearing (v2 `model_dump()` emits fields in declaration order, same as v1), and the legacy None-filling semantics are preserved (`Optional` fields always present, the five pass-through keys omitted when None). v1 is EOL — this closes the sanctioned migration.
- The response contract is the pydantic schema: field declaration order = JSON key order; `Optional` fields produce the legacy None-filling; malformed payloads raise → standard error response (stricter than the legacy warn-only behavior, deliberate). Since 2026-12-11 the ordering-layer per-route metrics (`ordering_source`, `route_distance_km`, `route_duration_min`, `sequence_km_saved_vs_input`, `sequence_min_saved_vs_input`) are declared on `Route` — before that they were computed, merged into each route, and silently dropped by pydantic's extra-field ignore. `diff_parity.py` tolerates them as solver-only additive keys.
- Logging is stdout-only (2026-12-08): the session logger (`route_assignment`, INFO, `propagate=False`) prints compact checkpoint lines to the console — `uvicorn.log` in production via the deploy script's `>> uvicorn.log 2>&1` redirect — and a root-logger WARNING handler covers the handler-less stdlib module loggers (config, pricebook, routing, cache). No `logs/` files are written anymore; errors log with full tracebacks (`exc_info=True` in the workflow catch blocks). History = uvicorn.log itself.
- The old CWD gotcha is retired: runtime outputs go to `outputs/`, and config, `.env`, caches all resolve from the project root via `app/core/config.py` regardless of CWD. The localTesting harness scripts are CWD-independent too (each derives the project root from its own `__file__`).
- `localTesting/` is gitignored — the dashboard, goldens, and harness fixes never propagate to a deployed server copy automatically.
- Runtime artifacts (output JSONs, the routing distance cache) are gitignored and hold user PII — never re-track them.
