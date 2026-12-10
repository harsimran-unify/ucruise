# OSRM setup & operations runbook

How the road-distance engine works, who builds its data, and how to
refresh/deploy it. Decided 2026-12-10; supersedes the "haversine only"
state that followed the Google matrix engine removal (2026-12-07).

## Architecture (one paragraph)

The routing chain (`app/features/assignment/helpers/routing/`) keeps its
engine-slot design: the **OSRM engine** (`routing/osrm.py`, in-process via
`osrm-bindings`, zero per-call cost) is tried first; **cached haversine**
stays the always-on fallback — the chain fills any cell OSRM can't route
with haversine, and `metadata.distance_source` reports which engine
actually answered. The map dataset (`osrm-data/tricity.osrm*`) is built
off-server by `app/features/assignment/dataset_builder/build_dataset.py`
and deployed as plain files. The server never downloads anything and runs
no new processes: uvicorn + one folder + one pip extra.

## The flip gate (do not skip)

`routing.osrm.enabled` in `app/core/config.json` is **false** until the
spot check passes:

1. Build the dataset (below).
2. Set `routing.osrm.enabled: true` locally.
3. `uv run python localTesting/scripts/validate_routing.py --pairs 20` —
   eyeball the road-vs-haversine ratios (expect ~1.1–1.6× for the
   tricity road network; FLAG rows beyond 3× deserve a look at those pins)
   and the snap warnings.
4. If the check passes, keep `enabled: true` and deploy. To roll back,
   set it false — the chain silently returns to haversine-only.

## Building the dataset (dev machine, manual trigger)

One-time setup: `uv sync` — osrm-bindings and osmium are main dependencies
(no extra needed). Windows gets the pinned dev wheel, which bundles the
full CLI toolchain; the stable Linux wheel covers prod.

Build (the only command you'll ever need):

```powershell
uv run python app/features/assignment/dataset_builder/build_dataset.py
```

Downloads Geofabrik's **northern-zone** India extract (~215 MB,
daily-refreshed, md5-verified, cached for re-runs — covers the tricity
with a huge buffer, **no carving and no osmium needed**) → bundled
`python -m osrm extract/partition/customize` with the vendored car
profile → copies the result to `osrm-data/`. ~10–20 min, ~4 GB RAM.
Alternatives (`--pbf`/`--pbf-url` for a BBBike tighter extract,
`--carve` for the WSL osmium path) and all options:
`app/features/assignment/dataset_builder/README.md`.

## Deploying to prod

1. Pull code and `uv sync` on the server (osrm-bindings is a main
   dependency — no extra needed).
2. Copy `osrm-data/` to the server at the same project-root-relative path.
3. Set `routing.osrm.enabled: true` in the server's `app/core/config.json`.
4. Restart the service (the engine probe runs at startup; the dataset
   itself is loaded at the first assignment).

Resource expectations: dataset ~0.3–1 GB on disk; **~0.3–1.5 GB RAM inside
the uvicorn process** (measured after the first build — size the extract
buffer accordingly). Queries are milliseconds at shift scale; a 10,000×10,000
matrix takes seconds, so pool-scale matrices are non-events.

## Refresh cadence

OSM changes (new roads, fixed one-ways) land in Geofabrik daily. Re-run
the build monthly-ish, redeploy `osrm-data/`, restart. Future upgrade:
map-match fleet GPS traces (OSRM `/match`) into per-segment speeds and
re-run `python -m osrm customize` for a genuine tricity traffic profile.

## Failure semantics

Any engine failure (missing dataset, missing package, corrupt files, table
error) degrades to haversine per-cell — the system keeps working, and
`metadata.distance_source: "haversine"` makes the degradation visible in
every saved run. Snap failures beyond 200 m and road/straight ratio
outliers are logged and counted in engine stats.

## Licensing

OSM data is ODbL: attribution is owed only if map data is exposed beyond
internal use. The vendored car profile is BSD-2-Clause (see
`dataset_builder/profiles/SOURCE.md`).
