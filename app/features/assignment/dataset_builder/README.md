# dataset_builder — OSRM map dataset pipeline (LOCAL ONLY, never on the server)

Builds the road dataset that the routing chain's OSRM engine
(`app/features/assignment/helpers/routing/osrm.py`) loads in-process.
Everything here runs on a dev machine — **the server only ever receives
the finished `osrm-data/` folder** (no internet fetching, no Docker, no
tools on prod).

Two build paths:

| path | OS | carve | notes |
|---|---|---|---|
| **Geofabrik northern-zone** (default, fully scriptable) | any — Windows native ✓ | none needed | zone extract covers the tricity with a huge buffer; ~215 MB |
| BBBike / `--carve` alternatives | any / WSL | server-side / `osmium extract` | for a tighter region (lower engine RAM); BBBike needs your email once |

On Windows the osrm-bindings wheel is the pinned dev build
(`26.10.0.post1.dev0`) — the only Windows build, and it bundles the full
CLI toolchain (`osrm-extract/partition/customize .exe`). Same upstream
osrm-backend version as the stable Linux wheel on prod, so datasets stay
cross-compatible.

## One-time setup

```powershell
uv sync                        # Windows: pinned dev wheel with bundled tools
```

(WSL: plain `uv sync` gets the stable Linux wheel — only needed for the
`--carve` tight-bbox path.)

**Datasets are platform-locked** — OSRM's storage stamps the build OS and
refuses to load files built elsewhere (Windows-built files fail on Linux
with `tar.hpp` "File is incompatible"). Build on the same platform that
will serve: the prod server builds its own dataset (see
docs/osrm-setup.md → Deploying to prod).

## Build (manual trigger — monthly-ish, whenever you want fresher roads)

```powershell
uv run python app/features/assignment/dataset_builder/build_dataset.py
```

Default path: downloads Geofabrik's **northern-zone** India extract
(~215 MB, daily-refreshed, md5-verified, cached in `work/` for re-runs —
it covers all of northern India including the tricity with a huge buffer,
so **no carving and no osmium needed**) → runs the bundled
`python -m osrm extract/partition/customize` pipeline with the vendored
`profiles/car.lua` → copies the dataset to `<project root>/osrm-data/`.

Budget (tricity-scale zone): ~10–20 min, ~4 GB RAM, ~1.5 GB disk
(delete `work/` afterwards to reclaim it; it's gitignored).

Alternatives:
- `--pbf <file>` / `--pbf-url <url>` — build from any ready regional
  extract (e.g. a free [BBBike](https://extract.bbbike.org) custom bbox
  order) for a tighter region.
- `--carve` — legacy path: download ALL-India (~2 GB) and carve a tight
  office bbox with osmium (needs osmium-tool, Linux/WSL). Tighter dataset,
  lower engine RAM; only worth it if the zone feels heavy.
- `--force-download` — ignore the cached extract.

## Files

| path | what |
|---|---|
| `build_dataset.py` | the pipeline (stdlib-only; reads office coords from `app/core/config.json`) |
| `profiles/car.lua` + `profiles/lib/*.lua` | OSRM routing profile, vendored from Project-OSRM/osrm-backend @ v26.10.0 (see `profiles/SOURCE.md`) |
| `work/` (gitignored) | download + intermediate files |
| output: `<project root>/osrm-data/tricity.osrm*` (gitignored) | the dataset the engine loads |

## Refresh

OSM changes (new roads, fixed one-ways) land daily. Re-run the build +
redeploy `osrm-data/` + restart the service (the engine loads the dataset
at startup). Later upgrade: mine fleet GPS traces into per-segment speeds
and re-run `python -m osrm customize` (~10 min) for a real tricity
traffic profile.

License note: OSM data is ODbL — attribution is owed only if the map data
is ever exposed beyond internal use.
