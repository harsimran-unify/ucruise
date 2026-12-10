"""
OSRM dataset builder — LOCAL ONLY, never runs on the server.

One command builds the road dataset the routing chain's OSRM engine loads:

  1. download Geofabrik's northern-zone India extract (~215 MB, daily-
     refreshed, md5-verified; covers all of northern India incl. the
     tricity with a huge buffer) — no carving needed
  2. python -m osrm extract  -p profiles/car.lua   (vendored profile)
  3. python -m osrm partition                  (MLD hierarchy)
  4. python -m osrm customize                  (final dataset)
  5. copy the dataset -> <project root>/osrm-data/  (the path config.json's
     routing.osrm.dataset_path points at)

Run anywhere (Windows native — the pinned dev wheel bundles the CLI tools):

  uv sync --extra osrm
  uv run python app/features/assignment/dataset_builder/build_dataset.py

Alternatives:
  --carve          download ALL-India (~2 GB) and carve a tight bbox with
                   osmium (needs osmium-tool — Linux/WSL). Tighter dataset,
                   lower engine RAM; the default zone download needs none.
  --pbf <file> / --pbf-url <url>
                   build from any ready regional extract (e.g. a BBBike
                   custom extract).

Requires ~4 GB free RAM for the extract steps and ~1.5 GB disk in work/ +
osrm-data/. Everything here is a manual, user-triggered batch job — the
server only ever receives the finished osrm-data/ folder.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

# dataset_builder/ = app/features/assignment/dataset_builder/ -> 4 up = repo root
PROJECT_ROOT = Path(__file__).resolve().parents[4]
WORK_DIR = Path(__file__).resolve().parent / "work"
PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
DATA_DIR = PROJECT_ROOT / "osrm-data"

# Geofabrik India subregion covering the tricity (Mohali/Chandigarh/
# Panchkula) with a massive buffer — daily-refreshed, md5 sidecar, no
# carving needed. Other deployments: swap to the zone containing them
# (see https://download.geofabrik.de/asia/india/).
ZONE_URL = "https://download.geofabrik.de/asia/india/northern-zone-latest.osm.pbf"
ZONE_MD5_URL = ZONE_URL + ".md5"
ZONE_NAME = "northern-zone-latest.osm.pbf"
INDIA_PBF_URL = "https://download.geofabrik.de/asia/india-latest.osm.pbf"
INDIA_MD5_URL = "https://download.geofabrik.de/asia/india-latest.osm.pbf.md5"
DATASET_BASE = "tricity"          # -> osrm-data/tricity.osrm (+ siblings)

MB = 1024 * 1024


def log(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", flush=True)


def die(msg: str) -> "None":
    print(f"\nERROR: {msg}", flush=True)
    sys.exit(1)


def office_coords() -> "tuple[float, float]":
    cfg = json.loads((PROJECT_ROOT / "app" / "core" / "config.json")
                     .read_text(encoding="utf-8"))
    lat = float(cfg.get("office_latitude", 30.6810489))
    lon = float(cfg.get("office_longitude", 76.7260711))
    return lat, lon


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * MB), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    log("download", f"{url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "ucruise-dataset-builder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 * MB)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total and done // (200 * MB) != (done - len(chunk)) // (200 * MB):
                log("download", f"  {done // MB} / {total // MB} MB")
    log("download", f"done ({done // MB} MB)")


def ensure_downloaded(url: str, md5_url: str, dest: Path, force: bool) -> Path:
    """Download + md5-verify a Geofabrik extract; reuse a verified file."""
    md5_file = dest.with_suffix(dest.suffix + ".md5")
    if dest.exists() and not force:
        if md5_file.exists():
            expect = md5_file.read_text(encoding="utf-8").split()[0].strip()
            if md5_of(dest) == expect:
                log("download", f"reusing verified {dest.name} "
                                f"({dest.stat().st_size // MB} MB; delete it or "
                                "--force-download for a fresh pull)")
                return dest
        log("download", "existing file fails checksum - re-downloading")
    download(url, dest)
    download(md5_url, md5_file)
    expect = md5_file.read_text(encoding="utf-8").split()[0].strip()
    got = md5_of(dest)
    if got != expect:
        die(f"md5 mismatch for {dest.name}: expected {expect}, got {got}")
    log("download", f"md5 verified ({got})")
    return dest


def carve_pyosmium(region: Path, dest: Path, bbox: str) -> None:
    """Complete-ways bbox carve with pyosmium — works on Windows, no
    osmium-tool needed. Four passes over the source extract:
      1. nodes inside the bbox
      2. ways touching it (kept) + every node ref they need
      3. write needed nodes
      4. write kept ways + relations whose members all survived
    """
    import bisect
    import osmium
    from array import array

    west, south, east, north = (float(x) for x in bbox.split(","))
    log("carve", f"pyosmium complete-ways carve, bbox={bbox}")

    class _NodeScan(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.ids = array("q")

        def node(self, n):
            if west <= n.location.lon <= east and south <= n.location.lat <= north:
                self.ids.append(n.id)

    log("carve", "pass 1/4: nodes inside the bbox")
    scan = _NodeScan()
    scan.apply_file(str(region))
    bbox_ids = sorted(scan.ids)
    del scan
    log("carve", f"  {len(bbox_ids)} node(s) in bbox")

    class _WayScan(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.s = bbox_ids
            self.n = len(bbox_ids)
            self.kept = array("q")
            self.needed = array("q")

        def way(self, w):
            refs = [nd.ref for nd in w.nodes]
            for r in refs:
                i = bisect.bisect_left(self.s, r)
                if i < self.n and self.s[i] == r:
                    self.kept.append(w.id)
                    self.needed.extend(refs)
                    return

    log("carve", "pass 2/4: ways touching the bbox + their node refs")
    wscan = _WayScan()
    wscan.apply_file(str(region))
    needed = sorted(wscan.needed)
    kept = sorted(set(wscan.kept))
    del wscan
    log("carve", f"  {len(kept)} way(s) kept, {len(needed)} node refs needed")

    class _NodeWriter(osmium.SimpleHandler):
        def __init__(self, writer):
            super().__init__()
            self.w = writer
            self.s = needed
            self.n = len(needed)

        def node(self, n):
            i = bisect.bisect_left(self.s, n.id)
            if i < self.n and self.s[i] == n.id:
                self.w.add_node(n)

    class _WayRelWriter(osmium.SimpleHandler):
        def __init__(self, writer):
            super().__init__()
            self.w = writer
            self.s = kept
            self.n = len(kept)

        def way(self, w):
            i = bisect.bisect_left(self.s, w.id)
            if i < self.n and self.s[i] == w.id:
                self.w.add_way(w)

        def relation(self, r):
            way_members = [m.ref for m in r.members if str(m.type).startswith("w")]
            for ref in way_members:
                i = bisect.bisect_left(self.s, ref)
                if not (i < self.n and self.s[i] == ref):
                    return  # a member was carved away - drop the relation
            self.w.add_relation(r)

    log("carve", "pass 3/4: writing needed nodes")
    log("carve", "pass 4/4: writing kept ways + valid relations")
    # libosmium's Writer does its own temp-file + rename at close, which on
    # Windows can fail with EXDEV ("different disk drive") depending on
    # where its internal temp lands. Write to a staging path we control
    # and do the final move here, where failures are visible.
    staging = dest.with_name(dest.stem + ".building" + dest.suffix)
    tmp_env = {"TMP": str(WORK_DIR), "TEMP": str(WORK_DIR), "TMPDIR": str(WORK_DIR)}
    saved_env = {k: os.environ.get(k) for k in tmp_env}
    try:
        os.environ.update(tmp_env)
        with osmium.SimpleWriter(str(staging), overwrite=True) as writer:
            _NodeWriter(writer).apply_file(str(region))
            _WayRelWriter(writer).apply_file(str(region))
    finally:
        os.environ.update({k: v for k, v in saved_env.items() if v is not None})
    if not staging.exists():
        die(f"carve staging file missing after write: {staging}")
    try:
        os.replace(staging, dest)
    except OSError as e:
        die(f"carve finalize failed ({e}); staging file kept at {staging}")
    log("carve", f"wrote {dest.name} ({dest.stat().st_size // MB} MB)")


def carve_bbox(buffer_km: float) -> str:
    lat, lon = office_coords()
    lat_deg = buffer_km / 111.32
    lon_deg = buffer_km / (111.32 * max(0.2, math.cos(math.radians(lat))))
    south, north = lat - lat_deg, lat + lat_deg
    west, east = lon - lon_deg, lon + lon_deg
    log("carve", f"bbox = {west:.4f},{south:.4f},{east:.4f},{north:.4f} "
                 f"(office ± {buffer_km:.0f} km)")
    return f"{west:.4f},{south:.4f},{east:.4f},{north:.4f}"


def run(cmd: "list[str]", stage: str) -> None:
    log(stage, " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def check_osrm_tools() -> None:
    """python -m osrm prints 'Python OSRM executables not found' when the
    installed wheel carries no bundled CLI tools."""
    r = subprocess.run([sys.executable, "-m", "osrm", "--help"],
                       capture_output=True, text=True)
    blob = (r.stdout or "") + (r.stderr or "")
    if "not found" in blob.lower():
        die("osrm CLI tools missing from this osrm-bindings install. "
            "Windows: uv sync --extra osrm (pins osrm-bindings==26.10.0.post1.dev0, "
            "the only Windows build with bundled tools). "
            "Linux: uv sync --extra osrm (stable wheel bundles the tools).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pbf", type=str, default=None,
                    help="build from a ready regional .osm.pbf instead of "
                         "downloading the Geofabrik northern-zone extract")
    ap.add_argument("--pbf-url", type=str, default=None,
                    help="download a ready regional .osm.pbf from a URL "
                         "(e.g. your BBBike custom-extract link) and build "
                         "from it")
    ap.add_argument("--carve-osmium", action="store_true",
                    help="legacy path: download ALL-India (~2 GB) and carve "
                         "a tight office bbox with osmium-tool (Linux/WSL)")
    ap.add_argument("--full-zone", action="store_true",
                    help="skip the tricity carve — keep the whole northern "
                         "zone as the dataset (~3.6 GB, higher engine RAM)")
    ap.add_argument("--buffer-km", type=float, default=100.0,
                    help="carve buffer around the office in km (default 100)")
    ap.add_argument("--force-download", action="store_true",
                    help="re-download even if the cached extract is verified")
    args = ap.parse_args()

    if not (PROFILES_DIR / "car.lua").exists():
        die(f"vendored profile missing: {PROFILES_DIR / 'car.lua'} "
            "(see profiles/SOURCE.md / dataset_builder README)")

    try:
        import osrm  # noqa: F401
    except ImportError:
        die("osrm-bindings not importable from this interpreter: "
            "uv sync --extra osrm")
    check_osrm_tools()

    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # 1. regional .osm.pbf
    if args.pbf or args.pbf_url:
        if args.pbf:
            region = Path(args.pbf).resolve()
            if not region.exists():
                die(f"--pbf file not found: {region}")
        else:
            region = WORK_DIR / "region.osm.pbf"
            download(args.pbf_url, region)
        log("input", f"using provided regional extract {region.name} "
                     f"({region.stat().st_size // MB} MB)")
    elif args.carve_osmium:
        if not shutil.which("osmium"):
            die("osmium-tool not found (needed for --carve-osmium). Install it "
                "(Linux/WSL: sudo apt install osmium-tool), or drop the flag — "
                "the default pyosmium carve needs no osmium-tool at all")
        india = ensure_downloaded(INDIA_PBF_URL, INDIA_MD5_URL,
                                  WORK_DIR / "india-latest.osm.pbf",
                                  args.force_download)
        region = WORK_DIR / f"{DATASET_BASE}.osm.pbf"
        run(["osmium", "extract", "--strategy", "complete-ways",
             "-b", carve_bbox(args.buffer_km),
             str(india), "-o", str(region), "--overwrite"], "carve")
    else:
        zone = ensure_downloaded(ZONE_URL, ZONE_MD5_URL,
                                 WORK_DIR / ZONE_NAME, args.force_download)
        if args.full_zone:
            region = zone
        else:
            region = WORK_DIR / f"{DATASET_BASE}.osm.pbf"
            carve_pyosmium(zone, region, carve_bbox(args.buffer_km))
    log("input", f"regional extract ready: {region} "
                 f"({region.stat().st_size // MB} MB)")
    log("input", f"regional extract ready: {region} "
                 f"({region.stat().st_size // MB} MB)")

    # osrm-extract names its output after the INPUT file — standardize the
    # input to tricity.osm.pbf so every downstream step and the deployed
    # dataset carry the one name config.json expects (tricity.osrm).
    standardized = WORK_DIR / f"{DATASET_BASE}.osm.pbf"
    if region.resolve() != standardized.resolve():
        shutil.copy2(region, standardized)
        region = standardized

    # 3-5. osrm pipeline (bundled tools: python -m osrm)
    base = WORK_DIR / DATASET_BASE          # -> tricity.osrm + siblings
    run([sys.executable, "-m", "osrm", "extract",
         str(region), "-p", str(PROFILES_DIR / "car.lua")], "extract")
    run([sys.executable, "-m", "osrm", "partition", str(base)], "partition")
    run([sys.executable, "-m", "osrm", "customize", str(base)], "customize")

    # 6. deploy into the folder config.json points at
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in WORK_DIR.glob(f"{DATASET_BASE}.osrm*"):
        shutil.copy2(f, DATA_DIR / f.name)
        copied += 1
    log("deploy", f"copied {copied} dataset file(s) -> {DATA_DIR}")

    total_mb = sum(f.stat().st_size for f in DATA_DIR.glob(f"{DATASET_BASE}.osrm*")) // MB
    print(f"""
DONE. Dataset: {DATA_DIR / (DATASET_BASE + '.osrm')} (+{copied - 1} sibling files, {total_mb} MB total)

Next steps:
  1. spot check (dev, needs live API):  uv run python localTesting/scripts/validate_routing.py --pairs 20
     (temporarily set routing.osrm.enabled=true in app/core/config.json so the engine is in the chain)
  2. flip the default: routing.osrm.enabled -> true (haversine stays the automatic fallback)
  3. deploy: copy osrm-data/ to the server at the same relative path + uv sync --extra osrm + restart
""")

    if not args.pbf:
        log("cleanup", f"work dir kept for re-runs ({WORK_DIR}); "
                       f"delete it to reclaim ~3 GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
