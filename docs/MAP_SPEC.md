# Map data specification and authoring

Source of truth: `src/deadbymapper/world/map_model.py` (pydantic). Generated schema:
`data/schemas/map.schema.json`. One file per map: `data/maps/<realm_slug>/<map_slug>.json`.
Synthetic test map: `data/maps/_test/test_arena.json`. Index: `data/maps/_index.json` (generated).

## Coordinate system
- Metres. Origin = top-left of the map's bounding box. +x right (east), +y DOWN (south). North-up.
- Headings: degrees, 0 = up, clockwise. Exit-gate `facing_deg` = outward normal.
- Scale reference in any overhead image: border-wall posts are 8 m apart (16 m double sections on some
  maps). The 8 m grid drawn on the pane = one wall segment.

## Status ladder
| status | Requirements | Localizer | UI |
|---|---|---|---|
| `stub` | name, realm, aliases, sources | breadcrumb only | "No layout data yet" |
| `partial` | + width/height + bounds polygon (+ any candidates) | works with what exists | normal, map chip amber |
| `verified` | + >= 7 generator candidates (1v4) and >= 2 exit gates, checked in game, `verified_patch` set | full | map chip green |
| `synthetic` | test-only geometry | full | DEMO |

## Fields that matter most
- `bounds_polygon_m`: the playable outline (inside the border walls).
- `structures[]`: polygons; `solid: true` blocks movement in the occupancy grid (building exterior
  walls, rock walls, long walls). Use several polygons for buildings with doorways rather than one
  solid block if survivors can walk through.
- `generators[]`: every POSSIBLE spot. `sigma_m` = how precisely you know it (1 m for fixed main-building
  spots, 3-6 m for tile-dependent spots whose tile rotates). `fixed: true` if it always spawns.
  `slot` links tile-dependent spots to a `tile_slots[]` entry.
- `exit_gates[]`: possible gate spots on the edge with `facing_deg` and `edge`.
- `hatches[]`, `survivor_spawns[]`: optional priors.
- `aliases[]`: the map name exactly as the game prints it in every language you play in (OCR matches
  these). `log_ids[]`: tokens the log uses for this map (filled after M3 log probing).
- `floors[]`: `ground` plus e.g. `upper`; every candidate/structure names its floor.
- `overlay`: personal reference image (`image`: file name in the overlays folder, never committed),
  `px_to_m` (pixel -> metre affine, `x_m = a*px + b*py + c`, `y_m = d*px + e*py + f`), `opacity`,
  `source` (attribution shown in the UI) and `calibrated` (false until an in-game check confirmed the
  registration - never set from pictures alone).

## Tile type ids (for `tile_slots[].allowed`, extend as needed)
`jungle_gym_lt` (L/T walls), `jungle_gym_long`, `jungle_gym_short`, `four_lane`, `shack`, `filler`,
`hill`, `main_building`, `realm_unique:<name>`. These feed the M8 "tile scan" feature (stamping a
recognised tile's walls/windows/pallet into its slot).

## Authoring workflow (M5 map editor; until then, edit JSON by hand)
1. Get a top-down reference you are allowed to use for personal reference (your own screenshots from a
   custom game, or a community image saved to your overlays folder).
2. Load it in the editor; click two border posts 8 m apart -> scale; click two known landmarks
   (e.g. main-building corners) -> rotation/offset. The editor stores `overlay.px_to_m`.
3. Trace `bounds_polygon_m`, solid structures, main building, killer shack.
4. Place every possible generator spot (with sigma) and exit-gate spot.
5. Set `status: "partial"`, run `uv run python tools/validate_maps.py --verbose`.
6. **Verify in game**: custom game on that map, run with `--record`, visit gens/gates. The localizer
   locks; the editor's "mark here" (when LOCKED) shows offsets between authored and observed spots.
   Fix, then set `status: "verified"` and `verified_patch`.
7. Commit the JSON only (never the image).

## Reference overlays: fetch, register, preview (M4)
The one network code path for map data is `tools/fetch_overlays.py` (never imported by the app; run by
a person). It reads `data/overlays/sources.json` (URLs + attribution + licence notes, plus `sha256`,
`size_px`, `fetched` written back after a download) and saves each image to
`%LOCALAPPDATA%\DeadByMapper\overlays\<map_id>.<variant><ext>`. Generic User-Agent with nothing about
the user, one request at a time, per-site minimum interval (>= 1 s; 5 s for hens333.com per its
robots.txt), robots.txt honoured, 25 MB cap, magic-byte sniff + OpenCV decode before writing,
atomic write. Flags: `--list`, `--only <map_id>`, `--variant <v>`, `--force`, `--dry-run`, `--no-record`.

Variants in the manifest (Nov 2026):
| variant | site | what it is | use |
|---|---|---|---|
| `callouts` | hens333.com/callouts (images by Lethia) | stylised outline, clock callouts 1-12, lettered landmark boxes; 2000x2200 px; some drawn turned 90/180 deg, some show pre-rework layouts | preferred overlay when it matches the wiki shape |
| `outline` | DBD Wiki "Map Layout" (per map page) | rectilinear diagram on a 20 px/tile grid, edge lengths labelled in tiles/metres, tile area | source of the bounds; fallback overlay |
| `official` | DBD Wiki (BHVR art from the Thai client) | official schematic with exit-gate marks; 22 maps; may predate reworks | reference only, not registered |
| `outline_lower/_upper/_surface` | DBD Wiki | per-floor outlines of indoor maps | reference only (multi-floor not registered yet) |

`tools/register_overlays.py` (local images only, no network) then, per single-floor map:
1. traces the wiki outline's border (centre line) into a polygon;
2. scales it so its area equals the wiki tile area and snaps vertices to a 4 m grid - accepted only if
   the snapped area equals the wiki's EXACTLY (35 maps). Fallback for diagonal walls / quarter-tile
   labels: the wiki's nominal 20 px/tile drawing scale, 1 m grid, area within 5 % (Nostromo Wreckage,
   Toba Landing, Treatment Theatre - flagged in `notes`);
3. segments the callouts image, tries the four 90-degree turns, and accepts it as the overlay if the
   x/y scales agree within 5 % and IoU with the wiki shape >= 0.90; then the frame follows the
   callouts image as published (the wiki shape is turned to match). Otherwise the outline is the overlay;
4. writes `status: partial`, `width_m/height_m`, `bounds_polygon_m`, `overlay` (calibrated false),
   `sources`, and a `notes` paragraph after the marker `[overlay registration]` that says what is
   SOURCED and what is DERIVED. It never touches verified/synthetic maps or a calibrated overlay, and
   never writes generator/gate/hatch candidates. Re-running is idempotent; stub notes are kept.

**Orientation is not known.** The frame is the overlay image's as published; whether its "up" is the
same for every map, or matches anything in game, is unverified until the M5 in-game check.

`tools/overlay_preview.py <map_id> | --all [--sheet]` renders the warped overlay, bounds (red), bbox,
8 m grid and a 32 m scale bar to `qa/screens/overlays/` (git-ignored; the PNG contains the third-party
image - never commit or paste it). Look at every registration before committing.

## Per-patch checklist
- New chapter map? Add it to `tools/gen_map_stubs.py` MAPS and run the tool.
- Map reworked (BHVR patch notes "map update")? Drop status to `partial`, re-verify.
- Map removed from the pool? `available: false` (keep the file for old recordings).
- Renamed map or intro text changes? Update `aliases`.
- Map reworked or new map: check its DBD Wiki page; add/refresh its `sources.json` entries, run
  `tools/fetch_overlays.py --only <id> --force` (a `NOTE ... changed upstream` line means the image
  changed), then `tools/register_overlays.py --only <id> --write` and `tools/overlay_preview.py <id>`.
  A changed callouts image that no longer matches the wiki shape falls back to the outline overlay.
