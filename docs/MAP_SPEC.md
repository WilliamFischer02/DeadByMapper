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
- `exit_gates[]`: possible gate spots on the edge with `facing_deg` and `edge`. This is the localizer's
  AUTHORITATIVE candidate list: a wrong entry produces a confident wrong position.
- `exit_gate_hints[]` (same shape as `exit_gates[]`, default empty): exit-gate bars seen on the wiki layout
  diagram (`tools/extract_layout.py`). Not verified in game, NOT candidates - nothing may treat them as
  `exit_gates` until an in-game check moves a spot over by hand.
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
| `official` | DBD Wiki (BHVR art from the Thai client) | official schematic with main building, shack, maze tiles, exit-gate bars; 22 maps; may predate reworks | read by `tools/extract_layout.py` (registered per run, not stored as an overlay) |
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

## Landmark layout from the wiki's official diagrams (M4)
`tools/extract_layout.py` (local images only, no network, never writes to the overlays folder) reads
`<map_id>.official.png` - BHVR's layout diagram as shown on the DBD Wiki: dark teal floor in grey walls,
MAIN BUILDING = brown square (2x2 tiles), KILLER SHACK = grey square, MAZE TILES = teal 16 m squares,
EXIT GATES = green bars on the outer wall - and writes, in map metres, for single-floor `partial` maps:
- `structures[]` `layout_main_building` / `layout_killer_shack` (`solid: false` - enterable; `fixed: false` -
  not known from a picture),
- `tile_slots[]` `layout_tile_NN` (16 x 16 m, `allowed: []`),
- `exit_gate_hints[]` `layout_gate_N` (`sigma_m` 4, `facing_deg` = outward normal of the outline edge),
- a `sources` entry for the diagram and a `notes` paragraph after the marker `[layout extraction]` (SOURCED /
  DERIVED / UNVERIFIED, the registration, the grid, anything left out). `tools/register_overlays.py` keeps
  that paragraph and warns when the bounds change (then re-run the extractor).
Entries whose id does not start with `layout_` are authored and never touched. Status is never changed.

Method: colour segmentation; the region bounded by the wall CENTRE line (floor + wall band up to the measured
background, minus half the 7 px band) is fitted to `bounds_polygon_m` under all 8 quarter-turns/mirrors
(bbox start, then IoU-maximising scale/shift, x/y scale kept within 8 %). Squares are read in the metric frame;
a 16 m grid is fitted to their CENTRES (the squares are drawn with insets and varying strokes) and, when every
square is within 2 m of it, they are snapped to it (a phase within 1 m of the outline's 4 m grid is taken as
on it); teal is then read cell by cell, so runs of adjacent tiles split cleanly. Gate bars must lie on an
outline edge (<= 2.5 m, parallel, centre >= 2 m from the edge's ends).

It REFUSES a map (writes nothing) when: the diagram's outline does not match (IoU < 0.93 - in Nov 2026 these
are diagrams of an older/different layout), the x/y scales disagree > 4 %, a landmark square lies < 90 %
inside the outline (diagram and outline describe different versions), confidence < 0.5, or several
turns/mirrors fit about equally (within 0.02 IoU) and put the landmarks in different places. That last case
may be settled ONLY by the map's registered callouts overlay: its black lettered landmark boxes must cover the
chosen option's main building/shack (mean >= 0.5) clearly better (by >= 0.3) than any other option; the
notes say so and the confidence is lowered. Multi-floor diagrams (`official_lower/_upper`) are out of scope.

    uv run python tools/extract_layout.py --report [--only <id>] --preview <scratch dir>   # dry run + PNGs
    uv run python tools/extract_layout.py --write

The preview PNG shows the diagram warped by the fitted registration, the outline (red), main building
(orange), shack (pink), tile slots (cyan) and gate hints (green bar + outward tick). It contains the
third-party image: look at it, never commit it. `tools/overlay_preview.py` draws tile slots and gate hints
too.

**What a picture cannot tell:** the diagram is ONE published arrangement. Maze-tile contents are random per
trial; whether the main building, the shack and the gates are in the same place in every trial (and whether
the diagram predates a rework) is unknown until checked in game. The pane draws non-solid structures as dashed
outlines; nothing else consumes the layout yet.

## Per-patch checklist
- New chapter map? Add it to `tools/gen_map_stubs.py` MAPS and run the tool.
- Map reworked (BHVR patch notes "map update")? Drop status to `partial`, re-verify.
- Map removed from the pool? `available: false` (keep the file for old recordings).
- Renamed map or intro text changes? Update `aliases`.
- Map reworked or new map: check its DBD Wiki page; add/refresh its `sources.json` entries, run
  `tools/fetch_overlays.py --only <id> --force` (a `NOTE ... changed upstream` line means the image
  changed), then `tools/register_overlays.py --only <id> --write` and `tools/overlay_preview.py <id>`.
  A changed callouts image that no longer matches the wiki shape falls back to the outline overlay.
- Then `tools/extract_layout.py --only <id> --report --preview <dir>`, look at the preview, `--write`
  (a reworked map's old `layout_*` entries are replaced; a refusal leaves the old ones - delete them by hand
  if the map changed).
