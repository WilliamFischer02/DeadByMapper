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
- `floors[]`: `ground` plus e.g. `upper`, listed **bottom to top**; every candidate/structure names its floor.
  All floors share ONE frame: (x, y) is the same place on every floor, so a staircase joins the same spot.
  Optional per floor (defaults keep single-floor maps unchanged): `bounds_polygon_m` (this floor's walkable
  outline), `holes_m` (areas inside it that are not walkable on this floor - a void over the hall, the courtyard
  seen from above), `size_tiles_reported` (published area of this floor), `source`, `verified` (false until an
  in-game check). On a multi-floor map the map-level `bounds_polygon_m` / `width_m` / `height_m` are the
  FOOTPRINT - the union of the floors, the bbox of all of them. That is what the localizer, the map-layout
  learner and the pane read today: a 2-D outline that contains every place a player can stand on any floor (a
  necessary condition, never a wrong exclusion; it does not know floors).
- `connectors[]` (multi-floor maps): `id`, `kind` (`stairs` | `drop` | `hole`), `lower` and `upper` ends (each
  `floor`, `pos_m` = where a player stands on that floor entering / leaving it, optional `polygon_m` = its
  footprint on that floor), `direction` (`both` | `down`; a drop or hole must be `down` = upper -> lower only),
  `sigma_m`, `source`, `verified`, `note`. Validation: both floors exist and differ, `lower` is below `upper` in
  the floor order, every point inside the map bbox. Connectors come only from a source that SHOWS them; none is
  ever inferred.
- `overlay`: personal reference image (`image`: file name in the overlays folder, never committed),
  `px_to_m` (pixel -> metre affine, `x_m = a*px + b*py + c`, `y_m = d*px + e*py + f`), `opacity`,
  `source` (attribution shown in the UI) and `calibrated` (false until an in-game check confirmed the
  registration - never set from pictures alone).
- `structures[].label` (optional): the short text a reference prints on the structure (`M`, `S`, `WT`, `H/FB`).
- `tile_grid` (optional, `TileGrid`): the map in 8 m tiles as text - `cell_m` (8), `origin_m` (top-left of row 0),
  `rows` (top row first, one character per tile): `.` outside, `#` playable, `e` playable edge ring (the tile row
  along the border wall), `M` main building, `S` killer shack, `m` / `L` the two grey landmark-tile shades of the
  source (meaning inferred, UNVERIFIED). Plus `source` and `verified` (false until checked in game).
- `callouts` (optional, `Callouts`): `clock` (`1`-`12`, Hens' convention: 12 = top middle of the sheet,
  clockwise), `zones` (`1`-`9` on a 3x3 keypad, see below) and `words` (`MID`, `TOP MID`, `WT` ...), each a
  `CalloutLabel(text, pos_m)`; plus `source` and `verified`. A callout names a place on a PICTURE: how the map
  frame is turned against a trial is not known, so nothing positions the player from these.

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
atomic write. Flags: `--list`, `--only <map_id>`, `--variant <v>`, `--force`, `--dry-run`, `--no-record`,
`--datasets-only`, `--no-datasets`. Nothing already in the folder is renamed, and without `--force` nothing is
overwritten.

**Hashed names (Dec 2026).** hens333.com was rebuilt: images are `/_astro/<slug>.<8-char content hash>.webp` and
the hash changes when the picture does. An entry with `"resolve": "page_img:<style>"` (`classic`, `dark`, `empty`)
reads its URL at fetch time from `page_url` (`https://hens333.com/callouts/<slug>/`): the one `<img
data-style=...>` WITHOUT a `srcset` whose file is `<slug>.<hash>.<ext>` on the page's own host - zero or several
matches refuse the entry. One page request serves every style of a map; `url` records the last URL resolved.

**Datasets.** The manifest's top-level `datasets` lists non-image data files (same rules, JSON check instead of
the image decode), saved as `dataset.<name>.json`. Today one: `amel_callout_trace` = `tools/final.json` of
ameljavaid/dbd-clock-overlay (MIT), pinned to commit `bb1b346e`; read by `tools/import_callouts.py`. A
`NOTE ... changed upstream` line means re-run the importer's `--report`.

Variants in the manifest (Dec 2026):
| variant | site | what it is | use |
|---|---|---|---|
| `callouts` | hens333.com/callouts (images by Lethia) | stylised outline, clock callouts 1-12, lettered landmark boxes; 2000x2200 px; some drawn turned 90/180 deg, some show pre-rework layouts | preferred overlay when it matches the wiki shape |
| `callouts_dark` | hens333.com (`page_img:dark`) | the same sheet, dark style | reference only |
| `tiles` | hens333.com (`page_img:empty`, "No numbers") | flat raster: 20 px stroke, 20 px wall line, 100 px per 8 m tile; edge ring, main building, shack, two grey landmark shades | cell kinds for `tile_grid` (`tools/import_callouts.py`) |
| `zones`, `zones_lower`, `zones_upper` | KaiserAleex (GitHub) | keypad 1-9 zone sheets, per floor where needed | reference for the zone convention |
| `tiles_iconographic` | EagerFace (GitHub) | icon-per-tile atlas | reference only |
| `outline` | DBD Wiki "Map Layout" (per map page) | rectilinear diagram on a 20 px/tile grid, edge lengths labelled in tiles/metres, tile area | source of the bounds; fallback overlay |
| `official` | DBD Wiki (BHVR art from the Thai client) | official schematic with main building, shack, maze tiles, exit-gate bars; 22 maps; may predate reworks | read by `tools/extract_layout.py` (registered per run, not stored as an overlay) |
| `outline_lower/_upper/_surface` | DBD Wiki | per-floor outlines of indoor maps | reference only (multi-floor not registered yet) |

Isometric sets and wiki variant outlines are not in the manifest. `AltMapOutline_Sub_Street.png` (listed under
Badham Preschool by the wiki) matches neither Badham's nor Lampkin Lane's shape: its entry is marked DOUBTFUL.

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

## Tile grid and callouts from the callout trace (Dec 2026)
`tools/import_callouts.py` (local files only: `dataset.amel_callout_trace.json` and `<map_id>.tiles.webp` from the
overlays folder) writes, for single-floor `partial` maps with bounds:
- `tile_grid`: the trace's `grid` (the wiki shape, one character per 8 m tile) fitted to OUR cells (a cell is
  inside when >= 50 % of it lies in `bounds_polygon_m`) under the 8 quarter-turns/mirrors. Accepted when EXACT, or
  near-exact (<= 4 differing cells, all of them only partly covered, i.e. diagonal walls); plain turns are
  preferred to mirrors. Cell kinds `e M S m L` come from Hens' `tiles` raster when it is read cleanly (palette
  colours, the 100 px tile grid, at most 4 cells mixing colours), has the SAME shape, and its turn is settled -
  by its shape alone, or among equal turns by the one whose M / S sit within 12 m of the trace's.
- `callouts.clock` / `callouts.words`: the trace's labels. They get their OWN turn - the trace's grid follows the
  wiki outline while its labels follow Hens' sheet, and on some maps the two are turned against each other
  (Garden of Joy and Family Residence: grid 180 deg; The Temple of Purgation: labels 180 deg). Candidates are the
  turns that keep the bbox size (plain first), filtered in order: on a frame registered to Hens' classic sheet,
  "12" must be in the top third, near the middle; the trace's M / S must sit within 12 m of the independent
  evidence (Hens' raster when its turn is settled, else the wiki diagram's `layout_*`); finally the grid's own
  turn. No candidate left = DISAGREEMENT, nothing written.
- `callouts.zones`: computed, not imported - the bbox cut in thirds, numbered like a keypad (7 8 9 / 4 5 6 /
  1 2 3, as KaiserAleex's sheets do), each label at the centroid of the playable part of its third (a zone with
  no playable part is omitted).
- `structures[]` `callout_*` for the trace's boxes (`label` = the box text, clipped to the bbox, `solid: false`,
  `fixed: false`). An M or S that the map already has as `layout_*` is compared (distance in the notes), not
  added twice. Authored and `layout_*` entries are never touched.
- `sources` entries and a `notes` paragraph after the marker `[callout import]` (SOURCED / DERIVED / UNVERIFIED,
  every refusal and comparison). `register_overlays.py` and `extract_layout.py` keep it last and warn when the
  bounds change.
It never writes generators, gates or hatches, never changes `status`, skips verified / synthetic / stub maps, and
is idempotent.

    uv run python tools/import_callouts.py --report [--only <id>]    # dry run + coverage table
    uv run python tools/import_callouts.py --write

Coverage on 2026-12-14 (38 partial maps): tile grid on 36 (refused: Toba Landing - 8 cells differ; Lampkin Lane -
no trace entry); cell kinds on 27 (raster of another shape: Wretched Shop, Grim Pantry, The Pale Rose, Shelter
Woods, Dead Sands, Fallen Refuge; two turns not settled: Rotten Fields; not a clean raster: Nostromo Wreckage
(diagonals), Treatment Theatre (wall plan)); clock and words on 35 (refused: Mother's Dwelling - the trace's M / S
are 14 m / 58 m from Hens' raster under every allowed turn); zones on all 38. The M / S check is one-sided (every M / S
of the evidence must have a trace box within 12 m): a trace box the evidence does not show is written but named
"unconfirmed" in the notes (Greenville Square's second M). `tools/overlay_preview.py` draws
the grid kinds (red cross = `.` cell inside the bounds, red dot = a non-`.` cell outside), zones (yellow), clock
(white) and words (cyan); `--no-callouts` hides the labels.

**What a picture cannot tell:** the grid's greys (`m`, `L`) are a reading of colours whose meaning nobody has
confirmed; the boxes are ONE arrangement; a clock number says where it is on the SHEET, and the sheet's "up" is
not known to match anything in game. Nothing here is verified or used by the localizer.

## Multi-floor maps from the wiki's per-floor drawings (Dec 2026)
`tools/import_floors.py` (local files only: `<map_id>.outline_lower.png` / `.outline_upper.png` from the overlays
folder) writes, for each map in its `SPECS` table (Midwich Elementary School and The Game; since m22 also the three
RPD maps and The Underground Complex, see "Scale from Hens' raster" below):
- `floors[i].bounds_polygon_m` (wall centre line), `holes_m` (background-coloured areas inside a floor - Midwich's
  courtyard seen from upstairs), `size_tiles_reported`, `source`, `verified: false`;
- the FOOTPRINT as the map-level bounds (union of the floors, origin at its bbox top-left);
- `connectors[]` `floorplan_*`: a staircase only where a stair symbol (green, or a black stripe hatch) is drawn on
  BOTH floors at the same place after registration; red "hole / drop" marks as one-way `drop`s (landing straight
  below, sigma 3 m); unmatched symbols are reported, never used;
- `exit_gate_hints[]` `floorplan_gate_*` from yellow bars, with their floor and the outward normal;
- `overlay` = the lowest floor's drawing (`calibrated: false`) and the manifest's `primary` flag for it, `sources`
  (incl. the wiki's `Module:Datatable` for the per-floor sizes), `status: partial`, and a notes paragraph after
  `[floor import]`.
Scale: from the lowest floor's published area; every floor is then checked against its own published area (5 %
default; a per-floor exception needs its reason in the spec's note - Midwich's "Upper Floors"). Registration:
`same_canvas` (outer wall at the same pixels + at least one staircase drawn at the same place) or `overlap` (the
integer shift that maximises the floors' overlap, clearly better than any shift > 8 px away, then >= 3 stair
symbols within 2.5 m). Anything else REFUSES the map. Entries without the `floorplan_` prefix, verified floors,
verified / synthetic maps and calibrated overlays are never touched; idempotent. `register_overlays.py`,
`extract_layout.py` and `import_callouts.py` skip multi-floor maps.

    uv run python tools/import_floors.py --report [--only <id>] --preview <scratch dir>   # dry run + PNG per floor
    uv run python tools/import_floors.py --write

### Scale from Hens' raster, closed parts, legends (m22, 2026-12-19)
For maps whose wiki publishes NO usable area (`Module:Datatable` says 0 for all three RPD maps; The Underground
Complex's 138 sqT counts catwalks the drawing does not separate) the spec's `scale` can be:
- `hens_raster`: the lowest drawing's floor is fitted (IoU, the 8 dihedral turns, isotropic + a free x/y check) to
  Hens' "no numbers" raster of the same map (`<map_id>.tiles.webp`, the manifest's `tiles` entry). The raster is read
  at Hens' drawing convention, 100 px per 8 m tile, and only if its outer frame measures 20 px black + 20 px light
  (+-3): any other stroke width (Trickster's Delusion: 15 px) REFUSES. Accepted when IoU >= `hens_min_iou` (0.85),
  the x and y scales agree within `hens_xy_tol` (4 %), and any other turn within `hens_min_margin` of the best gives
  the same scale within that tolerance (recorded in the notes). The convention was checked on 2026-12-19: exact on
  all 38 outdoor maps that have a wiki area (raster width = 100 px x tiles + 80); The Game's diamond measures 64.0 m a
  side 40 px inside its edge against the wiki's 64 m; on Midwich Hens' plan is 101 x 94 m against the wiki-area
  64 x 64 m (see below). It is still a CONVENTION read off a drawing: every such map's notes start with
  "SCALE UNVERIFIED", its floors have `size_tiles_reported: null`, and a timed straight run in game decides.
- `canvas_of`: the mean scale of other specs whose lowest drawings show the same building at the same pixels
  (stair hatches IoU >= 0.9): the full RPD (2v8) has no Hens raster and sits on the wings' 650 x 550 canvas.
Further spec options (all default off): `FloorSrc.colours` (only these colours are floor - the RPD drawings paint
the parts CLOSED on a map red), `FloorSrc.fill_px` (legend boxes drawn over a floor are painted as floor, only
where floor surrounds them), registrations `same_canvas_stairs` (same canvas size and >= 2 staircases at the same
pixels) and `one_drawing` (both floors are colour classes of one picture - The Underground Complex's green upper
level; a staircase is then one point with sigma 3 m), `purple_basement` (purple stairs go to a level no drawing
shows: listed, never a connector), `green_stairs` / `red_drops` off where green / red mean doorways, `drop_colours`,
`hatch_colours`, `hatch_open`, `min_stair_px`, `stair_pad_m`. A yellow gate hint must be a bar (long side >= 3x the
short side, so legend swatches are not gates) within 3 m of its floor's outline. Floor outlines lose hair-thin
spikes (a one-pixel door gap after snapping).

| Map (m22) | Footprint | Scale | Check | Floors | Connectors |
|---|---|---|---|---|---|
| RPD West Wing | 190 x 143 m | 0.3261 m/px (Hens) | IoU 0.975, next turn 0.709 | ground 219.7 sqT, upper 132.1 | 4 stairs, 1 basement stair listed |
| RPD East Wing | 152.5 x 113 m | 0.3209 m/px (Hens) | IoU 0.942, next 0.763 | ground 198.5, upper 109.7 | 4 stairs, 2 basement stairs listed |
| RPD (2v8) | 189 x 126 m | 0.3235 m/px (mean of the wings) | hatches IoU 0.95 / 0.95 | ground 214.8, upper 153.0 (incl. the library walkway) | 5 stairs, 2 basement stairs listed |
| The Underground Complex | 113 x 87 m | 0.2480 m/px (Hens) | IoU 0.907 at 90 deg, a mirrored tie 2.6 % apart | ground 97.5 (whole drawing), upper 9.2 (green) | 2 stairs, 1 drop |

The two wings share one canvas and were fitted to their own rasters independently: 1.6 % apart. All four are
`partial`, multi-floor, hence an AREA at most (`MULTI_FLOOR_AREA_ONLY`, pinned per map by `tests/test_map_floors.py`).

Not imported (see `docs/research/2026-12-14/6_floors.md`): Forgotten Ruins (surface outline has a wiki area, the
dungeon drawing is not registered to it), Trickster's Delusion (single-floor file, Hens' raster drawn at another
stroke width - scale ambiguous, and flipping a single-floor map switches the whole 2-D runtime on), Hartshorne Mall
(no wiki drawing, no Hens raster). **What a picture cannot tell**: whether the wiki-area or Hens scale is right
(Midwich: the owner's routes - pieces 78 x 75, 92 x 74, 70 x 55 m between carries, three trials - exceed the 64 m
wiki footprint and fit Hens' 101 x 94 m; a rescale is the lead's call), where a drop really lands, and whether the
stairs drawn are all the stairs.

## Expected (published) spots: `expected` block (m14, Dec 2026)
Where the PUBLIC map knowledge says generators, gates, the main building and the shack should be. Kept apart from
`generators` / `exit_gates` on purpose: those are read by the localizer, the simulator and the match model, and
this block is NOT. A fitter asks for it through the stable API in `world/map_model.py`:

    expected_spots(m, kind=None, *, min_weight=0.0, floor=None, stabilities=None) -> list[ExpectedSpot]
    load_expected_spots(map_id, kind=None, *, min_weight=0.0, root=None) -> list[ExpectedSpot]
    load_spawn_rules(path=None) -> SpawnRules        # data/maps/_spawn_rules.json, .get(rule_id)

`ExpectedSpot`: `kind` (generator / exit_gate / main_building / killer_shack / ...), `pos_m`, `floor`, `sigma_m`,
`weight` (0..1, how much to trust it), `p_present` (chance a spawn is there in one trial, when the text says so),
`stability` (`fixed` = the page says it does not move; `anchored` = moves with its building; `tile` = a published
tile slot, whose contents the game re-rolls; `unknown`), `anchor`, `source`, `source_url`, `accessed`, `patch`,
`quote`. The block also has `facts` (verbatim sentences about what is fixed / random, with URL), per-part `Fixity`
(`main_building`, `killer_shack`, `tile_slots`, `exit_gates`: fixed / varies / unknown), `mirrored_or_rotated`
(nobody publishes it: `unknown`), `checks` (below) and `verified: false` (a literal: the block can never claim
verification; a verified spot belongs in `generators` after an in-game check).

`tools/import_spots.py` builds the block from the published arrangement already in the file (tile grid `M`/`S`/`L`/
`m` cells, else the `layout_*` / `callout_*` structures and tile slots, plus `exit_gate_hints`) and from the curated
wiki sentences in `data/maps/_published_spots.json` ("The Lodge contains a Generator on the porch" -> a spot on the
main-building box, weight 0.7, `mapping: guess` x0.8 where tying the named building to the box is a judgement;
"potentially" 0.4; a building the arrangement does not locate - Gallows, Mine Tower, Alien Flower - stays a fact,
never a spot). Generic spots: one per main building (0.25 if no sentence), shack (0.2), maze tile (0.3), landmark
(0.2); gates on the published exit bars (0.5). With `--check <copy of a knowledge folder>` every generator stop the
owner placed by hand (`layout_learning` manual alignments, merged within 4 m per trial) is measured to the nearest
spot against 4000 random points inside the outline; a map whose spots are not nearer than chance (one-sided p >
0.05) gets every generator weight x0.4 and a `checks[]` row saying so, with a control row: the placed trials of one
map measured against each other. Only `expected` is ever written; idempotent.

    uv run python tools/import_spots.py --check <knowledge copy> --report     # dry run, per-map table, pooled test
    uv run python tools/import_spots.py --check <knowledge copy> --write

Measured on 2026-12-15 (21 placed trials, 15 maps): only Mother's Dwelling beats chance (median 7.8 m vs 15.3 m,
p 0.0015); 10 maps do not, 4 have < 3 stops. Pooled: 17 hits within 8 m of 92 stops vs 13.3 by chance (p 0.17);
the wiki-sentence spots alone 4 vs 1.8 (p 0.10); tile spots 9 vs 9.7. The control is as bad: the owner's two or
three placed trials of one map agree with each other no better than chance on 3 of 5 maps (Disturbed Ward 45 m vs
33 m), so the placements cannot yet judge any published spot. None of the overlay pictures marks generator
spots. **Do not trust these spots** until an in-game check (generators touched with F9 in a trial whose route is
placed) confirms them.

## Per-patch checklist
- Map reworked, or a wiki map page changed its generator sentence? Update its entry in
  `data/maps/_published_spots.json` (verbatim quote, URL, access date; `datamined` text is never used), then
  `tools/import_spots.py --check <knowledge copy> --report` and `--write`.
- New chapter map? Add it to `tools/gen_map_stubs.py` MAPS and run the tool.
- Multi-floor map reworked or newly drawn per floor on the wiki? Check `Module:Datatable` for the per-floor sizes,
  fetch the drawings, add / update its `SPECS` entry in `tools/import_floors.py`, `--report --preview`, look at every
  floor, `--write`. A map without a published area: Hens' "no numbers" raster (`fetch_overlays.py`, variant `tiles`)
  and `scale="hens_raster"`; check its frame is still 20 + 20 px.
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
- Then `tools/fetch_overlays.py --datasets-only` and `tools/import_callouts.py --only <id> --report`; look at
  `tools/overlay_preview.py <id>`, then `--write` (a refusal leaves the old `callout_*`, `tile_grid` and
  `callouts` in place - remove them by hand if the map changed). To move the trace to a newer commit, change the
  pinned URL in `sources.json`, fetch with `--force`, and read the whole `--report` before writing.
