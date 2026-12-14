# R1 - Overhead / top-down sources for Dead by Daylight maps (survey of 2026-12-14)

Research only. Nothing inside the repository was touched. Everything fetched lives next to this file
(`img/` = images looked at, `gh/` = repository listings and data files, `*.html` / `robots_*.txt` = pages as fetched,
`scripts/` = the two throw-away scripts). No name, e-mail or project name was sent anywhere; every request used a
generic client name.

**How to read the claims.** "LOADED" = I fetched the page or file myself today. "UNVERIFIED" = inferred, second-hand or
not loaded. Page texts read through the web-fetch tool are summarised by a small model: file names and quotes from
those pages are LOADED but were not checked character by character against the HTML, except where an image was
downloaded afterwards.

Files that go with this report:

| File | What |
|---|---|
| `sources_additions.json` | 341 ready-to-merge entries in the `sources.json` schema (`sites` + `maps`), generated; each note says whether the URL was loaded |
| `coverage.json`, `coverage_table.md` | the 47-map coverage data behind section 4 |
| `outline_compare.txt` | every fresh wiki outline traced and compared with the bounds committed in `data/maps` |
| `hens_index.json` | the 58 map cards of the rebuilt callouts page: slug, old-variation flag, three styles with file hash and pixel size |
| `verify_results.json` | HTTP status of 208 proposed GitHub / wiki URLs (all 200) |
| `gh/amel_final.json` | a machine-readable tile grid + clock layout for 57 maps (MIT), see 3.4 |

---

## 0. The two things that need action first

### 0.1 The Hens callout images moved (all 45 manifest URLs are dead) - LOADED

- `https://hens333.com/img/dbd/callouts/<Realm>/<Map>.webp` -> HTTP 404 (tested: Coal Tower). The site was rebuilt with
  Astro. `https://hens333.com/callouts` answers 308 -> `https://hens333.com/callouts/` (trailing slash).
- **New pattern:** one page per map, `https://hens333.com/callouts/<slug>/` (`coal-tower`, `the-game`,
  `rpd-east-wing`, `badham-preschool-i`, `temple-of-purgation`, ...; all 58 slugs are in `hens_index.json`).
  The full-size image is `https://hens333.com/_astro/<slug>.<8-char hash>.webp`.
  The hash is a content hash of the build: it changes when an image is re-exported, so a manifest that stores it goes
  stale again. Thumbnails carry a second suffix (`<slug>.<hash>_<suffix>.webp`, 160-1300 px wide) - do not fetch those.
- **Resolve at fetch time instead of storing the hash:** on the map page, the last three `<img>` tags have
  `data-style="classic|dark|empty"` and NO `srcset`; their `src` is the full-size file. (The same hashes appear in the
  index page's thumbnails: full-size URL = thumbnail URL with the `_<suffix>` removed. Checked on 16 maps, 21 files.)
- **Each map now has three styles** (the page switch says "Classic / Dark / No numbers"):
  - `classic` - the Lethia image we already use, still 2000 x 2200 (Fallen Refuge 1600 x 2200; Midwich 2000 x 2000 and now a .webp,
    it was a gif). The bytes are re-encoded: Coal Tower and Trickster's Delusion have a different sha256 than the
    manifest, same pixel size. Whether the pixels are identical (i.e. whether the committed overlay affines still hold)
    is UNVERIFIED - `register_overlays.py --report` will say.
  - `dark` - NEW: a flat-colour raster drawn **on the 8 m tile grid**, with the clock numbers. See 3.2: this is the
    most useful find of the survey.
  - `empty` ("No numbers") - the same raster with no text at all (Coal Tower: 470 bytes, 9 exact colours).
- Verified to load today (HTTP 200, `image/webp`): all three styles of Coal Tower; classic of Trickster's Delusion and
  Hartshorne Mall; dark of The Game and Azarov's; `empty` of Azarov's, Rotten Fields, Forgotten Ruins, Nostromo,
  The Game, Dead Dawg Saloon, RPD East Wing, Mother's Dwelling, Midwich, Trickster's Delusion, Garden of Joy,
  Shelter Woods, Grim Pantry, Fallen Refuge. 21 files on 16 maps; the other 112 proposed Hens URLs are derived from the
  index page and were NOT loaded one by one (politeness).
- Coverage changed: **Hartshorne Mall is there** (classic only, with room names, stairs and two EXIT marks);
  **Lampkin Lane is gone** (retired map); the full 2v8 Police Station was never there. Old variations (Coal Tower II,
  Badham II-V, ...) are behind a switch and marked "Custom games only". 58 cards in total.
- Credits now read "Callout map images by Lethia and diesermerlin" / "Classic map image by Lethia" / page "based on
  the callouts page Broosley and Evo built in Hens' Discord, modified by Zexov". Still no licence or terms.
- robots.txt today is only Cloudflare's content-signal preamble: no `User-agent` rule and **no Crawl-delay any more**
  (it was 5 s in November). I kept 4-5 s between requests; the fetch tool should keep its 5 s.

### 0.2 Wiki outlines "changed upstream": a re-export, not a rework - LOADED (the owner's overlays folder, fetched 13:55-13:58 today)

Of the 71 wiki files in the manifest, **40 have a new sha256** (38 single-floor `outline` files + both RPD East Wing
floors); all 21 `official` diagrams, The Game, Midwich, full RPD, RPD West, Forgotten Ruins (surface) and Toba Landing
are byte-identical. Pixel size is still 448 x 448. I traced each fresh outline (largest non-background blob, 20 px per
tile) and compared it with the committed `bounds_polygon_m` under all eight turns / mirrors (`outline_compare.txt`):

- **36 of the 37 changed outlines that have committed bounds are the same shape** (IoU 0.991-1.000, same bbox, same tile
  area): a re-export / restyle only. That includes Mother's Dwelling, Temple of Purgation, Torment Creek, Nostromo and
  Lampkin Lane.
- **One needs a look: Azarov's Resting Place.** The label is still "176 sqT / 11,264 m2" and the counted outline is the
  one we have, but the new picture adds **six darker 2 x 2-tile squares inside the border, in the notches of the shape**
  (left side at mid height, right side at mid height). Traced by the outer border the blob is now about 200 sqT, so
  `register_overlays.py`'s "area equals the wiki's EXACTLY" test will fail or pick up the wrong shape. What the dark
  squares mean is not explained on the page (UNVERIFIED: tiles that exist but are not counted as playable area).
  The Hens tile raster for Azarov's is 12 x 18 tiles, like ours.
- Not comparable (no committed bounds): The Underground Complex and RPD East Wing lower / upper changed bytes; shape
  change unknown.

Per-map numbers (traced bbox and area, committed bbox and area, IoU, best turn): `outline_compare.txt`.

---

## 1. Short answers

1. **"Numbered zones / tiles" exists in four forms** (section 2): the clock (1-12 around the edge), a 3 x 3 numbered
   zone grid, named zones (MID / TOP MID / BOT MID, M, S, WT ...), and tile-grid drawings. No public resource numbers
   every tile.
2. **Best new source: the Hens "Dark" / "No numbers" style** - a metric tile raster for 44 of our 47 maps, incl. wall
   plans for six of the nine `stub` maps. It can be read into numbers by a 30-line palette parser.
3. **A machine-readable set already exists under MIT:** `ameljavaid/dbd-clock-overlay`, `tools/final.json` - 57 maps,
   8 m tile grid as text, clock-number positions, M / S boxes.
4. **One repository bundles five more artists' sets** (223 images): numbered zones (KaiserAleex), tile symbols
   (EagerFace), isometric drawings (SamoelColt, DbD League), a competitive team's sheet (Istari).
5. **True renders:** only per-TILE aerial views exist (wiki, nine maze-tile types). No orthographic render of a whole
   map was found anywhere; the two "3D" sets are isometric art.
6. **Numbers:** no public set of generator / hook / totem / pallet / window / gate coordinates. Nothing changed there.

---

## 2. What the community means by "numbered zones / tiles" (point 5)

### 2.1 The clock system (the standard)
- Hens' page (LOADED): "Every map uses the clock system: the edge is split into 12 sections, with 12 at the top
  middle. Say 'killer at 4' and the whole team knows where to look." Per-map page: "Call by the numbers around the
  edge: 12 is the top middle, then clockwise. M is the main building, S the shack."
- One overlay's credits call it "the community standard (12 sections around the map, M = main building, S = shack)
  popularised by CompDBD and Hens' community" (LOADED, `gh/amel_README.md`).
- Used by every set found: Hens (Lethia), Istari / StanleyWav, DbD League, SamoelColt, EagerFace, and all 20-odd
  overlay programs on GitHub.
- The numbers are placed along the EDGE of the outline, roughly evenly, bent around notches. They are zones of the
  perimeter, not tiles. The middle gets words: `MID`, on long maps `TOP MID` / `BOT MID`.

### 2.2 What fixes "12"
**Nothing in the game. 12 is the top middle of the picture as its artist drew it.** There is no in-game compass and,
outdoors, no fixed gate to anchor on. Evidence:
- The definition above names only the image ("top middle").
- The author of the isometric Steam set, answering a reader who said main is usually 12 and shack 6: no generally
  accepted orientation existed when the maps were made and he used his own judgment (LOADED through the fetch tool,
  comment section of Steam guide 2899093390).
- The Istari pack ships **two** Dead Dawg Saloon sheets, "EU" and "NA" (file names LOADED, images not opened):
  regions call the same map differently.
- Our own registration in November found several Hens images turned 90 / 180 degrees against the wiki outline.
- Measured on the 48 outdoor layouts of `final.json` (which follow Hens' placement): the main building sits in the
  top third of the clock (10-2 o'clock) on 35 of the 41 maps that have one off-centre main (12: 13 maps, 11: 8,
  1: 6, 2: 6, 10: 2), in the centre on 7; the shack sits at 4-8 o'clock on 39 of 44. So the working convention is
  **"main building up, shack down"**, applied by eye - a tendency, not a rule (Suffocation Pit II has main at 4,
  Dead Dawg has the shack at 9).
- Indoor maps anchor on fixed features instead: Hartshorne Mall's classic sheet has "EXIT" at 12 and at 6; The Game's
  dark sheet is drawn as a diamond with the numbers on its four sides.

Consequence for us: a clock number is a statement about a picture. To put clock numbers on the pane we need (a) the
artist's frame for that map (we register it already) and (b) the unknown turn between that frame and the trial -
exactly the "orientation is not known" note in MAP_SPEC. Players resolve (b) by looking for the main building and
the shack; so can the localizer, once it knows where they are.

### 2.3 Numbered zones (3 x 3)
- **KaiserAleex's set** (LOADED: Coal Tower, The Game upper floor): the wiki outline cut into nine zones numbered like
  a keypad - 7 8 9 on top, 4 5 6, 1 2 3 at the bottom, 5 = middle - with the main building drawn as an orange square
  and the shack as a small pentagon, tile dimensions on the edges. This is the only set that literally shows
  "numbered zones", and probably what the owner saw.
- `Venjyy/EchoMap` offers both modes in its UI: "Reloj de 12 horas o Teclado numerico de 9 zonas" (LOADED README).

### 2.4 Named zones and letters
`M` main building, `S` shack, `MID`, `TOP MID`, `BOT MID` everywhere. Realm landmarks: `WT` water tower, `WT/L`
water tower or logs (Coal Tower), `H` hill, `P` (a small building on Dead Dawg and Family Residence - even the
`final.json` author marks it "to confirm"), `C|H` / `CT/HV` cow tree or harvester (Coldwind), `H/FB` or `2S/HOP`
house / fun bus or two-storey / House of Pain (Badham), `T`, `LIB`, `TV`, `GARDEN`, `UFO` (Nostromo).
Hartshorne Mall: Atrium, Department, Restrooms, Food Court, Lib, Bedroom Store, Sports, Music, Gaming, Renovation,
Kids Store. Midwich (from `isJeffu/dbd-clock-overlay`, `data/landmarks.json`): stairs, storage, gate, hall, staff,
class, toilets, reception, lobby, infirmary, courtyard, chem lab, library, music, lockers.

### 2.5 Tile grids
- **Hens dark / no-numbers:** every 8 m tile is a 100 px cell; 16 m squares are shaded by kind; main building red,
  shack purple. No numbers on the tiles themselves.
- **EagerFace:** grid lines of the 16 m tiles, a symbol of the maze-tile walls in each tile that holds one, clock
  numbers in bubbles, "132 sqT" in the corner.
- **BHVR's own diagram** (`AltMapOutline_*`, already used): teal 16 m squares = maze tiles.
- **The wiki outline:** only edge lengths in tiles ("10T / 80m").
- Nobody publishes a lettered or numbered grid (A1, B2 ...) and nobody numbers the tiles. If the owner wants numbers
  ON tiles, that would be our own invention; the clock and the 3 x 3 zones are what other players would understand.

---

## 3. The resources

Usability key: **(a)** reference underlay in the owner's private overlays folder, **(b)** structure footprints / tile
grids extracted as NUMBERS that may be committed, **(c)** fixed landmarks for the localizer.

### 3.1 deadbydaylight.wiki.gg (point 1)
robots.txt LOADED today: `User-agent: *` -> `Allow: /`, Content-Signal `search=yes, ai-train=no, use=reference`;
disallowed: `/index.php`, `/api.php`, `/rest.php`, `/wiki/File:`, `/wiki/Special:`, `/wiki/MediaWiki:`, action / diff
/ search URLs; AI-training crawlers banned by name. `/wiki/<page>`, `/wiki/Category:`, `/wiki/Module:` and `/images/`
are allowed. Page text CC BY-NC-SA 3.0.

| What | File pattern | Coverage | Shows | (a) | (b) | (c) |
|---|---|---|---|---|---|---|
| Map Layout outline (known) | `<Map>Outline.png`; variants `<Map>IIOutline.png`, `<Map>IIIOutline.png`, `<Map>(2v8)Outline.png`; floors `..._LowerFloor / _UpperFloor(s) / _Surface` | all maps except Trickster's Delusion, Hartshorne Mall, the Forgotten Ruins dungeon and Wretched Shop (2v8) (red links on the Realms page; direct probes 404) | outline, edge lengths in tiles / m, tile area | fallback | yes (done) | no |
| ... variants **not in the manifest** | as above | 27 files on 19 maps (section 4, column 5): II for all five MacMillan maps, both Yamaoka maps and Mount Ormond (+III); Badham IV and V (I-III share one file); 2v8 for 16 maps. All 27 answered HTTP 200 | same | only if a variant is modelled | yes | no |
| BHVR diagram from the Thai client (known) | `AltMapOutline_<Realm>_<Map>.png`, 688 x 688; The Game `_up` / `_down` | the 20 maps already in the manifest. Eleven more names guessed from the game's map codes (Ind_Storehouse, Ind_Forest, Jnk_Office, Jnk_Garage, Frm_Silo, Swp_GrimPantry, Brl_MaHouse, Brl_Temple, Eng_Street, Wal_Level_01, Qat_Lab) all 404: no more found (guessed names only - UNVERIFIED that none exists under another name) | main building, shack, maze tiles, gate bars | personal reference | yes (done for 9) | hints |
| Maze tile "Aerial view" renders | `Jungle_Gym_Layout.png`, `Long_Wall_Jungle_Gym_Layout.png`, `Pallet_Gym_Layout.png`, `TL_Layout.png`, `4Lane_Gym_Layout.png`, `Debris_Pile_Gym_Layout.png`, `Locker_Gym_Layout.png`, `Labyrinth_Gym_Layout.png`, `Variant_Gym_Layout.png` (745 x 745; four LOADED) | nine maze-tile TYPES, shot on Mount Ormond | **a real top-down in-game picture of one tile**: walls, window, pallet, the generator spot, hook | yes | yes - wall segments / window / pallet per tile type, to be scaled by the 16 m tile | no (tile contents are random per trial) |
| Maze tile wall designs per realm | `IndustrialTileDesign.png`, `JunkyardTileDesign.png`, `FarmTileDesign.png`, ... 17 files (1450 x 800; one LOADED) | realms up to Dvarka | ground-level screenshots, not top-down | no | no | no |
| Per-floor plans for indoor maps | only the per-floor outlines (known) and The Game's two BHVR diagrams | The Game, Midwich, RPD x3, Forgotten Ruins surface, Hawkins (one outline) | outline only, no rooms | fallback | bounds per floor | no |
| Pages on tiles / generation | `/wiki/Maze_Tiles`, `/wiki/Structures`, `/wiki/Killer_Shack`, `/wiki/Hills`, `/wiki/Basement`, realm structure pages (Water Tower, Wood Pile, Crane, School Bus, Harvester, Pier, Shrine ...) | - | prose only. No tile dimensions on these pages, no top-down picture of shack or hill, no page on map generation, no landmark-tile list. Useful facts: maps WITHOUT a shack (Lampkin Lane, Treatment Theatre, The Game, Underground Complex, Midwich, RPD, Nostromo); maps WITHOUT hills (13 listed); Wreckers' Yard and Rotten Fields always have the basement in the shack | - | facts for `notes` | - |
| `Module:Datatable` (Lua data) | `/wiki/Module:Datatable` | 47 maps, ids 1-51 | per map: `name`, `altName` (the game's code name: Warehouse, Storehouse, Foundry, Forest, Mine, Office, Lodge, ... QuiLevel01, Liminal), `realm`, `size` in tiles (per floor for indoor maps), `variations` (size + patch of each, "(2v8)" suffix), `release`, `landmark`. Fields `minHooks / maxHooks / minPallets / maxPallets` are documented but not filled in the part I read (first 100,000 of 138,805 characters) | - | yes: sizes, variants, patch numbers for `gen_map_stubs.py` | no |

Three things noticed on the way:
- **`AltMapOutline_Sub_Street.png` is listed under Badham Preschool in our manifest, and probably is not Badham.**
  The wiki shows it in Badham's gallery (LOADED), but `Sub_Street` is Lampkin Lane's code (the wiki's own data: Lampkin
  Lane `altName = "Street"`, Badham `altName = "ElmStreet"`, icon prefix `Eng_`), and the picture has a house as main
  building, no shack and no maze tiles - the killer-shack page lists Lampkin Lane as a map without shack. UNVERIFIED
  but the layout extractor should not trust it for Badham.
- **Lampkin Lane has two older outlines** (`LampkinLaneOutline_old.png` up to 5.7.0, `LampkinLaneOutline_570.png`
  5.7.0-7.7.0): the Hens classic image that did not match in November probably shows one of them.
- **Hartshorne Mall is out.** The wiki data has `release = "10.3.0"`, Hens has a sheet, a hub site shows patch 10.3.2.
  Our `_index.json` still says `available: false`. Whether it is in the live pool: UNVERIFIED (no patch notes read).

### 3.2 Hens' callouts - the new "Dark" and "No numbers" styles (point 2) - LOADED, 21 files
`https://hens333.com/callouts/` . Images by Lethia and diesermerlin. No licence.

What the files are (measured, not read from a legend - the site publishes none):
- A lossless-looking raster with a **fixed palette**. Outdoor maps: **100 px per 8 m tile** (12.5 px/m) plus a 40 px
  frame, so Coal Tower = 10 x 14 tiles = 1080 x 1480 px. (The numbered `dark` file of Azarov's is the same drawing at
  125 px per tile; always take the scale from the frame, or use `empty`.)
- Colours: `#e6e6e6` wall line (20 px), `#000000` outer stroke, transparent outside; `#0d0d0d` a one-tile ring along
  the wall; `#1a1a1a` ordinary ground, drawn as 16 m squares; `#262626` and `#404040` shaded 16 m squares;
  `#bf3030` main building; `#7830bf` shack. Forgotten Ruins has two more (`#195d80`, `#19804d`).
- **What the two greys mean is inferred, UNVERIFIED:** on Coal Tower the five `#262626` squares sit exactly where
  BHVR's diagram has its five teal maze tiles, and the one `#404040` square is where the classic sheet says "WT";
  on Dead Dawg Saloon there are two `#262626` squares and our extraction from BHVR's diagram also found two tile
  slots. So `#262626` = maze tile, `#404040` = other landmark tile, on the two maps where I could check.
- Coal Tower counts 140 - 8 = **132 tiles, the wiki's area exactly**; main building 4 x 4 tiles (32 m), shack 2 x 2.
- Sampling the centre of every 100 px cell turns the picture into text (this is the whole "extractor"):

```
Fallen Refuge (10 x 16)      Shelter Woods (14 x 12)       legend
eeeeee                       eeeeeeeeeeee                  e edge ring   . ground
e....e                       e........mme                  m #262626     L #404040
e....eeeee                   e........mmeee                M main        S shack
e..MM....e                   e..MMMM....mme
e..MM....e                   e..MMMM....mme
e......mme                   e..MMMM..LL..e
e......mme                   e..MMMM..LL..e
e........e                   e............e
e........e                   e............e
emm......e                   emm..SS..mmeee
emm......e                   emm..SS..mme
e....SS..e                   eeeeeeeeeeee
e....SS..e
eee....mme
  e....mme
  eeeeeeee
```

- **Indoor and special maps are wall plans**, not tile grids (LOADED: Midwich, RPD East Wing, Trickster's
  Delusion): white wall lines with door gaps, rooms, the main building's outline. The Game is drawn as a diamond
  (one picture for both floors, turned 45 degrees); Nostromo keeps the tile grid inside a border with diagonal walls. Odd pixel sizes (1340 x 1260, 1972 x 1504, 1470 x 1420) mean no clean tile scale:
  scale has to come from the wiki's per-floor outline.
- **It does not always agree with the wiki** (bbox in tiles from the pixel size of all 44 files, section 4):
  33 single-floor maps have our bbox (three of them turned 90 degrees: Torment Creek, Dead Sands, Mother's Dwelling);
  **Shelter Woods (14 x 12, about 164 tiles, wiki 14 x 14 / 176), Grim Pantry (16 x 14, wiki 14 x 14) and Fallen
  Refuge (10 x 16, about 152 tiles, wiki 10 x 14 / 128) are a different shape** - older or simply wrong. Equal bbox
  does not prove equal shape for the rest (only Coal Tower was counted). The IoU gate of `register_overlays.py`
  must stay.
- Usability: **(a)** yes, and better than the classic (grid-true, small, the tool can find its scale without
  fitting); **(b)** yes - bounds, main building, shack, tile slots, landmark squares, indoor walls, all as numbers;
  **(c)** main building and shack as `fixed: false` hints for about 33 outdoor maps (today 9), wall plans for indoor maps.
  One published arrangement, like every picture: `fixed: false`, never on the live pane, and whether the main building
  really sits there in every trial stays an in-game question.
- Patch / date: unknown; the set includes Hartshorne Mall (10.3.0), so it is maintained. Old variations are kept.

### 3.3 Other artists' sets, bundled in `LucaFontanot/dbd-map-overlay` (point 2) - LOADED (tree + one image per set)
`https://github.com/LucaFontanot/dbd-map-overlay` (48 stars, pushed 2026-10-24, code Apache-2.0). Folder
`maps/<Artist>/<Realm>/<Map>.<ext>`, 225 files. `CREDITS.md` names the artists; the images have no licence of their
own, the Apache licence does not make them free. The same six sets are shown on `https://dbdvault.com/comp/maps`
("45 maps, 223 layouts, 6 artists", hashed URLs `/MapCallouts/<artist>/<slug>.<hash>.webp`, no terms stated).

| Set | Files / our maps | What it shows | Ortho? scale? | Date | (a) | (b) | (c) |
|---|---|---|---|---|---|---|---|
| **KaiserAleex** "2D detailed" | 50 / 41 | wiki-outline base, **zones numbered 1-9**, main building + shack marks, edge lengths. Indoor maps as **floor plans per floor with exit gates (yellow), stairs (green), holes / drops (red)** and the rooms' furniture blocks: The Game, Midwich, RPD East / West, Forgotten Ruins, each upper + lower + combined | yes; 257-360 px, so about 2.5 px/m - coarse | no Dead Sands, Fallen Refuge, Freddy's, Trickster's, Hartshorne: before mid-2025 | zones overlay | zone grid; indoor gate / stair / drop spots (coarse) | **indoor exit gates and stairs are the only public source of those** |
| **EagerFace** "2D iconographic" (dbdmaps.com) | 39 / 39 | 16 m tile grid lines, clock numbers, main building drawing, shack, **a wall symbol for the maze-tile type in each tile**, roads, realm landmark ("Wood Pile or Water Tower"), tile area | yes, hand-drawn on the grid; 1536 x 2048 | lacks every map since Ormond Lake Mine: about patch 8.x. dbdmaps.com did not answer today (TLS handshake failed twice) - site state UNVERIFIED | detailed underlay | tile slots + which tile type the artist saw there (`tile_slots[].allowed`) | weak |
| **Istari / StanleyWav** "2D detailed" | 35 / 29 (+ MacMillan II set, Dead Dawg EU and NA, The Game and Midwich as gif) | Hens-style sheet of a competitive team: clock, M / S / WT/L boxes, TOP MID / BOT MID | yes; 4800 x 4800 | no Ormond, Red Forest, Yamaoka, Withered Isle | duplicate of Hens | no gain | no |
| **SamoelColt** "3D" (Steam guide 2899093390, "Maps (isometric) update 9.2.0", posted 2022-12-08, updated 2025-09-27) | 47 / 43, floors separately, incl. full RPD | **isometric** drawing: sectors MAIN / MID / SHACK, clock numbers, drawn landmark models | **no** - isometric, 1920 x 1080, watermarked | 9.2.0 | no (cannot be registered) | no | no |
| **DbD League** "3D futuristic" | 9 / 9 (MacMillan x5, Autohaven x4) | a **3D diorama render** of the map with loops, trees, the main building, clock numbers, legend; "not all in-game elements are shown" | **no** - perspective render, 3840 x 2160 | unknown | eye candy | no | no |
| Hens333 (copy of the classic set) | 45 / 45 incl. **Lampkin Lane** | the classic sheets as of autumn 2026 | - | - | only for Lampkin Lane | - | - |

The Steam guide's author allows reuse "as long as my name and links stay visible" (comment, LOADED through the fetch
tool, which also reported the guide as hidden by Steam for a guideline violation - UNVERIFIED why).

### 3.4 Machine-readable data (point 4)

| Resource | Licence | What | Value |
|---|---|---|---|
| **`ameljavaid/dbd-clock-overlay`, `tools/final.json`** (= `callout_trace.json`), LOADED, saved as `gh/amel_final.json` | MIT; "no game files, artwork or other people's images are included"; shapes "measured from each map's published size and outline" on the wiki, number positions "follow" Hens | 57 maps (all of ours except Lampkin Lane, full RPD and Midwich; plus 13 old variations). Per map: `grid` = rows of `#` / `.`, **one character per 8 m tile**; `labels` = clock numbers and words with normalised x / y; `buildings` = boxes for M, S, WT, P, H ... ; `indoor`; `source` (`fandom` 50, `hens` 7). `docs/callout-abbreviations.md` gives box sizes in tiles (shack 1.5 x 1.5, water tower 1.2 x 1.2 ...) | every outdoor grid I summed equals the wiki tile area (Coal Tower 132, Azarov's 176, Shelter Woods 176, Fallen Refuge 128, Grim Pantry 168: it follows the WIKI shape where Hens' dark raster does not). The seven `hens`-sourced grids are rough (Trickster's 17 x 15, Hartshorne 15 x 15, The Game 15 x 11). **This is the clock as numbers**: enough to draw our own numbered pane without anybody's picture |
| `isJeffu/dbd-clock-overlay`, `data/landmarks.json`, `data/maps.json` | GPL-3.0 | named points (normalised) for Midwich (28 rooms) and Wreckers' Yard; map list with aliases. Its installer downloads Hens' images, none are in the repo | room names for Midwich |
| `Genesiith/DBDMap`, `maps/maps.json` | repo licence unclear | realm / map names EN + FR, aliases | names only |
| wiki `Module:Datatable` | CC BY-NC-SA 3.0 | sizes, variations with patch, code names (3.1) | stub generator |
| Datamined spawn data | - | **not found.** Searches for datamined tile layouts, generator / hook / totem / pallet / window / gate positions returned nothing; `Masusder/UEParser` (Apache-2.0, 2 stars, last push 2025-02) is a parser for the game's asset files, not a data set. Reading the game's files is outside our fair-play line anyway - if this ever looks tempting, stop and ask | none |
| dbd.tricky.lol API | - | `/api/maps` answered 403 to the fetch tool. Content UNVERIFIED (known for perk / character data) | none shown |

### 3.5 Renders from detached cameras, videos, official art (point 3)
- **Whole maps: nothing.** No orthographic or free-camera render of a complete map turned up in any search (overhead
  renders, free cam, drone, spectator, Unreal viewer, extracted assets). The honest inventory is: BHVR's schematic
  diagrams (20 maps, some pre-rework), the nine per-tile aerial pictures on the wiki, two isometric art sets.
- **Per tile: yes** - the wiki's nine `*_Layout.png` aerial views (3.1). `wiki_Jungle_Gym_Layout.png` in `img/` shows
  what they are: a straight-down in-game picture of one 16 m tile with its walls, pallet and the lit generator.
- **DbD League's dioramas** are 3D scenes built by the league (nine maps), tilted camera, simplified.
- **BHVR forums:** `forums.bhvr.com` no longer resolves (DNS error today; a search snippet says the forum was to
  close on 2026-11-01). Its "Mapping the Realm" category was map FEEDBACK, per a search summary - UNVERIFIED, gone.
  Our RESEARCH.md cites five forum URLs that are now dead.
- **YouTube fly-overs, dev-stream top-downs, art-book plans, DeviantArt / Imgur / Reddit albums:** searches found
  none. Not opened: YouTube and Reddit themselves (search engines returned no candidate to open). UNVERIFIED absence.
- **Fog Companion** (Overwolf app by "Merlin", hub `fogcompanion.com`, footer "(c) 2026 Merlin Westphal"): shows a
  callout graphic for the detected map; has "callout packs" and a browser "Studio" map editor ("block out walls, name
  the areas, set one palette for the pack"). The public pack list at `/packs` shows **0 packs** today ("Nothing has
  made it through review yet"). robots.txt disallows `/api/` and `/render/`. Nothing to fetch. That its author is
  the "diesermerlin" of the Hens credits, and that the dark style comes from that Studio, is my guess - UNVERIFIED.
- **Other overlay programs** (20-odd on GitHub, most from the last two months; LOADED trees of twelve): they ship or
  download Hens' classic images (`H4RDC0RN/dbd-overlay`, `emod108`, `erktiky`, `ployt0`, `MagerlinC/DBDMaps`,
  `senisinx/fog-scout` - the last also the dark set, "use allowed by Hens" for that project only, per its
  THIRD_PARTY file) or the six packs above (`Genesiith/DBDMap`). None registers scale or orientation: they show the
  picture in a corner. None draws the player's position.

---

## 4. Coverage: our 47 maps x sources

Columns 4-6 are the wiki; "BHVR diagram" = `official` in the manifest. Numbers in the artist columns = image files for
that map (floors and variants count separately). "grid JSON" = `final.json` (3.4). T = 8 m tiles.

| # | Map | repo status | wiki outline in manifest | wiki variants NOT in manifest | BHVR diagram | Hens classic | Hens dark + no-numbers tile raster (bbox vs our bounds) | Kaiser zones | EagerFace tiles | Samoel iso | Istari | League 3D | grid JSON |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Azarov's Resting Place | partial | yes | (2v8) | - | yes | yes, 12x18 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 2 | Blood Lodge | partial | yes | - | yes | yes | yes, 12x14 T = ours | 1 | 1 | 1 | 1 | 1 | yes |
| 3 | Gas Heaven | partial | yes | (2v8) | yes | yes | yes, 14x12 T = ours | 1 | 1 | 1 | 1 | 1 | yes |
| 4 | Wreckers' Yard | partial | yes | (2v8) | yes | yes | yes, 16x12 T = ours | 1 | 1 | 1 | 1 | 1 | yes |
| 5 | Wretched Shop | partial | yes | - | - | yes | yes, 14x14 T = ours | 1 | 1 | 1 | 1 | 1 | yes |
| 6 | Grim Pantry | partial | yes | - | - | yes | yes, but 16x14 T vs ours 14x14: DIFFERENT SHAPE | 1 | 1 | 1 | 1 | - | yes |
| 7 | The Pale Rose | partial | yes | - | yes | yes | yes, 12x14 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 8 | Fractured Cowshed | partial | yes | - | yes | yes | yes, 12x14 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 9 | Rancid Abattoir | partial | yes | (2v8) | yes | yes | yes, 14x12 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 10 | Rotten Fields | partial | yes | - | yes | yes | yes, 12x16 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 11 | The Thompson House | partial | yes | (2v8) | yes | yes | yes, 14x14 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 12 | Torment Creek | partial | yes | (2v8) | - | yes | yes, 12x14 T = ours turned 90 | 1 | 1 | 1 | 1 | - | yes |
| 13 | Disturbed Ward | partial | yes | (2v8) | yes | yes | yes, 14x14 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 14 | Father Campbell's Chapel | partial | yes | (2v8) | yes | yes | yes, 12x16 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 15 | Nostromo Wreckage | partial | yes | - | - | yes | yes, 12x14 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 16 | Toba Landing | partial | yes | - | - | yes | yes, 14x12 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 17 | Dead Sands | partial | yes | - | - | yes | yes, 12x14 T = ours turned 90 | - | - | 1 | 1 | - | yes |
| 18 | Eyrie of Crows | partial | yes | - | - | yes | yes, 14x12 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 19 | The Game | stub | lower, upper | - | yes | yes | yes (plan, 1248x1384 px) | 3 | 1 | 2 | 1 | - | yes |
| 20 | Dead Dawg Saloon | partial | yes | (2v8) | yes | yes | yes, 12x12 T = ours | 1 | 1 | 1 | 2 | - | yes |
| 21 | Lampkin Lane | partial (retired) | yes | - | - | archived copy | - | 1 | 1 | 1 | - | - | - |
| 22 | The Underground Complex | stub | yes | - | - | yes | yes (plan, 920x1460 px) | 1 | 1 | 1 | 1 | - | yes |
| 23 | Treatment Theatre | partial | yes | - | yes | yes | yes, but 8.4x16.2 T vs ours 12.75x10.875: DIFFERENT SHAPE | 1 | 1 | 1 | - | - | yes |
| 24 | Mount Ormond Resort | partial | yes | II III (2v8) | yes | yes | yes, 14x14 T = ours | 1 | 1 | 1 | - | - | yes |
| 25 | Ormond Lake Mine | partial | yes | - | - | yes | yes, 12x12 T = ours | 1 | - | 1 | - | - | yes |
| 26 | Raccoon City Police Station | stub | lower, upper | - | - | - | - | - | - | 2 | - | - | - |
| 27 | Raccoon City Police Station East Wing | stub | lower, upper | - | - | yes | yes (plan, 1972x1504 px) | 3 | 1 | - | - | - | yes |
| 28 | Raccoon City Police Station West Wing | stub | lower, upper | - | - | yes | yes (plan, 2412x1864 px) | 3 | 1 | - | - | - | yes |
| 29 | Mother's Dwelling | partial | yes | (2v8) | - | yes | yes, 12x14 T = ours turned 90 | 1 | 1 | 1 | - | - | yes |
| 30 | The Temple of Purgation | partial | yes | - | - | yes | yes, 12x12 T = ours | 1 | 1 | 1 | - | - | yes |
| 31 | Midwich Elementary School | stub | lower, upper | - | - | yes | yes (plan, 1340x1260 px) | 3 | 1 | 2 | 1 | - | - |
| 32 | Trickster's Delusion | stub | NONE | - | - | yes | yes (plan, 1470x1420 px) | - | - | - | - | - | yes |
| 33 | Badham Preschool | partial | yes | IV V | yes | yes | yes, 12x12 T = ours | 1 | 1 | 1 | - | - | yes |
| 34 | Forgotten Ruins | stub | surface | - | - | yes | yes (plan, 1160x1080 px) | 2 | - | 2 | 1 | - | yes |
| 35 | The Shattered Square | partial | yes | - | - | yes | yes, 12x12 T = ours | 1 | 1 | 1 | 1 | - | yes |
| 36 | Coal Tower | partial | yes | II (2v8) | yes | yes | yes, 10x14 T = ours | 1 | 1 | 1 | 2 | 1 | yes |
| 37 | Groaning Storehouse | partial | yes | II | - | yes | yes, 16x16 T = ours | 1 | 1 | 1 | 2 | 1 | yes |
| 38 | Ironworks of Misery | partial | yes | II | yes | yes | yes, 12x14 T = ours | 1 | 1 | 1 | 2 | 1 | yes |
| 39 | Shelter Woods | partial | yes | II (2v8) | - | yes | yes, but 14x12 T vs ours 14x14: DIFFERENT SHAPE | 1 | 1 | 1 | 2 | 1 | yes |
| 40 | Suffocation Pit | partial | yes | II (2v8) | yes | yes | yes, 10x16 T = ours | 1 | 1 | 1 | 2 | 1 | yes |
| 41 | Hartshorne Mall | stub (available:false) | NONE | - | - | yes | - | - | - | - | - | - | yes |
| 42 | Fallen Refuge | partial | yes | - | - | yes | yes, but 10x16 T vs ours 10x14: DIFFERENT SHAPE | - | - | 1 | - | - | yes |
| 43 | Freddy Fazbear's Pizza | partial | yes | - | - | yes | yes, 14x12 T = ours | - | - | 1 | - | - | yes |
| 44 | Garden of Joy | partial | yes | - | - | yes | yes, 14x12 T = ours | 1 | 1 | 1 | - | - | yes |
| 45 | Greenville Square | partial | yes | - | - | yes | yes, 12x18 T = ours | 1 | 1 | 1 | - | - | yes |
| 46 | Family Residence | partial | yes | II (2v8) | yes | yes | yes, 12x16 T = ours | 1 | 1 | 1 | - | - | yes |
| 47 | Sanctum of Wrath | partial | yes | II (2v8) | yes | yes | yes, 14x14 T = ours | 1 | 1 | 1 | - | - | yes |

Totals: Hens classic 45 maps, Hens dark + tile raster 44, KaiserAleex 41, EagerFace 39, SamoelColt 43, Istari 29,
grid JSON 44, BHVR diagram 20.

**Best source per group**
- 33 single-floor `partial` maps whose Hens tile raster has our bbox: Hens `tiles` (+ BHVR diagram where it exists, as a
  second opinion) -> main building, shack, tile slots.
- Shelter Woods, Grim Pantry, Fallen Refuge: wiki outline stays the truth; `final.json` for the clock; EagerFace /
  KaiserAleex for structure hints (Fallen Refuge has neither).
- Treatment Theatre: Hens wall plan vs wiki outline disagree in proportion - needs eyes.
- The nine `stub` maps: Hens wall plans (The Game, Hawkins, RPD East, RPD West, Midwich, Trickster's Delusion,
  Forgotten Ruins), KaiserAleex floor plans with gates / stairs / drops (The Game, Midwich, RPD East / West,
  Forgotten Ruins), wiki per-floor outlines for the scale. Hartshorne Mall: Hens classic sheet only.
  **Full 2v8 Police Station: wiki per-floor outlines and two isometric drawings, nothing else.**
- Lampkin Lane (retired): wiki outline + archived Hens classic + KaiserAleex + EagerFace.

---

## 5. Ranked recommendation

1. **Repair the Hens source and take all three styles** (`callouts`, new `callouts_dark`, new `tiles`). Change
   `fetch_overlays.py` to resolve the image from the per-map page at fetch time (0.1); keep 5 s. Expect "changed
   upstream" on all 45 classics (re-encoded).
2. **Read the `tiles` raster into numbers** - a sibling of `extract_layout.py` that needs no colour segmentation:
   find the frame, sample cell centres, emit `bounds` (check against the wiki: exact tile area + IoU), main building,
   shack, `tile_slots` for `#262626`, landmark structures for `#404040`, all `fixed: false`. This would lift
   main-building / shack / tile structures from 9 maps to about 33, among them the maps the owner actually plays, and
   give a second, independent reading for the nine we have. Refuse on shape mismatch (three known).
3. **Draw our own clock** from numbers instead of showing someone's sheet: perimeter split into 12 from "12 = top
   middle" of the registered frame, cross-checked with `final.json`'s label positions (MIT, attribution in
   `sources`). Add the 3 x 3 zone numbers as a second pane option; that is the literal "numbered zones".
4. **Indoor maps:** register the Hens wall plan to the wiki per-floor outline; take exit gates, stairs and drops from
   KaiserAleex's floor plans as `exit_gate_hints` / notes. First real data for the stub maps. Multi-floor
   registration is new work in the tools.
5. **Per-tile templates** from the wiki's nine aerial views (walls / window / pallet per maze-tile type) for the M8
   "tile scan" idea; EagerFace's symbols say which type an artist saw in which slot (dated, 39 maps).
6. **Housekeeping:** move `AltMapOutline_Sub_Street` to Lampkin Lane or mark it doubtful; teach the outline tracer
   Azarov's inner squares; set Hartshorne Mall's availability after checking the patch notes; add wiki variant
   outlines (II / III / IV / V / 2v8) only when a variant gets its own map file; replace the dead forum links in
   RESEARCH.md.
7. **Do not add** the isometric sets (SamoelColt, DbD League) as overlays - they cannot be registered. Keep them out
   of the manifest or as `reference only`.

Licence position for all of it is unchanged: other people's pictures go to the owner's private folder and are never
committed; numbers we derive are ours to commit with the source named. `final.json` is the one item whose licence
(MIT) would even allow vendoring the data itself.

---

## 6. JSON for `data/overlays/sources.json`

**All 341 entries are in `sources_additions.json`** (same folder; `{"sites": {...}, "maps": {"<map_id>": [entries]}}`,
entries in the manifest's schema without `sha256` / `fetched` / `size_px`, which the fetch tool writes). Variants:
`callouts` 46 (45 Hens + archived Lampkin Lane), `callouts_dark` 44, `tiles` 44, `zones` / `zones_upper` / `zones_lower`
50, `tiles_iconographic` 39, `isometric*` 47, `isometric_render` 9, `callouts_istari*` 35, `outline_ii / iii / iv / v /
2v8` 27.

What "verified" means per site:
- GitHub (181 URLs, pinned to commit `8b0f9ad`) and wiki variant outlines (27 URLs): every one answered HTTP 200 to a
  HEAD request today (`verify_results.json`).
- Hens (133 URLs): 21 loaded as images; 112 derived from the index page's hashes and marked so in their `note`.
  The `callouts` entries are meant to REPLACE the dead ones (set `primary` as before, per map).
- New variant names are proposals: `fetch_overlays.py --variant` and `register_overlays.py` know `callouts`,
  `outline*`, `official*` today.

Site blocks (replace `hens333`, add the second):

```json
{
 "hens333": {
  "name": "Hens' Callouts (hens333.com/callouts)",
  "home": "https://hens333.com/callouts/",
  "licence": "No licence or terms published on hens333.com ('Callout map images by Lethia and diesermerlin', (c) 2026 Hens). Other overlay projects state they asked Hens for permission. Personal reference only; do not redistribute.",
  "robots": "robots.txt (checked 2026-12-14): only Cloudflare's content-signal preamble, no User-agent rules and no Crawl-delay any more (5 s on 2026-11-09). Keep 5 s.",
  "min_interval_s": 5.0,
  "note": "Site rebuilt (Astro) between 2026-11-09 and 2026-12-14: /img/dbd/callouts/<Realm>/<Map>.webp is 404. Full-size files are /_astro/<slug>.<8-char content hash>.webp; the hash changes whenever the image is re-exported, so resolve it at fetch time from https://hens333.com/callouts/<slug>/ (the three <img data-style=classic|dark|empty> WITHOUT srcset near the end of the page)."
 },
 "github_dbd_map_overlay": {
  "name": "DBD Map Overlay by LucaFontanot - bundled community callout packs (GitHub)",
  "home": "https://github.com/LucaFontanot/dbd-map-overlay",
  "licence": "Repository code Apache-2.0; the map images belong to their artists (CREDITS.md: DbD League, SamoelColt, Hens333/Mistic, EagerFace, KaiserAleex, StanleyWav) and carry no licence of their own. Personal reference only; do not redistribute.",
  "robots": "raw.githubusercontent.com (static file host; no robots restriction on raw files). URLs pinned to commit 8b0f9ad13f3abbc6b039c5a579e1d3e66eb20f46 (2026-10-24).",
  "min_interval_s": 1.0
 }
}
```

One map in full, as the pattern (Coal Tower; every URL below was loaded or HEAD-checked today):

```json
{
 "macmillan_estate.coal_tower": [
  {
   "variant": "callouts",
   "site": "hens333",
   "url": "https://hens333.com/_astro/coal-tower.B6Izm6ck.webp",
   "page_url": "https://hens333.com/callouts/coal-tower/",
   "title": "Hens' Callouts - Coal Tower (classic)",
   "author": "Callout map images by Lethia and diesermerlin; callouts page for Hens",
   "licence": "No licence or terms published on hens333.com ('Callout map images by Lethia and diesermerlin', (c) 2026 Hens). Other overlay projects state they asked Hens for permission. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "Classic style (Lethia): stylised outline, clock numbers 1-12 (12 = top middle, clockwise), lettered landmark boxes (M main building, S shack). 2000x2200 px. URL loaded 2026-12-14 (HTTP 200)."
  },
  {
   "variant": "callouts_dark",
   "site": "hens333",
   "url": "https://hens333.com/_astro/coal-tower.DRxuJFVh.webp",
   "page_url": "https://hens333.com/callouts/coal-tower/",
   "title": "Hens' Callouts - Coal Tower (dark)",
   "author": "Callout map images by Lethia and diesermerlin; callouts page for Hens",
   "licence": "No licence or terms published on hens333.com ('Callout map images by Lethia and diesermerlin', (c) 2026 Hens). Other overlay projects state they asked Hens for permission. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "Dark style: flat-colour raster drawn on the 8 m tile grid with the clock numbers; main building red (#bf3030), shack purple (#7830bf), grey 16 m squares = maze-tile / landmark slots, 1-tile edge ring; indoor maps show wall plans. 1080x1480 px. URL loaded 2026-12-14 (HTTP 200)."
  },
  {
   "variant": "tiles",
   "site": "hens333",
   "url": "https://hens333.com/_astro/coal-tower.CQs7kukC.webp",
   "page_url": "https://hens333.com/callouts/coal-tower/",
   "title": "Hens' Callouts - Coal Tower (empty)",
   "author": "Callout map images by Lethia and diesermerlin; callouts page for Hens",
   "licence": "No licence or terms published on hens333.com ('Callout map images by Lethia and diesermerlin', (c) 2026 Hens). Other overlay projects state they asked Hens for permission. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "'No numbers' style: the dark tile-grid raster without any text (exact flat palette; scale readable from the grid). 1080x1480 px. URL loaded 2026-12-14 (HTTP 200)."
  },
  {
   "variant": "zones",
   "site": "github_dbd_map_overlay",
   "url": "https://raw.githubusercontent.com/LucaFontanot/dbd-map-overlay/8b0f9ad13f3abbc6b039c5a579e1d3e66eb20f46/maps/KaiserAleex/The%20Macmillan%20Estate/Coal%20Tower.png",
   "page_url": "https://github.com/LucaFontanot/dbd-map-overlay/tree/main/maps/KaiserAleex",
   "title": "KaiserAleex - Coal Tower.png",
   "author": "KaiserAleex (twitch.tv/kaiseraleex)",
   "licence": "Repository code Apache-2.0; the map images belong to their artists (CREDITS.md: DbD League, SamoelColt, Hens333/Mistic, EagerFace, KaiserAleex, StanleyWav) and carry no licence of their own. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "Numbered-zone map on the wiki outline: 3x3 (keypad-style) zone numbers, main building / shack marks; indoor maps as floor plans with exit gates, stairs and drops. 257-360 px."
  },
  {
   "variant": "tiles_iconographic",
   "site": "github_dbd_map_overlay",
   "url": "https://raw.githubusercontent.com/LucaFontanot/dbd-map-overlay/8b0f9ad13f3abbc6b039c5a579e1d3e66eb20f46/maps/EagerFace/The%20MacMillan%20Estate/Coal%20Tower.jpg",
   "page_url": "https://github.com/LucaFontanot/dbd-map-overlay/tree/main/maps/EagerFace",
   "title": "EagerFace - Coal Tower.jpg",
   "author": "EagerFace (dbdmaps.com)",
   "licence": "Repository code Apache-2.0; the map images belong to their artists (CREDITS.md: DbD League, SamoelColt, Hens333/Mistic, EagerFace, KaiserAleex, StanleyWav) and carry no licence of their own. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "Iconographic tile map: 16 m tile grid lines, clock numbers 1-12, main building / shack, maze-tile wall symbols per tile, realm landmarks, tile area. 1536x2048."
  },
  {
   "variant": "isometric",
   "site": "github_dbd_map_overlay",
   "url": "https://raw.githubusercontent.com/LucaFontanot/dbd-map-overlay/8b0f9ad13f3abbc6b039c5a579e1d3e66eb20f46/maps/SamoelColt/The%20Macmillan%20Estate/Coal%20Tower.jpg",
   "page_url": "https://github.com/LucaFontanot/dbd-map-overlay/tree/main/maps/SamoelColt",
   "title": "SamoelColt - Coal Tower.jpg",
   "author": "SamoelColt (Steam guide 2899093390, 'Maps (isometric)')",
   "licence": "Repository code Apache-2.0; the map images belong to their artists (CREDITS.md: DbD League, SamoelColt, Hens333/Mistic, EagerFace, KaiserAleex, StanleyWav) and carry no licence of their own. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "Isometric drawing with clock numbers and MAIN / MID / SHACK sectors. NOT orthographic - cannot be registered as an underlay. Author: reuse allowed 'as long as my name and links stay visible'."
  },
  {
   "variant": "callouts_istari",
   "site": "github_dbd_map_overlay",
   "url": "https://raw.githubusercontent.com/LucaFontanot/dbd-map-overlay/8b0f9ad13f3abbc6b039c5a579e1d3e66eb20f46/maps/StanleyWav/Macmillan%20Estate%20I/Coal%20Tower%201%20-%20Istari.jpg",
   "page_url": "https://github.com/LucaFontanot/dbd-map-overlay/tree/main/maps/StanleyWav",
   "title": "StanleyWav - Coal Tower 1 - Istari.jpg",
   "author": "StanleyWav / team Istari (twitch.tv/stanleywav)",
   "licence": "Repository code Apache-2.0; the map images belong to their artists (CREDITS.md: DbD League, SamoelColt, Hens333/Mistic, EagerFace, KaiserAleex, StanleyWav) and carry no licence of their own. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "Competitive team's clock callout sheet (Hens-style outline, M / S / WT boxes, TOP MID / BOT MID). 4800x4800."
  },
  {
   "variant": "callouts_istari_ii",
   "site": "github_dbd_map_overlay",
   "url": "https://raw.githubusercontent.com/LucaFontanot/dbd-map-overlay/8b0f9ad13f3abbc6b039c5a579e1d3e66eb20f46/maps/StanleyWav/Macmillan%20Estate%20II/Coal%20Tower%202%20-%20Istari.jpg",
   "page_url": "https://github.com/LucaFontanot/dbd-map-overlay/tree/main/maps/StanleyWav",
   "title": "StanleyWav - Coal Tower 2 - Istari.jpg",
   "author": "StanleyWav / team Istari (twitch.tv/stanleywav)",
   "licence": "Repository code Apache-2.0; the map images belong to their artists (CREDITS.md: DbD League, SamoelColt, Hens333/Mistic, EagerFace, KaiserAleex, StanleyWav) and carry no licence of their own. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "Competitive team's clock callout sheet (Hens-style outline, M / S / WT boxes, TOP MID / BOT MID). 4800x4800."
  },
  {
   "variant": "isometric_render",
   "site": "github_dbd_map_overlay",
   "url": "https://raw.githubusercontent.com/LucaFontanot/dbd-map-overlay/8b0f9ad13f3abbc6b039c5a579e1d3e66eb20f46/maps/DbDLeague/The%20MacMillan%20Estate/Coal%20Tower.png",
   "page_url": "https://github.com/LucaFontanot/dbd-map-overlay/tree/main/maps/DbDLeague",
   "title": "DbDLeague - Coal Tower.png",
   "author": "DbD League (discord.com/invite/dbdleague)",
   "licence": "Repository code Apache-2.0; the map images belong to their artists (CREDITS.md: DbD League, SamoelColt, Hens333/Mistic, EagerFace, KaiserAleex, StanleyWav) and carry no licence of their own. Personal reference only; do not redistribute.",
   "primary": false,
   "note": "3D diorama render with clock numbers and a legend. NOT orthographic; 'not all in-game elements are shown'. 3840x2160."
  },
  {
   "variant": "outline_ii",
   "site": "wiki_gg",
   "url": "https://deadbydaylight.wiki.gg/images/CoalTowerIIOutline.png",
   "page_url": "https://deadbydaylight.wiki.gg/wiki/Coal_Tower",
   "title": "Coal Tower II - Map Layout outline (CoalTowerIIOutline.png)",
   "author": "Dead by Daylight Wiki contributors",
   "licence": "Wiki page text CC BY-NC-SA 3.0 unless otherwise noted; outline images are community-made map diagrams of BHVR's game (see the File: page for the uploader). Personal reference only.",
   "primary": false,
   "note": "Outline of another variation of this map (custom-games-only layout since patch 8.6.0 for Badham; see the map page). Our map file describes variation I."
  },
  {
   "variant": "outline_2v8",
   "site": "wiki_gg",
   "url": "https://deadbydaylight.wiki.gg/images/CoalTower(2v8)Outline.png",
   "page_url": "https://deadbydaylight.wiki.gg/wiki/Coal_Tower",
   "title": "Coal Tower (2v8) - Map Layout outline (CoalTower(2v8)Outline.png)",
   "author": "Dead by Daylight Wiki contributors",
   "licence": "Wiki page text CC BY-NC-SA 3.0 unless otherwise noted; outline images are community-made map diagrams of BHVR's game (see the File: page for the uploader). Personal reference only.",
   "primary": false,
   "note": "Outline of another variation of this map (2v8 supersized layout). Our map file describes variation I."
  }
 ]
}
```

Hens full-size URLs for all our maps, for a quick manual check (classic | dark | no numbers; `*` = loaded today):

All under `https://hens333.com/_astro/`.

| Map id | classic | dark | no numbers |
|---|---|---|---|
| `autohaven_wreckers.azarovs_resting_place` | `azarovs-resting-place.CEf4Ha8P.webp` | `azarovs-resting-place.DAMbQtKX.webp`* | `azarovs-resting-place.CxGQEaZN.webp`* |
| `autohaven_wreckers.blood_lodge` | `blood-lodge.BofHLGVr.webp` | `blood-lodge.DkPvwiF2.webp` | `blood-lodge.Bnko2EEL.webp` |
| `autohaven_wreckers.gas_heaven` | `gas-heaven.xCEwtA7A.webp` | `gas-heaven.DHbI_QBf.webp` | `gas-heaven.D4yoxIH4.webp` |
| `autohaven_wreckers.wreckers_yard` | `wreckers-yard.DbljbH5Q.webp` | `wreckers-yard.CiMvsUzu.webp` | `wreckers-yard.BUWOPA79.webp` |
| `autohaven_wreckers.wretched_shop` | `wretched-shop.D-i8KBIf.webp` | `wretched-shop.a8HbDfX3.webp` | `wretched-shop.DQKvVo1e.webp` |
| `backwater_swamp.grim_pantry` | `grim-pantry.DxDZLeMl.webp` | `grim-pantry.C7NzxcfC.webp` | `grim-pantry.Cx1OJC9x.webp`* |
| `backwater_swamp.pale_rose` | `the-pale-rose.DI_f5s_n.webp` | `the-pale-rose.C8d7KtfR.webp` | `the-pale-rose.ngB8Wlnj.webp` |
| `coldwind_farm.fractured_cowshed` | `fractured-cowshed.BmClJSEp.webp` | `fractured-cowshed.C08UPeDJ.webp` | `fractured-cowshed.Cu8PaykB.webp` |
| `coldwind_farm.rancid_abattoir` | `rancid-abattoir.DcUlswqJ.webp` | `rancid-abattoir.X7qr4jb9.webp` | `rancid-abattoir.CDpeWezo.webp` |
| `coldwind_farm.rotten_fields` | `rotten-fields.CHu4V1IZ.webp` | `rotten-fields.CCfbpyvg.webp` | `rotten-fields.BtxYb-8S.webp`* |
| `coldwind_farm.thompson_house` | `the-thompson-house.Bhh10PB3.webp` | `the-thompson-house.CSX08qWS.webp` | `the-thompson-house.DepW0qy-.webp` |
| `coldwind_farm.torment_creek` | `torment-creek.BYJw6xw3.webp` | `torment-creek.DsyQPjyv.webp` | `torment-creek.CXTaHHFj.webp` |
| `crotus_prenn_asylum.disturbed_ward` | `disturbed-ward.DtW-zlfg.webp` | `disturbed-ward.DJ2fOOpP.webp` | `disturbed-ward.DjLZqw8k.webp` |
| `crotus_prenn_asylum.father_campbells_chapel` | `father-campbells-chapel.Cr-ZS231.webp` | `father-campbells-chapel.C4YC9dxm.webp` | `father-campbells-chapel.BsJlKQi7.webp` |
| `dvarka_deepwood.nostromo_wreckage` | `nostromo-wreckage.B91fxKA2.webp` | `nostromo-wreckage.CYnbp44y.webp` | `nostromo-wreckage.B3CrLa4S.webp`* |
| `dvarka_deepwood.toba_landing` | `toba-landing.DgKa9OgI.webp` | `toba-landing.DdNiSqU3.webp` | `toba-landing.DZGmC9n3.webp` |
| `forsaken_boneyard.dead_sands` | `dead-sands.CoSjDQP1.webp` | `dead-sands.GyOMGOjd.webp` | `dead-sands.D1jFRGBg.webp` |
| `forsaken_boneyard.eyrie_of_crows` | `eyrie-of-crows.DzekryBj.webp` | `eyrie-of-crows.67PIUnhX.webp` | `eyrie-of-crows.dHp7GX97.webp` |
| `gideon_meat_plant.game` | `the-game.k8LszIcR.webp` | `the-game.Bh_X0qRU.webp`* | `the-game.D_SCy6ge.webp`* |
| `grave_of_glenvale.dead_dawg_saloon` | `dead-dawg-saloon.4q69leHs.webp` | `dead-dawg-saloon.CcRcy6oJ.webp` | `dead-dawg-saloon.u5pC1H24.webp`* |
| `hawkins_national_laboratory.underground_complex` | `the-underground-complex.ClTSokZM.webp` | `the-underground-complex.DdEJ5E4J.webp` | `the-underground-complex.CQ4uBR8k.webp` |
| `lerys_memorial_institute.treatment_theatre` | `treatment-theatre.DXCGJEUA.webp` | `treatment-theatre.BuC2TLs7.webp` | `treatment-theatre.DokWlkvk.webp` |
| `ormond.mount_ormond_resort` | `mount-ormond-resort.DKr8kuuY.webp` | `mount-ormond-resort.CQ-FuKcI.webp` | `mount-ormond-resort.DkwF3-sf.webp` |
| `ormond.ormond_lake_mine` | `ormond-lake-mine.8nXXz3wA.webp` | `ormond-lake-mine.Ba1vo9yH.webp` | `ormond-lake-mine.BvtfJzHf.webp` |
| `raccoon_city.raccoon_city_police_station_east_wing` | `rpd-east-wing.CI_1Bknc.webp` | `rpd-east-wing.D7YI5ASQ.webp` | `rpd-east-wing.DIo3tR9h.webp`* |
| `raccoon_city.raccoon_city_police_station_west_wing` | `rpd-west-wing.DFlniwnz.webp` | `rpd-west-wing.CuwfqXgp.webp` | `rpd-west-wing.BqZaMPXJ.webp` |
| `red_forest.mothers_dwelling` | `mothers-dwelling.tYgT-aOX.webp` | `mothers-dwelling.BsyXSX-b.webp` | `mothers-dwelling.C7AUShRn.webp`* |
| `red_forest.temple_of_purgation` | `temple-of-purgation.CwZv8Ll8.webp` | `temple-of-purgation.C61WBlzB.webp` | `temple-of-purgation.Dw4oQyff.webp` |
| `silent_hill.midwich_elementary_school` | `midwich-elementary-school.LS-jVZrz.webp` | `midwich-elementary-school.dvyux0gT.webp` | `midwich-elementary-school.C0P0UMnN.webp`* |
| `sleepless_district.tricksters_delusion` | `tricksters-delusion.C8nnUhvH.webp`* | `tricksters-delusion.C3Wmvn8N.webp` | `tricksters-delusion.Cib6LHzh.webp`* |
| `springwood.badham_preschool` | `badham-preschool-i.CZTCXDSx.webp` | `badham-preschool-i.Buf2WkhJ.webp` | `badham-preschool-i.BKIb0-n0.webp` |
| `decimated_borgo.forgotten_ruins` | `forgotten-ruins.BsDV4h7Z.webp` | `forgotten-ruins.DpanUfva.webp` | `forgotten-ruins.RRPcmcH6.webp`* |
| `decimated_borgo.shattered_square` | `the-shattered-square.D8t2eTH5.webp` | `the-shattered-square.DML2bUVu.webp` | `the-shattered-square.7Cocd2Wy.webp` |
| `macmillan_estate.coal_tower` | `coal-tower.B6Izm6ck.webp`* | `coal-tower.DRxuJFVh.webp`* | `coal-tower.CQs7kukC.webp`* |
| `macmillan_estate.groaning_storehouse` | `groaning-storehouse.fQTS9mJT.webp` | `groaning-storehouse.W4xM31rj.webp` | `groaning-storehouse.B24eE_na.webp` |
| `macmillan_estate.ironworks_of_misery` | `ironworks-of-misery.BXbW5LNb.webp` | `ironworks-of-misery.CUqJOkB6.webp` | `ironworks-of-misery.C6MfdZBN.webp` |
| `macmillan_estate.shelter_woods` | `shelter-woods.B0t9wT2a.webp` | `shelter-woods.CYLOjMVY.webp` | `shelter-woods.CiZAF9-E.webp`* |
| `macmillan_estate.suffocation_pit` | `suffocation-pit.B2TGGZtz.webp` | `suffocation-pit.CRSh0Zpg.webp` | `suffocation-pit.BqJhkz9A.webp` |
| `subdivisions.hartshorne_mall` | `hartshorne-mall.CfVBgDQ1.webp`* | - | - |
| `withered_isle.fallen_refuge` | `fallen-refuge.C3z_V0OH.webp` | `fallen-refuge.BH43f820.webp` | `fallen-refuge.DQVGHe41.webp`* |
| `withered_isle.freddy_fazbears_pizza` | `freddy-fazbears-pizza.DBWBpWBT.webp` | `freddy-fazbears-pizza.C8sJzVPx.webp` | `freddy-fazbears-pizza.P0KUYQE9.webp` |
| `withered_isle.garden_of_joy` | `garden-of-joy.CBPwdw6l.webp` | `garden-of-joy.BmCf-ru8.webp` | `garden-of-joy.ByAPUBzo.webp`* |
| `withered_isle.greenville_square` | `greenville-square.DU6lnFqJ.webp` | `greenville-square.Ds5A5h9E.webp` | `greenville-square.mhejHh-J.webp` |
| `yamaoka_estate.family_residence` | `family-residence.DzRQ4mmJ.webp` | `family-residence.Dslh8E_-.webp` | `family-residence.DMXNVsAo.webp` |
| `yamaoka_estate.sanctum_of_wrath` | `sanctum-of-wrath.B-nnDKMu.webp` | `sanctum-of-wrath.DkJVoWZ7.webp` | `sanctum-of-wrath.DFXcDoZE.webp` |

---

## 7. Not found

- Any orthographic or free-camera render of a whole map; any tile atlas of a whole realm.
- Any public coordinate set for generators, hooks, totems, pallets, windows, chests, exit gates or hatch.
- Tile dimensions per realm beyond the wiki's general "16 x 16, 16 x 32, 32 x 32 m".
- A lettered / numbered tile grid (A1 ...), or numbers on individual tiles, in any resource.
- A written rule for where 12 o'clock is.
- More BHVR `AltMapOutline` diagrams than the 21 files we have; an official diagram for any map after about 2020.
- A wiki outline for Trickster's Delusion, Hartshorne Mall, the Forgotten Ruins dungeon.
- Anything at all, other than wiki per-floor outlines and two isometric drawings, for the full Raccoon City Police
  Station.
- Dev-stream / art-book top-downs, YouTube fly-overs, Reddit / Imgur / DeviantArt albums (searched, nothing surfaced;
  the sites themselves were not browsed).
- Published callout packs on fogcompanion.com (0 listed); a reachable dbdmaps.com; the BHVR forums.

## 8. Side findings (outside the brief)

- **An independent mouse turn rate.** `isJeffu/dbd-clock-overlay`, `scripts/Compass.ps1` (GPL-3.0, LOADED) dead-reckons
  the facing direction from raw mouse counts and states: "measured 3344 mouse counts per full turn at survivor mouse
  sensitivity 50, and the slider scales linearly, so counts per turn = 3344 * 50 / sensitivity". That is
  **0.1077 deg/count at sensitivity 50**, against our learned 0.109 +- 7.4 %. It also lists what turns the camera
  without the mouse: "vaults, lockers, being carried and hooked", and pauses counting while the chat-wheel button is
  held. One author's measurement, UNVERIFIED by us; passed on for the sensitivity lane.
- Several new programs do part of what ours does (map from the loading screen by OCR, clock sheet in a corner,
  perk reading, sound captions with left / right). None estimates position. All describe the same fair-play line
  (pixels and sound only).
- `ameljavaid`'s README describes its panel as "numbered tiles and clock callouts" - the phrase the owner used.

## 9. Request log (politeness)

- deadbydaylight.wiki.gg: robots.txt, 10 article / category / module pages, 9 small images, 45 HEAD probes, spaced
  1.6 s. No `File:` / `Special:` page, no `api.php`.
- hens333.com: robots.txt, the index (twice: 308, then 200), one map page, one HEAD of an old URL, 21 images
  (0.4-116 kB), spaced 4-5 s.
- GitHub: about 12 unauthenticated search calls, 13 tree / repo calls, 22 raw files, 181 HEAD checks on the raw host.
- One request each: fogcompanion.com (+ robots), dbdvault.com (+ robots), overwolf.com, steamcommunity.com;
  dbd.tricky.lol (403), dbdmaps.com (no TLS), forums.bhvr.com (no DNS).
