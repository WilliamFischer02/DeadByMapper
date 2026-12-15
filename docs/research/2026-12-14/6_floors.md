# R6 - Multi-floor maps: inventory, schema, outlines, learning from play, floor detection (lane m11/floors)

Owner's request (2026-12-14, while playing): "maps like midwich elementary and others don't have a map, the program
should try to learn and build 2 floor maps, and should have a mechanism for detecting the floor the player is on".

Everything here was done without video and without heavy computing: the wiki's per-floor drawings in the owner's
overlays folder (looked at, measured by `tools/import_floors.py`; never committed), the wiki's `Module:Datatable`
(one page read on 2026-12-14 with a generic client: per-floor sizes), and the stored route evidence of the owner's
three stub-map trials (`knowledge/evidence/trial_tracks/`, numbers only, read-only).

"LOADED / MEASURED" = done by me today. "UNVERIFIED" = a reading of a picture or an inference.

## 1. Inventory of the nine maps that had no outline

Areas in 8 x 8 m tiles (sqT) from `Module:Datatable` (MEASURED: page read 2026-12-14). Licence column: wiki images
are contributor diagrams of BHVR's game (page text CC BY-NC-SA 3.0, per-file licence on the file page); Hens' and
KaiserAleex's sheets publish NO licence (personal reference only - our precedent: we derive numbers from them only
where the wiki agrees, and say so); BHVR's own diagrams are BHVR copyright (reference only).

| Map | Floors (wiki size) | Ways between floors that a source SHOWS | Sources in the overlays folder (licence) | What is missing | Result of this lane |
|---|---|---|---|---|---|
| **The Game** | lower 66, upper 76 | wiki legend: 5 staircases drawn on both floors (green); 1 more green symbol on the upper floor only (bottom-right block edge - not matched, not used); 2 red "holes / drops" on the upper floor + 1 red mark on the lower floor under the upper annex (one-way down); a dark-red circle on the upper floor (not the legend colour - not used); 2 exit gates (yellow) on the upper floor's two wings | wiki `outline_lower/_upper` (CC BY-NC-SA); BHVR `official_lower/_upper` (BHVR (c)); Hens plan (diamond, both floors in one picture; no licence); KaiserAleex zones lower/upper/combined with stairs, drops, gates (no licence; drawn mirrored left-right vs the wiki); EagerFace | in-game check | **partial**: both floors, footprint 93 x 73 m, 5 stairs, 3 drops, 2 gate hints |
| **Midwich Elementary School** | lower 64, "Upper Floors" 49.5 (plural) | wiki: 2 staircases drawn on both floors (NW, SE; black hatch, upper SE drawn green and labelled "2nd/3rd Floor" = continues to a level not drawn separately); no drop drawn; 2 exit gates (yellow) on the ground floor (N, S). Hens' plan shows a third stair (NE) that the wiki does not - unresolved, not used. KaiserAleex marks two "god pallets" | wiki `outline_lower/_upper` (CC BY-NC-SA); Hens plan (1300 x 1220 px, NOT square while the wiki is square - unresolved); KaiserAleex zones; EagerFace; `isJeffu/dbd-clock-overlay` room names (GPL-3.0, not used) | in-game check of the SCALE (see 4.2: the owner's trial dead-reckons to 77 m across before its first carry, the wiki-area scale gives 64 m); the third level | **partial**: two floors (upper with the courtyard and one dark cell as holes), footprint 64 x 64 m, 2 stairs, 2 gate hints |
| **The Underground Complex** | 138 "difficult to assess due to the numerous catwalks" | one wiki drawing for both levels: a small west "Upper Floor" region (green, catwalk offices) with stairs inside it and one red drop; no exit gate drawn (legend only) | wiki `outline` (one image); Hens plan (920 x 1460, portrait vs the wiki's landscape); KaiserAleex zones (one sheet); EagerFace | **a scale**: at the wiki's usual 20 px/tile the corridors alone measure 97 sqT and corridors + rooms 226 sqT - neither is 138, so the drawing's scale is not known | stub (refused honestly) |
| **Raccoon City Police Station** (2v8) | lower 0, upper 0 (sizes NOT published) | wiki plans: stairs (black hatch), basement stairs (purple), doorways RE2 / blocked / added, exit gates (yellow) | wiki `outline_lower/_upper` | **a scale**. Registration is free: full RPD and both wings are drawn on the SAME 650 x 550 canvas, floors included (Main Hall at the same pixels) | stub |
| **RPD East Wing** | 0 / 0 | as above; the closed part drawn red | wiki lower/upper; Hens plan; KaiserAleex zones lower/upper/combined; EagerFace | a scale | stub |
| **RPD West Wing** | 0 / 0 | as above | as East Wing | a scale | stub |
| **Forgotten Ruins** | surface 92, dungeon 40 | KaiserAleex: the dungeon entrance stairs ("SOTANO" on the surface, "ENTRADA" in the dungeon), gates A / B / C; wiki surface: a darker region that is probably the dungeon's footprint (UNVERIFIED) | wiki `outline_surface` (edge labels, 20 px/tile - a good scale); KaiserAleex zones upper (= the wiki surface turned 180 deg) and lower (the dungeon, own canvas); Hens plan | a registered dungeon outline (no wiki drawing); the footprint must contain the dungeon before the map can be `partial` | stub. Recipe: fit KaiserAleex's surface sheet to the wiki surface (as `register_overlays.py` does), scale the dungeon sheet by its 40 sqT, register it by the entrance stairs + the darker region; ~half a day |
| **Trickster's Delusion** | size 0 (not published) | none (Hens' plan shows a main building with an inner court; no stairs drawn) | Hens plan + classic (no licence); the MIT trace's grid is "rough" (17 x 15 tiles from Hens, not the wiki) | any scaled outline | stub. The owner's one trial is a STARVED recording (2026-11-10 22:48-23:29 window) |
| **Hartshorne Mall** | size 0 (not published) | Hens' classic sheet: stair symbols in the atrium corners, at the main building, at Gaming; two EXIT marks (12 and 6 o'clock); community PTB notes: drop-downs to the Gym and Fountain tiles (unverified) | Hens classic only | any scaled outline, a second floor drawing | stub |

The MIT callout trace (`final.json`) has grids for The Game, Underground Complex, RPD East / West, Trickster's and
Hartshorne, all sourced from Hens and called "rough" by its author: The Game 107 tiles (wiki 142), Underground 109
(wiki 138). Not used as a scale.

## 2. Schema (commit `be71566`, for the lead's sign-off)

Details in `docs/MAP_SPEC.md` ("Fields that matter most"). In short:
- `floors[]` are listed bottom to top and share ONE frame. Each floor may carry `bounds_polygon_m`, `holes_m`,
  `size_tiles_reported`, `source`, `verified` (all default empty / false).
- `connectors[]`: `kind` stairs | drop | hole, `lower` / `upper` ends (`floor`, `pos_m`, optional `polygon_m`),
  `direction` both | down (a drop / hole must be down), `sigma_m`, `source`, `verified`, `note`.
- On a multi-floor map the map-level `bounds_polygon_m` / `width_m` / `height_m` are the FOOTPRINT (union of the
  floors). The localizer, the map-layout learner, the occupancy grid and the pane read only those today: a 2-D
  outline that contains every place on any floor - a necessary condition, never a wrong exclusion.
- Every committed file loads to the same model; single-floor maps are bit-identical for every reader
  (`tests/test_map_floors.py` round-trips all of them).

## 3. Per-floor outlines (this lane's data commit)

`tools/import_floors.py` (local files only; a `SPECS` entry per map says which drawing is which floor, how the
scale and the registration are obtained, and the tolerance):
- outline = the wall centre line of the drawing's floor region; holes = background-coloured areas inside it;
- **scale** from the lowest floor's published area, then EVERY floor is checked against its own published area;
- **registration**: `same_canvas` (Midwich: both drawings have the outer wall at the same pixels, and both
  staircases are drawn at the same place on both floors) or `overlap` (The Game: the integer shift that maximises
  the two floors' overlap, (+10, +10) px, IoU 0.86 vs 0.80 for the next shift more than 8 px away; 4 of 6 upper
  stair symbols then lie within 2.5 m of a lower one - a flight's two ends are not drawn on one spot);
- connectors only where a staircase symbol is drawn on BOTH floors at the same place, or a red hole / drop mark
  (one-way down, landing taken straight below, sigma 3 m); unmatched symbols are reported, never used;
- exit-gate bars become `exit_gate_hints` with their floor (never candidates).

| Map | Scale | Floor areas measured vs published | Registration | Connectors | Gate hints |
|---|---|---|---|---|---|
| Midwich | 39.62 px / tile from the ground floor (64 sqT -> an 8 x 8 tile square, 64 m) | ground 64.0 / 64 (+0.0 %); upper 46.9 / 49.5 (-5.2 %, allowed 7 % because the wiki's "Upper Floors" includes a level the drawing does not show) | same canvas, outer wall identical, 2 staircases coincide | 2 stairs (NW, SE) | N, S on the ground floor |
| The Game | 19.59 px / tile from the lower floor (66 sqT); the wiki's nominal 20 px / tile is 2.0 % away | lower 66.0 / 66; upper 76.9 / 76 (+1.2 %) | overlap (+10, +10) px = the shared 16 m block grid | 5 stairs, 3 drops | E, W on the upper floor |

Previews (third-party pixels; scratch only): one PNG per floor with the drawing warped into the metric frame,
footprint, floor outline, holes, connectors and gates. Looked at: the floors line up on the block grid (The Game)
and the outer wall (Midwich). **Status `partial` now means for these two maps: the localizer and the map-layout
learner start using the 2-D footprint** (the learner's "kept until the map outline is known" trial on Midwich will
be aligned at the next digest). The lead may prefer to hold that until the localization lane has looked - the data
commit is separate from the schema commit for exactly that reason.

## 4. "Learn and build the map from play" - design and a measured feasibility check

### 4.1 What the stored evidence holds
Per trial the `trial_tracks` evidence keeps the input samples (20 Hz: keys, yaw counts, optional "picture is
translating" flag), the HUD statuses and the stops (generator, gate, hook, heal, interact?, marks). The route is
dead-reckoned (`localization/track.integrate`) in its own frame, with heading jumps across carries.

### 4.2 Measured on the three stub-map trials (MEASURED today, numbers only)

| Trial | Map | Length | Walked | Carries | Swept area (3 m wide path) | Tightest turned bbox, whole trial | Per carry segment: walked / tightest bbox |
|---|---|---|---|---|---|---|---|
| `2026-11-11_172957` | Midwich (footprint now 64 x 64 m) | 865 s | 1552 m | 2 (the second at 839 s) | 3570 m2 = 56 sqT | 112 x 111 m | 787 m / 77 x 76 m; 764 m / 87 x 88 m |
| `2026-11-12_222953` | Underground Complex | 810 s | 1402 m | 2 | 3490 m2 = 55 sqT | 136 x 136 m | 345 m / 63 x 63 m; 1057 m / 102 x 102 m |
| `2026-11-10_231840` | Trickster's Delusion (STARVED recording) | 595 s | 1081 m | 3 | 2805 m2 = 44 sqT | 118 x 118 m | 421 m / 62 x 63 m; 466 m / 102 x 104 m; 194 m / 45 x 44 m |

What this says:
- **One trial does not see the map.** The swept area is 44-56 sqT against 114-142 sqT of floor - and that number is
  inflated by drift (the same corridor walked twice lands in two places). Assuming independent coverage of ~40 %,
  five well-registered trials see ~90 % of a map.
- **Indoor dead reckoning over-extends.** Before its first carry, the Midwich route already spans 77 x 76 m in its
  tightest orientation - 20 % more than the 64 m footprint the wiki area implies (the second segment 87 m). Either
  dead reckoning overshoots indoors (running into walls, furniture and door frames still counts as motion unless
  the picture says "not translating"; stairs are slower horizontally; vaults), or the wiki-area scale is too small
  (Hens' plan of Midwich is not square and would be larger). **This is the first thing to check in game** - it
  decides whether Midwich's outline is right, and it is a direct measurement of the indoor speed bias.
- **Route shapes cannot be compared across trials yet**: each stub map has ONE trial. Inside a trial, repeated
  generator stops at < 1.5 m after 2-15 m walked are interrupted repairs of one generator - too short to measure
  drift. The outdoor bench (docs/LOCALIZATION.md) is the better drift reference: heading jumps of 10-25 deg per
  minute, and every carry breaks the frame.
- **Anchors per trial**: 6-7 generator stops (4-5 distinct generators after merging re-stops), 0-3 hooks, 0 gates,
  0 marks. Every carry splits the trial into segments that must be registered on their own.

### 4.3 Minimum anchors to register two trials (or two segments)
A rigid 2-D transform has 3 unknowns; two matched points determine it, but the MATCH is unknown (generators have no
identity), so `layout_learning.register_pair` requires three shared spots within 3 m (`COREG_MIN_INLIERS = 3`) - two
points always fit. With ~14 generator spots per map (an unverified assumption, `EXPECTED_GEN_SPOTS`) and 4-5
repaired per trial, two trials share ~1.5 repaired spots on average: **generators alone rarely register two
trials**, and never a segment after a carry. What does:
1. **Player marks at fixed places** (F9 / F10 already exist): mark the same three fixed places every trial (both
   stairwell feet, a named room door, the exit gate you open). Three marks per segment register it exactly; on
   multi-floor maps a mark at a staircase also labels a floor change.
2. **Exit gates** (always on the outer wall; two per trial, a fixed set per indoor map): when opened or powered
   (auras for 12 s, report 5) they are strong anchors.
3. **Hooks** come back 60 s after a sacrifice and stay - permanent within a trial, a fixed spawn set across trials.

### 4.4 Recommendation
- **Do not build outlines from play alone for maps without a source**: with today's drift and anchor counts the
  result would be a blur the size of the map. Use play to (a) CHECK and refine a sourced outline (Midwich,
  The Game - the batch alignment already does this on the footprint), and (b) learn the SCALE of a drawing that has
  none (RPD x3, Underground Complex): a timed straight run along a long corridor at 4.0 m/s gives a length in
  metres, which fixes the scale of the whole drawing.
- A walked-area builder belongs in the `map_layout` learner only after floor detection exists (section 5): an
  accumulator per floor of registered segments (occupancy counts on a 1 m grid), published as a "walked" layer -
  never as `bounds_polygon_m` - until three trials agree.
- **What the owner would provide** (one session can serve several maps):
  1. Midwich, custom game: at the start, run the north corridor from the NW stair foot to the NE corner without
     touching a wall, press F9 at both ends; same along the west side. (Scale check: 64 m or more?)
  2. Every trial on a multi-floor map: F9 at the foot of each staircase you take, F10 at the top; F9 at each exit
     gate you see. 5-8 trials per map.
  3. Underground Complex and RPD: the timed corridor run of item 1 along the longest straight corridor (the
     drawing's scale), then normal play with marks as in item 2.
  4. All of it at a healthy capture rate (30 fps; check `capture.wgc` in the session) - the Trickster's trial is
     starved and should not be used.

## 5. Floor detection - what can be settled without video

All signals are things the player perceives. The schema of section 2 already carries what the localizer needs to
USE them (floors in one frame, connectors with ends and direction); nothing consumes them yet.

| Signal | What it needs | Schema support today | Who |
|---|---|---|---|
| **Crossing a known connector** on the placed route: a floor change is only possible inside a connector's footprint; a drop only downward | a placed route (localizer hypothesis) + `connectors[]` | yes (`connectors`, `direction`) | localization |
| **Vertical optical flow on stairs**: the scene moves steadily up / down while the character walks forward (camera pitch is fixed by the mouse: subtract the pitch counts), lasting the flight's length (~3-6 s); **the fall after a drop**: a short downward flow burst + landing shake, no movement key needed | a vision study: measure the vertical component of the existing optical flow (`MotionObserved`) on the recorded Midwich (`2026-11-11_172957`) and Underground (`2026-11-12_222953`) sessions around the times the route passes the stair positions; report hit / false-alarm per stair use | consumer only | vision (study), then localization |
| **Per-floor appearance learned at runtime**: each floor's look (ceiling height / light, colour statistics of the top band) learned from frames where the floor is known (after a connector crossing or a mark), then used as evidence | a learner in the user's knowledge folder; never stored art | consumer only | vision / learning |
| **Generator / hook identity once spots carry a floor**: a learned spot has a `floor`; repairing a generator known to be upstairs says "upper" | `SpawnCandidate.floor` exists; learned spots need the floor set when learned | yes (field exists) | localization (`layout_learning`) |
| **The player's own mark**: a key meaning "I am upstairs / downstairs now" | a NEW key needs the owner's explicit OK (`tests/test_input_privacy.py` pins the key set). PROPOSAL ONLY: reuse F9 / F10 at stairs (no new key) - F9 at the foot, F10 at the top, interpreted by the localizer as "at a connector, now on the lower / upper floor" | yes (connector ends) | owner decides; input + localization |
| Sound (footsteps on stairs, reverb of a room) | process loopback only; an audio study on the same two sessions | consumer only | audio (optional) |

What the localizer would need (localization lane, proposal):
- a floor state per hypothesis (particle / grid layer): occupancy per floor from `floors[].bounds_polygon_m` minus
  `holes_m`, the footprint as today's fallback;
- transitions only inside a connector footprint (`sigma_m`), stairs both ways, drops and holes downward only;
- evidence terms: vertical-flow events near connectors, floor-tagged spots, marks at connectors;
- the display governor must say "floor unknown" rather than pick one, and a floor-tagged find must never be drawn
  on the other floor;
- a false-LOCKED bench row for every new evidence path (CLAUDE.md section 8).

## 6. What each lane / person is asked for
- **Lead**: sign off the schema commit (`be71566`); decide whether Midwich and The Game go `partial` now (data
  commit) or wait for the localization lane; THIRD_PARTY_NOTICES addition.
- **Localization**: floor state per hypothesis + connector-only transitions (proposal above); a bench row on the two
  new partial maps (the footprint is a superset constraint); learned spots record their floor.
- **Vision**: the vertical-flow study on the two recorded sessions (section 5, row 2).
- **UI**: a floor switch on the pane and the Maps page (floor outlines from `floors[]`, connectors as stair / drop
  icons, gate hints per floor); until then the pane draws the footprint.
- **Owner**: the Midwich corridor timing (4.4 item 1) - it settles the Midwich scale and measures the indoor speed
  bias; marks at stairs in later trials; say whether F9 / F10 at stairs may mean "floor change" or whether a new key
  is wanted.
