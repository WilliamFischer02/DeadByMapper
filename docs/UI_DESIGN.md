# UI design - glance philosophy (this document is law for `ui/`)

## The glance contract
The player is in a chase, a loop, or a 45-second repair. The pane gets **one look of under 1 second**,
from peripheral vision. Every pixel has to earn its place by answering one of three questions:

1. **Where am I?** The dot, the heading cone, and the halo, which shows certainty.
2. **Where next?** The ringed generator, the gens-left number, and the gates.
3. **How close is the killer?** A red band around *you*, and the three-segment heartbeat meter under
   the header (it works before there is any dot). You cannot see the killer; you can only see how
   far away they could be.

Anything else lives in the dashboard, which you read when you are not playing. Since 2026-12-14 it STAYS
OPEN during a trial by default (`settings.ui.dashboard_in_trial`; the owner wants the map picker and the
trial controls at hand, e.g. on a second monitor or behind the game) - it is never raised or focused by a
trial. With the setting off a detected trial hides
it; starting the app again (desktop shortcut) brings it back to the front for the rest of that trial -
there is only ever one live copy (`core/single_instance.py`, `bridge.dashboardForced`).

### Rules
- **Pre-attentive first.** Meaning is carried by shape, then colour, then motion. Text comes last and
  is never needed mid-chase.
- **One number, one line.** The pane shows a single number (gens left) and a single hint line. It
  never shows a second number, a paragraph, a dialog or a modal. ONE toast exists: the ~2 s answer to
  the player's own key (F9 / F10 / F8, "Your keys answer at once") - nothing else may use it.
- **Never steals focus.** As an overlay (the default) the pane is Tool + frameless + always-on-top +
  `WindowDoesNotAcceptFocus` (+ `WS_EX_NOACTIVATE`). It is click-through by default, and interaction
  is opt-in (a hold-modifier unlock in M7). In window mode it is a normal window, but it still
  appears WITHOUT activation (`_q_showWithoutActivating`): a pane that pops up as a trial loads must
  never pull focus away from the game.
- **Uncertainty is spatial.** The halo radius equals sigma, ghost rings show the alternative
  hypotheses, and a breathing pip means "still locating". The pane never shows a confidence
  percentage.
- **Nothing animates while nothing changes; a waiting state is a still mark** (perf review 2026-12-16: the Game-link
  pip kept the dashboard at 120 fps with the game closed, the status pip the pane at the screen's 165 Hz all trial).
  No infinite animation, no free-running timer: a pulse marks a CHANGE of state, at most 3 times, then the mark
  stands still. The one beat that follows the game (the heartbeat) is stepped at 10 Hz inside the bridge's own
  refresh, only while shown, so it lands in the frames the content already costs. The pane repaints at most as often
  as its content changes (30 Hz: the bridge's tick); no tween on the dot or the cone.
- **Calm by default; motion means "act now".** Only these animate:
  - the rank-1 generator ring breathes 3 times when a generator becomes rank 1;
  - a regressing gen pulses 3 times, then a still ring (1.1 s);
  - the terror band and the lit heartbeat-meter segments beat at the measured bpm, in 10 Hz steps (chase = solid);
  - powered exit-gate rings breathe 3 times when the gates are powered;
  - the gens-left number pops once (240 ms) when it drops;
  - the status pip pulses 3 times when the status word changes while loading or locating, then stands hollow;
  - a dashboard card pip (Game link waiting, Learn recording) pulses 3 times when its state changes;
  - a switch of the shown placement cross-fades ONCE (400 ms; see "Position display" below);
  - a key's toast appears at once, its glyph pops once per press (240 ms) and it fades out over its last
    400 ms (see "Your keys answer at once").
  Nothing else moves. After the trial nothing moves at all.
- **Honest states.** BREADCRUMB, NO FIX, ESTIMATE, LOCATING and LOCKED look different. A "locked-looking"
  dot that is wrong is the worst possible bug (the false-lock rate is benchmarked).
- **ESTIMATE (owner's request, 2026-11-10).** From the first generator (or gate) the player works on, the
  pane always shows the best placement it has - the dot and the recent route drawn through it. What was
  FOUND is pinned where the player was when they found it (`DiscoveredView.mx/my/pin`): it does not
  follow later changes of the estimate (29 in one real trial) and never leaves the map outline. A find
  pinned under an estimate is drawn DIMMED and is never snapped onto a map spot; it turns solid when the
  player is back at it under a lock or when the first lock arrives (then it moves once). It is never dressed as LOCKED: the
  status reads ESTIMATE, the halo is wide while the estimate is weak, alternatives stay visible as ghost
  rings, and the hint says "Rough estimate - it corrects itself as you play". The dot does not hop: the
  shown placement is kept until another is clearly (1.5x) more likely. Before the first generator on an
  outline-only map the pane says NO FIX YET and draws no dot.
- **Position display (round 4).** The localizer says what the pane may draw (`PoseEstimate.display`,
  `bridge.player.display`): **dot** - the dot as above; **area** - soft regions only (`bridge.regions`, a
  disc per region that fades to a dashed rim, radius = the region's metres clamped to 12 px .. 45 % of the
  map view, presence by its mass against the heaviest), NO dot, NO heading cone, no trail, no killer band,
  status ESTIMATE; **none** - nothing of the player, status NO FIX YET; **""** (not governed: old records)
  - exactly the behaviour above, decided by the status. "area" and "none" never read LOCKED, whatever the
  status says (the pip stays hollow and breathes). When little or nothing is drawn, the hint line is the
  localizer's own reason (`player.reason`: "Two places look alike", "Waiting for a generator").
  A new `player.switchSeq` (or a change of display) is a SWITCH of the placement: the dot jumps (the
  40 ms glide is off for that one step - a glide across the map would draw a streak nobody walked), the
  old placement fades out where it was while the new one fades in (400 ms), and a governed trail is cut
  wherever two samples are more than 12 m apart - never a line across the map.
- **Player-facing words, never ids.** Write "breaks the tightest 3-gen", not "g07 rank 1".

## Marker language (shape AND colour, so it works for colour-blind players)
| Thing | Shape | Colour token | States |
|---|---|---|---|
| You | solid 12 px dot, 2 px dark outline, 60-degree heading cone | `player` | halo = sigma; cone only when heading is known |
| Generator | 12 px diamond | `gen` orange | candidate = outline only; spawned = filled; completed = `genDone` green + tick; regressing = `genRegress` vermilion + pulse; rank-1 = breathing ring |
| Exit gate | 15x4 px bar on the map edge, along the wall | `gate` sky blue | candidate = faint; known = solid + outline |
| Hatch | ring | `hatch` purple | M8 |
| Killer distance | annulus around you, from inner to outer radius of the heartbeat tier | `danger` red | chase = solid band; otherwise dashed/translucent; beats at bpm |
| Killer distance, no dot needed | 3 segments under the header; lit count = tier (1 = outer third .. 3 = inner third), unlit = `meterTrack` | `danger` red | hidden while silent; beats at bpm; chase = all 3 solid |
| Gens left | diamond + number in the header | `gen` / `text` | solid diamond = read from your HUD; hollow diamond + dim number = counted from trial sounds, not confirmed yet; gates powered = gate glyph + "GATES" in `gate` blue |
| Survivors | 4 pips after the status word | `textDim` | only once someone is lost; hollow = lost |
| Recording (learn mode) | 6 px dot after the map name | `rec` | only while picture + sound are recorded |
| Alternative positions | thin rings, tap to confirm | `player` at 35 % | only while SEARCHING/CONVERGING |
| Noted, not on the map | footer, right of the hint: one 9 px diamond per generator, one gate bar per gate, one pallet board per pallet you dropped, then "noted" | `gen` / `gate` / `pallet`, word `textDim` | only while a find of this trial is not drawn; counted by repetition (never a second number), max 7 each then "+"; pallets come last, at most 3 and only within 9 glyphs in all (the rest folds into the "+") |
| Places legend | footer, right of the hint: the drawn place kinds' glyphs + "pallet down" / "vault" / "basement", 10 px | `textMute` | only while such a marker is drawn AND the hint keeps >= 170 px (it gives way first); inside the map on the Routes page, beside "reference, may differ" |
| Key toast (F9 / F10 / F8) | pill over the bottom of the map, centred, above the scale-bar row: 13 px glyph + "Generator noted" 15 px DemiBold | `text` on `toastBack`, `hairlineStrong` rim | `bridge.markFlashMs` (2 s), restarts on every press; at the TOP of the map when the drawn dot is under its spot |
| Key confirmation, footer | for the same 2 s: glyph + "Generator noted" (DemiBold `text`) + where it is shown (`textDim`) | `gen` / `gate` / `player` | replaces the whole footer line (hint, tally, legend) for that moment |
| Key strip | the pane's lowest row, under the hint: `\| glyph F6 \| glyph F7 \| ...` - the app's own keys from the live keymap in key order (stairs F6, minimap frame F7, flag F8, diamond F9, gate bar F10; no pallet key), the glyph the pill and the map use, key name ~0.85x the hint (min 10 px), 1 px `hairline` separators, no fill | `textMute`, glyphs at 55 %; the pressed key's cell `textDim` + full glyph for the pill's 2 s | every pane state (nothing while F7 hides the pane); takes its 12 px from the map only; too narrow: the spacing tightens, then the strip goes |
| Generator you worked on | 12 px diamond inside a 20 px white diamond keyline ("yours") | `gen` / `genDone`, keyline `player` | seen = hollow; worked on = solid; completed = green + tick |
| Exit gate you found | the gate bar on a dark 24x14 badge with a gate-blue border; upright on an east/west wall | `gate` | seen or touched = badge; gates powered = 30x18 badge + breathing gate ring |
| Chest / totem / hook you found | 8 px outline: square / triangle / T, dark keyline | `minor` | quiet: never animated, never ringed |
| Pallet you dropped | 10 x 6 px board lying flat, three planks, dark keyline (`PlaceGlyph`) | `pallet` | "this one is down"; drawn UNDER generators and gates; never animated; dimmed when pinned under an estimate |
| Vault spot | 8 px open arc over a short post (the hop), dark keyline | `minor` | a window OR a fallen pallet - never drawn or called a pallet; quietest marker (15+ a trial) |
| Basement | flat disc, radius 15 m (clamped 10 px .. 35 % of the view, never past the edge), dotted hairline rim; stairs-down glyph + "Basement" (10 px) on its top edge | `basementFill` / `basementEdge`, word `textDim` on `mapLabelBackQuiet` | ALWAYS approximate (an area, never a point); the word gives way at size S |
| Trail | 1.5 px polyline, last ~40 s | `trail` | drawn only when CONVERGING/LOCKED |
| Structures | filled polygons | `structFill`/`structStroke` | solid = blocks movement |
| Grid | one square per 8 m border-wall segment | `grid` | the game's own distance unit |
| Somewhere in here (AREA display) | soft disc fading to a dashed hairline rim, no dot, no cone | `regionFill` / `regionEdge` (`player` hue) | presence 35-100 % by mass; never on top of a dot |
| Tile lattice | every second grid line (16 m), from the tile grid's origin | `lattice` | only under TILES |
| Reference square / structure | dashed hairline outline, never filled; tiny letter M / S | `refStroke`, letter `textMute` | one published arrangement - only under TILES on the live pane |
| Clock number 1-12 | 11 px DemiBold on a round dark badge, just inside the outline | `textDim` on `mapLabelBack` | MAP = Clock |
| Zone number 1-9 (keypad) | 13 px DemiBold on a round badge + faint dividers clipped to the outline | `textDim`, `zoneLine` | MAP = Zones |
| Callout word (MID, TOP MID) | 10 px on a quiet backing | `textMute` on `mapLabelBackQuiet` | MAP = Clock or Zones, while it fits |

**Things you found** (`bridge.discovered`, from `MatchSnapshot.discovered`) are logged in the trial's
route frame the moment they happen - working on a generator, touching or seeing an exit gate - and
drawn through the CURRENT pose hypothesis exactly like the trail, so they move with the route when
the lock changes. Without a placement (a mapped trial with no fix yet) they are not drawn at all: a
guessed spot would read as knowledge. A find within 5 m of one of the map's generator spots (8 m
for a gate) is drawn ON that spot - one marker, not two side by side - and a gate takes that
spot's wall orientation. On a map without a layout they sit in the breadcrumb view, relative to
the dot. The remembered exit gate is the player's stated pain point ("I forget where
the gates are"), so it is the one found object that gets emphasis: a badge, not a bare bar, and the
moment the gates are powered it grows and gets the powered-gate ring, and the hint line says
"Exit gates powered — head to the gate you found".

**Your keys answer at once** (2026-12-14: on an outline-only map under an AREA display the owner pressed
F9 six times and F10 five times and nothing on the pane changed). Every F9 / F10 in a trial is a find
where the player stands - like a generator worked on, merged with one within 6 m (five F10 presses are one
gate; a mark at the generator being repaired is that generator) - and F8 is a note. Each press is answered
where the eye already is: a toast over the bottom of the map ("Generator noted" / "Exit gate noted" /
"Moment noted", 15 px DemiBold on `toastBack`) for `bridge.MARK_FLASH_S` (2 s), restarted by every press
(five presses read as "it heard me"), moved to the top of the map when the drawn dot is under it, centred
on the view - never at a place. An 11 px line under the map is not seen while running from a killer. The
footer says the same for those 2 s and adds where:
"— on the map" (a dot: the find is pinned and drawn as above), "— on your route" (breadcrumb view),
"— shown once you're located" (no dot earned: the find is NOT drawn - an area is not a place, review 8),
"— counted, no position for it" (pressed before the route had any position). After it, while finds are not
drawn, the footer keeps a tally right of the hint ("◆◆◆ ▬ noted", `bridge.noted`); it never says where.
Nothing outlives the trial: finds reset at the next trial start (and with the map, `MapCleared`).

**What you did at places** (m12, the owner: "mark where I dropped a pallet or slid over a dropped pallet, so I know
which pallets along my route are already down"; the basement once it is found). `PlaceObserved` becomes a find of
kind `pallet` (dropped; a vault right at it later is a visit), `vault` (a window or a fallen pallet - unknown, so
never a pallet) or `basement` (its stairs are up to ~15 m off: an area). They follow every rule of the finds above
without exception - nothing drawn under an "area" / "none" display, dimmed when pinned under an estimate, drawn in
route coordinates in the breadcrumb view, never snapped onto a map spot - and the basement is ALWAYS approximate
and an area. They lie UNDER the generators and gates (quieter; a trial can hold 15+ vaults). While a dropped pallet
is not drawn the footer tally counts it after the generators and gates. Glyphs: `ui/qml/components/PlaceGlyph.qml`.

The palette is Okabe-Ito based. Keep the map layer desaturated (`mapFill`, `structFill`) so the
semantic markers pop. Tokens live in `ui/theme.py` only, and QML never hard-codes a colour.

## Map detail (round 4: "more detailed, with the numbered zones / tiles")
Everything is drawn from NUMBERS in the map data (`MapData.callouts`, `MapData.tile_grid`, `Structure.label`)
- never anybody's picture. Two settings, live on the dashboard's Minimap card and saved
(`settings.ui.map_callouts`, `map_tiles`); they apply to the pane AND the dashboard maps (Routes, Maps):
- **MAP Clock | Zones | Off.** Clock: 1-12 at their data positions just inside the outline (12 = top
  middle of the community's sheet; `callouts.verified` false = the sheet's frame against a trial is not
  checked in game). Zones: the 3 x 3 keypad numbers (7 8 9 / 4 5 6 / 1 2 3) with faint dividers placed
  halfway between the zone labels' columns / rows (the thirds of the map box where a column has no
  label) and clipped to the outline. Words (MID, TOP MID, BOT MID) with either.
- **TILES On | Off.** The 16 m tile lattice a step brighter than the 8 m grid, the tile grid's reference
  squares (M main building, S shack, m maze tile, L landmark) as the dashed outline of each connected
  group of cells (one square around a 2 x 2 block, never four), and the `fixed: false` structures
  (the layout diagrams' buildings) in the same reference styling, plus their letters. REFERENCE = one
  published arrangement, not a claim about this trial: dashed, dim, never filled, and a legend
  "reference, may differ" (review 8: the layout is one published arrangement) with the same dashed square - in the pane's footer, right of the hint (the 360 px
  map has no free corner: every corner holds a clock number), inside the map on the dashboard. With
  TILES off the live pane is exactly as before round 4 (no reference material at all).

Sizes and decluttering (pane at 100 %, x `k` in window mode; 200 % DPI doubles device pixels, which the
QA renders show stays crisp):
- Text on the map sits on a dark backing (`mapLabelBack`, 70 % like the scale bar; quiet labels 55 %)
  so it reads over any game scene behind the glass; numbers get a round badge at least as wide as it is
  tall. Clock 11 px (the pane's minimum text size: 10 px digits ran together offscreen - "10" read as
  "IO"), zones 13 px (nine area names, read from further away), words and letters 10 px (quiet).
- Labels are UNDER every marker; a label within 12 px of a generator / gate, or 18 px of the drawn
  player, drops to 20 % - the marker carries the meaning, the player is never covered.
- A word is drawn only while a 16 m tile is >= 40 px (it must fit inside about one tile); letters on
  reference squares while a tile is >= 24 px; a structure's letter only when the structure is >= 16 px
  on its short side. Below 28 px a tile, only 12 / 3 / 6 / 9 of the clock remain (a huge map in a
  small view). On the default pane all twelve numbers fit on every real map size (s >= ~2.3 px/m).
- Hairlines (dividers, reference outlines) are 1 device-pixel strokes on pixel centres (`crisp()`).

## Trial timeline on the pane
| State | Pane |
|---|---|
| LOADING | the pane appears; header = map name as soon as it is identified ("LOADING INTO TRIAL" before), pip breathes, word LOADING; map at 60 %, no dot, no counter |
| IN_MATCH, no fix | the map without a dot (a centred dot on a real map would look like a position); the heartbeat meter answers "how close"; the breadcrumb view only when the map has no layout |
| IN_MATCH, locked | dot, cone, halo, trail, ringed next gen |
| Gates powered | counter becomes the gate glyph + GATES, the pane border turns `gateEdge`, gate rings breathe, the gen ring stops, a gate you found grows its badge + ring, hint "Exit gates powered — head to the gate you found" (or "— get to a gate"; a chase still wins the hint line) |
| Escaped / died (own) | status word ESCAPED / DIED, hint "You escaped/died — this was your route"; meter and band hidden |
| POST_MATCH | the whole trial's route (bolder `route` stroke), no motion; the dashboard comes back with a "Last trial" card |
| Not in a trial, shown by hand (`pane_mode: on`) | header map name / "MAP UNKNOWN", word NOT IN A TRIAL, no counter, an empty map; hint "Shown by hand — the trial appears here by itself" |

Hint priority (one line): loading > own outcome / post-match > chase > gates powered > map unknown >
stub map > heartbeat tier >= 2 without a lock > the localizer's reason (display area / none) > locating
guidance > next gen.

## Pane layout (380 x 452 logical px, top-right by default, draggable)
```
┌──────────────────────────────────────┐
│ COAL TOWER •                  ◆ 5    │  header: map name (caps, 12 px DemiBold), rec dot, gens left
│ ● LOCKED ▂▄▆ 3 checkpoints · 1 min ago ●●●○ │  status pip + word, quality meter + basis, survivor pips
│ ▬▬▬▬▬▬▬▬▬▬ ▬▬▬▬▬▬▬▬▬▬ ──────────     │  heartbeat meter (here tier 2 of 3), hidden while silent
│┌────────────────────────────────────┐│
││            map canvas              ││  north-up, metres, fit to bbox, 8 m grid
││   ◆        ◇          ▬            ││
││        ◎◆ (next)    ·             ││
││    ◆          ◉→  ((killer band))  ││
│└────────────────────────────────────┘│
│ Next gen ringed — breaks the tightest 3-gen │  ONE line of guidance (hint()); "⬚ reference, may differ" right of it under TILES
└──────────────────────────────────────┘
```
- **See-through glass, no blur.** The frame (header, footer, 8 px side rails) is `paneBase` at
  `settings.ui.pane_opacity` (default 80 %; 40-100 % on the dashboard slider, applied live and saved).
  The map viewport is lighter still (`paneOpacity x paneViewportK`, 48 % by default) so the game
  shows through; the playable area adds `mapFillGlass`, structures `structFillGlass`. Markers and
  text are never translucent. Blur and acrylic make text fuzzy, and crisp is a rule.
- Contrast over bright scenes comes from dark keylines, not from opacity: candidate diamonds have an
  `onLight` keyline, gate bars an `onLight` outline, and the scale bar sits on a small dark backing.
  Checked by compositing the pane over real game frames (`qa_scenes --frames`): dark swamp, red-sky
  lobby, lightning, and a synthetic light-grey worst case.
- **Reference underlay** (optional): the player's own overhead image from the overlays folder, placed
  by the map's `overlay.px_to_m` affine, clipped to the map bbox, at `overlay.opacity x paneOpacity`,
  under the grid and structures. A missing file means no underlay, silently. Only a file NAME is read
  from map data. Never bundled.
- Corner radius 14 px; 1 px hairline border.
- **Size** (`settings.ui.pane_size`, the Minimap card's SIZE switch S | M | L | XL | XXL, applied live,
  saved by the app): five quarter steps, 0.75x - 1.75x of 380 x 452 (284 x 340 ... 664 x 792; 360 = M =
  the default). Quarter steps, not a free slider: the chrome scales through `pane.u()` (boxes off 1x
  land on even logical px, so whole device px at 150 / 200 %) and text is re-laid out at the new size,
  never a bitmap zoom. The size is the controller's (`ui/pane_window.py`): a change keeps the corner
  the pane is anchored to (the screen corner nearest its centre: top-right for the default spot),
  pushes it fully onto its screen, and a step that does not fit the screen is lowered to the largest
  that does. A spot the player chose follows its corner; the default spot stays "not placed". The
  window form is resized by hand and ignores the switch.
- **Smallest step drops what would not stay legible** (text never below 10 px): the map's callout
  numbers / words, tile letters and structure labels, and the footer's "reference, may differ" legend
  and "noted" tally. The scale bar (the only text on the map) stays at 10 px; markers keep their
  shapes; the footer hint line elides.

### Zoom on lock (`MapCanvas`, the Minimap card's ZOOM switch On lock | Off)
Only when the display governor grants a dot AND the status is LOCKED (`disp` "" or "dot"), on a map with
an outline and one floor, during a trial: the pane zooms in 1.6x (`zoomK`) so the area around the player
reads larger.
- **Hysteresis, never pumping**: in after the lock has held 2 s, out after it has been gone 1.5 s; a short
  wobble (LOCKED -> CONVERGING -> LOCKED within 1.5 s) changes nothing. Out AT ONCE when the dot itself
  goes (area, none, breadcrumb, the trial ends, the switch is turned off).
- **Eased**: 600 ms in / out (InOutCubic). The view is recomputed, never a bitmap zoom: strokes stay 1 px,
  text is laid out at its size.
- **Centred, no dead space**: a dead-zone camera centres on the player when the zoom starts and
  re-centres an axis (350 ms) only when the player has left the middle 40 % of the view on it; the centre
  is clamped so the view never shows space beyond the map's border (on an axis where the zoomed map is
  smaller than the view it stays centred). Between re-centrings nothing is re-tessellated.
- Never for an area, an estimate, a breadcrumb or a two-floor map (`map.multiFloor`), whatever the status,
  and not once the exit gates are powered: the gates are at the map's edges and the hint sends the player
  to one (the first render had the remembered gate off the zoomed view).
- Zoomed, when the ringed NEXT generator is outside the view, a tab stands in for it at the edge, where the
  line from the dot to it leaves the view: the generator's own diamond (upright, its state) in a dark disc
  ringed like the marker (breathing with it) and a pointer on the disc towards it. The camera never moves
  for it; in view, unzoomed, gates powered or no next generator: no tab (`nextGenHint`, scene `locked_hint`).
- Zoomed, a marker whose box would cross the canvas edge is not drawn (a vector glyph is not clipped by
  every backend). The software scene graph (offscreen QA) still draws long structure / outline strokes past
  the canvas edge while zoomed; the GPU backend the app runs on clips them.
- The setting: `ui.lock_zoom` (default on, saved; Minimap card ZOOM "On lock" | "Off"). QA: scene `locked_zoom` (`qa_scenes`), the demo zooms once its
  lock has held.

### Data quality, at all times (`bridge.quality`, `ui/quality.py`)
Not only when uncertain: during a trial the pane and the Live page always say how good the position
and its data are.
- **Level** = three bars of rising height (`QualityMeter`), filled up to 0 none / 1 low / 2 medium /
  3 high; empty bars stay as dim filled bars. Count + shape carry it, the colour repeats it (muted,
  amber, blue, the player's colour). The level follows what the pane may DRAW: only a LOCKED dot is high;
  "area" is low and "none" is none whatever the localizer believes; an estimate / re-locating is low,
  narrowing down medium; route-only (stub map) and no map are none.
- **Basis**: checkpoints this trial (generators and exit gates worked on or seen, with a place on the
  route), the last one's age in coarse words ("just now", "2 min ago"), the map's training stage
  ("map learning"), "turn rate rough" when it is. No percentages, no metres.
- **What helps now**: "work on a generator: each one is a checkpoint", "another generator or an exit gate",
  "keep moving: the route re-locates it", "nothing in game: two floors show an area at most", "map data
  for this map" - never an unusual action, never a hotkey.
- Pane: row 2 of the header after the status word - the meter, then the basis (10 px, elided first; the
  map stage is dropped at size S; the meter never). The survivor pips moved to the right end of that row,
  next to the generator counter. "What helps" goes into the ONE guidance line only where the hint was
  already about the estimate ("Rough estimate — helps: another generator or an exit gate"): no second
  guidance line.
- Live page (Generator plan card, in a trial): POSITION caption + meter + "estimate · low confidence",
  "Based on ...", "Helps now: ...".
- Published change-only (the age word changes once a minute at most).

### When and as what (`settings.ui.pane_mode`, `settings.ui.pane_window`)
- **Auto** (default): shown from the loading screen to the scoreboard. **On**: always (to position it,
  or a second monitor). **Off**: never. Set on the dashboard's Minimap card (Auto | On | Off) or
  with the rail's bottom button (cycles Auto -> On -> Off; its caption is the state, its icon is
  crossed out while the pane is hidden). No hotkey: a new observed key needs the player's OK
  (docs/FAIR_PLAY.md, input privacy).
- **Overlay** (default): everything above. Click-through applies while a trial is loading, running
  or on the scoreboard; outside a trial (an "On" pane in the menus) the overlay takes the mouse so
  it can be dragged into place by its header - still never activated. **Window**: a normal top-level window with a title bar -
  not on top, not click-through (taps simply work), resizable 320x380 .. 1520x1808, in the taskbar,
  solid (no game behind it), square corners. Its chrome scales by `k` = min(w/380, h/452) in
  quarter steps (1 .. 3): text is re-laid out at the new pixel size and shapes are vector, never a
  bitmap zoom; the map fills the rest. Closing the window hides it until the next trial (an "On"
  pane goes back to Auto). Each form remembers its own spot (`pane_x/y`, `window_x/y/w/h`); a spot
  whose title-bar corner is on no screen any more falls back to the default on the primary.
- Switching is live: `ui/pane_window.py` hides the window, sets the flags and size limits, restores
  that form's geometry and shows it again (Tool <-> Window decides the taskbar button and only
  changes while hidden); the Win32 guard (`ui/overlay_window.py`) then re-asserts the extended
  styles after every show - adding NOACTIVATE/TOOLWINDOW/TRANSPARENT/TOPMOST for the overlay,
  removing them for the window.
- Header and footer text sizes are 12 px and 11 px minimum. This assumes 100 % scale, and Windows
  scaling applies on top.

## Dashboard (outside trials)
### The icon rail
Five pages and one switch, top to bottom: **Live**, **Routes**, **Learning**, **Calibrate**, **Maps**,
and at the bottom the **Minimap** Auto/On/Off button. Each is a 24 px vector icon (1.75 px strokes,
one family) in a 64 x 60 hit target (>= 44 px), drawn from the app's own marker language so it is
recognised rather than learned: Live = the pane's dot + heading chevron in a ring, Routes = a route
from a start ring to a generator diamond, Learning = three rising level bars, Calibrate = a mouse,
Maps = a folded map, Minimap = the pane window (crossed out when hidden).
- Selected = filled tile + full-ink icon + caption in DemiBold + a 3 px accent bar on the rail edge
  (position and shape, not only a fill colour). Hover = `surface`, focus = 2 px `focusRing`.
- **Captions stay**, 11 px `textMute` under the icon. Decision: the icon is what the eye finds (it is
  the larger, higher-contrast mark), the caption is what confirms it. Two of the five glyphs
  (Routes, Learning) have no universal meaning, and an unlabelled rail turns every first visit into
  hover-to-learn; a caption costs no glance time because nobody reads it once the icon is known,
  and the pane - not the dashboard - is where the one-second budget applies. The Minimap button's
  caption is its STATE (AUTO / ON / OFF), the one thing a caption there must say.
- **Badges** on the icon's top-right corner, ringed in the tile colour: a red dot on Learning while
  learn mode records, a blue pill with the count on Routes while trials wait to be placed, an amber
  dot on Calibrate while the turn rate is still rough. A badge is a hint, never the only carrier:
  every tooltip and accessible name says the same in words.
- **The version** stands at the foot of the rail on every page, under the Minimap button (m22, the owner runs two PCs
  and must read which build each has at a glance): "v4.5.3" in 10 px `textMute`, and in an exe the commit it was built
  from on a second line ("1a2b3c4", "+" when the build had uncommitted changes; `buildinfo.commit()` ->
  `AppSnapshot.build` -> `bridge.link.build`). From source: the version only. One place, one spelling - the Live
  subtitle no longer repeats it. Its accessible name says it in words ("DeadByMapper 4.5.3 · build 1a2b3c4").
- Tooltip to the right of the rail after 450 ms of hover, or at once on keyboard focus.
  Keyboard: Tab enters the rail, Up / Down move, Enter / Space opens the page (or cycles the
  Minimap button).

### Live
1. **Game link** hero: map picker and Start/Stop trial on the eyebrow line; sensor chips for Process,
   Window, Log, Input, Capture and Audio, each ok/degraded/down/off/disabled with a one-line detail.
   `disabled` is calm (hollow ring, muted text), never a fault; the Log chip is dropped entirely while
   it is disabled (the game encrypts its log).
2. A row of three cards:
   - **Learning**: Normal | Learn switch (calls `App.set_learn`), the recording line, the digest line,
     trials / sessions / storage, one row per learned topic (a level word + bar and a trend chevron,
     never a percentage), the last digest's lines. Empty state: "Nothing learned yet / Play a trial
     in learn mode — nothing to do in game."
   - **Generator plan** during a trial, **Last trial** after it (outcome, gens left, lost, length).
   - **Minimap pane**: SHOW Auto | On | Off, AS Overlay | Window, MAP Clock | Zones | Off, TILES On | Off,
     OPACITY slider on one row ("Solid" in window mode), then the minimap key + the fallback keys (worded
     as fallbacks), then one line on what the form does - the notes take only the lines that fit (the
     form note gives way first on a short dashboard: 960 x 680 keeps every switch and the F7 line).
3. Footer: the fair-play statement.

Nothing on the dashboard tells the player to press Start trial, pick a map or use a hotkey as the
normal path: trials, the map and the HUD are detected from the screen. Start trial is an outlined
button captioned FALLBACK (primary only in the demo, where it is the restart), the map field reads
"Detected at the intro" until a map is known, and the mark keys are "Fallback keys if detection misses one" (the minimap key, F7, is named separately).

#### Live scan (M17, `ui.scan_view` "on" | "off", default "on"; `ScanCard.qml`, `ui/scan/`, `perception/scan_ground.py`)
A card right under the hero: the player's OWN trial picture laid onto a flat floor around a small figure of them (the
`PlayerMarker` with its cone, heading up), seen from 7 m behind and 5.5 m above - a car's surround view. The floor ahead
comes from the current frame out to 9 m (from the camera); what stands above that line is drawn on an upright screen
there, from the current frame only. The ground behind the player is the floor TONE memory (fair-play review B1):
route frame, 0.5 m cells, desaturated, the median of >= 3 views over >= 3 s from camera positions >= 1 m and >= 12 deg
apart as seen from the cell, pulled to within 4 levels of its 4.5 m neighbourhood, dropped when unseen for 45 s - the
lie of the ground, never anything on it (tests: still / circling / lying figure, red stain, straight approach). Masked before anything else: the own character box, HUD, the name column (the stored video's
own black boxes count as unknown, never as black floor). Words: eyebrow LIVE SCAN, switch Off | On, the caption "What your
camera sees, laid on a flat floor. A picture, not a measured map." Outside a trial the card is one line ("Shows in a
trial"), off it says how to turn it on; while downed / carried / hooked it waits ("Shows while the camera is yours").
In a trial with the switch on the scan IS the page: the game link shrinks to its title line (problem chips still show),
the drawing takes the rest of the height (>= 420 px at 1024 x 697, `tests/test_ui_scan_size.py`), switch and caption
over its top edge (`ScanView.qml`). Gating: a survivor trial that BEGAN ON SCREEN (after loading), the latest screen is
the trial itself, own trial, healthy or injured, the view on screen, switch on; otherwise no work. 8 views per second
at up to 640 x 400 device px, MEASURED 6-12 ms per view (under 10 % of one core).
Memory only; dropped on trial end, map change, new route segment, switch off.

### Routes (optional, only ever outside a trial): watch back and place

  - **Reject / Use again** (card header, beside the state tag): the recording is no good. No question first: one click takes it
    back. A rejected trial stays in the list (tag "Rejected", a short bar; dimmed name), can be watched, cannot be edited, and
    is never the one the page opens on. The line under the controls says what rejecting did.
  - **No picture is said, never bridged**: where the picture is hidden (Esc menu, results screen) or missing, the box says so and
    until when (`playback.hidden_spans`). The last frame left standing looked like a frozen recording (2026-12-17).
The owner's words: "watch back the trial so I can confirm the placement" and "see the minimap with
an indicator of the player's position along the route based on the timecode of the video".

- **Layout: the map is the work** (designed first for the owner's side screen, a 1024 x 697 dashboard on a
  1024 x 768 monitor; lead, 2026-12-16). While a route is edited the MAP takes the wide column, square, the whole
  height of the work card; the left column holds, top to bottom: the guesses and the page's own actions (Help me
  place it, ?, "Large picture"; a Flow, wraps), a small PICTURE with its transport and timeline (a small picture is
  enough to recognise a place), the moments / keyframes list while nothing is selected and there is room, the
  selection's controls (`RouteInspector`) or the question (`RouteGuide`), one line of words, then Undo / Redo /
  Reset / Save (a right-to-left Flow: Save keeps the corner). Nothing covers the map.
  - Measured map drawing area (shorter side, keyframe selected): 1024 x 697: 488 (before: 136); 1080 x 720: 544
    (170); 1400 x 900: 738 (388); 2560 x 1600: 1346 (1122). Pinned by
    `test_the_map_is_the_big_thing_while_a_route_is_edited_down_to_the_owners_side_screen` (>= 440 / 440 / 600).
  - **Large picture**: a click on the picture or the button swaps the columns (picture ~60 %, map ~40 %), "Large
    map" swaps back; remembered while the app runs (`RoutesPage.bigPicture`). **Guided mode** (Help me place it):
    both halves alike, the picture to recognise and the map to click, the question right under the picture.
  - The trial list is docked beside the work only on a page >= `bpRoutesList` (1300) wide; narrower, it is one
    click away ("All trials (n)" in the work card's header opens it over the work; a pick or "Close the list"
    closes it). Under 1000 px of window height (`bpRoutesRoomy`) the dashboard drops its subtitle and footer and the
    work card its eyebrow while a route is open (`DashboardWindow.routesFocus`): the height goes to the map.
  - Side by side while the map keeps 360 px beside a 340 px left column; narrower (800 x 600 and less), stacked:
    picture, map (square, full width), controls, the page scrolls.
  - The map column's size depends only on the card's width, its held height and the mode: whatever wraps or
    appears in the left column during a press (a guess card, "Changed") never moves the map.
- **The list** (`learning.placement.trial_routes`): map, when, duration, a state tag in
  words + shape: Yours = filled dot, Auto = ring, Waiting = hollow ring, Not saved = filled square),
  the one line of why at the bottom.
- **The picture and the map** share one clock. The trial time ("1:40 / 13:15") sits on the video and under the map.
  - Video (`TrialPlayback`): the stored learn video, TRIAL SPAN ONLY - the bridge never decodes a
    frame from the lobby or the scoreboard (other players' names are unmasked there). Shown at most
    at its own pixel size, never upscaled. Play / pause, previous / next event, 1x 2x 4x 8x, a
    timeline over the trial (marks on top, stops on the track, own status spans and the trial's cues
    below; click / drag seeks; Left / Right 5 s, Shift 1 s, Home / End, Space), and the moments in
    order (click one to watch from there; the one at the playhead is highlighted).
  - Map (`RoutePlacer`): outline, underlay, reference layout (dashed, "reference, may differ"), the
    map's own candidate spots (faint, hollow), the route in its own frame placed by (x0, y0, psi):
    walked up to the playhead in full ink, dim after it; "you" = the pane's own player marker with
    the camera's heading at the route point for the video's time, moving with play / scrub and with
    every drag or turn. Downed / carried / hooked: no heading cone (the camera is not the player's)
    and a word on the map instead of a guess. "You" off the drawn map: the caption says so ("move the
    route"). Generator stops numbered in visit order; the owner's hotkey marks as pins; what the player did at
    places (`PlaceObserved` read from the session's events: pallets, vault spots, the basement area - the pane's
    markers and rules, dim while they are still AFTER the playhead, a legend inside the map, the same glyphs on
    the timeline's track lane and in the list; a session from before places were detected shows none); route parts
    outside the outline dashed in `warn`; an exit-gate mark that is not at the outer wall gets an
    amber ring and a dashed line to the wall. Works before placement ("Not placed on the map yet").
    Nothing is drawn outside the map box (polylines are cut to the view: offscreen software
    rendering does not clip vector shapes).
  - Linked both ways: click the route / a stop / a mark on the map to watch from that moment, drag
    "you" along the route to scrub.
- **The editor (M16)**: the map is an editor on `localization/route_edit.solve`. ALL geometry is Python's
  (`ui/route_editor.py` `EditSession`, one per trial, owned by the bridge); QML sends gestures through ONE slot,
  `bridge.routeEdit(key, op, args)`, and draws what comes back (`xs/ys` per drawn vertex, pieces, keyframes, objects,
  links, issues, strain). Drags are coalesced to one call per frame (16 ms); measured through the bridge on a real
  1500-point trial: p95 3.9 ms (route), 5.3 ms (piece), 5.0 ms (keyframe, with snapping).
  - **Keyframes**: "I was here (K)" under the video adds one at the playhead (kind from the moment: generator, gate,
    else point; corner when it lands on an outline corner). It starts as a DRAFT - where the program draws the route,
    nobody's word yet: drawn hollow (no centre dot), the inspector says "Drag it to where you were, or press It is right
    here". It becomes the player's when it is moved, locked or confirmed ("It is right here"); a click in Help me place
    it is the player's at once. Whose word an anchor is (`Anchor.source`, review 13): "player" (the only one learned
    from), "hold" (the page keeps the route where it is drawn), "draft", "auto" (a guess). Drag it to where you were: it snaps to an outline corner /
    the wall (Alt: no snap); after a snap "Is this the outer wall? Outer wall / Inside the level / Not now" stands at
    the point - never blocking, never answered by default. The route BENDS through keyframes (`localization/route_solve`):
    on a guess one keyframe carries its piece along, two in a piece turn and size it; on a piece the player has put
    somewhere, moving one generator bends only its neighbourhood in its piece (the stops next to it and the piece's ends
    are held, as hidden "holds", source "hold": a saved placement is evidence, the page's statement that the rest of the
    piece is where the player left it). Holds are never learned from and never outvote the player: in a piece with two
    keyframes of the player's they are not given to the solver. A GUI test pins the page's side: an untouched piece
    with two keyframes moves <= 1 m when a generator of another piece is dropped. Opening a saved route never resizes
    it; the size follows the player's keyframes (never a moved generator) by itself once two in a piece can tell it,
    and the placement the solver starts from takes the first piece's turn from its keyframes (the solver uses that turn
    as a prior: a guess's turn left there bent the route 6.5 m between two perfect keyframes).
    Kinds, Exact / About here (target ring vs. a circle of where it may be; "about here" teaches the map a rough place
    only), Lock (L; a locked thing never moves, a drag on it says why), Delete. A Keyframes tab and a lane on the timeline list them (click = jump).
  - **Independent control**: select the whole route, a piece (tabs on the map, < 3 pieces > in the inspector), a
    keyframe or an object. Move / turn / size about a visible pivot (drag the crosshair to move it); typed numbers
    (`NumField`: Enter commits, Esc reverts, Up / Down 1 m / 1 deg / 1 %, Shift finer); Ctrl+drag moves the selection,
    the grips turn it. A piece after a carry turns alone; size is the whole route's (it is the walking speed). Carries
    are dashed links with a small neutral mark; their words ("Carried 23 s") only for the hovered / selected piece, the
    metres only between two pieces the player placed (else they are only where the pieces happen to lie), amber when the
    killer could not have carried that far. Piece numbers likewise: in the piece selector and on the hovered piece only;
    generator labels are placed so that none lies on another or on a marker (the least important is left out).
  - **No accidents**: dragging the empty map PANS (wheel zooms, + / - / fit buttons, F / Home fit), never moves the
    route; the drag shows a ghost of where it was; undo / redo per gesture with words ("Undo: size the whole route");
    "Reset this" per selection; hold "Compare with saved" (or C) to see the saved placement; unsaved work survives a
    list reload and switching trials ("Not saved" in the list); issues sit at their place on the map (triangle) and the
    summary line says the first one (worst first) with its advice and "(N more, marked on the map)". A GUESS nobody has
    touched shows no warnings, only "A guess. Put two or three keyframes on each piece, or use Help me place it."; after that,
    only issues of the pieces the player touched. A keyframe that does not fit the others: "Look at it", "About here",
    "Delete". Strain (`Solved.strain`, per sample) is drawn only where clearly above 1 (>= 1.5; a wider band, not
    colour only); a click on it says "Stretched 2.8 × more than walking explains: one more keyframe here would settle
    it." Strain over (nearly) a whole piece is its size or turn, not a place: drawn and said where the piece's
    keyframes are farthest apart ("Piece 3 had to bend 2.9 × ...: one more keyframe between 6:04 and 7:01 ..."). When
    EVERY piece is strained about the same (medians within 1.25 x), that is the trial's size, not a place: no piece is
    blamed, and the summary says it once ("This trial's route is drawn 53 % too large for its walking: every piece bends
    the same, so it is the size (or the walking was counted short), not one wrong place."). Closing
    the dashboard with unsaved routes asks once in the page's style ("Save 1 changed route?  Save / Discard / Keep
    open"); the quit.request file and the recorder's hand-over never wait: the edits become drafts
    (`route_drafts.json` in the user folder) that come back, unsaved and said, when their trial is opened. A draft is
    deleted only after its save has been WRITTEN (`place_trial` returned); a save that fails leaves the route unsaved
    with "Could not save that placement", and Save in the quit question during a trial saves nothing (no re-learning
    in a trial) - all of it stays a draft. Nothing is editable while a trial runs ("Placing waits until the trial is over").
    While the saves are written the bar says so with the count ("Saving 1 route… DeadByMapper closes when it is
    written"), the app ends when they are written or `QUIT_SAVE_WAIT_S` (30 s) later at the most (the drafts are on
    disk first). Once the app is ending, NO window may refuse its close: Qt asks every window before it quits and
    cancels a vetoed quit - the dashboard's `onClosing` refused while "Saving…" and the app sat there until Windows
    ended it (2026-12-17, `tests/test_ui_quit.py`). A quit Qt cancels anyway is left `QUIT_FALLBACK_S` (3 s) later,
    the windows are hidden the moment the event loop ends, and `core/hang_watch.py` leaves every thread's stack in
    `logs/faulthandler.log` if the teardown takes over 20 s (ends the process at 120 s).
  - **Generators and gates**: one marker per object (`route_objects.group`) with "visited N times" (an F9 / F10 press
    counts as a visit), click jumps to the visit. Drop one generator on another to join them (one undo step); split a
    visit off. A grouping below `route_objects.APPLY_SURE` is a QUESTION: its visits drawn apart, joined by a dashed
    line, a "?" in the middle, and selected "Same generator?  Yes / No" - two buttons that look alike (the proposed
    merge can be wrong), both undoable; the same row in the inspector. Counting's sentences (an eighth generator, a
    third gate) come from `route_objects.issues`. A gate off the wall: "Put it on the wall".
  - **Opening**: on the saved placement, else the best automatic guess; on a trial nobody placed "Help me place it" is
    the primary button beside the guesses; the guesses as small cards above the map ("1 · a guess", the chosen one
    underlined), and "Fit to my keyframes" (keep the keyframes, find the best fit). The automatic placement
    (`route_autoplace.propose`, 0.5-3 s off the Qt thread) LANDS BY ITSELF only while the player has not interacted with
    the route at all: a press on the map, a key on the page, "I was here", Help me place it, a size / turn field,
    zooming or panning ends that (`EditSession.interacted`; the page sends `touch` for what it handles itself). A later
    result only fills the cards. While it is worked out, one calm line: "Looking for the best placement…". When it
    lands on an untouched route: nothing to undo, no animation, the view fitted once (`fitSeq`). The row of cards is
    always there on a timed route (a row appearing moved the map under a press), and while a press lasts the map and
    the work area keep their size (`RoutePlacer.gestureOn`). Share words never overclaim (calibrated shares, placer round 2 on
    600 cases: below 0.2 right 3 %, 0.2-0.5 31 %, 0.5-0.8 75 %, 0.8 and more 51 %): "a guess" from 0.5 up, "a wild guess"
    below - never "likely" or "sure". "fits your keyframes within N m" is a measured fact (the guess's line passes that
    close to every keyframe of the player's), never a probability. A guess is ONE rigid pose per piece (two hidden
    points at its ends); its points only say where an UNTOUCHED piece lies: with one keyframe of the player's the piece
    moves with it keeping its turn, with two or more the guess has no say there (``EditSession._effective``).
  - **Saving** ("Save — teaches the map") is the only thing that teaches; saved with anchors, joins and splits. An
    UNTOUCHED guess cannot be saved with one click (it would teach the map our own guess): Save is off until the player
    changed something or pressed "This is right" on the guess row (`canSave`, `accept`; the bridge refuses too); saved
    that way it carries `origin: "proposal"` (passed on when `place_trial` takes it). Saved anchors keep their source:
    holds as "hold", drafts as "draft"; the `pins` list for older apps holds only the player's exact word.
  - **Help me place it** (a button, never forced): the page shows a few seconds around one moment and asks "Where were
    you here?"; click the spot, Confirm (Enter) - or "Not sure, another one", "Not a place I know", Back, Stop. While a
    question is open the program's route and guesses are HIDDEN (built blind in Python, nothing to leak); keyframes made
    so are `blind`. The panel says what is left ("Piece 2: within about 6 m") and when it is good enough. Questions
    from `route_autoplace.ask_next` off the Qt thread, else start / end / middle of the longest unanswered piece. When
    ask_next has nothing to ask (the automatic placements agree) while a piece has no point of the player's, the page
    still asks for that piece in its own order: agreeing guesses are not a placed route.
  - **First use**: a 3-step hint over the map until "Got it" (`ui.routes_hint_done`), again from "?". It and the calm
    line ask for two or three keyframes on each piece (three: median 4.4 m off, two: 7.1 m - placer bench).
  - **Small windows**: see "Layout" above; the loupe magnifies under the pointer while dragging a keyframe. Where the
    legend does not fit beside the scale bar in one line, its two parts stack (places above "reference, may
    differ"); a map too narrow for either part leaves the legend out (never over the route). The keyframe's kind
    switch shrinks its segments to its column (`SegmentedSwitch.fit`), never past the edge.
- **Why it was off**: with two or more moved generators saved, the digest worker compares the stretches between them with the
  recording (`learning/learners/leg_review.py`) and then with its footage (`leg_footage.py`). The summary line (three lines high then) first says that it is looking, then how
  many stretches were right / explained / unclear; a selected generator shows its stretch's own sentence.
- **One summary line** (`bridge.checkPlacement`, plain words): "3 of 5 generator stops are inside
  the map; the exit gate mark is 9 m from the outer wall." / "... part of the route leaves the
  outline." - in `warn` when something is off.
- Save: "Save placement" / "Save — teaches the map" -> `place_trial` (anchors, joins, splits), "Remove placement" ->
  `unplace_trial` (both off the Qt thread). State in the card header: Placed by you / Placed
  automatically / Not placed yet / Changed — not saved.
- Honest gaps: no video kept ("The video of this trial was deleted to stay within the footage
  budget.") - the timeline still moves "you" along the route from the events. A trial running:
  "Watching back waits until the trial is over" and nothing decodes. The page hidden: nothing decodes.
- Never shown in the pane, never blocks, a missing backend reads "Nothing to place yet".
- **"Help it learn this map"** (`SightsCard.qml`, `ui/views/sights.py`, `learning/sights.py`): for the selected trial, a
  collapsed strip above the playback, "Help it learn this map: N pictures" (at most 8; none taken inside an action or
  while downed / carried / hooked) + Open - only when the trial has KEPT pictures
  (`trial_pictures`; the video is never read for it), is not rejected, no placement question is open and no trial runs.
  It never opens by itself. Open, it takes the playback's place (playback paused; the map stays): "Tells DeadByMapper what
  this map's fixed buildings look like.", the kept picture as stored (never upscaled in DEVICE pixels, whole pixels,
  centred), "What does this picture show?", 1 Main building / 2 Shack / 3 Neither / 4 Can't tell, a pager "3 of 8".
  An answer moves on to the next unanswered picture; an answered one says "You said: Shack. Change it?" with the answer
  checked and Take back. Keys inside the dashboard only (plain Qt keys while the card has focus): 1-4, Left / Right, Esc
  closes; the game's observed key set is unchanged. The header button is Open / Skip the rest / Change / Done; closed
  after some answers the strip says "2 of 8 answered". No progress promise anywhere. How a picture was chosen
  (`picked`) never reaches QML. A trial starting closes it and empties the image provider (`image://sights/<seq>/<i>`, a
  plain `SightPictures` object, never the bridge); it comes back closed after the trial. Answers are written off the Qt
  thread (`SightsJob`), shown at once and reverted with "Could not save that answer. Try again." if the write fails.
  Fits 1024x697 (map 40 % beside it), 1280x720, 1366x768; stacked below `bpRoutesRoomy` at its natural height.

### What the app is doing (every page, top right)
`ActivityPill.qml` on `bridge.activity` (`activity_view`, owner's wish 2026-12-15): a glyph, a title and one line. In a
trial, recording (red dot in a ring) / In a trial (green dot, and why nothing is recorded) / Learning from your trials +
"N recordings to go · keep the app open" (three bars, the top one breathing) / Saving your route / Learning stopped /
Ready (game open) / Idle, "safe to close". Busy states have a filled tile and a visible edge. Only Idle says "safe to close";
the gap between two recordings counts as busy.

What a map has learned from play is one sentence (`MapProgress.line`), the same on the Maps page (under the diagram) and on
the Routes page (under the list, for the selected trial's map). It tells spots seen once from confirmed ones: only a spot
that two trials agree on steers the live map.

### Learning
The Learning card at full height beside "How it learns" (what it keeps, when it learns, what gets
better, the optional Routes step, and BUILDINGS YOU NAMED - one line, `bridge.sightsLine`: "You confirmed 3 pictures of
a main building or shack, on 2 maps." / "None yet. ..."; rejected trials do not count). Under it, FOOTAGE KEPT: 10 / 20 / 30 / 50 GB
(`settings.learn.keep_media_gb` through `bridge.setKeepMediaGb`, saved by the app, handed to the
running learn service's pruner), for video and sound alone, with the honest line "Video only: 6.2 GB of
20 GB used. Above this, video is deleted after your next trial: placed trials first, oldest first, then
ones you have not placed. Routes, map data, motion and small pictures stay (1.5 GB so far)." A value set by hand that is not one of the four shows
no selected segment.

### Calibrate (no wizard, no in-game step)
What the app uses (COUNTS PER FULL TURN, DEGREES PER COUNT), where it comes from (learned from N
trials / typed in by you / rough starting value), HOW SURE as a word + bar (Rough guess / Rough /
Getting there / Solid - never a sigma; a typed-in number has no bar), which game settings it
BELONGS TO (sensitivity, FOV - changing either starts a new record), WHAT IMPROVES IT ("Just play —
every trial tightens it. Looking all the way around once while standing still (for example while
repairing) pins it down."). Beside it, optionally, "Use your own number" (counts per turn | degrees
per count, live conversion, typos refused) and "Use learned value"; then the fallback keys.

### Maps
The live pool grouped by realm, with status badges, on the left; the selected map's diagram on the right
(click a row; the current map first) with the same detail the pane draws (MAP / TILES), the reference
legend inside the map, the map's name in the panel's top-left corner (the selected row is often scrolled out of the
list). A map without a layout says so ("in a trial the pane shows only your own trail").

**Map training** (`TrainingBar`, learning/readiness.py, docs/LEARNING.md "Map training"): every list row
carries a 120 x 6 px bar (the owner's "accuracy bar on each map", 2026-12-15) - fill = the score 0..1, two
notches where "Finds areas" (0.35) and "Locks on" (0.70) begin - and the score in percent beside it,
right-aligned in a fixed column so the list reads as a column of numbers. An untouched map is an empty
track and "0 %". A short row shortens the bar first (down to 40 px, 4 px high below 96 px); the map-data
status pill (stub / partial / verified) stays in a row only where name + bar + percent + pill all fit,
and is always on the map's own panel, right of the TRAINING line. That panel adds the stage word,
"Limited by: ..." and "Likely left: ... (basis)". The list can be ordered "By realm" (headers) or "Best
trained" (flat, score then name; a view choice, not saved). The Learning page lists every map played in
learn mode, best trained first (`MapTrainingCard`, bar + percent + stage). Meaning is never colour-only:
the number, the fill length, the notches and the word carry it; the colour repeats it (amber Learning,
blue Finds areas, green Locks on, muted No data / Outline only). The percent is the readiness model's
score, not a measured accuracy: the stage and the limit say what it rests on.

### Small windows (a layout system, not per-page patches)
The owner keeps the dashboard on a small side screen. Every page is usable from **640 x 400 logical px**
up and readable at 480 x 800; the window's minimum is 480 x 400 (`dashMinW` / `dashMinH`). The rules
come from breakpoints in `ui/theme.py`, read by every page:

| Token | Value | What changes |
|---|---|---|
| `bpRailCompact` | window < 760 wide, or short | rail 56 px (`railWCompact`), 44 px icon targets, no captions (tooltips and accessible names still say the page), gutters 12 px, gaps 12 px |
| `bpShort` | window < 560 high | no subtitle, no footer line, the activity pill shrinks to its glyph and word |
| `bpThreeCol` | page >= 820 wide | Live: three cards in a row (the 960 x 680 dashboard keeps three) |
| `bpTwoCol` | page >= 680 wide | Live: plan + pane card side by side, Learning beside; Learning / Calibrate: two columns |
| `bpWideRoutes` | page >= 760 wide | Routes: the work card full width with the list one click away; narrower, the list (232 px) sits above it |
| `bpRoutesList` | page >= 1300 wide | Routes: the trial list docked beside the work card |
| `bpRoutesRoomy` | window >= 1000 high | Routes: below it, while a route is open, no subtitle, no footer, no eyebrow (the map gets the height) |

- **Every page scrolls** (`PageScroll`): when the window is shorter than the page needs, the page
  scrolls vertically (wheel, drag, the slim bar). Never sideways, never a card cut off. The gutter for
  the bar is constant (12 px) - a gutter that came and went would change the layout width, the card
  heights and whether the page scrolls: a binding loop.
- **Cards size themselves** (`Card.naturalHeight` = header + body + padding). Stacked cards take their
  natural height; side by side they share the row's height. A card's header actions move under the title
  when the title would keep less than `minTitleW`; beside it, body content stays out of the band the
  actions reach down into (`actionsReach`).
- **Rows of controls** (`SettingRow`): label left, switch right; the switch moves under its label when
  both do not fit. `SegmentedSwitch` sizes its segments from the longest word (never cut) and can be told
  to `fit` a width. Rows of buttons wrap to a second line (Routes: Save on its own line, undo / redo on a
  third row).
- Texts either wrap, or elide with the whole value in a tooltip / the accessible name. Elision is a
  design choice, overflow is a bug.
- **The window comes up fully visible** (`ui/dashboard_window.py`): never larger than its screen's
  available area (down to the minimum), pushed back onto a screen when it is partly off one, moved to the
  primary screen when its screen is unplugged, refitted when the screen's area changes. A window that
  already fits is never touched. Where the PLAYER puts and sizes it is saved (`ui.dashboard_x/y/w/h`, not the
  pane's `window_*`) and restored at the next start, fitted to the screens there are then; a geometry the
  fitter set itself (its screen was gone) is never saved, so the spot on the side screen survives a start
  without it. Maximised / minimised states are not saved.
- The map picker's popup is never larger than the window.
- **Checked by a machine, then by eye**: `ui/layout_audit.py` walks the rendered item tree and fails on
  text wider than its box, wrapped text taller than its box, text on text, a control on a control or a
  text, a card on a card, and anything outside the window that is not inside something that scrolls.
  `tests/test_ui_small_windows.py` runs it on every page at 640 x 400, 480 x 800, 800 x 600, 1080 x 720
  and 1366 x 768, at every screenful of a scrolling page, plus the pane at size S, and proves the audit
  catches each fault on a probe. `uv run python -m deadbymapper.ui.qa_sizes --out <dir> --knowledge <a
  copy>` renders and audits every page at 480 x 400 ... 1600 x 1000, the owner's 1024 x 697 included (run it with
  `QT_SCALE_FACTOR` 1.5 / 2 too) - then LOOK at the images. `--settings <a copy of settings.json>` renders in the
  player's configuration (pane size, opacity, 2-D / 3-D, centre); `--pane-states loading stub_you stub_map area`
  adds the minimap in those trial states at every size step S - XXL (a fault seen right after a size change is
  audited again 3 s later: the canvas eases over 250 ms, and a loaded software render can lag behind it).
- Software-renderer caveat: the software scene graph (offscreen QA, tests) does not clip a Shape to a
  Flickable. At 100 % a scrolling page is drawn through one layer there; at 150 / 200 % (where a software
  layer comes out empty) software renders can show stray glyphs of a scrolled page. The GPU backend the
  app runs on clips every node.

### Common

Interaction states: 150 ms hover colour fade, `pressed` while pressed, keyboard focus = a 2 px
`focusRing` outline (Tab order: rail, map picker, trial button, learn switch, pane switches,
opacity slider). No transition is longer than 200 ms.

The dashboard may be denser, but still uses the same tokens and type ramp:

| Element | Size |
|---|---|
| Display title | 22 |
| Card title | 15 |
| Body | 13 |
| Caption | 11 |

## Crispness checklist (run before every UI merge; screenshots in qa/screens/)
- [ ] Renders at 100 %, 150 % and 200 % scale (`scripts/qa_screens.ps1`, or
      `--screenshot` with `QT_SCALE_FACTOR`).
- [ ] No blurry text: native text rendering, integer font pixel sizes, and
      `HighDpiScaleFactorRoundingPolicy.PassThrough` with pixel-snapped positions.
- [ ] Thin strokes: 1 px lines sit on half-pixel centres (`crisp()` helper in MapCanvas), and shapes
      use CurveRenderer.
- [ ] No raster icons scaled up. Icons are SVG or shapes, and `app.ico` is rendered per size by
      `tools/make_icon.py` (16-256 px, each size rendered natively).
- [ ] Zero QML warnings in the log (tests/test_ui_smoke.py enforces this).
- [ ] Contrast:
      - text on the pane frame (`paneBase` at the default opacity, over a mid-grey scene) is at
        least 7:1 for `text` and at least 4.5:1 for `textDim`;
      - every marker colour is at least 3:1 against `mapFill`.
- [ ] Colour-blind check:
      - simulate deuteranopia, protanopia and tritanopia on the screenshot;
      - every state is still distinguishable by shape.
- [ ] 60 fps: QML profiler shows no binding loops and no per-frame JS allocation in MapCanvas.
- [ ] Frame budget (`tests/test_ui_frame_budget.py`): idle dashboard and pane < 10 frames in 2 s once the start
      has settled and no animation runs for ever; a walking trial with the heartbeat heard < 35 frames per second
      per window. A path (Shape) is only handed a new list when what it draws changed: the open piece of trail and
      the pointers are their own bridge properties (`aroundHead`, `aroundArrows`), the pins persist (a Repeater by
      count), and `player` stays still under "area" / "none" (nothing of it is drawn).
- [ ] No AI-generated-looking art: no gradients-for-the-sake-of-it, no glow soup, no random
      decorative blobs, no stock illustrations. Flat, functional, aligned to a 4 px grid.

## Interaction (M7)
- **Tap** the map: "I am here" (`UserFix`). **Tap a ghost ring**: confirm that hypothesis.
- **Drag from the dot**: heading fix. **Long-press a generator**: mark it completed or not spawned.
- **Hold Alt over the pane** to make it interactive while click-through is on (configurable).
  Release to return to click-through.
- **F7 in the game** shows or hides the minimap NOW. It never changes the saved Auto / On / Off choice:
  the wish lasts until the next press, the start of the next trial, or the return to the menus (as a
  shortcut to the switch, one press left the minimap Off for good while the dashboard was hidden). It
  is the only key that is part of normal use.
- **Fallback hotkeys** work without touching the pane - generators and gates are logged by
  themselves when you work on them; these are for when detection misses one. Each press is answered on
  the pane's footer at once ("Your keys answer at once" above):
  - F9 = I'm at a generator;
  - F10 = I'm at an exit gate;
  - F8 = note this moment;
  - F6 = I'm changing floor here (stairs / a drop; "Floor change noted", a step glyph; never a find).
- No key toggles the pane yet: any new observed key needs the player's explicit OK (FAIR_PLAY).

## 3-D map (`ui.map_view` "3d" | "2d", default "3d"; VIEW on the Minimap card, 2D | 3D on the Maps page)
One setting, both places; 2D stays one click away (a file that says "2d" keeps it). The renderer is our own
(docs/research/2026-12-15/3_map3d.md, option B: low-poly models, parallel projection, painter's order, Qt Quick
Shapes - no new dependency, renders offscreen).

**The projection: from the south, tilted, yaw 0 on the pane.**

    px = ox + x * s
    py = oy + (y * sin(t) - z * Z_EXAG * cos(t)) * s        t = 45 deg, Z_EXAG = 1.8

Ground y is squashed by sin t, height goes straight up. `Z_EXAG` is a DRAWING STYLE (walls and symbols read at a
glance; nothing is measured from it), as are the 3.5 m outer wall, the 1 m floor plates and a two-floor map's floors
drawn 7 m apart. px(x) and py(y) stay SEPARABLE: on the ground (z = 0) it is the 2-D mapping with a smaller y scale
`sy = s * sin t`. `MapCanvas` has `s` and `sy`, and every 2-D layer uses `sy` for y: ground circles become ellipses
(soft regions, terror ring, the halo), the heading cone and the trail are squashed with the ground, icons and labels
stay upright and unsquashed, and the hit test (`tapMap`), the lock zoom (dead zone, clamp) and the edge tab use the
same mapping - zoom on lock works in 3-D too. `ui/map3d/live.py` returns faces in ground metres
`(u, v) = (x, y - z * ZK)`, `ZK = Z_EXAG cos t / sin t`; `Faces3D.qml` maps them with the canvas's `ox + u s`,
`oy + v sy`, so a ground point lands exactly where the 2-D layers draw it (tested: the dot, a generator and the main
building's corner undo to the same metres in 2-D and 3-D; a region covers the same metres).

Everything that depends on where the player is - the dot, the trail, the soft regions, the terror ring, the badges
of generators / gates / finds, the edge tab - is still drawn by the 2-D layers on the ground, under the same governor
gates: "nothing appears in 3-D that 2-D would refuse" holds by construction, not by a second copy of the rules.

| Layer (`bridge.map3d`) | What | Look |
|---|---|---|
| ground (2-D) | the canvas's own outline fill and 8 m grid, squashed | drawn first; what stands on the ground covers the grid |
| `base` | the outer wall in 6 m pieces (`OUTER_WALL_H` 3.5 m; a piece facing the viewer 0.5 m, so it never hides the floor) with a light top edge (`m3dWallTop`); buildings; a short ground shadow (`m3dShadow`, down-right); two-floor maps as plates | three tones per solid from `m3dStruct`: roof / top 1.0 (a north roof slope 0.86), south wall 0.74, sides and inside 0.52; dark 1 px edges (`m3dEdge`). Reference buildings / shack (`fixed: false`) are translucent volumes (`m3dRefFill`, 45 %) with a dashed `refStroke` edge and a half shadow - on the pane only under TILES, as in 2-D. Faces edge-on to the view (east / west walls at yaw 0) have no area and are not drawn |
| `objects` | learned generator / gate spots (`learned_*`, confidence from their spread: 1 at <= 2 m, 0.5 at 4 m), perceived ones (worked on / found), the finds of this trial WITH a pin (dropped pallet, vault window, gate, basement, generator) | models standing on the ground in the 2-D colours; a generator has a flat diamond base mark at its true spot and its 2-D badge stands on the model's top (`genTop`); a learned spot's alpha = 0.3 + 0.7 x confidence; an `approx` pin is dashed and translucent; an authored candidate gets no model. Under ~10 px per model (`symbolM * s < 10`) there are no models, only the flat glyphs: nothing piles up at 270 px |
| `walls` / `inset` | walls the depth lane observed (`live.ObservedMap`, ROUTE frame) | the player's hue (`m3dSeen`), alpha by confidence (dashed below 0.5). On the map only with a LOCKED dot (through the pose's route -> map transform); otherwise in a walls inset (bottom left, 24 m across, centred on the player, route-frame orientation, tilted like the map) - only while the map view is shown without a dot (`ui.pane_center` "map"); the "around you" view is their place later |

- Two floors: the upper floor is a plate floating above the ground floor (dashed plumb lines at its corners show
  the gap). Pane: the floor is not known (no floor state yet) - every plate a ghost, nothing preferred. Maps page:
  a floor switch (Ground | Upper); the floor not shown is drawn at 25 %.
- The building the LOCKED dot is in loses its roof (cut-away). No dot (area, estimate, nothing): no building is
  "yours".
- The fit keeps `live.z_reserve(map)` metres of height above the map (one number per map: nothing that appears
  later moves the map). A square map in a square pane is wider than tall once tilted: the map fills the width and
  leaves a band above and below (the map is never cropped east / west - gates and generators sit at its edges).
- Maps page only (no live layers there): drag left / right turns the model about the map's middle (`live.Turn`);
  it opens a third of a turn round (30 deg, a three-quarter view in which every wall shows), a double-click goes
  back there, dragged to 0 it is the pane's view. Turned, the model draws its own ground and grid and the 2-D labels
  give way (they are not turned).
- Cost: rebuilt on CHANGE only (map / tiles / the dot's building; spots and pinned finds; observed walls' `seq` or
  the route -> map transform; the Maps page's turn, at most every 30 ms while dragging), never per frame.
- The depth lane's contract: `ObservedMap(seq, walls=(ObservedWall(pts, confidence, height_m),...), cells=((x, y,
  confidence),...), cell_m)`, ROUTE frame metres; `cells_from_grid` turns a log-odds grid into merged cells (at most
  600 drawn). `bridge.set_observed(obs)` takes it on the Qt thread (the app side is the lead's to wire).
- QA: `cmp_*` scenes render the same moment in 2-D and 3-D (Test Arena locked with lock zoom off / on, Thompson
  House and Midwich under an area, the Maps page on the three maps, the arena dragged to north-up); `--fast` runs
  only the scenes asked for, `--dash-size WxH` sizes the dashboard. Older scenes: `places_3d`, `walls_3d`,
  `places_3d_estimate`, `area_3d`, `walls_inset`, `maps_3d*`. The prototype view `Map3DView.qml` and `map3d.proto`
  stay a prototype.

## Around you (`ui.pane_center` "you" | "map", default "you"; CENTRE on the Minimap card)
Where the player is on the PUBLISHED map is earned in a third to half of the trials at best, after minutes; where
they are relative to their OWN trail and finds is known from the first step. So in a trial, whenever the pose is not
LOCKED, the pane centres on the player (`AroundView.qml`, `ui/around.py`, `bridge.around` / `aroundAt` / `aroundOn`):

- A sharp dot with its cone in the middle, always (from the first second; before any pose at the route's origin). The
  world moves under it (one translation, nothing rebuilt per frame). Status word AROUND YOU; the hint says what it
  is ("Around you — your own trail", "Your own trail since the hook") or, with an unfinished generator outside the
  view, the answer first: "Generator ~30 m — your own trail". The pip stays hollow: this is not LOCKED. Before any
  turn is counted the cone points up (up IS the start look).
- The route frame: up = the way the player looked at the start of the trial. Never north, no clock numbers, no map
  callouts, no conversion between the route frame and the map frame (`route_pose` reads `rel_xy`, never x / y).
- This SEGMENT's trail (closed 20 m pieces, each fading as a whole, plus the open piece to the dot) and finds
  (generators incl. done / stood, gates, dropped pallets, vaults, the basement area), a light 8 m ground grid, a scale
  bar (the only text on the map). 3-D: the same tilted ground (`sy = s sin t`), finds as our models
  (`live.find_model`, one copy per find, built once), the trail as a ribbon.
- Zoom: 25-40 m from the dot to the nearer edge, fitted to the nearest unfinished generator (x 1.15 + 3 m), changed
  only when the wanted radius moves 4 m. Generators not done and gates outside the view become edge pointers (the
  find's glyph in a dark disc with a pointer; the nearest unfinished generator first, ringed, the rest quieter;
  at most 4). No number on the map: the first pointer's distance is in the hint, in coarse steps (5 m below 30 m,
  10 m below 100 m, then 50 m; never finer than 5 m).
- The published map (with its soft area, or its outline and nothing when there is no position) is a small inset in
  the bottom-right corner, captioned "rough area" / "estimate" / "no position yet" under it; pointers slide out of
  its box. No inset without map geometry - so on a map without a layout (status stub) the status row says it after
  the status word ("AROUND YOU · no map layout", 10 px `textMute`; it stays when the hint line is taken by a
  generator's distance or the heartbeat) and the quiet hint is "No layout for this map yet — your own trail"
  (m22: three of the owner's six trials of 2026-12-18 were on such maps and the pane showed a trail on an empty
  grid without a word why). While it says "no position yet" it is ~60 % as wide (never narrower than
  its caption). The quality bars are not shown here: they rate the map position, which this view does not claim.
- The player is the strongest mark: a 16 px dot in a 2.5 px dark ring, a 44 px cone at `playerConeStrong` (x k);
  3-D find models at 3/4 size. Finds carry no soft base or dashed rim: one calm fade by length walked.
- LOCKED (a dot the governor allows, `around.pose_locked`) held 3 s: the map view takes over (the inset grows back
  into the view, 250 ms, the around view fades); no lock for 5 s: back. A lock that comes and goes never flaps.
  `ui.pane_center` "map": the map as before (soft area all trial).

**Honesty (measured).** Everything here is dead-reckoned. On 13 picture-confirmed revisits in 10 recorded trials
(interaction stops whose frames match, ORB >= 60 inliers; the dead-reckoned route at each PC's learned turn rate) a
find was 0.8-4.5 m off after 9-51 m walked (median 2.5 m), 2.9-9.2 m after 74-110 m, 10 m after 328 m and 42-57 m
after 565-695 m (11 of the 13 are generator to generator: 5 within 50 m walked, median 2.5 m, max 3.5 m; 4 at
51-110 m, median 3.7 m, max 9.2 m; 10.1 m at 328 m; 42 m at 695 m). `err90 = 3 m + 9 % of the length walked since the
last visit` bounds all but one of them. A find
(and a trail piece) is sharp while err90 <= 6 m (~33 m walked), then fades to 30 % at err90 = 30 m (300 m) and is
not drawn beyond 40 m (~410 m: wider than the view; counted instead). No soft base (the owner's review: calm, one
fade). A visit refreshes it: it is drawn where the player stood
at the LAST visit (`DiscoveredView.lx/ly`), sharp again. A carry, a hook or an unhook (the killer moved the player)
starts a new segment (`MatchSnapshot.segment`; 9 revisits across one were 18-85 m off): finds and trail of earlier
segments are never drawn and never merged with new ones; the footer tally counts them ("◆◆◆ before the hook").
An unhook ends the hook and is worded as the hook ("since the hook", "before the hook").
The tally says "before the hook" only when EVERY undrawn find is from an earlier segment, and "drawn" means really on
screen: inside the view radius or with a pointer (a 5th pointer, a pallet out of view, a faded find are counted). The
hint gives the first pointer's distance only while its err90 is under half of it; with a turn rate that is still a
guess or wide (`calibration.rough`) the quiet line is "Turn rate not learned yet" / "still being learned" (never next
to an urgent one). **Only the player's own running trial** (review 16): the view is on for `match` and
`MatchSnapshot.own_trial` and no outcome. IN_MATCH after the own death / escape without a loading screen between is
SPECTATE (another player's camera): `own_trial` false, nothing found, walked or segmented, the own trial's outcome,
finds and route kept; a loading screen makes the next trial the player's own. Without own-end evidence a re-entered
trial stays the player's own. When the view goes off, its content stays through the 250 ms fade-out.

**After the trial (escaped / died / over, not LOCKED).** The pane shows the whole trial's OWN route in the route frame
(`bridge.aroundReview`, `around.review_view`): every segment as walked, broken where it broke (a segment a relink
ties to the last one in its frame, the others as dead-reckoned), the finds on it (merged ones once), a hollow ring at
the start and the player's dot at the end, fitted above the inset; 2-D and 3-D. Never on the map; the map inset only
when it holds an area. No pointers, no tally (every find is drawn). Without a route the hint drops "this was your
route" ("You escaped" is the status word).
**Footer: one line, one message.** Under "around you" the tally is compact ("7 ◆ 2 ▬ before the hook": a count per
kind) and joins the hint only when both fit whole and the hint is not urgent (heartbeat, chase, gates); the
"reference, may differ" legend belongs to the inset and is not shown here.
**Relinks (model and view, no event wiring yet).** `MatchModel.relink(seg_a, seg_b, turn_deg, shift_m, spread_m)`:
the player is recognised back at a place of an earlier segment (also across a hook or carry). The earlier segment's
trail and finds come back into the current frame (`DiscoveredView.ax / ay`, `MatchSnapshot.linked_trails`), their
error raised by the spread (`fade(walked, spread)`; chains a-b-c add their spreads), finds of one kind within the
spread merge into the current / firmer one (`merged_into`, the current one never moves), a second relink of the pair
that agrees keeps the first, one that contradicts (> 15 deg or > the two spreads) removes the link and the pair stays
apart for the trial (never averaged). A returning find gets a pointer without a distance. In the view the returning
trail and finds fade in once over 0.5 s; nothing already shown moves.

QA: `around_start` (the first second), `around_2d` / `around_3d` (a 150 m walk: three generators, a pallet, a gate,
pointers, fading), `around_area_3d` (the inset under a rough area), `around_hook_2d` (after a hook), `around_footer`
(a heartbeat after a hook at 360 px: the urgent line alone), `around_relink_2d` / `_3d` (the first segment back after
the hook), `around_review_2d` / `_3d` (escaped: the whole route; 3-D with the area inset).
**Never rest on the clip.** The software scene graph let the trail and models spill over the header at 150 / 200 %
(the laptop's screen is scaled), so the view cuts its own geometry: trail and grid are cut (Liang-Barsky,
`around.clip_polyline` / `AroundView.clipRuns`) against the canvas as seen from the dot's place re-taken every
0.6 m, shrunk by 0.6 m - inside whatever the dot does until the next cut, rebuilt per 0.6 m walked, never per frame;
a find is drawn only while its whole mark (3-D: its model's box) is inside, else a generator / gate gets a pin.
Pins: one per find off screen, same-kind pins within two pin widths join (a count), other kinds slide apart.
`qa_scenes --around-bleed` grabs the pane with and without the view and counts pixels that differ outside the
canvas (animations left out); `tests/test_ui_around_bleed.py` runs it at scale 2 and wants 0.

## Visual QA workflow for agents
```
uv run python -m deadbymapper --demo --screenshot qa/screens/<name> --screenshot-delay 45
```
This writes `pane.png` and `dashboard.png`. Every trial state, deterministically (always offscreen):
```
uv run python -m deadbymapper.ui.qa_scenes --out qa/screens/1 [--frames <game screenshots>]
```
Scenes: loading, nofix, locked (a generator worked on + an exit gate seen), gates (the remembered
gate emphasised), post, learn_empty, learn, live (rail badges), routes_waiting / routes_suggested /
routes_placed (fake placement backend), learning, calibrate / calibrate_learned / calibrate_typed,
maps, underlay, window (the pane as a 570x678 window, k = 1.5), crumbs (breadcrumb + finds),
detail_clock / detail_zones / detail_off (map detail), dot / none / area1 / area2 / area3 (governed
display), switch_mid (mid cross-fade) / switch_after, window_area (window, zones, two regions),
area_marks / area_tally (F9 / F10 on an outline-only map under an
area display: the confirmation, then the tally), dot_marks (a dot, the marked finds drawn), routes_detail,
maps_arena / maps_partial (Maps page diagram; a real outline-only map with reference
buildings), live_min (the 960 x 680 dashboard), places / places_estimate / places_area / places_crumbs (pallets,
vault spots and the basement under a lock, dimmed under an estimate, not drawn but counted under an area, in the
breadcrumb view), routes_places (the Routes page with a watched trial's places).
`uv run python -m deadbymapper.ui.qa_sizes --out <dir>` renders and audits every dashboard page at the
small-window sizes (see "Small windows"). `scripts/qa_screens.ps1` runs both at 1 / 1.5 / 2. Composites over game frames are the player's
private screen: qa/ only, never git. Look at them with your image tool, compare them against
docs/design/*.png (the baseline), and list every pixel-level issue you see before you claim a UI
task is done. Re-render at `QT_SCALE_FACTOR=1.5` and `2`.
