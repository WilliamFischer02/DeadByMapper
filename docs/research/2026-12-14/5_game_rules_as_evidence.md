# R5 - Game rules and perceivable evidence for survivor self-localization

Research only, compiled 2026-12-14. Live patch at the time: **10.3.2a (10 Dec 2026)**; 10.3.0 went live
24 Nov 2026 (Hartshorne Mall, realm "The Subdivisions").

## How to read this

- **V** = verified: I loaded the page named in the row during this session (date = the day I read it,
  2026-12-14; the patch is the one the page attributes the rule to).
- **U** = UNVERIFIED: not confirmed by a loaded page. Either general game knowledge, a search-result
  snippet, an inference of mine, or a source that would not load. Must be confirmed on the owner's
  recordings before code relies on it.
- Wiki pages are read through a summarising fetcher, and most are longer than one read (100 000
  characters): where a row says "page does not state", it means "not in the part I read".
- Sources that would NOT load: `forums.bhvr.com` (DNS failure on every attempt, so every BHVR forum
  claim below is U), `deadbydaylight.fandom.com` (HTTP 402), wiki `Field_of_View` (404).
- Fair-play column: **OK** = the player perceives it; **OK-pub** = public map knowledge (allowed by
  docs/FAIR_PLAY.md row 1); **EXCLUDE** = using or showing it would reveal what the player cannot perceive.
- Politeness: about 40 ordinary page loads on deadbydaylight.wiki.gg over the session, no `api.php`, no
  `Special:` / `File:` pages. No personal or project detail was put in any query.

## 0. Corrections to docs/RESEARCH.md found on the way

| # | docs/RESEARCH.md says | What the sources say now | Status |
|---|---|---|---|
| C1 | Maps have layout variants (Coal Tower I/II, Badham I-V ...) and "our files describe variant I" | "Map Variations have been disabled with Patch 8.6.0" (2 Apr 2025); they remain selectable in Custom Games only. Coal Tower page: variant I is the only one in the ranked 1v4 pool; II removed in 8.6.0. So in public matches there is ONE layout family per map. Custom games (the owner's bot trials!) can still roll a variant. | V - wiki Realms (page modified 10 Dec 2026), wiki Coal_Tower (16 Nov 2026) |
| C2 | 45 maps, 20 realms (10.2.2a) | 22 realms, 47 maps excluding variations; Haddonfield is still listed as a realm with 1 map on the wiki page; "The Subdivisions" (Hartshorne Mall) is live; one more realm + map announced ("All-Kill: Comeback"). | V - wiki Realms |
| C3 | FOV is read from the ini and treated as the survivor's horizontal FOV (95) | The only FOV slider BHVR shipped (7.5.0, 30 Jan 2024) is 87 (default) to 103 degrees and applies to **first-person killers** only (not Chucky, not survivors). No later patch page I read (8.1, 8.6, 9.0, 9.3, 10.0-10.3) adds a survivor FOV option. The ini key `FieldOfView` the app reads is therefore very probably the KILLER slider, and the agreement "setting 95 vs measured hfov 90-99" may be a coincidence. See 6.12. | V for the slider (eip.gg 30 Jan 2024); the conclusion about the ini key is my inference (U) |
| C4 | "Unverified: generators spawn at least 16 m apart" | Still unverified: the wiki Generators page (first 100k chars + change log) gives no spacing rule; the forum thread would not load. | U |
| C5 | Hatch as a possible future landmark | Since 5.3.0 the hatch is invisible to everyone until one survivor is left. Its spot is fixed at map generation, but nobody can perceive it earlier. | V - wiki Hatch |
| C6 | Windows of Opportunity (not mentioned) | Reworked in 10.2.0 (6 Oct 2026): windows only, within 24 m; pallets moved to Dark Sense / Five Moves Ahead. Any aura detector tuned on older footage is stale. | V - wiki Patch 10.2.x |
| C7 | (new) | 10.0.0 (16 Jun 2026) added colour customisation for more aura types, including **Hatch** and **Exit Gate Switches**. An aura detector must not hard-code a colour. | V - wiki Patch 10.0.x |
| C8 | (new) | 9.3.0 (25 Nov 2025) reworked Autohaven lighting, hue and fog; 9.3.0 / 9.3.2 re-randomised pallets on many realms. Appearance models learned from older footage are stale there. | V - wiki Patch 9.3.0 |

---

## 1. Map generation

| # | Rule / number | Source, patch / date | Conf. | Localizer use | Fair play |
|---|---|---|---|---|---|
| 1.1 | Trial grounds are built from tiles "placed semi-procedurally between different Trials on the same Map"; "minor tiles can be placed and rotated randomly", major tiles with large structures "tend to remain in the same location". | wiki Realms, V | high | Prior: landmark tiles have a per-map position distribution that is narrow but NOT a point (see 1.6). Learn it per map from placed routes. | OK-pub |
| 1.2 | Tile sizes: 16x16, 16x32 or 32x32 m. Community area unit: 8x8 m "square tile" = one outer-wall segment. | wiki Realms, wiki Distances (page of 16 Mar 2024), V | high | Constraint: every structure origin sits on an 8 m (really 16 m) lattice. Snap learned spots to the lattice of their tile once the map frame is fixed. | OK-pub |
| 1.3 | Outer wall: post centre to post centre "exactly 8 metres"; some maps (The Pale Rose) have 16 m double sections. Indoor maps have no visible outer wall. | wiki Distances / Realms, V | high | Ruler (already used). New use: counting posts while running along a wall measures distance independently of the speed model. | OK |
| 1.4 | INFERENCE: square tiles on a lattice can only be turned in 90-degree steps, so long walls (outer wall, shack, main buildings, maze-tile walls) are parallel to the two map axes. A wall direction seen on screen gives the camera yaw **modulo 90 degrees**. | my inference from 1.1-1.3; U (no page states the rotation step; diagonal walls and rocks exist inside tiles) | medium | Likelihood on heading ("Manhattan frame"): vanishing points of straight wall tops / the outer wall. Repairs every heading jump under 45 degrees - exactly the failure the heading audit found. Needs a bench row for false LOCKED. | OK |
| 1.5 | Recurring structures "on most if not all maps": Basement, Killer Shack, Hills, Maze Tiles; each realm has its own landmark buildings; maps of one realm share assets, fog, sky colour and palette. | wiki Realms, wiki Structures (26 Apr 2023), V | high | Realm = one appearance model for sky / fog / wall texture; landmark building = the per-map discriminator. | OK-pub |
| 1.6 | Main buildings are NOT strictly fixed everywhere: 9.3.0 "Adjusted the spawn logic of certain structures (i.e. the main building in Disturbed Ward; the piers in Backwater Swamp)"; on Crotus Prenn the main building "could spawn near maze tiles". | wiki Patch 9.3.0 (live 25 Nov 2025), V | high | Keep `fixed: false` for main buildings until two placed trials agree; the layout diagrams give one possible layout only (already the repo's stance). | OK-pub |
| 1.7 | Maze tiles "always spawn in the same general location of a Map, however, the chosen iteration may change between Trials"; "can be used as landmarks for orientation". Types: L-T walls, pallet gym, jungle gym (long / short wall), 4-lane, debris pile, locker gym, labyrinth, variant gym; realm-exclusive sets listed on the page. Each: at least one locker, possibly chest / hook / totem, most can hold a generator. | wiki Maze_Tiles (latest change-log entry 6.7.0), V | high | Prior: "a maze tile is here" is stable per map even when its shape is not. A generator repaired between jungle-gym walls is weak evidence for a maze-tile slot. Sizes in metres are not on the page. | OK-pub |
| 1.8 | Killer Shack: one-storey building with a window and two doorways, one holding a pallet; 2 lockers on the ground floor (+6 below if the basement is under it); may hold a generator, chest, totem, the basement stairs. NO shack on: Lampkin Lane, Treatment Theatre, The Game, The Underground Complex, Midwich, RPD, Nostromo Wreckage. Each realm has its own look (Dead Dawg: with a breakable wall). Position / rotation rule: not on the page. | wiki Killer_Shack, V | high | Unique, recognisable object, one per map: a sighting or "I am inside" (window + pallet doorway geometry) is a landmark fix once its slot is learned. Footprint is commonly said to be one 16x16 tile (U). | OK |
| 1.9 | Basement: under the Killer Shack or the landmark building (offerings Bloodied / Torn Blueprint: +100 % likelihood for shack / landmark); that there is exactly one per trial is general knowledge, the page only calls it "a special location in every Map" (U). Contents: 4 indestructible hooks on one post, always a chest, 6 lockers (6.4.0), one entrance. Wreckers' Yard and Rotten Fields: always under the shack (no other landmark). Coal Tower: stairs "potentially" on the lower floor of the tower. | wiki Basement, Killer_Shack, Offerings, Coal_Tower, V | high | Being hooked in the basement (4 hooks on one post is unmistakable) pins the player to one of at most two known places: shack or main building. On Wreckers' Yard / Rotten Fields to exactly the shack. | OK (own hook) |
| 1.10 | Map pages list landmark-internal fixed spots, e.g. Coal Tower: "The Warehouse contains a Generator on the Upper Floor"; Dead Dawg Saloon: generator on the saloon's upper porch, generator next to the hanged man at the gallows, water-tower generator in one of two spots, gallows "near the Saloon, the Killer Shack, and the town entrance". | wiki Coal_Tower, Dead_Dawg_Saloon (both 16 Nov 2026), V | high | Cheap data: one pass over the 47 map pages yields a list of "generator spot that exists in every trial" per map (the spot may be empty in a trial; a repair THERE is still a unique landmark). Whether such a spot is always filled is not stated. | OK-pub |
| 1.11 | Variations: see C1. Sizes: Coal Tower I 132 tiles (8 448 m2), II 136, 2v8 180; Dead Dawg I 136, 2v8 180. | wiki map pages, V | high | In custom games check the outline against variant II before trusting the map file. | OK-pub |
| 1.12 | 8.1.0 (16 Jul 2024) added maze-tile variations to Coldwind; 8.1.1a fixed "a desync between the map tiles generated on the server and what players see". | wiki Patch 8.1.0, V | high | Reminder that tile pools change with patches: store the patch with every learned spot. | - |
| 1.13 | Filler tiles and border tiles: no documented rule found (searches returned only player opinion). | - | - | Nothing to use. | - |

## 2. Spawn rules

| # | Rule / number | Source, patch / date | Conf. | Localizer use | Fair play |
|---|---|---|---|---|---|
| 2.1 | "Survivors now spawn within 12m of each other by default, when possible" and "on the same floor as each other by default, when possible". | wiki Patch 9.0.0, PTB 27 May 2025 and LIVE 17 Jun 2025, V | high | Spawn groups, not four spread spawns: fewer distinct start areas per map. No absolute position by itself. | OK |
| 2.2 | Offerings: Shroud of Separation (survivor) "All Survivors start the Trial separated from one another"; Shroud of Union "You start the Trial together with someone else"; Vigo's Shroud "Causes you to spawn as far away from the Killer as possible"; killer's Shroud of Vanishing nullifies survivor spawn offerings. Non-secret offerings are shown to everyone on the offering screen before loading; secret ones are not. | wiki Patch 9.0.0, wiki Offerings, V | high | If the offering screen is ever read: a visible Shroud of Separation widens the start prior. Otherwise ignore. | OK (shown on screen) |
| 2.3 | 2.3.0 (2018): spawn rules adjusted "to reduce the possibility for Survivors to spawn next to a Killer". | search snippet of the 2.3.0 notes, U | medium | None for self-localization. Inferring the killer's start from one's own spawn = **EXCLUDE** (killer position). | EXCLUDE as a display |
| 2.4 | Where on a tile survivors spawn, and distance to the nearest generator: NOT documented in anything I could load. A fixed bug mentions "a survivor spawner was misplaced" (8.1.0), i.e. spawn points are authored objects on tiles. | wiki Patch 8.1.0, V (existence of spawners only) | medium | Learn a per-map start prior from the first pose of every placed route; authored spawners mean it will be a small discrete set. This is the cheapest strong prior available for t = 0. | OK |
| 2.5 | Generators: 7 per 1v4 trial "in predetermined locations", more locations than generators; 5 to repair; custom games: survivors + 3 spawn, survivors + 1 to repair; 2v8: 13 / 8. 90 charges, 1 c/s; each extra repairer -15 % efficiency. | wiki Generators, V | high | Already used. In the owner's solo custom games the count is 4 spawned / 2 needed - a learner must not assume 7. | OK-pub |
| 2.6 | Generator spacing rule: none documented (C4). Mast height depends on the ceiling: tall / medium masts outdoors, short in low rooms; some indoor generators have no mast; generators inside large landmark buildings are usually yellow, have no lamps of their own and power the building's lights. | wiki Generators (text + trivia), V | high | Mast type seen = indoor / outdoor class of the spot (weak likelihood). | OK |
| 2.7 | Hooks: "several" per map plus 4 basement hooks; count once based on tiles / 3 (2.0.0), since 2.5.0 a per-map minimum and maximum; regular hooks at least 16 m from the basement hooks; a minimum hook-to-hook distance exists and is relaxed if the map's minimum count is not reached. The default distance is not stated; offerings change it by -1.5 / -2.5 / -3.5 m (Mouldy / Rotten / Putrid Oak) and +1 m (Petrified Oak). | wiki Hooks, wiki Offerings, V | high | Hook spots are objects placed at generation and stay all trial. No usable spacing number. | OK-pub |
| 2.8 | A hook broken by a sacrifice respawns after 60 s (8.1.0, 16 Jul 2024; before: gone for the trial). Sabotaged hooks return after 30 s. | wiki Hooks, Patch 8.1.0, V | high | A hook is a PERMANENT landmark within a trial: a learned "hook" spot kind never has to be retired mid-trial. | OK |
| 2.9 | Exit gates: 2 per regular map (3 in 2v8), "located randomly in the outer border wall"; indoor maps: the equivalent border spots. Opening 20 s; progress is kept when interrupted; the switch has three red lights at 25 / 50 / 75 % that blink continuously since 9.0.0; a buzzer in the last quarter. "Patch 8.1.0: Updated the placement of the Exit Gates" - no numbers published. | wiki Exit_Gates, Patch 8.1.0, V | high | Position constraint "on the outline" (already used). The three switch lights give opening progress visually = a language-free confirmation of the gate-opening inference in MAP_DETECTION.md. | OK |
| 2.10 | Minimum gate separation / relation to shack or main building: NOT documented. Community threads only complain that gates can be on adjacent walls; one fix stopped a gate "spawning behind the main building" on Eyrie of Crows (6.5.0, snippet). | search snippets, U | low | No prior beyond "on the outline". Learn gate slots per map (they are a discrete set per outline). | OK-pub |
| 2.11 | Hatch: location "pre-determined by the Map Generator", invisible until one survivor is left, then visible and open; offerings put it near the shack / landmark; closing it starts the collapse. | wiki Hatch (5.3.0; latest entry 8.1.0), V | high | Usable only after the player has SEEN it as last survivor. A hatch marker before that = **EXCLUDE**. | EXCLUDE until seen |
| 2.12 | Totems: 5 per trial "in random locations, usually hidden against environmental objects"; cleansing 14 s; a boon totem is audible within its 24 m range; a destroyed hex gives a map-wide thunderclap. 9.3.0 fixed a Dead Dawg totem that "was guaranteed to spawn in the same place". | wiki Totems, Patch 9.3.0, V | high | A cleanse the player performs is a landmark for later trials only weakly (spots vary). Showing unseen totems = **EXCLUDE**. | EXCLUDE unless seen |
| 2.13 | Chests: 3 by default (2 at random predetermined spots + 1 ALWAYS in the basement); minimum 48 m between chests (2.5.0); unlock 8 s (8.4.0); chest noises audible within 20 m; coins change the count (-2 ... +2). | wiki Chests (latest entry 8.4.2), V | high | Two chests searched by the player are at least 48 m apart: a scale / consistency check on a dead-reckoned route. | OK |
| 2.14 | Pallets spawn at least 14, 16, 18 or 20 m apart (per-map value; Midwich excepted). | wiki Pallets, V | medium | Weak consistency check between pallets the player dropped. | OK |
| 2.15 | Lockers: 2 in the shack, 6 in the basement, at least 1 per maze tile; killers search 2.33 s. | wiki Killer_Shack, Basement, Maze_Tiles, Lockers, V | high | None direct. | OK |
| 2.16 | Scourge hooks: "4 random hooks become Scourge Hooks" (Monstrous Shrine: the basement hooks). The Hooks page gives their aura colours (white for the killer; red for survivors, yellow with Saboteur); WHEN a survivor is shown them was not in the part read (U). | wiki Patch 10.2.x, wiki Hooks, V for the count and colours | low | If they are ever on the player's screen: up to 4 simultaneous bearings to fixed hooks - optional evidence. | OK (only if on screen) |

## 3. What a survivor is SHOWN with position / direction content

### 3a. Base kit

| # | Rule / number | Source, patch / date | Conf. | Localizer use | Fair play |
|---|---|---|---|---|---|
| 3.1 | When the gates are powered, the auras of BOTH exit-gate switches are revealed to all players: permanently to the killer, to survivors for 12 s (was 7 s; changed in 8.6.0, 2 Apr 2025). Aura colour is customisable since 10.0.0. | wiki Exit_Gates, Patch 8.6.0 (PTB wording "notifications are visible for 12 seconds"), Patch 10.0.x, V | high | The single best free measurement in the game: two objects known to lie ON THE OUTLINE, seen through walls at one instant. Each gives a bearing (pixel x through the FOV) and a rough range (apparent size of the switch); the angle between the two is independent of the heading error. Trigger time is already known (HUD "gates powered"). After this the gates are "seen" and may be pinned. | OK |
| 3.2 | Dying survivors "can see the Auras of their teammates and vice versa"; no range given. Colour key: red = dying survivor and hatch; yellow = other survivors. | wiki Health_States, wiki Auras, V | high | Bearing to a teammate: a moving target, no map constraint. Useful only as "there is walkable ground there". | OK |
| 3.3 | A hooked survivor's aura is shown to all other survivors, map-wide. | general game knowledge; the Hooks / Hooking / Auras pages I read do not state it. U | high (as knowledge) | Bearing + rough range to a HOOK (fixed object). When the player then walks there and unhooks (action label already read), the same hook becomes a pinned spot: bearing at t1 + position at t2 = a two-point check of heading and scale over that stretch. | OK |
| 3.4 | Generator auras: killers see every unfinished generator at all times; survivors "cannot see generator auras without Maps or specific Perks". | wiki Generators, V | high | Nothing base kit. Never draw generators the player has not seen. | EXCLUDE (killer's view) |
| 3.5 | Loud Noise Notifications (the "bubble", with red arrows when off screen) alert the KILLER: generator completed, failed skill check, rushed vault / locker (48 m), pallet drop (48 m), hook rescue ... Survivors get one only "in rare situations" (the Onryo's correct TV). | wiki Loud_Noise_Notifications (page of 19 May 2026), V | high | No survivor-side direction cue on generator completion. Do not look for one. | n/a |
| 3.6 | Completed generator: "the lights attached to it turn on and illuminate the immediate area"; unfinished ones blink / flicker; regressing ones emit reddish-white sparks; since 9.2.0 red generators have a glowing orange ring where each piston enters the block, "to spot these Generators from a distance" (undocumented change). Visibility distance: not stated. | wiki Generators, V | high | A steady lit mast = "a finished generator in this direction": bearing to a spot the player may already have pinned. Detectable as a stable bright blob above the wall line that stays put in azimuth (the sky-compass test in MAP_DETECTION.md found exactly these as "moon candidates"). | OK |
| 3.7 | Exit-gate switch lights: 3 red lights, blinking since 9.0.0 (17 Jun 2025). Dead Dawg Saloon: both gates have chimneys and "black smoke starts coming out of them once the Exit Gates are powered". | wiki Exit_Gates, Dead_Dawg_Saloon, V | high | Per-map far cue to a gate after power-up. | OK |
| 3.8 | Endgame Collapse: starts when a gate is opened or the hatch closed; 2 min timer at the top of the screen, half speed while anyone is dying / hooked (max 4 min); a bell at each quarter; remaining generators are blocked. Whether gate auras are shown again: not stated. | wiki Endgame_Collapse (2.7.0), V | high | Time bound only: escape within the timer gives a maximum path length from the last fix to the gate. | OK |
| 3.9 | Visual Terror Radius: heart in the chest synced to the heartbeat; when the chest is off screen "a heart HUD overlay appears in the centre of the screen"; lullaby = swirling red haze with no distance scaling; visible inside a locker. | wiki Terror_Radius, V | high | Distance band to the killer, no direction. Not self-localization. | OK (band only) |
| 3.10 | Scratch marks: seen by the killer "at all times"; survivors cannot see their own (perk Fixated) or others' (Inner Focus). Last 10 s. | wiki Scratch_Marks, V | high | Nothing for the survivor. | n/a |
| 3.11 | Crows: perched on objects or the ground; fly off when a player is within 4 m (checked every 0.5 s, always within 0.6 m), return after 15 s. Idle crows above an inactive survivor after 80 / 100 / 120 s (9.3.0). Fixed perch spots per tile: not stated. | wiki Crows (latest entry 9.3.0), V | high | None reliable. | OK |
| 3.12 | HUD changes that touch readers: hook timer split into two bars (10.1.0, 25 Aug 2026); the self-unhook "Resolve Bar is now visible to other Survivors while hooked" (9.3.0); Intent System (10.2.0, 6 Oct 2026): 8 predefined messages "shown to all Survivors, next to their information on the left side of the screen"; a Killer Power tab in Match Details (F1) after any chase or lost health state (10.0.0); "widgets in the player list" improved (10.3.x). | wiki patch pages, V | high | No position content. But: new text and widgets appear in the portrait column - re-check the portrait / status readers and the never-OCR region against 10.2+ footage. Intent messages are predefined game text, not names. | OK |
| 3.13 | Dying state (9.2.0): recovery is automatic while stationary (95 % in 30.4 s), bleed-out 240 s. | wiki Health_States, V | high | A RECOVER bar no longer proves a held button. | OK |

### 3b. Perks and items (optional evidence, only when on the player's own screen)

| # | Perk / item | What it shows | Source | Use |
|---|---|---|---|---|
| 3.20 | Windows of Opportunity (10.2.0) | Auras of windows within 24 m (pallets and breakable walls no longer) | wiki Patch 10.2.x, V | Dense local structure through walls: on a map with known window positions a strong fix; on outline-only maps a place fingerprint ("I stood here before"). |
| 3.21 | Dark Sense (10.2.0) | After a generator is done, when the killer comes within 20 m: for 13/14/15 s pallets and windows within 24 m, other survivors, the killer | wiki Patch 10.2.x, V | As 3.20, short. The killer's aura is on the player's screen, but drawing it on the map is outside docs/FAIR_PLAY.md's table: ask before using. |
| 3.22 | Five Moves Ahead (10.2.0) | In the terror radius or in chase: the 5 closest pallets | wiki Patch 10.2.x, V | Local fingerprint. |
| 3.23 | Kindred (10.2.0) | While anyone is hooked: other survivors' auras; the killer within 14/15/16 m of the hook | wiki Patch 10.2.x, V | Teammate bearings only. |
| 3.24 | Bond | Other survivors within 20/28/36 m | wiki Auras, V | Teammate bearings only. |
| 3.25 | Wake Up! (10.2.0) | Exit-gate switch auras once all generators are done (not limited to 12 s) | wiki Patch 10.2.x, V | Extends 3.1 to the whole end game. |
| 3.26 | Maps (item) | Channelled beam that "reveals Generators in red"; pallets and windows within 24 / 32 / 40 / 48 m for 10-14 s | wiki Auras (items), V | Bearings to generators = the strongest optional evidence on maps with learned generator spots. |
| 3.27 | Toolbox line in 10.3.0 / Deja Vu | "you see the Auras of the 3 Generators closest to each other" (10.3.0 text; attribution to the toolbox is the fetcher's, Deja Vu's current text was not in the parts read) | wiki Patch 10.3.x, V for the sentence, U for which unlockable | Three bearings to fixed generator spots. |
| 3.28 | Keys | Other survivors within 48 / 56 / 64 m for 8-10 s | wiki Auras (items), V | Teammates only. |
| 3.29 | Small Game, Boon: Illumination, Plunderer's Instinct, Better Together, Left Behind (hatch within 24/28/32 m), Clairvoyance (hatch within 64 m) | Totems within 10-12 m; chests and generators inside a boon; chests and items; the generator being repaired; the hatch | wiki Patch 10.2.x, wiki Hatch, V | Bearings to fixed objects when present. |

Rule for all of 3b: use an aura only while it is on screen, as a measurement of the PLAYER's pose. Pinning a
generator, hook, gate, chest or totem whose aura was shown is "seen by the player" (allowed). Keeping a
teammate's or the killer's position on the pane after the aura ended is not.

## 4. What is HEARD

| # | Rule / number | Source, patch / date | Conf. | Localizer use | Fair play |
|---|---|---|---|---|---|
| 4.1 | "The default range of Repair noises is 20 metres" (Technician trivia); Technician shortens it by 16 m since 10.1.0 (was 8 m). This is the noise of the repair ACTION. | wiki Technician, Patch 10.1.x (25 Aug 2026), V | high | Hearing repair noises that are not the player's own = a teammate on a generator within 20 m: a proximity likelihood to a generator spot. | OK |
| 4.2 | Audible range and falloff of the generator ENGINE (pistons, louder with progress) and of a finished generator: no published number found. The "8-16 m" in the brief could not be confirmed. | - , U | - | Must be measured on recordings: loudness of the engine band vs dead-reckoned distance to a pinned generator. | OK |
| 4.3 | Chest noises: audible within 20 m. Boon totem drone: within its 24 m range. | wiki Chests, wiki Totems, V | high | Proximity likelihoods to fixed objects. | OK |
| 4.4 | Map-wide cues with no position: exit gates powered ("map-wide audio cue"), hex totem destroyed (thunderclap), Endgame bell per quarter; The Pale Rose: completing the paddle-steamer generator sounds a fog horn "heard across the entire map". | wiki Exit_Gates, Totems, Endgame_Collapse, Generators trivia, V | high | Event timing only. The fog horn tells every survivor WHICH generator was just finished (a fixed, known one) - not where the listener is. | OK |
| 4.5 | Hatch: once open "its location can also be tracked via an audio cue when one is close-by"; no range in metres. | wiki Hatch, V | high | Last-survivor only; range to be measured. | OK |
| 4.6 | Terror radius: 32 m (4.6 m/s killers), 24 m (4.4 m/s), 40 m for Hillbilly, Blight, Mastermind, Ghoul, Legion in Frenzy, Krasue in head mode; Huntress 20 m; Shape 0 / 16 / 32 m; Victor 12 / 14 / 18 m. Three equal-width bands = layers 1-3; in a chase layer 4 replaces layer 3. | wiki Terror_Radius (latest change-log entry 9.2.3), V | high | Killer distance band (already used). Not self-localization. | OK (band only) |
| 4.7 | Lullabies: Huntress 45 m, Trickster 44 m ("distance-based"), Onryo 24 m ("directional"); lullabies are "usually non-directional". | wiki Terror_Radius, V | high | Extends the band reader per killer once the killer is known to the player. | OK |
| 4.8 | Hook: hooking 1.5 s, unhook 1 s; stages 70 s + 70 s (8.2.0). The hook scream and its range: not on the pages read. | wiki Hooks / Hooking, V; scream U | high / low | Timing template for the hook cue the audio lane already learns. | OK |
| 4.9 | Sounds with a KILLER-side range (not heard as such by survivors): rushed vault / locker and pallet drop notifications 48 m, failed heal 64 m. | wiki Loud_Noise_Notifications, V | high | None. | n/a |
| 4.10 | Stereo / headphone / 3D-audio options of the game, and which cues are positional: nothing citable found (the one article read is an equaliser advert: generator sounds emphasised at 2.5 / 3.5 / 5 kHz, hatch helped by cutting 35 and 300 Hz). | steelseries.com blog, 29 Jul 2024, V (weak source) | low | Direction of arrival from the stereo loopback (level and time difference between channels) must be established empirically: pan of the generator band vs camera yaw while circling a pinned generator. | OK |

## 5. Sky and far scenery as a compass; fog and lighting

| # | Finding | Source | Conf. | Use |
|---|---|---|---|---|
| 5.1 | No source documents the bearing of the moon, sun or any backdrop relative to a map's layout. The wiki Moonlight page only says the Entity's moon is "tilted to the left" and "approximately 2 times bigger" than ours; moonlight offerings were retired in 2.3.0 and lighting is set per map by the developers. | wiki Moonlight, V | high (that nothing is documented) | - |
| 5.2 | INFERENCE: a map is one level whose landmark tiles stay put (1.1); sky dome, backdrop meshes and the one directional light are level objects, so they should keep their bearing to the map frame in every trial. The same would hold for the direction of cast SHADOWS. | my inference, U | medium | Test exactly as MAP_DETECTION.md "Sky compass" did, but with (a) the azimuth of the brightest sky sector on maps with a low sun and (b) shadow direction on the ground. One learn session per map decides. |
| 5.3 | Dead Dawg Saloon is set at dusk: "the sunset is visible", "one of few Maps where stars can be seen", "canyons and mountains are visible beyond the outskirts"; its water tower and windmill are "visible across the map". | wiki Dead_Dawg_Saloon (16 Nov 2026), V | high | Best first candidate for a sky compass (a sunset is a strong azimuthal brightness gradient) and for a tall-landmark bearing. |
| 5.4 | An old fan map guide draws north "in the direction where ... I saw the moon" - one mapper's convention, pre-rework. | aamecs guide via search snippet, U | low | Hints that a visible moon had a usable bearing then; nothing more. |
| 5.5 | The repo's own test (five maps: Azarov's, Ormond Lake Mine, Freddy Fazbear's, Father Campbell's, Mother's Dwelling) found no disc and no usable glow. Untested candidates with a distinct sky: Dead Dawg (5.3), Eyrie of Crows / Dead Sands (daylight), Coldwind (low sun since its rework), The Decimated Borgo (red sky), Toba Landing / Nostromo (alien sky). | docs/MAP_DETECTION.md; candidates are U | low | Order the owner's next learn sessions by this list if a compass is wanted. |
| 5.6 | Fog ("Dark Mist") "has been toned down severely with the graphical reworks of Maps"; Reagent offerings still exist (-50 % ... +75 % thickness, secret offerings). No visibility distance in metres is published for any realm. | wiki Dark_Mist (16 Nov 2026), wiki Offerings, V | high | Visibility range must be learned per realm; a Murky Reagent trial is an outlier that should not train appearance models. |
| 5.7 | 9.3.0 (25 Nov 2025): Autohaven "excessive darkness" fixed - fog added, textures recalibrated, lighting and hue reworked. | wiki Patch 9.3.0, V | high | Realm appearance is patch-dependent: version every learned appearance model. |
| 5.8 | Tall main buildings as bearing landmarks (Coal Tower, the saloon's water tower, and by extension other towers / temples): only the Dead Dawg statement is documented. | 5.3 V; generalisation U | medium | A recognised silhouette above the wall line = bearing to a known tile once the main building is placed. Needs per-map harvesting like the gate appearance learner. |

## 6. Movement and camera

| # | Rule / number | Source, patch / date | Conf. | Localizer use | Fair play |
|---|---|---|---|---|---|
| 6.1 | Base table (as in docs/RESEARCH.md) confirmed: run 4.0, walk 2.26, crouch 1.13, crawl 0.7 -> 1.05 m/s (rises with time in the dying state), on-hit sprint 6.6 m/s for 1.8 s, acceleration 10 m/s2. Injured = same speeds as healthy. | wiki Movement_Speeds (change-log index up to 9.6.0), V | high | - | OK |
| 6.2 | Fall stagger: none up to 1.25 m; 0.5 s at just over 1.25 m rising linearly to 2.0 s at 5 m and above; speed 0 during the stagger, returning linearly after the first 25 %. | wiki Movement_Speeds, V | high | Motion model: after a drop detected from the picture (or a map drop edge) insert the pause instead of integrating W at 4 m/s (up to 8 m of error per drop). | OK |
| 6.3 | Window vaults: fast 0.5 s (needs a straight run of at least 2.5 m; momentum kept), medium 0.9 s (momentum reset to 0), slow 1.5 s (from a walk; silent). The Entity blocks a window for 30 s after the third vault in one chase, for that survivor. Distance covered by a vault: not stated. | wiki Vaulting (latest entry 2.5.0), V | high | Motion model: a vault is a fixed-duration, fixed-displacement event straight across a wall line; and a vault is itself evidence of a window or pallet at that point. | OK |
| 6.4 | Pallets: fast vault 1.1 s, slow vault 2 s; stun 2 s; killer break 2.34 s. Drop duration: not stated. | wiki Pallets, V | high | As 6.3. A dropped pallet is a persistent landmark the player created. | OK |
| 6.5 | Haste +50 % (6.0 m/s; on-hit sprint 8.6 m/s) for Sprint Burst, Lithe, Balanced Landing, Adrenaline; durations not in the part read (commonly 3 s, 5 s for Adrenaline: U). Others: Hope +5 %, Made for This +1/2/3 %, Blood Pact +5-7 %, Urban Evasion crouch +90-100 %, Fixated walk +10-20 %. | wiki Movement_Speeds, V (durations U) | high | The player's own build is known to the player: let the dashboard take the exhaustion perk, or detect the status icon, and switch the speed for the burst. Uncorrected, one Sprint Burst is a 6 m error. | OK |
| 6.6 | Base-kit unhook protection: "Anytime a Survivor is unhooked, they gain Endurance and 10% Haste for 10s" (was 15 s) plus Elusive for 10 s, not once all generators are powered. | wiki Patch 10.1.x (25 Aug 2026), V | high | Motion model: 4.4 m/s for 10 s after the own unhook (already a detected event): 4 m otherwise lost. | OK |
| 6.7 | Hindered sources are killer-specific (-3 % ... -50 %; e.g. Clown tonic -14 %, turret carry -35 %). | wiki Movement_Speeds, V | high | Inflate speed uncertainty when a Hindered icon is on the HUD. | OK |
| 6.8 | Being carried: the killer moves at 3.68 m/s (92 % of 4.0); wiggle-out after 16 s of wiggling; hooking takes 1.5 s. | wiki Movement_Speeds, wiki Hooks / Hooking, V | high | CONSTRAINT: the hook lies within 3.68 m/s x carry time of the place the player went down (at most about 60 m of path, usually far less). Replaces "position lost during a carry" by a disc of known radius - no new detector needed (downed / carried / hooked are already read). | OK |
| 6.9 | Timed stationary actions: repair 90 charges, totem 14 s, chest 8 s, gate 20 s, unhook 1 s, self-unhook attempt 1.5 s, mend / heal by label. | wiki pages above, V | high | Zero-velocity windows (already used for repairs); extends to chest, totem, gate. | OK |
| 6.10 | Camera in special states: carried - the view follows the killer (the repo's heading audit measured +139 / +165 deg with zero mouse counts); intro fly-by - not the player's camera; locker - "Survivor's camera ... stutter and re-align when fast exiting a locker" was a fixed bug (8.6.0), i.e. the game re-aligns the camera on a locker exit; hooked, healing, repairing - free orbit (U). Orbit radius and camera-collision rule: no source found. | wiki Patch 8.6.0 V; repo docs; rest U | medium | Treat every locker exit, carry, hook and intro as a heading-reset boundary: carry the heading across it only through a picture-based check (1.4). | OK |
| 6.11 | 9.0.1 fixed "the camera clips inside The Houndmaster during spawn" on Withered Isle; BHVR (21 Nov 2023) on third-person cameras gives no numbers. | wiki Patch 9.0.0; deadbydaylight.com news, V | high | None. | - |
| 6.12 | FOV: the slider is 87 (default) - 103 degrees for first-person killers only (7.5.0, 30 Jan 2024; initially in the Beta tab). No survivor FOV option in any patch page read. A 2019 forum snippet puts the survivor view at "approximately 100" degrees (U). | eip.gg 30 Jan 2024, V; forum U | high for the slider | CHECK BEFORE ANYTHING ELSE that uses a bearing: move the slider to 87, then 103, record a survivor trial each, and re-run the focal-length fit. If the fitted hfov does not move, hard-code the measured survivor value and stop reading the ini key for survivors. Every aura / landmark bearing in sections 3 and 5 scales with this number. | OK |

## 7. Typical start-of-trial behaviour (weak priors only)

| # | Claim | Source | Conf. | Use |
|---|---|---|---|---|
| 7.1 | Guides advise hiding or looking around first, not rushing the nearest generator when it "sits alone in a corner"; break up a possible 3-gen; work central / clustered generators early. | eip.gg "Survivor 101" via search snippet, U | low | Prior on WHICH generator is first: not always the nearest. Keep the first-repair prior broad. |
| 7.2 | "Exits spawn at the edge of the map"; walking the perimeter finds one. | Steam discussion via search snippet, U | low | End-game motion prior: along the outline. Matches the owner's own "wall first" habit. |
| 7.3 | "Some maps contain a central room or building in which a generator is guaranteed to spawn." | Scribd guide via snippet, U; consistent with 1.10 (V) | medium | Supports 1.10. |
| 7.4 | Corrupt Intervention blocks "the 3 gens furthest from the killer" at the start. | eip.gg via snippet, U | medium | A blocked generator seen at the start says where the killer began: **EXCLUDE** from any display or inference about the killer. |
| 7.5 | Since 9.0.0 the four survivors start within 12 m (2.1), so the first seconds usually show teammates on screen and the group splits toward different generators. | 2.1 V; behaviour U | low | None beyond 2.4. |

---

## Things that must be excluded (summary)

1. Killer-side auras and notifications (all unfinished generators, hooks while carrying, noise bubbles): the
   survivor never sees them.
2. The hatch before the player is the last survivor; totems, chests, hooks and gates the player has neither
   seen nor been shown by an aura.
3. Any inference about where the killer is or started (spawn-distance rules, Vigo's Shroud, Corrupt
   Intervention, the terror radius beyond its band).
4. Teammates' or the killer's positions kept on the pane after their aura ended.
5. "Possible spots" from public map knowledge are allowed (FAIR_PLAY row 1) but must stay labelled as
   possible; a spot becomes "there is one" only through the player's own screen.

## The 12 most valuable pieces of evidence for self-localization, cheapest to detect first

| Rank | Evidence | Why it is worth it | What it costs to get | Basis |
|---|---|---|---|---|
| 1 | **Carry bound**: hook within 3.68 m/s x carry time of the down spot | Turns the worst blind stretch into a disc; no heading needed | Nothing new: downed / carried / hooked are read today | 6.8 V |
| 2 | **Speed-model events**: +10 % for 10 s after the own unhook, 6.6 m/s x 1.8 s when hit, fall stagger 0.5-2 s, vault 0.5 / 0.9 / 1.5 s, perk bursts at 6.0 m/s | Removes 4-8 m steps from dead reckoning per event | Own-status changes exist; stagger and vault need a small detector or the map's drop edges | 6.1-6.6 V |
| 3 | **Hooks as permanent landmarks** (own hook, own unhook actions; they respawn after 60 s) | 3-6 fixed points per trial; a learned "hook" spot kind works like learned generators | Events exist; needs the map-model field already proposed in LOCALIZATION.md item 7 | 2.7, 2.8 V |
| 4 | **Basement hook = shack or main building** (always the shack on Wreckers' Yard and Rotten Fields) | A fix to one of at most two places | Recognise "four hooks on one post" / stairs down, or simply learn it as a hook spot | 1.9 V |
| 5 | **Landmark-internal generator spots from the 47 wiki map pages** (Coal Tower upper floor, saloon porch, gallows ...) | Seeds each map with spots that exist in every trial, before any play | Reading and data entry only, no detector; labelled `possible`, public knowledge | 1.10 V |
| 6 | **Learned start prior per map** (survivors spawn as one group within 12 m, at authored spawners) | Fixes t = 0, where the filter is weakest | Falls out of every placed route; no detector | 2.1, 2.4 V / U |
| 7 | **Exit-gate switch auras for 12 s when the gates are powered** | Two points on the outline at once, through walls; their angular separation is heading-free | Aura blob detector triggered by an event already detected; colour is user-customisable since 10.0.0 | 3.1 V |
| 8 | **Hooked-teammate aura, then the unhook** | Bearing to a fixed object now, its position a few seconds later | Same aura detector as 7; U until seen on a recording | 3.3 U |
| 9 | **Wall directions as a compass modulo 90 degrees** (outer wall, shack, buildings, maze walls on the tile lattice) | The only continuous heading reference found; repairs the 10-25 degree jumps | Vanishing-point / line detector on 1280 px frames; needs its own false-LOCKED bench row; premise is an inference | 1.4 U |
| 10 | **Lit generators and tall landmarks as bearings** (finished-generator lamps, orange piston rings, the water tower, main-building silhouettes) | Bearings to objects already pinned, all trial long | Per-object appearance harvesting like the gate learner; the lamps already show up as "moon candidates" | 3.6, 5.3, 5.8 V / U |
| 11 | **Sound proximity**: someone else's repair noise within 20 m, chest noise 20 m, boon drone 24 m; engine loudness vs distance (to be measured) | Soft range rings around fixed objects | Audio lane; today every cue is withheld, so this waits for the detector bar | 4.1-4.3 V |
| 12 | **Perk and item auras when the owner runs them** (Windows of Opportunity 24 m, Maps beam to generators, Wake Up!, the 3-closest-generators aura) and a **sky / shadow compass on maps with a low sun** (Dead Dawg first) | Dense bearings, or a global heading, on the trials where they exist | Depends on the build; the compass needs one learn session per candidate map to test | 3.20-3.27, 5.2-5.5 V / U |

Before rank 7 and anything else that turns a pixel column into a bearing: settle 6.12 (is the ini FOV the
survivor's?).

## Sources loaded (all read 2026-12-14)

- https://deadbydaylight.wiki.gg/wiki/Realms (modified 10 Dec 2026)
- https://deadbydaylight.wiki.gg/wiki/Distances (modified 16 Mar 2024)
- https://deadbydaylight.wiki.gg/wiki/Maze_Tiles
- https://deadbydaylight.wiki.gg/wiki/Structures (modified 26 Apr 2023)
- https://deadbydaylight.wiki.gg/wiki/Killer_Shack
- https://deadbydaylight.wiki.gg/wiki/Basement
- https://deadbydaylight.wiki.gg/wiki/Coal_Tower (modified 16 Nov 2026)
- https://deadbydaylight.wiki.gg/wiki/Dead_Dawg_Saloon (modified 16 Nov 2026)
- https://deadbydaylight.wiki.gg/wiki/Generators (first 100k characters and the change log / trivia)
- https://deadbydaylight.wiki.gg/wiki/Exit_Gates
- https://deadbydaylight.wiki.gg/wiki/Hooks and https://deadbydaylight.wiki.gg/wiki/Hooking
- https://deadbydaylight.wiki.gg/wiki/Hatch
- https://deadbydaylight.wiki.gg/wiki/Totems
- https://deadbydaylight.wiki.gg/wiki/Chests
- https://deadbydaylight.wiki.gg/wiki/Pallets
- https://deadbydaylight.wiki.gg/wiki/Lockers
- https://deadbydaylight.wiki.gg/wiki/Crows
- https://deadbydaylight.wiki.gg/wiki/Offerings (characters 0-200k)
- https://deadbydaylight.wiki.gg/wiki/Auras (characters 0-200k)
- https://deadbydaylight.wiki.gg/wiki/Loud_Noise_Notifications (modified 19 May 2026)
- https://deadbydaylight.wiki.gg/wiki/Terror_Radius
- https://deadbydaylight.wiki.gg/wiki/Health_States
- https://deadbydaylight.wiki.gg/wiki/Endgame_Collapse
- https://deadbydaylight.wiki.gg/wiki/Scratch_Marks
- https://deadbydaylight.wiki.gg/wiki/Movement_Speeds
- https://deadbydaylight.wiki.gg/wiki/Vaulting
- https://deadbydaylight.wiki.gg/wiki/Technician
- https://deadbydaylight.wiki.gg/wiki/Moonlight
- https://deadbydaylight.wiki.gg/wiki/Dark_Mist (modified 16 Nov 2026)
- https://deadbydaylight.wiki.gg/wiki/Survivors (no usable content in the part read)
- Patch pages: https://deadbydaylight.wiki.gg/wiki/Patch_8.1.0 , /Patch_8.6.0 , /Patch_9.0.0 ,
  /Patch_9.3.0 , /Patch_10.0.2 , /Patch_10.1.0 , /Patch_10.2.2 , /Patch_10.3.2
- https://eip.gg/dbd/news/patch-7-5-0-alan-wake-available/ (30 Jan 2024)
- http://deadbydaylight.com/news/third-person-camera-chucky/ (21 Nov 2023)
- https://steelseries.com/en-au/blog/best-audio-settings-for-dead-by-daylight-1143 (29 Jul 2024)

Not loaded (claims from them are U): forums.bhvr.com threads 229361 (spawn locations), 385765 (repair-noise
range), kb article 427 (developer update January 2024), the 9.0.0 PTB notes thread;
deadbydaylight.fandom.com/wiki/Sub-Realms; ginx.tv (article gone); wiki Field_of_View (no such page).
