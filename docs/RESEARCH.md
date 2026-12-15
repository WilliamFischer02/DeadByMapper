# Research notes - what is known about DBD maps, signals and policy (Nov 2026)

Compiled 2026-11-08 for DeadByMapper v0.1. Everything here is paraphrased from public sources (list
at the bottom). **Re-verify after major patches.** Items marked *unverified* must be confirmed from the
user's own recordings before any code relies on them.

## 1. How DBD maps are built
- **Procedural, tile-based.** Maps are assembled from square/rectangular tiles that stay roughly in
  place but can rotate between trials. The wiki gives structure-tile footprints of 16x16, 16x32 and
  32x32 m. BHVR has said map generation follows rules (map shape, where unique buildings/landmarks go).
- **Maze tiles ("jungle gyms")** spawn in the same general area of a map each trial, but which
  iteration appears can change; most maze-tile types can hold a generator.
- **The game's own ruler:** one outer border-wall section, post centre to post centre, is exactly 8 m
  (some maps, e.g. The Pale Rose, use 16 m double sections). The community measures map area in
  8x8 m "square tiles"; the average map is about 144 of them. -> DeadByMapper's grid is 8 m and the
  map editor calibrates scale by clicking two border posts.
- **Indoor / multi-floor maps:** Treatment Theatre, The Game, Midwich, The Underground Complex and the
  three Raccoon City Police Station variants are indoor; several are multi-level. Hartshorne Mall (PTB
  10.3.0, expected 24 Nov 2026 with the Terrifier chapter) has two floors with drop-downs.

### Live map list (patch 10.2.2a, re-checked 2026-11-01) - 45 maps, 20 realms
Sizes in 8x8 m tiles (1v4; 2v8 in brackets where known). Shelter Woods and Azarov's 1v4 sizes are
inconsistent in the source. Full RPD is 2v8-only. Haddonfield (Lampkin Lane) left the pool in January
2026 (Halloween licence ended).

| Realm | Maps (tiles) |
|---|---|
| MacMillan Estate | Coal Tower 132 (180), Groaning Storehouse 156, Ironworks of Misery 160, Shelter Woods ? (180), Suffocation Pit 160 (184) |
| Autohaven Wreckers | Azarov's Resting Place ? (184), Blood Lodge 156, Gas Heaven 156 (184), Wreckers' Yard 144 (176), Wretched Shop 164 |
| Coldwind Farm | Fractured Cowshed 152, Rancid Abattoir 140 (192), Rotten Fields 160, The Thompson House 152 (180), Torment Creek 156 (180) |
| Crotus Prenn Asylum | Disturbed Ward 152 (188), Father Campbell's Chapel 140 (180) |
| Backwater Swamp | The Pale Rose 161, Grim Pantry 168 |
| Léry's Memorial Institute | Treatment Theatre 98 |
| Red Forest | Mother's Dwelling 152 (200), The Temple of Purgation 136 |
| Springwood | Badham Preschool 144 |
| Gideon Meat Plant | The Game 142 |
| Yamaoka Estate | Family Residence 156 (184), Sanctum of Wrath 156 (192) |
| Ormond | Mount Ormond Resort 156 (180), Ormond Lake Mine 132 |
| Hawkins National Laboratory | The Underground Complex 138 |
| Grave of Glenvale | Dead Dawg Saloon 136 (180) |
| Silent Hill | Midwich Elementary School 113.5 |
| Raccoon City | RPD (2v8 only), RPD East Wing, RPD West Wing - not measured |
| Forsaken Boneyard | Dead Sands 140, Eyrie of Crows 148 |
| Withered Isle | Garden of Joy 164, Greenville Square 160, Freddy Fazbear's Pizza 148, Fallen Refuge 128 |
| The Decimated Borgo | The Shattered Square 144, Forgotten Ruins 132 |
| Dvarka Deepwood | Toba Landing 136, Nostromo Wreckage 152 |
| Sleepless District | Trickster's Delusion - not measured yet |

All of these exist as files in `data/maps/` (names, realms, sizes, sources). **No public,
machine-readable source of generator/gate coordinates was found** - those must be authored
(docs/MAP_SPEC.md). Community map images exist (callout maps, overlay apps), but they are other
people's work: use them only as personal reference, never commit them.

### Overhead / outline sources surveyed (2026-11-09)
| Source | Coverage | What it is | Terms / robots | Used for |
|---|---|---|---|---|
| DBD Wiki map pages, "Map Layout" outline (`<Map>Outline.png`, 448x448) | every live map + Lampkin Lane; per variant (I/II/2v8) and per floor for indoor maps; none for Trickster's Delusion / Hartshorne Mall | rectilinear diagram on a 20 px/tile grid, every edge labelled "nT / m", tile area + m2 | page text CC BY-NC-SA 3.0; images are community diagrams of BHVR's game; robots.txt allows `/images/` for generic agents (disallows File:/Special: pages, api.php, wget/Scrapy, AI-training bots; Content-Signal use=reference) | dimensions + bounds (sourced), fallback overlay |
| DBD Wiki, official "AltMapOutline" (BHVR art from the Thai client, 688x688) | 22 maps | official schematic with main building, shack and exit-gate marks | BHVR copyright | personal reference only; often pre-rework |
| Hens' Callouts, hens333.com/callouts (images by Lethia) | 45 maps incl. variants II/III, RPD wings, Midwich (gif); no Hartshorne Mall | stylised outline, clock callouts 1-12, lettered landmark boxes, 2000x2200; several drawn turned 90/180 deg; Mother's Dwelling, Temple of Purgation, Torment Creek, Nostromo, Lampkin Lane and Treatment Theatre do not match the current wiki shape | no licence/terms published; robots.txt allows all, Crawl-delay 5 | overlay when it matches the wiki shape (32 maps) |
| No true orthographic in-game renders of whole maps were found (searches for overhead renders, tile atlases, Steam guides turned up only screenshots and ranked lists). | | | | |

Wiki tile areas confirmed for the stub sizes; they also gave the missing 1v4 sizes: Shelter Woods 176,
Azarov's Resting Place 176, Lampkin Lane 132 (pre-removal). Forgotten Ruins = 92 tiles surface + 40
tiles dungeon. The Game, Midwich, RPD and The Underground Complex have per-floor outlines only.
Several maps have layout variants (Coal Tower I/II, Groaning Storehouse I/II, Ironworks I/II, Shelter
Woods I/II, Suffocation Pit I/II, Family Residence I/II, Sanctum of Wrath I/II, Mount Ormond I/II/III,
Badham Preschool I-V) with different outlines; our map files describe variant I.

## 2. Objectives
- **Generators:** 7 spawn in a 1v4 trial, 5 must be repaired (2v8: 13 and 8; custom games scale
  down). Spawn spots are predetermined per map with more spots than generators, so a spot may or
  may not hold one in a given trial. Base repair is 90 charges (~90 s solo). Survivors do not see
  generator auras by default; completed generators show steady lights, incomplete ones flicker,
  regressing ones emit reddish sparks.
- *Unverified community claim:* generators spawn at least 16 m apart.
- **Exit gates:** two per trial (three in 2v8), on the map edge; indoor maps use predetermined gate
  spots; opening takes 20 s and starts the Endgame Collapse.
- **3-gen strategy:** a "3-gen" is three remaining generators close enough for the killer to
  patrol. Common advice: do central / clustered gens early, leave isolated edge gens for last.
  (So "near vs far" in this project means *distance between generators*, not distance to the exit
  gates.) -> `world/gen_strategy.py`.

## 3. Movement (datamined, DBD wiki "Movement Speeds")
| Survivor action | Speed |
|---|---|
| Running | 4.0 m/s (the 100 % reference) |
| Walking | 2.26 m/s |
| Crouching | 1.13 m/s |
| Crawling | 0.7 m/s initially, up to 1.05 m/s |
| On-hit sprint | 6.6 m/s for 1.8 s |
| Fast vault | +0.5 m/s during the animation |
| Acceleration | 10 m/s² (near-instant) |
Haste/hindered percentages apply to the base speed. Killers mostly move at 4.6 or 4.4 m/s.
Survivors move relative to the camera (third person) - see docs/LOCALIZATION.md.

## 4. Terror radius and heartbeat
- The terror radius has a heartbeat plus music layers. Layers 1-3 split the radius into **three
  equal-width distance bands** (far, middle, near third); during a chase, chase music replaces the
  near layer. -> the pane's killer ring is an annulus for the current third, centred on you (the
  heartbeat has no direction, so no fake direction is shown).
- Typical radius: 32 m for 4.6 m/s killers, 24 m for 4.4 m/s killers; Mastermind uses 40 m. Perks,
  add-ons, Undetectable and Oblivious change or remove it.
- **Visual Terror Radius** (Settings > Accessibility, off by default): a heart in the survivor's chest
  that beats in sync with the heartbeat, only when the radius is audible; lullabies show as a haze;
  colour-blind modes recolour it; an indicator appears if your character is off-screen. BHVR has said
  the option gives no competitive advantage over the audio. -> optional second source for the ring.
- *Unknown:* bpm or loudness per band. Must be measured (docs/AUDIO_HEARTBEAT.md).

## 5. Files the game writes (read-only use)
- **Log:** `%LOCALAPPDATA%\DeadByDaylight\Saved\Logs\DeadByDaylight.log`, a new file every launch;
  older runs are kept as backup logs. *Unverified:* which lines name the map at load. Earlier
  community tools that read the lobby log to reveal the killer were controversial, so DeadByMapper
  only uses log lines for information the player sees anyway (the map name).
- **Config:** DBD moved to Unreal Engine 5 in patch 7.7.0 (Apr 2024); a 2025 forum post places
  `Input.ini` under `...\Saved\Config\WindowsClient\` (older builds: `WindowsNoEditor`).
  GameUserSettings.ini holds graphics/control settings incl. mouse-sensitivity keys; DBD's sensitivity
  scaling does not follow stock UE4 maths, so we calibrate empirically.
- **On screen:** the trial starts with an introductory map-name text, and the pause menu shows the
  map name (BHVR bug report, Fallen Refuge, patch 9.2.0 PTB). A community overlay tool (dbd-overlay)
  detects the map by reading on-screen text and offers a manual mode via the TAB menu.

## 6. Controls
Left Shift sprints on PC by default; WASD and Left Ctrl (crouch) are standard. Other bindings vary and
players rebind them - DeadByMapper treats every binding as configurable (data/game/keybinds.default.json,
`verified: false`).

## 7. Policy and precedent (not legal advice)
- BHVR's ban policy lists using third-party software or tools to gain an unintended unfair advantage
  as a bannable offence (with an exception for communication apps).
- Players report a BHVR developer saying crosshair overlays are not bannable; Easy Anti-Cheat has
  banned players over an injected third-party chat plugin, and BHVR redirected appeals to EAC. Lesson:
  anything that touches the game process is dangerous; passive screen/audio observation is the
  pattern used by tolerated tools.
- **Precedents (all external, read-only):** `dbd-hook-counter` (C# WinForms + EmguCV, reads the HUD,
  transparent overlay, requires Windowed Fullscreen); `dbd-overlay` (screenshots + text recognition to
  auto-detect the map, then shows a map overlay); Fog Companion (Overwolf, in-game callout graphics);
  NightLight Desktop (captures end-of-match screenshots for stats). None of them tracks the player's
  live position - that is DeadByMapper's new part, and it is computed only from the player's own inputs
  and screen.
- **Residual risk is never zero.** A tool that only observes cannot be detected by EAC the way injectors
  are, but BHVR decides what "unfair advantage" means. Our mitigation is to show only what the player
  already knows or could note down (docs/FAIR_PLAY.md).

## 8. Open questions (resolved with the user's recordings, see docs/DATA_COLLECTION.md)
1. Exact log lines for lobby / loading / map / match start / match end (patch-specific).
2. Interaction prompt and progress-label strings, positions and fonts per HUD scale and language.
3. Heartbeat bpm/loudness per terror-radius band; chase-music signature.
4. Generator / exit-gate / hatch spawn coordinates per map (authoring, M5).
5. Survivor spawn rules (spread vs together; Shroud offerings change them).
6. Whether WGC window capture returns frames in exclusive fullscreen on the user's setup.
7. Camera behaviour during vaults, pallet drops, being carried/hooked (yaw control or not).

## 9. Research round of 2026-12-14 (five reports, kept in `docs/research/2026-12-14/`)
Read the reports for sources and for what is UNVERIFIED; this is the index and what changed above.

**Corrections to this file** (report 5, pages loaded 2026-12-14 unless marked):
- Live patch 10.3.2a (10 Dec 2026): 22 realms, 47 maps; Hartshorne Mall ("The Subdivisions") shipped with 10.3.0.
- Map variations are disabled in public matches since 8.6.0 (2 Apr 2025); custom games can still roll one.
- The only FOV slider BHVR shipped (7.5.0, 87-103 degrees) is for first-person KILLERS. Whether the ini key
  `FieldOfView` means anything for the survivor camera is unverified: do not turn pixels into bearings with it
  before a test at 87 and 103.
- Aura colours are user-set since 10.0.0 (incl. exit-gate switches): an aura detector must not hard-code a colour.
- Main buildings are not strictly fixed (9.3.0 changed their spawn logic on Disturbed Ward and Backwater Swamp).
- forums.bhvr.com no longer resolves: the forum links in "Sources" are dead.

**1 - Map sources** (`1_map_sources.md`): Hens' callouts moved to hashed file names and gained two styles ("dark",
"no numbers": a flat-palette raster, 100 px per 8 m tile, main building / shack / shaded 16 m squares) for 44 of 47
maps; `ameljavaid/dbd-clock-overlay` `tools/final.json` (MIT) holds 57 maps as an 8 m tile grid in text with
clock-label positions and M / S boxes; `LucaFontanot/dbd-map-overlay` bundles six artists' sets (KaiserAleex: zones
numbered 1-9 and indoor floor plans with gates, stairs, drops). "Numbered zones" = the clock 1-12 around the edge
(12 = top middle of the ARTIST'S picture; nothing in the game fixes it) or the 3 x 3 keypad. No whole-map render
and no spawn-coordinate data set exists; per-tile aerial views exist for nine maze tiles on the wiki.

**2 - Similar programs** (`2_similar_repos.md`): nobody localises in a game without a minimap; every tracker found
matches a minimap or reads coordinates from a log / addon. Transferable: a Manhattan-world compass (vanishing
points of wall lines -> heading modulo 90 degrees), yaw from the essential matrix instead of screen shift, HUD
regions from anchor rules per HUD scale and aspect ratio, a ten-language map-name table, XFeat / ALIKED+LightGlue in
place of ORB, global place descriptors. Will not transfer: minimap matchers, full SLAM, image-to-map networks.
Licence traps are listed there (several are GPL or unlicensed: re-derive, never copy).

**3 - Localization design** (`3_localization_design.md`): measured in the simulator - the pane's jumps reproduce
(6-10 per trial), a dot below about 0.4 mass is 30-60 m off, and hysteresis alone only hides it: accuracy has to
come from new evidence. Plan: honest simulator, display governor (area until earned), heading lost across carries,
a robust evidence layer, live turn closures, a fixed-lag smoother, soft footprints, spawn prior and hook spots.

**4 - Mouse sensitivity** (`4_mouse_sensitivity.md`): no published slider -> deg/count formula; Unreal's default
mouse smoothing is the best explanation (about 50 %) of the 11 % turn-rate scatter; an independent overlay states
3344 counts per turn at sensitivity 50, linear in the slider (0.1077 deg/count, ours 0.109) - unverified by us.

**5 - Game rules as evidence** (`5_game_rules_as_evidence.md`): carried at 3.68 m/s (the hook lies within speed x
carry time of the down spot); hooks come back 60 s after a sacrifice (permanent landmarks); exit-gate switch auras
are shown to survivors for 12 s when the gates are powered (two points on the outline at once); survivors spawn
within 12 m of each other since 9.0.0 (a per-map start prior can be learned); +10 % speed for 10 s after an unhook;
repair noise carries 20 m. Excluded for fair play: killer-side auras, the hatch before the player is the last
survivor, unseen totems, anything that infers the killer's spawn, positions kept after an aura ends.

**6 - Multi-floor maps** (`6_floors.md`, lane m11/floors): inventory of the nine maps without an outline (floors,
stairs / drops a source shows, licences, what is missing); per-floor sizes from the wiki's `Module:Datatable`
(The Game 66 + 76, Midwich 64 + 49.5, Forgotten Ruins 92 + 40; RPD, Trickster's and Hartshorne: not published);
per-floor outlines for Midwich and The Game; why outlines cannot yet be built from play alone (one trial sweeps
~40 % of a map, indoor dead reckoning over-extends, generators rarely register two trials - marks at stairs do);
the floor-detection signals and what the localizer would need.

## Sources
- [DBD Wiki - Distances](https://deadbydaylight.wiki.gg/wiki/Distances)
- [DBD Wiki - Maze Tiles](https://deadbydaylight.wiki.gg/wiki/Maze_Tiles)
- [DBD Wiki - Generators](https://deadbydaylight.wiki.gg/wiki/Generator)
- [DBD Wiki - Exit Gates](https://deadbydaylight.wiki.gg/wiki/Exit_Gate)
- [DBD Wiki - Movement Speeds](https://deadbydaylight.wiki.gg/wiki/Movement_speed)
- [DBD Wiki - Terror Radius](https://deadbydaylight.wiki.gg/wiki/Terror_Radius)
- [DBD Wiki - Lampkin Lane](https://deadbydaylight.wiki.gg/wiki/Lampkin_Lane)
- [DBD Wiki - per-map pages (Map Layout outlines, tile areas), e.g. Coal Tower](https://deadbydaylight.wiki.gg/wiki/Coal_Tower)
- [Hens' Callouts (images by Lethia)](https://hens333.com/callouts)
- [DBD Maps List 2026 (timesaver.gg)](https://timesaver.gg/blog/dbd-maps-list-all-maps-realms)
- [BHVR - Halloween Is Leaving Dead by Daylight](https://deadbydaylight.com/news/halloween-leaving-dead-by-daylight)
- [BHVR Support - How to collect your DBD logs](https://support.deadbydaylight.com/hc/en-us/articles/37271663858836-How-to-collect-your-Dead-by-Daylight-logs)
- [BHVR Support - Game Bans](https://support.deadbydaylight.com/hc/en-us/articles/45521322753428-Game-Bans)
- [BHVR Forums - Fallen Refuge labelled Greenville Square (intro text + pause menu)](https://forums.bhvr.com/dead-by-daylight/discussion/455823/fallen-refuge-has-been-renamed-to-greenville-square)
- [BHVR Forums - Visual Terror Radius knowledge base](https://forums.bhvr.com/dead-by-daylight/kb/articles/382)
- [BHVR Forums - New Visual Terror Radius thread](https://forums.bhvr.com/dead-by-daylight/discussion/368680/new-visual-terror-radius)
- [BHVR Forums - Input.ini under WindowsClient](https://forums.bhvr.com/dead-by-daylight/discussion/comment/3972922)
- [BHVR Forums - Is a crosshair overlay bannable?](https://forums.bhvr.com/dead-by-daylight/discussion/153983/is-it-bannable-to-use-a-cross-hair-overlay)
- [BHVR Forums - gens spawn >= 16 m apart (community claim)](https://forums.bhvr.com/dead-by-daylight/discussion/229361/survivor-generator-and-killer-spawn-locations)
- [Comicbook - Patch 7.7.0 notes (UE5)](https://comicbook.com/gaming/news/dead-by-daylight-dbd-update-patch-notes-april-23)
- [mouse-sensitivity.com - DBD config sensitivity](https://mouse-sensitivity.com/forums/topic/7028-dead-by-daylight-config-sensitivity)
- [PCGamesN - Mastermind 40 m terror radius](https://www.pcgamesn.com/dead-by-daylight/wesker-terror-radius-resident-evil)
- [GINX - What is a 3-gen](https://www.ginx.tv/en/3-gen-how-to-counter)
- [dbd-hook-counter (ecosyste.ms mirror of the README)](https://awesome.ecosyste.ms/projects/github.com%2Folm1ghty%2Fdbd-hook-counter)
- [dbd-overlay by H4RDC0RN (mirror)](https://gh.r-mj.com/H4RDC0RN/dbd-overlay)
- [Fog Companion (Overwolf)](https://www.overwolf.com/app/merlin-fog_companion)
- [NightLight Desktop](https://nightlight.gg/desktop)
- [Change.org - EAC bans over a third-party chat plugin](https://www.change.org/p/stop-the-unjust-bans-in-dead-by-daylight-transparency-and-justice-for-loyal-players)
