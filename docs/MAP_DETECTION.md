# Detecting the map (live, on load-in)

Layered sources, fused by `perception/map_identifier.py`. Strongest first:

| # | Source | When | How | Status |
|---|---|---|---|---|
| 1 | **Manual** | any time | tap the map in the dashboard / confirm chip on the pane | done (UI M7 polish) |
| 2 | **Log** | loading | VERIFIED regex rule in `data/game/log_rules.json` -> token -> map `log_ids` | dead end: DBD logs are encrypted (we do not decrypt them) |
| 3 | **Intro title OCR** | first seconds of the trial | `perception/map_title.py`: OCR of `intro_map_title` at 4 Hz during the intro (and the first 15 s of the trial) until 3 agreeing reads | **verified on 1 session** (below) |
| 4 | **Menu OCR** | player opens pause/TAB menu | the menu shows the map name; OCR `menu_map_title` when the state classifier sees the overlay | not started: no recording opened the TAB menu yet |
| 5 | Visual classifier | fallback | per-map image embedding (realm lighting, landmarks) | future |

Decision rules: manual always wins and sticks for the trial; a verified log rule (conf >= 0.9) wins;
OCR needs 2 agreeing reads >= 0.85 (or one >= 0.97); two maps within 5 points -> `MapAmbiguous` ->
one-tap chip on the pane. Identification resets on LOBBY/MENU.

Fuzzy matching (`MapRegistry.match_text`): accent/case/punctuation-insensitive, leading "the" dropped,
common OCR digit confusions fixed (0->o, 1->l, 5->s), rapidfuzz scoring against every alias. Test cases
in tests/test_maps.py. The intro's second line (the realm) is a consistency check: a candidate whose
realm clearly disagrees with the read realm line (rapidfuzz < 70) is dropped. Aliases for other
languages are harvested by the user playing one trial per language with `--learn`.

## Perception on real frames (M3, vision lane)

Everything below was measured on ONE learn recording, `2026-11-09_222643` (game 1920x1080 windowed
fullscreen, HudScaleFactor 100, MenuScaleFactor 100, English, FOV 95; video recorded at 1280x720 / 15 fps;
one survivor trial on Azarov's Resting Place, player sacrificed on the third hook). Other resolutions,
HUD/UI scales, languages, colour-blind modes and the killer role are **unverified**.

Code: `perception/pipeline.py` (one frame in, events out - the same code live and offline),
`perception/service.py` (live thread on the capture mailbox), `perception/timeline.py` +
`learning/learners/trial_timeline.py` (offline), `tools/perception_probe.py` (check a session).

| Detector | Pixels it uses | Measured on the reference session |
|---|---|---|
| in-trial HUD | 4 perk diamonds bottom-right, matched as colour-free rhombus profiles (fill -> dark stroke) at the measured slot centres | score max 0.21 outside trials vs min 0.41 / mean 0.64 on 1810 frames sampled at 2 Hz; threshold 0.35 -> no false in-trial frame |
| loading screen | black frame + thin grey bar (`loading_bar`) | 250.5-266.5 s; boot splash (bar score 0.54) stays below the 0.75 threshold |
| offering reveal | featureless smoke above/below the offerings (mean abs gradient < 8 in the top and bottom 30 %) | 239-247 s only; no other frame matched |
| intro camera | letterbox bars (top/bottom 0.5-4.5 % black) around a lit picture | 267.0-272.9 s |
| menus / lobby / tally | OCR of small button regions, whitelisted words only: PLAY, BACK (menu), READY, CANCEL (lobby), SPECTATE, CONTINUE, MATCH RESULT (tally) | all states in the timeline below; OCR at <= 1 Hz while the cheap features are inconclusive |
| map title | `intro_map_title` OCR (title + realm lines) | 3 reads, 2 x score 100 + 1 x 95.2 ("PLAC?"); map identified 0.7 s after the intro started |
| generator counter | `gen_counter` digit: top-hat glyph mask; first read by Windows OCR *in context* (glyph pasted after a word rendered in code - OCR returns nothing for a lone digit), then by cached mask (IoU >= 0.8; a glyph is cached after 2 agreeing OCR reads) | 5 read correctly all trial (it never changed); 20 % of reads unreadable (bright fog / fire behind the semi-transparent digit), ~1 % single OCR misreads ("6"), all rejected by the monotonic 2/3-read debounce |
| actions | `progress_label` OCR at 3 Hz (plain read, then a binarised read on a miss): REPAIR, HEAL, UNHOOK, SEAL PORTAL, BEING HEALED (+ name, never kept) | 15 intervals (timeline below), consistent with a frame-by-frame look; no ground-truth labels yet, so no precision/recall |
| own status | portrait slot 0 (top; it followed the player's own downed -> carried -> hooked sequence 3 times): skin pixels -> healthy/injured (red slashes); light glyph shape -> downed (wide), carried (solid), hooked (thin), dead (skull with holes); plus RECOVER / WIGGLE labels and the MATCH RESULT word | full sequence below, all 3 hooks found, death from "SACRIFICED" |
| teammates | portrait slots 1-3, same classifier -> `SURVIVOR_HOOKED` / `SURVIVOR_SACRIFICED` (source hud) | 4 hooks + 1 death matched a contact sheet of the portrait column |
| Visual Terror Radius heart | largest saturated bright-red blob in `heart_search` (around the 3rd-person character); its area pulses with the beat | presence windows match the frames where the heart is visible; beat 70-120 bpm typical with a 5 s window, unstable during hook/carry camera shots; **tier is presence-only (1) with confidence 0.35** - no justified mapping from glow/size to terror-radius thirds |

Not verified / not done: killer HUD (`in_match_killer` is never output), pause/TAB overlay
(`menu_overlay` stays False), the skill-check ring, exit gates, chests, totems, hatch, escape screens
("ESCAPED" is kept `verified: false`), generator completions (the counter never changed), HUD scales
other than 100 %, other languages.

Privacy: every OCR goes through `perception/screen_text.TextSpotter`, which refuses regions marked
`privacy: never_ocr` (name column, name plate) and returns only whitelisted phrases; the progress label
can contain a teammate's name ("BEING HEALED BY <name>") and only "BEING HEALED" leaves the reader.
Raw text is returned only for the map-title region (public game text).

Cost (i5-13600K, 1280x720 frames, single-threaded OpenCV, Windows OCR): classifier 1.7 ms in a trial,
~3-5 ms in menus (includes 1 Hz button OCR); Windows OCR 2-7 ms per small crop (mean 2.9 ms, max 27 ms
over 3657 calls); whole pipeline ~7 ms per analysed frame -> ~7 % of one core at 10 Hz.

## Log probing workflow (obsolete for maps)
DBD's log files are encrypted (8.0 bits/byte). We do not decrypt them, so no map or state rule can come
from the log; the section is kept only for history. **Never** add rules for lobby information the
player cannot see (killer, perks, add-ons, offerings before reveal). See docs/FAIR_PLAY.md.

## Match state (needed to know WHEN to look)
`perception/state_machine.py` fuses process presence, `ScreenObserved` (classifier) and verified log
events with hysteresis (3 agreeing observations). The classifier publishes the intro camera as
`in_match_survivor` (confidence x 0.75) so IN_MATCH starts with the intro (the HUD appears ~6 s later).
