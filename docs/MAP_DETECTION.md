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

**A map belongs to one trial.** `MapIdentifier` publishes `MapCleared` when the map on show is the
previous trial's: the trial it came from was left at least 20 s ago (`NEW_TRIAL_GAP_NS`), no map has
come since, and now a loading screen shows or a trial begins. `MatchModel` (map, generators, gates,
trail, finds), `Localizer` and the session context go back to "no map".
- A shorter spell outside IN_MATCH is a misread screen - one, or several in a row (tally then loading,
  each read for a moment: review 6) - and the map stays: the title is not shown a second time.
- A map that arrived AFTER the last trial was left is this trial's: picked by hand in the lobby, or a
  title read before the loading state was believed. The loading screen does not wipe it.
- More than 20 s out of IN_MATCH and back in (an Esc menu held for over a minute ends the trial for
  the state machine) is a new trial for everybody: the model resets, and the map goes too.
Before, a trial whose title was not read kept the last trial's map on the pane for its whole length
(2026-11-10: The Game under a trial on Trickster's Delusion). No map is the honest display; the player
can pick one.

Fuzzy matching: accent/case/punctuation-insensitive, leading "the" dropped, common OCR digit
confusions fixed (0->o, 1->l, 5->s), rapidfuzz scoring against every alias. Test cases in
tests/test_maps.py. The intro's second line (the realm) is a consistency check: a candidate whose
realm clearly disagrees with the read realm line (rapidfuzz < 70) is dropped. Aliases for other
languages are harvested by the user playing one trial per language with `--learn`.
- **The intro title is matched as a WHOLE line** (`MapRegistry.match_title`, plain edit similarity).
  `match_text` (kept for free text such as a future menu read) also scores a name found INSIDE a longer
  line: on the stored reads of 2026-11-10 the single word `FATHER` - a title fading out - scored 97 for
  Father Campbell's Chapel, enough for a one-read identification; as a whole line it scores 41. Every
  complete read of the seven recorded intros scores 95-100 either way; the fading fragments (63-77)
  no longer count.
- **What was read is never stored.** A `MapCandidate.raw_text`, a `TitleRead` and the timeline's
  `map_text` carry the map's own name as the registry spells it; an unmatched read carries nothing.
  The title corner is the chat on lobby and tally screens: should a frame there ever be taken for the
  intro, a chat line containing a map name is not kept and cannot identify a map on one read
  (review 6b). Reads from before a loading screen do not count as votes for the trial's title.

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
| intro camera | letterbox bars (top/bottom 0.5-4.5 % black) around a lit picture (re-tuned for dark maps: "Intro letterbox on dark maps" below) | 267.0-272.9 s |
| menus / lobby / tally | OCR of small button regions, whitelisted words only: PLAY, BACK (menu), READY, CANCEL (lobby), SPECTATE, CONTINUE, MATCH RESULT (tally) | all states in the timeline below; OCR at <= 1 Hz while the cheap features are inconclusive |
| map title | `intro_map_title` OCR (title + realm lines) | 3 reads, 2 x score 100 + 1 x 95.2 ("PLAC?"); map identified 0.7 s after the intro started |
| generator counter | `gen_counter` digit: top-hat glyph mask; first read by Windows OCR *in context* (glyph pasted after a word rendered in code - OCR returns nothing for a lone digit), then by cached mask (IoU >= 0.8; a glyph is cached after 2 agreeing OCR reads) | 5 read correctly all trial (it never changed); 20 % of reads unreadable (bright fog / fire behind the semi-transparent digit), ~1 % single OCR misreads ("6"), all rejected by the monotonic 2/3-read debounce |
| actions | `progress_label` OCR at 3 Hz (plain read, then a binarised read on a miss): REPAIR, HEAL, UNHOOK, SEAL PORTAL, BEING HEALED (+ name, never kept) | 15 intervals (timeline below), consistent with a frame-by-frame look; no ground-truth labels yet, so no precision/recall |
| own status | portrait slot 0 (top; it followed the player's own downed -> carried -> hooked sequence 3 times): skin pixels -> healthy/injured (red slashes); light glyph shape -> downed (wide), carried (solid), hooked (thin), dead (skull with holes); plus RECOVER / WIGGLE labels and the MATCH RESULT word | full sequence below, all 3 hooks found, death from "SACRIFICED" |
| teammates | portrait slots 1-3, same classifier -> `SURVIVOR_HOOKED` / `SURVIVOR_SACRIFICED` (source hud) | 4 hooks + 1 death matched a contact sheet of the portrait column |
| Visual Terror Radius heart | largest saturated bright-red blob in `heart_search` (around the 3rd-person character); its area pulses with the beat | presence windows match the frames where the heart is visible; beat 70-120 bpm typical with a 5 s window, unstable during hook/carry camera shots; **tier is presence-only (1) with confidence 0.35** - no justified mapping from glow/size to terror-radius thirds |

Not verified / not done: killer HUD (`in_match_killer` is never output), pause/TAB overlay
(`menu_overlay` stays False), the skill-check ring, chests, hatch, HUD scales other than 100 %, other
languages. (Generator completions, gates powered, the collapse timer, ESCAPED, totems: see round two.)

## Round two: held-out validation on `2026-11-09_225642` (nothing was tuned on it first)

80 min session: 45 min of menus / store / lobby, then trial A on **Ormond Lake Mine** (2727-3368 s,
player sacrificed) and trial B on **Freddy Fazbear's Pizza** (3478-4023 s, player escaped through an
exit gate a teammate opened). Times are seconds since the first frame. Ground truth = contact sheets of
name-free crops (counter, portrait column, top bar) and 320 px thumbnails, checked by eye.

| Item | Before (round-one code) | After (this round) | Truth (eye-checked) |
|---|---|---|---|
| trials / false trials in 45 min of menus | 2 / 0 | 2 / 0 | 2 / 0 |
| map title | both matched, 2nd agreeing read 0.6 / 0.8 s after the intro | same | intro text "ORMOND LAKE MINE" (realm line not read) and "FREDDY FAZBEAR'S PIZZA" / "WITHERED ISLE" (OCR drops the apostrophe) |
| counter drops (A: 5>4>3>2>1, B: 5>4>3>2>1>gates) | 8 of 9, latency 0.06-0.25 s except one 6 s late (A 2>1) and the gates step missing | **9 of 9**; latency vs. the first frame showing the new value: 0.06, 0.04, 0.18, 0.00 / 0.00, **0.84**, 0.19, 0.28, 0.14 s | swaps are instant (one frame) |
| gates powered | never (there is no "0": digit + generator icon are replaced by an exit-door icon) | `EXIT_GATES_POWERED` + counter 0 at 3940.1 s | 3940.0 s |
| exit gate opened (End Game Collapse timer at the top) | - | `EXIT_GATE_OPENED` (hud, "collapse timer") at 3975.9 s | bar first visible 3976 s; teammate at the gate lever from ~3956 s |
| own outcome | A dead, B "?" | A dead, B **escaped** (ESCAPED now verified, 4023.2 s) | A sacrificed, B escaped |
| teammate hooks | 9 cues, 1 duplicate (3998 s) | 8 cues, all true; 0 missed in a 6 s portrait sweep | 8 (4 + 4) |
| own status | A: healthy/injured/healed, downed, carried, hooked, dead (tally); B: 2 hooks, escaped "?" | same + B escaped | matches the portrait sweep; A's death shows at 3364-3366 s, reported 3367.9 s from the result screen |
| teammate sacrifices | 0 | 0 | 0 (nobody died besides the player) |
| actions | one repair split into 7 pieces (3815-3869 s), MEND SELF and CLEANSE TOTEM not read | 3815.7-3869.4 one repair (the progress BAR keeps a running action alive through label misses), MEND SELF 2925-2936 s and CLEANSE TOTEM 3504-3520 s read | same |

Counter latency: 8 of 9 changes are stamped <= 0.28 s after the swap; the late one (B 4>3, +0.84 s)
had the semi-transparent digit over sunlit planks for ~0.8 s (unreadable reads are skipped, never
guessed). The reader now runs at 4 Hz and needs 3 agreeing reads for the first value, 4 for a drop.

New HUD facts measured on this session (regions in hud_regions.default.json, all `calibrated`):
- `gen_icon`: light-pixel fraction (top-hat) >= 0.31 on all 1047 frames with generators left, ~0 after
  the gates are powered; `gates_icon`: the exit-door icon then sits where the digit was.
- `collapse_bar`: thin straight light line across the top centre; score max 0.155 on 1537 trial frames
  without it (both sessions), min 0.805 with it. It appears when an exit gate is opened (or when the
  killer closes the hatch - same look), turns from grey to orange later.
- action progress bar (`prompt_reader.progress_bar_score`): flat unsaturated track + white hand icon;
  median 0.98 inside read actions, 0.01 far from any.

## Exit gates (what the footage shows, and what is built)

Evidence (2026-11-09_225642, trial B): gates powered 3940.0 s; a teammate pulls the lever of a gate
(wooden double gate in a stone wall, the switch box with small lights to its right) 3956-3957 s, seen
from ~3-6 m; the collapse timer starts 3976 s (the gate opened); the player runs to that gate
4010-4013 s and through its corridor (X-braced wooden walls, wall lamps, red-lit floor) 4015-4020 s;
ESCAPED 4023 s. Trial A ended before any gate was powered. **No recorded trial has the player opening
a gate**, so the opening label (probably "OPEN ...") is unknown and is NOT in prompts.en.json.

Built (perception/exit_gate.py, learning/learners/gate_appearance.py):
1. Opening inference, language-free: gates powered + a progress bar with no verified label for >= 12 s
   (a gate takes 20 s) + the collapse timer appearing <= 4 s after it ends -> `InteractionObserved(
   EXIT_GATE)` start/stop, confidence 0.7. Any verified label during the run (BEING HEALED, HEAL,
   CLEANSE TOTEM) discards it: in trial B a 15.5 s "being healed" bar ended 0.5 s before the
   teammate's gate started the timer. Only the FIRST gate can be confirmed this way. Synthetic only.
2. Appearance learner: ORB keypoints that stay put while the player holds a gate lever (descriptors +
   positions, no pixels) -> evidence sidecars; the model is the keypoint set two DIFFERENT sessions
   agree on (scenery of one gate spot does not survive). Silent until then.
3. Sighter (1 Hz in trial, only with a model): RANSAC similarity of model -> frame keypoints, >= 14
   inliers on 2 consecutive checks -> `ObjectSighted("exit_gate", bearing, range, conf)`. Bearing from
   the matched x through the horizontal FOV (setting 95 = horizontal); range = 3.5 m / scale - 2.5 m
   (camera boom and stand-off are estimates: expect +-40 %).

Needed to switch it on: two trials (different sessions) in which the PLAYER opens an exit gate
(generators done, hold the lever until the gate opens) - ideally the first gate of the trial, so the
collapse timer confirms it. One escape through that gate in the same trial is a bonus.

## Round three (2026-11-10): Mother's Dwelling, the Esc menu, gate harvest, sky compass

Session `2026-11-10_165507` (Mother's Dwelling, 1920x1080, HUD 100, en; times are seconds since the
first video frame, 0.34 s after the first event; the trial runs 103.2-1261.0 s).

- **Repairs: none missed, none false.** Live and offline both give 10 REPAIR starts (126.9, 208.6,
  415.3, 601.8, 649.8, 714.6, 771.4, 944.5, 970.2, 1076.1 s live). Every run of a visible progress bar
  without a running action is RECOVER / WIGGLE or the first read before a start; the two short repairs
  (944-948 s, 970-972 s) are real (REPAIR read 2-8 times, bar visible). 649.8 and 714.6 are the same
  generator (2.5 m apart in the route frame).
- **"Interaction that does not end" / "false dead": not perception errors.** The REPAIR label is read
  without a gap from 208.3 to 284.7 s (generator done at 284.3 s); the downed / carried / hooked /
  dead statuses quoted against it (262.2, 269.5, 285.3, 1157.6 s) are TRIAL-relative times: +103.2 s
  they are 365.4, 372.7, 388.5, 1260.8 s, all after the repair ended. The dead at 1260.8 s is the
  tally's "SACRIFICED" (seen on the frame); the player was hooked from 1198.5 s.
- **Hardening anyway:** a running action now ends at once when RECOVER / WIGGLE is read or the own
  portrait says downed / carried / hooked / dead (before: after 4 label misses - and a visible RECOVER
  bar with an unreadable label would have kept a repair alive for the whole down).
- **Esc menu offline:** the pipeline's own trial segmentation follows the live rule
  (`MENU_ENDS_TRIAL_NS`); a "trial" under 45 s is a `trial_fragment` timeline item, not a trial.
  `2026-11-10_155540` -> one 7.3 s fragment, no trial; `2026-11-10_155752` -> one trial 5.6-647.9 s
  (the 6 s of settings at its start are outside it).
- **Open:** while hooked the portrait disc is translucent - a bright scene behind it read as skin ->
  a false "injured" at 1250.4 s (3 reads, 1248-1250.5 s). Not fixed (needs real face portraits to
  re-tune `classify_slot` without breaking healthy / injured).

Exit-gate harvest per still-camera window (`learning/learners/gate_appearance.py` v2): the gated
mouse counts give the windows in which the camera did not move (<= 4 counts per 0.25 s for >= 1.5 s).
`155752` 537-556 s: 9 stable keypoints over the whole opening -> 379-489 in each of four still
windows. `165507`: the opening at 1156.9-1163.7 s has no still window, the one at 1166.1-1172.1 s one
(1166.1-1169.4 s, 63 points), which the 2 s edge trim cuts below 1.5 s -> whole-span fallback, 44
points. The two sessions do NOT yet agree on a gate model (4-9 geometrically consistent matches,
20 needed): different gates, different viewpoints. Still silent.

**Sky compass (`HeadingAnchorObserved`): NOT built - no fixed far feature on any of the five maps.**
Method (scratch tools, nothing shipped): every in-trial frame at 3 fps -> compact bright blobs in the
upper 62 % of the frame outside the HUD (V >= 200, 4-4000 px at 720p, round-ish, ring >= 40 darker);
"moon-like" = >= 10 deg above the screen centre, >= 20 px, fill >= 0.6, dark ring; for each sighting
az = gated yaw counts x 0.10172 + bearing (horizontal FOV 95). A far feature keeps az constant; the
spread is compared with a null in which each sighting gets another frame's yaw (same heading
distribution, no pairing), and a deg/count in 0.07-0.14 is fitted.

| trial | moon-like sightings | on screen | az spread at 0.10172 | null | best fit |
|---|---|---|---|---|---|
| Azarov's Resting Place (222643) | 118 | 5.6 s/min | 79 deg | 85 deg | 77 deg @ 0.094 |
| Ormond Lake Mine (225642 A) | 266 | 9.3 s/min | 69 deg | 73 deg | 63 deg @ 0.093 |
| Freddy Fazbear's Pizza (225642 B) | 860 | 35 s/min | 64 deg | 71 deg | 61 deg @ 0.090 |
| Father Campbell's Chapel (155752) | 328 | 11.8 s/min | 93 deg | 101 deg | 75 deg @ 0.121 |
| Mother's Dwelling (165507) | 548 | 10.7 s/min | 91 deg | 86 deg | 88 deg @ 0.070 |

The candidates are lamps, fires, lit windows, snow highlights: constant az only while the player stands
at one spot (the short horizontal runs in an az-vs-time plot are repairs), never across the trial;
the fitted deg/count wanders 0.070-0.121 = a fit to noise, not a turn-rate measurement. Contact
sheets of each trial show no moon or sun disc: green fog (Azarov), blue-black night and snow (Ormond),
dark jungle / indoor (Freddy), brown overcast (Chapel), fog under a forest canopy (Mother's Dwelling).
The brightest part of the sky band ("where the glow is") was tested the same way and is no compass
either: concentration R at the null on Ormond / Freddy / Chapel; slightly above it on Azarov (0.31
vs 0.22 at prominence >= 30) and Mother's Dwelling (0.28 vs 0.19 at >= 40) - R 0.3 is a ~90 deg
spread, useless against a drift of a few degrees.
A map with a visible moon may still work - the test above is the way to check it (one learn
session on that map is enough).

## Intro letterbox on dark maps (2026-11-11, branch `m3/intro-dark-maps`)

Bug: on Trickster's Delusion (session `2026-11-10_231840`, a night map) the intro camera was labelled
`unknown` from 50.46 to 54.97 s (seconds since the session's first event), the first `intro` came at
55.42 s when the title had already faded, so the map was never read. The bars were perfect, but the
old test also wanted more than half of the picture rows at 7-10 % / 90-93 % above grey 20; under the
dark sky only 3-22 % of the top rows were (26-44 % top and bottom together).

New test (`screen_features.letterbox_score`): the CONTRAST across the bar edge instead of a brightness
level. On the 360-row analysis image:
- bars (rows 0.5-4.5 % and 95.5-99.5 %): at most 1 % of pixels above 4 in each;
- the picture next to each bar (rows 6-9 % and 91-94 %): at least 12 % of pixels above 8, top AND bottom;
- middle 70 % mean >= 18 (unchanged: fades to black).

Measured on every decoded frame of every session with video (136 k frames, ten sessions; 8 intros):

| quantity | intro frames (550) | nearest non-intro frames |
|---|---|---|
| bar pixels > 4 (worst of top / bottom) | max < 0.05 % (the brightest bar pixel anywhere: 5, codec ringing) | settings menu, GENERAL tab (dark-grey vignette 2-7 at the frame edges, 113 frames in 3 sessions): min 13.7 % |
| picture pixels > 8 next to the bar (worse side) | min 26 % (Trickster's Delusion, 53.81 s, top) | lit window centred on black (a Steam overlay page, `190626`): 0 % |

The settings menu passes the edge test (22-34 % on its worse side) and is kept out by the bars alone
(>= 13.7 % above 4 against the 1 % limit); the overlay page has pure-black bars and is kept out by the
edge test alone. No other frame had pure-black bars and a lit middle.

| session | frames | intro frames before | after | frames that changed |
|---|---|---|---|---|
| 2026-11-09_222643 | 14400 | 97 | 97 | - |
| 2026-11-09_225642 | 70894 | 187 | 187 | - |
| 2026-11-10_155540 | 1334 | 95 | 95 | - |
| 2026-11-10_155752 | 9004 | 0 | 0 | - (recording starts after the intro) |
| 2026-11-10_165507 | 23080 | 94 | 97 | 104.74, 104.80, 104.87 s: Mother's Dwelling intro (title on screen), dim ground under the bottom bar; were `unknown` |
| 2026-11-10_183932 | 9022 | 40 | 40 | - |
| 2026-11-10_190626 | 201 | 0 | 0 | - |
| 2026-11-10_204509 | 0 of 615 | - | - | video unreadable (segment never finalised: "moov atom not found") |
| 2026-11-10_224642 | 2825 | 19 | 19 | - |
| 2026-11-10_230007 | 15 | 0 | 0 | - |
| 2026-11-10_231840 | 5342 | 2 | 15 | 50.46-54.97 s (13 frames): Trickster's Delusion intro with the title; were `unknown` |

Every changed frame was looked at (masked stills): all are intro shots with the letterbox and the
map title; none is a lobby, tally or menu. Not verified: other aspect ratios / resolutions (the bar
height is 5.6 % at 16:9 and 1920x1080), HDR or a raised in-game brightness that could lift the bars
above 4, a cinematic letterboxed video in the store (if its bars are 5.6 % and pure black it would
read as an intro - true of the old test as well).

## Place recognition (2026-11-10, branch `m8/place-recognition`): "I stood here before" from the picture

Question: can the scene around a standing interaction (repair, heal, totem, unhook, gate) be turned
into a signature that recognises a RETURN to the same spot within a trial (loop closure) and measures
the heading drift between the two visits? Six recorded trials (`222643` Azarov, `225642` Ormond +
Freddy, `155752` Chapel, `165507` Mother's Dwelling, `183932` Toba; 1920x1080 at 1280 px, HUD 100).
Times are seconds since the session's first event.

**Ground truth (decided by looking at stills of every stop; index = stop number in the trial, stops
>= 1.5 s, "other" = downed / recover excluded).** 70 stops -> 45 same-place pairs, 412 different-place
pairs, 10 "near" pairs (a few metres apart, excluded from both).

| trial | same place (stop: start s) | near / unsure |
|---|---|---|
| Azarov | {0: 719.4, 1: 728.4, 10: 1063.6, 11: 1077.2} indoor generator with the lamp table; {2: 786.3, 4: 887.1, 7: 975.9} generator by the tyre stack | heal 8 (1033.8) and gen 9 (1050.0) a few m from {2,4,7} |
| Ormond | {3: 2925.2, 4: 2939.8} heals at the snowy rock; {7: 3028.4, 8: 3131.9} generator by the fence; {0: 2751.7, 2: 2847.0} likely, OTHER SIDE | |
| Freddy | none | totem 9 (3504.9) next to gen 10 (3520.8) |
| Chapel | {7: 394.3, 8: 411.9, 9: 450.0} indoor generator (the player walked out of the door and back between 7 and 8); {4, 5, 6: 349.9-379.9} heals | |
| Mother's | {13: 649.8, 14, 15, 16: 714.6} generator at the house; {5..10: 478.2-543.8} totem / heals; {21: 970.2, 26: 1076.1} OTHER SIDE; {27, 28} exit gate; {17: 751.8, 23: 996.2, 24: 999.8} tree hook (same staircase and glowing stone behind) | hook 25 (1047.8) vs 17/23/24 |
| Toba | {1: 567.5, 5: 884.8, 6: 913.5, 7: 926.1} generator by the blue crystal plant | |

Two labels were corrected after the matcher pointed at them and the stills were re-checked (Toba 1 = 5,
Mother's 17 = 23). Dead reckoning puts Toba 1 and 5 83 m apart and Azarov 1 / 11 29 m apart.

**What the footage says about geometry.** DBD's camera orbits the character: matching frames inside a
stop, the screen shift per mouse count is 0.087 deg/count in the top 30 % of the frame (far scenery)
but 0.022 in the bottom half (ground, the object being worked on) against a turn rate of 0.10172. A
keypoint's "bearing" is therefore only stable for far scenery, and the object at the orbit pivot (the
generator!) stays at the same screen spot whatever the heading.

**Signatures tried (score = separation on the labelled pairs):**

| signature / matcher | different-place max | same accepted at 0 false accepts |
|---|---|---|
| (a) ORB landmarks pooled into a 360-degree bearing ring (tracked over frames), bearing-offset vote | 14 inliers | 5 / 40 (first label set) |
| (b) gradient-orientation histograms per 15-degree heading sector, best circular shift | cosine 0.925 | 2 / 45 (AUC 0.42; 28 pairs share < 3 sectors) |
| keyframe vs keyframe (all ORB keypoints of a frame every 1 s, up to 30 per stop), screen-translation consensus, inlier COUNT | 105 (two different generators) | 9 / 45 |
| same, score = SPREAD (inliers per 8x4 screen cell, max 3 per cell) | 18 | 15 / 45 |
| same, only "far" keypoints (screen shift >= 0.6 x heading change) | 7 | 0 / 45 (too few left) |
| same + asset filter (keypoints matching across MAPS stripped), Hamming 40 / 20 | 9 / 15 | 7 / 45 (88 % stripped) / 12 / 45 |
| **shipped `perception/place.py`**: <= 24 views x 300 keypoints, spread | 12 | **8 / 45 at spread >= 14** |

The 8 accepted: Chapel 7-8 (drift +9.6 deg), 7-9 (+9.7), 8-9, 5-6; Ormond 7-8 (+20.4); Mother's 13-16
(+3.8), 14-15; Toba 5-7 (-20.4). Returns after walking away (gap >= 10 s): 5 of 24 recognised;
returns after MORE THAN A MINUTE: 0 of 14 (best: Azarov 1-11 spread 8, Toba 1-5 7). Other side of the
same object: 0 of 2 (spread 6 and 6) - a "place" is a generator SIDE at about the same camera heading.

**Heading drift between visits** (degrees the dead-reckoned heading of the later visit is ahead; the
compact signature and the keyframe matcher agree within 1-5 deg on the strong matches): Chapel +9.6
in 10-55 s, Ormond +20.4 in ~100 s, Mother's +3.8 in 65 s, Toba -20.4 in 41 s; below the threshold but
consistent between both matchers and with the stills: Azarov +139 (2 -> 7) and +165 (1 -> 10 / 11).
drift / net counted turn scatters (-0.06 ... +0.97): not a turn-rate scale error but discrete heading
losses (the Azarov jump happened between 817 and 887 s with no carry). Toba 5-7's best view pair has
zero screen shift - the pivot-object signature - so that value is the least certain.

**Cost** (this PC, one thread): ORB at 640 px 4.3-5.5 ms per frame (p90 7.4); signature building +0.13
ms per frame; signature median 49 KB (1200 descriptors, 4 views), max 295 KB; `match_places` median 5
ms, p95 60 ms per pair of places. Live at 4 frames/s during a stop: ~2 % of a core; matching a finished
stop against 10 earlier ones: 50-600 ms once, off the bus thread.

**Verdicts.** Within-trial loop closure: NOT YET - precision is reachable (0 of 412) but only with a
margin of 2 and for quick returns; the long returns the localizer needs are missed. Heading offset:
YES when a match is accepted (consistent between pairs and matchers), and the numbers show the
dead-reckoned heading losing 10-25 deg within a minute and ~150 deg on Azarov. Cross-trial: UNKNOWN -
no map repeats in these six trials (six realms); the asset harvest shows generator / hook keypoints
match across maps routinely, so cross-trial matching will meet the same asset trap. Test it with two
learn sessions on one map. The `place_signatures` learner (signatures that survive the pruning of the
video, `maps_with_repeat_sessions`) exists but is HELD BACK - not registered, so the digest does not run
it - until a signature survives long returns; the newest trials keep their video for that test.

**Heading audit follow-up (2026-11-10, docs/LOCALIZATION.md "Heading audit").** The returns with
+139 / +165 deg are the only labelled returns that straddle a CARRY (the killer turns the survivor's
camera; counts are zero meanwhile); every carry-free return loses 3-20 deg, re-measured independently
within 1-2 deg. `PLACE_MASK_OUT` misses screen-space status-effect icons and their labels at the right
edge (ELUSIVE / HASTE / ENDURANCE after an unhook): they match at zero shift whatever the heading.
`perception/view_shift.StaticMask` learns and removes such points per trial; the place signatures
should use it before the learner is registered again.

## Optical flow (MotionObserved) on real frames

`perception/motion_flow.py`, live from the pipeline on every in-trial HUD frame (10 Hz live). Grey frame
at 160 px -> cylinder for the horizontal FOV -> yaw by phase correlation of the band above the
character (coarse column-signature search for fast turns) -> Farneback flow initialised with that yaw;
the residual after removing the global (yaw, pitch) motion is the translation signal.

| | train 2026-11-09_222643 | held-out 225642 A | held-out 225642 B |
|---|---|---|---|
| translating_prob AUC (keys held vs none, carried/hooked/downed excluded) | 0.957 | 0.947 | 0.971 |
| at p >= 0.5: TPR / FPR | 0.96 / 0.10 | 0.94 / 0.15 | 0.88 / 0.05 |
| turning frame pairs (>= 20 counts) with a yaw reported | 54 % | 47 % | 51 % |
| deg/count, Huber / weighted median of yaw / counts | 0.069 / 0.078 | 0.083 / 0.087 | 0.070 / 0.075 |
| correlation of per-pair yaw with counts | 0.54 | 0.85 | 0.59 |

Reference: the localization lane's learned turn rate 0.0785-0.0806 deg/count. Per trial the flow slope
is within about +-10 % of it; single frame pairs are noisy (median abs error ~2.1-2.5 deg per 0.13 s
pair) - aggregate many. A yaw rate is only reported for a clear phase-correlation peak (>= 0.5); fast
flicks (> ~200 deg/s at 10 Hz) come back as `None`. Known misses: slow crouch-walking through
featureless snow reads as standing still (225642, 2977-2979 s). No "W into a wall" moment was found in
the footage, so that case is only covered by the synthetic test (no parallax -> low probability).
Cost: 1.9 ms per analysed frame (on the pipeline's 720p grey) -> ~2 % of one core at 10 Hz.

Privacy: every OCR goes through `perception/screen_text.TextSpotter`, which refuses regions marked
`privacy: never_ocr` (name column, name plate) and returns only whitelisted phrases; the progress label
can contain a teammate's name ("BEING HEALED BY <name>") and only "BEING HEALED" leaves the reader.
Raw text is returned only for the map-title region (public game text).

Cost (i5-13600K, 1280x720 frames, single-threaded OpenCV, Windows OCR): classifier 1.7 ms in a trial,
~3-5 ms in menus (includes 1 Hz button OCR); Windows OCR 2-7 ms per small crop (mean 2.9 ms, max 27 ms
over 3657 calls); whole pipeline ~7 ms per analysed frame -> ~7 % of one core at 10 Hz.

## Other aspect ratios (2026-12-14, branch `m10/hud-aspect`)

Every region, the portrait slots, the perk diamonds and the progress bar were measured at 1920x1080
(16:9, HUD 100). The owner now also plays at 2560x1600 (16:10, windowed fullscreen, HUD 100,
`HUDConstrainedAspectRatio=False`). How DBD lays its HUD out at another aspect ratio is **not known** -
no frame of it exists yet. So the code does not guess one rule; it tries the plausible ones and keeps
the one whose regions READ.

**Models** (`capture/regions.HudLayout`; a point authored at fraction `v` with anchor `a` maps to
`off + size * (a + (v - a) * k)` per axis):

| model | rule | at 16:10 |
|---|---|---|
| `height` | Unreal "shortest side": UI scaled by h / 1080, glued to its anchor | elements 11 % wider in fractions of the width, same in height |
| `width` | Unreal "scale to fit", min(w / 1920, h / 1080) | same fractions of the width, 10 % lower in height, anchored to the real edges |
| `box` | HUD laid out in a centred 16:9 box (a constrained HUD) | as `width`, but anchored to a box with 5 % bands above and below (another DBD tool anchors like this at 16:10; research note 2026-12-14, technique 4 - rule re-derived, nothing copied) |
| `stretch` | the same fractions at every aspect (the behaviour before this change) | kept as the honest "nothing known" |

Wider than 16:9 (21:9) `width` equals `height` and is not offered; `box` becomes pillarboxed. Regions
with `scope: "screen"` (heart search area, own-character mask, loading-screen band) belong to the 3-D
picture and keep their fractions; per-PC calibrated regions (`calibration/hud_<w>x<h>_<scale>.json`,
`regions`) are used exactly as measured (`scope: "client"`) and win over the defaults.

**16:9 is untouched**: within 1 % of 16:9 (1366x768, 1600x900 included) there is one candidate and the
arithmetic reduces to the old one bit for bit - `tests/test_hud_aspect.py` pins every region box at
1280x720 / 1920x1080 and the portrait / perk / progress-bar geometry against the old formulas at HUD 100,
85 and 70. Regression on real recordings (`tools/perception_probe.py --json`, before vs after, all
items): see the lane report; the timelines are identical.

**Choosing the model without asking** (`perception/hud_layout.LayoutArbiter`, driven by the screen
classifier): while undecided every frame is evaluated under every candidate for the language-free
evidence - the loading screen's bar inside the model's `loading_bar`, the four perk diamonds at the
model's slot centres and size (a model counts only if it is also within 0.2 of the best model on that
frame) - and the 1 Hz text anchors OCR the UNION of the candidates' button boxes, then re-read the one
box that held a word under each candidate to attribute it. A vote needs a believable reading that does
NOT hold for every candidate, at most one per kind of evidence per 0.5 s; a model is decided at >= 6
votes and >= 3x any other. Until then a frame is loading / in-match if ANY candidate reads (the wrong
model's empty region never makes the HUD look absent), the HUD readers use the model leading the vote,
and the title / action-label OCR read the union boxes. Synthetic 1280x800 scenes drawn under `height`,
`width` and `box` (first-principles pixel placement, independent of the fraction algebra): the right
model scores 0.94 on the perks, the nearest wrong one <= 0.36; decided after ~3 s of HUD; gen counter,
portraits and loading screen read under it. Loading bars cannot tell `height` from `width` (their boxes
overlap); menu words separate `box` from the full-screen models only.

The decision is saved with how it was reached (`layout: {model, decided, how, votes, evidence, aspect,
client, hud_scale}`) in `calibration/hud_<client w>x<h>_<HUD %>.json` and used at once next time; the
learner `trial_timeline` reads it READ-ONLY. Every 5 s all candidates are evaluated on one frame (an
audit); 5 audits in a row in which another model reads and the decided one does not re-open the
question (the file says so). The perception health line says which model is in use and whether it is
decided, decided earlier on this PC, or still being tried (`PerceptionService`, throttled to changes /
5 s; nothing is added at 16:9). Cost while undecided: ~16 ms per analysed frame on the synthetic scenes
(four perk evaluations) - a few seconds per new resolution; decided: as before plus one 4x frame per 5 s.

Intro letterbox: at 16:9 unchanged. At another aspect the bar height is measured: bars 4.5-20 % high, top
and bottom within 2 %, the same black / edge thresholds just inside them (`screen_features.
letterbox_score_any`), and - narrower than 16:9 - higher than the game's own 16:9 picture band plus 2.5 %
of the height (see below).

### First real 16:10 frames (2026-12-14, branch `m10/hud-scopes`)

Session `2026-12-14_164517` (laptop, 2560x1600 windowed fullscreen, HUD 100, MenuScaleFactor 100,
`HUDConstrainedAspectRatio=False`, stored 1280x800; two survivor trials, Mother's Dwelling and The Thompson
House). What the frames show:

- **The trial picture is letterboxed to 16:9**: black bands of 40 of 800 rows above and below every trial
  frame; the intro's bars are 80 rows (its own bars on top of the bands); menus, lobby and tally use the
  whole screen (no bands). The trial HUD lives in that 16:9 box: model `box`. Before this branch every
  trial frame passed the letterbox test and was labelled `intro` - no gen counter, portrait or progress
  reader ran (they read only on `in_match`), and the perks were never evaluated, so the trial HUD got no
  vote until a dark scene broke the letterbox test. `letterbox_score_any` now rejects bars no higher than
  the game's band + 2.5 % (`game_band_rows`, `INTRO_OVER_BAND`): trial frames 40/40 -> not the intro,
  intro 80/80 -> intro. A game that did not letterbox would show the intro with 44-row bars and not be read
  as one (the trial then starts with the HUD after the loading screen).
- **The menus follow `width`** (Unreal "scale to fit", the UI scaled by 2560/1920 and anchored to the real
  screen edges). Measured with the OCR boxes of whitelisted words against the same words at 16:9
  (`2026-11-11_004523`): BACK x 0.0641-0.1195 / 0.0648-0.1211 (16:9 / 16:10), y 0.9208-0.9431 / 0.9300-0.9475
  (`width` predicts 0.9287-0.9488; `height` predicts x 0.071-0.133; `stretch` y as at 16:9); CANCEL and
  READY the same; CONTINUE (tally) y 0.9194-0.9347 / 0.9275-0.9400 (`width`: 0.9275-0.9412). The classifier
  cannot see this itself: the region boxes are loose, the words fall inside them under `height`, `width`
  and `stretch` alike.
- **The intro title follows the trial HUD** (`box`): the title line's centre is at y 0.800 at 16:10 against
  0.834 at 16:9 (`box` predicts 0.800, `width` 0.850, `height` / `stretch` 0.834).

**Layout scope groups**: every region names its group in `hud_regions.default.json` (`group`: `trial`
default, `menu` for `menu_map_title`, `loading_bar`, `loading_screen`, `menu_button`, `menu_back`,
`tally_buttons`, `match_result`, `own_name_plate`). The screen classifier holds one `LayoutArbiter` per
group: the perk diamonds vote for the trial HUD, the loading bar and the menu / result words for the menus.
Each region is placed by its own group's layout and read through the union of the candidates while its
group is open; OCR's forbidden name columns follow the TRIAL group (every candidate's column until it is
decided). Models that read together on every voting observation (never one without the other) are
**equivalent**: a tie between them decides once it has the votes, with the group's measured preference
(`state_classifier.MENU_PREFER = ("width",)`; `TRIAL_PREFER = ("box",)` for ties before the votes), and the
record and the health line say so. Saved: `layouts: {trial: {...}, menu: {...}}` in the calibration file
(an old single `layout` record is read for the groups whose evidence decided it, and replaced at the next
save). Health line: `HUD layout at 16:10: trial HUD 'box' decided (...); menus 'width' decided, equivalent
to 'height' = 'stretch' for everything read (...)`.

Result on `2026-12-14_164517` (`tools/perception_probe.py`, whole session, 15 fps):

| | before | after |
|---|---|---|
| per-frame labels in trials | intro 11580, in_match 1132 | in_match 12563, intro 114 |
| gen counter changes | 1 (a false "0" at 473.8 s) | 10: 5-4-3-2 (trial 1), 5-4-3-2-1-0 (trial 2) |
| gen counter reads / unreadable | 408 / 62 % | 4414 / 27 % |
| interactions | 4 | 23 (generator 13, heal 6, hook 4) |
| own status changes | 9 (one false `carried`) | 26 incl. downed, carried, hooked in both trials |
| teammate cues | 1 | 14 (hooks, sacrifices, gates powered, gate opened) |
| map title | trial 2 at 69 (below acceptance) | both at 100 |
| layout | undecided (width 275, stretch 273, height 268, box 227) | trial `box` 9.4 s / 9.8 s after the intro of trial 1 / 2 (each run alone); menus `width` (equivalent set) |

Cost: 9.95 ms per analysed frame (8.4 % of a core at 15 fps), against 6.8 ms before - the HUD readers now
run through the trials. Not read on this recording: the outcome (no MATCH RESULT heading was read on either
tally; whether it was on screen is not established), the event loading screen ("Bone Chill" art with a blue
bar - not black; read as `loading` only from the offering backdrop). The Visual Terror Radius heart now
reports through the trials (170 present / absent changes, 78-111 bpm) - NOT checked against the picture;
its search area and the optical-flow / exit-gate masks are still fixed fractions of the whole frame (the
bands are black and static, so they add no flow).

**Look at a new resolution in one go**: `tools/hud_probe.py <session or screenshot> --out <dir>`
(docs/DATA_COLLECTION.md S6) - one PNG per picked frame, one panel per candidate model with every box
and what each reader reads through it; never-OCR regions are blacked out under every candidate.

**The trial's outcome at 16:10 (2026-12-15, branch `m12/outcome`).** No laptop trial had an outcome
(0 of 13 digested, every desktop trial had one). The MATCH RESULT banner IS on every stored laptop video,
but it is a smaller banner (18 px tall at 1280 width against 28 px on the November 1920x1080 footage)
placed higher. The heading sits at y 0.085-0.105 on the post-trial scene, and at 0.135-0.155 when it
appears in the letterboxed trial picture (escapes: the banner comes while the player still walks out). The
`match_result` region began at y 0.18, which is 0.162 under the menus' `width` model, so the heading was cut
off and the heading rule (`RESULT_HEADING`) refused every read. Whether the banner changed with the
resolution or with a game patch between the two machines' recordings is not known. The region now starts at
y 0.07 (h 0.24) and covers both banners under `width` / `height` / `stretch` and their union.
Measured with the live pipeline over the last 30 s of every trial up to 75 s past its end:
- 1920x1080: 14 of 14 trials give the same outcomes at the same times, identical to before.
- 2560x1600: 13 of 13 outcomes read and correct against the frames judged by eye (9 dead, 4 escaped). The
  region was set from the banners measured on 2 of these trials (204348, 212204); the other 11 were held
  out. No trial began again after the banner within 75 s.
- On the laptop the trial now ENDS at the banner, as it always did at 1920x1080: 3.1-4.2 s earlier than
  before for deaths, 5.2-8.6 s earlier for escapes.
`trial_timeline` keeps version 6 (lead's decision 2026-12-15: no re-digest), so old laptop evidence keeps
`outcome: ""` (unknown) and new trials get one. `tests/test_match_result_banner.py` pins the measured boxes.

Not verified / open:
- 16:10 is known for ONE setting (`HUDConstrainedAspectRatio=False`, HUD and menu scale 100): trial HUD
  `box`, menus `width`. Whether `HUDConstrainedAspectRatio=True`, other HUD / menu scales, 4:3 or 21:9
  change that is not known; the arbiters still decide from the frames, the preferences only break ties.
- Not aspect-aware yet (listed, not changed): optical-flow and exit-gate HUD masks (`motion_flow.
  MASK_BOXES`, `exit_gate.EXCLUDE`, the place / view-shift masks) are fixed fractions - at 16:10 under
  `height` the portrait column ends at x 0.105 and the perks start at 0.81, still inside them; learned
  exit-gate models store keypoints as frame fractions and `exit_gate.similarity` assumes 16:9 pixels
  (a model harvested at 16:9 is not comparable with a 16:10 frame); `mouse_yaw` falls back to 9/16 when
  the session has no resolution; the stored-video name mask (`learn_capture.stored_video_mask`) is the 16:9
  rectangle - `capture/regions.privacy_mask_rects` gives the union over every candidate for the real
  client size (wiring is the lead's).
- FOV: perception takes the ini `FieldOfView` as the HORIZONTAL angle (`motion_flow` focal and yaw
  rate, exit-gate bearings, place-recognition bearings). Measured once at the default 95 (focal from the
  footage: hfov 90-99). Whether the key changes the SURVIVOR camera at all (the 87-103 slider is described
  for first-person killers) is open; at 16:10 the horizontal angle is the same only if the game keeps
  the horizontal FOV (Unreal's default). One recording decides both: see DATA_COLLECTION.md S6 step 6.

## Log probing workflow (obsolete for maps)
DBD's log files are encrypted (8.0 bits/byte). We do not decrypt them, so no map or state rule can come
from the log; the section is kept only for history. **Never** add rules for lobby information the
player cannot see (killer, perks, add-ons, offerings before reveal). See docs/FAIR_PLAY.md.

## Match state (needed to know WHEN to look)
`perception/state_machine.py` fuses process presence, `ScreenObserved` (classifier) and verified log
events with hysteresis (3 agreeing observations). The classifier publishes the intro camera as
`in_match_survivor` (confidence x 0.75) so IN_MATCH starts with the intro (the HUD appears ~6 s later).
