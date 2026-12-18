# A compass from a hooked teammate's aura? (lane m21/compass, 2026-12-18 night)

RESEARCH ONLY. Nothing in `src/`, no learner, no event type, nothing for the app (the reviewer's frame R1-R6 below).
Labels: MEASURED (a script on the owner's recordings / a copy of the knowledge folder), EYE (I looked at contact sheets
in scratch), READ (a document), GUESS. Scripts: `docs/research/2026-12-18/compass/` (`uv run`, `PYTHONPATH=<that folder>`,
`DBM_USER_DIR=<scratch copy>`). Bearings, spans, hook points, crops and contact sheets live in the lane's scratch folder
only and are deleted at the end (R2, R4); only aggregate numbers and the method are written here (R3).

STATUS: done - STOPPED at step 0 by its written rule (stop rules and split were committed before the first measurement, 723f396). Verdict: NO-GO.

## The fair-play frame (the reviewer's conditions, not negotiable)

- This is the first work in the project that looks at another player's aura. As RESEARCH on the owner's own recordings
  it is allowed under R1-R6; in the APP it needs the owner's explicit yes, which does not exist. Nothing is built for the app.
- R1 step 0 first: prove the aura appears with no perk, from the HUD's "hooked" until unhook / death, at any distance (EYE).
  If it depends on a perk: say so and stop.
- R2 bearings and hook points in memory / scratch only, deleted at the end.
- R3 into git and this note ONLY aggregate numbers and the method: no per-trial bearing tables, no hook positions, no
  crops, no contact sheets.
- R4 contact sheets stay in scratch and are deleted; only frames inside `playback.safe_video_windows` (never a spectated
  span, an Esc menu, anything after the own death / escape); the HUD name column blacked out again on everything looked at.
- R5 stop rules and the held-out split are written here BEFORE the first measurement; controls: time-shuffled bearings and
  a wrong-trial bearing set.
- R6 scripts here, the note here; nothing in `src/`.
- Neighbours that must be named and counted, never tuned away on held-out data: a CARRIED teammate's aura (the killer's
  place: nothing is read while ANY slot reads carried), the KILLER's aura from perks (Kindred: near the hook, in exactly
  this window), downed / moving teammates' auras (Bond, Empathy ...), hook auras (Saboteur), object auras (gates,
  generators, chests, totems), the HUD's own hooked icon. One accepted killer or carried aura in held-out data = NO-GO,
  no tuning afterwards.

## Material and the split (MEASURED, `c0_spans.py split`, before any reader number)

83 survivor trials in the copied timeline; 83 with video, 81 with safe video windows (`safe_video_windows(...,
samples=None)`: after an Esc menu the picture stays CLOSED - stricter than the Routes page), 78 not starved, 75 with at
least one teammate hook cue (373 cues), in 73 sessions. Measured field of view (RULES.md C): desktop 95.4 deg, laptop 96.1 deg.

Split by SESSION: the 11 trials with the player's own keyframes keep the odometry lane's split (development 2026-12-15_212701,
2026-12-16_103224, 164926, 225158, 2026-12-17_112007; held out 2026-12-15_221311, 2026-12-16_130138, 222953,
2026-12-17_104951, 113232, 115841). The other 62 sessions: `numpy.random.default_rng(20261218).permutation`, first half
development. Result: development 36 sessions, held out 37 (lists in scratch `out/split.json` and printed by the script;
both machines in both halves: development 3 desktop sessions, held out 6).

## Stop rules (written before each step's first measurement)

- **Step 0 (R1, does the aura exist as described)**: spans = from the timeline's `survivor_hooked` cue of slot k (v4+ rule:
  a down / carry of that slot before it) until slot k reads anything but hooked twice in a row (2 Hz portrait reads of
  the stored video with `PortraitTracker`, references learned at the real trial start); a read is USABLE when the own
  status is healthy / injured (timeline AND own slot), no other teammate slot reads hooked / carried / downed, and the
  frame is inside the safe windows. EYE on development trials only, contact sheets of sampled usable span frames (>= 60
  frames from >= 8 trials, both machines if any) and of control frames (nobody hooked / carried / downed, same trials).
  GO if: (a) a hooked teammate's aura is visible in >= 50 % of sampled span frames, (b) a look-alike in <= 5 % of control
  frames, (c) it shows in >= 6 of 8 sampled trials, (d) it is seen at least once FAR (figure under 30 px high at 1280 px,
  or behind a wall). It cannot be proven from pictures that no perk is involved; if it shows in nearly every trial over
  weeks of play, a perk would have to be in every loadout - the note says what was seen and asks the owner.
  Otherwise STOP after step 0.
- **Step 1 (reader)**: built and frozen on development trials only. EYE audit of EVERY accepted candidate on development
  (or, if more than 400, every accepted frame of 8 trials + a uniform sample of 200 others), counted as: the hooked
  teammate / another teammate / the killer / a carried figure / a hook / an object / the own character / HUD / other.
  Continue to steps 2-5 only if on development precision (the hooked teammate) >= 90 %, zero killer or carried accepts,
  and recall (usable span frames with a bearing / usable span frames where the aura is visible by EYE) >= 40 %.
  Held out: ONE scan after the freeze; EYE audit of every accepted candidate of held-out trials (or every one of 10 trials
  + a uniform sample of 200). ONE killer or carried aura accepted in held-out = NO-GO for the whole idea.
- **Step 2 (fixed far point)**: per span with >= 10 bearings over >= 10 s: world bearing = camera heading (counted yaw x the
  trial's turn rate, the route's own heading record) + picture bearing; fit ONE fixed point per span and track piece (no
  fit across the player's own carry / hook) by least squares on the bearing residuals; report the residual RMS per span.
  GO if the median span RMS is <= 6 deg AND both controls (bearings shuffled in time within the span; another span's
  bearings by relative time on this track) give a median RMS >= 2x the real one. Scored on held-out spans.
- **Step 3 (does it see heading jumps)**: only trials with the player's own keyframes (`Anchor.source == "player"`).
  Truth heading = counted heading + the solved turn of `solve_route` through the player's points (the truth ledger's
  load); error track e(t) = counted - truth. Two readings of the compass: (A) ABSOLUTE - the hook's position is where the
  player later UNHOOKED that teammate (the `hook` interaction of the timeline, on the solved route); e_aura(t) = counted
  world bearing - bearing from the camera to that point; (B) RELATIVE - the point fitted from the bearings (step 2);
  both e and e_aura centred per span. Corrected error = e - e_aura. Controls: e_aura from time-shuffled bearings and from
  another span's bearings. GO ("worth asking the owner") if on HELD-OUT keyframed trials: median |corrected| < 0.5 x
  median |uncorrected| (pooled over bearings, AND corrected < uncorrected in >= 2/3 of spans), both controls leave it at
  >= 0.9 x uncorrected, coverage (step 4) >= 60 s in the median trial, and no killer / carried aura was accepted.
- **Step 4 (coverage)**: report only - seconds with a usable bearing per trial (median, p10, p90), spread over the trial,
  seconds within 60 s after the player's OWN unhook / carry end.
- **Step 5 (verdict)**: the step 3 rule. Otherwise say exactly what it is good for, or that it is nothing.

## Results

### Verdict per step

| step | verdict against its rule | one line |
|---|---|---|
| 0 the aura exists as described | **FAIL -> STOP** | the hooked teammate is identifiable in 13 of 66 sampled span frames (rule: >= 50 %) and in 8 of 29 trials (rule: >= 6 of 8); on the current setup (the laptop, December) it is drawn in the SAME salmon red as the killer's aura, which is on screen in the same seconds near the same hook |
| 1 reader | not run (step 0 stopped) | by EYE a reader could not have met "zero killer accepts": the killer's and the hooked teammate's auras share colour and silhouette class, and the killer often stands at the hook |
| 2-4 | not run | held-out data were never read (no held-out frame, span or bearing) |
| 5 verdict | **NO-GO** | nothing worth asking the owner for in its current form; see "What it would take" |

### Step 0 material (MEASURED, `c0_spans.py scan dev`, development sessions only)

- 174 teammate hook spans in 36 development trials; 112 CONFIRMED (no "carried" read of the slot inside the span, >= 6
  hooked reads in a row, ended by an unhook, a death or the 135 s cap). 19 spans ended in "carried" a few seconds after the
  cue: the cue was the carried icon misread as hooked - exactly the carried-teammate neighbour; they are excluded.
- Confirmed span length: median 18.7 s, p90 46.9 s (teammates are unhooked fast).
- USABLE seconds (exactly one teammate hooked, nobody else hooked / carried / downed, own status healthy / injured, inside the
  safe windows), per trial: **median 35 s, p10 0 s, p90 83 s** (desktop 3 trials, median 53 s; laptop 33 trials, median 34 s).
  Why reads were not usable (2 Hz reads): another slot hooked / carried / downed 1153, the own status 717, the slot not
  hooked 227, outside the safe windows 101. This is BEFORE any visibility: the aura can only give a bearing while it is
  inside the 96 deg picture. So even a perfect reader could not have met the step-5 coverage line (>= 60 s in the median trial).

### Step 0 EYE (contact sheets in scratch, deleted; development trials only)

66 usable span frames sampled round-robin over 29 trials (3 per span at most) and 30 control frames (random times inside the
safe windows, >= 15 s from every span and hook cue, all teammate slots read healthy / injured), 16 sheets, plus 8 time strips
of single spans (every 0.5-3 s; two of them the last 20-30 s before the player's OWN unhook, i.e. walking toward the hook).
Every frame: the 16:9 box, the name column blacked out again, the top-right score feed blacked out too (a third-party
overlay notification once printed a friend's name there - nothing of it was kept or written).

What the game draws (EYE; colours as on these recordings, `ColorBlindMode = 0` everywhere, aura colours are customisable since
10.0.0 and the recorded settings do not include them):

| look | when | what it is (EYE reasoning) |
|---|---|---|
| a dark round vignette (disc) with an orange, flame-textured hook and a small hanging figure inside | from the HUD's hook cue for about 3 s (three strips at 0.5-1 s steps: 3.0 s each), then a small orange hook icon without the disc for about 0.5-1 s | the hook notification: where the teammate hangs. The killer's figure is often drawn right beside it (just after hooking the killer stands at the hook) |
| orange, flame-textured standing / hanging figure, persistent, also far (under 30 px high at 1280 px) | desktop (November): through the whole span (strip of 54 s: visible in most frames where it is in view; approach strip: small far figure, the hook reached later) | the hooked teammate's aura - on the DESKTOP recordings |
| salmon-red figures, walking, crouching, once a quadruped with a tail | laptop and desktop, only while someone is hooked; near the hook (beside the disc, at the hook when the player arrives, at the hook in the approach strips) | the KILLER's aura (shape: the quadruped; motion: walks away from the hook; the killer itself stands at the hook when the player arrives in strips 3, 4 and 5) |
| salmon-red upright figure that stays in one place for many seconds while another salmon figure walks off | laptop (December), after the disc | most likely the hooked teammate on the laptop - drawn in the SAME colour as the killer |
| light-blue / white figures (laptop), yellow figures (desktop) | only while someone is hooked | other teammates' auras |
| flat yellow rectangles | span AND control frames | window auras (consistent with a window-aura perk, READ docs/research/2026-12-14/5_game_rules_as_evidence.md 3.20) |
| white "tombstone" blobs | desktop | unknown objects (not identified) |

Tally of the 66 span frames (EYE, one rater; a frame can hold several):

| | desktop (5 frames) | laptop, 0-4.5 s after the cue (21) | laptop, later (40) | all (66) |
|---|---|---|---|---|
| hooked teammate IDENTIFIABLE (disc, or the orange figure) | 4 | 9 | **0** | **13 (20 %)** |
| salmon-red figure (the killer, or on the laptop possibly the hooked teammate - not separable by colour) | 0 | 11 | 17 | 28 (42 %) |
| other teammates' auras | 1 | 8 | 13 | 22 |
| unsure | 0 | 0 | 2 | 2 |
| trials with an identifiable hooked teammate | 2 of 2 | 6 of 14 | 0 of 24 | **8 of 29** |

Controls (30 frames): 0 red / orange / salmon figures in the 26 valid ones; teammates' auras 0; window rectangles yes.
**4 of 30 control frames were NOT valid**: three show the PLAYER herself on the hook (the timeline said healthy / injured and the
raw slot read without its start-of-trial portrait missed it) and one her own sacrifice / escape light. One span frame (S32) is
also probably the player's own hook. The "usable" rule therefore leaks own-hook frames; it would have needed the
`PortraitTracker` references for the own slot too.

Against the rule: (a) 20 % < 50 % FAIL; (b) 0 / 26 PASS; (c) 8 of 29 trials FAIL; (d) far: yes (desktop) PASS. **STOP.**

Perk dependence (R1): cannot be decided from pictures. The same perk icons show in nearly every trial of each machine (EYE;
icons not named - **"unknown"** per the brief). What was seen is CONSISTENT with an aura perk that, while anyone is hooked,
shows the other survivors and the killer near the hook (READ 5_game_rules 3.23, Kindred as of 10.2.0) and with a window-aura
perk; whether the base game itself shows a hooked teammate map-wide - the premise of this lane - is the owner's question 1.

### Neighbours that appear in the recordings (named and counted, R-list)

| neighbour | seen? | count / note |
|---|---|---|
| CARRIED teammate | the HUD side: yes | 19 of 174 development spans were a carried icon misread as "hooked" (they end in "carried" within seconds); excluded. Whether a carried teammate's aura is drawn: not looked for |
| KILLER's aura (perk-like) | **yes, often** | in 28 of 66 span frames a salmon-red figure; identified as the killer in at least 4 of the 66 (the quadruped; a salmon figure beside the hook disc in three) and in the strips (a figure walking off the hook; the killer standing at the hook when the player arrives, 3 of 3 approach strips); on the laptop the hooked teammate has the same colour |
| downed / moving teammates | yes | 22 of 66 span frames (light blue / white on the laptop, yellow on the desktop) |
| hook auras | the hook itself is drawn inside the hook notification (orange flames) | every disc |
| object auras | yes | yellow window rectangles in span and control frames; white blobs on the desktop (unknown) |
| the HUD's own hooked icon | yes | in the portrait column every span (and the hooked icon in the disc) |
| the own character | yes | her Visual Terror Radius heart is red, inside her box |

### What it would take (not done; for the lead)

- On the DESKTOP recordings (November, 9 sessions) the hooked teammate is orange and the killer salmon: a colour reader could
  separate them there, and the aura is persistent. But those are old recordings of the other PC; the current setup draws them
  alike. A reader is only thinkable if the owner's game shows the hooked teammate in its own colour (aura colours are a
  setting) - and it still would have to reject a killer standing at the hook, which is common (strips 3, 4, 5, 7).
- Coverage is short anyway: 35 s of "exactly one teammate hooked and nobody carried" in the median development trial, before
  the picture's 96 deg cuts it further (step-5 line: 60 s).
- The hook notification (disc, about 3 s) is the cleanest picture of "where the hook is", but in those seconds the killer is
  nearly always at the hook and its aura is drawn beside the disc.

### For the owner (plain words; the lead asks, the yes / no is the lead's)

1. When a teammate is hooked, do you see THEIR aura (the person on the hook) through walls the whole time they hang, from
   anywhere on the map, without any perk? Or only the short hook notification (a dark circle with a burning hook for about
   three seconds)? On your laptop recordings the person on the hook and the killer look the same colour (salmon red).
2. Which aura perks do you usually run (for example Kindred, Bond, Windows of Opportunity, Empathy)? Your recordings show
   teammates and the killer near the hook only while someone hangs, and window outlines all the time.
3. The numbers the yes / no needs: usable time per trial median 35 s (p10 0, p90 83) before facing; the hooked teammate
   identifiable in 20 % of sampled hook-span frames, 0 % on the laptop later than 4.5 s after the hook; a killer-coloured
   figure in 42 %; held-out data untouched, so a later attempt can still be scored cleanly.

### Not verified

- Every visual statement is EYE, one rater, development trials only; the colours are as recorded on these two setups.
- Whether the laptop's upright salmon figure is the hooked teammate rests on ONE strip (two figures, one static, one walking off).
- Whether the November / December difference is the machine's aura-colour setting or a game patch: unknown (both machines'
  recorded settings hold no aura colour; desktop = November only, laptop = December only).
- Perk loadout: unknown.
- Steps 1-5 were not run: no reader, no bearing, no fixed-point fit, no heading comparison, no held-out score.

### Deleted at the end (R2, R4)

Scratch `...\scratchpad\m21\compass`: spans (hook times per trial), contact sheets, strips, zoom crops, keys and the copied
knowledge folder were deleted when this note was written (see the lane report). No bearing and no hook point was ever
computed. Nothing from the recordings is in git.

STATUS: done (stopped at step 0 by its rule).
