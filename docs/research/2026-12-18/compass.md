# A compass from a hooked teammate's aura? (lane m21/compass, 2026-12-18 night)

RESEARCH ONLY. Nothing in `src/`, no learner, no event type, nothing for the app (the reviewer's frame R1-R6 below).
Labels: MEASURED (a script on the owner's recordings / a copy of the knowledge folder), EYE (I looked at contact sheets
in scratch), READ (a document), GUESS. Scripts: `docs/research/2026-12-18/compass/` (`uv run`, `PYTHONPATH=<that folder>`,
`DBM_USER_DIR=<scratch copy>`). Bearings, spans, hook points, crops and contact sheets live in the lane's scratch folder
only and are deleted at the end (R2, R4); only aggregate numbers and the method are written here (R3).

STATUS: in progress (stop rules and split written before the first measurement).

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

(filled in as the steps run)
