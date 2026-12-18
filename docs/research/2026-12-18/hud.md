# The HUD portrait column: what it reads wrong, and a forward fix (lane m21/hud, 2026-12-18 night)

Labels: MEASURED (a script on the owner's recordings / a copy of the knowledge folder), EYE (I looked at strips in
scratch, one rater), READ (a document / the code), GUESS. Scripts: `docs/research/2026-12-18/hud/` (`uv run`,
`PYTHONPATH=<that folder>`, `DBM_USER_DIR=<scratch copy>`). Crops, strips, EYE labels (session, time, slot, state) and
per-read tables live in the lane's scratch folder only and are deleted at the end; only aggregate numbers and the method
are written here. Only frames inside `playback.safe_video_windows(..., samples=None)` are read; the portrait crop stops
left of the name column, and every strip looked at has the name column blacked out again.

STATUS: stop rules and split written (ef20c1b) before the first measurement; the fix frozen in cb9a83e; the held-out
half scored ONCE (Results below). Verdict: the m21 reader is much better on hooks, but one criterion read strictly fails
by one read and it misses two teammate deaths - it is OFF in the live app (`hud_reader.PORTRAITS_M21_LIVE = False`, re-exported by `pipeline`) and
in every digest (`trial_timeline.PORTRAITS_M21_FROM = None`); one line each turns it on. The lead decides.

## Leads (from docs/research/2026-12-18/compass.md, EYE, one rater, development sessions)

- (a) a CARRIED teammate's icon read as "hooked": 19 of 174 teammate hook spans ended in "carried" within seconds.
- (b) the player's OWN hook missed by the timeline: 3 of 30 control frames showed the player on the hook (+1 her own
  sacrifice / escape light).
- (c) known: own-status flicker; the live 13-hook storm on one slot (not reproduced by recordings); laptop (2560x1600,
  16:10, trial HUD in the 16:9 "box") against desktop (1920x1080).

## Material and the split (MEASURED, `h0_split.py`, before any reader number)

Survivor trials of the copied timeline (trial_timeline v6 evidence): 85, all with video; 83 with safe windows; 80 not
starved. Split by SESSION. The 73 sessions with a teammate hook cue that lane m21/compass split keep EXACTLY its split
(its keyframed lists + `numpy.random.default_rng(20261218).permutation`, first half development) - its held-out half
was never read, so it stays clean. The other sessions (3 without a hook cue, and 2026-12-17_231806 / _232952, digested
after the compass split) get `default_rng(20261219).permutation`, first half development.

- development: 39 sessions, 39 trials (desktop 3 sessions / 3 trials)
- held out: 39 sessions, 41 trials (desktop 6 sessions / 7 trials)

The lists are printed by `h0_split.py` and saved in scratch `out/split.json`. Laptop and desktop are in both halves.

## Method

**Code path.** The thing measured is `perception.hud_reader.PortraitTracker` exactly as `PerceptionPipeline` drives it
(the live app, `--replay` and the trial_timeline learner share that code): reads every >= 0.5 s on `in_match` frames,
`reset(learn_refs=real_start)` at the trial start, the trial HUD layout of the recorded resolution (16:9 at 1920x1080,
the decided "box" at 2560x1600, from the copied calibration), and the pipeline's `force_own` calls (progress label
"downed" / "carried", the result screen) replayed at the times the timeline recorded them. Decoding the whole pipeline
(OCR, flow, heart) for every trial twice would cost hours; instead `h1_scan.py` decodes each trial ONCE at the pipeline's
cadence and keeps the four portrait crops per read (scratch only), and `h2_replay.py` runs the tracker - today's and the
changed one - over the stored crops. Faithfulness is CHECKED, not assumed: today's tracker replayed this way must give
the timeline's own stored portrait events (own status items of confidence 0.7, `survivor_hooked` / `survivor_sacrificed`
cues) - the agreement is reported per trial; a trial where it does not agree is named.

**Truth set (EYE, one rater, blind).** Moments are drawn per half by `h3_sample.py` from three sources, then shuffled; a
moment is a strip of the four portraits at t-1 s, t, t+1 s (enlarged, no reader output on the sheet), and ALL FOUR slots
of a moment are labelled: healthy, injured, downed, carried, hooked (incl. struggle), dead (skull / sacrificed), escaped,
disconnected, other / unsure. Sources: (U) uniform random reads inside safe windows; (S) reads stratified by today's RAW
per-read class (downed / carried / hooked / dead, own slot and teammates separately); (C) moments where today's raw class
or debounced state changes, plus the timeline's progress-label own statuses. Seeds: development 1, held out 2. Target:
>= 25 slot-labels per true state per half where the recordings hold them; fewer are reported as they are. Per state
and per machine the counts are reported.

**Events (EYE).** Per trial and slot, a RUN is a stretch in which today's raw read is anything but a face for >= 1 s
(merged across gaps < 3 s); each run is judged from a strip (one frame per second, at most 16, evenly spaced) for the
true number of hook STARTS in it (0 or 1; a sacrifice in the same run is the same hook). A reader hook event (the
tracker's `SURVIVOR_HOOKED` for teammates, its `PlayerStatusObserved(HOOKED)` for the own slot) is matched to the run
of its slot that contains it (+-2 s). Wrong runs: a FALSE hook (a reader hook in a run with no true hook start, a second
reader hook in a run, or a reader hook in no run) and a MISSED hook (a true hook start with no reader hook). The
MatchModel's count is the reader's teammate hook cues after its 4 s same-cue de-duplication (`CUE_DEDUPE_S`). Known
blind spot: a true hook whose icon reads as a FACE in every read is in no run (measured instead by the uniform sample:
true hooked read as healthy / injured).

**Control.** A reader that knows nothing: per trial the same number of hook events as today's reader, at uniformly random
times inside the trial's safe windows, on random teammate slots (seed 3); scored by the same run matching. And the
confusion table of the constant reader "healthy / injured" (the majority answer). A table full of healthy must not look
good: per-state recall is reported, never a pooled accuracy alone.

## Stop rules (written before the first measurement)

1. **Truth set**: built on development first; the held-out truth set is drawn by the same script (seed 2) and labelled
   BEFORE any held-out reader output is computed or looked at (the sheets carry no reader output in either half).
2. **Development** (free to look at): causes of (a) and (b), the fix, its thresholds - all chosen on development only.
3. **Held out, scored ONCE** after the fix is frozen and committed. The fix is wired into the live default only if ALL of:
   - teammate FALSE hook runs after <= 0.5 x before (or after = 0 if before < 4),
   - teammate MISSED hook runs after <= before + max(1, 5 % of the true teammate hooks),
   - own hooks: missed after < before (if before > 0), false own hooks after <= before,
   - per-read precision of "hooked" (teammates and own separately) after >= before, and per-read recall of every true
     state after >= before - 5 points (n permitting: a state with n < 10 is reported, not judged),
   - the reader beats the random-timing control on teammate hook runs (both false and missed lower).
   Otherwise the change stays OFF (a flag, default the old behaviour) and the note says why. No tuning after the score.
4. **Conservative**: when unsure, the reader says nothing new ("unknown" / no event), never a hook.
5. **The bill**: trial_timeline's version is NOT bumped by this lane. The fix reaches the live pipeline and `--replay`;
   the learner keeps today's behaviour under v6 unless a forward-only path exists that leaves a re-run of an old session
   unchanged; otherwise the extract time of three sessions is measured and the bump is left to the lead.

## Method changes made on the development half (before the held-out half was sampled)

- **Runs of the new reader too.** Runs drawn from today's reads alone have no truth where only the new reader sees a
  glyph: its events there would count FALSE by construction. `h4b_extra_runs.py` adds the uncovered pieces of the new
  reader's glyph runs (labelled blind, like the rest); on the held-out half `h4_runs.py held v6 new` draws runs from
  BOTH readers in one go.
- **Hook episodes.** A run that begins on the hooked icon continues the previous run of its slot when that one ended on
  it (a hook misread as a face for a few seconds splits it in two), and two runs whose windows touch share the moment
  between them (the after tile of one is the first tile of the next): one hook start, not two (`h5_score.episodes`).
  Both readers are scored with the same rule.
- **Teammate deaths** are scored too (`score_deaths`): a slot is dead when one of its runs shows the skull; a
  `survivor_sacrificed` cue for a slot that never shows one is FALSE, a dead slot without one MISSED.
- **The held-out truth sample** gets a fourth source (N): 40 of the NEW reader's debounced state changes, so that its
  own mistakes can be drawn as well as today's. Reader outputs of the held-out half were COMPUTED to draw these
  strata (today's raw classes and changes, the new reader's changes) - not looked at; rule 1 said "computed or looked
  at", so this is a deviation from its letter, stated here. No score of the held-out half was printed before every
  held-out label was written.
- **Labelling errors.** On development, a second look at moments where a reader disagreed with the label found seven
  truth moments (2, 30, 69, 102, 110, 141, 143: slots shifted when typing) and one run (64: a hook in one tile of a
  200 s run) labelled wrong; they are corrected (marked `pass2` in the scratch label file). That second look was
  driven by disagreements, so the development numbers lean towards whatever reader was being checked. On the held-out
  half the truth sheets are labelled twice, both passes blind, and a disagreement between the passes is settled by a
  third look at the strip; runs are labelled once, and every run longer than 60 s (where a hook can hide in one tile)
  is opened as a denser strip - all before the score, never with reader output.

## Results

### What was wrong (development half, EYE on strips + MEASURED features, one rater)

- (a) carried read as hooked: the vertical pie-edge line of the portrait (the stage timer) touches the carried figure,
  and the largest light component then has the hook's tall shape. Also: a hook split into fragments read as carried,
  white hair read as a glyph, the ESCAPE door read as carried / hooked (false teammate hooks after an escape), and a
  killer-power status icon (figure in a starburst) read as hooked after a down.
- (b) own hook missed: the red ring around the own portrait and warm scenery pass the skin test, so the hook read as
  "injured"; and `_NEXT["injured"]` has no "hooked", so after a MISSED carry (2026-11-11_004523, 816-864 s) the own
  hook was never accepted. A slot without a start portrait (white hair) got a false terminal "dead" from carried
  misreads (4 slots); a second, front-facing skull read as "unknown".
- The fix (`hud_reader.classify_slot` / `glyph_shape` / `match_glyph`, `PortraitTracker`): the glyph is the UNION of the
  light components inside a disc of 0.40 x height with the pie edge removed, matched against tight per-state shape
  templates (aspect, fill, height, top, red) measured on development; a glyph is checked BEFORE skin; anything light that
  fits no template is "unknown" (never a hook); a face that does not match its own start portrait (< 0.25) is unknown; a
  teammate hook needs "carried" right before it; a teammate death needs 5 agreeing reads; the escape door breaks streaks;
  the own slot accepts a hook after healthy / injured / downed when 6 reads agree. `legacy=True` runs the v6 code bit for
  bit (MEASURED: events, states and raw classes identical on all 80 replayed trials of both halves).

### Held-out labelling (EYE, one rater, all before the score)

- Truth: 220 moments x 4 slots. Two blind passes on the sheets differ in 7 of 880 slot-labels. The third look at the six
  disputed tiles, enlarged, showed that the small tiles also misled where both passes agreed (two slots typed "hooked"
  were injured faces), so - still before any score - all 220 moments were labelled again from enlarged tiles, and that
  pass is the truth. It differs from pass 1 in 17 of 880 slot-labels (1.9 %), mostly healthy / injured and "?".
- Runs: 460 (drawn from both readers' glyphs), labelled once. All 104 runs longer than 60 s were opened as dense strips
  (40 reads, `h4c_dense_runs.py`): 21 labels changed, 8 of them GAINED a hook (a short last hook before the skull in a 120-660 s run, or a
  second / third hook in a 500-640 s run). A 14-tile strip is not enough for long runs.
- Truth counts (slot-labels, laptop / desktop): own healthy 59/15, injured 50/5, downed 19/4, carried 11/2, hooked 31/13,
  dead 7/0; teammates healthy 233/62, injured 145/33, downed 28/5, carried 15/2, hooked 43/6, dead 66/12, escaped 7/0.
  Carried and downed stay below 25 on both machines; the desktop has 6 trials only.
- Faithfulness of the replay (MEASURED): today's tracker replayed over the stored crops gives 586 of the 624 portrait
  events the stored timeline holds (93.9 %; development 92 %); 23 of 41 trials differ, most by 1-2 events, the worst
  (2026-11-09_222643) by 8. The run scores cover the 39 trials that have runs.

### Held-out score (MEASURED against EYE, n as given, one rater; `h5_score.py held v6 new`, printed once)

Hook RUNS, 39 trials (33 laptop, 6 desktop). FALSE = a reader hook with no true hook start (or a second one); MISSED = a
true hook start with no reader hook:

| | teammates true | FALSE | MISSED | own true | FALSE | MISSED |
|---|---|---|---|---|---|---|
| v6 (today), laptop | 144 | 15 | 15 | 67 | 0 | 10 |
| v6 (today), desktop | 34 | 0 | 0 | 11 | 0 | 0 |
| m21, laptop | 144 | 0 | 1 | 67 | 0 | 0 |
| m21, desktop | 34 | 0 | 0 | 11 | 0 | 0 |
| control: v6's counts at random times (mean of 20) | 178 | 138.9 | 138.9 | 78 | 55.1 | 65.2 |

All of today's errors are on the laptop (16:10 "box" HUD). MatchModel teammate-hook count minus EYE, trials per
difference: v6 {-4: 1, -2: 1, -1: 1, 0: 31, +1: 4, +3: 1}; m21 {-1: 1, 0: 38}.

Teammate deaths (`survivor_sacrificed` per slot; 36 dead slots): v6 36 cues, 0 FALSE, 0 MISSED - but one of them came
132 s before any skull (a false early death that happened to be on a slot that died later); m21 34 cues, 0 FALSE,
2 MISSED. Diagnosis after the score (EYE + MEASURED, no tuning): in one the skull showed for 4 reads and then the slot
went empty (the 5-read rule never fired); in the other the skull came in the last read of the trial window (the v6 cue on
that slot was the early false one).

Per moment, the debounced STATE in effect at t (recall; laptop and desktop together):

| true state | own v6 | own m21 | teammates v6 | teammates m21 |
|---|---|---|---|---|
| healthy | 72/74 | 72/74 | 279/295 | 287/295 |
| injured | 53/55 | 53/55 | 162/178 | 164/178 |
| downed | 19/23 | 22/23 | 29/33 | 29/33 |
| carried | 10/13 | 12/13 | 15/17 | 15/17 |
| hooked | 32/44 (8 as injured, 4 as carried) | 41/44 | 42/49 | 44/49 |
| dead | 0/7 (6 shown hooked) | 0/7 (7 shown hooked) | 76/78 | 76/78 |
| escaped | - | - | 0/7 (7 shown carried) | 0/7 (7 shown healthy) |
| precision of "hooked" | 32/39 | 41/49 (7 are the own death) | 42/47 | 44/48 |
| precision of "carried" | 10/14 | 12/15 | 15/31 | 15/18 |

The read's own class (recall): own hooked 25/44 -> 43/44 (v6 read 18 as carried), own carried 11/13 -> 12/13, own downed
19/23 -> 22/23; teammates healthy 283/295 -> 290/295, injured 165/178 -> 166/178, hooked 43/49 -> 47/49, dead 72/78 ->
75/78, escaped 0/7 -> 7/7, carried 17/17 -> 16/17 (one carried read became "unknown"); precision of a teammate "carried"
read 17/37 -> 16/16, of "hooked" own 25/26 -> 43/43, teammates 43/45 -> 47/48.

### The stop rules, applied

- teammate FALSE hook runs 15 -> 0 (<= 7.5): PASS
- teammate MISSED hook runs 15 -> 1 (<= 15 + 9): PASS
- own: missed 10 -> 0, false 0 -> 0: PASS
- precision of "hooked", teammates and own, state and read: all higher: PASS
- recall of every true state (n >= 10) >= before - 5 points: PASS for the debounced state; for the read's own class,
  teammate "carried" 17/17 -> 16/17 is -5.9 points at n = 17: FAIL by one read
- beats the random-timing control on teammate hook runs: PASS (0 / 1 against 139 / 139)

The rules said "per-read recall" without saying which of the two tables; choosing the reading after the score is what
the rules exist to prevent, so the strict one counts. Together with the two missed teammate deaths (not covered by a
rule, but a loss the MatchModel would feel: the HUD is its authority for lost survivors), the m21 reader stays OFF:
`PerceptionPipeline(portraits_legacy=None)` and every low-level caller that does not choose (`classify_slot`,
`PortraitTracker`, `tools/hud_probe.py`: `legacy=None`) follow `hud_reader.PORTRAITS_M21_LIVE = False`, the learner follows
`trial_timeline.PORTRAITS_M21_FROM = None`. No threshold was changed after the score.

### The bill (MEASURED)

trial_timeline stays at version 6. With the reader OFF nothing that is digested changes. If the lead switches it on
for new sessions (`PORTRAITS_M21_FROM = "<full session timestamp>"`, see C1 below), old sessions keep the v6 reader: a re-run of trial_timeline (`h6_rerun.py`) on
copies of three sessions (2026-12-15_222445, 2026-12-14_225434, 2026-12-17_182201) with the merge base 9212a62 and with
this branch writes the same items (all but the `eval` item's timing fields), 46-52 s per session on the laptop
(decoding included, 4350-5090 analysed frames each). Both re-runs differ from the STORED evidence in the same way
(manual labels and a placed alignment merged at digest time, a map read and a trial end from code changed since without
a bump) - not this change. A version bump with the m21 reader for every session would cost about that per session
(the stored eval statistics give a median of 98 s of perception stages per session, 2.8 h over 102 sessions, decoding
excluded) and is left to the lead.

Readers of the portrait output downstream (named from the brief, not re-read; effects GUESS): `mouse_yaw`'s
foreign-camera intervals (own downed / carried / hooked: more own hooks found means less turn-rate data, in the safe
direction), `trial_pictures`' lasting windows and `playback`'s SPAN_STATUSES (fail closed: more own statuses hide more),
`audio_cues` labels (15 false teammate hook labels fewer per 39 trials, cleaner hook-scream examples), `leg_footage`.

### Not verified

The live app (only recordings replayed); the killer HUD; HUD scales other than 100 and languages other than English;
what the killer-power starburst icon means (labelled "p", 2 slot-labels and some runs); the live 13-hook storm (not in
any recording); own-status flicker on the live HUD; one rater for every label; desktop numbers rest on 6 trials.

The truth labels are GONE: the (session, time, slot, state) tables of both halves, the run labels and every strip were
deleted with the lane's scratch folder at the end, as the brief asked. A future score needs new labels. What they cost
(READ from the lane's tool-call timestamps, one AI rater): the held-out half took 72 contact sheets (two blind passes
and an enlarged pass of the 220 truth moments, 460 runs, 18 dense strips of the long runs), viewed in about 17 minutes
of wall-clock time; the development half 45 sheets in about 28 minutes, with the reader work in between. A human rater
would take longer (GUESS). Next time, keep the label table of a held-out set OUTSIDE git, in the owner's knowledge
folder, and only if the owner agrees: it holds times and slots of their matches (no pixels, no names).

## Before it is switched on

The reader is merged OFF (2026-12-18). What must hold before `hud_reader.PORTRAITS_M21_LIVE = True` and
`trial_timeline.PORTRAITS_M21_FROM = "<stamp>"`:

- **C1, the cut for digests is a full timestamp.** A cut by DATE (`session_id[:10] < FROM`, the first version) gives
  the old output on re-extraction only for sessions recorded before that day; a session recorded on the day of the cut
  but already digested under v6 would be re-extracted with the new reader under the same version. So FROM is a full
  session timestamp (`YYYY-MM-DD_hhmmss`) later than the newest session digested under v6. Built now and inert while
  FROM is None (tests/test_hud_portraits_m21.py): `trial_timeline.portraits_legacy` accepts only a full timestamp as
  the cut (anything else: v6 for everyone); a session whose id does not begin with a timestamp never gets the new
  reader; and the eval item of a session read by the m21 reader says `portraits: m21` (a v6 extraction writes no mark,
  so its output stays what it was).
- **C2, the two lost teammate deaths.** In 2 of 36 held-out deaths the `survivor_sacrificed` cue never comes: the
  lost-survivor count stays one low for the rest of that trial and the sacrifice sound loses its label. Seen (after the
  score, not tuned): the skull showed for 4 reads and the slot then went EMPTY, so `DEAD_AGREE` (5) was never reached;
  and a skull in the last read of the trial window. Design, not on the used-up held-out half: "a skull for k reads and
  then an empty slot = dead", with the result screen (SACRIFICED / DEAD under MATCH RESULT) as the last word for a slot
  that never got its cue. k is chosen on development data and the rule is scored ONCE on matches recorded after
  2026-12-18. Pinned today as a known loss in `tests/test_perception_portraits.py`
  (`test_m21_a_teammate_skull_needs_dead_agree_reads`), so that the fix changes that test knowingly.
- **C4, what nobody has seen.** The reader has never run on the owner's screen live: the live 13-hook storm on one slot
  and the own-status flicker are in no recording, so only a live session can show them (`--learn`, the dashboard open,
  compare the HUD with the app's log). The one failed criterion (per-read recall of a teammate "carried" read, 16 of 17)
  needs a second rater or a fresh held-out set before it can be called noise. HUD scales other than 100, languages
  other than English, the killer HUD and the TAB overlay are unseen.
- **The shipped reader is pinned.** `tests/test_hud_legacy_pin.py` holds the v6 reader's states and tracker events on
  drawn scenes (tests/hud_icons_v6.py: the old drawings of 9212a62 and the m21 icons), with values taken by running
  the code of 9212a62 itself; a SHA-256 over every value catches any drift of the bit-identical path.
