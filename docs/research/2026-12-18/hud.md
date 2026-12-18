# The HUD portrait column: what it reads wrong, and a forward fix (lane m21/hud, 2026-12-18 night)

Labels: MEASURED (a script on the owner's recordings / a copy of the knowledge folder), EYE (I looked at strips in
scratch, one rater), READ (a document / the code), GUESS. Scripts: `docs/research/2026-12-18/hud/` (`uv run`,
`PYTHONPATH=<that folder>`, `DBM_USER_DIR=<scratch copy>`). Crops, strips, EYE labels (session, time, slot, state) and
per-read tables live in the lane's scratch folder only and are deleted at the end; only aggregate numbers and the method
are written here. Only frames inside `playback.safe_video_windows(..., samples=None)` are read; the portrait crop stops
left of the name column, and every strip looked at has the name column blacked out again.

STATUS: stop rules and split written (this commit), BEFORE the first measurement of the reader.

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

## Results

(not yet measured)
