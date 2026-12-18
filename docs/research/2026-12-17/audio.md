# Lane m20/audio: sound cues and the terror radius on two machines (2026-12-17 evening)

Labels: MEASURED (a script on recordings), READ (a document), GUESS. Every measurement ran on a COPY of the owner's knowledge folder
(`scratchpad\m20\audio\user\knowledge`, 99 sessions with `audio_cues` evidence, copied 19:35) and read the owner's recordings without writing
to them. Machine = session date: 2026-11 = desktop (1920x1080, MainVolume 40), 2026-12 = laptop (2560x1600, MainVolume 60) - checked
in two `meta.json` files. Scripts: `scratchpad\m20\audio\scripts\` (measure1.py, bench2.py, hb_measure.py, agg_run.py, eqcheck.py).

## Verdict
- Re-measurement (goal 1): DONE. 99 sessions now (22 desktop, 77 laptop) against 9 then. On WHOLE held-out trials (78 trials, 13 h,
  10 folds by session) today's unchanged detector passes the bar on the laptop for gates powered (97 % / 91 %), gate opened (74 % / 82 %)
  and sacrifice (63 % / 82 %); generator and hook miss by a point (79 %). Nothing passes on the desktop: its 2.0 trial-hours cannot
  (rule of three). The learner's own snippet test says 41-73 % for every cue because its background snippets are too short - it is the
  test, not the detector, that withholds.
- Aggregate (goal 2): PARTLY. Byte-equal section, 288 s -> 128 s (first run 198 s). Under 30 s is impossible with identical output
  (measured floor); a design that gets there changes the numbers - lead's call. `rejected.LAZY_S` is still needed.
- Better detector (goal 3): dense negatives NO-GO, game-rule priors NO-GO (by the written rules), embedding not triggered. Thresholds
  chosen on whole training trials (d): GO on the laptop - all five cues pass there (82 / 81 / 89 / 86 / 83 %), the desktop's 2 h still
  cannot. A wider hook search window (e) makes the hook pass on BOTH machines and across them (85 % / 74 %); committed separately as a
  PROPOSAL. (d) and (e) together were not measured.
- Terror radius (goal 4): GO to keep lighting the meter as today - 77-80 % balanced accuracy within and across machines, control 49 %.
  Tiers stay uncalibrated.
- Storage (goal 5): proposal with numbers - whole-trial band steps (0.58 MB per trial) so the learner can measure what the bench
  measures; widen hook snippets by 1.2 s if (e) is taken. Nothing changed, no version bump.
- No cue may be published on this lane's word: candidates for the lead / fair-play reviewer are listed in "Proposals" at the end.

## 1. Then and now (MEASURED)

### Data
| | then (HANDOFF) | now: desktop | now: laptop | now: all |
|---|---|---|---|---|
| clean sessions with evidence | 9 | 22 (14 still with sound; 4 of them starved) | 77 (65 with sound) | 99 |
| trials / trial-hours | - | 15 / 2.78 h | 67 / 11.03 h | 82 / 13.81 h |
| generator labels / confirmed | 14-34 | 38 / 38 | 250 / 250 | 288 / 288 |
| hook | ~65 / 34 | 62 / 45 | 301 / 202 | 363 / 247 |
| sacrifice | few | 14 / 11 | 63 / 46 | 77 / 57 |
| gates powered | few | 4 / 3 | 32 / 25 | 36 / 28 |
| gate opened | few | 4 / 3 | 31 / 26 | 35 / 29 |
| background snippets (6 s) | - | 298 | 1885 | 2183 |

### Snippet test: leave one session out, today's detector unchanged (threshold chosen inside the training folds)
Detection on confirmed held-out examples; false alarms on held-out background snippets; precision estimated as the learner does
(`evaluate_cue`: rule-of-three upper bound on the false alarms).
| cue | then: det / prec | now all: det, FA in bg-h, prec | test desktop | test laptop | train desktop -> laptop | train laptop -> desktop |
|---|---|---|---|---|---|---|
| generator | 53 % / 24 % | 64 % (185/288), 6 in 1.82 h, **73 %** | 58 %, 2 in 0.25 h, 28 % | 65 %, 4 in 1.57 h, 77 % | 51 %, 3 FA, 75 % | 58 %, 2 FA, 28 % |
| hook | 47 % / 11 % | 76 % (187/247), 3 in 1.21 h, **73 %** | 71 %, 0 in 0.17 h, 39 % | 77 %, 3 in 1.05 h, 71 % | 72 %, 12 FA, 48 % | 64 %, 0 FA, 37 % |
| sacrifice | 67 % / 6 % | 82 % (47/57), 0 in 0.61 h, **41 %** | 64 %, 0 in 0.08 h, 7 % | 87 %, 0 in 0.52 h, 39 % | 85 %, 0 FA, 38 % | 64 %, 0 FA, 7 % |
| gates powered | 33-50 % / 3-5 % | 96 % (27/28), 0 in 1.52 h, **50 %** | 3/3, 0 FA, 7 % | 96 %, 0 FA, 49 % | 84 %, 0 FA, 45 % | 3/3, 0 FA, 7 % |
| gate opened | 33-50 % / 3-5 % | 86 % (25/29), 0 in 1.82 h, **52 %** | 3/3, 0 FA, 8 % | 85 %, 0 FA, 51 % | 65 %, 0 FA, 45 % | 3/3, 1 FA, 6 % |

What limits the snippet test is not the detector: it is the BACKGROUND. A 6 s background snippet has only 6 - pattern - background seconds
that can be scored (3 s for the generator, 1 s for the sacrifice: 17 %), so 2183 snippets (3.6 h of sound) give 0.6-1.8 h of scorable
background per cue. With 0 false alarms the rule of three still allows 3 / 1.5 h = 2/h, against 2.6 gate events per trial-hour: the
gates cannot reach 80 % on snippets whatever the detector does. Whole held-out trials are the honest test (section 1b).

### 1b. Whole held-out trials (the honest test; MEASURED, `bench2.py` + `bar.py`)
78 trials with full, unstarved sound (11 desktop = 2.00 trial-hours, 67 laptop = 11.03 trial-hours; 4 desktop sessions were refused
for missing audio blocks). 10 folds by session: the UNCHANGED learner (fit only) trains on the evidence of the other ~91 sessions, every
learned model is run as if it published over the whole trial (from 20 s before IN_MATCH, the detector's own firing logic, refractory
and game-rule earliest times), and its cues are matched to the HUD-derived moments as `tools/audio_cue_bench.py` does. Batch scoring is
checked equal to the streaming `CueDetector` on one trial (same 5 cues at the same nanosecond). Detection counts ALL labels (also the
hook labels the sound never confirmed); "false" = a cue no HUD label explains. prec-est = the bar's estimate (rule-of-three upper bound
on the false alarms of these trial-hours).
| cue | test laptop: det / FA per h / prec-est | test desktop: det / FA per h / prec-est | train desktop -> laptop | train laptop -> desktop |
|---|---|---|---|---|
| generator | 63 % / 3.6 / 79 % fail | 56 % / 3.0 / 67 % fail | 64 % / 2.4 / **84 % pass** | 56 % / 3.5 / 64 % fail |
| gates powered | 97 % (31/32) / 0 / **91 % pass** | 3/3 / 0 / 50 % fail (2 h) | 84 % / 0.8 / 69 % fail | 3/3 / 0 / 50 % fail |
| gate opened | 74 % / 0.2 / **82 % pass** | 3/3 / 2.0 / 30 % fail | 90 % / 0.5 / 78 % fail | 3/3 / 2.0 / 30 % fail |
| hook | 65 % / 4.4 / 79 % fail | 60 % / 3.0 / 80 % fail (79.97) | 67 % / 6.3 / 74 % fail | 62 % / 3.0 / **80 % pass** |
| sacrifice | 63 % / 0.5 / **82 % pass** | 57 % / 0 / 73 % fail (2 h) | 73 % / 0.7 / **81 % pass** | 50 % / 0 / 70 % fail |
All folds, both machines (13.03 h): generator 62 % / 3.5 per h / 78 %; gates powered 97 % / 0 / 92 %; gate opened 76 % / 0.5 / 74 %;
hook 65 % / 4.1 / 80 %; sacrifice 62 % / 0.5 / 84 %. Plain precision (hits / (hits + false)): 79 / 100 / 81 / 81 / 89 %.

Controls (MEASURED): the real detector's cues against labels moved by U(20, 60) s: 0-7 % "detection" (3 seeds; generator 4 %, hook 3-6 %,
sacrifice 1-7 %, gates 0 %) against 62-97 % on the true labels. Training control (positives re-extracted at shifted times): section 3.

The desktop's 2.00 trial-hours cannot pass the bar for a rare cue whatever happens: with 0 false alarms the rule of three allows
1.5 per hour. What the desktop needs (GUESS from these rates, 10-minute trials): gates powered ~8 trial-hours (~48 trials) with 0
false alarms; sacrifice ~3 h (~6 more trials) with 0; hook a few more trials at today's rate; gate opened cannot pass at 2 false
alarms per hour (the game-rule prior removes all 4 desktop ones, section 3). The desktop is not played any more (the laptop is the
owner's machine now), so "both machines" may never be met on the desktop.

The generator's "false alarms" are partly real: 34 of its 46 lie in a stretch where the HUD counter was unread and had DROPPED by the
next reading (31 have no counter reading within 30 s). Scoring against that bracket would pass it (87 % on the laptop) - but the
brackets are so long that shifted brackets still "detect" 50 %: that scoring is rejected, the point-label numbers above stand.

## 2. The aggregate: same section, faster (MEASURED)
Section JSON (the learner's output + its metrics, `json.dumps(sort_keys=True)`) on the 99-session copy: byte-equal before / after (`cmp`).
| | before (HEAD 71d225e) | after |
|---|---|---|
| full aggregate, first run (writes the steps caches) | 288 s (with profiler) | 198 s |
| full aggregate, caches present | - | **128 s** |
| reading the evidence (`_load`) | 90 s (2982 file opens + FFT) | 5 s (99 cache files) |
| peak private bytes of the aggregate | 359 MB | 381 MB (+22 MB: the memoised example patch tables, one cue at a time) |
What changed: patches and rises vectorised (bit-identical to the per-step code: tested on synthetic worlds with silence / dropouts and on
400 real snippets), one scatter product per model shared by the three shrinkages, memoised example patch tables, and a per-session
band-steps cache (`<evidence>/audio_cues/<session>/steps_cache.npz`, 39.5 MB for all 99 sessions = 0.48 MB per trial, checked against each
snippet's size and mtime, written whole, deleted with the session's sidecars by a re-extraction or a purge).

**Under 30 s with identical output is not possible** (MEASURED floor): the held-out test fits one model per session and cue (390 fits),
and each fit builds the background scatter of ~20 000 rows x 240-480 features from scratch because the background folds are assigned by the
snippet's GLOBAL index (`k % 5`): removing one session reshuffles every fold. That is ~2.2 TFLOP of scatter products (25 s) + 9 342
solves (21 s) + fold combinations (12 s), all of which change in the last bits if computed in any other order. A design that reaches the
goal (GUESS, about 15-25 s; not built): folds by session (`hash(session) % 5`), per-session scatter statistics computed once per aggregate,
every held-out fit = total minus its session (O(d^2)). The numbers then change (other folds, other summation order) - the lead decides
whether a section that is not byte-equal is acceptable. Until then `rejected.LAZY_S` is still needed (128 s > 60 s).

## 3. A better detector: stop rules written BEFORE the experiments
Scored on whole held-out trials, 10 folds by session (each session tested once, never trained on), thresholds chosen inside the
training folds, false alarms per trial-hour, per machine of the test session; a cue counts as passing only if it passes on test
sessions of BOTH machines.
- (a) dense negatives (training background = the whole trials of the training sessions instead of 6 s snippets, +-15 s around every
  labelled moment left out): GO if false alarms per trial-hour fall by >= 30 % with <= 5 points of detection lost, for the generator
  and the hook; else NO-GO.
- (c) game rules as priors, from what the HUD has shown BEFORE the sound (causal): gates powered only when the HUD counter shows <= 1
  generator left; gate opened only >= 15 s after the HUD counter reached 0; sacrifice only after a hook was seen in this trial;
  generator not after the counter reached 0. GO per cue if false alarms fall by >= 50 % with <= 2 points of detection lost.
- (b) a pretrained embedding: only if, after (a) and (c), the best cue is still under 80 % whole-trial precision AND a model with a
  licence I read (MIT / Apache-2.0 / BSD) costs <= 10 ms of CPU per second of sound at 2 threads. GO if precision gains >= 10 points
  for >= 2 cues on held-out sessions of both machines.
- (d) added after (a) and (c) were measured, rule written before running it: the threshold per cue chosen by an inner 5-fold
  whole-trial cross-validation on the TRAINING sessions only (lowest threshold whose inner prec-est >= 85 % with detection >= 50 %,
  else the learned one). GO if the generator and the hook reach prec-est >= 80 % on the laptop's held-out trials with detection
  >= 50 %, and no cue that passed falls below the bar.
- Control for every variant: labels shifted by U(20, 60) s (random sign), positives re-extracted from the full sound at the shifted
  times, scored against the shifted labels: detection must fall to the chance level (false-alarm rate x match window).

## 4. Terror radius "audible" across the two machines (MEASURED, `hb_measure.py`)
59 214 labelled half-second windows (16 853 "present" by the visual heart) from 73 sessions (9 desktop, 64 laptop). Shrinkage LDA on
the 48 presence features as the learner fits it; the threshold is chosen on the TRAINING sessions only (the learner's own number chooses
it on the pooled held-out scores, slightly optimistic).
| test | AUC | balanced accuracy | per-session balanced acc. p10 / p50 / p90 | confusion tp / fn / fp / tn |
|---|---|---|---|---|
| leave one session out, desktop sessions | 0.853 | 77.4 % | 0.71 / 0.74 / 0.86 | 1886 / 761 / 1166 / 5938 |
| leave one session out, laptop sessions | 0.869 | 80.2 % | 0.69 / 0.81 / 0.87 | 11545 / 2661 / 7337 / 27920 |
| leave one session out, all | 0.866 | 79.8 % | 0.69 / 0.81 / 0.87 | 13431 / 3422 / 8503 / 33858 |
| train desktop -> test laptop | 0.869 | 80.1 % | 0.68 / 0.81 / 0.86 | |
| train laptop -> test desktop | 0.853 | 76.9 % | 0.71 / 0.74 / 0.85 | |
| control: each session's labels rotated by 25-75 % of its length | 0.488 | 49.0 % | 0.44 / 0.50 / 0.57 | |
Verdict: "audible" is as good across machines as within one (9 desktop sessions trained a model that does 80 % on the laptop), and the
control falls to chance. It may keep lighting the meter as today (confidence <= 0.5, "near", never metres). It is NOT a precise signal:
about 20 % of the windows without the heart are called "audible" (fp 8503 of 42 361), and one session in ten is under 70 %.
Distance tiers stay uncalibrated: nothing in the data gives a distance (the heart only says present / absent), so no calibration can be
shown on held-out sessions; the terciles remain an intensity ordering.

### 3. Results (MEASURED, whole held-out trials, 10 folds by session)
| variant | generator det / FA per h / prec-est | hook | gate opened | sacrifice | gates powered | verdict |
|---|---|---|---|---|---|---|
| today's detector (laptop / desktop) | 63 % / 3.6 / 79 % ; 56 % / 3.0 / 67 % | 65 / 4.4 / 79 ; 60 / 3.0 / 80 | 74 / 0.2 / 82 ; 3 of 3 / 2.0 / 30 | 63 / 0.5 / 82 ; 57 / 0 / 73 | 97 / 0 / 91 ; 3 of 3 / 0 / 50 | - |
| (a) dense negatives, all test trials | 68 % / 4.1 / 77 % | 64 / 4.6 / 79 | 76 / 0.4 / 76 | 62 / 0.5 / 84 | 97 / 0 / 92 | **NO-GO**: false alarms +17 % (gen), +11 % (hook) |
| (c) game-rule priors, all test trials | 59 % / 3.2 / 80 % | unchanged (no rule removes one) | 71 / 0.2 / - (FA 6 -> 2, 2 hits lost) | unchanged | unchanged (no FA) | **NO-GO** by the rule: gen FA -9 %; gate opened FA -67 % but -6 points detection |
| training control: positives at label + U(20,60) s | 3 % / 11.1 | 2 % / 9.7 | 4 % / 8.2 | 1 % / 12.6 | 3 % / 6.4 | falls to chance, as it must |
| (d) threshold per cue from an inner 5-fold whole-trial CV on the training sessions (pre-registered; today's hook window) | 58 % / 2.7 / **82 %** (laptop); 56 / 1.5 / 75 (desktop) | 62 / 3.6 / **81** ; 58 / 3.0 / 80 | 61 / 0 / **86** ; 2 of 3 / 0.5 / 33 | 63 / 0.5 / **83** ; 50 / 0 / 70 | 100 / 0.1 / **89** ; 3 of 3 / 0 / 50 | **GO on the laptop**: all five cues pass there; nothing passes on the desktop (2 h); shifted-label control 0-7 %. Needs whole-trial training data in the app (proposal 3) |
| (e) hook search window -1.4 .. +0.8 s instead of -0.8 .. +0.2 s (decided from the alignment BEFORE running: 56 of 247 confirmed hook onsets (23 %) sat on an edge of today's window - the hook itself is a hard cut ~1.3 s before the HUD says hooked; no stop rule was written down for it, measured once; today's snippets already hold that window, matching kept at today's windows) | unchanged | **74 % / 3.5 / 85 %** (laptop 74 / 3.8 / 83, desktop 73 / 2.0 / 86) | unchanged | unchanged | unchanged | hook **passes on both machines** in folds; shifted-label control 3-4 % |
(c) note: the gate-opened rule removed all 4 desktop false alarms and lost 2 laptop hits where the HUD had not shown "0 generators"
15 s before - exactly where the sound would be worth most (HUD unread). A prior that needs the HUD silences the sound's best use.

(b) a pretrained embedding: NOT run - its own rule did not trigger (after (a) and (c) the best cues are above 80 % on whole trials:
gates powered 91-92 %, sacrifice 82-84 %, gate opened 82 % on the laptop). Licences READ on 2026-12-17 for later: EfficientAT
(fschmid56/EfficientAT, MobileNetV3 audio taggers) - LICENSE file "MIT License, Copyright (c) 2022 Florian Schmid"; YAMNet - lives in
tensorflow/models, whose LICENSE is Apache License 2.0 (the YAMNet README itself states no licence, and the weights' own hosting terms
were NOT read); README: 16 kHz mono, 0.96 s patches with 0.48 s hop, 1024-d embedding, 3.7 M weights, 69.2 M multiplies per patch
(GUESS ~5-10 ms of CPU per second of sound at 2 threads - not measured). BEATs, PANNs, CLAP: not read.

## 5. How sound is stored (MEASURED sizes; proposals, nothing changed)
Per trial today: 2.85 MB of positive snippets + 5.11 MB of background snippets (16 kHz mono int16; 6 s each, one per 12 s, at most 30 per
session) + 0.48 MB of the new steps cache. 79 of 99 sessions still have their full sound next to the video; 20 have only snippets.
1. **The background snippets limit what the app can conclude, not the detector.** Only 6 - pattern - background seconds of a 6 s
   snippet can be scored (17-50 %), so the learner's own held-out test sees 0.6-1.8 h of background per cue and its rule-of-three bound
   holds every cue under 80 % (section 1), while whole trials show three to four cues above the bar on the laptop. Proposal: store the
   WHOLE trial as band steps (24 bands x 10 per s, float32: 0.58 MB per 10-minute trial; float16 0.29 MB) and let `evaluate_cue` count
   false alarms on whole held-out trials, exactly as `bench2.py` does. Then the background snippets could shrink (say 10 per session,
   1.7 MB per trial, kept raw for a future learned feature), saving ~3.4 MB per trial net. Bill: a version bump of `audio_cues`;
   re-extraction only for the 79 sessions with sound (MEASURED ~20 s each in the bench's caching pass, ~26 min of worker time); the 20
   older sessions keep v3 evidence (the learner must take both). Aggregate: + about 470 000 steps scored per cue (GUESS +10-20 s).
2. **Hook snippets are a little short.** Today's 6.2 s hook snippet allows a search down to -1.4 s and no further; (e) shows the
   window matters. If the lead takes (e), widen the snippet to the new window's need (-4.0 .. +3.4 s: +1.2 s, +19 % of the hook
   positives, ~+0.2 MB per trial). Old snippets stay valid for (e) as they are (the fit clamps to the snippet).
3. Sample rate / mono: no evidence that either limits anything - every cue's band lies under 7 kHz (features stop at 7 kHz) and the
   cues are trial-wide (no direction to keep). Lead / lag: generator, gates and sacrifice onsets sit inside their windows (2 %, 0 %, 2 %
   on an edge).

## Proposals for the lead (nothing publishes on this lane's word; the fair-play reviewer looks first)
1. Candidates by the numbers on whole held-out trials: gates powered, gate opened, sacrifice (laptop only - the desktop's 2 trial-hours
   cannot pass anything rare), and the hook with the wider window (e) (both machines, both cross directions). The app itself will keep
   all of them withheld until its learner measures false alarms on whole trials (proposal 3) - or the lead decides that this bench is
   the held-out test.
2. Take or drop commit "PROPOSAL ... hook search window" (training only, no version bump).
3. Whole-trial band steps as `audio_cues` evidence (section 5.1): a version bump; ~26 min of worker time for the 79 sessions with
   sound; +0.58 MB per trial, and the background snippets may shrink.
4. Aggregate under 30 s (section 2): only by giving up byte-equality (folds by session + per-session statistics). Until then keep
   `rejected.LAZY_S`; the measured time is 128 s (with caches) on 99 sessions.

## Not verified
- The FA counts take the HUD as the truth: a real cue the HUD missed counts as a false alarm (34 of 46 generator "false alarms" lie
  where the counter was unread and then had dropped), and the HUD's false hooks count as misses. Both make the numbers pessimistic.
- Desktop numbers rest on 11 trials (2.0 h); "both machines" there is a statement about 3 gate events.
- The live detector was not run in the app; the batch firing logic was checked equal to `CueDetector` on one trial only.
- Peak memory and times were measured while other lanes ran on the laptop (times vary +-30 %).

## Round 2 (2026-12-17 night): the learner measures it itself - `audio_cues` v4

**The round-1 scripts in `docs/research/2026-12-17/audio/` are a RECORD of the v3 learner**: they ran at commit 0769dcb and are
kept unchanged (`git checkout 0769dcb` to run them). Under v4: `measure1.py` no longer runs (it calls `audio_cues._crossings` and
`_neg_stride`, removed with the v3 snippet test); `bench2.py` runs but no longer measures "fit only" (`held_out_quality` is gone,
setting it does nothing, so its aggregate runs the whole v4 judgement); `agg_run.py` / `eqcheck.py` compare sections that v4 changes
on purpose. The v4 measurements of round 2 come from `tools/audio_cue_bench.py` and the learner itself.

The lead's decisions: the bench above is not the app's test; the learner keeps whole trials and judges itself on them (proposal 3); the
wider hook window is a TRAINING window; folds by session with per-session statistics; "both machines" becomes PER SETUP.

### What was built
- **Evidence (v4).** Per trial: the 24 log bands of the game's sound, 100 ms steps, from 20 s before the trial to its end, float32
  (`trial_NNN.npy`, 96 bytes per step = 0.58 MB per 10 minutes), written whole next to the evidence document, with an item `trial_steps`
  {trial, file, first_ns, s0_ns, end_ns, opening, steps, moments}. `moments` are the HUD-derived labels of that trial. Process loopback
  only (`audio_game_only` as before). Never from a starved stretch: a trial whose sound is not complete (`training.audio16k` refuses it)
  or that is longer than an hour keeps no steps and the summary says why. The files are sidecars: counted in the extracted-data
  budget (`kept_bytes`), deleted with the evidence on re-extraction or purge. A rejected trial's steps go with its other items
  (`store.evidence` sieves by `trial`; tested). A session whose media are gone keeps its v3 evidence, is never pending again and does
  not hold up the pruner (digest skips it as "media already pruned"; tested). A digest stopped or ended inside the new extraction leaves
  no record of audio_cues for that session, and the next digest completes it with whole files (tested, both ways).
- **Setup key** (`cues.setup_of`): what the session's meta records that changes the sound: `MainVolume`, `UseHeadphones`,
  `ResolutionSizeX/Y` from the game's own settings (the recorder stores them; the live app gets them from `GameSettingsObserved`). No
  audio device is recorded and process loopback is opened at a fixed 48 kHz, so nothing about the device is in the key. The resolution is
  there because it is what tells the two machines apart in the meta (desktop vs laptop) and the machine changes the output chain; it is
  NOT a claim that resolution changes the game's sound. Pooling one way: a key that records less (older sessions: only `MainVolume`)
  may feed a fuller key that agrees on what it records, never the reverse; an empty key feeds nothing.
- **Aggregate** (`audio/cue_folds.py`): 10 outer folds by session, 5 inner folds; every model is fitted only on sessions of other
  folds (the background statistics are summed per fold cell so each model's are exact for what it may see). The threshold of a setup
  in an outer fold is chosen on the INNER whole-trial scores of that setup's training trials: the lowest threshold with detection
  >= 50 % and `H / (H + F + 3)` >= 85 % (TARGET). It is then applied, unchanged, to the fold's held-out trials. A held-out trial whose
  fold found no such threshold publishes nothing - its moments count as missed. Score: hits / false alarms / trial-hours of the
  streaming detector's own firing (refractory, earliest times, mute before the trial; batch == `CueDetector`, tested) on WHOLE held-out
  trials, matched to the HUD moments as `tools/audio_cue_bench.py` does.
- **Bar, minimums and control - written into the code before the first aggregate of this procedure on real evidence, not changed
  after** (only the wording of the withheld reasons was made more exact after the first results). Not blind: round 1's whole-trial bench
  numbers were known when MIN_TRIAL_H and MIN_LABELS were set (correction, review of m20, N3); both can only WITHHOLD a cue, never
  publish one:
  `published` for a setup when its held-out detection >= 50 %, precision estimate `H / (H + F + 3)` >= 80 %, at least 3.0 trial-hours
  and 12 labels. Why 3 h: the rule-of-three bound on false alarms at 3 h is 1 per trial-hour, the order of the false-alarm rates measured
  in round 1 (0-4 per h), so below 3 h the bound alone, not the detector, would decide. Why 12 labels: a detection measured on 12
  moments has a standard error of about 14 points - less and "50 %" is a coin. Control: every label moved by U(20, 60) s (fixed per
  session and moment, random sign); its "detection" must stay within 10 points of the chance a detector firing at its rate would have;
  any cue that fails (with >= 12 moved labels) makes the section `trusted: false` and nothing is published anywhere.
- **Live** (`audio/cues.py`, `audio/learned.py`): the detector takes the thresholds of ITS setup (exact key first, else the fullest
  judged key that pools into it). Unknown setup -> nothing published, health says "waiting for the game's settings (sounds are judged
  per setup)"; a setup never judged -> "never tested on <setup>"; withheld -> "not trusted yet on <setup>". Never "listening" for a
  withheld cue (tested). The guards stay: no cue out of silence or a dropout, none before the earliest time, de-duplication per (cue,
  source), and the HUD stays the authority (`match_model._on_cue`: a sound counts generators only while the counter cannot be read and
  a sacrifice only while the status column cannot be read).

### What a published cue lets the pane show, and why the player could perceive it
The detector listens to the game's own sound from the game's own process - the sound the player hears in their headphones at that
moment - and only for sounds the game plays to every survivor (the generator-done chime, the gates-powered siren, a gate opening, the
hook and sacrifice sounds every survivor hears). It says nothing about where the sound came from, nothing about the killer, and nothing
the player did not just hear.
- gates powered (published on the laptop setup): the pane marks the exit gates "powered" and the generator count 0 - only while the HUD
  counter cannot be read; the player heard the siren.
- gate opened and hook (published on the laptop setup): TODAY they change nothing the player sees. The match model adds a `CueView`
  to its snapshot (`match_model._on_cue`), the bridge counts it (`cueSeq`, `lastCue` in `ui/views/live.py`) and no QML reads either
  (correction, review of m20, N1: an earlier version of this note promised "a line in the pane's recent-events list" - there is no such
  list). Only `--headless` prints the last cue in its status line. The localizer ignores every sound cue (`localizer._on_cue`, review 11),
  and the offline timeline is built from the picture alone. Before anything starts to READ the hook: its margin is thin - 84.0 %
  estimated precision against the 80 % bar on the learner's own held-out score, and on the 8-session live check below 21 of 49 hooks
  (43 %) with 9 false (5.9 per trial-hour; the bar's estimate H / (H + F + 3) = 64 %): it must be re-checked on new trials first.
- generator done and sacrifice: withheld. If they passed, generator done would lower the count and mark the generator being repaired as
  done (only while the counter cannot be read); sacrifice would add a lost survivor (only while the status column cannot be read).

### Results (MEASURED on the copy `scratchpad\m20\audio\user4\knowledge`: 79 sessions with sound re-extracted at v4, 78 whole trials,
13.03 trial-hours; the 4 starved desktop trials of round 1 refused again: "sound incomplete")
Setups: `1920x1080, volume 40, headphones` (desktop, 11 trials, 2.00 h) and `2560x1600, volume 60, headphones` (laptop, 67 trials,
11.03 h). Section trusted (every control at chance).
| cue | setup | thr | held-out det | FA per trial-h | prec-est | lag vs HUD | control det / chance | verdict |
|---|---|---|---|---|---|---|---|---|
| gates powered | laptop | 0.5 | 32/32 = 100 % | 0.09 (1) | 88.9 % | +0.93 s | 0 % / 0.9 % | **published** |
| gate opened | laptop | 0.8 | 23/31 = 74 % | 0 | 88.5 % | +0.63 s | 0 % / 0.6 % | **published** |
| hook | laptop | 1.1 | 184/301 = 61 % | 2.9 (32) | 84.0 % | +0.53 s | 5.7 % / 3.3 % | **published** |
| generator | laptop | - | 32/250 = 13 % | 0.73 (8) | 74.4 % | +0.62 s | 0.4 % / 1.0 % | withheld: in 51 of 67 trials no threshold reached the target on the fold's training trials |
| sacrifice | laptop | 0.9 | 19/63 = 30 % | 0.18 (2) | 79.2 % | -10.2 s | 1.7 % / 0.6 % | withheld: detection 30 %, 19 of 67 trials without a threshold |
| hook | desktop | 0.9 | 44/60 = 73 % | 1.5 (3) | 88.0 % | +0.55 s | 1.7 % / 4.0 % | withheld: needs about 1.0 more trial-hours (has 2.0 of 3.0) |
| generator | desktop | - | - | - | - | - | - | withheld: no threshold reached the target on its training trials (32 moments in 11 trials) |
| gates powered, gate opened, sacrifice | desktop | - | - | - | - | - | - | withheld: too few moments (3, 3, 14) to choose a threshold inside the folds |
(The thresholds column is the FINAL threshold, chosen on the outer scores of all of that setup's trials; the held-out numbers come from
the per-fold thresholds. So the PUBLISHED threshold was itself never scored on a trial it did not see: the verdict measures the
PROCEDURE (choose a threshold on training trials, apply it to new ones), not the number the live app uses (review of m20, N3). Since the
review the published threshold is never below the lowest threshold a fold chose and was scored with: gate opened 0.8 -> 0.9 (all ten
folds chose 0.9, so 0.9 is the threshold its held-out 74 % was measured at); gates powered 0.5 and hook 1.1 unchanged. Lag = the sound's cue minus the HUD moment; the sacrifice sound leads the skull by ~10 s, as known.)

Against round 1's bench: gates powered and gate opened agree; the hook now passes on the laptop (61 % / 84 %) where the unchanged
detector missed by a point (the training window (e) and per-setup thresholds); generator and sacrifice fall. Why (MEASURED in the
section, interpretation GUESS): the honest test asks more - a threshold must reach 85 % estimated precision on whole TRAINING trials
of the same setup before it is used, and a fold that cannot find one publishes nothing. The generator's plain precision is ~79 % (its
"false alarms" are partly real completions the HUD missed, round 1), so most folds find no threshold. The sacrifice has only 57
examples; models fitted without two folds of ten are weaker, and 19 trials had none.

### The bill (MEASURED on this laptop, other lanes running; the worker runs at idle priority, so the owner's times may be longer)
- Re-digest (extraction): 79 sessions with sound in 400 s (6.7 min, 4.5 s mean, 10.1 s max per session) - the lead's estimate was ~26
  min. Sessions without sound keep their v3 evidence (only 2026-12-01_120000 here, video only).
- Size: 46.5 MB of trial steps for 13.03 trial-hours = 0.595 MB per 10 minutes; `evidence/audio_cues` 665 MB (v3) -> 723 MB (v4).
- Aggregate: first run after the re-extraction 118.8 s (59.8 s of it fills the per-session step cache of the background snippets, once);
  then 49.9 s, and 39.5 s after sharing the trial medians between cues and vectorising the remaining loops (section byte-identical,
  checked). Every change of one session re-runs the whole aggregate (folds cannot be updated incrementally), so a change of one session
  costs one aggregate plus that session's cache fill (~1 s). The owner's v3 section on the copy says 300 s.
- Peak private bytes: aggregate 606-709 MB; extraction 809 MB (measured before the float32 changes to `audio16k` / `log_bands`).
- `rejected.LAZY_S`: keep it. The cost check is automatic per section (`aggregate_s` > 60 s waits for the next match); `audio_cues` now
  stays below it (~40 s) and so is rebuilt right after a rejection, but the aggregate grows with the trial-hours (~3 s per trial-hour
  here), so it will cross 60 s again at ~20 trial-hours (~40 more laptop trials). Nothing to edit.

### Final measurements (after the game closed at 23:45; every run gated on the game, DBM_USER_DIR = the scratch copy)
- Tests: `tests/test_audio_cue_folds.py`, `test_audio_cues.py`, `test_audio_learners.py`, `test_digest_worker.py`: 112 passed, rc 0
  (before and after merging `main` at 466e298); `ruff check .` rc 0.
- Aggregate, final code: 37.6 s and 34.6 s (two runs), peak private 705 MB; the section's numbers are identical to the one above
  (only the reasons' wording changed).
- Extraction of the longest session (2026-12-14_164517, two trials, 22.7 min of trial): 10.9 s, peak private 672 MB (float32 path).

### Live check (C): the real streaming `CueDetector` on whole held-out laptop trials (MEASURED)
`tools/audio_cue_bench.py` (now with `--recordings`, read-only), 8 laptop sessions picked by crc32 of their id (not by length), 1.53
trial-hours. For each: the learner aggregates WITHOUT that session (37.8-51.6 s), the cues published for the session's setup are loaded
as the app loads them, and the trial's sound is streamed in 10 ms blocks through the app's resampler and the live detector (muted before
IN_MATCH, told the trial start). Matched against the HUD moments as before.
| cue | verdict on all 8 | labels | hits | false | FA per trial-h | median lag vs HUD | the learner's own held-out score on the SAME 8 sessions |
|---|---|---|---|---|---|---|---|
| gates powered | published | 4 | 4 | 0 | 0 | +1.0 s | 4 / 4, 0 false |
| gate opened | published | 4 | 3 | 0 | 0 | +0.8 s | 4 / 4, 0 false |
| hook | published | 49 | 21 (43 %) | 9 | 5.9 | +0.5 s | 25 / 49 (51 %), 10 false |
| generator | withheld (8 of 8) | 30 | 0 | 0 | 0 | - | (7 of 12 on its thresholded folds) |
| sacrifice | withheld (8 of 8) | 14 | 0 | 0 | 0 | - | (5 of 6 on its thresholded folds) |
- A withheld cue never published anything (0 events over all 8 sessions: the detector scores a withheld model but cannot publish it).
- No false alarm in the first 10 s of any trial.
- The hook: on these 8 sessions it would NOT pass the bar (21 / (21 + 9 + 3) = 64 %), and the learner's own held-out score on the
  same sessions says the same (51 %, 10 false). So the streaming path agrees with the learner and this sample is harder than the
  average (all 67 laptop trials: 61 %, 2.9 per h). 1.53 trial-hours is too small to judge the hook on its own; it is published on
  the learner's 11 trial-hours. The lead should know the spread: per-session false alarms 0-3 per 10-15 minute trial (at 69, 175, 220,
  304, 478, 492, 498, 506, 552 s into trials).
- The withheld reasons the bench saw per session, e.g. generator: "held-out detection 2% < 50%; in 62 of 66 trials no threshold
  reached 50% detection at 85% estimated precision on the fold's training trials, so their moments count as missed"; sacrifice:
  18-30 of 66 trials without a threshold. (The phrase "more trials alone will not fix it" is now left out when trials had no
  threshold: more trials could let the folds find one.)

## Review of m20 (2026-12-18): the game's own sound only, a bounded judgement

### S1 - published cues only from the game's own sound (MEASURED in tests; not seen live)
Before: `pipeline.taps` handed every block to the cue detector whatever `block.game_only` said, so after a fall-back to device loopback
(every program's sound) the three published cues listened to sound no model was ever judged on. Now the detector listens on
`pipeline.game_taps` (the block's tag travels with it); a block that is not the game's own is never fed, the background the detector had
heard is FORGOTTEN at the switch (`CueDetector.drop_history`: a background must hold the game's sound only), and when process loopback
returns the detector starts from an empty background - nothing can fire before pattern + background seconds of the game's sound
(tested: a perfect cue 0.4 s after the return stays silent, a later one fires). Health: "the game's own sound is not being captured
(other programs' sound is never used)", degraded in a trial; "waiting for the game's own sound" before the first block; "listening" only
while the game's sound arrives. The learned terror-radius presence model had the same hole and is closed the same way (its window is
emptied, its gate and tier reset; no score until a full window of game sound). NOT changed: the M1 tempo heartbeat path still runs on
device loopback, as before this round (it is no learned model; the pane shows it as "near" at most). A `--replay` of a session recorded
from process loopback counts as game sound (the session's meta says so); one that does not say so publishes nothing.

### S2 - the judgement is bounded (MEASURED on copies)
Both: (a) per setup only the newest `MAX_TRIAL_H_PER_SETUP` = 15 trial-hours are judged (5 x MIN_TRIAL_H, fixed before measuring; the
snippets of sessions older than a setup's window are not read either), and (b) the trials are STREAMED - every cue's fold models are
fitted first, then each trial's band steps are read from disk once, scored by every cue and dropped (`cue_folds.CueJudge`; one trial
in memory, pinned by tests). Today the window leaves nothing out (laptop 11.03 h, desktop 2.00 h): the section says so
(`window.left_out` is empty) and no held-out number moved. The 3x copy (every session three times under synthetic ids; same trials in
several folds, so its VERDICTS mean nothing - it measures cost only):
| copy | code | judged trial-h (laptop + desktop) | left out of the window | aggregate | peak private bytes |
|---|---|---|---|---|---|
| today (1x, 79 sessions) | before (f9ca1f9) | 11.03 + 2.00 | - | 34.6 s | 709 MB |
| today (1x) | after | 11.03 + 2.00 | nothing | 32.2 s | 438 MB |
| 3x (237 sessions) | before | 33.08 + 6.01 | - | 99.4 s | 1400 MB |
| 3x | after, window off (streaming only) | 33.08 + 6.01 | nothing | 99.4 s | 1102 MB |
| 3x | after | 14.82 + 6.01 | 111 laptop trials, 18.26 h | 58.0 s | 610 MB |
| 8x (632 sessions; both windows full) | after | 14.82 + 14.98 | 446 laptop trials (73.4 h), 6 desktop (1.05 h) | 75.2 s | 824 MB |

(Peak private bytes = the process's peak commit, `PeakPagefileUsage`; wall time on the laptop at below-normal priority, two
threads, while other lanes decoded video. `scratchpad\m20\audio\scripts2\agg_v4.py`, copies `user5` (3x) and `user6` (8x), sidecars
hard-linked.) Streaming alone removes the trials' share (about 300 MB at 3x) but the snippets still grow with the sessions; the window
is what bounds both. The bound: time and memory grow with the JUDGED trial-hours, about 2.5 s per trial-hour; the 60 s of
`rejected.LAZY_S` are crossed at about 22-23 judged trial-hours (all setups together), so with ONE setup (15 h, about 40-45 s) the
section stays below it, with both of today's setups full (30 h) it takes about 75 s / 824 MB, and every further setup adds at most 15 h
(about 35-40 s, about 200 MB). Above a minute the designed path applies: a rejection's rebuild of this section waits for the next match,
and `HEAVY_AGGREGATE_S` already moves it to the end of a digest queue. Not bounded by the window: sessions that recorded no setup at all
(the oldest; none are made any more) keep training - a fixed amount. What the window does to verdicts once it bites: the oldest trials
of a setup no longer count, so a verdict follows the newest 15 h of play (a game patch that changes a sound is forgotten after 15 h);
today it leaves nothing out and no verdict moved (all held-out numbers identical to the round-2 final section; the one change is the
gate-opened threshold 0.8 -> 0.9 from the N3 guard).

### N4 - a judgement applies only to a setup that recorded the machine
`cues.setup_entry` takes a judged key only if it contains `ResolutionSizeX` and `ResolutionSizeY` (`cues.MACHINE_FIELDS`): a key that
recorded the volume alone agrees with every machine at that volume. Today every judged key has them (the two machines'); no verdict
moved.
