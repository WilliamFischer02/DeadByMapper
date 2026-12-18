# M20 lane `core` - events compression, where the digest's time goes, loose ends of M19 (2026-12-17 evening)

Labels: MEASURED (a script on copies of the owner's recordings), EYE, READ, GUESS. Everything ran on COPIES under the lane's
scratch folder with `DBM_USER_DIR` set there; the owner's folder was only read. The owner's app and its digest worker were
running on the same laptop the whole time (wall times include that contention).

## 1. `events.jsonl` once the video is gone

### Format, on numbers (MEASURED, 9 copied sessions, one trial each, 2026-11-09 .. 2026-12-17, both PCs)
Script: `scratchpad/m20/core/scripts/bench_compress.py` (sizes in MB / seconds for the whole file in memory).

| session | MB | gz1 | gz3 | gz6 | gz9 | xz (lzma 6) | bz2 9 | helper gz6 incl. read-back + fsync (s) | replay read plain / gz (s) | raw line loop plain / gz (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-09_225642 | 17.4 | 2.44 / 0.08 | 2.35 / 0.09 | 2.09 / 0.20 | 2.00 / 0.71 | 1.27 / 5.11 | 1.70 / 1.05 | 0.49 | 1.65 / 1.50 | 0.042 / 0.078 |
| 2026-11-10_165507 | 25.0 | 4.40 / 0.14 | 4.16 / 0.17 | 3.69 / 0.39 | 3.60 / 0.72 | 2.74 / 8.82 | 2.91 / 2.00 | 0.58 | 2.04 / 2.23 | 0.046 / 0.104 |
| 2026-11-12_222953 | 13.8 | 1.82 / 0.07 | 1.70 / 0.08 | 1.46 / 0.17 | 1.41 / 0.36 | 1.07 / 3.58 | 1.12 / 1.20 | 0.29 | 1.06 / 1.06 | 0.025 / 0.056 |
| 2026-12-14_164517 | 36.4 | 4.56 / 0.17 | 4.31 / 0.19 | 3.67 / 0.43 | 3.54 / 0.92 | 2.60 / 9.13 | 2.92 / 3.00 | 0.64 | 4.84 / 3.34 | 0.067 / 0.158 |
| 2026-12-15_195329 | 24.0 | 3.36 / 0.12 | 3.17 / 0.15 | 2.66 / 0.32 | 2.58 / 0.60 | 1.93 / 6.91 | 2.13 / 1.97 | 0.53 | 2.24 / 2.15 | 0.045 / 0.081 |
| 2026-12-16_130138 | 30.7 | 3.71 / 0.13 | 3.61 / 0.14 | 3.22 / 0.30 | 3.12 / 0.75 | 2.00 / 9.10 | 2.71 / 1.77 | 0.55 | 3.69 / 3.19 | 0.062 / 0.263 |
| 2026-12-16_211619 | 11.6 | 1.29 / 0.05 | 1.21 / 0.06 | 1.01 / 0.12 | 0.98 / 0.22 | 0.73 / 2.11 | 0.78 / 0.98 | 0.21 | 1.06 / 1.03 | 0.020 / 0.039 |
| 2026-12-17_115841 | 21.6 | 2.54 / 0.10 | 2.38 / 0.11 | 2.01 / 0.23 | 1.94 / 0.40 | 1.44 / 4.79 | 1.59 / 2.11 | 0.44 | 1.94 / 2.16 | 0.039 / 0.104 |
| 2026-12-17_184331 | 8.8 | 1.08 / 0.04 | 1.01 / 0.05 | 0.86 / 0.11 | 0.83 / 0.21 | 0.60 / 1.95 | 0.66 / 0.77 | 0.18 | 1.20 / 0.97 | 0.016 / 0.034 |
| **all 9** | **189.2** | 25.19 | 23.90 | **20.67** | 19.98 | 14.37 | 16.53 | | | |

- gzip 6: 10.9 % of the plain size (2.3 MB a match on average, not 1.2: the earlier single file was a short one), 0.2-0.6 s
  per session with the read-back check and the fsync. Level 9: 3 % smaller for 2-3.5x the time. lzma (stdlib) is 30 % smaller
  but 5-9 s of CPU per session in the app's process and slower to read; at about 2 MB a match neither matters against
  15 GB (100 matches: 230 MB gz6 vs 160 MB xz), so **gzip 6**. zstd is not in Python 3.12's standard library.
- Reading back costs nothing that shows: the replay reader (JSON + event objects) takes the same 1-5 s from either form
  (parsing dominates); a raw line loop over the compressed file is 2x slower but stays under 0.3 s.
- The 480-match point of the HANDOFF (events crowding out the pictures) moves to roughly 480 x 14 / 2.3 = about 2900 matches.

### What is IN the events (MEASURED, the same 9 files, 189 MB)
| kind | lines | MB plain | share | B / line | MB gz6 alone | share of compressed |
|---|---|---|---|---|---|---|
| PoseEstimate | 183 788 | 87.4 | 46.2 % | 475 | 8.06 | 42.2 % |
| Tick | 1 171 270 | 58.3 | 30.8 % | 50 | 6.67 | 34.9 % |
| MouseDelta | 305 776 | 20.8 | 11.0 % | 68 | 2.35 | 12.3 % |
| ScreenObserved | 81 585 | 9.4 | 5.0 % | 115 | 0.58 | 3.0 % |
| MotionObserved | 50 943 | 6.2 | 3.3 % | 122 | 1.00 | 5.2 % |
| KeyEvent | 35 498 | 2.3 | 1.2 % | 64 | 0.24 | 1.2 % |
| everything else | | 4.8 | 2.5 % | | 0.2 | 1 % |

Proposals (NOT done - `core/events.py` and the recorder's contract are the lead's):
- **PoseEstimate is 42 % of what stays.** It is a derived output: the replayer skips it by default and regenerates it, no
  learner reads it (READ: `events_of(...)` and `InputTrace.from_events` in every learner; `sessions` only counts
  `len(session.events)`). What it is still good for: the only record of what the LIVE pane showed (diagnosing "the dot
  jumped" in an old trial). Options for the lead: (a) drop PoseEstimate lines when compressing (2.3 -> about 1.3 MB a match;
  loses that record and changes the `sessions` learner's `events` count on a re-extract), (b) keep only status changes +
  1 Hz (keeps the record at about 3 % of the bytes), (c) leave it. My recommendation: (b), behind a test that a replay of
  the thinned file is identical. 
- **Tick is 35 %**: 60 lines a second that carry only a time (`{"type":"Tick","ts_ns":...,"hz":60.0}`). They drive the
  localizer's prediction step in a replay, so their exact times matter for a bit-identical replay. A lossless compact form
  (delta-coded times in a side column) would need a new record shape: a contract change. Not proposed now; gzip already
  takes it from 58 to 6.7 MB.
- MouseDelta (12 %) is the turn-rate learner's raw input: keep as is.

### Built (commit `52f4bfd`)
`recording/events_file.py` (`open_events`, `has_events`, `compress_events`, `tidy`), `digest.compress_pruned_events`
(called by `LearnService` after every prune and once at its start; 5 s per pass, stops for a trial), every reader moved to
it (replayer, `SessionData`, digest `_played` / `pending_sessions` / `empty_sessions`, worker, playback x2,
`tools/learn.py`, `tools/recording_info.py`). Tests: `tests/test_events_file.py` (18; ended at each of the 5 steps, a
half-written temporary file, differing pair, a reader holding the plain file, which sessions qualify, the time budget,
a session being written, `kept_bytes`, the service). Not run on the owner's real folder (nothing of theirs is pruned yet:
all 81 sessions still have video under the 50 GB budget, MEASURED by listing).

## 2. Where the digest's time goes (MEASURED, copies, thread caps of the shipped worker)
Three sessions with video picked by DATE, one per day: 2026-11-11_172957 (desktop, 1920x1080), 2026-12-15_192747 and
2026-12-17_103423 (laptop, 2560x1600). `digest_session(force=True)` on a copy of the whole knowledge folder (101 ledger
entries, `aggregate_pending` = all ten sections, as the owner's ledger had it), below-normal priority,
OMP/OPENBLAS/MKL = 2, `cv2.setNumThreads(1)`. Script `scratchpad/m20/core/scripts/profile_digest.py`. Wall / CPU seconds.
The owner's app and its worker ran at the same time (wall times include that).

| extract | 2026-11-11_172957 | 2026-12-15_192747 | 2026-12-17_103423 |
|---|---|---|---|
| trial_timeline | 126.4 / 402.0 | 83.0 / 130.3 | 119.4 / 268.2 |
| mouse_yaw | 80.8 / 123.0 | 40.1 / 69.1 | 66.6 / 99.9 |
| camera_motion | 77.8 / 102.4 | 28.2 / 40.5 | 57.8 / 80.0 |
| trial_pictures | 18.4 / 36.6 | 6.7 / 15.8 | 11.3 / 28.9 |
| map_layout | 0.1 / 0.0 | 9.7 / 9.5 | 0.1 / 0.1 |
| heartbeat | 3.4 / 3.3 | 1.5 / 1.4 | 3.2 / 3.1 |
| audio_cues | 1.0 / 0.8 | 1.1 / 1.0 | 1.1 / 0.9 |
| trial_tracks, gate_appearance, sessions | < 0.3 | < 0.2 | < 0.3 |
| **whole digest_session (incl. aggregates)** | **606 / 943** | **381 / 511** | **447 / 696** |

| aggregate (all evidence, 101 sessions) | after session 1 | 2 | 3 |
|---|---|---|---|
| audio_cues | 269.4 / 256.5 | 190.9 / 225.8 | 167.2 / 196.3 |
| map_layout | 9.7 / 8.4 | 8.6 / 8.1 | 9.3 / 9.0 |
| heartbeat | 5.6 / 5.3 | 4.0 / 4.5 | 4.7 / 5.2 |
| gate_appearance | 2.5 / 2.1 | 2.4 / 2.3 | 2.2 / 2.2 |
| mouse_yaw | 2.3 / 0.3 | 0.3 / 0.2 | 0.3 / 0.2 |
| the other five | < 0.05 | | |
| every `evaluate` | < 0.05 | | |

So a session costs 6-10 minutes, and **the sound cues' aggregate is 40-45 % of it** whenever it is not deferred (it is
deferred only while more than one session is queued; a single new match after play pays it in full).

cProfile of single extracts on 2026-12-15_192747 (`profile_one.py`; cProfile inflates pure-Python parts):
- trial_timeline, 5425 frames, 77 s: `cv2.resize` 15.1 s (10.0 of it one call per frame in
  `screen_features.analysis_gray`, INTER_AREA to `ANALYSIS_H`, + 3.8 s `cvtColor` there; 4.0 s in `heart_sample`), video
  decode 11.8 s + **442 seeks 3.7 s**, WinRT OCR 7.5 s (2629 calls), Farneback flow 6.6 s, `diamond_profile_score`
  5.3 s, `from_record` (parsing the events) 3.6 s.
- mouse_yaw, 43 s: decode 13.4 s + **114 seeks 2.1 s**, `phaseCorrelate` 12.2 s (58 934 calls), parsing events 4.1 s.
- camera_motion, 26 s: decode 9.1 s, Farneback 7.2 s, `cvtColor` 2.2 s, resize 1.2 s.
- Decoding the same video: trial_timeline, mouse_yaw, camera_motion and trial_pictures each decode the trial on their
  own, about 2-2.6 ms a frame: 25-35 % of each video learner.

### Speed-ups shipped (outputs bit-identical, see the comparison below)
1. **Decode through a short forward skip instead of seeking** (`SessionData.read_frame`, `READ_THROUGH` = 12 frames).
   A thinned read (`iter_frames(every_s=...)`: frames come at ~15 fps with jitter, so every few frames one is skipped)
   used to seek for the next one: 8-9 ms a seek, and a seek decodes from the key frame anyway. Seeking is frame-exact on
   these files (MEASURED: 547 sampled frames of 12 segments of two sessions, sought vs decoded in order: 0 differ), so
   decoding through gives the same pixels.
2. **One reading per pass** (`digest.PassView`): `needs_digest` read the ledger (95 KB) and `rejected.json` for every
   session at every poll of the app, twice per 5 s (`step` + `_refresh`), in the APP's interpreter. MEASURED on the
   owner's 80 session names (a mirror folder of empty files) + a copy of their knowledge: `pending_sessions` 180-250 ms
   with 81 ledger + 79 `rejected.json` reads -> 50-65 ms with 1 + 1 (the rest: `leg_review`'s input stamp reads two label
   files per session, and ~1000 `stat` calls). `prune_media`, `compress_pruned_events` and `empty_sessions` use it too.

### Where the rest goes, and what would change outputs (NOT done; for the lead)
- **audio_cues aggregate, 219 s wall / 206 s CPU** (cProfile, copy, 3081 evidence items): `fit_cue_model` x 390 = 145 s
  of it, inside five leave-one-session-out `evaluate_cue` runs (139 s); `_load` 58 s (2983 file opens = 29 s: one
  `np.fromfile` per snippet sidecar, then `band_power` FFT 19 s - the log-band features of every snippet are computed
  again at every aggregate); `_lda_from_stats` 37 s; `np.median` 1.27 M calls 34 s. Identical-output candidates for
  the audio lane (its files, not touched here): cache each snippet's `log_bands` by (sidecar, mtime) in the evidence
  folder (about 45 s of 219, MEASURED share); fold-wise sufficient statistics instead of refitting per fold (needs
  the lane to check that the float sums are bit-identical - summation order changes the last bits, so probably NOT
  bit-identical; an output-changing speed-up then: no re-digest bill, the section is rebuilt on the next aggregate
  anyway). GUESS: 3-4x on this aggregate with both.
- **One decode for several learners**: trial_timeline, mouse_yaw, camera_motion and trial_pictures decode the same
  trial four times (MEASURED decode share 9-13 s each on a 7-minute laptop trial). Sharing frames needs the learners
  to run together (a frame fan-out in the digest, or one learner that writes three evidence files), which changes the
  learner contract (`requires` / `uses`, checkpoints, versions per learner) - not an identical-output change I could
  make safely in the time. Gain GUESS: 25-35 s a session on the laptop.
- **`analysis_gray` resize** (trial_timeline, 10 s of 77): an INTER_AREA shrink of the whole 1280-wide frame to
  `ANALYSIS_H` per frame. A cheaper interpolation changes pixels -> screen states could differ: output-changing, a
  `trial_timeline` re-digest bill of 5-10 min per session (CLAUDE.md) - not worth it for ~10 %.
- **Parsing events** (`from_record`, 3.6-4.1 s per learner per session, typed coercion via `typing.get_args`): each
  of trial_timeline / mouse_yaw / ... parses the whole `events.jsonl` again. A per-session cache of the parsed list in
  the digest would save ~3 s x 4 learners; identical output, but held in memory (65 k events ~ 100 MB of objects
  GUESS) - left for later.
- Thinning PoseEstimate when compressing (section 1, proposal b) would also cut parsing for every reader.

### Comparison: identical output (MEASURED)
- Per learner, one session (2026-12-15_192747), `extract` with `READ_THROUGH = 0` (old behaviour) vs 12: items JSON
  (without the two timing fields `seconds`, `ms_per_frame` of trial_timeline's evaluation item) and every sidecar
  (npz arrays, zip members, other files by hash) byte-identical for trial_timeline, mouse_yaw, camera_motion,
  gate_appearance (`scripts/one_items.py`). CPU: trial_timeline 96.9 -> 69.1 s, mouse_yaw 48.5 -> 42.8 s,
  camera_motion 33.6 -> 33.0 s (the last reads every frame: no seeks to save). Wall changed less (machine shared with
  the owner's running app).
- Whole digest of the three sessions, run B (READ_THROUGH, PassView and the `_meta.rejected` of section 3) on a fresh
  copy of the knowledge folder against run A (before both): every evidence file of the three sessions (JSON without
  the timing fields, npz arrays, zip members) identical (164 files compared); every section identical apart from the
  new `_meta.rejected` (here `[]`); the section sidecars `audio_cues/models.npz` and `gate_appearance/gate_model.npz`
  identical array for array; labels identical (`scripts/compare_outputs.py` + two one-off checks).
- Whole-run TIMES of A vs B are not a valid speed comparison: the machine was shared (the owner's app and its worker,
  my test runs during B). The unchanged learner camera_motion as a control moved by -28 %, +16 % and +58 % CPU between
  the runs. B per session (wall / CPU): 466 / 545, 446 / 519, 924 / 976 s. The speed claim rests on the paired,
  same-minute single-learner runs above: trial_timeline -29 % CPU, mouse_yaw -12 % CPU, about 35 s CPU per laptop
  session (GUESS from one session).
- Test: `test_thinned_and_skipping_reads_give_the_same_frames_as_reading_every_frame` (both settings, thinned at two
  rates, backwards / forwards / long jumps).

## 3. Loose ends of the rejection feature (review of M19), commit `2b85d4c` (+ the service test after it)
**(a) The app's rebuild of one map now counts, and the app still never writes the ledger.** Each section carries
`_meta.rejected`: the rejections its build left out. The worker writes it with every aggregate; the app's
`relearn_map` (after `reject_trial`) computes the map entry first, then re-reads `map_layout.json` STRICTLY and
claims the new rejection list only if the section's own list equals the one before the toggle (compare-and-set in the
same document it writes: the claim and the content can never disagree). `rejected.owed()` reads each section's
`_meta.rejected` (cached by mtime and size) instead of only `rejected_applied.json`; the note is still written for
older builds. So after a rejection the worker no longer rebuilds all of map_layout (~9-11 s MEASURED above).
*Race left, said plainly:* (1) the worker aggregate of map_layout that read its inputs before the rejection and writes
after the app: its `_meta.rejected` is the old list, so the rejection is owed again and rebuilt - correct, just not
saved. (2) PRE-EXISTING and the same for placing a route: a worker map_layout aggregate that read the labels before
a placement and writes after the app's `relearn_map` overwrites the app's rebuilt map with one made without the new
placement, and NOTHING marks it owed (the placement has no stamp in the section). It heals at the next map_layout
aggregate (next digested session). Window: the length of one map_layout aggregate (~9 s) at the moment the player
clicks. Fix proposal for the lead: a placement / rejection counter in `labels` that the section's `_meta` echoes,
owed when they differ (the same CAS). Not built.
(3) The app's write itself can lose another map's update by the worker only in the milliseconds between its strict
read and its replace (both sides replace whole documents).

**(b) An aggregate that raises stays owed, a bounded number of times.** `MAX_AGGREGATE_TRIES = 3` per section and per
evidence state: ledger `aggregate_failed: {name: {tries, error}}`; failures are not noted as applied and stay in
`aggregate_pending`; new evidence of that learner restarts the count at 1; a successful build clears it. The service
does not retry a failed section in owed-only passes (no new session), so a broken learner costs one try per new
session at most. Learning card: health "degraded: <section> could not be rebuilt (n of 3 tries, tried again after
the next trial / waits for new trials) (logs/digest.log)". The test that pinned the old behaviour was replaced;
new: bounded tries, stopped / ended after a failing aggregate then a clean digest, the service wording.

**(c) `kept_entry` trials count**: the map entry kept after a failed rebuild now counts the trials the build used
(the rejected trial left out). Test.

**(d) Numbering of `trial` items**: `sessions` numbered trials by their position, `Sieve.drops` by the timeline's
`index`. MEASURED on a copy of the owner's evidence: 79 sessions with trials, 78 agree, 1 differs
(2026-11-10_155540: no timeline trial at all, the learner's fallback; no tracks, nothing to reject there). Fixed
forward: `sessions` now uses the timeline's `index` (no version bump: the owner's evidence already agrees). Test.
