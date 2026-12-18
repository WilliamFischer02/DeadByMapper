# Learn mode - how DeadByMapper gets better from your own play

Two modes, one switch (dashboard "Learning" card, or `--learn` on the command line):

| | Normal mode | Learn mode |
|---|---|---|
| Live pipeline (pane, map, cues) | on | on - identical |
| Uses everything learned so far | yes | yes |
| Records picture + game audio + your gated inputs | no | yes, one session per trial |
| What you do differently in game | nothing | **nothing** - play normally |

Learn mode never asks for rituals in a match: no hotkeys, no perimeter walks, no calibration spins.
Everything it needs is in what you already see, hear and do. The only optional extra is outside the
trial (see "Post-match alignment").

## The pipeline: sessions -> evidence -> knowledge
```
recordings/<stamp>/           raw session: events.jsonl + frames_NNN.mp4 + audio_NNN.wav   (large, temporary)
        |  digest (a worker PROCESS at idle priority, paused while a trial loads or runs)
        v
knowledge/evidence/<learner>/<session>.json (+ small sidecars)     labelled slivers      (small, kept forever)
        |  aggregate (always over ALL evidence, never incremental)
        v
knowledge/<section>.json (+ sidecars)                               what the live app loads
knowledge/ledger.json, metrics.json                                 provenance + quality over time
```
- **Sessions** are private screen/audio captures. They never leave the PC, are git-ignored, and their
  raw media is pruned once every learner has seen them and the total exceeds `settings.learn.keep_media_gb`
  (default 10 GB, about 20 trials at ~0.5 GB each). Events and evidence stay.
- **Rejecting a recording** (Routes page, `learning/rejected.py`, `knowledge/rejected.json`): `store.evidence` leaves the trial
  out of everything learned; its map is re-learned at once, the other sections in the background (`rejected.owed`; a section
  whose last rebuild took more than a minute, `rejected.LAZY_S`, with the next match - the sound cues took 5 min at `audio_cues` v3,
  35-38 s at v4; since the review of m20 bounded: only the newest 15 trial-hours per setup are judged, one trial in memory at a time -
  about 2.5 s per judged trial-hour, so above a minute only when two setups have more than about 22 h together, 75 s at most for two). Nothing is deleted, "Use again" takes it back -
  but its video and pictures are the first to go when space runs out (the video never before the media learners have seen it).
  Where it stops: items about a whole session (turn rate, heartbeat) go only when all its trials are rejected; what OTHER
  sessions were extracted with (learned spots, the turn rate of the day) is not extracted anew; a section whose rebuild fails
  waits for the next match. Every section says which rejections it was built without (`_meta.rejected`, in the same
  document; older sections: `rejected_applied.json`, still written for an older build). The app's rebuild of the
  rejected trial's map says so in `map_layout.json` itself (compare-and-set on the rejections before the click,
  `layout_learning.relearn_map(rejected=...)`), so the worker does not rebuild all of `map_layout` (~11 s) after every
  click; the other sections follow in the background. The session learner numbers trials like the timeline (the sieve
  matches items by number).
- **Which video goes first** (`digest.prune_order`): rejected sessions, then sessions with nothing left for the player to do (route placed, or no
  trial), then the ones still waiting to be placed, the 10 newest last; oldest first within each. That
  budget is for video and sound ALONE (the owner, 2026-12-17: 50 GB of video, 15 GB of extracted data, 5 GB for training).
- **Extracted data has its own limit** (`learn.keep_extracted_gb`, 15 GB; `digest.kept_bytes`): above it picture sets are
  thinned, the oldest of the map that has most, never below 6 per map (`digest.thin_pictures`). Numbers are never dropped.
  A set with a picture the player named as a main building or shack goes LAST (see the next point).
- **The player's word on kept pictures** (`learning/sights.py`, `knowledge/labels/<session>.sights.json`, Routes page
  "Help it learn this map"): after a trial the player may say what up to 8 of its kept pictures show - main building,
  shack, neither, can't tell. Written by the APP only, read strictly before every write (a locked file raises, nothing is
  lost), replaced whole; one entry per picture (`picture`, `t_ns`, `what`, `picked`, `map_id`, `answered_unix`), changed
  or taken back at will. No picture bytes are copied: an answer stays when its picture is thinned. Which pictures are
  asked (`sights.pick`, no model): never one taken inside an action span (repair, heal, ... from `trial_timeline`, +- 1 s:
  a close-up only "neither" can answer) or while downed / carried / hooked / in a locker (`sights.blocked_times`) - with
  fewer such pictures than 8, fewer are asked, never filled up. Among the rest: up to 3 `near_box` (on a route the PLAYER
  placed, close to a drawn main building / shack box with the heading pointing at it), the rest `spread` over the
  route's pieces (taken while a movement key is held first, then far apart in time and place, a sharp picture only as
  the tie-break), at least 2 `random` (the control: random among the allowed ones); never one already answered, never
  on a rejected trial (`sights.answers` leaves those out). `sights.summary` gives per map the counts and, for answers on trials the player placed, where the player stood and
  which way they looked (a guess or an area gives no place). Nothing learns from it yet: it is the labelled set the
  research note `docs/research/2026-12-17/landmarks.md` found missing.
- **A finished session's events are compressed** (`recording/events_file.py`, `digest.compress_pruned_events`, run by the app
  after each prune and once at its start, at most 5 s per pass, never in a trial): once its video and sound are gone, nothing
  is left to digest, nobody writes it, and it is neither kept (`keep`) nor recorded on purpose (`--record`), `events.jsonl`
  becomes `events.jsonl.gz` (gzip level 6; measured on 9 of the owner's sessions: 189 MB -> 20.7 MB, 0.2-0.6 s a session;
  docs/research/2026-12-17/core.md). Every reader (replay, playback, `SessionData`, the digest, the worker, tools) opens
  it through `open_events` / `has_events`, plain first. Order of writes: a temporary `.gz.tmp`, flushed and read back
  (same SHA-256 and line count), put in place, only then the plain file removed; a reader that holds the plain file open
  keeps it (both stay, read once) until the next pass. A leftover (temporary file, or both files) is cleaned at the next
  pass: both files are compared once more before the plain one goes. `kept_bytes` counts the compressed size.
- **Motion seen by the camera stays too** (`learners/camera_motion.py`): turn, speed signs and picture quality for every
  stored frame pair, about 15 a second. It needs the full-rate video, so it cannot be made from the small pictures later.
- **Small pictures of every trial stay for good** (`learners/trial_pictures.py`): about one 640 px WebP a second of the
  player's own trial picture, names blacked out, chosen where the camera is slowest. Before this nothing that showed what
  a map LOOKS like outlived the video, so recognising fixed buildings could only ever use the last ~100 trials.
- **Menus cost (almost) nothing.** Only trials teach anything, so outside them the recorder keeps as
  little as it can without going blind:
  - 20 s after the screen says menu / lobby the picture drops to 1 fps without sound, and of that trail
    only the newest five one-minute segments stay on disk (`MediaRecorder.idle_keep_segments`): the
    minutes before a load-in are what a missed trial start is diagnosed from, hours of main menu are
    worth nothing. A segment that holds even one full-rate frame is never deleted.
  - clock ticks and per-frame observations are written once every 5 s per type instead of 60+ times a
    second (`recording/recorder.py`); input, state changes, marks and health lines are never thinned.
  - a movement key held for a second is the player walking: the recorder goes back to full rate at once
    and stays there for 30 s after the last step, whatever the screen classifier believes. A blind
    detector can therefore not cost a trial's footage.
  - a learn session in which nothing was played (no trial on the timeline or in the recorded states, no
    mark, no manual label, fewer than 200 key reports) is deleted - folder and all - as soon as every
    learner has looked at it (`digest.discard_empty_sessions`; the ledger keeps `discarded`). Sessions
    made on purpose with `--record` are never touched.
  - measured before this (2026-11-10): a game left in the main menu for 13 h with learn mode on wrote
    2.1 GB (1.9 GB of 1 fps video, 170 MB of ticks). The same night now leaves about 15 MB while it
    runs and nothing afterwards.
- An empty file named `keep` in a session folder protects it from both pruning and tidying; kept
  sessions do not count against the budget either.
- A session whose `events.jsonl` is still open for writing (`digest.being_written`) is being recorded
  by some process - this app, another instance, a tool - and is never digested, pruned or tidied. No
  lock file: the recorder holds the file for the whole session and a dead process lets go of it.
- A session started with `--record` carries `explicit_record` in its meta. Learn mode may add picture
  and sound to it, but never thins its events, trims its menu trail or tidies it away.
- **Evidence** is the durable form of what a session taught us: timestamps, numbers, short labels,
  2-3 s audio snippets around a labelled cue, the game's sound of each whole trial as 24 band levels per 100 ms
  (`audio_cues` v4: numbers, no waveform - speech is not usefully recoverable from band levels -, ~0.6 MB per 10 minutes, so the
  learner can count false alarms on whole held-out trials; NOTHING thins these `trial_*.npy` files: about 3.5 MB per trial-hour,
  counted in the extracted-data budget below, `digest.kept_bytes`), small pictures of the player's own trial (`trial_pictures`).
  Never names.
- **Knowledge** is rebuilt from all evidence every time. So an improved algorithm re-learns from
  every trial ever played (`tools/learn.py rebuild`), a learner version bump re-extracts the sessions
  whose media still exists, and deleting a session's evidence removes its influence completely.
- **Metrics** (`knowledge/metrics.json`) are appended after every digest: each learner scores its own
  knowledge, on held-out sessions where it can. That history is the honest answer to "is it getting
  better?" and drives the level meters in the dashboard.

## The digest never gets in the way (learning/worker.py)
The app starts the digest as a child process: the same executable with `--digest-worker --session <dir>`
(or `--aggregates`), no window, idle priority, at most two maths threads. One worker per session.
- **Pause, not abort.** While a trial is loading or running the app holds up `<user dir>/run/digest.pause`.
  Every `ctx.checkpoint()` in an extraction, every gap between two learners and every `breathe()` inside
  a long `aggregate` / `evaluate` loop waits on it and carries on afterwards. Nothing is thrown away: a
  25-minute session used to be re-extracted from the start after every public match and never finished.
- **Stop.** When the app closes it raises `digest.stop` and gives the worker three seconds. An app that
  crashed cannot raise a flag: the worker's standard input is a pipe whose other end the app holds and
  never writes to; when the app ends, that end closes, the worker's read returns and it leaves within
  five seconds. No process is opened or queried for this (`tests/test_input_privacy.py` forbids
  `OpenProcess` in shipped code). What each learner finished is in the ledger at once (written after
  every learner), so the next digest continues with the next learner.
- **An aggregate that raises stays owed** (`digest._note_aggregates`, ledger `aggregate_failed`): it is not noted as
  built, the next digests try it again, `MAX_AGGREGATE_TRIES` (3) in all, then it waits for new evidence of that learner
  (which starts the count again). The service never runs an owed-only worker again for it in the same run of the app
  (`_sections_failed`) and says "X could not be rebuilt (n of 3 tries ...)" in its health line. It used to be noted as
  built, and the section stayed wrong until a new session touched the learner.
- **A placement the worker did not see is owed** (`labels.placed_rev`, `knowledge/placed_rev.json`): every placement
  bumps a counter after its label is written; map_layout's section carries the number read before its labels
  (`_meta.placed_rev`); a section whose number is not today's is rebuilt (`aggregates_owed`). The app's rebuild of one
  map moves the number only if the section was current before the placement.
- **One session can be taken out completely** (`digest.forget_session`, `tools/learn.py forget <session> [--apply]`):
  a note `knowledge/forget/<session>.json` first (nothing digests the session while it exists), then the ledger (entry
  gone, sections owed), evidence + sidecars + labels, the ledger again, its rejections, the recording folder, the note.
  Ended at any line, the next call finishes it. Only a plain session id (`digest.valid_session_id`: letters, digits,
  `_`, `-`; no dot, separator or space, no device name) is accepted, before anything is read or written; an id nothing
  is known of is "unknown" and writes nothing; every delete is checked right before it happens (directly in its
  folder, named for the session). The tool takes a name or the full path of a folder DIRECTLY in the recordings
  folder; its dry run says how many of the player's own label / placement files and rejections go (for good).
  It refuses a session being written. **One lock** (`learning/lock.py`, `run/digest.running`, the lock dies with the
  process): the digest worker, the app's housekeeping (prune, tidy, compress, thin - `LearnService._housekeep`),
  `tools/learn.py digest` / `rebuild` / `prune` / `tidy --apply` and forget each HOLD it for their whole run.
  A worker that finds it held waits about a second and reports `busy` (no digest, nothing noted, exit 0). The app's
  service looks before it starts a worker (`digest_running`): while another tool holds the folder it starts none,
  says "Waiting: the knowledge folder is in use by another DeadByMapper tool" and looks again after a back-off that
  doubles up to a minute; housekeeping that finds it held is due again at the next poll. Nothing of this counts as a
  failure. A forget that finds it held (after a second) refuses ("a digest runs"). Housekeeping writes only the keys
  it changed, into the ledger as it is then (`digest._mark_sessions`): it never makes an entry again.
  Part-way out of a forget (ended, or a file held open: "busy"), a session is listed by `tools/learn.py status` with
  "run forget again". **Close the app's Routes page for that session, or the app, first:** the player's own writers
  (placing a route, rejecting a trial, answering a picture question) take no lock, and one made during the forget can
  leave a stray `labels/<id>.*` file or a rejection key - harmless to learning, listed by nothing.
- **A stopped digest owes, it does not aggregate.** The sections whose evidence changed are listed in
  the ledger (`aggregate_pending`) and rebuilt by the next digest, or on their own when the app is idle.
- **Heavy sections wait for the end of a queue.** While more sessions are queued, a section whose last
  aggregate took more than `HEAVY_AGGREGATE_S` (10 s; time held by a trial not counted; today only
  `audio_cues`: 35-38 s at v4 on 79 sessions / 13 trial-hours, measured on a copy on the laptop, about 3 s more per
  trial-hour; since the review of m20 the newest 15 trial-hours per setup only (`cue_folds.MAX_TRIAL_H_PER_SETUP`), streamed: 32 s / 438 MB today, 75 s /
  824 MB with two setups full (docs/research/2026-12-17/audio.md); the v4 re-extraction of those 79 sessions took 6.7 min) stays owed in `aggregate_pending`, together with whatever is built on it, and is
  rebuilt once, after the last session (an app closed in between keeps the debt in the ledger). Never
  deferred: a purge of sound that is not provably the game's (`purge_pending` in the ledger, also after an
  ended digest) and learners with `never_defer` (`mouse_yaw`, `gate_appearance`: other learners or the live
  app read their SECTION, which the evidence links do not show).
- The worker writes its own log (`logs/digest.log`) and reports through `run/digest.result.json`
  (with the token the app gave it: a result left by an older worker is not believed). The knowledge
  folder is shared by two processes: every document is replaced as a whole (temp file per process +
  replace, with a short retry for the instant the other side has it open) - sections, evidence, the
  ledger, the manual labels (`store.read_json` / `write_json`) and the gate model file. A ledger that
  stays locked raises instead of reading as empty: an empty ledger written back would wipe the record
  of every digested session. Known gap (narrowed 2026-12-17): the Routes page's `relearn_map` (placing a route,
  rejecting a trial) changes one map of `map_layout.json` in the app while the worker may be rebuilding the whole
  section. The map is now computed first and the section read (strictly: never as "empty") just before it is
  written, so the worker's other maps can be lost only within that instant; but a worker aggregate that read the
  labels BEFORE a placement and writes AFTER the app still overwrites the placed map with the old one until the
  next digest that rebuilds `map_layout` (a rejection is safe: the section's `_meta.rejected` then disagrees and it
  is owed).
- **A digest can be ENDED anywhere** (the app closes: three seconds, then the worker is ended; the app
  is gone: five) and STOPPED between any two learners. The ledger therefore never claims more than
  the disk holds:
  - a learner that is being redone is taken off the record before its old evidence is cleared;
  - when a learner's evidence is replaced, everything built on it (`requires` / `uses`, through any
    number of learners) comes off the record in the same write - a digest stopped right there used to
    leave the dependents "current" on the old upstream, and the session's media was pruned;
  - every finished learner is written down at once, and what a section owes is noted before it is rebuilt;
  - sound that is not provably the game's own: the ledger is written first (off the record, section
    owed), then the evidence is purged - ended in between, the session is pending and the section is
    rebuilt without it. Knowledge from other apps' sound must never be left with nothing to remove it;
  - a learner on record as done but with no evidence document is redone (`needs_digest`).
  `tests/test_digest_worker.py` ends a digest inside every learner in turn, stops one after the
  upstream learner of a chain and ends the purge at its worst moment; each time the next clean digest
  must leave every learner's evidence, a finished session and a rebuilt section.
- **Input stamps (round 8).** A learner may read something besides its session and upstream evidence - the
  player's moved generators on the Routes page (`leg_review`). It says so with `input_stamp(store, session) ->
  str`; the ledger records the stamp with the learner's version, and a different stamp makes just that learner
  due for just that session (no version bump, no other learner). An empty stamp with nothing on record is no
  work: such a learner never makes an old session pending. The order is the usual one: the stamp is read
  BEFORE the extraction, the record (with that stamp) written after the evidence - pins moved meanwhile leave
  the session pending, and the service's "still pending after a clean digest" check leaves stamped learners
  out (they are redone at the next poll, not put on hold). `tests/test_leg_review_learner.py` ends and stops a
  digest inside the re-extraction.
- The app never starts a worker in a loop: a worker that stops early three times without being told
  to, or a session that is still pending after a clean digest, waits for the next start of the app
  (health `degraded`, with the reason).
- Why a process: the digest as a thread took the interpreter lock from the live pipeline. Capture fell
  from 30 to 3 frames a second through whole trials (2026-11-10), and the slower everything got the
  longer it took to reach the next checkpoint. `scratchpad/lead/capture_rate.py` shows a session's
  recorded and reported frame rate per minute - look there first when a trial "felt wrong".
- Tests and `tools/learn.py` still digest in-process (`LearnService(isolate=False)`): there a digest is
  abandoned when a trial starts, as before.

## Why it genuinely improves with data (not a progress bar)
The sensors label each other. One sensor that is certain about a moment labels the others for free:

| Certain signal (label) | Labels | Learner | Improves |
|---|---|---|---|
| HUD generator counter drops (vision) | the sound at that instant | `audio_cues` | hearing a completed generator / powered gates ~instantly, even with the HUD unread - a cue is published only for the setup (volume, headphones, resolution) whose own held-out whole trials pass the bar |
| Visual Terror Radius heart on the character (vision) | heartbeat audio present / rate | `heartbeat` | the killer-distance band from sound alone |
| Intro title OCR matched to a known map | per-map title reads, alias spellings | `trial_timeline` | map identification speed and robustness |
| Optical flow of the picture vs. mouse counts | degrees per mouse count | `mouse_yaw` | the breadcrumb's shape (no calibration wizard) |
| Repair progress bar / long holds (vision + input) | "the player stood at a generator here" | `trial_tracks`, `map_layout` | generator spots per map, hence how fast the dot locks |
| Developer or player ground truth (`knowledge/labels/`) | anything | all | scoring detectors against truth |
| Generators the player moved on the Routes page (pins) | the counted path between two of them | `leg_review` | why a route went wrong (shown per stretch); turn rate / speed / carry loss stored, not used |
| The stretches `leg_review` found wrong | the stored picture around and along them | `leg_footage` | when the counted direction left the picture (evidence beside the review; 150 s budget per session) |

Every learner follows one contract (`learning/learner.py`): `extract(session) -> evidence`,
`aggregate(all evidence) -> knowledge`, `evaluate -> metrics`, `describe -> player-facing words`.
Learners are auto-discovered from `learning/learners/*.py` (module-level `LEARNERS`), ordered by
`requires`. `learners/sessions.py` is the minimal reference.

## Map training (learning/readiness.py): how well a map is trained, honestly
The Maps page (list and the map's own panel), the Learning page and the pane's quality line show one
training level per map. It is a pure function of what the knowledge base really holds (`map_layout`
section: trials, placements by hand and automatic, generator spots and how many trials agree on each,
their spread), the map data (outline, floors, checked in game) and the turn rate's certainty.

    a(n)   = 0 (n < 2), 0.6 (n = 2), 1.0 (n >= 3)      weight of a generator spot n trials agree on
    C      = sum a(n) over the map's learned spots      confirmed spots
    S      = spots seen at all
    R      = routes placed by hand + sum(conf) of automatic fits the learner accepted (conf >= 0.75)
    Q      = clamp(1 - (median spread of the confirmed spots - 1.5 m) / 6 m, 0.5, 1)   (1 without any)
    P      = 1 - exp(-trials / 6)
    terms  = 0.10 P + 0.25 (1 - exp(-R / 3)) + 0.50 min(1, C / 7) Q + 0.05 min(1, S / 10) [+ 0.10 walked]
    base   = terms / 0.90       (/ 1.00 once the walked share of the outline is measured; not yet)
    score  = 0.70 base, then
             < 0.35 unless C >= 3 and the turn rate is not rough                 (gate to "Finds areas")
             < 0.70 unless MEASURED: >= 3 trials checked, >= 2 correct locks, 0 wrong, one floor
             = 0.70 + 0.30 min(1, correct / 5) once that gate is open           ("Locks on")
    stage  = No data (no outline) | Outline only (never played) | Learning | Finds areas | Locks on

- An untouched map is 0, a map without an outline is 0 - no friendly minimum.
- Nothing reaches **Locks on** without measured correct locks on real trials: that number comes from the
  autofit lane later (`FitMeasure`: trials scored, correct locks, false locks, median error). There are
  none today, so no map can reach it; a two-floor map stops below it whatever is measured.
- Agreeing data never lowers the score: every term grows with more trials, routes, accepted fits, spots
  and confirmations (a test walks those steps). Only data that DISAGREES pulls it down: spots that spread
  (Q) and a turn rate that becomes rough again.
- **What limits it** is the first unmet item of: outline, played, floors, a placed route (or "the
  automatic fits compete"), three confirmed spots, spots that agree, a settled turn rate, a checked lock,
  more confirmed spots, an outline checked in game.
- **What is likely left** (Learning -> Finds areas) simulates more placed trials at the player's OWN pace
  - confirmed spot weight gained per placed route after each map's first, pooled over the maps with two or
  more placed routes - when at least 3 such routes exist, else at a guessed 1.5 per trial; the sentence
  always names its basis. Beyond Finds areas nobody can say how many trials a lock takes until locks are
  checked, and it says "unknown". On the owner's knowledge (2026-12-15): measured pace 0.12 per placed
  trial (5 routes on 4 maps), the best maps at 0.19 (Thompson House, Disturbed Ward), "about 20-25 more
  placed trials" - the spots of different trials rarely agree yet.
- All targets (7 confirmed spots, R / 3, trials / 6, the 0.35 / 0.70 stage lines) are GUESSES, named
  constants in `readiness.py`, to be replaced by what the autofit lane measures.

## Forecast (learning/forecast.py): "how many matches until a map the app can follow?"
The Learning page's first card on the right, "How close are you?". Pure functions over the same readiness inputs as
"Map training" (knowledge read-only) and the registry's live maps (test arenas out).

- **Capable** = the stage **Locks on** (measured correct locks on real trials, one floor). With today's method no number
  of trials gets a map there: generator spots learned from play are slot level (~5 m: tiles are random per trial) and
  give no unique pose in 90 s even to an ideal observer (docs/research/2026-12-16/observability.md 0.1-0.3, 0.7; the
  learned-list study 2.6: half the perfect score after ~10 placed trials at N 14, ~20 at N 24, and placements that are
  wrong the mirror way never converge). So the card says "not reachable" for Locks on, never a count. What is missing:
  recognising the fixed main building / shack (observability point 4) and a checked lock on real footage (truth lane).
- **Next map** p_m = (n_m + a/M) / (N + a): the player's own trial counts shrunk to uniform; `a` = the
  Dirichlet-multinomial maximum-likelihood strength on `ALPHA_GRID`, capped at `ALPHA_MAX` 500. The owner's 66
  trials on 37 of 46 maps (2026-12-16) repeat 44 times where an even draw gives 47 (z -0.4): uniform fits, `a` = 500.
- **Per map**: placed routes still needed for Finds areas, by the readiness simulation (extended to `NEED_CAP` 80) at
  the pace range: measured pace x / `PACE_SPREAD` 2 (x / 1.3 once 10 or more routes are behind it) - a GUESS for
  "a pace from five routes is uncertain by about a factor of two".
- **Pace, split by how a route was placed.** "With points" = the review label's alignment holds >= 2 anchors of source
  "player" (keyframes, M16); everything else is the old rigid kind (chance-level agreement; the owner's 0.12 confirmed
  spots per route is that kind and is only REPORTED). "Place every route" uses the with-points pace only: measured
  once 2 maps have >= 2 such routes, until then SIMULATED once (`tools/forecast_pace.py --seeds 60`: 7 generators of
  a pool, 4 visited per trial = the median of the owner's single-placed maps in `map_layout` (READ), radial place
  error log-normal median 5 m / p90 12 or 20 m = the truth ledger (docs/research/2026-12-16/truth.md), the real
  `layout_learning.cluster_stops` at 5 m, readiness weights 0.6 / 1.0). Confirmed weight right / WRONG (a spot is
  right within 5 m of a true place not claimed by a heavier one):

  | pool | p90 | k 2 | k 3 | k 5 | k 8 | k 12 | right per route after the first (k 8) |
  |---|---|---|---|---|---|---|---|
  | 14 | 12 m | 0.2 / 0.1 | 0.5 / 0.1 | 1.5 / 0.3 | 3.0 / 0.9 | 5.5 / 1.9 | 0.43 |
  | 14 | 20 m | 0.1 / 0.0 | 0.4 / 0.1 | 1.4 / 0.3 | 3.2 / 0.6 | 5.9 / 1.2 | 0.46 |
  | 24 | 12 m | 0.1 / 0.0 | 0.3 / 0.1 | 0.8 / 0.2 | 2.1 / 0.6 | 4.4 / 1.6 | 0.31 |
  | 24 | 20 m | 0.1 / 0.0 | 0.3 / 0.1 | 1.0 / 0.2 | 2.4 / 0.6 | 4.9 / 1.1 | 0.35 |
  | 40 | 12 m | 0.1 / 0.0 | 0.2 / 0.1 | 0.7 / 0.2 | 1.5 / 0.6 | 3.2 / 1.4 | 0.21 |
  | 40 | 20 m | 0.1 / 0.0 | 0.2 / 0.0 | 0.6 / 0.1 | 1.6 / 0.4 | 3.6 / 0.9 | 0.22 |

  5 m errors DO confirm wrong spots (about a fifth to a quarter of the confirmed weight at k 8-12); only right ones are
  counted: `POINTS_PACE_FAST / MID / SLOW` = 0.43 (pool 14, p90 12) / 0.31 (pool 24, p90 12) / 0.22 (pool 40, p90 20).
  Readiness itself cannot tell right from wrong spots, so a map that reaches Finds areas may rest partly on wrong ones.
- **Matches already recorded**: unplaced trials whose session still holds video (`frames_*.mp4`) on a map with an
  outline (`ui.views.learning.route_sources`: label files + a folder listing, 7 ms). The third situation, "place the
  matches you already have": the chance after placing them all and playing none (`Forecast.backlog`).
- **Matches until** 1 in 4 / 1 in 2 of matches land on a Finds-areas map: each map's time is a negative binomial
  (its need, at its p_m per match; maps treated as independent = Poissonised draw), `RUNS` 200, seed fixed; the
  range is p10 at the fast pace to p90 at the slow pace. "Places none" is never (automatic placement is off).
- **Place first**: the map with an unplaced trial whose remaining need / p_m is smallest (two-floor maps never);
  the button opens that trial on Routes.
- Owner, 2026-12-16 23:38 (with-points pace, simulated): 0 % today; 1 in 4 on Finds areas after about 190-550 more (the 32 waiting placed first, as a head start; 250-600 without them)
  matches placing each route, never without; 32 recorded matches can be placed now (all with video) and placing them
  brings no map there yet (Disturbed Ward needs 6-11 more placed routes, it has 2 waiting). Locks on: not reachable.
- Before the split (old pace 0.12), 0 % of matches on a Finds-areas or Locks-on map; 72 % Learning, 13 %
  outline only, 15 % no map data; 1 in 4 on Finds areas after about 450-2200 matches placing every route (1 in 2:
  about 600-2500), never without; Locks on not reachable. Cost 33-46 ms.

## Timeline items (shared vocabulary between learners)
`trial_timeline` turns a recorded trial into items other learners consume
(`learning/labels.py` is authoritative): `state`, `trial`, `gen_counter`, `interaction`, `status`,
`cue`, `terror`. Manual labels use the same shape and live in `knowledge/labels/<session>.json`.

## Post-match alignment (optional, outside the trial, ~10 s)
Until a map's landmarks are known, the route of a trial is a shape with unknown position and
rotation. After the trial the dashboard can show that route over the map's reference overhead; one
drag + one rotate places it. That alignment is stored as a label, and from then on every interaction
stop of that trial is a landmark observation in map coordinates. After a few trials on a map the
alignment is automatic (the route is matched against the landmarks already learned).

Single generators can be moved on top of the placement (`"pins"` in the same label, map metres). A moved stop is learned at
full weight where the player put it. A stop nobody touched counts less the farther its nearest moved neighbour had
to be moved: the route around it was wrong by about that much.

## Commands
```
uv run python -m deadbymapper --learn            # start in learn mode (same as the dashboard switch)
uv run python tools/learn.py status              # knowledge, pending sessions, growth history
uv run python tools/learn.py digest [<session>]  # digest now (the app does this by itself between trials)
uv run python tools/learn.py rebuild             # re-aggregate from stored evidence
uv run python tools/learn.py prune --keep-gb 5
uv run python tools/learn.py tidy [--apply]      # sessions in which nothing was played: list / delete
uv run python tools/learn.py forget <session> [--apply]   # take one session out completely (list / do it)
uv run python tools/session_media.py <session> --frames 30 --out <dir>   # look inside a session
```

## The background recorder (records while the app is closed)
`DeadByMapper.exe --recorder` (installed and run from its own folder by `scripts\recorder.ps1`) records
sessions in exactly this format **even when the Learn mode switch is OFF**: it is a separate program you
start on purpose. It records only while Dead by Daylight runs and the app is closed, with the same masks
and gates (names blacked out, game sound only, gated input incl. F9 / F10 / F8 / F6). When you start the
app it closes its session and hands over in about a second (a trial in progress is split in two
sessions; the app records the rest only if ITS Learn mode is on); when you close the app it takes over
again. It never digests: the app learns from its sessions at its next start and applies the footage
budget to them. It never deletes anything; above the budget + 10 GB it pauses until the app has tidied
up. Stop: `scripts\recorder.ps1 stop` (a clean exit). Status: `recorder.ps1 status`, `recorder.status.json`,
`logs\recorder.log`, and one line in the app's log at every app start.

## Fair play and privacy (docs/FAIR_PLAY.md is binding)
- Learn mode observes exactly what normal mode observes - the player's own screen, the game's own
  audio (process loopback), the player's own gated inputs. It adds storage, not new sensing.
- The game's log file is encrypted by BHVR on current builds. We do not decrypt it; it is not used.
- Recordings contain other players' names on screen. They stay local, are never parsed for names
  (OCR masks the name column and scoreboard), and nothing derived from a name is ever stored.
- No telemetry, no upload. The knowledge base is a folder of small local files you can delete.
