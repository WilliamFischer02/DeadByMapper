# Core lane, round m21 (2026-12-17/18 night)

Numbers are labelled MEASURED (run here, on copies), READ (from files), GUESS. Every run: copies in the lane's scratch
folder, `DBM_USER_DIR` set to it, OMP/OPENBLAS/MKL = 2, `cv2.setNumThreads(1)`, below-normal priority, the game check
as a gate before each run.

## 1. Decode once? Measured first - NOT built (stop rule)
Script `scratchpad/m20/core/m21/decode_share.py`: wraps `cv2.VideoCapture` (read / grab / set timed, the decoded frame
positions recorded) and runs each media learner's `extract` alone on a copied session, with the other learners'
evidence of that session from a copy of the owner's knowledge folder. Three sessions that still have video: one long
(2026-12-17_103423, laptop, 10 223 frames), one short (2026-12-15_192747, laptop, 5 866), one desktop
(2026-11-11_172957, 1920x1080 desktop, 14 149). Load: the machine was SHARED - the owner's app and its worker were
running (one DeadByMapper process had 10 083 CPU-seconds), two other lanes ran (audio, vision on video decoding);
CPU load 71 % when sampled at the end. Wall times are therefore upper bounds; the desktop session ran last and its
decode wall is twice its decode CPU (contention).

MEASURED, wall seconds (extract / of it in VideoCapture / frames decoded):

| learner | 12-15 short (laptop) | 12-17 long (laptop) | 11-11 desktop |
|---|---|---|---|
| trial_timeline | 61.6 / 14.6 / 5 865 | 106.5 / 23.6 / 10 218 | 125.9 / 33.7 / 14 144 |
| mouse_yaw | 29.1 / 10.7 / 4 790 | 66.1 / 26.9 / 9 008 | 123.4 / 63.8 / 12 979 |
| camera_motion | 25.3 / 9.8 / 4 755 | 48.7 / 18.6 / 8 971 | 111.2 / 53.3 / 12 822 |
| trial_pictures | 6.2 / 1.4 / 4 300 | 11.1 / 3.0 / 8 351 | 35.0 / 17.3 / 12 307 |
| gate_appearance, leg_footage | 0 (nothing to do on these sessions) | 0 | 0 |
| all media learners | 122 / 37 | 232 / 72 | 396 / 168 |

- Every frame of the video is decoded by trial_timeline (the whole session, also menus); the three others decode
  84-92 % of all frames each (the trial spans). The union of the three dependents is 4 904 / 9 260 / 13 218 frames.
- A `read` is `grab` (the decode, about 0.3-0.4 ms a frame here) + `retrieve` (YUV -> BGR conversion and copy, about
  1.7-2.5 ms): trial_pictures grabs 4 084 frames and reads 217 in 1.4 s, camera_motion reads 4 755 in 9.8 s
  (laptop, MEASURED). The cost is the conversion, not the decode.
- **What a shared pass can save.** trial_timeline cannot join it: the others need its evidence (trial spans, statuses)
  to know which frames to read, and holding a whole trial's frames until its end is unbounded memory (2.7 MB a frame,
  ~6 000 frames a trial). So the pass would serve mouse_yaw, camera_motion and trial_pictures after trial_timeline:
  saving = sum of their decode times - the largest one = **11.2 s (9 % of the media extracts) short, 21.6 s (9 %)
  long, 70.6 s (18 %) desktop**, under contention. Against a whole digest_session (the sound cues' aggregate adds
  170-270 s, m20 note) it is 3-11 %. Even the impossible pass that includes trial_timeline would save 18 / 19 / 26 %
  of the extracts only.
- **Verdict: under the 25 % stop rule on every session -> written up, not built.** The complexity it needs (learners
  as callbacks on one frame stream, or threads in lockstep with a bounded window; checkpoints and "ended at any line"
  across several learners at once) is not worth 10-20 s per match.

What would pay more (all for the lead; none built):
- Gray straight from the decoder: mouse_yaw, camera_motion and much of trial_timeline turn the BGR frame into gray at
  once. `CAP_PROP_CONVERT_RGB = 0` gives the raw YUV, whose Y plane is a gray image without the conversion - but its
  values differ from `cvtColor(BGR2GRAY)` of the converted frame (limited range, rounding): OUTPUT-CHANGING, a version
  bump of three learners = the re-digest bill (trial_timeline alone 5-10 min per session). GUESS: 60-70 % of the
  decode time of those learners (the conversion share above), 25-50 s per long session.
- The sound cues' aggregate (167-269 s per match when it is not deferred, m20 note) is still the biggest single cost;
  the audio lane's band cache (identical output) is the cheapest step there.

## 2. `forget_session` + `tools/learn.py forget`
`digest.forget_session(store, session, root, *, learners, control, apply=True)`: one session out completely.
Order (to REMOVE: the ledger first, then the disk):
0. a note `knowledge/forget/<session>.json` holding the sections it fed (from the ledger entry and the evidence on
   disk). While it exists `needs_digest` says no and `digest_session` refuses (`skipped {"*": "forgotten"}`).
1. ledger: the entry gone, every section it fed owed (`aggregate_pending`), one write;
2. evidence documents and sidecar folders of every learner (also unregistered ones), its labels;
3. ledger again: owed again (an aggregate that ran between 1 and 2 rebuilt the sections WITH its evidence);
4. its rejections (`rejected.drop_session`; after the evidence - until then they kept its trials out);
5. the recording folder;
6. the note goes.
Refuses while the session is being written (`being_written`) and while a digest worker runs: the worker now holds
`run/digest.running` LOCKED for the whole digest (`worker.holding_running`; `msvcrt.locking` / `flock`), released by
the system with the process - an ended worker leaves no stale "running". The note is written BEFORE the worker is asked,
so a worker that starts in between sees the note. Dry run by default in the tool (`--apply` to do it).
Tests `tests/test_forget.py` (13): complete forget + dry run + idempotent; ended at each of the six steps, then nothing
digests it, then the next call finishes and the result is the same; an aggregate between ledger and evidence is owed
again; refuses while a digest runs (and a lock file left behind is no "running"); refuses a session being written;
a session known only to the ledger / only on disk; the tool's list-then-apply; the REAL worker process, held by
a trial, holds the lock (forget refuses) and holds nothing once stopped.
Not covered then: an in-process digest took no lock - fixed in section 5.

## 3. PassView tests (review of M20)
`tests/test_pass_view.py`: `needs_digest(d, view=PassView.read(...))` == `needs_digest(d)` (also `stamps=False`) for a
new session, digested, input stamp changed, version bump, evidence missing, rejected whole (a non-media bump teaches
nothing, a media bump still does), no media. And a real digest (fresh, and a version-bump re-extraction) recorded at
every write: for every view whose ledger is read at one write and listing at the same or a later one, "not pending"
implies done from the listing's moment on.

## 4. The placement race (proposal of m20/core) - fixed, failing test first
`tests/test_placement_race.py` failed before the change (`'map_layout' in []`: the race was not seen) and passes
after it. A counter `knowledge/placed_rev.json`: a placement bumps it AFTER its label is written
(`labels.bump_placed_rev`); a section built from placements (`labels.PLACED_READERS` = map_layout) carries the number
read BEFORE its labels (`_meta.placed_rev`, written by the digest's aggregate); `aggregates_owed` includes sections
whose number is not today's (`labels.placed_owed`). The app's `relearn_map` moves the section's number only if it
was the one before the bump (it rebuilds one map, it cannot vouch for a section that missed another placement).
Older sections and folders without the counter read 0 = 0: nothing becomes owed by the upgrade. Only a section whose
learner has evidence at all can be owed (a test of the leg_review lane, without a map_layout learner, caught the first
version owing a section the app had created alone). A placement whose map could not be relearned by the app (no track)
leaves map_layout owed: the worker rebuilds it (~10 s), which is right - the labels changed and nobody rebuilt.
`layout_learning.py` (localization lane) changed in two places: `apply_placement` bumps, `relearn_map(placed=...)`.

## 5. Review of m21 (BLOCK B1 + S1, S2, N1-N4) - fixed
**B1** `forget ..` / `forget ""` / `forget .` deleted the user folder or every learner's evidence. Now:
`digest.valid_session_id` (`[A-Za-z0-9][A-Za-z0-9_-]{0,63}`, no device names) is checked FIRST in `forget_session`
(why "not a session id"); a valid id nothing is known of is "unknown" and writes nothing (not even the lock file);
`_remove(path, parent, session)` checks right before EVERY delete that the resolved path lies directly in its folder,
is not the folder, and is named `<session>` / `<session>.<rest>` (why "unsafe path"); `tools/learn.py forget` takes a
plain id or a full path whose resolved parent is the recordings folder, else exit 2. Audit of other paths built from
the caller's string: the note `forget/<session>.json` (valid id only), labels by prefix (`<session>.` - an id has no
dot, so no other session's file can match), `rejected.drop_session` (exact key match on the part before `#`),
`forgetting()` (valid id only, else False). Tests: every bad id x apply False/True, through the function and the
tool's main - store, recordings (and for the function the whole tmp tree) byte-identical, no note.
**S1** the running check was asked once and the probe could make a starting worker run unlocked. Now one module
`learning/lock.py`: `knowledge_lock(control, wait_s)` is HELD by the worker, forget and the tool's digest / rebuild.
The worker waits `LOCK_WAIT_S` = 1 s (a probe holds the lock for an instant), then reports `skipped {"*": "busy"}`,
exit 0; the service shows "waiting" and does not count it (`_failed`, `_gave_up`, `_owed_failed` untouched). The probe
`digest_running` is for display only. Tests with the real worker: started in the middle of a forget (step 2 done) it
digests and notes nothing (knowledge byte-identical), then digests normally; a second worker meeting a held lock;
the service four polls against a held lock, then digests; an in-process aggregate holding the lock, with a forget
called between its evidence read and its section write: refused.
**S2** `tools/learn.py digest` / `rebuild` take the lock (exit 1 "in use" when held). The app's own `relearn_map`
(one map, after a placement) does not take it: it never clears `aggregate_pending`, so a forget meanwhile leaves
map_layout owed and the next digest rebuilds it.
**N1** dry run: "YOUR OWN placements / labels for this session (n file(s)) and n rejection(s) will be deleted too.
This cannot be undone." **N2** owing keeps every name already pending, only adds (test with no learners at all).
(Not changed: `digest_session` itself still writes `aggregate_pending` from its learner list - older code.)
**N3** `status` lists half-forgotten sessions. **N4** `_aggregate` stamps `_meta.placed_rev` only from a strict read
of the counter; a counter held open this instant stamps nothing.
Also: the middle of step 2 is a step of its own in the "ended at any step" test; a real open handle on an evidence file
and on a file in the recording folder (Windows) gives "busy", the session stays out of every digest, `status` lists
it, and the next call finishes it.

## 6. Re-check of m21 (APPROVE WITH NITS): S-A, N-a, N-c, N-b
**S-A** The app's housekeeping wrote the ledger without the lock, read-then-write over seconds: a forget in between
was undone (its entry and the old `aggregate_pending` put back) or raised a KeyError. Now `LearnService._housekeep`
runs prune / tidy / compress / thin under `knowledge_lock(control, 0)`; held -> nothing done, `_housekeeping_due`,
"waiting", the next poll. AND `prune_media` / `discard_empty_sessions` write through `_mark_sessions`: re-read the
ledger right before the write, update only the keys they changed, only in entries that still exist - nothing inserts
a session key, so no entry can come back (chosen over a per-session merge of the old copy: the old copy is never
written at all). `compress_pruned_events` and `thin_pictures` never write the ledger. The worker cannot start during
housekeeping (the same service starts it afterwards); `tools/learn.py digest` meanwhile waits a second, then exit 1.
**N-a** step 5 deletes only a folder (`is_dir()`, as the dry run lists). **N-c** the service probes the lock before it
starts a worker and backs off (poll interval doubling to 60 s; the health line says HELD once, the view "waiting").
Forget now also waits a second for the lock (the probe holds it for an instant). **N-b** in docs/LEARNING.md.
