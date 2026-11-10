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
        |  digest (background thread, only while no trial is running)
        v
knowledge/evidence/<learner>/<session>.json (+ small sidecars)     labelled slivers      (small, kept forever)
        |  aggregate (always over ALL evidence, never incremental)
        v
knowledge/<section>.json (+ sidecars)                               what the live app loads
knowledge/ledger.json, metrics.json                                 provenance + quality over time
```
- **Sessions** are private screen/audio captures. They never leave the PC, are git-ignored, and their
  raw media is pruned (oldest first) once every learner has seen them and the total exceeds
  `settings.learn.keep_media_gb` (default 10 GB, about 20 trials at ~0.5 GB each). Events and evidence stay.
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
  2-3 s audio snippets around a labelled cue. Never names, never full frames.
- **Knowledge** is rebuilt from all evidence every time. So an improved algorithm re-learns from
  every trial ever played (`tools/learn.py rebuild`), a learner version bump re-extracts the sessions
  whose media still exists, and deleting a session's evidence removes its influence completely.
- **Metrics** (`knowledge/metrics.json`) are appended after every digest: each learner scores its own
  knowledge, on held-out sessions where it can. That history is the honest answer to "is it getting
  better?" and drives the level meters in the dashboard.

## Why it genuinely improves with data (not a progress bar)
The sensors label each other. One sensor that is certain about a moment labels the others for free:

| Certain signal (label) | Labels | Learner | Improves |
|---|---|---|---|
| HUD generator counter drops (vision) | the sound at that instant | `audio_cues` | hearing a completed generator / powered gates ~instantly, even with the HUD unread |
| Visual Terror Radius heart on the character (vision) | heartbeat audio present / rate | `heartbeat` | the killer-distance band from sound alone |
| Intro title OCR matched to a known map | per-map title reads, alias spellings | `trial_timeline` | map identification speed and robustness |
| Optical flow of the picture vs. mouse counts | degrees per mouse count | `mouse_yaw` | the breadcrumb's shape (no calibration wizard) |
| Repair progress bar / long holds (vision + input) | "the player stood at a generator here" | `trial_tracks`, `map_layout` | generator spots per map, hence how fast the dot locks |
| Developer or player ground truth (`knowledge/labels/`) | anything | all | scoring detectors against truth |

Every learner follows one contract (`learning/learner.py`): `extract(session) -> evidence`,
`aggregate(all evidence) -> knowledge`, `evaluate -> metrics`, `describe -> player-facing words`.
Learners are auto-discovered from `learning/learners/*.py` (module-level `LEARNERS`), ordered by
`requires`. `learners/sessions.py` is the minimal reference.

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

## Commands
```
uv run python -m deadbymapper --learn            # start in learn mode (same as the dashboard switch)
uv run python tools/learn.py status              # knowledge, pending sessions, growth history
uv run python tools/learn.py digest [<session>]  # digest now (the app does this by itself between trials)
uv run python tools/learn.py rebuild             # re-aggregate from stored evidence
uv run python tools/learn.py prune --keep-gb 5
uv run python tools/learn.py tidy [--apply]      # sessions in which nothing was played: list / delete
uv run python tools/session_media.py <session> --frames 30 --out <dir>   # look inside a session
```

## Fair play and privacy (docs/FAIR_PLAY.md is binding)
- Learn mode observes exactly what normal mode observes - the player's own screen, the game's own
  audio (process loopback), the player's own gated inputs. It adds storage, not new sensing.
- The game's log file is encrypted by BHVR on current builds. We do not decrypt it; it is not used.
- Recordings contain other players' names on screen. They stay local, are never parsed for names
  (OCR masks the name column and scoreboard), and nothing derived from a name is ever stored.
- No telemetry, no upload. The knowledge base is a folder of small local files you can delete.
