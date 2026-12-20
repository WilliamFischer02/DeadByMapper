# CLAUDE.md - DeadByMapper operating manual (read fully before any change)

DeadByMapper is a Windows companion app for Dead by Daylight (DBD): a glanceable, always-on-top
**live minimap pane** during trials (where am I, where are the generators, which one next, how close
is the killer) and a **dashboard** outside trials (game link, sensor health, calibration, map data).
Owner: William Fischer / Goob Entertainment Co. Target machine: Windows 11, i5-13600K, RTX 5070.

## 0. The one rule that overrides everything - FAIR PLAY (docs/FAIR_PLAY.md)
DeadByMapper only OBSERVES what the player already perceives: pixels on their own screen (OS capture
APIs), the audio they hear (WASAPI loopback), their own keyboard/mouse (Raw Input, read-only), and the
log/config files DBD writes to disk (shared read). It NEVER reads/writes game memory, injects DLLs,
hooks DirectX/Present, sniffs packets, modifies game files, synthesizes input, or shows information
the player could not perceive (killer position/identity, hidden auras). Breaking this risks the
user's account under BHVR's "third-party software ... unfair advantage" rule. If a task seems to
require it, stop and ask. The fair-play-reviewer agent audits every milestone.

## 1. Current state (version 4.6.0, 2026-12-19, made on the LAPTOP - details in docs/HANDOFF.md, every version in CHANGELOG.md)
| Area | State |
|---|---|
| Core (events, bus, clock, geometry, lifecycle) | Implemented + tested. `core/events.py` is THE contract. |
| Game link | Process/window tracking verified on hardware. **The game's log is ENCRYPTED and is never decrypted** - the log tail reports `disabled`; map and trial state come from the screen. |
| Capture, raw input, audio loopback | Verified on the user's PC (M1). Capture/analysis width is 1280 px in every mode. |
| Perception (`perception/`) | Runs on real frames: screen state, map name from the intro title (OCR; matched as a whole line, never stored as read; a map belongs to ONE trial), HUD generator counter incl. the gates-powered icon, action labels (repair/heal/mend/cleanse/unhook), own status incl. hook stages, death and escape, teammates' hooks/sacrifices, exit-gate-opened (collapse timer), Visual Terror Radius heart, optical flow (`MotionObserved`). Verified on 3 recorded survivor trials, two of them held out (1920x1080, HUD 100, en). Exit-gate SIGHTING needs two sessions in which the player opens a gate (appearance is learned, silent until then). HUD portraits are judged against each slot's own start-of-trial portrait (a white-haired teammate was read as "hooked": 20 hooks in one trial); a teammate hook needs a down / carry before it, at most three per survivor; the tally words (SACRIFICED, ESCAPED, DEAD) count only under MATCH RESULT. Open: own-status flicker (a red ring around the own portrait; `carried` / `downed` from the progress label), and the live 13-hook storm on ONE slot that the recording does not reproduce. **Measured 2026-12-18 on 39 held-out trials: on the LAPTOP today's reader has 15 false and 15 missed teammate hook runs of 144 and misses 10 of 67 own hooks (a carried figure joins the portrait's pie edge and reads as hooked; the own red ring passes the skin test); the desktop is right. A reader that fixes it is merged OFF (`hud_reader.PORTRAITS_M21_LIVE`) until it is scored on new matches.** **Scored once, 2026-12-19, on six new laptop trials against eye truth: the new reader 0 false / 0 missed teammate hooks of 22 (today's: 1 / 2), 2 of 8 own hooks missed (today's: 3), deaths 0 / 0 both - and it failed pre-written rule 4 by ONE read (own "hooked" precision 31/32 against 18/18, at the own sacrifice). It stays OFF; that set is used up (`docs/research/2026-12-19/hud.md`). The LIVE reader of that night had 0 false / 0 missed teammate hooks: its replay understates it.** Killer HUD, TAB overlay, other HUD scales/languages: never seen. |
| Audio (`audio/`) | Learned cue detector, v4 (M20): each cue is judged per SETUP (resolution, volume, headphones) on whole held-out trials and published only where it passes (detection >= 50 %, precision >= 80 % from the upper false-alarm bound, >= 3 trial-hours, >= 12 labels). **Laptop: gates powered 32/32 (0.09 false per trial-hour), gate opened 23/31 (0), hook 61 % (2.9) are published**; generator (13 %) and sacrifice (30 %) withheld there, every cue on the desktop (hook needs about one more trial-hour), and an unknown setup gets nothing. Live detector on 8 held-out sessions: gates 4/4, gate opened 3/4, 0 false; hook 21/49 with 9 false - a thin margin, and nothing reads the hook or gate-opened cue yet (no QML draws them); gates powered sets the model only while the HUD counter is unread. The HUD is the authority. Cues and the "terror radius audible" model run ONLY on blocks that are the game's own sound (`pipeline.game_taps`; never device loopback), no cue out of silence or before a game-rule earliest time, starved recordings do not train. The aggregate judges the newest 15 trial-hours per setup, one trial in memory. Sound is stored and learned ONLY from process loopback. Distance tiers are NOT calibrated - the UI says "near", never metres. |
| Learn mode (`learning/`, `recording/media*.py`) | Sessions (picture + game audio + gated input) -> evidence -> knowledge, auto-digested by a worker PROCESS (`learning/worker.py`: idle priority, paused while a trial loads or runs), raw media pruned. Menus leave a five-minute rolling tail; a session without a trial is deleted after its digest. Learners are auto-discovered from `learning/learners/`. The recorder writes nothing under 5 GB free and the Learning card says "paused" with the numbers. docs/LEARNING.md. |
| Map data | **Round 7 (4.6.0): 44 of 47 real maps are `partial`** - the three Raccoon City Police Station variants and The Underground Complex have two floors too (outlines from the wiki's per-floor drawings; the SCALE is one number per map from a community raster and is UNVERIFIED: the west wing comes out larger than the full station, the Underground Complex 29 % under the wiki's area). Area at most, like every two-floor map. `stub`: Trickster's Delusion, Forgotten Ruins, Hartshorne Mall. Before it, round 6: 40 of 47 real maps `partial` - Midwich Elementary School and The Game now have TWO FLOORS in one frame (`floors[].bounds_polygon_m`, `connectors`: stairs / drops; `tools/import_floors.py`; the map-level outline is the footprint), all `verified: false`, Midwich's scale in doubt. **A two-floor map gets an area at most** (`localizer.MULTI_FLOOR_AREA_ONLY`: never a dot, never LOCKED, nothing aligned or learned by itself) until the localizer has a floor state and a false-LOCKED bench row. 7 maps stay `stub`. Before round 6: 38 of 47 real maps are `partial`: real metric outline from the wiki's tile-layout diagrams + registered community callout sheets (user's private overlays folder, never in git). Round 4 added NUMBERS per map (`tools/import_callouts.py`): an 8 m `tile_grid` (36 maps), clock 1-12 + callout words (35), 3x3 zones (38), main building / shack boxes (30 / 31) - all `verified: false`, `fixed: false`, drawn as reference, never used by the localizer. Clock 12 is the top of the artist's picture; nothing in the game fixes it. No generator / gate / hook spots - they are learned from play. 9 multi-floor / unsourced maps stay `stub`. Sources and licences: `THIRD_PARTY_NOTICES.md`. |
| Localization | Authored maps: particle filter + path matcher (bench unchanged, 0 % false-LOCKED). Real maps (outline only): global search with a turn-scale bank, whole-trial batch alignment, learned spots from placed routes; an ESTIMATE from the first generator on, never a pose off the map, no confidence when the route cannot fit (round three). On the six recorded trials: NO FIX, then an estimate at 1-2 % mass, never LOCKED - maps do not yet improve by themselves (no automatic placement). **Round 4: the pane shows an AREA until a dot is earned** (`localization/display.py` `DisplayGovernor`: display jumps 7-14 per real trial -> 0; no recorded trial earns a dot yet, so real trials show soft regions for the whole trial). Honest simulator: `sim --realism`. Heading-loss models (carry, heavy tails) are built and OFF. A fresh PC starts from a seed / carried turn rate (`input/turn_prior.py`), not the 0.04 placeholder; the owner's knowledge after the re-digest: 0.1087 deg/count +- 7.1 %, 11 trials, at slider 50 / FOV 95. Mouse turn rate is learned from play, only while the camera is the player's (`mouse_yaw` v5): 0.109 deg/count +- 7.4 % on the recorded trials - three clean measurements differ by up to 11 % and nobody knows why yet (`tools/bench_turn_rate.py`; the owner's calibration recording is the next step). Benches: `tools/bench_localization.py`, `bench_global.py`, `bench_learning.py`. **Round 5:** the owner's marks count on outline-only maps (F10 / a perceived gate = at the outer wall, a mark at half weight; F9 = turn-scale closures; before, `_on_mark` dropped them). The first marked real trial (Thompson House) still fits FOUR ways (top family 0.24): area all trial, no dot, no automatic placement. The laptop's turn rate is learned: 0.1324 deg/count +- 11 % (2 trials; by 2026-12-19: 0.1334 +- 1.4 % from 76 trials) - the value carried from the desktop was 25 % low. Open before anything else: 1 false LOCKED in 20 seeds on the square test arena with heading jumps (no heading-consistency veto). |
| Other resolutions | The HUD layout at a non-16:9 size (the laptop is 2560x1600) is chosen by evidence among four candidate models (`capture/regions.py` `HudLayout`, `perception/hud_layout.py`), saved per resolution in `calibration/`. First laptop session (`2026-12-14_164517`, two public trials): map titles, trial start and action labels read; **the TRIAL HUD at 16:10 is the "box" model (16:9, client-wide, centred vertically) while menus / lobby / loading follow another rule** - so the layout is decided per SCOPE (one arbiter for the trial HUD, one for the menus, `layouts: {trial, menu}`), and the game's own 16:9 letterbox at 16:10 (40 of 800 rows) is not the intro. On that session after the fix: generator counter 5-4-3-2 and 5-4-3-2-1-0, 23 interactions, own status incl. downed / carried / hooked, both titles at 1.00. Not read there: the outcome (MATCH RESULT), the event loading screen. Flow / gate / heart masks are still whole-frame fractions. 16:9 is bit-identical. |
| UI | Map detail on pane and Maps page: clock numbers / zones (`ui.map_callouts`), tile grid + reference layout (`ui.map_tiles`), governed display (dot / soft regions / nothing + reason). One live copy per user folder (a second launch brings the running dashboard to the front). See-through pane (opacity setting), trial states (loading / in trial / gates powered / escaped / died), heartbeat meter without a fix, reference underlay, found objects (generators worked on, remembered exit gates), icon rail (Live / Routes / Learning / Calibrate / Maps), minimap Auto/On/Off (F7 in the game shows / hides it for now, never saved), overlay or normal-window mode (`ui/pane_window.py`), **overlay size S - XXL (`ui.pane_size`)**, **the dashboard stays open during a trial unless switched to "Minimap only" (`ui.dashboard_in_trial`)**, calibration page, **routes page: watch a trial's stored video back next to its map with "you" at the video's time, and place the route (drag, turn, undo, suggestions) - `ui/playback.py`; only the player's own trial picture is ever shown**, footage budget on the Learning page. Rendered offscreen only so far - needs the user's eyes on the real display. Marks answer: a 2 s pill over the map per F9 / F10 / F8 ("Generator noted" ...) and a footer tally - the one toast the pane has. |
| Simulator, `--demo`, `--replay` | Demo exercises loading, cues, gates, escape. `--replay <learn session>` runs the WHOLE live pipeline on the recorded picture and sound. |
| Packaging | **Laptop: the installed exe is 4.6.0, `a9aa146`** (installed 2026-12-19 07:19, app and background recorder; 2362 passed / 2 skipped, smoke test exit 0, 277.1 MB, hand-over 3 of 3, a rejected trial rebuilt once, the app log and the recorder's status say `4.6.0 (build a9aa146)`; two of the owner's matches replayed on the new outlines: an area all trial, no dot, no LOCKED, no stall when the map is set; settings unchanged; nothing of it seen on the owner's screen). Before it: 4.5.3, `9d050a2` (the first build with a version number, `CHANGELOG.md`; installed 2026-12-19 05:05, app and background recorder; 2329 passed / 2 skipped, smoke test exit 0, 277 MB, hand-over 3 of 3, a rejected trial rebuilt once, the app log and the recorder's status say `4.5.3 (build 9d050a2)`, a new session's meta carries `app_build`; settings unchanged). Before it: 4.5.2, `4e64f9f` (M20 + M21 + the idle fixes; installed 2026-12-18 03:59, app and background recorder; 2315 passed / 2 skipped, smoke test exit 0, 277 MB, hand-over 3 of 3, a rejected trial rebuilt once, two starts with the game closed: thin tick trail and the first session removed; the real app idles at about 4 % of a core, 12 % before; settings unchanged; nothing of it seen in a real match). Before it: `171e0a5` (03:19, the routes re-read fix), `645ff0f` (M20 + M21; installed 2026-12-18 01:37; 2268 passed / 2 skipped, the packaged worker re-extracted a copied match's sound as v4). Before it: `aac8740` (M19, the tree of merge `399a0e4`; installed 2026-12-17 17:50, app and background recorder; 2006 passed / 2 skipped, smoke test exit 0, 276.9 MB, hand-over 3 of 3, the packaged app rebuilt its sections without a rejected trial in 22 s on a copy, settings unchanged; the Reject button not yet seen on the owner's screen). Before it: `11f7c8d` (M18, installed 2026-12-17 13:35, app and background recorder; 1997 passed / 2 skipped, smoke test exit 0, 276.8 MB, hand-over 3 of 3, the packaged worker extracted pictures and motion of one copied session, settings unchanged; not yet seen in a real match). Before it: `097fe9a` (M17, installed 2026-12-17 09:55, app and background recorder; 1979 passed / 2 skipped, smoke test exit 0, 276.8 MB, hand-over 3 of 3, settings unchanged; live scan not yet seen in a real match). Before it: `7f25cc2` (M16, installed 2026-12-16 18:53 with the background recorder; 1898 passed / 2 skipped, smoke test exit 0, 276.7 MB, hand-over 3 of 3, settings unchanged; not yet seen on the owner's screen or in a match). Before it: `eab0cad` (M14, installed 2026-12-16 09:33; 1565 passed / 2 skipped on `e4b279d`, smoke test exit 0, 276.9 MB, settings unchanged; not yet seen in a real match). Before it: `30bb409` (round 8: single generators can be moved, reasons, footage check; built 2026-12-15, 1251 passed / 2 skipped, smoke test exit 0, 276.2 MB). Before it: `735933a` (round 7, built 2026-12-15 17:40, 1201 passed / 2 skipped, smoke test exit 0, 276.1 MB, owner's settings unchanged). Before it: `a6e948b` (round 6 + review 10b fixes + the F6 key, built 2026-12-14 22:21, smoke test exit 0, 275.9 MB; Desktop + Start Menu shortcuts). Before it: `3a92e34` (21:52), `a93c120` (round 5). The owner's settings there have Learn mode OFF - with the exe nothing is recorded until it is switched on in the dashboard. On the desktop: exe build + installer (`packaging/build.ps1`): **the installed exe is still `ec01b38`** - the evening round of 2026-11-11 (model, portraits, audio v3, mouse_yaw v4) is NOT built or installed, because the owner's app was running. Last build: rebuilt and reinstalled 2026-11-11 01:35 at `ec01b38` (digest worker process, map per trial, dark-map intro, whole-line titles, reviews 6 and 6b). Checked on the built exe with a throw-away folder: the worker digests a copied session, is held while a real trial runs, stops when the app closes and leaves by itself when the app is gone. The build of 00:28 (`03ec32e`) was used by the owner for three trials: maps identified and cleared per trial, capture at 30 fps. |

## 2. Commands (Windows, from repo root; Claude Code's shell is Git Bash - these work there too)
```
uv sync --extra windows --group dev          # install (first time: scripts/bootstrap.ps1)
uv run pytest -q                             # all tests (GUI test runs offscreen); if pytest dies at exit on
                                             #   %TEMP%\pytest-of-<user>, add --basetemp=<a scratch folder>
uv run ruff check . ; uv run ruff format .   # lint / format (CI runs ruff check)
uv run python -m deadbymapper --demo         # see the whole pipeline without the game
uv run python -m deadbymapper                # live mode (needs DBD running for most sensors)
uv run python -m deadbymapper --learn        # live + learn mode: record picture, game audio, gated input per trial
uv run python -m deadbymapper --record       # live + record events only to %LOCALAPPDATA%\DeadByMapper\recordings
uv run python -m deadbymapper --replay <dir> # replay a session; a learn session runs the whole live pipeline on its media
uv run python -m deadbymapper --replay <dir> --replay-from 250 --replay-auto --headless 90 --watch 5
                                             #   ... from 250 s after the first frame, without the recorded manual actions,
                                             #   printing what the pane would show every 5 s (the integration test for detectors)
uv run python -m deadbymapper --demo --headless 8          # no UI, prints a status line
uv run python tools/learn.py status          # knowledge base: what is known, pending sessions, growth history
uv run python tools/learn.py digest [<session>] [--force]  # sessions -> evidence -> knowledge (the app does it between trials)
uv run python tools/learn.py tidy [--apply]  # learn sessions in which nothing was played: list / delete (the app deletes them itself)
uv run python tools/session_media.py <session> --frames 30 --out <dir>   # stills / spectrograms of a learn session
uv run python tools/perception_probe.py <session>          # detected timeline of a recorded trial
uv run python tools/audio_replay_eval.py <session>         # cue hits/misses and terror-radius confusion on a session
uv run python tools/fetch_overlays.py --list               # the ONLY network code: reference overheads -> user's overlays folder
uv run python tools/overlay_preview.py <map_id>            # check a map's outline + overlay registration (PNG under qa/)
uv run python -m deadbymapper --demo --screenshot qa/screens/1 --screenshot-delay 45   # visual QA
uv run python tools/bench_localization.py    # localization benchmark (paste before/after in reports)
uv run python tools/truth_ledger.py          # errors in METRES against the owner's own points (on a copy of the knowledge folder)
uv run python tools/bench_turn_rate.py       # learned turn rate: value, sigma, what one more trial can move
uv run python tools/audio_cue_bench.py --knowledge <dir> --scratch <dir outside the repo> <session ...>
                                             #   sound cues on whole held-out trials (hits, false alarms, lag)
uv run python tools/validate_maps.py --verbose
uv run python tools/gen_map_stubs.py         # never overwrites authored maps
uv run python tools/gen_schemas.py           # after any change to world/map_model.py or settings.py
uv run python tools/log_probe.py <DeadByDaylight.log>
uv run python tools/recording_info.py <session dir> --marks   # first look at a user's recording
powershell -ExecutionPolicy Bypass -File packaging\build.ps1   # exe + install + Desktop shortcut
uv run python tools/release.py check        # version numbers agree; `tag` after an install; `list` = every number and its tag
```

## 3. Repo map and ownership (parallel agents stay inside their lane)
| Path | Owner agent | Notes |
|---|---|---|
| `src/deadbymapper/core/`, `app.py`, `__main__.py`, `config/` | **lead (you)** | Contracts. Subagents propose changes, lead applies. |
| `capture/` (except regions.py), `gamelink/window_tracker.py`, `gamelink/win32_util.py` | capture-engineer | |
| `gamelink/process_watcher.py`, `log_tail.py`, `log_parser.py`, `game_config.py`, `data/game/log_rules.json` | lead (or vision for map rules) | |
| `input/` | input-engineer | observe-only |
| `localization/`, `sim/` | localization-engineer | bench numbers in every report |
| `perception/`, `capture/regions.py`, `data/game/prompts.*.json`, `hud_regions*.json` | vision-engineer | |
| `audio/` | audio-engineer | |
| `ui/` | ui-engineer | docs/UI_DESIGN.md is law |
| `world/map_model.py`, `world/map_registry.py`, `data/maps/`, `data/schemas/`, `tools/` | map-data-engineer | schema changes need lead sign-off |
| `world/match_model.py`, `world/gen_strategy.py` | lead | |
| `learning/` core (`store`, `session`, `learner`, `digest`, `service`, `labels`, `view`), `recording/` | lead | The learner contract and the timeline item schema (`learning/labels.py`) are contracts. |
| `learning/learners/<name>.py` | the lane whose knowledge it is (vision: `trial_timeline`; audio: `audio_cues`, `heartbeat`; localization: `mouse_yaw`, `trial_tracks`, `map_layout`) | Auto-discovered via a module-level `LEARNERS` list - no shared file to edit. |
| `packaging/`, `scripts/`, `.github/` | release-engineer | |
| `docs/` | everyone updates their section; lead owns ROADMAP/HANDOFF/DECISIONS | |

## 4. Architecture in one breath (details: docs/ARCHITECTURE.md)
Sensors (process/window, log tail, Raw Input, WGC frames, WASAPI audio) -> **typed events on the
EventBus** -> perception (state machine, map identifier, prompts/HUD/flow readers, heartbeat) ->
**Localizer** (particle filter + PathMatcher) -> **MatchModel** (gens, gates, terror ring, strategy) ->
**AppBridge** (30 Hz, change-only signals) -> QML (Dashboard window, Minimap pane window).
Frames and audio blocks never go on the bus (latest-frame mailbox / callbacks); only observations do.
Everything is replayable: record events -> replay -> same outputs.

## 5. Conventions (violations are bugs)
- **Units/frames**: metres; map frame origin top-left of the map bbox, +x right, +y DOWN; headings in
  degrees, 0 = map up, clockwise. Camera-relative intent: W=0, D=90, S=180, A=270. Timestamps: `ts_ns`
  from the single monotonic clock. See `core/geometry.py`.
- **Events** are frozen dataclasses with defaults for new fields; they must round-trip through
  `to_record/from_record` (tests/test_core.py). Renames need RECORD_SCHEMA_VERSION bump + migration.
- **Threads**: bus handlers run on one dispatcher thread (keep them < 1 ms); sensors on their own threads;
  UI reads immutable snapshots. Never touch Qt objects off the Qt thread.
- **Failure policy**: optional services degrade (ServiceHealth "degraded"/"down" + human detail) and the
  app keeps running. Never crash the pane mid-trial.
- **Data honesty**: unverified knowledge is labelled (`verified: false`, `status: stub`, `calibrated: false`)
  and the UI shows lower confidence. Never invent coordinates, log formats, prompt strings or bpm values.
- **Style**: Python 3.12, type hints everywhere, ruff (config in pyproject), small pure functions for
  testability, Windows-only code guarded by `sys.platform == "win32"` and tests marked `windows_only`.
- **UI**: tokens from `ui/theme.py` only; vector, pixel-snapped, no blur; zero QML warnings.

## 6. How we work (multi-agent protocol)
1. Lead reads `docs/HANDOFF.md` (latest entry) and `docs/ROADMAP.md`, plans the milestone, freezes any
   contract changes FIRST (events, settings, map schema) and commits them before fanning out.
2. Fan out subagents (definitions in `.claude/agents/`, all `model: opus`, `effort: high`) on
   independent lanes. Use `isolation: worktree` for lanes that touch many files; one branch per lane
   (`m3/vision-state-classifier`). Give each a precise brief: goal, files, acceptance tests, constraints.
3. Each lane: tests first, implementation, `uv run pytest -q` + `uv run ruff check .` green, report with
   what was verified on hardware vs. what needs the user.
4. Lead merges lanes one at a time, re-running the full suite after each merge.
5. **fair-play-reviewer** reviews the merged diff; BLOCK findings are fixed before the milestone closes.
6. Lead appends to `docs/HANDOFF.md` (state, next steps, open questions) and `docs/DECISIONS.md`
   (decision, reason, alternatives) at the end of every session. Commit with a clear message.
7. **Versions (the owner's rule, 2026-12-19; `CHANGELOG.md`):** `x.y.z` = overhaul . feature round . fix. Every build that is
   installed on a machine has its own number: raise `__version__` (and `pyproject.toml`), add the `CHANGELOG.md` entry in plain
   words, build, install, then `tools/release.py tag` and update the "Installed where" table (laptop AND desktop rows; a row says
   how it is known). `build.ps1` refuses a number that disagrees or was already used for other code. Say the number, not only the
   commit, in reports to the owner.
8. **The other machine (the owner's request, 2026-12-20; `docs/DESKTOP_SYNC.md`):** after an install, push `main` and the tags
   (`git push origin main --tags`; never force) and add a row to the log in `docs/DESKTOP_SYNC.md`; when a process, a switch or
   a check changes, change that file's steps too - it is what the other machine's agent reads first. Pull before building.
   The GitHub repository is PUBLIC: nothing from the owner's folder, no picture, no sound and no name ever goes into a commit.

## 7. Hardware-in-the-loop (you cannot run DBD - the user can)
Things only the user can do: run the game, play custom games/KYF, enable in-game options, look at the
screen. When you need ground truth, ask with an exact script, e.g. "In your next public match, with
Learn mode on, press F9 at each generator you touch, F10 at a gate switch, play it out,
quit, tell me the folder name." Recordings land in `%LOCALAPPDATA%\DeadByMapper\recordings\`
(docs/DATA_COLLECTION.md). Batch your asks: one session should serve several lanes.

## 8. Gotchas we already hit
- QML: an `id` may not shadow a JS global (`gc`, `print`, `escape`...). Item has a built-in `state`
  property - use `genState`. Root `QtObject` window properties can't be read via `QObject.property()`
  from Python (QQuickWindowQmlImpl) - find windows with `QGuiApplication.topLevelWindows()` by title.
- Tear down `QQmlApplicationEngine` before the bridge, or QML logs "Cannot read property of null".
- Offscreen Qt for tests/screenshots: `QT_QPA_PLATFORM=offscreen`, `QT_QUICK_BACKEND=software`.
- DBD runs on UE5 since patch 7.7.0: configs live in `...\Saved\Config\WindowsClient\` (older:
  `WindowsNoEditor`; Game Pass may use `WinGDK`). DBD writes a NEW `DeadByDaylight.log` every launch.
- Transparent overlays cannot draw over exclusive fullscreen: recommend Windowed Fullscreen, or put the
  pane on a second monitor. Capture still works.
- Particle-filter "stuck" handling must be a shared gate, not per-particle coin flips (biases speed).
- Raw Input INPUTSINK is system-wide: never bypass `InputGate` (input/privacy.py) - it is what keeps
  `--record` from logging keystrokes typed in other apps.
- The observed key set (game binds + F7 minimap, F8/F9/F10 marks, F6 floor change) is pinned by a test in
  `tests/test_input_privacy.py`; a new key needs the user's explicit OK first (F7 has it, 2026-11-10; F6,
  2026-12-14: "I am changing floor here", a label only until the localizer has a floor state).
  F7 is a command (`HotkeyMapper(commands=...)` -> `App.request_pane_toggle`), never a `UserMark`.
  It shows / hides the pane for NOW (`bridge._key_show`) and never changes the saved `pane_mode`: as a
  shortcut to the switch, one press left the owner without a minimap for six trials (2026-11-10).
  Nothing a key does in a trial may outlive the trial unless the dashboard says so.
- F9/F10 hotkey marks are landmark fixes AND labels; the localizer de-duplicates a mark and a perceived
  interaction within 3 s. In replay, marks come from the recording (HotkeyMapper is live-only).
- Choose the HEAVIEST cluster for the estimate, not the densest bin; keep hysteresis between clusters.
- The game's log is encrypted (10.2.2). Do not "fix" the log sensor by decrypting: that is a BLOCK.
- No game art / game audio / screenshots in git, ever: detectors use OCR text, geometry and colour
  statistics, or templates harvested at runtime into the user's knowledge folder; tests draw their
  images and synthesise their sounds in code.
- Never OCR or store other players' names: all OCR goes through `perception/screen_text.py`
  (`TextSpotter`), which honours `privacy: never_ocr` regions and returns whitelisted phrases only.
- A user who is playing must not be disturbed: render UI with `QT_QPA_PLATFORM=offscreen` only, never
  kill processes you did not start, and keep CPU moderate. Lanes share ONE scratchpad directory - use
  a subfolder per lane.
- Two sensors may report one moment seconds apart (the sacrifice sound leads the HUD skull by ~9-11 s):
  de-duplicate per (cue, source) in `MatchModel`, never by a single global window.
- A heartbeat/terror model that is not calibrated (`confidence <= 0.5`) may light the meter but must
  not put metres on screen (`TerrorView.calibrated`).
- Manual labels are merged INTO the `trial_timeline` evidence; a learner that also reads the label
  files directly must de-duplicate (a doubled trial span counts every second twice).
- A learn-mode recording that idles in menus costs ~20 MB/min at full rate; the recorder thins to
  1 fps without sound, but only while screen perception is demonstrably alive and no movement key is
  held. Even 1 fps is 180 MB/h, so the idle trail is a ROLLING tail (newest 5 idle-only segments),
  idle ticks are written every 5 s, and a session with no trial is deleted after its digest
  (docs/LEARNING.md). Anything new that writes per frame or per tick must be bounded in TIME, not
  just in rate - "left in the main menu overnight" is a normal way to use a game.
- Never run two builds against one knowledge folder (a dev instance left open next to the exe): stop
  the old one first. Learners only re-extract upwards, but both instances would still record.
  Live mode now refuses a second copy per user folder (`core/single_instance.py`): the second launch
  only asks the first for its dashboard (`show.request`). Two copies both answer F7 - their minimaps
  took turns and the owner could not hide the pane (2026-11-10). A dev `--headless` live run next to the
  installed app exits with code 3 unless it has its own `DBM_USER_DIR`.
- "Why was the pane up / the dashboard gone?" is answered by the app log (`ui mode: a -> b`,
  `minimap: a -> b`) and by WHICH copy owns the windows (`faulthandler.log` lists every start with its
  pid). The dashboard stays open during a trial by default (`ui.dashboard_in_trial`, the owner's wish of
  2026-12-14); with that off a detected trial hides it, and a hidden window has no taskbar button.
- GUI tests wait for a RESULT (`_wait(qt, bridge, cond)`), never for a fixed number of pumps: one slow
  bus handler (setting the map takes 0.15-0.25 s) queues everything behind it, and a failed GUI test
  leaves its windows behind, which fails the next test that looks a window up by title.
- Background shells started with `uv run python -m deadbymapper ...` keep running across the
  session: note the code they loaded. An instance older than the quit-request feature
  (`e908a7c`) can only be stopped with TaskStop.
- Anything that launches the app for a check (installer warm-up, build smoke test, QA renders) must set
  `DBM_USER_DIR` to a throw-away folder: an offscreen run once saved the top-right of Qt's 800x600
  screen as the user's minimap position. Never edit the user's `settings.json` while the app runs (it
  rewrites the file from memory) - wait until the dashboard is closed (`scratchpad/lead/fix_pane_spot.py`
  shows the safe pattern).
- When reading a session's events by hand, use ONE clock: seconds since the session's FIRST event. A script
  that sets its zero at the first PoseEstimate is trial-relative and made the lead report two detection
  errors that did not exist (2026-11-10).
- A learned number that steers the live app (turn rate, flow gain, ...) needs a plausibility range, a
  minimum amount of evidence and a combination no single measurement can decide: formal fit errors lie.
  When a trial looks absurd (dot off the map), check `knowledge/mouse_yaw.json` first.
- Sessions rotate per trial: anything a later session needs to stand alone goes into
  `LearnCapture.write_session_context` (process, window, state, map).
- Finds are PINNED in map coordinates when made (`DiscoveredView.mx/my/pin`); never re-map an old route
  point through the pose of the moment (it drags along every change of hypothesis and all drift since).
  A pin made under an estimate is `approx` for the pane (dimmed, no snap).
- On outline-only maps the pane shows an ESTIMATE from the first generator on (owner's request): SEARCHING
  with no mass floor, sticky (`Localizer._shown_mode`), drawn through `bridge.MAPPED_STATUSES`. It must
  never look or count as LOCKED, and only the heaviest mode may confirm.
- A `menu` screen during a trial is the game's Esc menu, not the end of the trial: the state machine
  keeps IN_MATCH (`MENU_ENDS_TRIAL_NS`). Any new consumer of screen states must not treat menu as
  "trial over" either - the offline timeline still has its own segmentation.
- The optical-flow yaw is NOT armed for the turn scale (`app.FLOW_TURN_SCALE_ENABLED`): its gain is
  circular with the learned turn rate. Do not switch it on without the bench row in docs/LOCALIZATION.md.
- A quit can be vetoed: Qt 6 asks every window before `quit()` and cancels it if one refuses. The dashboard refused its close while "Saving..." was
  up, so Save and Discard at the closing question both left the app running for good (the owner's PC, 2026-12-17; builds up to `aac8740`). Once
  `bridge.quitting` is true no window may refuse; a test of the quit path runs the real `_end_app` inside `exec()` (`tests/test_ui_quit.py`) - every
  earlier test replaced `_end_app` and saw nothing. A quit that hangs now leaves every thread's stack in `logs/faulthandler*.log` (`core/hang_watch.py`).
- Quit only through `bridge.requestQuit()`: the minimap window answers a close by hiding, and Qt
  cancels `QGuiApplication.quit()` when a visible window vetoes its close - the app would live on
  with no window. The dashboard's X, `--screenshot` and the exit-request file all use that path.
- To stop a running instance from a shell (e.g. to start a newer build while the user plays):
  create `%LOCALAPPDATA%\DeadByMapper\quit.request` - it exits as cleanly as the X button and
  finalises the recording. Never kill the process (the open video segment and WAV would be cut).
- Learners: long extractions call `ctx.checkpoint()` (the digest yields to a trial); a learner
  whose upstream evidence was re-extracted is re-extracted too (`requires` / soft `uses`); bump
  `version` whenever `extract` output changes.
- Sound is stored and learned ONLY from process loopback (`audio.game_only`); never relax that.
- Qt: a worker thread must never hold a reference to a QObject (the bridge). If it holds the last one,
  the object and its QTimers are destroyed on the worker thread when the job ends -> access violation
  in the next event-loop pass (seen as a native crash in the test suite). Background work lives in
  plain objects (`ui/views/routes.py` `RoutesJob`) whose results the bridge polls from its refresh timer.
- The dead-reckoned heading is lost in JUMPS (10-25 deg within a minute, about 150 deg once), measured
  between two visits to the same view (docs/MAP_DETECTION.md "Place recognition"): not a turn-rate scale
  error. Checking it against the picture needs TRACKED FAR points: the far scenery follows the camera
  with a gain of D / (D + r) (the camera orbits the character; the object at the pivot does not move at
  all), a top-band phase correlation cannot follow flicks at 15 fps, and running past a near object looks
  like turning.
- Structures with `fixed: false` (the layout diagrams' buildings and tiles), the tile grid and the
  callouts are ONE published arrangement: on the live pane only under the tiles switch and only as
  reference (dashed, dim, never filled, legend "reference, may differ" - lead's decision 2026-12-14,
  `MapCanvas`: `visible: !cv.live || modelData.fixed !== false || cv.tiles`). Never an input to the
  localizer, the match model or the strategy until a spot is verified.
- "area" / "none" from the display governor means the heaviest placement is a guess the pane refuses to
  show. NOTHING may put it back: no dot, no trail, no pin for a find (`match_model.pose_pin_quality`,
  `bridge.route_to_map` both return nothing) - review 8 found the generators drawn through it.
- Two machines: the desktop (1920x1080, FOV 95) made every recording so far; the laptop is 2560x1600
  (16:10, FOV 87). Anything that assumes 16:9 fractions (HUD regions, privacy masks, flow / gate masks)
  must go through `capture/regions.py` layouts; a privacy mask at an unknown layout is the UNION of all
  candidates. A session re-digested on the other PC keeps ITS OWN game settings (session meta), never
  this PC's ini.
- A settings key that gains a field splits the knowledge unless aggregation pools keys - ONE WAY: a key
  that records less feeds the fuller key, never the reverse (`mouse_yaw._pools_into`; both ways, an old
  key collected two known regimes and was handed out as the tightest entry). The reader takes the
  tightest usable entry.
- While a HUD layout is undecided, a region is the UNION of its candidates - and one candidate's text box
  can lie over another candidate's name column (4:3, 5:4). `TextSpotter` blacks out every possible place
  of `NAME_REGIONS` inside each crop; a new reader must go through it, never crop and OCR by itself.
- Windows refuses to REPLACE a file that anybody holds open, whatever the reader shares: read the game's
  files with `game_config.read_bytes_shared` (shares read / write / delete), hold the handle for the read
  only, and never keep one open.
- A learner merged for later is UNREGISTERED (`LEARNERS = []`) and a test pins that: auto-discovery makes
  every merged learner run in the owner's digest.
- A wrong LOCKED is the worst bug and it hides in new evidence paths: every new constraint (learned
  spots, closures, a turn rate with wide uncertainty) needs its own false-LOCKED row in a bench.
- The intro title fades in line by line, the REALM line first. Only a read the identifier would believe
  (>= `OCR_ACCEPT`) counts toward the "three reads, stop reading" rule of the pipeline: three weak
  matches of realm fragments once stopped the reader a second before the title was there (Gas Heaven,
  2026-11-11). A counter that ends a search must count believable results only.
- A carry loses the player's PLACE, not (mostly) the heading (2026-12-16, 101 carries read from the picture; docs/research/2026-12-16/carry.md): the
  game's camera follows ALL mouse counts, also those made while carried and hooked (>= 20 deg counted on the hook: 11 of 19 right within 10 deg with all
  counts, 0 without them), sigma about 14 deg with a heavy tail. So never switch `DROP_CLAMPED_*` on. A carry ends a median 10 m from its pickup (p90 22 m),
  not 3.68 m/s x time. Using the kept heading as a prior is built and OFF in both the solver and the placer: it added confident wrong answers.
  The intro fly-by is still not the player's camera.
  First pinned carries (2026-12-16, n = 4): the heading jumped 8, 40, 62 and 84 deg - so "kept" is not safe to build on; the prior stays OFF.
- Judge positioning and sound only on recordings made at a healthy capture rate: Toba Landing
  (`183932`) and the three trials of 2026-11-10 22:48-23:29 were recorded while the digest starved the
  app (3-9 fps, mouse counts arriving in bursts).
- The digest never runs inside the live app's interpreter: `LearnService(isolate=True)` starts
  `learning/worker.py` (the same exe with `--digest-worker`). As a thread it took the interpreter lock
  from capture, perception and audio: 3 fps capture through whole trials, 80-140 false sound cues per
  trial against 2 in a clean one, a 75 s aggregate lasting 40 min (2026-11-10). Anything that computes
  for more than a moment and is not real-time gets a process of its own. When a trial "felt wrong",
  look at the session's capture rate FIRST (`ServiceHealth capture.wgc` in events.jsonl;
  `scratchpad/lead/capture_rate.py` prints it per minute): 30 fps is healthy.
- The worker learns that its app is gone from its standard-input PIPE, read with `os.read(0, 1)` -
  never through `sys.stdin` (a daemon thread blocked in the buffered object crashes the interpreter at
  exit) and never by opening the parent process: no shipped file may call `OpenProcess`
  (`tests/test_input_privacy.py`), not even on ourselves.
- A digest that is stopped does not aggregate (`ledger["aggregate_pending"]` is paid by the next one);
  long `aggregate` / `evaluate` loops call `learner.breathe()`; `ctx.checkpoint()` first waits (the
  worker pauses for a trial) and only then asks whether to stop.
- A map belongs to ONE trial: `MapCleared` (published by `MapIdentifier` only) empties the model, the
  localizer and the session context when the trial the map came from was left 20 s ago or more, no map
  has come since, and a loading screen shows or a trial begins. Never keep the last map "until a better
  one comes": the pane showed The Game through a whole trial on Trickster's Delusion. And never clear
  on a single state change: two misread screens in a row (tally, then loading) must not cost a running
  trial its map - the title is not shown twice.
- A digest can be ENDED at any line (the app closes or crashes; the worker is a process), and STOPPED
  between any two learners. The ledger must never claim more than the disk holds. The order is always:
  to REMOVE or redo, the ledger first (off the record, section owed), then the disk; to ADD, the disk
  first, then the ledger. When a learner's evidence is replaced, every learner built on it
  (`requires` / `uses`, transitively) comes off the record in the same ledger write. Review 6 and 6b
  each found two ways to break this: a new branch in `digest_session` needs its own test that ends
  and stops the digest there, then requires a clean digest to leave every learner's evidence, a
  finished session and a rebuilt section (`tests/test_digest_worker.py`).
- Every document that BOTH processes read is replaced as a whole (`store.write_json`,
  `store.replace_file`): sections, evidence documents, the ledger, the manual labels, the gate model.
  Evidence sidecars are written directly - only the worker reads them. A ledger that cannot be read
  raises (it is never "empty"); whoever reads it on a thread that must live catches `OSError`.
- A title is the WHOLE line: `MapRegistry.match_title` (plain edit similarity). `match_text` also finds
  a name inside a longer line - the single word FATHER scored 97 for Father Campbell's Chapel, a chat
  line containing a map name scores the same. And OCR text is never stored: a `MapCandidate` and a
  `TitleRead` carry the map's own name as the registry spells it (the title corner is the chat on
  lobby and tally screens).
- Sound that RETURNS is not a cue. Process loopback is digital silence through the loading screen; the
  game's sound switches on at `in_match`, and against a silent background every band "rises" by the clip
  limit - generator, gate and sacrifice fired 1-2 s into six recorded trials out of six. A detector that
  measures against a background must refuse a background that holds silence or a dropout
  (`cues.background_ok`).
- A starved recording has lost most of its SOUND too (518 s in 1613 s on Toba), and `SessionData.audio()`
  glues what is left together: a "snippet" from it is a patchwork at the wrong times. Check coverage
  before learning from sound (`training.audio16k`), and keep starved stretches out of anything measured
  (`mouse_yaw.starved_intervals`).
- A label is only where to look. The HUD said "hooked" 20 times in one trial and all of it became hook-
  scream "examples". A learner must confirm an example by its own evidence, count what trained (not what
  was labelled), and the app must never say "listening" for a cue that is withheld.
- "The HUD is readable" may only be concluded from the region in question: `downed` / `carried` also come
  from the progress label and `dead` / `escaped` from the result screen (`match_model.STATUS_COLUMN_ONLY`).
  A flag that silences a fallback sensor on weaker evidence loses the fallback exactly where it is needed.
- "The trial just began" is true only after a loading screen. A guard armed on every entry into
  `in_match` (app started late, `--replay-from`, a re-entry after a misread end screen, a start by hand)
  silences the end-game cues in the middle of a trial. The model and the cue detector both arm theirs
  on loading -> in_match only.
- A result word counts only under its heading: the main menu's logo reads DEAD BY DAYLIGHT in the same
  corner as the tally's DEAD (`state_classifier.RESULT_HEADING`).
- Colours do not identify a portrait: a pale, white-haired survivor has no skin-coloured pixel. Each HUD
  slot is compared with its OWN portrait from the start of the trial (in memory, that trial only, learned
  only at a real trial start) - and a status icon over a warm scene passes the colour test as a face.
- A replay proves what the RECORDING does. The live 13-hook storm on one slot (2026-11-11_174648) does
  not reproduce on the stored video, at the live read rate either. Say "not reproduced", not "fixed", and
  check a lane's replay cadence against the pipeline's own gates (portraits are read every 0.5 s, not at
  `perception_fps`).
- The learned turn rate is not one number yet: three clean, self-consistent closures differ by up to
  11 %. Never let a selection rule (a median, a cap) pick one of them - it flips with the next trial
  (0.1043 -> 0.1133 on one digest, 2026-11-11). Combine continuously and hand the localizer the PREDICTIVE
  sigma; a wide sigma is still better than no value (the placeholder is 2.6x off).
- The camera is the player's only while healthy or injured: no turn-rate measurement while downed,
  carried or hooked, near such a change, or in the intro fly-by (`mouse_yaw.foreign_camera_intervals`).
- Scripts, benches and test runs next to the game cap their thread pools (OMP_NUM_THREADS /
  OPENBLAS_NUM_THREADS / MKL_NUM_THREADS = 2 before numpy is imported, `cv2.setNumThreads`): "below-normal
  priority" alone let one lane aggregate run on ten cores for half an hour. The shipped worker caps itself.
- Tests must not depend on the developer's drive: the recorder's 5 GB floor failed recorder tests at
  4.5 GB free (`conftest._roomy_drive`). The same goes for anything else a test reads from the machine.
- Disk: a lane worktree's `.venv` is hardlinked to the uv cache - `du` says 500 MB, the drive loses
  almost nothing. When space vanishes, list what was WRITTEN (robocopy /L /MAXAGE) before blaming the
  recordings: on 2026-11-11 it was another program's 54 GB of speech models.
- At 16:10 the game letterboxes the TRIAL picture to 16:9 (40 of 800 rows at 1280x800) and the menus not
  at all. A screen test built on "black bars = intro" called every trial frame the intro: no HUD reader
  ran for two trials. A band no higher than the game's own 16:9 band (+ 2.5 %) is not the intro.
- A decision that needs the HUD comes AFTER the map title. Whatever must be read before the layout is
  decided is read through each candidate's own box and the best read counts (`MapTitleReader.alt_regions`);
  the union box alone gave 0.69-0.71 for a title that reads 1.00.
- Models the evidence cannot tell apart are EQUIVALENT, and a decision among them narrows nothing that
  protects names: the OCR blackout keeps the name column of every equivalent model (review 9).
- A number carried from another setup is a guess with a formal sigma: the first one tested missed by 2.7
  sigma (turn rate, desktop -> laptop, +25 %). Widen by the measured miss (`turn_prior.OTHER_SETUP_REL`)
  and let the setup learn its own.
- A sensor path that "does nothing without spots" silently drops the player's own input on every real map
  (marks, twice: match model and localizer). Test new input on an outline-only map, not on the test arena.
- The player's word is half a reading: an F10 can be pressed from across the map. A mark never weighs
  more than what the HUD saw (`MARK_GATE_WEIGHT`), and the scripts say "stand at the switch".
- The media budget deletes the regression corpus: digested sessions go oldest first above
  `learn.keep_media_gb` (10 GB). Sessions benches depend on carry a `keep` file; a bench that names a
  session must check its video still exists.
- The installed exe takes Learn mode from the owner's settings (`learn.enabled`), the repo run from
  `--learn`: "I played and nothing was learned" starts with that switch.
- There is NO bot killer in a Custom Game (bots fill survivor slots only; the owner, 2026-12-14). Every
  script that said "Custom Game with bots" as survivor was unrunnable alone. Ask for public matches
  (docs/DATA_COLLECTION.md S9) unless the owner says a friend plays killer - and never write a game
  feature into a script that nobody has seen on screen.
- The owner's footage budget on the laptop is 50 GB (`learn.keep_media_gb`, their call, 2026-12-15; 30 GB before);
  beyond it video is deleted and only evidence stays. No `keep` files unless they ask.
- The trial span ends on a frame ALREADY read as the scoreboard (the pipeline needs two end readings), and
  the stored video masks the HUD's name column only. Anything that SHOWS stored frames goes through
  `playback.safe_video_windows` (not the end of the span, not an Esc menu, nothing after the own death /
  escape, nothing without a timeline) and blacks the name column out again (`name_mask_rects`). "Inside the
  trial span" is not "the trial picture" (review 10).
- A "trial" is not always the player's trial: SPECTATE on the scoreboard gives `post_match` -> `in_match`,
  and the pipeline starts a second trial there (other players' cameras). Showing frames needs a span that
  BEGAN ON SCREEN (intro, or right after loading) and evidence of where its picture ended; a privacy rule
  with no evidence on one side is closed on that side, never open (review 10b). Learners still get that span.
- A map with more than one floor is ONE outline to the localizer: an area at most, never a dot or LOCKED,
  no automatic alignment (`MULTI_FLOOR_AREA_ONLY`, pinned by `tests/test_map_floors.py`). Making a map
  `partial` switches the whole 2-D runtime on for it - check what that reaches before flipping a status.
- A learner that needs another learner's evidence of THE SAME session declares it (`uses`): `trial_tracks`
  ran before `mouse_yaw` and built the first routes of a new setup with the placeholder turn rate.
- The pruner must survive a video that is open (the Routes page plays it): a file in use is kept, the
  session is not marked, the ledger is written for what IS gone.
- A stored alignment carries the turn rate of the day it was made, and the Routes page draws the route with it:
  one made at the placeholder drew Thompson House 358 m wide on a 112 m map after the real rate was known
  (2026-12-15). Anything derived from a learned number and stored must be checked against today's number when
  read (`TrialData.batch_is_stale`). "Too large" on that page: look at the rate before the size.
- A privacy mask that is wider than it must be is a bug too: the all-HUD-scales box hid 27 % of the player's own
  picture. Mask for what the session's meta says was played, and for everything only when that is unknown
  (`playback.recorded_hud_scales`).
- A threshold is worth nothing on the seeds (or sessions) it was chosen on: the LOCKED veto read 0.00 % false on its 50 tuning
  seeds and 4.07 % on 100 fresh ones (2026-12-15; one wrong run of 26 locked). Choose on one set, score once on another, and count wrong RUNS, not samples.
- The hook itself is a hard cut about 1.3 s BEFORE the HUD says hooked; a pickup is not a cut. (An older note here said that counts made while hooked are
  not a heading: wrong for the route after the unhook, see the carry note.)
- A route is in PIECES that part at every carry / hook (`route_edit.RouteInput.pieces`). A rigid placement of a whole route cannot be right after a carry:
  judge a placement by the first piece only.
- A key held down proves nothing about whose picture is on screen (it can be held while spectating), and a death is not always
  preceded by "downed": on 2026-11-11_010429 the last own status before it was "injured". Playback after a menu needs "healthy".
- A learner version bump is a bill the owner pays: `trial_timeline` costs 5-10 min per session (hours in all), `trial_tracks` +
  `map_layout` 11 min for all of them. Measure it on a copy of the knowledge folder, and fix forward (new trials only) where that is enough.
- Before building something the owner will look at to see an EFFECT, check that the effect is visible: placing a route taught its map, and the
  Learning page showed the first map of the alphabet, unchanged (2026-12-15).
- A function that runs from a selection change sees the OLD selection's bindings: the placer clamped a saved route with the middle of the
  route shown before, and it opened 28 m beside its place, "changed" (2026-12-15). Hand it what it needs as arguments.
- What the player placed by hand refers to evidence that can be extracted again: match it on every read, tell them what no longer
  matches, and never let it raise (one unmatched pin emptied a whole map's learned spots, review 12).
- A list the app reloads by itself must not reset what the player is editing (`RoutesPage.sync`), and a digest that is "waiting" has
  been held by a trial, not ended: no file reading then (`bridge._refresh_after_digest`).
- A learner that reads something the player edits has an `input_stamp` (only it, only that session, becomes due). Taking it off the
  record must mark its section owed in the same ledger write: with the input gone the session is never pending again.
- A check that finds a third of the losses may say what it saw, never that all is well.
- Maps of one realm differ mostly in LIGHT and ground cover: a classifier "which map is this picture from" is right 30 of 42 times, and colour statistics
  alone 27 of 42. Anything that recognises a place needs a control that sees only colour, besides the same-realm one (docs/research/2026-12-17/landmarks.md).
- The picture's turn (`camera_motion`) is no second compass: its gain follows the distance of the scenery (0.38-0.94), it misses three flicks of four and
  running without the mouse reads as turning. Good for "the camera stood still" and ratios inside ONE trial; not for a rate, a heading or a distance
  (docs/research/2026-12-17/odometry.md). Across 11 carries pinned on both sides the heading jumped by a median of 84 deg: after a carry the heading is unknown.
- "The footage freezes" was no footage fault: where a privacy rule hides the picture, the page left the last frame standing. A hidden or missing stretch
  is SAID (`playback.hidden_spans`), never bridged. The Esc menu lists every player's name; it is hidden, and after it the picture comes back only on proof
  that the player's own trial still ran (`cannot_have_ended`, or `escaped_later`: generators left at the menu AND their own ESCAPED at the end).
- An escape does not end what can be on screen: after it comes SPECTATE. A rule that trusts "the trial ended in ESCAPED" must also know the player was still
  in it (review of M19, the BLOCK).
- What the player says by hand (rejections, like labels) is read strictly before it is written back: a locked file read as "empty" erased the rest.
- A rejected trial is sieved out in `store.evidence`; a reader that goes around it (`evidence_doc`) may only display. Its video still waits for the media learners.
- A text region measured on one resolution cuts the text off on another: the 16:10 result banner is smaller and higher, 0 of 13 laptop
  trials had an outcome and nothing complained. After a new resolution, check each reader for "never fired".
- Windows PowerShell 5.1 leaves `$PSScriptRoot` empty in parameter DEFAULTS: work the path out in the script body. `recorder.ps1 install`
  failed on the owner's PC for that and had only ever been run with `-Source`.
- A written time that is ROUNDED can lie in the future: a freshness test `0 <= age` then fails half the time (recorder hand-over, 2026-12-16).
  A test that fails once in a full run and "passes alone" is run until the reason is known: two of two such failures were real faults that day.
- A score for something drawn on a map needs a control that knows nothing: wall cells were "right 90 %" - and so were the same profiles turned to
  a random bearing. Compare with rotated / shuffled data before believing any hit rate.
- The HUD counter dropping says that A generator is done, not whose: a teammate's drop marked the player's unfinished one as completed. REPAIR
  shown at it again proves it is not done (`match_model._reopen`).
- A reader of recorded events skips records it does not know, one by one: the recorder and the app are updated separately.
- The generators, gates and tiles of a map are random per trial. Fixed and unique: the outline, the main building, the shack. A list of "generator
  spots" is at best slot-level, and a wrong list gives confident wrong placements (`m14/observability`, `m14/autofit`).
- Any automatic label for a picture is checked for the OWN CHARACTER: she stands in front of everything, and two of three labellers boxed or
  tracked her instead of the generator.
- `import numpy` reserves a buffer per core (757 MB of commit on 24 cores): every process that imports it caps OPENBLAS / OMP / MKL threads BEFORE the
  import (`__main__`, the worker). Look at commit (private bytes), not at the working set: the owner's learner died with a MemoryError at 8 GB "free".
- An animation with `Animation.Infinite` repaints its whole window at the screen's rate for ever, also when nobody looks.
- Straight from the scoreboard into a trial is SPECTATE: another player's camera, REPAIR labels and status. Only a lobby or a loading screen makes the next
  trial the player's own (`MatchModel.own_trial`); blinding the player's own trial would be the worse fault, so either of the two is enough.
- Long lane jobs on the owner's PC: 8 GB of commit free before a start, batches from disk, and a watch on the job: one training run held 13.5 GB.
- The mouse turn rate is not constant per machine: on the desktop it was about 0 % off on 2026-11-09/10, +9..10 % on two sessions of 2026-11-11, +5 % on
  11-12, with identical game settings (cause unknown; the laptop stays within about 4 %). An error that flips its sign with the direction of the turn is a
  scale, not an event. In `rate_rows.json`-like tables check whether a column is the picture's yaw or the error before reading it.
- `cmd; tail log` reports the tail's exit code: keep `rc=$?` of the test run and print it, or a failed suite reads as "exit 0".
- Score a method on trials that were not picked for being long: "the 8 longest" gave 20 closures, 17 others none.
- Keyframes place routes (M16). `Anchor.source` says whose word a point is: "player" (moved, locked or confirmed), "hold" and "draft" (they lie where the
  PROGRAM drew the route), "auto" (a guess). Only "player" is ever learned from or may score anything. The first version saved its own helper points as the
  player's word, at full weight, at stops nobody had touched (review of M16, the BLOCK).
- A majority of weak points beats two exact ones: 34 hidden points of a guess held a route 150 m off against perfect keyframes, with no warning. Evidence
  that the program made itself never votes against the player.
- A solver behind a page needs three tests before any accuracy: putting points where the route is drawn moves nothing, a small move moves little, an edit stays
  in its piece. 1738 green tests said nothing while pinning a route moved it by up to 28 m (71 m on the synthetic copy).
- Check a lane's solver with inputs its own simulator does not make (exact shape, wrong size, pieces turned by up to 180 deg): that found what its bench did not.
- A layout that changes while the mouse is down moves the target under it: a row of cards appearing above the map dropped a generator 15 m off. Sizes are
  held for the length of a press, and late results never move a route the player has touched.
- A fallback hides a broken call: "Help me place it" never asked one question in the real app, because the real function got a tuple for a callable, the
  exception was swallowed and the page said "good". Test through the real function, and let it fail loudly.
- Saving in two steps (draft, then label): the draft goes only after the label is written; closing during a trial must not lose it.
- The program's picture of the world must not outlive what the player sees: anything that REMEMBERS pixels (the live scan's floor) keeps no shape, no hue and no detail of a person.
  Test it with a standing, a lying and a circled figure and a red stain, not with a checkerboard only (M17, the BLOCK).
- Feeding a model a picture with 60 % blacked out breaks it: mask the own character and the HUD in the loss / output. Only the name column is always covered.
- A teacher model's metres are checked per MAP against two things it does not know (camera height 1.7 m, walked distance) before anything is trained on them.
- An object the QML engine owns (an image provider) must not hold the bridge, not even in a lambda: give it the plain object it reads.
- A forecast inherits the faults of the data its pace was measured on: the routes of the old rigid tool made it 2-4 times too pessimistic.
- Whose word a placement is must follow from the RESULT (the drawn line), not from a flag that each button sets: three reviews found four click paths that
  saved the program's own guess as the player's (`EditSession.is_guess`).
- What is kept for good needs a stricter rule than what is only shown, and it fails closed: the sacrifice is read as "injured", a status that ends a ban must be backed by
  something only the player can do (walking). Check such a rule on EVERY recording, at the edges of what it keeps (M18, the BLOCK).
- A UI test that writes a session and its evidence by hand must HOLD the digest (`live` fixture: `app.digest.busy = lambda: True`): the learning service is alive
  in every `App("live")`, a real worker digests the drawn session and writes an empty route over the test's. Whether it came in time was a race that a faster
  service lost (1-5 of 20 route-editor tests, a different set each run, after m20/core). A test that passes or fails with the machine's speed has a second writer.
- The game's ini FOV is not the picture's: the laptop draws clearly more than its ini value of 87 (1 of 50 trials reads below 90 deg; the desktop about 95 at 95).
  HOW much is known to about +-4 deg only: "96.1 +- 0.6" was a formal sigma - the value moves from 93.4 to 98.5 deg with one gate of the method, because a scene at one
  middle distance moves like a turn at another focal length (a wall 10 m away reads 102.6 deg at a true 96 and passes the rotation check). Learner `picture_fov` is
  UNREGISTERED; nothing is wired to a measured value. An essential-matrix angle cannot calibrate it either (it scales with the FOV you assume).
- A sigma from the spread of one method's outputs says nothing about a choice inside the method: vary every free threshold before quoting an uncertainty (the field of
  view above; the turn rate before it).
- A detector that is right about WHAT it sees says little about WHERE: generator boxes were 9 of 10 right and their rays hit the player's pins no more often than
  another trial's rays on the same route. A sighting's worth on the map is measured against that control (and a turned heading) before anything draws it.
- A point made from bearings needs a shuffle control per trial: bearings shuffled in time also met in a "point" in 13-20 of 20 runs (exit-gate auras).
- Test files live in `tests/` and nowhere else: a debugging test run from a scratch folder has no conftest, and `App("live")` then ran on the owner's REAL folder (a drawn "Test Arena"
  session in their recordings, evidence and ledger, 2026-12-17). `config.paths.user_dir()` now raises under pytest without `DBM_USER_DIR`; `monkeypatch.undo()` in the middle of a test also
  ends that isolation - a test's own patches go into `monkeypatch.context()`.
- "Is the game running?" is a GATE at the start of a command (`... then exit 9`), never a line printed beside it: a check that only printed let a GPU model load run into a starting match.
- A function that deletes by a caller's string validates the string FIRST and checks every path right before the delete: `forget ..` removed the whole user folder (review of m21/core).
  An id is a plain name; `root / name` with `..`, `.` or `""` is the root or its parent.
- One lock for everything that writes the knowledge (`learning/lock.py`): asking "does a digest run" once leaves a window, and housekeeping that writes back a ledger it read seconds ago
  puts a removed entry back. Hold the lock for the whole run; write only the keys you changed into a ledger read right before the write.
- Sound that is not provably the game's own never reaches a learned detector: a new consumer listens on `pipeline.game_taps`, never `taps` (pinned by a test).
- Anything that grows with the number of trials is bounded before it ships (the sound aggregate: newest 15 trial-hours per setup, one trial in memory) - measure peak PRIVATE bytes at 3x today's data.
- An aura drawn for the player is perceivable - and still not free to read: another PLAYER's aura needs the owner's dated yes and the conditions in `docs/research/2026-12-18/aura_review.md`.
  On the laptop's recordings a hooked teammate is drawn in the killer aura's colour: colour does not tell them apart.
- Measure the INSTALLED app while it idles on the owner's data, not a build on an empty folder: both builds idled at 3 % offscreen with no data and at 12-14 % with a copy of the knowledge (a list re-read and re-solved
  every 30 s). Anything periodic that reads the knowledge asks first whether it changed (`RoutesJob.stamp`), on a worker thread.
- "No screen was seen" has two causes and they need opposite answers: a broken detector (keep everything) and no game at all (keep next to nothing). Frames from the capture tell them apart (`learn_capture.no_picture`).
- "Media already pruned" is also what a session looks like that never had any: a rule that waits for evidence only the picture can give must know the difference (empty index files), or its case stays open for ever.
- A pytest run that ends with exit code 5 and NO summary line was ended by the app's own quit watch (`core/hang_watch.py`, `HARD_EXIT_CODE`), not by pytest: something enabled and armed it inside the test process. conftest
  switches it off after every test; a new in-process call of the entry point or of a real quit must not get around that. Never call such a run "passed" from its dots.
- A check script that is copied for a new build is run the way the last one was (arguments included): `ho9_*.py` / `rejfrozen_*.py` take the scratch folder, and without it they test nothing and say so only in a traceback.
- What runs on the bus when a map is set is timed on the LARGEST map: the walkable grid tested every cell against every edge of the outline - 1.6 s for the RPD west wing (190 x 143 m, 61 points), in which
  the app answered nothing (the replay logged "events wait 1.9 s"). A regular grid only needs the rows an edge crosses (`geometry.grid_in_polygon`, bit-identical, 0.02 s). A new map round re-runs that timing.
- Two lanes of one round can meet on one object: the UI lane used the RPD west wing as "the map without a layout" while the maps lane gave it one. A fixture that names a real thing for a property asserts
  the property first (`_stub_trial`), and a line that says "there is none" is tested where there is one too.
- Once (2026-12-19) a full run failed every GUI test from the first QML load on: "Cannot install element ... into protected module 'QtQuick'", after `plugin "qtquick2plugin" not found`. Not reproduced in four
  later full runs; cause unknown. If it returns it is ONE failure (Qt could not load its own plugin in that process), not a hundred: look at what else ran on the machine, and run again before reading the list.
- A pass rule written before a score is read strictly - so write its tolerance first: "precision not below the old reader's" compared 31/32 with 18/18 and failed on the one read a debounced state lags
  behind a change (the portrait reader, twice). Minimum n, and what counts at a change of state, belong in the rule BEFORE the fresh set is played; a set that was scored is used up.
- GitHub runs the suite on Linux too, and for five weeks nothing was pushed: four tests had grown Windows assumptions (a literal backslash; "< 70 frames in 2 s" when a 33 ms timer ticks 43 times in that
  loop on Windows and 63 on Linux; a bar width that hangs on the font's width for "100 %"; and a Windows-only guard, below). Count against the thing itself (frames per bridge tick, the layout's own sum),
  not against the clock or a pixel. The laptop's WSL (Ubuntu-24.04) has a throw-away copy for this: `~/dbm-linux`, `~/.local/bin/uv run pytest -q -m "not needs_game"` with the offscreen Qt variables; fetch
  `m20/lead-fix` there before a push (the owner's OK for WSL, 2026-12-20). From Git Bash a `/mnt/c/...` argument needs `MSYS_NO_PATHCONV=1`.
- A guard that exists on one platform only (`digest.being_written`: Windows refuses a second opener) hides an ordering fault everywhere else - and there the fault is the only guard. A new session was named
  as "being recorded" after its video had started; the worker took it empty in between. Protect first, then create (`LearnCapture.start`), and pin the order with a test that does not need the race.

