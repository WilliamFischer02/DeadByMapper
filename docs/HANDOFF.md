# HANDOFF - session log (newest first)

Each session, the lead agent appends an entry at the top. Keep it to 1 screen: state, what changed,
what's next, what we need from the user. Details go in DECISIONS.md, ROADMAP.md and the PRs.

```
## <YYYY-MM-DD> - <milestone> - <one-line summary>
**State:** tests <n> passing · ruff clean · bench (fix3/fix4/false-lock): <..>
**Changed:** <bullets, with paths>
**Verified on hardware:** <what the user ran, results> | none
**Next (in order):** <1-5 bullets, each with owner lane>
**Needs from the user:** <exact scripts (docs/DATA_COLLECTION.md) or decisions>
**Open questions / risks:** <bullets>
```

---

## 2026-12-20 - 4.6.1 (not built) - first push since 2026-11-11, the desktop's instructions, the suite green on Linux again
**State:** tests 2363 passed / 2 skipped on `f746d69` (Windows) and 2330 passed / 35 skipped in the laptop's WSL (Linux, the commands of `.github/workflows/ci.yml`) · ruff clean · installed on the laptop:
still **4.6.0, `a9aa146`**; 4.6.1 is not built.
**Changed:**
- **Push (the owner's request):** `main` and the tags `v1.0.0`..`v4.6.0` are on `origin` (593 commits; the repository is PUBLIC; scanned first: no binary, nothing from the owner's folder). `docs/DESKTOP_SYNC.md`
  is what the desktop's agent reads: gates, steps, what to check there, what not to touch, and a log the laptop's lead extends with every push. CLAUDE.md section 6 step 8 is the rule.
- **CI on GitHub** (hosted, free on a public repo): Windows green, Linux 4 failures, all reproduced in WSL (`~/dbm-linux`, the owner's OK for WSL of 2026-12-20). One was a fault of the app's order:
  `LearnCapture.start` named a new session as "being recorded" only after its video had started, and the worker took the empty folder in between - on Windows `digest.being_written` covered the gap. The name is
  now protected before the folder exists (`tests/test_learn_app.py` pins the order; it fails on the old code). Three were tests: a literal backslash, frames per second instead of per bridge tick, a bar width
  that follows the font.
**Verified on hardware:** the owner read "v4.6.0" on the rail. Nothing else new.
**Next (in order):** as in the entry below; the owner's choice of the next round is asked (proposal: same-place closures inside a trial for the route solver, the hook / gate-opened sounds drawn on the
pane, the Live page on one screen at 1024).
**Needs from the user:** the timed wall run (below); which round next.
**Open questions / risks:** seen in passing, not followed up: in the frame-budget test's own event loop the bridge's 33 ms timer fires 43 times in 2 s on Windows (63 on Linux) - whether the INSTALLED app
refreshes at 30 Hz or nearer 21 has not been measured.

## 2026-12-19 (morning) - 4.6.0 - four more maps with an outline, the side-screen UI pass, the portrait reader scored and kept off
**State:** tests 2362 passed / 2 skipped on `a9aa146` · ruff clean · localization bench unchanged (the maps lane: 96.0 % within 3 m, median 1.13 m, FALSE-LOCKED 0/29; all 86 walkable grids bit-identical after
the speed fix) · installed on the laptop: **4.6.0, `a9aa146`** (app and background recorder, 2026-12-19 07:19; tag `v4.6.0`; settings unchanged).
**Changed:**
- **m22/maps:** the three Raccoon City Police Station variants and The Underground Complex are `partial` with two floors (44 of 47; `tools/import_floors.py`: scale modes `hens_raster` / `canvas_of`,
  registrations `same_canvas_stairs` / `one_drawing`). Outlines from the wiki's per-floor drawings; the scale is one number per map from a community raster, UNVERIFIED (the west wing 190 x 143 m is larger than
  the full station; the Underground Complex is 29 % under the wiki's area). Area at most (`MULTI_FLOOR_AREA_ONLY`, `tests/test_map_floors.py` lists all six two-floor maps).
- **m22/ui:** version and build at the foot of the icon rail on every page; Learning / Maps / Routes fit 1024 x 697; the pane says "no map layout" on a map without one; `ui/qa_sizes.py --settings --pane-states`.
- **Lead, from the review of m22:** `geometry.grid_in_polygon` - the walkable grid of a large outline took 1.6 s on the bus (west wing), now 0.02 s, bit-identical; the "no map layout" line is tested on maps
  that HAVE an outline, and `tests/test_maps.py` pins that status `stub` and "no outline" agree (the QML reads the status).
- **m22/hud:** C2 (`hud_reader.DEAD_THEN_EMPTY = 2`, `PortraitTracker.finish` at the end of a trial; m21 only, v6 bit-identical), merged OFF. One score on six new laptop trials against eye truth: m21 0 false /
  0 missed teammate hooks of 22 (v6: 1 / 2), 2 of 8 own hooks missed (v6: 3), deaths 0 / 0 both; **rule 4 failed by one read** (own "hooked" precision 31/32 against 18/18, at the own sacrifice in `022714`).
  It stays OFF and the set is used up. The live v6 of that night: 0 / 0 teammate hooks, 3 of 8 own hooks missed - its replay understates it (82 of 91 live events matched).
**Verified on hardware:** nothing new by the owner. On their recordings: `022714` (RPD west wing) and `024729` (Underground Complex) replayed whole on `cd51ab3`: map identified at 1.00, an area for the whole
trial (66 and 78 of the in-trial reports; the rest `none` right after the title), 0 dot, 0 LOCKED, 0 errors, no queue wait. Packaged: smoke test exit 0, hand-over 3 of 3, a rejected trial rebuilt once.
**Fair-play review of m22: PASS WITH FIXES, both fixed** (F1 the cost of the new outlines, F2 the untested half of the "no map layout" line). No BLOCK. Notes kept: stairs are drawn as reference without the tiles
switch (decision recorded); a wrongly identified RPD variant now shows an area on the wrong building instead of "no layout".
**Unexplained:** one full run on the UI merge failed every GUI test from the first QML load on (Qt could not load `qtquick2plugin`); four later full runs were green. CLAUDE.md has the symptom.
**Next (in order):** (1) the owner's timed wall run for the scale of the new maps and of Midwich (which looks too small: 64 m against a 101 x 94 m raster and route pieces of 92 m) - maps lane; (2) rule 4's
tolerance written down, then a fresh set for m21 - vision lane; (3) a floor state in the localizer, the one thing that can turn "area" into a dot on six maps - localization lane; (4) the Live page on one screen
at 1024 and the pane's quiet text at 40 % opacity over bright scenes - UI lane; (5) Forgotten Ruins' floors (about half a day; Trickster's Delusion and Hartshorne Mall have no usable source).
**Needs from the user:** in a trial on the RPD west wing, the Underground Complex or Midwich: run straight along one long outside wall and press F9 at both ends (stand at the corner each time). Whether "v4.6.0"
is readable at the foot of the rail on the side screen. Whether the desktop (2.3.1 by the notes) should be brought to this version.
**Open questions / risks:** every new outline's size is a guess with a cap on what it may show; the laptop's turn rate is now 0.1334 deg/count +- 1.4 % from 76 trials.

## 2026-12-19 (night) - 4.5.3 - version numbers, a changelog, the first live look at the sound cues; three lanes running
**State:** tests 2329 passed / 2 skipped on `9d050a2` · ruff clean · installed on the laptop: **4.5.3, `9d050a2`** (app and background recorder, 2026-12-19 05:05; tag `v4.5.3`; settings unchanged).
**Changed:**
- **Versions (the owner's rule):** `x.y.z` = overhaul . feature round . fix; `CHANGELOG.md` back to 1.0.0 with an "Installed where" table (laptop 4.5.3; desktop 2.3.1 = `ec01b38` by the notes of 2026-11-11, not
  checked since); 24 earlier builds and rounds numbered afterwards and tagged locally (`v1.0.0` .. `v4.5.2`); `buildinfo.py` + `packaging/deadbymapper.spec` put the commit into every exe (`--version`, app log, recorder
  status, crash report) and into every session's meta (`app_build`); `tools/release.py check | tag | list`; `build.ps1` refuses a number that disagrees or was used for other code. CLAUDE.md section 6 step 7.
- **Tests:** a full run next to the owner's digest ended with exit code 5 and no summary: `test_single_instance` enables the quit watch in-process, `test_ui_quit` arms it, 120 s later it ends pytest. conftest now
  disarms and disables it after every test. `test_view_cost_is_small` took the mean of ten renders (22-25 ms alone, bound 30 ms): now the quickest.
**Verified on hardware (the owner's six matches of 2026-12-19 02:38-03:49 on 4.5.2, read from the recorded events; no video looked at yet):** capture median 29.9 fps in all six; 6 of 6 maps identified; 0 errors in the
app log. **Live sound cues, first time:** hook 17 cues, all 17 within 3 s of a teammate hook on the HUD (0 false), 17 of the 28 the HUD showed (61 %, the published rate); gates powered 2 of 2, 0 false; gate opened /
endgame 1 of 2 (the one heard was a closed hatch: collapse timer and gates powered in the same second). Turn rate after the digest: 0.13339 deg/count +- 1.4 % from 76 trials, tonight's one closure 0.1356 (+1.6 %).
**Positioning: no dot in any match.** Three matches were on `stub` maps (RPD west wing twice, Hawkins: `no_map` all trial); Nostromo, Lery's and Midwich stayed `searching` (max mass 0.01 / 0.12 / 0.18).
The exit-gate aura reader could not be scored: the player was downed before the last generator in both matches that reached it.
**Next (in order):** merge the three lanes started 04:35 when they report - `m22/hud` (C2 death rule, one score of v6 and m21 on these six matches, verdict on the switch), `m22/ui` (pass at 1024x697, version on
every page, the pane on a map without an outline), `m22/maps` (the seven stub maps, RPD and Hawkins first); fair-play review of what is merged; then the next numbered build.
**Needs from the user:** a look at the dashboard header for "v4.5.3"; whether the desktop should be brought to the current version (a built folder carried over and `packaging/install.ps1 -Source`).
**Open questions / risks:** the desktop row of the version table is from notes, not from the machine.

## 2026-12-18 (night) - M20 + M21 - sound cues go live on the laptop, smaller data, a quit that cannot hang; five research roads closed honestly
**State:** tests 2315 passed / 2 skipped on `4e64f9f` · ruff clean · bench unchanged (nothing in `localization/` moved) · installed on the laptop: **`4e64f9f`** (app and background recorder, 2026-12-18 03:59, the third
install of the night after `645ff0f` 01:37 and `171e0a5` 03:19; settings unchanged each time).
**Changed:**
- **After the first install, measured on the owner's running app** (`ui/views/routes.py`, `ui/bridge.py`, `learn_capture.py`, `learning/digest.py`): (1) the idle app used 12-14 % of a core with the game closed - every 30 s
  the bridge read and SOLVED every route again whatever had happened (py-spy on a copy of the data: `RoutesJob.run` 276 of 714 on-CPU samples; an empty folder idles at 3 %; the build before was the same). Now the periodic
  re-read asks `RoutesJob.stamp()` (names, sizes, change times of the knowledge folder, its labels, each evidence folder) and reads only on a change, else every 10 min; a click, an opened page, a finished digest read as
  before. Real app after: 3.9-4.8 %. (2) The app open with the game closed wrote 32 ticks a second (9.8 MB in 100 min) and its session stayed for good: no frame was ever stored, the timeline was skipped as "media already
  pruned", nobody could say "nothing was played". Now the event trail thins out when the capture sends no new frame for 15 s (no trial, nobody walking; the PICTURE rule is untouched), and a learn session whose two index
  files are there and empty is judged by its events alone. On the owner's folder the third start removed the two such sessions of the night (1 MB, 4 MB); nothing else. (3) m21/hud follow-up merged: ONE switch
  `hud_reader.PORTRAITS_M21_LIVE` (low-level defaults follow it), the shipped v6 reader pinned on 90 drawn scenes (`tests/test_hud_legacy_pin.py`), `PORTRAITS_M21_FROM` must be a full session timestamp.
- **Sound** (`audio/cue_folds.py` new, `learners/audio_cues.py` v4, `audio/cues.py`, `audio/learned.py`, `audio/pipeline.py`, `audio/heartbeat.py`): every cue is judged per SETUP (resolution, volume, headphones) on whole held-out
  trials. Laptop: **gates powered 32/32 (0.09 false per trial-hour), gate opened 23/31 (0), hook 61 % (2.9) are PUBLISHED**; generator (13 %) and sacrifice (30 %) withheld; the desktop publishes nothing (hook needs about one
  more trial-hour); an unknown setup gets nothing. Live `CueDetector` on 8 held-out sessions: gates 4/4, gate opened 3/4, 0 false; hook 21/49 with 9 false (would not pass alone - its margin is thin: 84.0 % against 80 %).
  What a published cue changes TODAY: gates powered sets the model's gates powered / generators 0 only while the HUD counter is unread; gate opened and hook add a `CueView` that no QML draws. Review fixes: cues and the
  presence model only from blocks that are the game's own sound (`pipeline.game_taps`; a replay only when its meta says process loopback); the aggregate judges the newest 15 trial-hours per setup, one trial in memory
  (709 -> 438 MB today); the published threshold is never below a fold's; only keys with a resolution publish. Bill: 6.7 min re-extraction for 79 sessions, aggregate 32-58 s.
- **Core** (`recording/`, `learning/digest.py`, `service.py`, `worker.py`, `lock.py` new, `labels.py`, `rejected.py`): events of digested sessions are gzip-compressed (189 -> 20.7 MB on 9 sessions; ONE WAY: builds before M20
  cannot read them), sequential read-through for dense frame reads, `PassView` (one ledger + listing read per pass). `forget_session` + `tools/learn.py forget <session> [--apply]` (plain id only, every delete checked,
  ledger first); ONE lock `run/digest.running` held by the worker, forget, the tool's digest / rebuild / prune / tidy and the service's housekeeping; a placement made while map_layout rebuilds is owed again
  (`placed_rev.json`).
- **Quit** (`ui/`, `core/hang_watch.py`): no window may refuse a close once `bridge.quitting`; a quit that hangs leaves every thread's stack in `logs/faulthandler*.log` and is ended after a bound.
- **Sights** ("Help it learn this map": main building / shack / neither / can't tell on kept pictures; `learning/sights.py`, `ui/views/sights.py`, `SightsCard.qml`): answers are stored, nothing learns from them yet.
- **Model contract** `deadbymapper.nets` (ONNX, licence + SHA-256 gate, never downloads; `tools/install_net.py`). Nothing is shipped: `onnxruntime` is not in the exe.
- **Tests never get the player's folder**: `config.paths.user_dir()` raises under pytest without `DBM_USER_DIR`; two tests that undid ALL patches mid-test (and with them the isolation) are fixed.
- **UNREGISTERED learners merged for later:** `object_sightings` (generator detector), `picture_fov`.
- **Research, all with stop rules written first** (`docs/research/2026-12-17/`, `2026-12-18/`): image matchers NO-GO (MegaLoc as a ranking at most), picture odometry NO-GO, landmarks NO-GO, generator detector right about
  WHAT (89-94 % of boxes) and useless for WHERE (rays hit pins 39 % against 41 % for another trial's), the picture's field of view known to about +-4 deg only ("96.1" withdrawn), gate-switch auras v2 unscored (no held-out
  power window with the player on their feet), a hooked teammate's aura as a compass NO-GO at step 0, decode-once NO-GO (9-18 %).
**Verified on hardware:** none of M20 in a real match. Packaged checks on the built exe (throw-away folders): smoke test exit 0, 277 MB; recorder hand-over 3 of 3; a rejected trial's sections rebuilt in 21 s, once; the packaged worker re-extracted a copied match's sound as v4 (`trial_000.npy`) and rebuilt the section; quit through `quit.request` exit 0 each time, no error in any log.
**Incident (2026-12-17 20:50):** a lane ran a debugging test file from its scratch folder -> no conftest -> `App("live")` on the owner's REAL folder: a drawn "Test Arena" session `2026-12-01_120000` in recordings, evidence, ledger
and five sections. Removed 2026-12-18 01:36 with the owner's OK and the app closed (`scratchpad/lead/remove_test_session.py`: backup, ledger first, then disk; the five sections were owed and rebuilt by the app's next start). Rules since: test files only inside `tests/`; the game check is a GATE at the start of a command, never a line printed next to it.
**Next (in order):**
1. Owner's eyes on M20: Sights card, the Learning card's sound line ("in use on <setup>"), a quit with an unsaved route. (ui / lead)
2. `m21/hud` is merged OFF (after the install: the exe `645ff0f` does not contain it): a portrait reader that tells carried from hooked and sees the own hook. Held-out half (39 trials, eye truth, one rater),
   hook RUNS on the laptop: teammates 15 false / 15 missed -> 0 / 1, own 10 missed of 67 -> 0 (cause: the portrait's pie edge joins the carried figure; the own red ring passes the skin test). OFF because one rule
   written first fails under its strict reading (a teammate's "carried" per read 17/17 -> 16/17) and 2 of 36 teammate deaths are missed (v6: 0). Next: fix the death rule on the development half, then score ONCE on
   matches recorded after 2026-12-18 (the held-out half is used up) and switch on `hud_reader.PORTRAITS_M21_LIVE` + `trial_timeline.PORTRAITS_M21_FROM` (a FULL session timestamp later than the newest digested session; no version bump: old digests are bit-identical; a full re-read
   would cost about 2.8 h). The fair-play reviewer has not read this diff: before it is switched on. Latent in `match_model`: the HUD cue de-duplication key has no slot (two teammates hooked within 4 s count once). (vision / lead)
3. Score gate-aura reader v2 ONCE when a power window with the player healthy / injured exists (`docs/research/2026-12-17/scripted/b5_v2_score.py`; session copies in `scratchpad/m20/scripted/recs`). (vision)
4. A field of view that does not depend on scene distance: a mouse-counted turn that CLOSES in an open place gives degrees; pixel shift of far points per count gives the focal length. Both homography and flow read WIDER
   for near scenery (gain D / (D + r)) - so the laptop's true value may be nearer its ini 87 than 96 (a GUESS; nobody measured). (vision / localization)
5. Reviewer's open notes: N9 (time `sights.pick()` in the app process), N10 (an end-to-end test of a digest replacing evidence under an open editor), N5 (a corrupt answers file read as `{}`); the one access violation
   (Qt thread, video showing + resize) seen once in a failing run, not reproduced in 24 probes. (lead / ui)
**Needs from the user:** (a) matches with Learn mode on where they are still standing when the last generator is done; (b) "when a teammate is hooked, do you see them through walls the whole time without a perk?
which aura perks do you run?"; (c) still open: a friend as killer in custom games? the recorder at Windows start? an in-game key for "I am at the main building / shack" (a new observed key needs their explicit OK).
**Open questions / risks:**
- The hook cue is published on a thin margin and nothing reads it: re-check before the first consumer.
- The reviewer's own probe of `forget` with links named like sessions was stopped by the permission check; covered by the lane's tests and by reading only.
- The fair-play reviewer's conditions for ANY feature that reads another player's aura (owner's dated yes; R1-R6 research, A1-A10 app) are in `docs/research/2026-12-18/compass.md` and the DECISIONS row of 2026-12-18.
- `pipeline.taps` is ungated and has no listener: a learned consumer must use `game_taps` (pinned by a test).

## 2026-12-17 (16:00) - M19 - reject a recording; the "frozen" recordings were the player's own privacy rule
**Asked:** "add the ability to reject a recording as some are errors or the footage freezes halfway through".
**Found:** no recording is frozen (61 trials: no hole over 1 s in the frame times, no minute with still-picture file size). The Routes page kept the last
frame standing where `safe_video_windows` hides the picture: after an Esc menu (it lists every player's name) it stayed hidden to the end unless
the player was healthy then. 2026-12-17_115841 lost 823 of 902 s, 2026-12-16_124845 373 of 577 s.
**Built:** `learning/rejected.py` + Reject / Use again on the Routes page; `playback.hidden_spans` (the page says why there is no picture);
`playback.escaped_later`: after a menu the picture also comes back when the trial ended with the player's own ESCAPED and they walked on.
**Review:** one BLOCK (own escape, its closing scene misread as a menu, then SPECTATE: another player's camera shown and its pictures kept; never seen in a
recording), fixed: generators must have been left when the menu came. Also fixed: a locked file no longer costs the other rejections, one reading
decides a section and its note, a rejected video is not deleted before the media learners saw it. The review was not repeated after the fixes.
**Measured:** both trials now show all but the menus (79-85, 96-103, 667-672 s / 205-213 s); 69 other trials unchanged. Searched for the menu's "BACK [ESC]"
(real menus 0.97-1.00): 17 559 showable frames of the two trials and all 22 325 kept small pictures, highest 0.60 = no menu in either.
**Installed:** `aac8740` (the tree of merge `399a0e4`) on the laptop, app and recorder, 17:50; full run 2006 passed / 2 skipped; smoke test 0, 276.9 MB;
hand-over 3 of 3; the packaged app rebuilt five sections without a rejected trial in 22 s on a copy (sound cues wait for the next match); settings unchanged.
**Seen at the install:** the OLD app (`11f7c8d`) froze when the owner closed it: a route was saved on the way out (label and map written 17:46:41-42), then
"stopped interacting with Windows and was closed" at 17:48:49 (event log, AppHangB1). Data intact (14 knowledge files readable, no temporary file left).
Cause NOT known, not reproduced: next, save-then-quit on the built exe with a throw-away folder.
**Models (branch `m18/matchers`, merged as a note; nothing wired):** LoMa-B NO, MegaLoc only as a ranking. No matcher tells a map from another map of its
realm (shared shack); the M17 curve "chance to see a known place" had no same-realm controls and overstates. Next there: a shared-asset filter from same-realm
false matches (stop under 6 of 31 held out), then recognising the fixed building itself. The lane left an empty file `tmp_patch.py` at the Git Bash root.
**Open:** the two trials keep the pictures of their first minutes only (old evidence is not made again for it). Died after a menu while hurt: hidden to the end,
said in words (2026-12-17_133534 55 s, 2026-11-11_174648 52 s).

## 2026-12-17 (14:00) - M18 - what stays when a video goes: small pictures and camera motion; three storage limits
**Asked:** 50 GB for video alone, 15 GB for extracted data, 5 GB for models / training; extract everything light that can be extracted; list and start
on modern matching / positioning tools; a flow chart of the workflows (made, a private page of the owner's).
**Built:** learners `trial_pictures` (4-12 MB a match) and `camera_motion` (0.1-0.4 MB); `learn.keep_extracted_gb` + `digest.thin_pictures`; video goes in the order
placed, unplaced, 10 newest last; sessions nobody digested yet come before old ones a new learner wants again. Plan of tools: `docs/research/2026-12-17/stack.md`.
**Review:** one BLOCK (a sacrifice misread as "injured" reopened the pictures), fixed in `lasting_windows`; checked on 72 recorded trials: 83 % of the playable
minutes are kept, the first / last pictures of 70 trials looked at, no result screen, menu or name in them.
**Installed:** `11f7c8d` on the laptop, app and recorder, 13:35; full run 1997 passed / 2 skipped. The review was not repeated after its fixes.
**After the update:** every old session with video is digested again by the two new learners (about 45-65 sessions, 0.5-1.5 min each, about an hour between trials). Until a
session is through, its video is not deleted.
**Next:** (1) the LoMa / MegaLoc bench (branch `m18/matchers`); (2) compress `events.jsonl` once the video is gone (14 -> about 1.2 MB a match; readers: replayer,
playback, digest, worker) - from about 480 matches on the pictures would otherwise pay for the events; (3) one sighting of a fixed building -> metres.
**Open:** nothing uses the 5 GB yet. A trial whose player never walks 7 of 10 s after an unhook keeps no pictures from there on (2026-11-10_224642: 175 of 666 s).

## 2026-12-17 (00:30) - M17 - live scan, first real errors in metres, "how many matches until ready", fixed buildings come back
**Asked:** depth and 3-D geometry from the recordings, better map rebuilding, "how many games am I away from an accurate-detection-capable map",
the live picture projected on the terrain. One hour, owner away.
**State:** `c733339` on `m17/integration`, full run at `0b6d435`: 1977 passed / 2 skipped / 1 failed (the pinned bridge surface: additions only, copy regenerated); full run at `097fe9a` (the built commit): exit code 0, no crash; build smoke test 0, 276.8 MB, recorder hand-over 3 of 3, live scan drawn by the built exe on a replay; installed 2026-12-17 09:55 (app and recorder). The laptop had restarted at 05:30, which ended the recorder: it has no autostart, by decision; started again by hand, ruff clean. Not pushed.
**Built:**
- *Live scan* (Live page; `perception/view_scan.py` = contract with five rules, `scan_ground.py`, `ui/scan/`): the current picture on a FLAT floor and an upright
  screen around the player, own character as a card, remembered ground as coarse grey tone. No depth model. 8 views/s, about 10 % of one core. Survivor, own
  trial that began on screen, trial screen only; memory only. In a trial it is the Live page; the switch is on the picture.
- *How close are you?* (`learning/forecast.py`, Learning page): 190-550 more matches until 1 in 4 lands on a map at "Finds areas", if every route and the 32 waiting ones are
  placed (250-600 without those 32), never without placing. "Locks on": not reachable with today's method. The pace is SIMULATED (0.22-0.43 right spots per route).
- *Truth ledger* (`localization/truth_ledger.py`, `tools/truth_ledger.py`). Wall question of the route editor no longer loses the answer.
- Research tools, nothing live reads them: `localization/scan_map.py`, `perception/scan_depth_model.py` (no weights), `perception/cross_trial_links.py`.
**Measured (two trials pinned by the owner: Mount Ormond 19, Dead Sands 25 points; placed with the route in view, so part of it may be our own suggestion):**
- Hidden point: median 5.3 / 4.8 m, p90 11.6 / 20.5; controls 17-46 m. With 2 / 3 / 5 points a piece 6.6-14.5 / 7-10 / 5.7-7.3 m: 2-3 times the simulator's promise.
- Dead reckoning length 1.00 / 1.08, turn scale within 2 %. Heading jumped 8 / 40 / 62 / 84 deg across four pinned carries (against "kept, sigma 14").
- Automatic placement 23 / 27 / 15 m off. Guided questions 21 -> 9 -> 6 and 16 -> 11 -> 10 m after 1 / 2 / 3 answers.
- Tonight's 14 trials: 30 fps, every map recognised once, at most 4 generators and 2 gates per segment, no traceback.
- Offline map scan (Depth Anything V2 S + pinned poses): does not beat turned / mirrored controls. First cause the depth scale (chance inside 25 s windows on one map),
  second the pose (tolerates about 1 m / 2 deg).
- Depth training stopped: the teacher (MapAnything) is right on Mount Ormond (height 1.73 m, motion 1.11x) and 1.6-2x too large on Dead Sands. Black masks over 60 % of
  the picture break it: mask in the loss, not in the input.
- Fixed buildings come back between trials: chance to see a known place within 3 min 0.22 / 0.39 / 0.60 / 0.80 after 1 / 2 / 3 / 4 trials (last two: few combinations), 1 of 35
  wrong-map controls. Best: Freddy Fazbear's main building, Treatment Theatre's waiting room. Shacks repeat across a realm. 3 of 4 links right: too few for a lock.
**Open:** a native access violation once in a full run (`test_ui_smoke`), not reproduced in 6 single runs, 2 UI-suite loops and the full run of 0b6d435; the image provider held the bridge then, it does not now - cause NOT
proven. Live scan never seen on the owner's screen or in a real match; starts about 9 s into a trial; its floor is flat, not detected terrain.
**Next (in order):** single-view "passed a known fixed building" sightings with a wrong-map bench -> metres from placed trials -> a false-LOCKED row; turn-compensated stereo for
the depth scale; LoMa weights need the owner's OK.
**Needs from the user:** place the three Freddy Fazbear's trials (2026-11-09 22:56, 12-15 21:27, 12-16 10:32) or the three of Treatment Theatre, with
"Help me place it" first (it hides the route, so those points may score the program).

## 2026-12-16 (evening) - M16 - the route editor: keyframes bend a route, one generator per generator, the best guess first
**Asked:** finer, independent controls ("mesh warp"), keyframes, no artifacted routes, the distance of a carry, automatic placement from the
generators, gates on walls and at most two, one generator whichever side it is worked on, live and after. Plus research on what comes next.
**State:** `7f25cc2`, merged to local `main` (not pushed): 1898 passed / 2 skipped, ruff clean, built and installed on the laptop 2026-12-16 18:53 (app
and background recorder, exe sha256 1bef8f25...). The page is laid out for the owner's 1024 x 697 side screen (map 488 px, was 136).
**Changed:**
- Contract: `localization/route_edit.py` (Anchor with `source`, Gap, Question, Solved, Issue). Solver: `route_solve.py`. A route is in pieces that
  part at every carry / hook; two exact keyframes decide a piece.
- `route_objects.py` + `match_model._visit / _retether`: visits grouped into generators / gates, live and after. Reviewed on footage: 0 wrong of 13
  new merges, 1 missed; more than 7 generators 1 -> 0 trials, more than 2 gates 1 -> 0.
- `route_autoplace.py`: proposals and "which moment to ask next". `carry_motion.py`: how far a carry can go (median 10 m, p90 22 m).
- The page: `ui/route_editor.py`, `RoutePlacer.qml`, `RouteInspector.qml`, `RouteGuide.qml`; drafts on disk; undo / redo; "Help me place it".
- Learning takes only the player's own points; an accepted guess counts half and never makes a spot alone.
**Measured (simulation unless said):** pinning a route where it is drawn moves it 0.00 m (worst 0.17 m; round 1: 28.5 m, 59 m on a real copy); wrong guess
against two exact keyframes 150 m -> 0 m; whole-route median with 1 / 2 / 3 / 5 random keyframes 16 / 5-6 / 4 / 2.4 m. Automatic placement: all pieces right in
8 % without a keyframe, 36 % with three; 0 of 44 real trials are more than "a guess". It is a start for the player, not an answer.
**Not good / open:**
- Two keyframes on a WHOLE route are 0.7-1.3 m worse than in solver round 2 in three of four simulated worlds: accepted, the alternative is a guess that
  argues with the player.
- Dragging a whole route or a piece is 15-25 ms per step on long routes (goal 16).
- Two saves of one route of which ONE fails can restore the wrong "unsaved" state until the list is read again (nothing is lost; `_take_saves` pairs by
  order, not by number). "Take off the map" is not ordered against a save still on its way.
- The share above 0.8 was right in 51 % of cases: never use a stronger word than "a guess" before it is judged over the whole piece.
- The kept heading across a carry is built and OFF in solver and placer. Carry round 2 (`m16/carry` 171ead7, a learned carry vector) is NOT merged: no
  quality gate works, one trial of six gets worse.
- `route_bend.py` lives on only for `leg_review` / `leg_footage` (removing it is a learner version bump).
**Next (in order):** the owner places 2-3 routes with keyframes -> compare with the simulation; a truth ledger from keyframes placed with the route hidden;
exit-gate icons from the footage AFTER the trial under the review's conditions (DECISIONS); a learned matcher (its weights need the owner's OK).
**Needs from the user:** two or three keyframes per piece on a route that used to go wrong.

## 2026-12-16 (night) - M14 - recorder without the app, finds without keys, 3-D map, and what can pin the player at all
**Asked:** a pinpoint all match, 3-D, training bars, small windows, projection of the view onto the map, automatic checkpoints and route
fitting, an independent recorder, many research agents, then an optimisation round. Owner opens / closes the app on request.
**State:** `780f5bf`: 1409 passed / 2 skipped, built (exe sha256 4e5c2f4c...), smoke test exit 0, NOT installed (the owner's app was open);
the next build replaces it. Safe copy of the build in the session scratchpad. Background recorder installed and running (built from `53f371a`),
it has not recorded a real match yet.
**Merged:**
- `m14/recorder`: `DeadByMapper.exe --recorder` (own install folder, `scripts/recorder.ps1 install|start|stop|status|update`), records while
  the app is closed, hands over when it starts. No autostart. Review 14: ten findings fixed. Found later by a flaky test: its status time
  is rounded and half the time lay in the future, so a launch did not wait for the hand-over (`03ec172`).
- `m14/checkpoints` + `CheckpointObserved`: a generator / powered gate the player stands at is a find without a key. Laptop 112 of 112 visits
  (live app 94), desktop 84 of 85 (82 before two fixes made on that data), no false one; all 34 F9 marks. Review 15: seven findings fixed.
- `m14/ui`: readiness per map, quality line, small windows, zoom on lock, the 3-D map (tilted on the pane, turnable on the Maps page).
- `m14/gens`: published layouts as data, read by nothing live.
**Measured, and it changes the plan:**
- Outline alone: 0 bits in four minutes at any heading quality. Tiles, generators and gates are random per trial; fixed and unique are the
  outline, the main building and the shack. Best realistic case (simulation, ideal observer): right by 90 s in a third of the trials, in
  half by 2-2.5 min. (`m14/observability`, docs/research/2026-12-16/observability.md)
- Automatic fit to expected generator spots (`m14/autofit`, af5530f, NOT merged, off): with THIS trial's seven generators known 90 % right,
  with a list that misses a quarter of the spots it is confidently wrong now and then; agrees with the owner in 2 of 28 real read-outs.
- The owner's placements of one map agree at chance on 3 of 5 maps. Undecided: wrong placements or a pool of more than 28 places. Hand
  placements must not create spots that steer anything; the owner was told to stop placing routes for now.
- Live walls from the picture: motion stereo gives wall cells no better than chance (same score when the profile is rotated at random);
  learned depth live has a scale error of 26-37 %. Not shipped.
- Walking into walls does not bend routes (about 1 m per trial). Heading and speed each cause about half; walk speed may be 1.6, not 2.26.
- Reconstruction from video (MapAnything, Apache-2.0): right speed over 10-30 s, no usable shape over a whole trial.
- A generator detector (RT-DETRv2, trained on our own pseudo-labels) finds close generators (28 of 32, 1 false in 144 frames) and runs once a
  second on the Intel GPU; it has never seen a distant one.
**Second half of the night (after `780f5bf`), all on `m14/integration`:**
- "Around you" (`ui/around.py`, `AroundView.qml`, segments in `match_model`): dot, own trail and finds from the first second; the map is an
  inset until LOCKED. On two replayed trials the dot was there in 15 of 15 shots. Coming back to a generator: 2.5 m off after up to 42 m walked,
  3.7 m after 51-110 m, 10-57 m beyond 300 m (n = 3); the fade follows 3 m + 9 % of the metres walked. A carry or hook starts a new segment.
- Moving / standing gate from `perception/body_motion.py`, ON: 278 -> 51 flips on a replayed trial; route lost to the gate 6.0 -> 0.8 % (laptop),
  4.4 -> 0.6 % (desktop), held out; no LOCKED on 31 recorded trials before or after; simulator 1 wrong run of 15 locked (old), 0 of 18 (new).
  Open: it lets more still samples through (44.5 against 28.9 %); keys held against a wall were never measured.
- A spectated trial is not the player's (`own_trial`); a lobby or loading screen makes the next one theirs.
- `m14/integrity`: seven faults found by a read-only structure review, all confirmed with failing tests first.
- BLAS pool capped in `__main__` (757 -> 50 MB of commit per process). Perf lane's ranked list: scratchpad only, the rest of it is below.
- `tools/corner_fit.py --session`: F8 pressed in four outer corners in a row = a true pose track offline (turn rate, speed, outline scale).
- Nothing animates while nothing changes (idle dashboard 109 -> 0 fps offscreen); the owner's CPU with the game closed is to be read on their screen.
- Reviews 17 and 18: PASS WITH FIXES, all fixed (SPECTATE after an unread death wiped the own trial; a purge of foreign sound was deferred).
- Heavy learner sections are rebuilt once per queue; `audio_cues.aggregate` 431 -> 102 s under the profiler, section byte-identical.
- Code structure: learn capture out of `app.py` (1084 -> 736 lines, `learn_capture.py`), the bridge's pure view builders out of `ui/bridge.py`
  (2740 -> 1407, `ui/views/`), both pinned before the move (`test_learn_capture_pin`, `test_bridge_surface`), refresh not slower. Review 19: PASS
  WITH FIXES, fixed (tests for "no trail through an area" and "only the game's own sound"). A map cleared while a session's first events are
  written stopped that session: fixed. Golden file: regenerate (`DBM_WRITE_BRIDGE_GOLDEN=1`) only on a known-good bridge, e.g. after map data changes.
- Turn rate per session: the desktop was +9..10 % on 2026-11-11 and within 3 % before; the laptop within about 4 %; cause unknown (asked the owner).
**INSTALLED on the laptop 2026-12-16 09:33, app and background recorder: `eab0cad`**: 1565 passed / 2 skipped on `e4b279d` (after it only two tests, one comment and notes; those tests pass), smoke test
exit 0, hand-over to the recorder 3 of 3 in a throw-away folder, exe sha256 `3e26161b...`, 276.9 MB, copy in scratchpad `lead/rel_eab0cad`.
Fallback: `e46ec57` (1559 / 2, sha256 `b5820485...`, `lead/rel_e46ec57`). The version before is kept in `lead/rel_installed_30bb409`. Not yet seen on the owner's screen or in a real match.
**Negative results of the night (do not repeat):** live loop closures (`m14/landmarks`) stay OFF: the first 8 trials were the longest ones; on 17 others 0
confirmed in the offline harness, 1 link in 45 breaks, about 10 points of a core, 8.2 -> 7.6 m on one trial. Speeds and turn rate fitted to the closures: no held-out gain
on the laptop (6.6 -> 7.2 m), so the motion model stays; today's turn rate and walk speed agree with the closures.
**Running:** nothing.
**Next:** what the owner sees in the first matches (Learn mode is OFF in their settings); capture at 15 fps after a live check; turn rate
re-estimated within a trial (needs the place matcher and a false-LOCKED row).
**Needs from the user:** look at the 3-D map and the side screen; later perhaps F8 at outer corners (instructions follow).

---

## 2026-12-15 (evening) - Round 8 (m13) started - move single generators of a route
**Asked:** move each generator of a recorded route to where it was, the path before and after it follows, and the app learns from the
footage why it was wrong. The owner waits for "restart the app".
- Done (`m13/move-generators`): `localization/route_bend.py` (pins, legs), pins in the alignment label, `_placed_points` (weights), drag /
  select / confirm / put back on the Routes page. Rendered on two real trials read-only: 7-14 ms per drag step offscreen.
- `m13/leg-review` merged: `leg_review` (why a stretch was off: recording only, at once) and `leg_footage` (its picture, at most 150 s of
  work per session, evidence only). Both due again only for a session whose moved generators changed (`input_stamp`); two or more moved
  or confirmed generators are needed. The Routes page shows the sentence of the selected generator's stretch.
- Review 12: ten findings, all fixed (`b3fa458`). The worst: a moved generator that matched no stop any more made the trial unsaveable and
  dropped the map's learned spots. Also found here: a saved route could open up to 28 m beside its place (`de5c6c9`).
- Bench with moved generators (`tools/bench_learning.py --pins --wrong-pins 1`, 25 fresh trials): no false LOCKED - but no LOCKED at all
  with learned spots, so it says little. Confirmation rule old / new: the same rows.
- Review 12b (the footage check): the name mask failed OPEN when its regions could not be read - now nothing is looked at; a trial
  played meanwhile ate the budget; a stretch seen completely was called "only part" (found by the new tests with drawn video).
  All fixed (`f759208`); left as they are: keyframes stay in memory through a pause (50-200 MB at the budget's limit), the per-stretch
  solve has no checkpoint, "Looking at the footage..." can stay while other sessions are pending after a failure.
- End to end on two real trials (copy of the knowledge, made-up corrections of 35 degrees): 40 s and 106 s of work, all windows seen. It
  named a parting of 18 and 22 degrees in the first stretch of each - real losses or false, nobody can say yet.
- **The owner's map loses its one confirmed spot** (Thompson House, 54.3 / 47.5): its second trial knew the stop to worse than the cluster
  radius (weight 0.09). Confirmed again as soon as that generator is moved or confirmed by hand in one more trial.
- Not verified: any generator the owner moved themselves; the page on a real screen.

## 2026-12-15 (afternoon) - Round 7 (m12) started - the owner's movement and places list
**Installed exe on the laptop = `735933a`** (built 2026-12-15 17:40 with the app closed, `packaging\build.ps1 -SkipTests` after 1201 passed,
2 skipped on the same code; smoke test exit 0; the installed exe rendered dashboard and pane in demo; settings.json unchanged).
Main is local, NOT pushed. Not seen on a real screen or in a live game: status sign, key strip, place markers, live acts, outcome.
Live acts (`2a4418e`): drops 16 of 16, vaults 23 of 33, no false ones on nine sessions - which also chose two late fixes; other 17: drops 23 of
27, vaults 38 of 42. No unused recordings are left: the next trials are the fresh check.
The owner plays again only when this round is in the exe (said 2026-12-15); the installed app stays open so its worker can digest.
From the owner, to account for: camera CUTS at pickup / hook / unhook (unsure which); moving while carried without keys;
crawl / run / crouch speeds (already in `motion_model`); stagger after a fall; an escape walks THROUGH the outer wall;
mark pallets the player dropped or slid over; mark stairwells; mark the basement (main or shack, per trial). Later: a 3D
map (own or open-licence low-poly models, never game assets; roofs and upper floors cut away by the player's floor) -
needs a floor state first.
- Done: the Routes page accepts a route that ends through the outer wall (`playback.exit_from`, `placement_check(leave_from=)`:
  after the gates had power, not when the player died, at most `EXIT_TAIL_M` = 25 m, an assumption).
- `m11/placement` merged (`abc760e`, 984 passed, 2 skipped): LOCKED needs a confirmed placement. **Its 0.00 % false-LOCKED under
  `--realism` did not survive fresh seeds** (5000-5099: 4.07 % with the rule, 4.66 % without; authored 5000-5049: 0.00 %):
  the threshold was chosen on the seeds it was scored on. Choose on one set of seeds, score ONCE on another. Per run it is
  ONE wrong run of 26 locked (33.5 m off, heading 156 deg off, a rotated twin; 95 % interval about 0.1-20 %): too few to say whether
  the rule helps at all. The other 25 stay within 4 m.
- `m12/camera` merged (`docs/research/2026-12-15/1_camera_and_falls.md`, 4.94 trial-hours): the HOOK is a hard cut (15 of 15
  held out, 1.34 s before the HUD says hooked), the pickup is not (holds ~2 s, then swings behind the killer), the unhook
  jumps (9 of 10). The hooked camera is CLAMPED: mouse counts while hooked are not a heading. Heading after a carry:
  unknown. No fall could be verified: no stagger model. The cut detector (7 of 14 hooks found, 25 other hits per
  trial-hour) is built and NOT wired: the HUD status already says who drives the camera.
- `m12/map3d` merged: 3-D map SCAFFOLD (`ui/map3d/`, `Map3DView.qml`, `ENABLED = False`, nothing reaches it;
  `docs/research/2026-12-15/3_map3d.md`). Drawn by our own projection in the 2-D scene graph; all models are our own code.
  Qt Quick 3D is GPLv3 / commercial only and does not render in the software backend: not used. Floors switch at 0.42 /
  0.58 of the stairs. Needs: a floor state in the localizer, storeys per building and stair directions in the map data,
  found pallets / stairs, and a redraw cheap enough for a turning map (a rebuild costs 25-70 ms today).
- Places merged: `PlaceObserved` -> `MatchModel._on_place` -> markers for dropped pallets, vaults and the basement on the pane and
  the Routes page. Live reader: `m12/places-vision` (score feed + prompt around the vault / pallet key; only in a trial
  that began on screen, never after the own death). Stairs are NOT detected (descents 2 of 2, ascents 0 of 6).
- Exit tail merged (live, offline, Routes page: one rule, `localization/exit_tail.py`): the route may leave through the outer
  wall once the generator counter says the gates have power. An F10 is not power.
- Trial outcome on the laptop (`m12/outcome`): the 16:10 result banner is smaller and higher, its heading was cut off (0 of 13
  trials had an outcome). New trials only: `trial_timeline` stays at version 6 on purpose.
- Key strip under the minimap (`bridge.paneKeys`, from the live keymap): stairs F6, minimap F7, note F8, generator F9, gate F10.
- **Status sign on every dashboard page** (`activity_view`, `ActivityPill.qml`): only Idle says "safe to close".
- **What a placed route taught its map** (`MapProgress`): Maps page, Routes page, Learning page. Before, the Learning page
  showed the first map of the alphabet and never moved. A spot seen in ONE trial does not steer the live map (needs two).
- Re-learning after the install, measured on a copy of the laptop's knowledge: 27 sessions, 638 s (`trial_tracks` v5 +
  `map_layout`); all 24 routes keep their exact shape, the 4 placements stay.
- Review 11 (`34c2e83..ffe9d32`): PASS WITH FIXES, no fair-play violation. Fixed on main: playback reopens after a menu only if the
  trial could not have been over (`cannot_have_ended`). The rest is on the lane branches (sound never opens the
  wall; a misread counter of 0 is taken back; camera_owner tests; `score_feed` against the own name plate).
- **The owner's plan for the first session with this build:** fix all existing routes, look at what that changes in the learning,
  play a few learning games, come back with more tweaks.
- **Dot rule ON** (`DOT_NEEDS_CONFIRMED`, seeds 8000-8199 scored once, `--realism`): runs with a dot more than 20 m off 71 of 173 ->
  4 of 54. LOCKED is unchanged: 3 of 51 locked runs more than 5 m off (95 % 1-16 %). On real maps expect areas, not dots.
- Outcome on the laptop: 13 of 13 trials (0 of 13 before), 11 of them held out; no false result in five whole sessions, none of
  which contains spectating.
- **Next, first item:** offline routes have no heading breaks in production (nobody passes `foreign` to `track.integrate`): after the first
  carry / hook the rest of a route is rotated. Told to the owner: place by the part before the first hook.
- Next round: a higher mass for LOCKED on FRESH seeds (seen afterwards on 7000-7199: mass >= 0.9 = 28 locked, 0 wrong); learned
  spots drawn on the Maps page (also the ones seen once); turn-rate control on the Routes page; floor state, then the 3-D map;
  stairs from F6 labels; a fall measurement (needs the owner: drop off a high ledge 2-3 times, hold W for 3 s after).

## 2026-12-15 - m11 fix round - the owner's first look at the Routes page: black box, no size control, a route three times too large
Merged to main (`e21f16d`, 966 passed, 2 skipped). NOT in the installed exe (`a6e948b`).
- **The route three times too large was a stale turn rate, not a size.** Thompson House of 2026-12-14 (`164517#1`)
  still had the batch alignment made at the 0.045 placeholder; the page shapes the route with the alignment's rate:
  358 x 271 m on a 112 x 112 m map, 3 of 9 generator stops inside. At the learned 0.1324: 9 of 9 inside at the
  start position. `TrialData.batch_is_stale` (more than 3 sigma of today's rate, at least 15 %) drops such an
  alignment in `map_trials`, for drawing AND learning. The digest replaces it when it reaches the session.
- **Size control** on the Routes page: -10 / -2 / +2 / +10 %, the value beside them, keys + / -, Ctrl + wheel;
  40 - 200 %, about the same pivot as a turn, undoable. Saved in the alignment label (`scale`), used by
  `Alignment.apply`. A placement is saved with the turn rate it was DRAWN with (`TrialRoute.dpc`); before, placing a
  placed route again saved the batch's rate. The summary line says when the route is larger than the map.
- **The black box**: the playback mask covered every HUD scale 0.5 - 1.5 (27 % of the picture at 16:10). It is now
  placed for the HUD scale in the session's meta, widened to the next session's (a change during the trial), and
  the whole range only when that is unknown: 7 % on all 29 recorded sessions (box of both name regions, padded).
- The page stays side by side down to the smallest window (stacked, the map was a 78 px strip).
- **Review 10c** (range `3a92e34..a6e948b` and this branch): PASS WITH FIXES, no fair-play violation. Fixed: after a
  `menu` the video comes back only when the player's own forward key shows they walked on (`walked_on`; a scoreboard
  misread as the menu + SPECTATE reads the same; never reopening would have cost the Midwich trial 14 minutes); an HUD scale change recorded in the session = the whole-range mask, and the recorder masks the new place
  too (`MediaRecorder.add_mask`); staleness compares `dpc_base`, not the corrected rate; a placement is saved with
  the rate of the drawn line; a prune that was ended half way is undone or finished (`_finish_prune`); a broken
  frame no longer holds playback for a second; batches around the placeholder teach no turn rate.
  Open from 10c: a stale batch is dropped but not re-made without a version bump; a MANUAL placement with a
  disproved rate is not flagged; whether DBD writes the HUD scale to its ini at once (not checked); sessions recorded
  before `GameSettingsObserved` existed cannot show a change that was taken back.
- Open: turn-rate control on the page ("stretch turns"): size cannot repair a route whose TURNS are off. Toba Landing's
  saved placement (2026-11-10) is of a route larger than its map: place it again or remove it.

## 2026-12-14 (night) - Round 6 (m11) - watch a trial back while placing its route, minimap size, dashboard stays open, two-floor maps as data; review 10
**State:** main = this commit (local, NOT pushed). Tests: see the commit message of the review-10 fixes.
**Installed exe on the laptop = `a6e948b`** (built 2026-12-14 22:21 with the app closed:
`packaging\build.ps1 -SkipTests`, smoke test exit 0, 275.9 MB; the owner's settings untouched). It has the
fixes for reviews 10 and 10b and the F6 key (960 passed, 2 skipped). The 10b fixes themselves are not
re-reviewed. (`3a92e34`, 21:52, was installed for half an hour in between.)

**The owner asked for** (while playing seven more public trials with the installed build): watch a trial back
while placing its route, with "you" on the map at the video's timecode; a well-developed placement UI; 30 GB
of footage, beyond that only data; an adjustable minimap size; the dashboard must NOT close during a trial;
maps without an outline (Midwich ...) should get two floors and a way to know the floor.

**Changed:**
- **Routes page** (`ui/playback.py`, `RoutesPage.qml`, `TrialPlayback.qml`, `PlayScrubber.qml`, `RoutePlacer.qml`):
  the stored learn video next to the map; the pane's own player marker at the route point of the video's time
  (bright up to the playhead, works before placement and while dragging); linked both ways; timeline with the
  owner's marks, stops, status spans, cues. Placement: drag, turn handle, keyboard, undo / redo, suggestions,
  one summary line. No "stretch turns" control: it cannot be SAVED honestly until `placement.place_trial` and
  `layout_learning.apply_placement` take a turn scale.
- **What playback may show** (review 10, `playback.safe_video_windows`): only the player's own trial picture.
  The trial span ENDS on a frame already read as the scoreboard (two end readings), so the picture is cut 3 s
  before the first reading of any non-trial screen, never shown through an Esc menu, never after the own
  `dead` / `escaped`, and not at all without a timeline. The name column is blacked out again on every frame
  shown (every candidate layout, largest HUD scale). One decoder thread, a generation counter against a stale
  decoder, checked seeks; loading a trial waits while a trial runs; nothing decodes for a minimised dashboard.
- **Minimap card**: SIZE S / M / L / XL / XXL (`ui.pane_size`, `ui/pane_window.py`: keeps its screen corner,
  stays on screen); TRIAL "Dashboard stays | Minimap only" (`ui.dashboard_in_trial`, default stays).
- **Learning page**: FOOTAGE KEPT 10 / 20 / 30 / 50 GB, worded as what it deletes. The owner's laptop is at 30.
  The pruner keeps a file that is in use and marks only what is gone.
- **`trial_tracks` v4**: a session's routes use its own measured turn rate (`uses = ("mouse_yaw",)`, closures
  first, plausibility checked), then the seed / carried prior - the owner's first laptop routes were built
  with the 0.04 placeholder (a third of the true 0.132), so their suggested placements were noise. The app's
  worker re-extracts every session's routes (and `map_layout`) once.
- **Floors as data** (`world/map_model.py` `Floor` outlines + `Connector`, `tools/import_floors.py`): Midwich
  Elementary School and The Game are `partial` with two floors in ONE frame, stairs / drops, all
  `verified: false`; the map-level outline is the footprint. Seven maps stay `stub` (three RPD variants,
  Underground Complex, Forgotten Ruins' dungeon, Trickster's Delusion, Hartshorne Mall): no honest scale or no
  registered second floor. `docs/research/2026-12-14/6_floors.md`.
- **Two-floor maps at runtime** (review 10): `localizer.MULTI_FLOOR_AREA_ONLY` - an area at most, never a dot,
  never LOCKED; `map_layout` aligns and learns nothing there by itself ("waiting_for": "floors"). Midwich's
  scale is in doubt (route spans 77 m on a 64 m footprint) and says so in its notes.
- `input/os_pointer.py`: the OS pointer speed in the session meta (evidence only; it does NOT explain the
  laptop's faster turn rate: desktop 10 / 20, laptop 8 / 20).

**Review 10: PASS WITH FIXES**, no fair-play violation. Must-fix 1-4 applied (scoreboard at the end of the
span, spectating, display-time name mask, two-floor guard + Midwich note) and next-round 5-12 as well (stale
decoder, pruner on a file in use, budget wording, loading during a trial, minimised window, decoder threads,
checked seeks, plausible closures). Open: 13 (the perceived gate within 3 s of an F10 never tops the mark up:
`localizer.py` returns at the landmark de-duplication before the top-up - errs safe), 14 (`import_floors`
names the upper-floor drawing only in `floors[].source`; `--preview` may write into the repo; The Game's
underlay is the lower floor while its gates are upstairs).

**Review 10b (of the fixes, after the build): PASS WITH FIXES**, no fair-play violation, the two-floor guard
and the decoder's generation logic hold. Two holes were left in `safe_video_windows` and are closed in the
commit `a6e948b` (installed): (1) pressing SPECTATE on the scoreboard starts a
second "trial" that begins with `in_match` right after `post_match` - other players' cameras, played back;
now a span must have BEGUN ON SCREEN (intro, or directly after a loading screen) and only an Esc `menu` may
reopen a window. (2) With no closing state (no OCR, the app closed mid-trial) the window stayed open to the
span's end; now a window with no evidence of its end is not shown. Also: the display mask is the bounding box
over HUD scales 0.5 - 1.5 (two scales did not cover the ones between), a broken frame is not retried five
times a second, the pruner moves a session's media aside before deleting (all or nothing), `map_layout` v3.
On the 16 digested trials: 15 keep their video (last frame shown 3 s before the span's end, more after a
late menu); only `2026-11-10_155752` (opened on a menu, no loading screen before it) loses it. The own `dead` / `escaped` never cut anything on real data (it is read from the result screen, at the
span's end). Open from 10b: the 3 s margin is not measured against real scoreboards (`perception_probe`: last
`in_match` reading vs first `tally`); a spectate "trial" still reaches `mouse_yaw` / `trial_tracks` (the
pipeline starts it); the match model's `_nearest_gen` / `_associate_gate` accept CONVERGING without asking
the display (moot until a two-floor map has spots); a playback load already running when a trial starts is
not cancelled; `RoutesPage.onScreen` has no test.

**F6 = "I am changing floor here"** (`UserMark` `floor_change`, the owner's OK: "find a different f key"):
a label, answered on the pane, on the Routes timeline; nothing else uses it yet. Installed with `a6e948b`.

**The owner's seven new trials** (`2026-12-14_194422` ... `_205553`, installed `a93c120`, 30 fps throughout):
map titles 6 of 7 at >= 0.93; generator counter read in all (two trials to 0, gates powered and opened read);
own status incl. downed / carried / hooked in all; 14 generator marks, no gate mark; display "area" on the four
outline maps, nothing on the three stubs; never a dot; **no outcome read in any** (MATCH RESULT at 16:10 is
still open). Not identified: **Raccoon City Police Station** - the three variants score 0.93 / 0.91 / 0.88 on
one title line, so none wins. Not analysed further (video untouched while the owner played).

**Not verified:** anything on a real display (Routes page, pane sizes, the dashboard staying open, the toast).
The spectate screen and the Esc menu have never been looked at - playback simply never shows them.

**Positioning lane (`m11/placement`, not merged):** heading breaks in the batch alignment, a LOCKED tenure
veto, strict automatic placement (built, OFF). Its first veto lost most correct locks (8 of 50 against 29 of
50); it is reworking it. Merge only with final bench numbers.

**Next (in order):**
1. The owner looks at the Routes page, the pane sizes and the dashboard staying open on the real display;
   re-review of the review-10 fixes.
2. Merge `m11/placement` when its numbers hold (false-LOCKED 0.00 %, locks back to ~25 of 50).
3. Turn scale in a saved placement ("stretch turns"), then the owner places the Thompson House route.
4. MATCH RESULT at 16:10; the RPD title (three names on one line).
5. Floors: a floor state in the localizer + a false-LOCKED row before `MULTI_FLOOR_AREA_ONLY` goes; a floor
   switch on the pane; the vertical-flow study on recorded stairs; the Midwich corridor timing (owner).
6. Review 9 leftovers (`_pin_all`, false-F9 row) and review 10 items 13, 14.

**Needs from the user:** close the app for the rebuild; whether F9 / F10 at a staircase may mean "floor
change" or a new key is wanted (a new key needs their explicit OK); whether the mark pill was seen.


## 2026-12-14 (evening) - Round 5 (m10) - the owner's first two laptop trials: marks visible and counted, the HUD read at 16:10, the laptop's turn rate learned; review 9; exe installed on the laptop
**State:** main = `a93c120` + this note (local commits, NOT pushed); 910 passed, 2 skipped, ruff clean.
**Installed exe on the laptop = `a93c120`** (`packaging\build.ps1 -SkipTests`, smoke test exit 0, 275.8 MB,
Desktop + Start Menu shortcuts). The owner's `settings.json` has `learn.enabled: false`: with the exe nothing
is recorded or learned until Learn mode is switched on in the dashboard (their two trials were run from the
repo with `--learn`).

**The owner's report:** "I played two games, as I couldn't get custom games to work. On the second game I
marked almost every generator with F9 although I saw no visual indication on the map ... and one gate with
F10. Eventually we need a locked-on positional dot."

**What the session showed** (`2026-12-14_164517`: Mother's Dwelling, then Thompson House; 2560x1600, 30 fps):
- **Marks were recorded and then ignored twice**: the match model only touched spots on maps that have
  spots, and `Localizer._on_mark` dropped every F9 / F10 on an outline-only map.
- **No HUD reader ran**: at 16:10 the game letterboxes the TRIAL picture to 16:9 (40 of 800 rows); the bands
  were taken for the intro on every trial frame. And the trial HUD follows the `box` model while the menus
  follow `width` - one arbiter for both never decided (313 : 223).
- **The carried turn rate was 25 % low**: 0.1056 +- 8.2 % carried from the desktop; the laptop measures
  0.132 (two picture closures; two returns to a marked generator: 0.131; outline fit of trial 1: k >= 1.25).
- Area all trial, no dot - correctly: the placement of trial 2 is not unique (four families, top 0.24).

**Changed:**
- Marks are finds (`world/match_model.py`, `ui/bridge.py`, `MinimapWindow.qml`, `MarkGlyph.qml`,
  `NotedTally.qml`): each press shows a pill over the map for 2 s ("Generator noted" ...) and a tally in the
  footer; under "area" a mark is counted and never drawn through the guess (review 8's rule holds).
- HUD layout per scope (`capture/regions.py` `group`, `perception/hud_layout.py`, `state_classifier.py`,
  `screen_features.py`): one arbiter for the trial HUD, one for the menus; the game's own 16:9 bands are
  not the intro. On the session: in_match frames 1132 -> 12563, generator counter 5-4-3-2 and
  5-4-3-2-1-0, interactions 4 -> 23, own-status changes 9 -> 26. 16:9 probe output byte-identical on
  three sessions. `trial_timeline` v6.
- Title read per candidate box while the trial layout is open (`perception/map_title.py` `alt_regions`,
  `state_classifier.alternatives`): the layout is decided from the HUD, AFTER the title; through the union
  box the Thompson title scored 0.69-0.71 in replay (no map), now 1.00 three times.
- Marks toward LOCKED (`localization/localizer.py`, `outline.py`, `batch_align.py`, `sim/`): an exit-gate
  mark / perceived gate = the player is at the outer wall (2.5 m band mixed with a uniform, one gate once);
  F9 feeds the turn-scale closures; `GEN_INSIDE_FIELD` built and OFF. Bench: false-LOCKED unchanged.
- Review 9 (PASS WITH FIXES, no fair-play finding), all "must fix" and four "next round" items applied:
  equivalent models keep all their name columns dark for OCR; legacy calibration records speak only on a
  group's own evidence; a gate MARK counts half (`MARK_GATE_WEIGHT`), a perceived gate tops it up; switches
  pinned; `bench_global --no-mark-evidence / --gen-inside`; `align_trial(k_values)` used.
- `input/turn_prior.py`: `OTHER_SETUP_REL = 0.20` on anything carried across a FOV difference.
- docs: DATA_COLLECTION S9 (a public match that teaches the map), LOCALIZATION "Round 5" and "First real
  test of a carried value", MAP_DETECTION (layout scopes), UI_DESIGN (the one toast).

**Done in the owner's data folder** (the app was closed; nothing else touched):
- An empty `keep` file in each of the 15 sessions that still have video. Reason: raw media stood at
  10.01 GB against the 10 GB budget - the next digest would have started deleting the November
  recordings, oldest first, and they are the regression corpus (16:9 baselines, audio bench). Delete the
  `keep` files to give the space back.
- `tools/learn.py digest 2026-12-14_164517` (308 s): laptop turn rate learned, 0.1324 deg/count +- 11 %,
  2 trials, not settled - the next laptop trial starts `learned`. The other 14 sessions with video are
  pending re-extraction under `trial_timeline` v6; the app's worker does it between trials (same output
  at 16:9, about 4 min each at idle priority).

**Verified on hardware:** the owner's two public trials (above). Replay of trial 2 through the whole live
pipeline with the learned turn rate, throw-away user folder: map identified 1.00, generators 5 -> 0, gates
powered, 11 marks -> 9 generator finds + 1 gate, **display "area" for the whole trial, never a dot**.
NOT seen by anyone on a real display: the toast, the tally, the area regions.

**Not read on that session:** the outcome (no MATCH RESULT heading found on either tally - not established
whether it was on screen); the event loading screen (only via the offering backdrop); the generator
counter is unreadable 27 % of the time, almost all on Thompson House (the 16:9 Thompson session: 49 %).

**Next (in order):**
1. **localization:** a heading-consistency veto before LOCKED (1 false LOCKED in 20 seeds on the square
   test arena with heading jumps, before and after round 5); a false-F9 bench row (`--wrong-gen-mark-at`);
   re-bench the gate rows at mark weight 0.5; `_pin_all` must not pin old marks through the first dot
   (review 9 item 7).
2. **localization + lead:** automatic placement of a finished trial, behind the rule the lane proposed
   (top family >= 0.8, 5 : 1 over the runner-up under both turn-scale priors, consistent with generator
   pairs, own false-LOCKED row) - this is the road to a dot that locks on a map seen before.
3. **vision:** MATCH RESULT at 16:10; the Thompson generator counter; masks for flow / gate / heart are
   still whole-frame fractions.
4. **input:** what differs between the two setups (resolution? device?) - the settings key holds neither.
5. Round-4 list still open: live 360 closure, fixed-lag smoother, spawn prior, hook spots, 9 stub maps.

**Needs from the user:**
- Switch **Learn mode on** in the dashboard (Learning card), then play public matches by S9
  (docs/DATA_COLLECTION.md): F9 at every generator while standing at it, F9 again when back at the same
  one, F10 only at a gate switch, F8 when the pane is wrong.
- The F10 at 26:41 of the session (2 generators left, gates unpowered): standing at the gate switch, or
  looking at the gate from a distance? Under the only placement the picture supports it is 16 m inside the
  wall.
- What went wrong with Custom Game. Which mouse on each PC (the same one?), and the desktop's Windows
  pointer speed.
- After two trials on one map: dashboard -> Routes, place the routes (S8).
- Still open from round 4: clock 1-12 or 3x3 zones, is 12 o'clock where their callouts have it, the first
  30 seconds habit, whether lobby / tally screens in stored video need masking, the pane on a real display.

## 2026-12-14 - Round 4 (m10) - map detail (clock / zones / tiles), area-until-earned display, turn-rate prior, 16:10 groundwork; review 8
**State:** main = round-4 merges + review-8 fixes + this note (local commits, NOT pushed); full suite green
(879 passed, 2 skipped), ruff clean, `validate_maps` 48 maps OK (38 partial, 9 stub, 1
synthetic). **Made on the owner's LAPTOP** (fresh clone, 2560x1600, FOV 87, nothing installed; `uv` under
`%USERPROFILE%\.local\bin`). The November data came over as a zip (checksums verified, 1,265 files) and was
re-digested here: 22 sessions, 15 trials on 14 maps; turn rate 0.1087 deg/count +- 7.1 % from 11 trials.

**The owner's ask:** more detailed overheads with numbered zones / tiles; much better positioning (triage of
evidence, outlier removal, smooth display, early accuracy, self-calibrating sensitivity); research with a
fleet; "walk me through what you need from me".

**Changed** (docs/DECISIONS.md has one row per decision; research in `docs/research/2026-12-14/`, index in
docs/RESEARCH.md section 9):
- **Contracts (lead):** `MouseDelta.reports`, `GameSettingsObserved`, `PoseEstimate.display / regions /
  switch_seq / reason`; map model `Callouts`, `TileGrid`, `Structure.label`; settings `ui.map_callouts`
  (clock / zones / off), `ui.map_tiles`.
- **Map data (`m10/map-detail-data`):** `tools/import_callouts.py` -> 8 m tile grid on 36 maps, clock 1-12
  and words on 35, 3x3 zones on 38, main building / shack on 30 / 31 - numbers only, all unverified.
  `tools/fetch_overlays.py` follows Hens' new hashed file names and fetches the MIT dataset to the user's
  folder. `THIRD_PARTY_NOTICES.md`.
- **UI (`m10/map-detail-ui`):** pane and Maps page draw the detail layer and the governed display (dot /
  soft regions / nothing, with the reason); MAP and TILES switches on the dashboard.
- **Localization (`m10/display-governor`):** `sim --realism`; `DisplayGovernor`; heading-loss models built
  and OFF. Bench: display jumps 7.8-13 -> 0 per trial, "dot shown while more than 20 m wrong" 54-69 % ->
  0-2.6 %, false-LOCKED 0 % on outline rows. Real replays: Mother's 14 -> 0, Azarov 7 -> 0, Toba 11 -> 0,
  Ormond 10 -> 0, Freddy Fazbear's 8 -> 0 jumps (the last two after the re-digest on the laptop); none of
  them earns a dot (area for the whole trial).
- **Input (`m10/turn-rate-prior`):** `gamelink/settings_watcher.py` (read-only, whitelisted keys),
  `input/turn_prior.py` + shipped seed; this laptop starts at 0.106 +- 9.7 % instead of 0.04.
- **Vision (`m10/hud-aspect`):** four candidate HUD layouts off 16:9, decided by what reads, saved per
  resolution; `tools/hud_probe.py`. Lead: `App` passes the calibration folder; the stored-video name mask
  follows the frame's aspect (union of all candidates; when the lookup fails off 16:9, a wide strip).
- **Review 8b (follow-up on the 16:10 merge and the fixes; PASS WITH FIXES, applied):** OCR blacks out
  every possible place of the survivor name column inside each crop (at 4:3 / 5:4 one candidate's title box
  lay over another's name column - in memory only, never stored); turn-rate pooling is one-way (a key that
  records less feeds the fuller key, never the reverse); HUD scale held to 0.5-1.5 for the mask; notices
  corrected. NOT done: `trial_timeline` version not bumped (its output changes only off 16:9, and no such
  session exists; a bump would re-extract all 22 sessions) - bump it with the first 16:10 fix.
- **Review 8 (PASS WITH FIXES, all applied):** finds are no longer pinned or drawn through a placement the
  governor hides; old- and new-key turn-rate trials are pooled and the tightest entry wins; seed / carried
  values are amber with their own wording; legend "reference, may differ"; the game's ini files are read
  sharing delete; round-trip tests for the new event fields; third-party notices.

**Verified on hardware:** the owner started the live app from the repo on the laptop at 16:45 and played two
public trials with `--learn --record` (session `2026-12-14_164517`, Mother's Dwelling, then Thompson House),
unprompted. Read from that session, read-only, while it ran:
- capture 2560x1600 -> 1280x800 at 30 fps throughout; both map titles read (1.00, 0.92); trial start,
  loading and the REPAIR label detected; turn rate carried at 0.1056 +- 8.2 %; display `none` until the first
  generator, then one 40 m area ("not sure yet") - no dot.
- **The trial HUD at 16:10 is the "box" model** (a 16:9 HUD as wide as the client, centred vertically):
  `hud_probe --at 420,478,600` reads gen digit, perks, repair bar and label under box on 3 of 3 frames and
  under no other model. **Menus, lobby and loading follow another rule** (height = width = stretch in the
  votes, never box). The arbiter decides ONE layout for everything, so it stayed undecided (313 : 223) and
  read the trial HUD with `height`: 3 generator-counter reads and 3 own-status reads in a whole trial. The
  laptop's pane is therefore blind to the HUD until the layout is decided per scope - lane `m10/hud-scopes`
  (vision) is on it. Nobody has yet said what the pane looked like on the real display.

**Next (in order):**
1. (owner) S6 on the laptop, then S7 (turn rate), then S8 (two trials on one map + place the routes) -
   docs/DATA_COLLECTION.md. S6 decides the 16:10 HUD model; S7 decides how a turn rate carries between PCs.
2. (localization) the robust evidence layer and the live 360 closure (`TurnClosureObserved`) + DPI-step
   detector - plan items 4-5 of `docs/research/2026-12-14/3_localization_design.md`; then the fixed-lag
   smoother. A veto for the 1.02 % false-LOCKED the authored map shows under FULL realism (pre-existing,
   found by the new simulator) BEFORE any heading-loss model is switched on.
3. (localization + map data) spawn prior and hook spots (`hooks[]` schema - lead freezes it first); exit-gate
   switch auras as bearings when the gates are powered; the carry-speed bound.
4. (vision) the Manhattan-world compass (heading modulo 90 degrees from wall / tile edges); the 16:9
   assumptions still listed in docs/MAP_DETECTION.md "Other aspect ratios" (flow / gate / place masks).
5. (map data) the 9 stub maps (indoor, multi-floor) - needs per-floor registration.

**Needs from the user:** S6, S7, S8 above; which numbering they meant (clock 1-12 or 3x3 keypad - both are
drawn, the switch picks); whether clock 12 on the pane matches how they call a map in play (per map: it is the
artist's "up"); their habits in the first 30 s of a trial (for the spawn prior); say-so before the exe is
built / installed on the laptop.

**Open questions / risks:**
- No real trial earns a dot: the display is now honest, not yet accurate. Accuracy needs the new evidence.
- Does `FieldOfView` in the ini change the SURVIVOR camera at all (the slider is documented for killers)?
  `app._fov()` feeds it to perception as hfov; S6 / S7 answer it.
- Tile-cell KINDS (main / shack / shaded squares) come from sheets with no published licence: numbers only
  are in git; the owner should know.
- The governor's reason strings (`display.py` REASON_*) are shown on the pane: wording not reviewed by the
  owner. (`layout_learning.trial_data_from_track` looks its
  turn rate up by the trial's exact key, which holds that key's trials plus those filed under a key
  that records less - pooling is one-way, review 8b.)
- Stored learn video masks the IN-TRIAL name column only; lobby plates and the tally scoreboard are
  stored as they are (pre-existing; menus leave a 5-minute tail). Decide whether those screens need a mask.
- `match_details_hint` shares its corner with `own_name_plate` at 16:9 and is read as whitelisted phrases
  (pre-existing; the name plate shows in menus / tally, the hint in a trial).
- Lane worktrees and branches (`m10/*`, `.claude/worktrees/`) are still there; remove when the owner agrees.

---

## 2026-11-11 (evening) - M2 / M3 / M6 - What five clean trials showed: false cues, false hooks, a turn rate that flips; three lanes, review 7
**State:** main = `a33376f` + this note; full suite green (706 passed, 2 skipped), ruff clean.
**The exe is NOT rebuilt: the owner's app (`ec01b38`, started 17:15) ran all evening.** Nothing of this round is in
the installed app yet.

**The data (the owner: "I have done several learn runs - see if you can use that data").** 21 sessions digested,
14 trials on 13 maps. Five trials of today were recorded with Learn on (Thompson House `004523`, Gas Heaven
`010429`, Midwich `172957`, Treatment Theatre `174648`, Disturbed Ward `180136`): capture at 30 fps in every
minute of all five (the worker process holds), every map read live incl. the night maps (Midwich 0.98,
Treatment Theatre 0.91; Gas Heaven was the missed title fixed in `ec01b38`). Read from what the LIVE app
published in them:
1. **Three false sound cues 1-2 s into every trial** (generator 0.95, gate opened, sacrifice). The pane showed 4
   generators until the counter was first read (+7 to +11 s) and one survivor lost for the whole trial; at the end 2, 1, 2, 4, 4 lost where the
   HUD showed 1, 0, 1, 3, 3 skulls. Cause (audio lane): no sound at all - process loopback is digital silence
   through the loading screen, the game's sound switches on at `in_match`, and against a silent background every
   band rose by the clip limit.
2. **Up to 20 teammate "hooks" in one trial.** Cause (vision lane): a teammate with white hair and pale skin has
   no skin-coloured pixel; the colour test took the hair for the hooked glyph on about 40 % of reads. Every
   false hook was also a training "example" for the hook scream.
3. **Four of five trials had no outcome**: the tally says DEAD when the killer kills by hand; the reader knew
   SACRIFICED and ESCAPED.
4. **The learned turn rate jumped 8.6 % on one digest** (0.10433 -> 0.11330 at 19:16, applied at every trial
   start since): the weighted median flipped between two modes and landed exactly on the route fit of the
   STARVED Toba recording.
5. 34 hook and 10 generator "examples" that never matched anything came from the three starved sessions, which
   lost most of their SOUND as well (518 s in 1613 s).

**Changed** (docs/DECISIONS.md has one row per decision):
- **lead** - `world/match_model.py`: audio cues in the first 15 s after a loading screen are dropped; while the
  HUD's status column is read (own healthy / injured / hooked, or a HUD hook / skull) only a skull is a lost
  survivor. Replaying the five trials' recorded events through the model: lost = skulls in all five.
  `recording/media.py`, `learning/view.py`, `app.py`, Learning card: learn mode that cannot write (under 5 GB
  free) says "paused" with the numbers and leaves that state by itself. `tests/conftest.py`: tests get a roomy
  drive (recorder tests failed at 4.5 GB free). `tools/capture_probe.py --list` survives odd window titles.
- **vision** (`m9/hud-status-truth`; the three branches are named m9 by mistake - M9 is release hardening) - `perception/hud_reader.py`: each slot is judged against its OWN portrait
  from the start of the trial (band-passed 48 px disc, in memory, that trial only, learned only at a real trial
  start); a teammate hook needs a downed / carried state since the slot's last hook, at most three. On nine
  recorded sessions: at most 3 hooks per slot, none after a skull, every sacrifice time unchanged. `DEAD` is a
  match-result word and outcome words count only under MATCH RESULT (`state_classifier.RESULT_HEADING`).
  `trial_timeline` v5. `gate_appearance`: the status line no longer promises a model (the harvested views of
  two maps share 3-15 consistent points, 20 needed).
- **audio** (`m9/audio-cues-truth`) - `audio/cues.py`, `learned.py`, `training.py`, `learners/audio_cues.py` v3:
  a patch is not scored when its background holds silence or a dropout; a game-rule earliest time per cue after
  loading -> in_match; snippets with missing audio blocks are not extracted; an example trains only if its
  sound resembles the others (trusted labels - counter, manual marks - skip that); a cue publishes only above
  a held-out bar. **On the owner's evidence every cue is withheld** (leave one session out, nine clean sessions:
  generator 34 examples, 53 % detected, est. precision 24 %; hook 34 of 65, 47 %, 11 %; sacrifice 9 of 12, 67 %,
  6 %; gates powered 4, 50 %, 5 %; gate opened 3 of 4, 33 %, 3 %). Whole-trial bench on today's five trials, held
  out (`tools/audio_cue_bench.py`): generator 9 of 14 with 7 false per trial-hour (live before: 2 of 14, 7
  false), sacrifice 4 of 8 with 2 false, nothing in the first 10 s (before: 15). Aggregate on the real evidence:
  43 s (was 75 s).
- **localization** (`m9/turn-rate-truth`) - `learners/mouse_yaw.py` v5: closures and flow only while the camera
  is the player's (not downed / carried / hooked, 5 s around such a change, not in the first 10 s), starved
  stretches out, every closure window stored with times and status, `combine_trials` (posterior mean on a fixed
  grid, predictive sigma) instead of the weighted median. **What the recordings say: 0.109 deg/count +- 7.4 %,
  and they cannot say more** - three own-camera closures, each self-consistent (Mother's Dwelling 0.1043 with
  360 and 720 degree returns agreeing to 1 %; Ormond 0.1078; Treatment Theatre 0.1161, one pair), up to 11 %
  apart; left / right and the focal length are ruled out, the cause is open. One stored Ormond closure had been
  measured across downed -> carried -> hooked. Bench (`tools/bench_turn_rate.py`): one more outlier trial moved
  the old value by up to 10.2 %, now 3.8 %. `bench_localization.py` not rerun (no localizer code changed).
  NOTE: stored v3 evidence has no camera-owner flag and counts as "owner unknown" (sigma floor 10 %, never
  settled): until the sessions are re-extracted the rate reads about 0.107 +- 9 %, usable, not settled.

**Fair-play review 7** in three passes, no fair-play or privacy finding in any:
- 7a (`9f16d96..9210e9d`, lead + vision): PASS WITH FIXES. Fixed: a reference learned from a status icon when the
  tracker starts mid-trial; `_hud_status_seen` set by sources that are not the column; the opening guard armed
  on every entry; DEAD read from the menu logo; a stale pause on the card.
- 7b (`9210e9d..991f816`, audio + localization): PASS WITH FIXES. Fixed: a disagreeing pair switched the learned
  rate OFF (the app would fall back to a placeholder 2.6x off); `combine_trials` memory (967 MB at 200 trials ->
  7 MB); the cue guard restarted on every `in_match` entry and started the refractory; trials without status
  reads; "settled" counted measurements, not trials; the Learning page counted labels, not what trained.
- 7c (the fixes, `991f816..d676cae`): PASS WITH FIXES. Fixed: `mouse_yaw` version 4 -> 5 (what extract stores had changed after the merge); a stopping recorder no longer polls the drive, and the poll's throttle is tested. Its notes are under risks below.

**Next (in order):**
1. owner: close DeadByMapper, then `powershell -ExecutionPolicy Bypass -File packaging\build.ps1` (or say so and
   the lead does it). The first start re-extracts all twelve trial sessions (`trial_timeline` v5 -> everything
   built on it; `audio_cues` v3; `mouse_yaw` v5) in the pauses between trials - that needs their raw media:
   **do not prune recordings before that digest is through** (`tools/learn.py status` shows "0 pending").
2. vision: own-status flicker - red measured on the inner disc only (a red ring around the own portrait put
   healthy <-> injured 20 times on Gas Heaven); the progress-label `carried` / `downed` path (004523 783-802 s,
   172957 586-589 s; a false `carried` matters for 4); 010429 slot 3 hook at 367.5 s by eye; a tighter crop
   around the gate lever before the next gate model.
3. audio: store whole-trial step features (about 0.4 MB a trial) so the learner measures precision on whole
   held-out trials - about two hours without an alarm are needed to pass the bar; then re-judge hook after the
   v5 relabel (the confirmation dropped the seven real Azarov screams where false labels were the majority);
   terror radius on clean sessions only (not done this round).
4. localization: the calibration recording (below) decides WHY the turn rate differs per trial; heading lost
   during a carry (`mouse_yaw.foreign_camera_intervals` are the intervals; needs the bench row from the last
   handoff); `trial_tracks` should store rate-free input, and the learner contract needs a "reads the KNOWLEDGE
   of" dependency that is not part of the extract graph (mouse_yaw -> map_layout -> trial_tracks -> mouse_yaw).
5. lead: the Calibrate page should show the rate as "+- 7 %, varies per trial"; `relearn_map` against the worker
   (N3); aggregation is still "everything, every time"; atomic install.

**Needs from the user:**
- **Disk.** C: had 4.3 GB free tonight (63 GB the day before). Not this project (recordings 7.9 GB): about 54 GB
  of speech models and PyTorch environments under `AppData\Local\OmniVoice`, `AppData\Roaming\OmniVoice`,
  `AppData\Roaming\VoiceStudio`; six `.part` files in `AppData\Local\OmniVoice\hf_cache` (8.1 GB) are the same
  size as the finished models beside them and are not hard links. Learn mode was switched off at 18:14 and
  cannot record under 5 GB free either: tonight's later trials were not kept.
- **The new build** (step 1 above) - hands-on: close the app, one command, start it again.
- **Optional, 3 minutes, decides the turn rate** - hands-on, a Custom Game with bots, Learn on, do not get
  downed: stand still in an open spot of an outdoor map; three slow full turns to the right (about 5 s each),
  three to the left, then three full turns each way in fast flicks; F9 before each set. The same on Lery's.
  Then set the in-game FPS limit from 60 to 30 and repeat the outdoor set. Tell the folder name.
- If a live trial again shows a teammate hooked more often than is possible: say so, with Learn on.

**Open questions / risks:**
- The live 13-hook storm on ONE slot (`174648`, slot 1) does not reproduce on the recording, at the live read
  rate either: its cause on uncompressed frames is inferred (an injured face whose slash highlights pass as a
  glyph). The new portrait comparison and the down / carry rule would block it on the recorded frames; a live
  trial is the check.
- Review 7c's notes that stay open: (a) both opening guards (model, cue detector) need a `loading` state before
  `in_match` - true for all ten detected trial starts in the recordings, but when the loading screen is missed
  they are silently off and the detector's silence gate is the only protection: check again before any cue
  publishes; (b) on a HUD scale never seen, a slot-0 crop that lands on warm scenery still reads `healthy`, sets
  "the column is read" and silences the sacrifice sound - a learned own reference would be the stronger proof;
  (c) an outcome word now needs MATCH RESULT in the SAME read: only two tallies were checked - after the v5
  re-extract, count trials with an outcome against v4; (d) a trial whose loading screen AND intro were missed
  runs on the colour test alone (hooks bounded by the down / carry rule and the cap, false skulls not bounded),
  and a pipeline restart after two misread end screens loses the references for the rest of that trial.
- With every cue withheld the sound detector does nothing but learn. That is the honest state, and a HUD that
  cannot be read (another scale or language) now has no sound fallback either.
- The first digest after the new build is long (twelve sessions, OCR at 15 fps): it runs in the worker at idle
  priority and is held during trials; watch `logs/digest.log`.
- A lane's ad-hoc aggregate ran on about ten cores for half an hour while the owner played (no BLAS thread cap;
  the shipped worker has one). Briefs now say so; CLAUDE.md has the rule.
- Lane worktrees of this round are still on disk (harness-locked; a few MB each - their `.venv` is hardlinked to
  the uv cache, the "500 MB each" of the last handoff was `du` counting the cache again).

## 2026-11-11 (after midnight) - fix round - Map not detected / old map kept; the digest starved the live app; heading audit; review 6
**State:** main = `ec01b38` + this note; full suite green (642 passed, 2 skipped), ruff clean.
**exe rebuilt and INSTALLED on 2026-11-11 at 01:35 (`ec01b38`; the owner had closed the app).** Verified on the built exe (throw-away user folder, a copy of
one recorded session): the worker alone digests a 2-minute session in 8 s (OCR and audio learners included);
started by the app during a REAL trial it was held for the whole 105 s and ended tidily when the app closed;
with its app "gone" (the app's end of the pipe closed) it leaves by itself in 0.4 s.

**The owner's report (2026-11-10, 23:30):** "the program didn't seem to detect the map of the next trial ...
getting stuck ... on the last map". Read from his log and the recordings `2026-11-10_231840` and `2026-11-11_010429` - four causes:
1. **The intro of Trickster's Delusion was not recognised.** The title was on screen for 4.5 s and OCR reads it
   on all 13 recorded frames, but `letterbox_score` wants a lit picture next to the black bars and this map
   has a night sky there (share of pixels above 20 in the top edge rows: 0.03-0.22). No `intro` label -> the
   title reader never ran. Fixed by `m3/intro-dark-maps` (merged, `9a5cbad`): the test
   is now the CONTRAST at the bar edge (bars: at most 1 % of pixels above 4; picture next to each bar: at
   least 12 % above 8). 16 frames gained (Trickster's Delusion, 3 of Mother's Dwelling), none lost, no new
   false intro in 136 k recorded frames; replaying the session identifies the map 1.0 s into the intro.
2. **The pane kept the previous trial's map** (The Game) for the whole trial: nothing ever cleared a map.
   Now `MapCleared` (docs/MAP_DETECTION.md "A map belongs to one trial").
3. **The digest starved the live app** - the larger problem, and older than tonight. `learn.digest` was a
   thread; it shared the interpreter lock with capture, perception, audio and the localizer. Whenever it
   computed while the game was past the main menu the capture fell from 30 fps to 3-9 fps and recorded video
   from 15 to 1-7 fps. An INTERRUPTED digest still aggregated (no stop check), and next to the live threads the
   audio-cue evaluation (75 s on its own) took 40 MINUTES - through three trials tonight. Per session
   (`scratchpad/lead/capture_rate.py`): Toba Landing (`183932`) 3-6 fps for most of the trial; tonight's Dead
   Dawg Saloon, The Game and Trickster's Delusion 3-9 fps throughout; Chapel 11 fps for its first two minutes;
   Azarov, Ormond and Mother's Dwelling a clean 30. In the starved trials the audio detector raised 80-143 cues
   per trial (generator done / hooked / sacrificed) against 2 in a clean one: much of what "looked wrong" on
   those trials. Now the digest is a worker PROCESS (docs/LEARNING.md "The digest never gets in the way").

4. **A second way to miss a title, found in his next session** (Gas Heaven, 01:08, on the 00:28 build): the
   realm line fades in BEFORE the map name. Three fragments of "AUTOHAVEN WRECKERS" were read as the title and
   matched Wreckers' Yard at 0.64-0.68; the pipeline's "three agreeing reads, stop" rule then stopped the title
   reader a second before the title was complete. Fixed twice over: titles are matched as a whole line (those
   fragments match nothing), and only a read the identifier would believe counts toward stopping. Replaying
   both recordings through the app identifies Trickster's Delusion and Gas Heaven.

**In the field already:** the owner started the 00:28 build (`03ec32e`) himself at 00:31 and played Nostromo
Wreckage and Thompson House. From his log and recording: both maps identified, `map cleared (nostromo_wreckage):
the next trial is loading` between them, capture at 30 fps in lobby, loading and trial while the worker ran or
was held (`digest.pause` up from the loading screen on); the worker took 15 s for the Chapel session. When he
closed the app the worker was rebuilding sections for the Mother's Dwelling session: all eight are noted as owed
in the ledger and are rebuilt at the next start. The third trial (Gas Heaven) showed no map - see 4.

**Fair-play review 6** (`505e4d0..03ec32e`): **PASS WITH FIXES, no fair-play violation.** Applied (`2ebee26`):
F1 a learner being redone is taken off the ledger before its evidence is cleared; F2 the "sound is not ours"
branch always records; F3 a loading screen clears the map only when the trial it came from was left 20 s ago
or more (two misread screens in a row keep it; a pick in the lobby survives). Notes N1 N2 N4 N5 N6 N7 applied
(locked ledger raises, labels and gate model replaced as a whole, pause flag re-asserted every poll, result
token, worker fault log, finds cleared with the map). Open: N3 `relearn_map` (Routes page) and the worker can
both rewrite `map_layout.json` (one update lost, healed by the next digest).
**Fair-play review 6b** (`03ec32e..9a5cbad`): **PASS WITH FIXES, no fair-play violation.** Applied (`7cb1a62`):
F-A when a learner's evidence is replaced, everything built on it comes off the ledger in the same write (a
digest STOPPED after the upstream learner left its dependents "current"); F-B sound that is not provably the
game's own: ledger first, then the purge (knowledge from other apps' sound could stay behind); F-C a locked
ledger waits longer, and the service lives through it (`341d716`); F-D PRIVACY, older than this round: the title
is matched as a whole line and its OCR text is never stored - `match_text` scored the word FATHER at 97, and a
chat line containing a map name the same, and the matched line went into events and evidence verbatim (the
title corner is the chat on lobby and tally screens). `trial_timeline` is not bumped: what is stored today are
the game's own titles. Open from 6b: a stale map can still survive when the state machine never leaves IN_MATCH
between two trials (tally and lobby both unread) and loading plus intro take under 20 s; a map picked on the
tally screen counts for the NEXT trial; the letterbox thresholds were measured on recorded (compressed) frames
- a live trial on a dark map is the real check; a letterboxed store video with 5.6 % black bars would read as
an intro; `digest_session(force=True)` has no ended-digest test.
One rule the review enforced on the lead: the worker first watched its parent with `OpenProcess`;
`tests/test_input_privacy.py` forbids that call in shipped code - it now watches a pipe.

**Merged: `m5/heading-audit`** (vision; `perception/view_shift.py`, `localization/heading_drift.py`,
`tools/heading_audit.py`, docs/LOCALIZATION.md "Heading audit"). Research-grade, not wired into the live app.
- **Carries cause the big heading jumps.** While the killer carries the survivor the mouse counts are zero and
  the picture turns (Azarov 909.6-911.9 s: +3 to +4.5 deg per 0.2 s). The +139 / +165 deg on Azarov are the
  only labelled returns that straddle a carry; every carry-free return loses 3-20 deg.
- The place lane's small numbers hold up (independent matcher within 1-2 deg). Where the carry-free losses
  build up is located (Chapel 401-426 s, Ormond 3028-3110 s, Toba around interaction changes) but not explained.
- Killed: camera ignoring the mouse while hooked / repairing / healing (H1), interaction starts and ends (H2
  for those), a speed-dependent gain (H3), our gating (H4), a turn-rate scale error. Counts are not lost, but
  arrive late in starved recordings (H5: Toba, 33-77 % of a minute's counts in bursts) - the digest again.
- The intro fly-by is not the player's camera: every trial "loses" 30-40 deg in its first 8-9 s.
- Routes are still oversized inside carry-free pieces (Toba 1672 m in 881 s = 1.9 m/s): the heading is not
  the only error. Applying the picture-observed drift did not make routes fit better.
- Static HUD trap: status-effect icons at the right edge match at zero shift whatever the heading
  (`view_shift.StaticMask` learns and drops them); the place signatures have the same blind spot.

**Next (in order):**
1. owner: play with the new build. Everything below needs trials recorded at a healthy 30 fps - the starved
   ones (Toba, tonight's three) are not fit for judging positioning or sound.
2. localization (contract proposal from the audit, lead decides): heading is LOST from the start of a carry
   until 2 s after the next own-status change (widen to +-180 or a heading bank). Needs a bench row: a carry
   with a known 120-deg turn, LOCKED before and after, and a false-LOCKED row.
3. audio: cues in the first seconds of a trial (even the clean Mother's Dwelling trial has a false "generator
   done" 0.7 s after the trial begins); re-check every cue number on clean recordings only.
4. lead: map set-up off the bus thread (0.15-0.25 s); should a detected trial hide the dashboard at all;
   `relearn_map` against the worker (N3); aggregation is still "everything, every time" (75 s per digest).
5. vision: TAB / pause-menu map name as a second source (a missed title has no way back in a trial);
   `place.PLACE_MASK_OUT` from the regions + the status-effect column before the learner is registered.
6. Unchanged from before: pose graph / merging trials, `Localizer.route_points()`, wall-first switch and its
   verification on a real trial, review-3 FIX-3 benches, gate recognition, false `injured` while hooked, atomic
   install, M8b export.

**Needs from the user:** nothing to do by hand. Start DeadByMapper from the desktop shortcut and play; Learn
on or off, both are safe now. If a trial starts and the minimap shows no map, the title was missed: say so
(with Learn on, the recording holds the rest). A trial on a night map (Trickster's Delusion, Midwich, Lery's)
is the live check of the new intro test.

**Open questions / risks:**
- The worker is new in the field: `logs/digest.log` and the Learning page's status line are where to look.
  The backlog (about eight sessions) will be digested in the pauses between trials over the next sessions.
- `settings.json`: the owner set Auto and Learn himself on 2026-11-10 at 23:03 / 23:18 - nothing is owed there.
- The reviewer's repro scripts left a few small `tmp*/know` folders in `%LOCALAPPDATA%\Temp` (not removed: they
  cannot be told apart from others there).
- Harness-locked merged worktrees are still on disk (about 500 MB each): positioning-3, place-recognition,
  heading-audit, two older ones. Removing them needs the owner's OK.

## 2026-11-10 (midnight) - M8 / review 5 - Place recognition merged (held back); review 5 fixes; heading jumps
**State:** main = `ba650af` + this note; full suite green (the whole run, while the game was running), ruff
clean. **exe rebuilt and INSTALLED at 22:07** (the owner had closed both copies at about 22:00); the installed
exe was checked with two real launches on a throw-away folder: the second exits 0 within a second, the first
shows its dashboard. NOT done: his `settings.json` still says `pane_mode: off` and `learn.enabled: false` from
the mix-up - the edit needs his explicit OK (`scratchpad/lead/restore_after_mixup.py`, only while the app is
closed), or he clicks Auto and Learn on the dashboard himself.

**Fair-play review 5** (`b721602..2285d12`: tile layout, single-instance guard, place recognition):
**PASS WITH FIXES, no fair-play or privacy violation.** Both FIX items are applied:
- FIX 1 - a second launch could silently do nothing (the running copy hung, or still closing): `second_launch`
  waits up to 4 s for the answer; if the other copy lets go of the lock it starts normally; otherwise the player
  is told (`tell_stuck`: message box in the exe, exit code 4). `request_show` no longer raises on OSError.
- FIX 2 - `dashboardForced` asked for in the menus stayed set through the next trial: it is now only set during
  loading / match.
- NOTE 5, applied because the owner asked for care with map data: the layout diagrams' main building / shack /
  maze tiles are `fixed: false` (one possible layout) - `map_view` passes `fixed`, and `MapCanvas` no longer
  draws such structures on the LIVE pane (Routes / previews still do).
- Open notes: `place.PLACE_MASK_OUT` is hard-coded for 16:9 (build it from the `never_ocr` regions and test
  it BEFORE the learner is registered again); `ASFW_ANY` could be narrowed to the running copy's pid;
  `run_ui`'s request handling itself has no test (verified with real processes instead).

**The owner started the app AGAIN at 21:40:32** (pid 7972, next to the 19:59 copy; the installed build has
no lock yet) and played Nostromo, Family Residence, Midwich, Disturbed Ward and Treatment Theatre with
`pane_mode: off`: his F7 press at 20:49 had switched the minimap off FOR GOOD, and the dashboard that says
so is hidden during trials. Changed: **F7 shows / hides the pane for now and never touches the saved choice**
(`bridge._key_show`, forgotten at the start of a trial and on the return to the menus; `togglePane` no
longer calls `setPaneMode`). When installing: his settings still say `pane_mode: off` and `learn.enabled:
false` from the mix-up - put them back to `auto` / `true` only with his OK.

**Merged: `m8/place-recognition`** (vision; `perception/place.py`, `learners/place_signatures.py`,
`tests/test_place.py`, docs/MAP_DETECTION.md "Place recognition"). Honest verdicts on the six recorded trials
(70 stops labelled by looking: 45 same-place pairs, 412 different):
- Within-trial loop closure: NOT YET. No false accept is reachable (worst different pair 12, threshold 14), but
  only 8 of 45 returns are recognised, and of the returns after more than a minute 0 of 14.
- Heading offset between two visits: YES when a match is accepted.
- Across trials: UNKNOWN (six trials, six maps). Identical game objects (generator, hook) match across maps.
- The lead holds the learner back (`LEARNERS = []`, pinned by a test): 0.5-3 MB and about a minute of CPU per
  trial for a signature format that will change.

**The finding that matters most: the dead-reckoned heading is lost in JUMPS.** Between two visits to the same
view the counted heading differs by +9.6 deg (Chapel, 10-55 s), +20.4 (Ormond, 100 s), +3.8 (Mother's, 65 s),
-20.4 (Toba, 41 s) and +139 / +165 deg on Azarov (somewhere in 817-887 s). Drift / net turn scatters from -0.06
to +0.97: not a turn-rate scale error. This is the first measured cause for routes that do not fit their map.
- The far scenery moves 0.087 deg of screen per count against a turn rate of 0.10172: that is the orbit camera
  (bearing change = turn x D / (D + r)), not a wrong turn rate; the object at the pivot does not move at all.
- The lead looked at Azarov 848-883 s frame by frame (`scratchpad/lead/heading_check.py`, `stills_at.py`): the
  large mouse turns there are real camera turns (flick to the hook, flick back after the rescue), and the
  "picture turned without the mouse" at 876-878 s is parallax from running past a locker. A phase correlation of
  the top band cannot follow flicks (15 fps video) and confuses parallax with turning - a real audit needs
  tracked far points. The jump itself is NOT located yet.

**Next (in order):**
1. vision + localization: HEADING AUDIT - counted yaw against the yaw of tracked far points, per turn speed and
   per game state (interactions, hooked / carried / downed, the first seconds of a trial): where do the jumps
   come from? Acceptance: the drift at the labelled same-place pairs shrinks. Then the fix (gate, visual yaw, a
   speed-dependent gain) as a contract proposal.
2. release: install the rebuilt exe when the owner has closed the app.
3. the two earlier entries' lists (map set-up off the bus thread; should a trial hide the dashboard; F7 in the
   lobby means "On"; GUI tests with fixed pumps).

**Needs from the user:** close the app once so the new build can be installed; two Learn-mode trials on the
SAME map would answer the cross-trial question.

---

## 2026-11-10 (late night) - M7 - "A minimap is stuck open": two live copies; single-instance guard
**State:** main = this commit; full suite green, ruff clean. exe NOT rebuilt / NOT installed yet (the owner
was playing; the installed build is still `f3e954e`). Lane `m8/place-recognition` (vision) still running.

**Owner, 20:47:** "a minimap is stuck open as an overlay on my game".

**What the machine showed (facts):**
- Two live copies. A started 19:59:24 (pid 15788, learn off), B started 20:44:50 (pid 10212). `faulthandler.log`
  has both starts; the windows still on screen at 20:48 belonged to pid 15788 (`GetWindowThreadProcessId`).
- B recorded four F7 presses in the lobby at 20:45:46-48 (`2026-11-10_204509`, KeyEvent vk 118). Raw Input is
  system-wide, so BOTH copies flipped their minimap on every press, at the same screen spot.
- B was closed at 20:46:00 (its recording was finalised cleanly). A lived on with its dashboard hidden (the
  `visible` rule of `Main.qml` hides it in a detected trial) and its pane up; at 20:49:13 A wrote settings with
  `pane_mode: off` and ITS `learn.enabled: false` - so the owner's Learn switch at 20:45 went to the copy he
  closed, and the three trials that followed (Nostromo Wreckage, Family Residence, Midwich) were played with
  the minimap Off and nothing recorded.
- NOT explained: why A's minimap was up (or its dashboard missing) before the second launch. The state machine
  as it is leaves a trial correctly on every recorded session (`scratchpad/lead/state_after_trial.py`), and A
  recorded nothing. The app now logs `ui mode: a -> b` and `minimap: a -> b`, so the next time is readable.

**Changed:**
- `core/single_instance.py` (new): one LIVE copy per user folder - a named mutex keyed on the user folder
  (throw-away `DBM_USER_DIR` runs never collide; demo and replay take no lock). `__main__.py` checks it before
  anything heavy: a second GUI launch leaves `show.request` and exits 0; a second headless / screenshot live
  launch refuses with exit code 3.
- `ui/qt_app.py`: the 1 s request timer also answers `show.request` - `bridge.showDashboard()` +
  `raise_dashboard()` (un-minimise, show, raise, activate). `ui/bridge.py`: `dashboardForced` (until the UI is
  back in `idle`), `Main.qml` shows the dashboard when it is set. Log lines for UI mode and minimap changes.
- Tests: `tests/test_single_instance.py`; a GUI test for the forced dashboard;
  `test_discovered_objects_reach_qml_through_the_pose` waits for the result instead of a fixed 0.3 s (it failed
  on a loaded machine, and its failure left a stale window that failed the next test too).
- Verified with real processes on a throw-away folder (offscreen): second launch exits 0 and the first answers
  within a second; headless refused (3); demo allowed; `quit.request` still closes; a new launch works after.

**Found on the way:** setting the map blocks the bus dispatcher for 0.15-0.25 s (one `UserMapOverride` /
map-change handler; `scratchpad/lead/bus_timing.py`) - far above the 1 ms rule, once per trial at the intro.
GUI tests with a fixed number of pumps are flaky while the game runs: two tests of `tests/test_ui_live.py`
(pane opacity, reference underlay) failed once in an unusual file order and passed in three re-runs; the full
suite in its normal order is green. They should wait for results like the one fixed here (ui lane).

**Next (in order):**
1. release: rebuild + install when the owner has closed the app (needs ~2 min; includes the tile-layout data).
2. localization: the 0.15-0.25 s map set-up off the bus thread (with the extent scans of review 4 NOTE 1).
3. ui: should a detected trial HIDE the dashboard at all? A hidden window has no taskbar button; minimising
   would keep one. And F7 in the lobby switches the minimap to On (always shown, also over menus) - is that
   what a player expects from "show / hide"? Both are UI_DESIGN decisions for the ui lane + the owner.
4. everything in the entry below.

**Needs from the user:** what he saw before starting the app the second time (was the minimap already up in
the lobby? was the dashboard gone?). To install the fix: close the app once and say so.

---

## 2026-11-10 (night) - M5 - Positioning round three merged, fair-play review 4, finds are pinned; exe installed
**State:** main at `f3e954e`; 547 tests passing, 2 skipped on the merge (full suite re-running on the last UI fix);
ruff clean; exe rebuilt and INSTALLED with everything (the owner had closed the app). Fair-play review 4
(`53ed14f..b721602`): **PASS WITH FIXES, no violation**, FIX-1 / FIX-2 of review 3 closed; its FIX-A applied.

**Owner after trial 6 (Toba Landing, `2026-11-10_183932`, repaired turn rate):** "the minimap did a much better
job"; "the generator locations were mostly accurate, however now that the match is over ... 3 of them appear
off-map"; he wants confirmation that learn-mode data survives the deletion of the recordings and makes each map
more accurate every time he plays it; "continue to devise new, creative, clever methods for mapping and live
updating".

**What the recording showed:** never more than an ESTIMATE (2 % mass), 29 jumps > 15 m, 88 % of map poses inside
the outline; finds were re-mapped through the pose of the moment, so through the final pose 3 of 5 lay outside.
The dead-reckoned route spans 152 x 112 m on a 110 x 93 m map: dead reckoning is still 20-40 % too large.

**Merged / done:**
- `m5/positioning-3` (localization lane): misfit + extent tests - "the route cannot fit" gives NO_FIX, never a
  hand-over / CONVERGING / LOCKED (new wrong-turn-rate bench rows: 100 % false LOCKED before at x0.1 and x0.5,
  0 % after in all eight rows); every published pose lies on the walkable map (`_keep_on_map`); bank refit
  (built; does NOT recover gross turn-rate errors in the simulator); `wall_first` (opt-in, mixture 0.7; bench: 6/20
  -> 13/20 within 5 m on the Azarov-like map when the habit is followed, 0 % false LOCKED followed or not);
  dormant `HeadingAnchorObserved` consumer; `tools/replay_localizer.py`; trial_tracks v3. Real-trial replays
  (no ground truth): inside the outline 79-93 % -> 100 %, jumps slightly down, never LOCKED before or after.
  On Toba Landing with the merged code: 100 % inside, 11 jumps (was 29).
- `world/match_model.py` (lead): finds are PINNED (`DiscoveredView.mx/my/pin`) where the player was, kept inside
  the outline, moved only on a return to the object or once at the first lock; review 4 FIX-A: estimate pins are
  drawn dimmed and never snapped (`bridge.discovered_view` -> `approx`).
- `app.py`: `wall_first` wired (off in the owner's settings; no UI switch yet).

**Honest answer given to the owner on persistence:** per-trial data (route as input samples, stops, timeline,
sound examples) is kept for ever in the knowledge folder (40 MB) independent of the media (10 GB cap). But maps do
NOT yet improve with every trial: that needs each trial's placement on the map, the automatic batch alignment is
4-13 % confident on his trials, and no route has been placed by hand. Automatic per-map building is the main gap.

**`m4/tile-layout` (map-data lane) MERGED:** main building, shack, maze tiles (`structures`, `tile_slots`) and
gate bars (new `exit_gate_hints`, never candidates) for 9 of 19 single-floor diagrams; 10 refused (six diagrams
show a pre-rework layout, three are ambiguous, one has a landmark outside the outline); 19 partial maps have no
diagram at all, among them five of the six maps the owner has played. Side effect: the pane draws the main
building / shack as dashed outlines on those 9 maps (existing UI behaviour for non-solid structures).

**Two experiments by the lead on the recordings (scripts in `scratchpad/lead/`: `tile_test.py`, `speed_fit.py`):**
- *Generators on landmark tiles?* Only one recorded trial has a diagram (Father Campbell's Chapel). Its 7
  landmark squares cover 43 % of the map (with 3 m tolerance), so the prior is worth about 2:1 per generator -
  a modest hint, not the breakthrough hoped for. The test itself was INCONCLUSIVE: no placement keeps that
  trial's route 98.5 % inside the outline for k 0.88-1.14.
- *Is the movement speed off?* Best share of route points inside the outline at speed scale 1.0: Azarov 1.000,
  Ormond 1.000, Freddy's 1.000, Chapel 0.980, Mother's 0.992, **Toba 0.913 (route 211 x 128 m on 110 x 93 m;
  it needs a speed scale of 0.6 to fit)**. One global speed scale is NOT the answer: three trials fit, two
  nearly, one is far off - drift (heading, carries) is trial-specific.

**New direction, lane `m8/place-recognition` (vision) RUNNING:** recognise places from the picture - a ring
signature of keypoint descriptors with their camera bearing, built while the player stands at a generator.
Within a trial: certain loop closures plus the heading offset between visits (the compass the sky could not
give). Across trials: the data association automatic map building needs, and it survives the video. Phase 1
is research on the six recordings with hand-made labels; phase 2 (builder, matcher, an offline learner) only
if phase 1 holds.

**Next (in order):**
1. localization (after the place-recognition verdict): a pose graph per trial (loop closures from place
   signatures and from geometry) so the trial's own map is consistent, then merging trials of one map through
   shared places; the tile squares as a soft (2:1) prior only; learned spots per map with a per-map progress
   record (trials, spots, confirmations, spread) - which is also what the export (ROADMAP M8b) needs.
2. localization: a k-consistent `Localizer.route_points()` for the route line and the review; fewer estimate
   jumps; dead-reckoning scale (route 20-40 % larger than the map); extent scans off the bus thread (review 4
   NOTE 1: plausibly 10-50 ms at a refit; replay shows tick mean 1.0 ms, max 11.9 ms).
3. `wall_first`: check on the recorded trials when "blocked while pushing forward" fires (risk: the intro, before
   the player has control) BEFORE switching it on for the owner; then a switch on the Calibrate page.
4. FIX-3 of review 3 (bench rows not run) is still open: `bench_learning.py`, the 15 % rows, the 50-seed sweep.
5. vision: gate recognition needs another approach (two gates share 4-9 keypoints); false `injured` while hooked.

**Needs from the user:** nothing blocking. Learn mode was OFF in his settings at install time - tell him.

---

## 2026-11-10 (late evening) - M5 - Trial 5 post-mortem: a corrupted turn rate; positioning round three started
**Owner's report after trial 5 (Mother's Dwelling, `2026-11-10_165507`, sacrificed):** "Most of the time ... my
player dot was off the map / stuck to an edge", "despite me doing at least 4 different generators it only ... marked
2", he opened an exit gate, his mouse's DPI switch had been raised by accident (now back), "the mapping data looks
wrong so I would be careful with allowing it to inform the program", and: "Do more locator / location detection
algorithm work and continue to come up with clever simple ways my actions can help the program triangulate".

**Root cause (found in the recording, fixed):** the learned mouse turn rate in his knowledge folder was
**-0.01188 deg/count, "settled"**. The 7.5 s trial fragment left by the Esc-menu split (`2026-11-10_155540`) had
given -0.0086 +- 0.0009 and the weighted median followed its tiny formal sigma. Live, the camera heading barely
changed, so the dead-reckoned route was a 431 x 487 m drift on a 112 x 96 m map (106 x 126 m with 0.10172 -
`tools/route_from_recording.py`). Consequences seen live: dot off the map, generator marks off the map (10 REPAIR
starts were detected; the marks were simply drawn outside), and **LOCKED was reported at 321-326 s and 936-940 s**
(times on the POSE clock = seconds since the first PoseEstimate, i.e. trial-relative; session clock = +103.2 s)
although nothing could fit (false LOCKED - the worst bug; lane item 1 below).
- The DPI switch is NOT the cause: degrees per mouse count do not depend on DPI, and the flow-based estimates of
  all trials agree (0.079, 0.079, 0.088).
- Nothing was learned from the bad trial: no route is placed, `map_layout` has 0 learned spots, and that session's
  localization learners had not run when the app closed.

**Done by the lead (commits b5ef947, ff1bbbe, 23be04d):**
- `learning/learners/mouse_yaw.py` v3: no estimate from a fragment under 45 s; values outside 0.002..1.0 deg/count
  are failed measurements; outlier rule; sigma floor 3 %; no measurement above 45 % of the weight; positive
  rel_sigma or unusable; `learned_yaw` / `learned_flow_gain` / the app refuse implausible stored values.
- The owner's knowledge folder repaired by hand (the fragment's estimate emptied, section re-aggregated: 0.10172;
  backup of the bad item in `scratchpad/lead/bad_yaw_155540.json`).
- Contracts for round three: `HeadingAnchorObserved` (a far-away fixed feature - a sky compass),
  `settings.localization.wall_first` (the owner's habit, off by default, nothing consumes it yet).
- `app._write_session_context`: a session started while the app is running begins with the game process, window,
  match state and (mid-trial) the map - `2026-11-10_165507` could not be replayed (never left OFFLINE).

**In progress - two lanes in worktrees (branches `m5/positioning-3`, `m3/vision-3`):**
- localization: absolute-fit test (no confidence when the route cannot fit), turn-scale self-recovery, the dot
  never leaves the map, `tools/replay_localizer.py` + a table on the five real trials, `wall_first`, the consumer
  for `HeadingAnchorObserved`, a ranked list of player actions that help.
- vision (`m3/vision-3`, MERGED 2a8888e): **the two "perception errors" the lead reported were the lead's own
  clock mix-up** (status times printed trial-relative, +103.2 s, next to session-relative interaction times).
  Checked on the session clock: every repair ended when it should, and `dead` at 1260.8 s is the real end of the
  trial (sacrificed). All 10 repair starts were detected, none missed, none false (about 9 distinct generators).
  Delivered: the Esc-menu rule in the pipeline and the offline timeline, fragments under 45 s are
  `trial_fragment` items (trial_timeline v3; re-extraction ~23 min CPU plus dependents), an own-state read ends a
  running action at once, gate harvest per still-camera window (9 -> 379-499 keypoints per window, but two
  different gates share only 4-9 points: still NO gate model - appearance differs per gate). **Sky compass:
  NEGATIVE on all five recorded maps** (no moon or sun disc; the bright blobs are lamps and fires) - not built,
  `HeadingAnchorObserved` stays unpublished (docs/MAP_DETECTION.md has the table and the method to re-check on
  a map that does have a moon). Open: a false `injured` at 1250 s while hooked (see-through portrait).
- Then: merge one at a time, full suite, fair-play review of the merged diff, rebuild.

**Needs from the user:** nothing new. Worth telling him: one slow full camera circle while repairing a generator
measures the turn rate exactly (the camera is free while M1 is held) - pending the lane's check that the closure
detector fires there.

---

## 2026-11-10 (evening) - M5/M7 - Estimate from the first generator, gate label; owner feedback after trial 4
**State:** 517 tests passing, 2 skipped (full suite on the final code); ruff clean; exe rebuilt and installed with
everything up to this entry (Esc-menu fix, review-3 fixes, pane position, estimate, gate label); a recorded trial
replayed through the new exe shows NO FIX until the first generator and the estimate from then on. Benches NOT
re-run.

**What the owner said after his first trial on the new build (Father Campbell's Chapel, escaped):**
1. "When I work on a generator, I want its location marked on the map immediately."
2. "I opened the gate at the end ... make sure we're on track to detect exit doors and mark them when seen."
3. "For most of the game I didn't see my indicator on the map ... have it make an initial estimated guess and show
   my location once I ... start working on the first or second generator at the latest and the program simply
   corrects the map" later.
4. Idea: he usually walks to the nearest outer wall and along the perimeter to his first generator and can do that
   by default (not always) - "detect if I've walked up against a perimeter wall ... and triangulate it with the
   first gen". -> docs/LOCALIZATION.md "Known limitations" has the design; NOT built (needs a bench row).
5. For the future: map export as PNG with layers + per-map mapping progress / accuracy. -> docs/ROADMAP.md M8b.

**What the recording showed (`2026-11-10_155752`):** no placement at all until 216 s (after two generators), then
SEARCHING at 1-2 % mass, flickering to NO FIX until 289 s. The pane drew no dot in NO FIX and no generator marks in
SEARCHING ("never draw a guessed spot").

**Changed:**
- `localization/localizer.py`: after the first generator / gate interaction (`_grid_anchor`) the grid's best mode is
  always published (no mass floor), sticky (`_shown_mode`, 1.5x rule), sigma widened for weak modes;
  `grid_feed.KBankFeeder.modes(min_mass=)`. LOCKED / hand-over logic untouched (only the heaviest mode confirms).
- `ui/bridge.py`: SEARCHING is a mapped status - finds and the recent route are drawn through the estimate.
  `MinimapWindow.qml`: status ESTIMATE, hints reworded.
- `data/game/prompts.en.json`: "OPEN ESCAPE" -> exit_gate (the probe on the recording: 537.5 -> 560.0 s).
- Manual label (`knowledge/labels/2026-11-10_155752.lead.json`): that trial's map (lost to the Esc split).

**Exit gates - honest status:** the gate the player OPENS is marked (collapse-timer inference worked live; from this
build the label marks it at the start). Gate SIGHTING is not on track: this opening gave 9 stable keypoints (10
needed per example, 20 shared across two sessions) because the player looks around while holding the switch.
Next for the vision lane: harvest per static-camera window (mouse deltas say when the camera is still) and from the
approach, or a real detector (M8); the frames of this trial are the first real material.

**NOT verified:** the estimate on the real display; whether it helps or misleads on a real map (no ground truth -
no route has been placed yet); benches not re-run (FIX-3 of review 3 still open).

**Next (in order):** 1. look at the next sessions: how early and how stable was the estimate, did Esc still split.
2. localization: the wall habit (opt-in), main building / shack footprints as solids (map lane), FIX-3 benches.
3. vision: gate harvest per static window; the offline timeline's own segmentation vs. the Esc menu.
4. M8b export + per-map progress.
**Needs from the user:** play; after a trial, placing the route on the Routes page (10 s) is still what teaches the
app a map's generator spots - with those the first generator gives a real position, not an estimate.

---

## 2026-11-10 (late afternoon) - Review 3 + minimap position - PASS WITH FIXES, fixes in code, exe NOT rebuilt yet
**State:** ruff clean; the learn / digest / app / UI / input / replay test files pass (full suite and benches NOT
re-run: the user was in a learn session from 15:55). **The installed exe is the 14:42 build: it has the menu fix
but none of the fixes below.** Rebuild + install when the user is done playing (needs the app closed, ~5 min).

**Fair-play review 3 (`d3b7be0..HEAD`): PASS WITH FIXES - no fair-play violation.** F7 goes through the same gate,
is never a mark, the tripwire pins the whole key set; the new key subscription stores nothing; the deletion code
stays inside session folders. Findings and what was done:
- **FIX-1 (done):** the optical-flow yaw gain is circular with the learned turn rate -> false confidence in the
  turn scale, no bench row. `app.FLOW_TURN_SCALE_ENABLED = False`; how to re-enable is in docs/LOCALIZATION.md.
  **The installed exe still arms it** - a LOCKED on a real map is not to be trusted until the rebuild.
- **FIX-2 (done):** `--record` with learn mode on could be tidied away / trimmed. `explicit_record` in the meta;
  such sessions keep every event and segment and are never tidied.
- **FIX-3 (OPEN):** false-LOCKED rows never run - docs/LOCALIZATION.md:304-305 (two 15 % rows), :313 (closure fixes
  on the whole-trial table), :342 (`bench_learning.py`). Run when the user is not playing; do not close M5 before.
- **NOTE 1 (done):** `digest.being_written` - a session whose event file a process still writes is never digested,
  pruned or tidied (covers the start-up race, `--record`, a second instance, `tools/learn.py` next to a live app).
- **NOTE 2 (done):** kept sessions no longer count against the media budget.
- **NOTE 3 (open, accepted for this user):** a classifier that says MENU for > 5 min during a trial while the player
  does not walk loses those segments; a gamepad trial that every detector misses would look empty (the "played"
  fallback counts keyboard reports).

**Minimap position bug (user report: "in the middle of the screen, slightly above and left of center - I need it
... over the top right corner"):** the installer's warm-up launch (offscreen, 800x600) saved that screen's top-right
(396, 72) into the user's real settings. Fixed: only a geometry the player chose is saved
(`ui/pane_window.py`), the stale value counts as never placed, warm-up and smoke test use a throw-away user folder
(`packaging/install.ps1`, `build.ps1`). For the running install: a background waiter clears the stale value when the
app closes (`scratchpad/lead/fix_pane_spot.py`); the user was told how to drag the pane meanwhile.
**If `settings.json` still has `pane_x: 396, pane_y: 72` next session, set both to null while the app is closed.**

**Live finding, the user's first trial on the new build (15:57, Father Campbell's Chapel, public match):**
detection followed the trial by itself - map from the intro (0.98), generator counter 5 -> 1, healthy / injured /
downed / carried / hooked / unhooked. BUT six seconds in the game's Esc settings menu right after the intro read as
`menu`: the state machine left IN_MATCH, the learn session rotated (`2026-11-10_155540` = lobby + loading + intro +
map title, `2026-11-10_155752` = the trial without its title) and the pane reset. **Fixed in
`perception/state_machine.py`:** a menu during a trial is an overlay (`InputFocusChanged`, camera control off)
and ends the trial only after 60 s (`MENU_ENDS_TRIAL_NS`, for a missed tally screen); a lobby or the tally ends it
at once. Not in the installed exe yet. **Vision lane:** the offline `perception/timeline.py` has its own trial
segmentation - check it against these two sessions (frames of the settings screen are at the start of
`155752`), and give that trial its map (it is in the previous session).

**Next (in order):** 1. rebuild + install (app closed). 2. FIX-3 benches. 3. look at the user's new sessions
(`2026-11-10_155540` onward): sizes first, then detections and position. 4. anchor the unplaced overlay to the game
window's top-right rather than the primary screen; a single-instance lock; an atomic install (copy to a new folder,
then rename) so an install can never collide with a launch.

**Needs from the user:** to say when they are done playing, so the update can be installed; feedback on the pane.

---

## 2026-11-10 (afternoon) - ML hygiene - Learn mode keeps trials, not menus (the user asked for a clutter check)
**State:** 506 tests passing, 2 skipped (full suite on the final recorder code; only the learn / settings / app
files were re-run after the 10 GB default, because the user was in the game by then); ruff clean; exe rebuilt and
reinstalled with the recorder change (272 MB, smoke test exit 0, a recorded trial replayed through it).

**What the user asked:** "make sure the program hasn't accidentally captured unnecessary main menu footage and isn't
creating a bunch of big extra files ... while I'm in the main menu".

**Found (it had):**
- `recordings/2026-11-10_002331`: the dev instance started at 00:23 was left in learn mode with the game in the main
  menu until 11:05 and then without a game until 13:16. 12.9 h, no trial, no key press: **2.09 GB** (636 one-minute
  segments of 1 fps video = 1.92 GB; `events.jsonl` 168 MB, 70 % of it clock ticks). The idle thinning worked as
  designed - it bounded the RATE (3 MB/min), not the time.
- The same old instance digested at 13:22 with learner code older than the files on disk: two learners failed on
  the new `minimap` hotkey kind, and its older learner versions disagreed with the ledger. Two builds on one
  knowledge folder would re-extract each other's evidence for ever.
- Dev clutter: 13 lane worktrees (1.2 GB, all merged), 0.2 GB of lane scratch files, 19 tiny `dbm_qa_*` folders in
  `%TEMP%` (every `qa_scenes` run left one).

**Changed:**
- `recording/media.py`: of the idle trail only the newest 5 idle-only segments stay (`idle_keep_segments`); a
  segment with one full-rate frame is never deleted; the index is rewritten to match the disk.
  `learning/session.py`: `has_video` tolerates gaps.
- `recording/recorder.py`: while the owner says idle, `Tick` / `ScreenObserved` / `TerrorRadiusObserved` /
  `MotionObserved` are written once per 5 s per type. Only for sessions learn mode opened; `--record` keeps all.
- `app.py`: a movement key held for 1 s = walking -> not idle for 30 s, whatever the screen classifier says
  (a held key may be silent - Windows repeats only the last key pressed - so holds are also judged on the 1 Hz
  check; cleared on focus loss, dropped after 120 s without a report). No new observed key.
- `learning/digest.py`: `empty_sessions` / `discard_empty_sessions` (learn sessions in which nothing was played are
  deleted after their digest: no trial on the timeline or in the recorded states, no mark, no manual label, fewer
  than 200 key reports); a `keep` file protects a session from tidy and prune; `_is_current`: a learner only
  re-extracts when its version is HIGHER than the stored one. `learning/service.py` tidies after every digest and
  once at start. `tools/learn.py tidy [--apply]`.
- `ui/qa_scenes.py` removes its throw-away user folder at exit.
- Removed 11 merged, unlocked lane worktrees (branches kept; the two m5 ones are locked by the harness) and the
  finished lanes' scratch folders.

**Verified:** unit tests for each rule (tests/test_learn_media.py, test_learning_core.py, test_learn_app.py,
test_audio_input_recording.py); the three recorded sessions were re-digested with the current learners (3 trials on
3 maps again). **On the user's PC:** they started the new exe at 15:43 and its start-up tidy removed
`2026-11-10_002331` by itself 4 s later ("nothing was played in it (2195 MB, 773 min)") - the user had also
answered "Delete it". Recordings: 5.0 GB -> 2.9 GB.
**NOT verified on hardware:** a real menu sit with the new build (expect the session folder to stay around 15 MB
and to disappear after the next digest if no trial was played); the walking check in a real trial.

**Next (in order):**
1. fair-play-reviewer on `3ad5b4e..HEAD` (positioning-2 merge, HUD-over-audio, F7, this change) - still OWED.
2. The user's next learn sessions: check folder sizes first (`tools/learn.py status`, `tidy`).
3. A single-instance lock (two instances would both record).
4. Trial footage is the real cost now: ~50 MB/min at 1280 px / 15 fps mp4v (about 0.5 GB per trial). Option:
   10 fps (perception runs at 10). A budget control on the Learning page would beat editing settings.json.

**Decided by the user:** delete the menu session (done, see above); trial recordings may use **10 GB** (was 20).
`LearnSettings.keep_media_gb` now defaults to 10, and the user's own `settings.json` was set to 10.0 at 16:0x
while the app was closed (it rewrites the file from memory while it runs - never edit it under a running
instance; `scratchpad/lead/apply_budget.py` shows the safe way). The installed exe predates the new default,
which does not matter for this user.
**Open questions / risks:** `%TEMP%\dbm_qa_*` (0.3 MB) could not be deleted (permission classifier: shared temp
sweep) - harmless; killer trials have never been seen, so "nothing was played" relies on the key-report count there.

---

## 2026-11-10 (night, second round) - M3/M5/M7 - Auto-logging, window mode, held-out validation, honest positioning
**State:**
- ~480 tests passing, 2 skipped; ruff clean. 61 commits on main since `09e94e0`; eight feature lanes and two
  fair-play reviews merged over the night, plus lead wiring.
- Second fair-play review: **PASS WITH FIXES, all applied** - audio blocks are tagged game-only where they are
  captured (a mode switch cannot leak a block), ciphertext behind a UTF-16 BOM is rejected (byte entropy +
  "mostly Latin"), audio evidence of sessions that are not provably game-only is purged even after their media
  is gone, the stored-video name mask never fails open, the turn rate has one lock and waits for the trial
  (loading included) to end.
- Authored-map bench unchanged: fix 3 72 %, fix 4 96 %, median 1.13 m, false-LOCKED 0.00 %, ~1.2 ms/tick.
- **Positioning on real maps is still the product gap** (numbers below). Everything else follows a trial by itself.

**Changed since the entry below:**
- **Perception round two (vision):** validated on two HELD-OUT trials (Ormond Lake Mine, Freddy Fazbear's Pizza):
  both maps read within 0.8 s of the intro, no false trial in 44 min of menus, 9 of 9 generator-counter changes
  (8 within 0.5 s), gates powered (the HUD shows an exit icon, not a "0"), exit gate opened (collapse timer,
  conf 0.75), ESCAPED, MEND SELF / HEAL SELF / CLEANSE TOTEM, one repair = one action, optical flow
  (`MotionObserved`: moving-vs-not AUC 0.95-0.97; yaw within ~10 % per trial). Exit-gate SIGHTING: an appearance
  learner (ORB descriptors in the knowledge folder) + sighter exist but stay silent until two sessions contain the
  player opening a gate - none does yet. TAB overlay not attempted.
- **Positioning round two (localization):** two more false-LOCKED bugs fixed (100 % false LOCKED on outline maps with
  a one-trial turn rate; 23-56 % when returning to an unlearned generator) - both 0 % now; LOCKED on outline maps
  needs the outline grid to agree; whole-trial batch alignment; turn-scale bank + online turn scale from closures
  and flow; carries widen instead of resetting; gates count as "on the outline"; grid 3-4x cheaper; placement
  backend for the Routes page; `mouse_yaw` / `trial_tracks` / `map_layout` v2 skip menu time and checkpoint.
  Simulator, outline only, whole trials: first within 5 m in 12-16 of 20 (+-3 % turn error), 6-12 of 20 at 15 %;
  with 10 learned spots 17/20 within 5 m at 88 s, 12/20 settled, 4/20 LOCKED. **Real trials replayed: NO_FIX for
  all of Azarov's and Freddy's, SEARCHING from 210 s on Ormond, never LOCKED.** Batch alignment confidence on the
  three finished trials: 0.05 / 0.13 / 0.0 (a low-confidence suggestion on the Routes page, nothing more).
- **UI round two:** icon rail (Live / Routes / Learning / Calibrate / Maps) with status badges; minimap Auto / On /
  Off; overlay or normal-window mode with separate remembered geometry (`ui/pane_window.py`); calibration page
  (learned value, how sure, optional override); found objects on the pane (generators worked on, remembered exit
  gates, emphasised when gates power); Routes page (drag/rotate a trial's route onto its map -> `alignment`
  label -> spots); the overlay is draggable outside trials; "Start trial" and hotkeys are worded as fallbacks.
- **Lead:** discovered objects in `MatchModel` (route coordinates); `CalibrationView` + override; learned turn rate,
  flow gain and learned spots applied at every trial start; digest yields to a trial (`ctx.checkpoint`),
  re-extracts dependents, vets every session's audio; one quit path (`bridge.requestQuit`) and
  `<user dir>/quit.request`; `RoutesJob` (worker threads never hold the Qt bridge - that was a native crash).

**Verified on hardware:** the live app digested the user's second session by itself between trials: generator-done
sound 0 -> 8 examples (listening live), hook scream 7 -> 16, turn rate settled (3 trials), 3 of 3 map titles read.
Replays of all three real trials run through the final build. STILL NOT SEEN BY THE USER on the real display:
anything from this night's UI (offscreen renders only) - the user had not started a trial with the merged build
when the session ended.

**Next (in order):**
1. **user:** play with the current build and report what the pane does on the real display (readability, position,
   window mode on the second monitor, whether the overlay ever takes focus, the Learn switch).
2. **user (optional, 10 s per trial, outside the trial):** place one or two routes per map on the Routes page -
   that is what turns generators worked on into learned spots; with ~10 spots the simulator settles in 12/20.
3. **localization:** the real gap. Ideas not yet tried: main-building / shack footprints as solids (map lane; the
   bench went 0/20 -> 5/20 settled with two structures), boundary contact from "key held but not moving",
   multi-trial joint alignment on real data once several trials per map exist.
4. **vision:** two sessions with the player opening an exit gate switch on gate sighting; TAB overlay; killer HUD.
5. **audio:** generator sound is live from 8 examples (calibrated needs 8 from 2 sessions); gates-powered and
   gate-opened sounds have HUD labels now but few examples; the S3 walk-in is still the only way to metres.
6. **release:** the exe was rebuilt and reinstalled at the end of this session (commit `9abb955`, 272 MB, 1,730
   files, 73 s). Verified by replaying a recorded trial THROUGH THE INSTALLED EXE: Windows OCR works frozen (map
   identified), learned audio models load, `qwebp.dll` is bundled. Not yet seen on screen by the user.
7. **lead:** the learned generator SOUND fired once in a trial without any completed generator (in-sample false
   alarm). The HUD counter now overrules audio generator / gates cues whenever it is being read; the audio lane
   should raise the publishing bar (examples from >= 2 sessions) or its threshold before trusting it without HUD.
8. **lead:** a follow-up fair-play review is OWED for everything after review 2: the `m5/positioning-2` merge, the
   HUD-over-audio rule and the F7 key (one more observed key, added on the user's explicit request; the key set is
   now pinned by `test_the_observed_key_set_is_exactly_the_documented_one`). Run it before the next milestone closes.

**Needs from the user:** normal trials (ideally some ending with the player opening a gate); eyes on the pane.
The hotkey question is ANSWERED: the user asked for F7 on 2026-11-10 (morning) - implemented as a command key
(show / hide the minimap, gated like every other key, never a `UserMark`), exe rebuilt with it.

**Open questions / risks:**
- Exit-gate-opened is inferred from the End Game Collapse bar, which also starts when the killer closes the hatch.
- Map orientation and layout variants are still unverified (see below); a placed route fixes orientation for that
  map in practice, but nothing checks it against the in-game compass.
- `bench_learning.py` (zero / one / two placements) and two 15 % rows of `bench_global.py` were not completed.
- The overlay accepts the mouse outside trials (to be dragged). If trial detection ever misses a trial while
  `pane_mode` is "on", clicks on the pane rectangle are swallowed (never forwarded, focus never taken).
- Qt threading rule learned the hard way: never let a worker thread hold a QObject (see CLAUDE.md gotchas).

---

## 2026-11-09/10 - ML + M3 + M4 + M6 - Learn mode, live perception on real trials, real map outlines
**State:**
- 400+ tests passing, 2 skipped; ruff clean. 36+ commits on main since `09e94e0`, eight lanes merged.
- Localization bench (authored map, 50 seeds, 4 visits - now the default seed count): fix 3 72 %, fix 4 96 %,
  median 1.13 m, false-LOCKED 0.00 %, 1.36 ms/tick. Outline-only bench (`tools/bench_global.py`, round one):
  first estimate within 5 m in 6-13 of 20 runs after 78-156 s, never LOCKED, false-LOCKED 0 %.
- Fair-play review of the merged diff: **BLOCK x2, both fixed the same hour** - (B1) learn mode could have stored
  system-wide audio on a device-loopback fallback: sound is now stored only from process loopback, sessions say
  so, audio learners skip anything else; (B2) the encrypted-log sniff could be fooled by a just-created empty
  file: empty = undecided, every chunk re-checked. Also fixed: raw text of unmatched title reads, probe crops,
  WAV header on crash, uncalibrated terror display, disk floor + hard media ceiling, name column blacked out in
  stored video, digest yields to a trial.
- **The game's log is encrypted (10.2.2). It is not used and never decrypted.** Everything comes from the screen,
  the game's audio and the gated inputs.

**Changed (see DECISIONS.md for the why):**
- `recording/media.py`, `media_replay.py`: learn-mode capture (1280 px mp4v 15 fps in 60 s segments + source-rate
  WAV + indexes, 1 fps without sound while idling in menus) and replay of a session's picture/sound through the
  whole live pipeline (`--replay <session> --replay-from S --replay-auto --headless N --watch 5`).
- `learning/`: sessions -> evidence -> knowledge (`store`, `session`, `learner`, `digest`, `service`, `labels`,
  `placement`, `apply`, `view`); learners auto-discovered; background digest between trials; ledger, metrics
  history, pruning; `tools/learn.py`. docs/LEARNING.md.
- `perception/` (vision lane): screen states, intro-title map read (Windows OCR), HUD generator counter, action
  labels, own status incl. hook stages + death, teammate hooks/sacrifices, Visual Terror Radius heart;
  `PerceptionService` at 10 Hz (~4-7 % of one core); `trial_timeline` learner; `tools/perception_probe.py`.
- `audio/` (audio lane): anti-alias filter fixed (the old one erased 2 kHz+), learned cue detector (shrinkage-LDA on
  band patterns), learned terror-radius presence model labelled by the visual heart, `install_audio_knowledge`,
  `audio_cues` + `heartbeat` learners, `tools/audio_replay_eval.py`.
- `localization/` (localization lane): mouse turn rate learned from play (FOV setting is HORIZONTAL; 0.0785 deg/count
  at sensitivity 50 / FOV 95, settled after 3 trials; the old 0.04 placeholder was 2x off), durable trial tracks,
  map-layout learning with `alignment` labels, outline-only global search, a false-LOCKED bug with partial
  landmark sets fixed; `tools/bench_global.py`, `bench_learning.py`, `route_from_recording.py`.
- Map data (map lane): 38 maps `partial` - outline traced from the wiki's tile-layout diagrams (area exact for
  35), callout schematic registered as reference underlay (`calibrated: false`, orientation vs the in-game
  compass UNVERIFIED). `tools/fetch_overlays.py` (the only network code), `register_overlays.py`,
  `overlay_preview.py`. 9 multi-floor/unsourced maps stay `stub`. No generator/gate candidates anywhere.
- UI (ui lane): see-through pane (`pane_opacity` live), loading / in-trial / gates-powered / escaped / died /
  post-match states, heartbeat meter without a fix, survivors-lost pips, reference underlay, Learning card with
  the Normal | Learn switch, three dashboard pages.
- Lead: trial cue contract + de-duplication per (cue, source); terror fusion (`TerrorView.calibrated`: no metres
  from an uncalibrated model); discovered objects (`MatchSnapshot.discovered`); `CalibrationView`; learned turn
  rate + learned spots applied at every trial start (`LearnedRegistry`); encrypted-log handling.

**Verified on hardware (the user's PC, real public matches):**
- Four survivor trials recorded in learn mode (Azarov's Resting Place, Ormond Lake Mine, Freddy Fazbear's Pizza
  + one more), healthy capture at 30 fps, game-only audio.
- Replay of trial 1 through the merged app with no manual input: lobby -> loading -> in trial, map identified
  from the intro title, generator count confirmed, own status, repair detected, hook cue heard, pose reaches
  SEARCHING. The live app then digested session 2 (3 trials, 15 min) by itself: generator-done sound 0 -> 8
  examples (now listening), hook scream 7 -> 16, all 3 map titles read on held-out trials, turn rate settled.
- NOT yet seen by the user on the real display: the pane over the game with the merged build (offscreen renders
  only), window flags in the new modes, the heartbeat meter rhythm.

**Next (in order):** see the entry above this one once the second round (ui / vision / localization lanes
launched 00:41) is merged; until then:
1. **lead:** merge `m7/ui-controls-2`, `m3/vision-2`, `m5/positioning-2`; fair-play review of that diff.
2. **user:** play trials with the merged build and report what the pane does on the real display.
3. **localization:** time-to-fix on real maps is the product gap: outline-only search is honest but slow.
4. **audio:** S3 walk-in (custom game) is still the only way to DISTANCE tiers; cues improve by themselves.
5. **release:** rebuild the exe (`packaging/build.ps1`); check `qwebp.dll` and the learners are bundled.

**Needs from the user:** normal trials in learn mode (generators finished, an escape through a gate, different
maps); eyes on the pane; a yes/no on an in-game hotkey for the minimap toggle (a new observed key).

**Open questions / risks:**
- Everything in perception is verified at 1920x1080, HUD 100 %, English, survivor only. Killer HUD, other HUD
  scales/languages, the TAB overlay, exit gates, chests, totems, the escape screen: never seen.
- Map orientation: outlines follow the reference images as published; whether "up" matches the in-game layout
  is unknown for every map, and layout VARIANTS (Coal Tower II, Badham IV/V ...) are not modelled.
- `trial_timeline` scores against manual labels are low for status/terror only because the manual labels are
  partial, not because the detectors are wrong - label one trial fully before trusting those numbers.
- Stored knowledge keeps short raw game-audio snippets (cue examples, up to 3 min of background per session).
  Game-only by construction now; consider storing features instead of audio for negatives.
- Stale `m1/*` worktrees from the previous session are still on disk under `.claude/worktrees/`.

---

## 2026-11-08 - M1 - Sensors verified on hardware, first exe on the Desktop, manual trial control
**State:**
- 249 tests passing, 2 skipped (speaker-playing audio tests, opt-in with `DBM_AUDIO_HW_TESTS=1`); ruff clean.
- Localization bench untouched this session (30 seeds, 4 visits): fix 3 76.7 %, fix 4 93.3 %, median 1.13 m,
  false-LOCKED 0.00 %, 0.89 ms/tick.
- `DeadByMapper.exe` builds (PyInstaller one-folder, ~275 MB, 1,713 files, ~2 min build), installs to
  `%LOCALAPPDATA%\Programs\DeadByMapper` with Desktop + Start Menu shortcuts, cold start 0.75-0.93 s to the
  dashboard. Crash reports go to `%LOCALAPPDATA%\DeadByMapper\logs\crash-*.txt`.
- Fair-play review of the merged diff: BLOCK on one privacy regression (a title-only window match could make
  a Notepad/Explorer window titled `DeadByDaylight.log - ...` the InputGate's game window and the capture
  target) - fixed: app matchers now require the game exe (title only counts for an unreadable exe on an
  `UnrealWindow`), regression tests added. All other findings fixed the same session: state machine tracks
  every self-published event (async bus), audio activation timeout parks the COM handler, stop() cannot
  leave a live stream, `auto` audio captures nothing without the game, probes save media only on request,
  replay skips recorded `MatchStateChanged`, the no-injection/no-OpenProcess greps cover src/tools/packaging.

**Changed:**
- Baseline fix: zero-arg `super()` in a slots dataclass broke test collection on CPython 3.12 (`core/events.py`).
- Contracts (lead): `UserTrialControl(action, role)`; `MatchStateChanged.manual`; `MatchSnapshot.manual_trial`;
  `CaptureSettings.capture_fps`; `App.capture` handle; `MouseDelta` may be a batched sum (<= ~4 ms).
- `perception/state_machine.py`: manual start/stop, ignores screen observations during a manual trial, adopts
  foreign `MatchStateChanged` (demo/replay); attached in every mode.
- `input/`: Raw Input rewritten and verified on x64 (struct sizes, registration, INPUTSINK, L/R modifiers,
  GetRawInputBuffer batching: 0.72 % of a core at 8 kHz extrapolated vs 5.3 % unbatched). Gate verified:
  600 raw messages, 0 published without the game. No OpenProcess anywhere (test enforces). `tools/input_probe.py`.
- `capture/`: WGC window capture via windows-capture 2.0.1, verified on the real game (1920x1080 windowed
  fullscreen, 30.0 fps, 0.4-1.1 % CPU, callback p95 1.4 ms). OpenCV never runs on the native callback thread
  (crash on re-attach fixed). Window tracker publishes physical rects + display mode. `tools/capture_probe.py`,
  `docs/CAPTURE.md`. DXGI fallback is an honest "down".
- `audio/`: process-specific WASAPI loopback (ctypes COM, verified isolated per process and attached to the
  live DBD pid) with device-loopback fallback ("degraded"); tier mapping still `calibrated: false`.
  `tools/audio_probe.py`. Beep-to-analyser latency 3-17 ms; whole process ~4 % of one core.
- `ui/`: Start/Stop trial control, map picker (Test Arena first, stubs say "breadcrumb only"), sensor tiles
  with inline reasons, dashboard nits fixed, pane pixel pass at 1x/1.5x/2x, overlay ex-styles read back
  (TOPMOST | TRANSPARENT | TOOLWINDOW | LAYERED | NOACTIVATE in live click-through).
- `packaging/`: version resource, Qt trim (-440 files), crash handler, robust smoke test, install warm-up,
  `uv.lock` committed. `__main__` caps OpenCV at 1 thread. `--screenshot` sets `QT_QPA_FONTDIR` on Windows.

**Verified on hardware:** everything above marked "verified" ran on the user's PC (i5-13600K, RTX 5070, Windows
11, 1920x1080 at 100 %, three monitors). Dead by Daylight happened to be running during the session, so the
window title (`'DeadByDaylight  '`, class `UnrealWindow`, exe `DeadByDaylight-Win64-Shipping.exe`, Steam),
display mode, WGC capture and process loopback were observed against the real game. Not yet verified by the
user: F9/F10/F8 marks in a trial, L/R modifiers on a real keyboard, 8 kHz mouse, exclusive fullscreen,
heartbeat tiers (no bpm data yet), Desktop icon double-click.

**Next (in order):**
1. **user:** hardware session S1 + probes (this handoff's "Needs from the user").
2. **lead:** replay S1 through the pipeline (`tools/recording_info.py --marks`); confirm the breadcrumb + marks.
3. **input-engineer (M2):** calibration wizard backend (spin, keybind capture, ini parsing).
4. **vision-engineer (M3):** first perception worker on `App.capture.mailbox` (state classifier + map title OCR).
5. **audio-engineer (M6):** fit `TierModel` from S3; level-based tier (tempo cannot meet the 400 ms budget).
6. **capture-engineer:** DXGI duplication fallback if S1 shows exclusive-fullscreen use.

**Needs from the user:** see the session message (script S1, probe commands, settings questions).

**Open questions / risks:**
- Log rules, prompt strings, HUD positions, bpm per tier: still unverified placeholders.
- `windows-capture` pulls full `opencv-python` next to `opencv-python-headless`; last install wins. Pick one (M9).
- AltGr sends a fake LCtrl (could read as crouch) - watch in S1.
- UIPI detection is a passive heuristic (3 s of silence after focusing a non-game window) - can false-positive.
- Process loopback may hear silence if DBD is routed to a non-default device or muted in the mixer; health
  would still say ok.
- Windows 11 rounds windowed-mode client corners (a few black pixels) - ROIs must avoid extreme corners.
- Project agent types are not registered in this environment; lanes ran as general-purpose Opus/high agents.

---

## 2026-11-08 - M0 - Scaffold delivered (pre-agent baseline)
**State:**
- 84 tests passing (Linux, offscreen Qt); ruff clean.
- Localization bench (30 seeds, 4 visits, 1.5 % yaw error):
  - fix 3: 76.7 % within 3 m; fix 4: 93.3 %;
  - final error median 1.13 m, p90 1.61 m;
  - false-LOCKED 0.00 %;
  - 1.15 ms per tick;
  - only 16/30 runs reached LOCKED within 4 visits (the others stay CONVERGING, which is honest
    but slow).

**Changed (everything is new):**
- `core/` (events, bus, clock, geometry, lifecycle)
- `config/`
- `world/` (MapData, registry with fuzzy matching, MatchModel, 3-gen strategy)
- `localization/` (occupancy, motion and measurement models, particle filter, PathMatcher,
  Localizer)
- `sim/` (A* planner, survivor/killer sim, demo driver)
- `gamelink/` (process, window, log tail and parser, ini reader)
- `input/` (Raw Input listener, keymap, input state, calibration maths, privacy gate, F9/F10/F8
  hotkeys)
- `capture/` (WGC scaffold, mailbox, ROIs)
- `perception/` (state machine, map identifier, OCR backends, prompt interpreter, optical flow,
  interfaces for the HUD and state classifier)
- `audio/` (heartbeat DSP, streaming resampler, loopback scaffold)
- `recording/`
- `ui/` (bridge, theme tokens, QML dashboard + pane, components)
- packaging (PyInstaller spec, build/install scripts, icon tool)
- scripts, CI
- 47 stub maps + the Test Arena
- docs + ADRs
- `.claude/agents/` (9 Opus high-effort subagents) and `.claude/settings.json`

**Verified on hardware:** none yet. Everything Win32-specific is written against the documented APIs
but is unverified. That is M1.

**Next (in order):**
1. **release-engineer:** run `scripts/bootstrap.ps1` and then `packaging/build.ps1` on the user's PC,
   so the Desktop shortcut works in week 1. Commit the generated `uv.lock`.
2. **input-engineer:** Raw Input on hardware (structs, CPU at the user's polling rate, gate
   behaviour).
3. **capture-engineer:** WGC on the DBD window (borderless), frames into the mailbox, cost.
4. **lead:** wire the first perception worker skeleton to the mailbox; collect session S1.
5. **audio-engineer** (parallel): process-loopback capture behind `LoopbackHeartbeatService`.

**Needs from the user:**
- Run `scripts/bootstrap.ps1`, then `uv run python -m deadbymapper --demo` (sanity check).
- Tell us: mouse DPI, in-game sensitivity, display mode, resolution, HUD scale, keybind changes
  from the defaults, and which maps you play most (for M4).
- Then record session S1 (docs/DATA_COLLECTION.md).

**Open questions / risks:**
- Log lines that name the map are unknown (M3 probe).
- Interaction prompt strings and HUD positions are unknown (M3 capture).
- bpm per heartbeat tier is unknown (M6).
- No real map coordinates exist yet (M4 is on the critical path for a useful minimap).
- Exclusive fullscreen blocks overlays: recommend Windowed Fullscreen.
- Python CPU at 8 kHz mouse polling is unmeasured.
- UI nits:
  - the dashboard map list clips its last row mid-text (add a fade);
  - the game-link card's status dot has no label.
