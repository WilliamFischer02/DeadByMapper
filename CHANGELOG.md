# Changelog

DeadByMapper's version is three numbers, `x.y.z` (the owner's rule, 2026-12-19):

- **x** - a major update or overhaul: the program works in a new way.
- **y** - a decent-sized change that keeps the main logic and structure: a feature round, a new reader, a new page.
- **z** - a tweak or a fix.

Rules:

- The number lives in `src/deadbymapper/__init__.py` (`__version__`); `pyproject.toml` and the first entry of this file
  must agree with it (`tests/test_version.py`).
- Every exe that is installed anywhere has its own number and a git tag `v<number>` on the commit it was built from.
  Code changed after a tag needs a new number before the next build (`tools/release.py check`, run by `packaging/build.ps1`).
- An exe also carries the commit it was built from: `DeadByMapper.exe --version`, the first line of the app log, the
  recorder's status file and every recorded session's `meta.json` (`app_version`, `app_build`).
- The dashboard shows the number at the foot of its icon rail, on every page (and under it the commit of an exe):
  that is how to read a machine's version off its screen.
- Numbers up to 4.5.2 were assigned afterwards, on 2026-12-19: until then every build called itself 0.1.0. They follow
  the hand-over notes (`docs/HANDOFF.md`) and are an estimate of how the project went, not a record made at the time.

## Installed where

| Machine | Version | Commit | Installed | Source of this row |
|---|---|---|---|---|
| Laptop (2560x1600) | 4.6.0 | `a9aa146` | 2026-12-19 07:19 | the app's own log and the recorder's status after the install |
| Desktop (1920x1080) | 2.3.1 | `ec01b38` | 2026-11-11 01:35 | the hand-over notes; not checked since 2026-11-11 |

Recorded sessions say which version made them (`meta.json`); sessions made before 4.5.3 all say 0.1.0.

## 4.6.1 - 2026-12-20

Not built yet.

- A new recording session is marked "being recorded" before its folder exists. Until now it was marked only once
  its video had started; in that gap the learning worker could take the empty session and count it as learned. On
  Windows a second guard (the open events file) covered the gap, so no session of the owner's is known to be lost.
- Tests pass on Linux again (GitHub runs them on Linux and Windows): four tests assumed Windows' timer, font or
  path separator. First push to GitHub since 2026-11-11; `docs/DESKTOP_SYNC.md` tells the desktop what to do.

## 4.6.0 - 2026-12-19

Commit `a9aa146`. Installed on the laptop 07:19.

- Maps: the Raccoon City Police Station (west wing, east wing and the full station) and The Underground Complex have
  an outline now, with two floors each - 44 of the 47 real maps have one. On a two-floor map the minimap shows an area,
  never a dot. Their size in metres is unchecked: it comes from one community drawing, not from the game. (Three of
  the owner's six matches of the night before were on those maps and showed no map at all.)
- A large map is set up in 0.02 s (the police station's outline took 1.6 s, during which the app answered nothing).
- Dashboard: the version stands at the foot of the icon rail on every page. The Learning, Maps and Routes pages fit the
  1024 x 697 side-screen window (cards, long lines and the inspector wrap instead of being cut off). The map chip says
  the state first ("No layout yet - <map>").
- Minimap: on a map without a layout it says so ("no map layout", "your own trail") instead of showing a trail on an
  empty grid without a reason. The key strip is measured again at every size step.
- The newer teammate-portrait reader (still switched OFF) counts a skull that shows briefly before the row disappears
  as a death. Scored once on six new matches: no false and no missed teammate hook (the running reader: 1 and 2), but it
  failed one of the rules written before the score, by a single picture - so it stays off.
- Tests: the "no map layout" line is tested both ways; a map's status and "has an outline" must agree.

## 4.5.3 - 2026-12-19

Commit `9d050a2`. Installed on the laptop 05:05.

- Version numbers: this file, the number raised from 0.1.0 to what the project's history adds up to, one number per
  installed build, git tags.
- A build carries its commit (build stamp), shown by `--version`, the app log, the recorder's status and crash reports;
  recorded sessions store it as `app_build`.
- `tools/release.py`: `check` (numbers agree, no second build under a number already used), `tag`, `list`.
- Tests only: the app's "quit hung" watchdog can no longer end a test run (it did, once, on a busy machine).

## 4.5.2 - 2026-12-18

Commit `4e64f9f`. Installed on the laptop 03:59.

- The app open with the game closed writes a thin event trail (was 32 clock ticks a second), and such a session is
  removed after its digest.

## 4.5.1 - 2026-12-18

Commit `171e0a5`. Installed on the laptop 03:19.

- The idle app reads the routes list again only when the learned data changed: 12-14 % of a processor core -> about 4 %.
- One switch decides which teammate-portrait reader runs; the shipped reader is pinned by a test.

## 4.5.0 - 2026-12-18

Commit `645ff0f` (M20 + M21). Installed on the laptop 01:37.

- Sound cues, fourth version: every cue is judged per setup on whole held-out trials and published only where it passes.
  Laptop: gates powered, gate opened and hook are live; generator and sacrifice withheld; nothing on the desktop yet.
- One lock for everything that writes the learned data; a session can be forgotten by name; smaller evidence.
- A quit that cannot hang (a window can no longer refuse it), with a record of where it hung if it does.
- A better teammate-portrait reader, merged switched OFF until scored on new matches.
- Research closed without a feature: aura compass, decode-once, field of view from the picture (known to +-4 degrees only).

## 4.4.0 - 2026-12-17

Commit `aac8740` (M19). Installed on the laptop 17:50.

- Reject a recording on the Routes page: everything learned from it is taken back and rebuilt without it.
- "The footage freezes" explained: stretches hidden by the privacy rule are said, not bridged; the picture comes back
  after an Esc menu only on proof that the player's own trial still ran.

## 4.3.0 - 2026-12-17

Commit `11f7c8d` (M18). Installed on the laptop 13:35.

- What stays when a video is deleted: small pictures and the camera's motion per trial.
- Three storage limits: 50 GB video, 15 GB extracted data, 5 GB models and training data.

## 4.2.0 - 2026-12-17

Commit `097fe9a` (M17). Installed on the laptop 09:55.

- Live scan view; first errors measured in metres against the owner's own points.
- "How many matches until this map is ready" forecast; fixed buildings drawn again.

## 4.1.0 - 2026-12-16

Commit `7f25cc2` (M16). Installed on the laptop 18:53.

- Route editor rebuilt: keyframes bend a route, one generator per generator, the best guess first, laid out for the
  1024x697 side screen. Only what the player placed is ever learned from.

## 4.0.0 - 2026-12-16

Commit `eab0cad` (M14). Installed on the laptop 09:33. **Overhaul: recording no longer needs the app.**

- Background recorder: a second program that records whenever the game runs and hands over to the app.
- Finds without keys (generators and gates noted from what the screen shows), a 3-D map view, per-map learning stats.
- A study of what can pin the player's position at all; generator spots are random per trial, buildings are not.

## 3.4.0 - 2026-12-15

Commit `30bb409` (round 8). Built and installed on the laptop.

- Single generators of a route can be moved; the app says why a placement was wrong; footage check.

## 3.3.0 - 2026-12-15

Commit `735933a` (round 7). Installed on the laptop 17:40.

- The owner's movement list and places list; status signs; saving routes made safe.

## 3.2.2 - 2026-12-15

Commit `e21f16d`. Not recorded as installed.

- Fixes after the owner's first look at the Routes page: the black box, a size control, a route drawn three times too
  large (a stored placement carried an old turn rate), a smaller name mask.

## 3.2.1 - 2026-12-14

Commit `a6e948b`. Installed on the laptop 22:21.

- Playback fails closed (spectating, no evidence of the end); the name mask covers every HUD scale; F6 "changing floor".

## 3.2.0 - 2026-12-14

Commit `3a92e34` (round 6). Installed on the laptop 21:52.

- Routes page: watch a trial's stored video back next to its map and place the route.
- Minimap size S - XXL; the dashboard stays open during a trial; two-floor maps as data (an area at most).

## 3.1.0 - 2026-12-14

Commit `a93c120` (round 5). Installed on the laptop.

- The HUD is read at 16:10 (layout chosen by evidence per resolution); the laptop's turn rate is learned.
- The owner's marks are visible (pill, tally) and count on real maps.

## 3.0.0 - 2026-12-14

Commit `8ba8bbc` (round 4). **Overhaul: real maps and a second machine.**

- Map detail on 38 real maps: outline, clock numbers, zones, tile grid, main building and shack boxes.
- The pane shows an AREA until a dot is earned (display governor): no more jumping dot.
- A fresh PC starts from a carried turn rate; groundwork for resolutions other than 1920x1080.

## 2.4.0 - 2026-11-11

Commit `cfcb58c`. Never built into an exe.

- Truth round after five clean trials: portraits judged per slot, result words only under MATCH RESULT, sound cues
  third version, mouse turn rate fifth version (review 7).

## 2.3.1 - 2026-11-11

Commit `ec01b38`. Installed on the desktop 01:35 - **the desktop's exe to this day.**

- Reviews 6 and 6b: an ended digest never leaves the ledger ahead of the disk; whole-line map titles; no stored OCR text;
  weak title reads are not votes.

## 2.3.0 - 2026-11-11

Commit `03ec32e`. Built 00:28, used for three trials on the desktop.

- The digest runs in a worker process of its own (as a thread it starved the live app to 3 frames a second).
- A map belongs to one trial: identified and cleared per trial. Heading audit.

## 2.2.1 - 2026-11-10

Commit `ba650af`. Installed on the desktop 22:06.

- One live copy per user folder (two copies took turns answering F7); F7 shows / hides for now and is never saved;
  review 5 fixes.

## 2.2.0 - 2026-11-10

Commit `03965e2`.

- An estimate on the map from the first generator on; gate label; positioning round three; finds are pinned in map
  coordinates when made (review 4).

## 2.1.1 - 2026-11-10

Commit `1e58dd5`.

- Learn mode keeps trials, not menus; review 3 fixes; the minimap no longer opens at a spot saved by the installer.

## 2.1.0 - 2026-11-10

Commit `6b4581c`. Exe rebuilt on the desktop.

- Automatic trial logging, overlay or normal-window mode, validation on held-out trials, honest positioning states.

## 2.0.0 - 2026-11-10

Commit `788df45`. **Overhaul: the program learns from recorded trials.**

- Learn mode: picture, game sound and gated input per trial -> evidence -> knowledge.
- Live perception on real trials (screen state, map title, HUD counter, action labels); real map outlines.

## 1.0.0 - 2026-11-08

Commit `fe759c6` (M0 + M1). First exe on the desktop.

- Scaffold: events, bus, simulator, particle filter, minimap pane and dashboard.
- Sensors verified on hardware: game window, screen capture, raw input, game sound; manual trial control.
