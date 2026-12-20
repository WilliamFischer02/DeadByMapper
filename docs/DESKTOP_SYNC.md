# DESKTOP_SYNC - bringing the desktop up to what the laptop built

For the agent that works in this repository on the DESKTOP (1920x1080, FOV 95), the next time it is active.
Written by the lead on the laptop, which has made every change since 2026-11-11. The owner asked for it on
2026-12-20: "push what we can back to the desktop with instructions ... and remember to update this as we make
changes". The laptop's lead keeps this file current: the log at the bottom gets a row with every push.

The two machines share CODE and PROCESS through git (`origin/main`, tags `v<number>`). They do NOT share the user
folder (`%LOCALAPPDATA%\DeadByMapper`: settings, recordings, knowledge): that never goes into git.

## What you are bringing over

- The desktop's installed exe is 2.3.1 (`ec01b38`, 2026-11-11) by the notes; nobody has checked it since.
- `main` is at 4.6.1 (no tag yet: the laptop runs 4.6.0, tag `v4.6.0` = `a9aa146`; the log at the bottom says what
  each push carried). `CHANGELOG.md` says in plain words what came with
  every number; `docs/HANDOFF.md` (newest first) says what was verified and how; `CLAUDE.md` is the manual and its
  state table describes the LAPTOP unless a line says "desktop".
- New since 2.3.1, in the order it matters on the desktop: version numbers and a build stamp; the digest as a worker
  process; a quit that cannot hang; the background recorder; sound cues judged per setup (NONE is published for the
  desktop yet - the app must not say "listening" there); real map outlines for 44 of 47 maps; the "area until a dot is
  earned" display; the Routes page (watch a trial back, place the route with keyframes); the 3-D pane; overlay sizes.

## Before anything (each is a gate, not a note)

1. Read `CLAUDE.md` fully - section 0 (fair play) and the gotchas are binding on both machines.
2. The game is closed: `if tasklist //FO CSV //NH | grep -qi "deadbydaylight-win64"; then echo GAME; exit 9; fi` at
   the START of every command that tests, builds, renders or decodes. Never work around a running game.
3. The owner's app is closed before an install. Ask it to leave by creating
   `%LOCALAPPDATA%\DeadByMapper\quit.request`; a build as old as 2.3.1 may not know that file - then ASK THE OWNER to
   close it. Never kill it.
4. `git status` is clean and `git log origin/main..HEAD` is empty. If the desktop has commits that are not on
   `origin/main`, STOP: say which, and ask the owner. Never force-push, never `git reset --hard`.

## Steps

1. `git fetch --tags origin` then `git merge --ff-only origin/main`.
2. `uv sync --extra windows --group dev`.
3. `uv run python tools/release.py check` - must print `release check: <number> ok`. If it adds "(tag v<number> at
   ...)", the laptop has installed this number already: do NOT run `release.py tag`. If it names no tag, yours is the
   first install of that number: after step 7 run `uv run python tools/release.py tag` and push it with step 10
   (`git push origin main --tags`), so the laptop cannot build other code under the same number.
4. `uv run ruff check .` and the full suite (`uv run pytest -q`; about 15 minutes; thread caps and `--basetemp` as
   in CLAUDE.md section 2). On the laptop: 2363 passed, 2 skipped on `f746d69` (Linux, in WSL: 2330 passed, 35 skipped). A run that ends with exit code 5 and
   no summary was ended by the quit watch, not passed (see the gotchas). Write down what the desktop prints.
5. Back up before the first start of the new exe: copy `%LOCALAPPDATA%\DeadByMapper\settings.json` and the
   `knowledge` folder to a dated folder outside the repo. Say where.
6. Build without installing: `packaging\build.ps1 -SkipTests -NoInstall` (it runs the version check and a smoke
   test in a throw-away folder). `dist\DeadByMapper\DeadByMapper.exe --version` must print the number and a commit.
   The same code keeps the same number on both machines; if `build.ps1` refuses the number, do not edit it - report.
7. Install: `packaging\install.ps1 -Source dist\DeadByMapper`. Start the app from its shortcut and read the first
   line of `%LOCALAPPDATA%\DeadByMapper\logs\deadbymapper.log`: `DeadByMapper <number> (build <commit>, <date>)`.
   The version also stands at the foot of the dashboard's icon rail.
8. The BACKGROUND RECORDER (`scripts\recorder.ps1 install`) is new for the desktop: install it only when the owner
   says yes for that machine. Learn mode follows the owner's `settings.json` (`learn.enabled`); do not change it.
9. The first digest after the update re-extracts every stored session whose learners gained a version (a bill of
   hours on the November data: `trial_timeline` 5-10 min per session). It runs in the worker at idle priority and
   pauses while a trial runs. Check `uv run python tools/learn.py status`; do not start a second digest by hand
   next to the app.
10. Record it: the Desktop row of "Installed where" in `CHANGELOG.md` (number, commit, date and time, HOW it is
    known), a `docs/HANDOFF.md` entry at the top whose title says DESKTOP, commit, `git pull --ff-only`, `git push`.
    If the push is refused, pull (merge) and push again; never force. The laptop reads your entry on its next pull.

## Check on the desktop and write into the hand-over

- 16:9 is meant to be bit-identical to before: map title, generator counter, action labels, own status on one
  real match (the owner plays; read it from the recorded events as CLAUDE.md section 7 describes).
- Capture rate of that match (30 fps is healthy) and the idle CPU of the installed app with the game closed
  (about 4 % of a core on the laptop).
- The turn rate the app starts with (`turn rate:` line in the app log). The desktop's own measurements wandered by
  0 to +10 % between days in November with identical settings; nobody knows why yet.
- Sound: which cues the Learning page says are published for the desktop setup (expected: none until about one
  more trial-hour of hooks).
- Anything that "never fired" on the desktop after the update (a reader with zero events in a whole trial).

## Do not

- Flip a switch that is merged OFF (`hud_reader.PORTRAITS_M21_LIVE`, `trial_timeline.PORTRAITS_M21_FROM`,
  `app.FLOW_TURN_SCALE_ENABLED`, `DROP_CLAMPED_*`, the heading prior) or register a learner that is unregistered.
- Change the laptop's rows, numbers or measurements in the notes; add desktop ones beside them.
- Raise the version for an install of code that already has a number. A number is raised only for changed code, and
  then on ONE machine: say in the hand-over what you changed so the other side pulls before it builds.
- Delete anything in the owner's folder. (On the laptop the owner allowed removing false / failed entries with the
  app closed and a backup first, 2026-12-17; ask before assuming that for the desktop.)
- Copy the laptop's knowledge over the desktop's by yourself. The laptop's folder started as a copy of the
  desktop's November data and has grown since (routes the owner placed, learned spots, 76 laptop trials); whether
  it should replace the desktop's is the owner's decision.

## Open between the machines

- The desktop's row in the version table is from notes, not from the machine.
- The owner's settings on the desktop were written by 2.3.1; newer settings keys take their defaults. Report any
  key the app renamed or reset (`settings.bad.json` appears next to it if the file could not be read).
- The four outlines added in 4.6.0 and Midwich have an unverified scale; the owner's timed wall run (F9 at both
  ends of one long outside wall) can be made on either machine.

## Log (newest first; the laptop's lead adds a row with every push)

| Pushed | Version on `main` | Commit | What the desktop does |
|---|---|---|---|
| 2026-12-20 | 4.6.1 (not installed anywhere yet) | `f746d69` + notes | A session is protected from the digest before its folder exists (`learn_capture.py`); four tests no longer assume Windows; GitHub's Linux job passes again. Nothing extra to do: build what `main` says. |
| 2026-12-20 | 4.6.0 (`v4.6.0` = `a9aa146`) | `d02994a` | Everything above: first sync since 2026-11-11 (591 commits, 26 tags). |
