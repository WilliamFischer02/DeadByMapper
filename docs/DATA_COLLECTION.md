# Data collection - how the user feeds the agents ground truth

Agents can't run Dead by Daylight. The user can. Every session the user records serves several
lanes at once, so batch your asks.

## The default ask since 2026-11-09: "play a normal trial in learn mode"
The user's rule: collecting data may cause **at most minimal deviation from normal play** - no
perimeter walks, no hotkeys, no calibration rituals in a public match, nothing that irritates
teammates. Learn mode (docs/LEARNING.md) is built for that:

```
uv run python -m deadbymapper --learn      # or the dashboard's Normal | Learn switch
```
- It records the game picture (1280 px, 15 fps), the game's own audio and the gated inputs, one
  session per trial, into `%LOCALAPPDATA%\DeadByMapper\recordings\<stamp>\`.
- The player does nothing special. Closing the dashboard (X) finalises the open session.
- Sensors label each other afterwards (HUD counter -> generator sound, visual heart -> heartbeat,
  intro title -> map), so most ground truth needs no human at all.
- What a developer still asks for is a KIND of trial, never a ritual: "a trial where generators get
  done", "an escape through a gate", "a different map", "a killer trial".
- Look inside a session: `tools/session_media.py`, `tools/perception_probe.py`,
  `tools/audio_replay_eval.py`; replay it through the whole app:
  `python -m deadbymapper --replay <session> --replay-auto`.
- Ground truth typed in by a person goes to `knowledge/labels/<session>.<owner>.json`
  (`learning/labels.py`), never into the repo.

The scripted sessions below predate learn mode. They are still valid for custom games,
where rituals bother nobody (S3's walk-in is the only way to calibrate heartbeat DISTANCE tiers).

**What a Custom Game can and cannot do (the owner, 2026-12-14):** bots fill the other three SURVIVOR
slots; **there is no bot killer** - the lobby offers no such option. A Custom Game played as survivor
therefore needs a second person as the killer (a friend, "KYF"). Alone, the choices are a public match
(S9 - the default from now on) or playing the killer against survivor bots, which shows the killer HUD the
app has never seen and measures the KILLER's turn rate, not the survivor's. Every script below that says
"Custom Game" means "with a friend as killer"; none of them is required - S9 replaces S6 and S8, and the
turn rate is learned from ordinary play (the laptop's was, from two public trials).

## Recording a session
```
uv run python -m deadbymapper --record          # dev
"%LOCALAPPDATA%\Programs\DeadByMapper\DeadByMapper.exe" --record   # installed exe
```
- Sessions are written to `%LOCALAPPDATA%\DeadByMapper\recordings\<YYYY-MM-DD_HHMMSS>\`. They
  contain `meta.json`, `events.jsonl` and (M3+) an optional downscaled `frames.mp4` plus
  `frames.idx`.
- Learn mode keeps trials, not menus: a few minutes of 1 fps picture before a trial loads, nothing of a
  session in which no trial was played (docs/LEARNING.md, "Menus cost (almost) nothing"). To keep a
  session no matter what, put an empty file named `keep` into its folder.
- Recordings are **private and local**:
  - they are never committed (git-ignored);
  - they are never uploaded;
  - they are deleted whenever the user wants.
- Only gated input is recorded: movement/action keys and app hotkeys (F7 minimap, F6/F8/F9/F10 marks), and only while DBD is
  foreground (docs/FAIR_PLAY.md, "Not a keylogger").
- First look at a session:
  `uv run python tools/recording_info.py <session> --marks`.

## Hotkeys (observe-only; the key still reaches the game)
| Key | Mark | Use it when |
|---|---|---|
| **F9** | `generator` | you start repairing a generator (also gives the localizer a fix) |
| **F10** | `exit_gate` | you are at an exit gate switch |
| **F8** | `note` | anything worth a look later: "dot is wrong now", "chase starts", "killer at 20 m" |
| **F6** | `floor_change` | you are changing floor: press it ON the staircase (or as you drop). Maps with two floors only. A label for now - it teaches where the stairs are and when the floor changed; the app does not track the floor yet |

## Standard scripts (copy, adjust, and send the user ONE script per session)

**S1 - Sensor smoke test (M1, 3 min)**

1. Start DBD in **Windowed Fullscreen**. Run `--record`.
2. Main menu: wait 10 s. Open a custom game (or KYF) with bots on any map.
3. In the trial:
   - walk, sprint and crouch for 60 s;
   - spin slowly 360 degrees twice;
   - alt-tab out and back once;
   - press F9 at 2 generators while repairing for a few seconds;
   - open and close the pause menu once.
4. Leave the match and quit DBD. Tell us the session folder name, the map, and your mouse DPI and
   in-game sensitivity.

**S2 - Map identification + states (M3, ~15 min)**

Do 3 short custom games on 3 different maps. In each one:
- watch the intro until the map name shows;
- open the pause menu once (it shows the map name);
- F9 at every generator you touch;
- F10 at an exit gate if you get there.

Also copy `%LOCALAPPDATA%\DeadByDaylight\Saved\Logs\DeadByDaylight.log` after each game, because
DBD starts a NEW log every launch.

**S3 - Heartbeat calibration (M6, KYF with a friend, or bots if they approach)**

Survivor stands still. The killer walks straight in from about 40 m and stops for 10 s at 30, 20
and 10 m. Press F8 at each stop and say the distance out loud (for your own notes). Then do one
chase with F8 at its start and end.

**S4 - Map verification (M4, per map)**

Custom game on the map:
- touch every generator spot you can find (F9 at each);
- visit both gates (F10);
- walk the outer border once.

The editor overlays the marks on the authored map.

**S5 - Localization tuning (M5)**

Normal play, recorded, on verified maps. Press F8 whenever the dot is visibly wrong.

**S6 - First recording at a new resolution / aspect ratio (~3 min, Custom Game with a friend as killer; DONE for 2560x1600 by two public trials)**

One short session that shows every screen the HUD readers need, so the layout question
(docs/MAP_DETECTION.md "Other aspect ratios") is answered in one look.

Before: DBD in **Windowed Fullscreen** at the resolution you play at, HUD scale and UI scale 100, language
English (write down anything you changed). Only one DeadByMapper running.

1. Start recording with the whole menu trail kept:
   `uv run python -m deadbymapper --learn --record` (installed exe: `DeadByMapper.exe --learn --record`).
   `--record` matters: a session the app could not find a trial in is otherwise deleted after its digest,
   and at a new aspect ratio an older build may well not find it.
2. **Main menu**: stay 10 s on the screen with the big PLAY button. Do not move the mouse over it.
3. Open **Custom Game**, survivor side, bots, any map. In the **lobby** wait 10 s with READY / START
   visible, then start.
4. **Loading screen** and **intro**: touch nothing; let the map title in the bottom-left fade in and out
   (about 8 s).
5. In the trial (60-90 s):
   - stand still for 10 s right after the intro (HUD with the generator counter, portraits, perks);
   - walk to the nearest generator and **repair it for 10 s** (the REPAIR label above the progress bar);
   - press **Esc** once, stay 5 s on the menu, close it;
   - FOV check (the open question of perception's hfov, ~30 s): stand still facing a generator or a
     wall with detail, 5 s; Esc -> Settings -> Graphics -> Field of View to **103**, back, 5 s without
     moving the mouse; set it to **87**, back, 5 s; then set your usual value again (if the setting
     cannot be changed during a trial, skip this and record the two turn sessions at 87 and 103 you
     planned anyway - say which is which);
   - (optional) one slow full camera circle, about 4 s.
6. Leave the trial (Esc -> Leave Game) and wait 10 s on the **end
   screen** (MATCH RESULT / CONTINUE). Back to the main menu, wait 5 s, close the dashboard (X).
7. Put an empty file named `keep` into the new session folder
   (`%LOCALAPPDATA%\DeadByMapper\recordings\<stamp>\keep`) so the digest never prunes its picture.
8. Tell us the folder name, the resolution, HUD / UI scale, the FOV you play at, and
   `HUDConstrainedAspectRatio` from `GameUserSettings.ini`.

What we run on it (outputs go outside the repo; the PNGs contain game frames. The in-trial name column is
blacked out under every candidate layout, but lobby and tally screens show names in places no region
covers - hence bots only, and the PNGs stay on this PC):
```
uv run python tools/hud_probe.py <session> --out <dir>              # one PNG per screen kind, one panel per model
uv run python tools/hud_probe.py <session> --out <dir> --at 41,95   # chosen seconds
uv run python tools/perception_probe.py <session>                   # the whole timeline + "HUD layout ..." line
```
`hud_probe` prints the layout the classifier decides over the whole session and, per model, how many
picked frames read (perks, loading bar, gen digit, words, title). A model is believed when its boxes sit
on the elements in the PNGs AND it is the one the classifier decided; if none fits, calibrate the
regions by hand into `calibration/hud_2560x1600_100.json` (`regions`, client fractions - they win).
The FOV step: if the generator's width in pixels differs by ~1.3x between FOV 87 and 103, the key DOES
change the survivor camera (tan 51.5 / tan 43.5 = 1.32); if it stays, it does not.

**S7 - Mouse turn-rate calibration (any PC you play on, ~6 min, Custom Game with a friend as killer who stays away)**

Why: the app learns degrees-per-mouse-count from play, but three clean measurements differ by up to
11 % and nobody knows why (docs/research/2026-12-14/4_mouse_sensitivity.md: Unreal's mouse smoothing is
the leading explanation, the FOV setting and the frame cap are the others). This one recording tells
them apart. Do it once per PC.

Before: write down your mouse **DPI**, its **polling rate** (125 / 500 / 1000 Hz ...) and whether the
mouse software has acceleration on. Windows "Enhance pointer precision" does not matter (the app reads
raw counts). Start `uv run python -m deadbymapper --learn --record`.

In the trial, stand in an open place with distinct scenery all around (not against a wall), healthy,
and do not walk during a block. Each block starts with **F9**:

1. **F9**, then 40 s of slow, even looking around, then **2 slow full turns to the right** (about 5 s
   each) and **2 fast full turns to the right** (under 1 s each). End each turn looking at the same
   object you started on.
2. **F9**, then 40 s of fast flicks left and right as in a chase, then 2 slow and 2 fast full turns to
   the **left**.
3. Esc -> Settings -> Graphics -> **Field of View 103** (or 87 if you play at 103). **F9**, 2 slow + 2
   fast full turns to the right. Set your usual FOV again.
4. Esc -> Settings -> Graphics -> **FPS limit 30**. **F9**, 2 slow + 2 fast full turns to the right. Set
   your usual limit again.
5. Leave the trial, wait on the end screen, close the dashboard. Put an empty `keep` file into the session
   folder. Tell us the folder name, DPI, polling rate, and your usual FOV / FPS limit.

What it decides: slow and fast turns agreeing -> smoothing is not the cause; block 3 against block 1 ->
whether the FOV key changes the survivor's turn rate (and with it how a value learned on one PC carries
to the other); block 4 -> whether the frame cap does. The app never writes the game's files: if smoothing
turns out to matter, switching it off in `Input.ini` is your own decision and your own edit.

**S8 - Two learn trials on ONE map, then place the routes (the strongest lever for the dot)**

Real maps have an outline and a reference layout but no generator or hook spots: those are learned from
YOUR trials, and only from trials whose route has been placed on the map. Play two or three learn-mode
trials on the same map (a Custom Game with a friend as killer lets you choose it; in public matches it
takes as many matches as the game needs to give you one map twice - S9), repair at least three generators in each, open
a gate if you can. Afterwards: dashboard -> **Routes** -> pick the trial -> drag / rotate the route until
the generators you repaired sit where you remember them -> save. Ten minutes of this does more for
positioning than any amount of tuning: each placed trial becomes learned generator spots, and every later
trial on that map locks onto them.

**S9 - A public match that teaches the map (no Custom Game needed; any map the game gives you)**

Why: S6-S8 ask for a Custom Game, and the owner could not start one (2026-12-14). Everything below works
in a normal public match. You cannot choose the map there, so it takes more matches until one map has
been seen twice - but every marked trial counts, and the marks are what the localizer and the offline
placement feed on (docs/LOCALIZATION.md "Round 5").

Before: **Learn mode on** (dashboard -> Learning -> On; saved, so once is enough - with the installed exe
nothing is recorded or learned while it is off). DBD in Windowed Fullscreen. Only one DeadByMapper running.

In the trial:
1. **F9 at every generator you touch**, pressed while you stand at it (best: while the REPAIR label is
   up). Press F9 **again whenever you come back to the same generator**: two presses at one generator
   close a loop, and a closed loop is what measures the mouse turn rate and pulls the route straight
   (two such returns measured the laptop at 0.131 deg/count when the carried value said 0.106).
2. **F10 only while you stand at an exit-gate switch** (at the lever, powered or not) - never from a
   distance. The app reads an F10 as "I am at the outer wall, here". If you get to both gates, mark both:
   two wall points fix rotation and position together.
3. **F8** whenever the pane is visibly wrong (an area on the wrong side, a dot in the wrong place).
4. Each press answers with a pill over the map for 2 s ("Generator noted" / "Exit gate noted" / "Moment
   noted") and a tally in the pane's footer. No pill = the press was not seen; tell us.
5. After the match stay 10 s on the result screen. Tell us the map(s) and, for each F10, whether you stood
   at the switch.

What it yields today: the marks are finds on the pane and evidence for the localizer in that trial; the
digest measures the turn rate from the returns. What it does NOT yield yet: a placed route by itself -
one marked trial on Thompson House still fits four ways (top family 0.24). Placing a route by hand (S8,
dashboard -> Routes) or a second marked trial on the same map is what makes it unique.

## What agents do with a session
1. Run `recording_info.py`. Check durations, states, marks and maps.
2. Replay through the pipeline:
   `uv run python -m deadbymapper --replay <session>` (UI), or a test harness with `ManualClock`.
3. Turn small, approved crops into test fixtures. Ask the user first and never include other
   players' names. Every other analysis stays local.
4. Report numbers back in the lane report, then update HANDOFF.md.
