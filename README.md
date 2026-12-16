# DeadByMapper

A glanceable **live minimap companion for Dead by Daylight** (Windows). Outside a trial it shows a
dashboard: game link, sensor health, calibration, map library. In a trial it shows a small
always-on-top pane:

- **where you are**: a dot with a heading cone; the halo shows how sure it is;
- **where the generators are** and which one to do next (it avoids leaving a 3-gen);
- **where the exit gates are**;
- **how close the killer is**: a ring from the heartbeat (later milestone).

It is built to help you *learn maps*: loops, tile layouts, and generator spacing ("near vs far"
gens is about how close the gens are to each other, the 3-gen, not about the exit gates).

![pane](docs/design/pane.png)

## Status (2026-11-10)
| Works on the real game | Still learning / open |
|---|---|
| The pane appears by itself when a trial loads and reads the **map name** from the intro title | Verified on one recorded survivor trial at 1920x1080, HUD 100 %, English - other setups untested |
| **38 maps** with their real metric outline and a reference schematic under a see-through pane | 9 multi-floor / unsourced maps have no layout; generator spots are learned from play, not known yet |
| Generators left (HUD counter), exit gates powered, your status (hook stages, death), teammates lost | The generator / gates **sounds** need a few trials where generators get done |
| "The killer is near" from the heartbeat audio and the Visual Terror Radius heart | A distance in metres needs one measured walk-in; until then the pane says "near" |
| **Learn mode**: play normally, the app records the trial and teaches itself between trials | The dot's absolute position on real maps (see docs/HANDOFF.md for the current state) |
| `--demo` and `--replay <session>` run the whole pipeline without the game | A fresh exe build with all of the above |

## Learn mode in one paragraph
Flip the dashboard's **Normal | Learn** switch (or start with `--learn`) and play as usual - no
hotkeys, no detours. Each trial is recorded locally (picture, the game's own sound, your gated
inputs), digested in the background between trials into a small knowledge base, and the bulky
recording is pruned. The sensors label each other (the HUD generator counter teaches the generator
sound, the heart on your character teaches the heartbeat sound, ...), so the app measurably improves
with every trial; the dashboard shows what it knows and how well. Nothing is uploaded, and the
game's encrypted log is never touched. Details: [docs/LEARNING.md](docs/LEARNING.md).

## Quick start (Windows 11)
```powershell
cd C:\dev\DeadByMapper
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1     # uv, Python 3.12, deps, tests
uv run python -m deadbymapper --demo                               # see it work without the game
powershell -ExecutionPolicy Bypass -File packaging\build.ps1       # exe + install + Desktop shortcut
```
Play DBD in **Windowed Fullscreen**. Overlays can't draw over exclusive fullscreen; a second monitor
also works.

## Install
- Build and install: `powershell -ExecutionPolicy Bypass -File packaging\build.ps1` (about 2 minutes).
  It runs the tests, builds `dist\DeadByMapper\DeadByMapper.exe`, smoke-tests it, then copies it to
  `%LOCALAPPDATA%\Programs\DeadByMapper` and adds **DeadByMapper** shortcuts to the Desktop and the
  Start Menu. No admin rights needed. Re-run it to update; close DeadByMapper first.
- Reinstall an existing build without rebuilding: `powershell -ExecutionPolicy Bypass -File packaging\install.ps1`.
- Logs and crash reports: `%LOCALAPPDATA%\DeadByMapper\logs\`.
- Uninstall: delete `%LOCALAPPDATA%\Programs\DeadByMapper`, plus the two `DeadByMapper.lnk`
  shortcuts (Desktop, and `%APPDATA%\Microsoft\Windows\Start Menu\Programs`). Your settings and
  recordings stay in `%LOCALAPPDATA%\DeadByMapper` until you delete that folder too.

## Background recorder (records while the app is closed or being rebuilt)
`DeadByMapper.exe --recorder` has no window. **It records even when Learn mode is OFF** (you start it on
purpose), and ONLY while Dead by Daylight runs and the app is closed. It records
your trials exactly like Learn mode (picture with the other players' names blacked out, the game's own
sound only, your game keys and F9 / F10 / F8 / F6 marks, one session per trial, nothing under 5 GB free)
into the normal recordings folder. Start the app and the recorder hands over in about a second (a trial in
progress is split in two sessions; the app records the rest only if its own Learn mode is on); close the
app and the recorder takes over again. It never learns by itself - the app digests its sessions later and
applies its footage budget to them. It reads `settings.json` (capture and audio options) but never writes
it, and records whatever the Learn mode switch there says.
- Install / update / start / stop / status: `powershell -ExecutionPolicy Bypass -File scripts\recorder.ps1 <action>`.
  It runs from its own copy (`%LOCALAPPDATA%\Programs\DeadByMapperRecorder\DeadByMapperRecorder.exe`), so
  rebuilding the app never blocks it. `update` after a build: stop, copy, start again.
- Stop is a request file (`%LOCALAPPDATA%\DeadByMapper\recorder.stop`): a clean exit, never a kill.
- What it is doing: `recorder.ps1 status`, `%LOCALAPPDATA%\DeadByMapper\recorder.status.json`, its log
  `logs\recorder.log`, and one line in the app's log at every app start (`background recorder: ...`).
- It never deletes anything: above your footage budget + 10 GB it pauses until the app has tidied up.
- No autostart, service, scheduled task or registry entry: after a sign-out or reboot, start it again.

## Fair play (read docs/FAIR_PLAY.md)
DeadByMapper only observes what you already perceive:
- your screen;
- the audio you hear;
- your own keyboard and mouse (gated so it never records keys typed in other apps);
- the settings file the game writes (resolution, HUD scale, field of view).

The game encrypts its log file; DeadByMapper does not read or decrypt it.

It never:
- reads or writes game memory, injects code, hooks DirectX or sniffs packets;
- automates input;
- shows anything you couldn't perceive yourself.

That is the same pattern as tolerated overlay tools. It is still third-party software, and Behaviour
Interactive alone decides what counts as an unfair advantage, so **use it at your own risk**. It
works best as a learning tool in custom games and Kill Your Friends.

## For developers and AI agents
- `CLAUDE.md`: the operating manual (rules, commands, lanes, gotchas).
- `docs/AGENT_KICKOFF_PROMPT.md`: the prompt for the lead agent.
- `docs/`:
  - ARCHITECTURE, LOCALIZATION, MAP_SPEC, MAP_DETECTION, UI_DESIGN, AUDIO_HEARTBEAT;
  - ROADMAP, TESTING, DATA_COLLECTION, HANDOFF, DECISIONS;
  - RESEARCH, FAIR_PLAY;
  - `adr/`.
- `.claude/agents/`: nine specialist subagents (Opus, high effort), one per lane.

```
src/deadbymapper/   core · config · gamelink · capture · input · perception · audio · localization · world · recording · sim · ui
data/               maps (47 stubs + Test Arena) · game facts (speeds, terror radius, keybinds, rules) · schemas
tools/              bench_localization · validate_maps · gen_map_stubs · gen_schemas · log_probe · recording_info · make_icon
packaging/ scripts/ tests/ docs/
```

Proprietary - Goob Entertainment Co. Dead by Daylight is a trademark of Behaviour Interactive Inc.
This project is not affiliated with or endorsed by Behaviour Interactive.
