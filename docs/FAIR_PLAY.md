# Fair play, anti-cheat and data policy (BINDING for every contributor and agent)

DeadByMapper exists to help one player **learn** maps, loops and generator macro. It must never become
a cheat. Two reasons: it is the right thing to do, and the user's account depends on it (BHVR bans
third-party tools that grant an unintended unfair advantage; Easy Anti-Cheat bans tools that touch the
game process).

## The test for every feature
> Could the player get this information themselves, right now, from their own screen, their own
> ears, their own hands, or public knowledge - and write it on a notepad?
If yes, DeadByMapper may *organise and visualise* it. If no, it is out of scope, full stop.

| Feature | Where the information comes from | Verdict |
|---|---|---|
| Possible generator / gate / hatch spots | Public map knowledge (wiki, guides), authored by the user | OK |
| Map name | Shown on screen at trial start and in the pause menu | OK |
| Your position | Dead reckoning from YOUR inputs + YOUR screen + public map layout | OK |
| Generators you saw/repaired, gen counter | Your HUD and your own actions | OK |
| Completed vs regressing gens (future) | Only gens currently or previously visible on your screen | OK |
| Exit gate found (future) | Gates you saw or touched | OK |
| Killer distance ring | Heartbeat / terror-radius layers you hear (BHVR ships a visual version) | OK - band only, no direction |
| Tiles, pallets, windows (future) | Objects visible on your screen, remembered | OK |
| Killer position / direction / identity before reveal | Not perceivable | **FORBIDDEN** |
| Other survivors' positions (no aura) | Not perceivable | **FORBIDDEN** |
| Hidden auras, totem/hex locations you have not seen | Not perceivable | **FORBIDDEN** |
| Lobby log parsing for killer/perks/add-ons | Not perceivable before the trial | **FORBIDDEN** |
| Auto skill checks, macros, auto-wiggle, input automation | Synthesised input | **FORBIDDEN** |

## Allowed techniques
- Screen capture via Windows.Graphics.Capture or DXGI Desktop Duplication (what OBS/Discord use).
- Audio via WASAPI loopback (process-specific preferred).
- Raw Input registration with RIDEV_INPUTSINK on our own window (observe only).
- Reading the game's `.ini` files with shared read access (display, HUD scale, FOV, sensitivity).
- `DeadByDaylight.log`: current builds ENCRYPT it (measured 2026-11-09 on 10.2.2: 8.0 bits/byte, no
  text). That is BHVR's deliberate protection: **we never decrypt, brute-force or otherwise work
  around it** (BLOCK in review). The log tail only notices "not text", publishes nothing and reports
  `disabled`. A plain-text log (older/other builds) may be read with shared access, lobby rules still apply.
- Our own windows (always-on-top, click-through) drawn by our own process.
- App hotkeys (F7 show / hide the minimap, F9 generator / F10 exit gate / F8 note / F6 "I am changing
  floor", the last on the owner's request of 2026-12-14) observed from the same
  gated Raw Input stream: never consumed, never blocked, only while the game is foreground; choose keys the
  game does not use. F7 changes only what DeadByMapper's own window shows (it is a shortcut to the
  Auto / On / Off switch) and was added on the user's explicit request (2026-11-10, docs/DECISIONS.md).
  The observed key set is pinned by `tests/test_input_privacy.py`
  (`test_the_observed_key_set_is_exactly_the_documented_one`): a new key fails that test until the
  user's OK is on record.

## Forbidden techniques (BLOCK in review)
OpenProcess with VM rights, ReadProcessMemory/WriteProcessMemory, pymem/Frida/Cheat-Engine-style
scanning, decrypting the game's encrypted log or any other protected game file, DLL injection,
SetWindowsHookEx into the game, D3D/DXGI Present hooks, ReShade-style shader
injection, packet capture/decryption, editing game files (pak, ini, saves), SendInput/keybd_event/
mouse_event or any input synthesis, attaching debuggers, reading GPU memory of the game, or anything
that tries to hide from anti-cheat. Also no telemetry or network calls without the user's explicit OK.

## Honesty about risk
Passive observation is the pattern used by tolerated tools (crosshair overlays, hook counters, map
overlay apps). It is still third-party software, and BHVR alone decides what counts as an unfair
advantage. The README tells the user this plainly; features stay inside the table above; the
fair-play-reviewer agent blocks anything outside it.

## Data, copyright and privacy
- Do not bundle or commit third-party images (community map art, wiki images, game textures/icons).
  Personal reference images live in `%LOCALAPPDATA%\DeadByMapper\overlays\` and are referenced by
  file name only.
- Committed map data = coordinates the user authored or measured, or numbers DERIVED from public
  sources (e.g. a map's outline traced from the wiki's tile-layout diagram), always labelled as
  such in `notes`/`sources`, with `overlay.calibrated: false` until checked in game.
- Session recordings contain the user's screen and audio. They stay local and git-ignored; tests may
  only include small cropped fixtures the user explicitly approved.
- **Learn mode** (docs/LEARNING.md) stores what normal mode merely observes: picture, game audio and
  gated inputs of the player's own trials, in `%LOCALAPPDATA%\DeadByMapper\recordings`. Sound is
  stored ONLY from the game's own audio stream (process loopback); if Windows falls back to
  device loopback - every app's audio, voice chat included - the recorder refuses it. The in-trial
  column of other players' names is blacked out in stored video. Text read from the screen is never
  stored as read: the map title is recorded as the map's own name from the map list, action labels
  as whitelisted phrases. The digest keeps small evidence in
  `...\knowledge` (timestamps, numbers, and short raw GAME-audio snippets: a few seconds around each
  cue plus up to 3 minutes of in-trial background per session as counter-examples; small pictures, about
  one a second, of the player's own trial only - never a lobby, scoreboard, menu or spectated player, the
  name column blacked out again) and prunes the raw media. Nothing is uploaded; no game art or audio is committed.
- **The background recorder** (`DeadByMapper.exe --recorder`, `background_recorder.py`) records like
  Learn mode **even when the Learn mode switch is OFF** - it is a separate program the owner starts on
  purpose with `scripts\recorder.ps1 start`. It records ONLY while Dead by Daylight runs and the app is
  closed (it hands over to the app when the app starts), with the SAME masks and gates as Learn mode:
  the name column blacked out in stored video, sound only from the game's own process loopback, input
  only through `InputGate` (game keys and the app's hotkeys, only while the game window is in front).
  It never digests, never writes settings or the HUD calibration, never deletes anything, and pauses
  by itself when the recordings folder is over the footage budget + 10 GB. Stop it with
  `scripts\recorder.ps1 stop` (a request file, a clean exit); `recorder.ps1 status` says whether it runs.
- **Reference overheads from the web**: `tools/fetch_overlays.py` is the only network code in the
  repo. It runs only when the user invokes it, downloads community overhead images listed in
  `data/overlays/sources.json` into the user's personal overlays folder, sends nothing about the
  user, and respects each site's terms. The app itself never touches the network.
- **Not a keylogger.** Raw Input with INPUTSINK sees input system-wide, so `input/privacy.py`
  (`InputGate`) drops everything at the source except the keys the app needs
  (`KeyMap.allowed_vks()`: bound game actions + app hotkeys), and only while the DBD window is the
  foreground window. Mouse deltas are gated the same way. Never widen this without the user's OK.
- Other players' names on screen must never be stored by perception code (crop ROIs exclude them;
  OCR never runs on name plates).

## Review checklist (fair-play-reviewer)
- [ ] No forbidden API or package added (grep: OpenProcess, ReadProcessMemory, pymem, frida,
      SetWindowsHookEx, SendInput, keybd_event, mouse_event, CreateRemoteThread, VirtualAllocEx).
- [ ] Every new on-screen element maps to a row marked OK above.
- [ ] No new network access, no telemetry.
- [ ] Input gate intact: only `KeyMap.allowed_vks()`, only while DBD is foreground (tests/test_input_privacy.py).
- [ ] Recordings/overlays stay out of git; fixtures approved.
