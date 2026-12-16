# R2 - Pallets, vaults, stairs, basement: what the screen shows, and offline detectors (lane m12/places)

Owner's request (2026-12-14): mark where the PLAYER dropped a pallet or slid over a dropped pallet; detect and mark
stairwells; mark the basement (main building or killer shack, differs per trial; walked down or carried down).

Data: the owner's 26 recorded sessions that hold a trial (13 desktop 1920x1080 from 2026-11-09..12, 13 laptop
2560x1600 from 2026-12-14), 4.94 trial-hours, read only. Frames were looked at in a scratch folder; none are in git.
Every OCR read went through `TextSpotter` (whitelisted phrases only, the name column blacked out). The player's
presses of the vault / pallet key (space) come from the recorded, gated Raw Input.

"MEASURED" = counted by a script on the recordings. "EYE" = I looked at the frames. "UNVERIFIED" = inference.

## 1. What is on screen, frame by frame

### 1.1 Pallet drop (the player's own)
EYE, e.g. 2026-11-09_225642 at 2894.2 s, 2026-11-11_172957 at 558.2 s:
1. Next to a standing pallet the context prompt under the progress bar reads `[SPACE] PULL DOWN` (region
   `interaction_prompt`). It is there only while the player is close enough to act.
2. The player presses space. The prompt disappears at once.
3. 0.25-0.5 s later the pallet visibly falls beside the player.
4. 0.3-3.0 s after the press (median 0.7 s; MEASURED on the 29 drops confirmed by prompt and feed) a score line appears in the top-right score
   feed: `PALLET DROP` (+200). If the pallet hit the killer, the line is `KILLER STUN` (often with `BOLD`)
   instead (2026-11-09_222643 at 552.3; 6 of 44 drops).
5. ~1.0-1.5 s after the press the prompt at the same place now reads `[SPACE] VAULT`: the pallet lies there.
   MEASURED: 23 of 30 feed-confirmed pull-down presses showed VAULT (and no PULL DOWN) in a 3 Hz read 0.85-1.75 s
   later; when the press came too early the
   prompt still read PULL DOWN (2026-12-14_194422 263.1, 2026-12-14_223818 871.3); when the player was hit first
   there was no prompt at all (2026-12-14_225434 452.8).

### 1.2 Vault over a dropped pallet / a window
EYE, e.g. 2026-11-09_225642 3663.0 (window) and 2026-12-14_205553 241.3 (pallet):
1. At a window, low wall or dropped pallet the prompt reads `[SPACE] VAULT`, or `[SPACE] FAST-VAULT` while
   sprinting (2026-11-09_225642 3663.0-3663.1; `normalise()` turns it into FAST VAULT).
2. Press -> the vault animation (0.6-1.2 s), camera follows the character over.
3. A FAST vault scores `VAULT` (+100) in the feed when the vault ends: 0.4-3.7 s after the press (MEASURED on 25
   prompt+feed vaults; median 1.9 s). A slow vault has no score line.
4. The prompt text is the SAME for a window and a pallet: nothing in the HUD says which object it was.
   One vault the game scores as VAULT is neither: dropping down a catwalk hole in The Underground Complex
   (2026-12-14_205553 434.4) - a one-way vault point.

### 1.3 Basement
EYE, three times in 26 sessions:
- 2026-11-11_172957 (Midwich): down the stairs 154.5-157.5 (after an Esc menu at 151-153), red-lit basement
  157-160, up the stairs 161-163 and 166-171; `BASEMENT TIME` (+33) read first at 166.45, again until 169.1.
- 2026-11-09_222643: into a wooden building ~700, down the stairs 701-703, basement 704-710 (the player unhooked a
  teammate: HOOK RESCUE 707.6), up the stairs 709-712, outside 714; `TIME` at 715.3, `BASEMENT TIME` 717.3-719.3.
- 2026-12-14_202803: into the log shack 340, down the stairs 341-343, basement 344-350 (unhook 345-348), up 351-353,
  outside 354; `BASEMENT TIME` 355.6-358.2.

So the line came each time the player LEFT the basement on foot, 0-4 s after the top of the stairs (3 of 3), with or
without an unhook down there. Its rule beyond that is UNVERIFIED (minimum time inside? also after leaving carried?).

### 1.4 Stairs
EYE: walking down a staircase the whole scene above the character slides UP in the picture while the mouse does
not pitch (vertical shift of the upper band minus the mouse's pitch contribution: -30..-54 px/s at 320 px width);
walking up it slides down, but weaker (+15..+30 px/s, intermittent) because walking forward also expands the upper
band and cancels part of it. Labelled traversals: 2026-11-11_172957 down 154.5-157.5, up 161-163, 166-171,
656-657.5, 658.5-660; 2026-12-14_205553 down 168-175, up 269-272, 430-433, a drop through a catwalk hole at 435.
No text, icon or HUD element marks stairs or a floor change.

## 2. Exact strings (verified, now in `data/game/prompts.en.json`)

| String | Where | First verified on (session, s) | Seen (MEASURED) |
|---|---|---|---|
| `PULL DOWN` (prompt `[SPACE] PULL DOWN`) | `interaction_prompt` | 2026-11-09_225642 2894.25; 2026-11-11_172957 558.2; 2026-12-14_205553 402.5 | read before 50 of 1288 space presses |
| `VAULT` (prompt `[SPACE] VAULT`) | `interaction_prompt` | 2026-11-10_165507 197.4; 2026-11-11_172957 559.2; 2026-12-14_201801 536.6 | before 66 presses |
| `FAST-VAULT` (prompt) | `interaction_prompt` | 2026-11-09_225642 3663.0 | before 18 presses |
| `PALLET DROP` | `score_feed` (new region) | 2026-11-09_225642 2894.7-2897.4; 2026-11-11_172957 558.6-561.9 | 44 drops |
| `KILLER STUN` | `score_feed` | 2026-11-09_222643 552.3-555.3 | 6 pallet stuns; also a carried player wiggling free (2026-12-14_225434 342) - so a stun alone is no pallet |
| `VAULT` | `score_feed` | 2026-11-09_225642 3665.3-3666.8; 2026-11-11_172957 568.6-570.6 | 39 scored vaults |
| `BASEMENT TIME` | `score_feed` | 2026-11-09_222643 717.3-719.3; 2026-11-11_172957 166.5-169.1 | 3 |

Other prompts read at space presses (not used): `HIDE` 9, `EXIT` (locker) 7, `HEAL SELF` 5 (a medkit's offer - it
shows in the action-label row), `REPAIR` 1. 651 of the 1288 presses came while an action label showed (skill
checks, wiggling): those are never a pallet or a vault - except that HEAL SELF can sit next to PULL DOWN
(2026-12-14_194422 268.6).

New region `score_feed` (`hud_regions.default.json`): x 0.74, y 0.04, w 0.24, h 0.30, anchor top_right, scope hud;
at 16:10 it is placed by the trial "box" layout (that is how the 13 laptop sessions were read). Pinned pixel boxes
added to `tests/test_hud_aspect.py`. The feed lines I saw carry no player names; the reader returns whitelisted
phrases only either way.

## 3. Counts, and what never occurs

- 26 sessions, 4.94 trial-hours, 1288 space presses (651 busy). Detected (after the rules were settled): 44 own
  pallet drops, 70 vaults, 3 basement exits.
- Never seen: a pallet drop by the player WITHOUT a press of space (every drop and vault needs the key - the press
  log is a complete superset, which is how recall was measured); `PALLET DROP` for a teammate's pallet (the feed is
  the player's own score); a `BASEMENT TIME` line while carried, while hooked, or on entering (0 of 41 own-hook
  onsets is followed by one; I could not tell from the 41 hook frames whether any hook was in a basement); any
  HUD text for stairs or floors; a window/pallet word in the vault prompt.
- Not seen at all in the recordings (so nothing is claimed): the killer HUD, other languages, other HUD scales,
  a vault prompt for a killer-broken pallet.

## 4. Detectors (`src/deadbymapper/perception/player_acts.py`; offline here, wired live in section 6)

Inputs: score-feed reads at 3 Hz (`FeedSample`), and per space press the prompt read in the frames 0-0.9 s before
it plus, after a PULL DOWN press, two more reads at +1.0 / +1.6 s (`PressRead`). `ActReader` does the reading
(through `TextSpotter`); `detect_acts()` is the pure rule set:

- `pallet_dropped`: PULL DOWN press + `PALLET DROP` / `KILLER STUN` within 2.5 s (conf 0.95, detail "stun" when
  stunned); PULL DOWN press + no line, but VAULT and no longer PULL DOWN offered afterwards (0.85); a PALLET DROP
  line without a confirmed press, timed by the last press <= 3 s before it (0.8). A lone `DROP` read confirms a
  PULL DOWN press (OCR loses PALLET now and then) but is never a drop by itself: the challenge tracker under the
  feed reads "DROP 1 PALLET(S) WHILE IN CHASE" (seen 2026-12-14_164517 339.0). Mashing through the drop is one
  drop.
- `vaulted`: VAULT / FAST VAULT press (0.9; "fast" when a VAULT line follows within 4 s); a VAULT line without such
  a press (0.75, timed by the last press <= 3 s before, else 1.4 s before the line).
- `basement`: each `BASEMENT TIME` onset (0.9).

### 4.1 Accuracy
Held out: 9 of 26 sessions (2026-11-10_165507, 2026-11-10_231840, 2026-11-11_174648, 2026-11-12_222953,
2026-12-14_194422, 2026-12-14_201801, 2026-12-14_205553, 2026-12-14_213709, 2026-12-14_225434; 1.62 trial-hours).
EVERY non-busy press group there was eye-labelled (5 frames from -0.5 to +1.6 s), so recall counts all acts.
Matching tolerance 1 s; 5 presses I could not judge are left out of both columns.

| | First rules (before looking at held-out errors) | Final rules (tuned partly on these errors - in-sample) |
|---|---|---|
| Pallet dropped | precision 14/14, recall 14/16 | precision 16/16, recall 16/16 |
| Vaulted | precision 25/25, recall 25/33 | precision 25/25, recall 25/33 |
| False alarms per trial-hour (held out, whole trials) | 0 | 0 |

The two drops the first rules missed: a feed read as `DROP` only (201801 531.1) and a drop that never got a score
line (205553 402.5) - the two fixes in the final rules. The 8 missed vaults are slow vaults with no score line and
no prompt read before the press (the key went down before the prompt appeared, or the frames before the press did
not show it); reading the prompt while the key is held is untested.

Non-held-out sessions (17, 3.32 trial-hours), every detection eye-checked: pallet dropped 27/27 correct (one, 2026-11-11_180136
638.1, is timed at a vault press 3 s before the actual drop next to it); vaulted 40 correct, 1 unsure, 1 false
(2026-11-10_155752 276.9: a VAULT line with no press, nothing visible) of 42. The +1.0 / +1.6 s re-read found one
drop the feed missed there (2026-11-11_004523 246.6, eye-confirmed). False alarms: 1 (+1 unsure) in 3.32 trial-hours.

Basement: 3 lines, 3 real exits (EYE); recall unknown (no independent basement detector).

Cost: a score-feed read is ~12 ms median (WinRT, MEASURED on 5 frames x 4), so 3 Hz is ~3.5 % of one core -
a third of the perception budget. Prompt reads are ~1.5 ms and happen only around presses. Before wiring: try 2 Hz
(the lines stay ~2-4 s) and read the feed only in a trial.

### 4.2 Pallet vault vs window vault - not good enough
- Vertical motion of the upper band (the camera rises over a window, less over a pallet): range of the integrated
  vertical shift -0.3..+2 s, 11 window vaults vs 22 pallet vaults (held-out, eye-labelled): AUC 0.76. Not usable.
- The player's own drop shortly before: "a vault <= 25 s after one's own drop is over that pallet" says pallet for
  22/22 pallet vaults and for 3/11 window vaults (pallet precision 22/25; the 25 s was chosen looking at these
  data). With a breadcrumb distance test (vault within ~3 m of the drop marker) it would likely tighten - UNVERIFIED,
  needs the live track.
- Verdict: publish `vaulted` with the object unknown; a "pallet likely" hint only from one's own drop nearby.
  Pallets the killer broke, pallets a teammate dropped out of view: unknown, stay unknown.

### 4.3 Stairs - not good enough, not shipped
Vertical shift of the band above the character (phase correlation, rows 8-36 %, cols 13-80 % at 320 px) minus the
mouse pitch (gain fit per session by least squares: -0.074 .. -0.200 px/count - it differs per session). On the two
eye-labelled sessions (22 down / 44 up / 1970 other moving samples): per-sample AUC down 0.95, up 0.73. A rolling
median baseline does not help (8 s: 0.72 / 0.68; 20 s: 0.94 / 0.72). A segment rule (|rate| > 20 px/s for 1 s)
on the four stair sessions gave 8 segments: 4 real staircases (3 down, 1 up), 1 drop through a catwalk hole (a real
descent), 1 unclear (2026-12-14_200702 317), 1 false (2026-11-11_172957 911, a flat room), 1 not checked; it found 2
of 2 labelled descents and 0 of 6 labelled ascents. Descents could become a weak "went down here" hint; ascents are
not detectable this way. Scripts stay in the lane scratch folder; nothing is registered.

## 5. Proposed event (lead's decision; `core/events.py` is the lead's)

```python
@dataclass(frozen=True, slots=True)
class PlaceObserved(Event):
    """The player did something at a fixed object (seen on their own screen)."""
    kind: str = ""           # "pallet_dropped" | "vaulted" | "basement_exit"  (later maybe "stairs_down")
    detail: str = ""         # pallet: "stun" | ""; vault: "fast" | "" , plus "pallet_likely" when own drop <= 25 s before
    t_act_ns: int = 0        # when the act happened at the player's position (the press; else estimated)
    confidence: float = 0.0  # 0.95 prompt+feed, 0.9 prompt (vault), 0.85 prompt-after, 0.8 / 0.75 feed only
    source: str = ""         # "prompt+feed" | "prompt" | "feed"
    offset_m: float = 0.0    # expected distance object <-> breadcrumb at t_act_ns (below)
```
Published at `confirmed_ns` (the feed line or the re-read), 0.4-3.7 s after the act; the consumer places the marker
at the breadcrumb of `t_act_ns`, never at publication time.

Where the object is relative to the breadcrumb:
- Pallet dropped with a press: the prompt is offered only within reach, the pallet falls beside the player -> the
  pallet is within ~1-1.5 m of the breadcrumb at the press (UNVERIFIED in metres; EYE: the pallet is next to the
  character in every checked frame). Feed-only drops (13 of 44) are timed by the last press <= 3 s before the line;
  at a sprint that can be up to ~12 m off (180136 638.1 was 3 s early).
- Vault with a press: the object is within ~1 m of the breadcrumb at the press; the player lands ~1.5-2 m past it.
  Feed-only vaults with no press are timed 1.4 s before the line: +-1 s, ~4 m.
- Basement exit: the line comes 0-4 s after the top of the stairs, so the stairs are ~0-15 m back along the track
  (walking 4 m/s); the basement lies under the building the player just left. Show it as an area at the breadcrumb
  ~2 s before the line, never a dot.

Not covered here (other lane): camera cuts, carry, falls. Not wired, not registered, no event added.
