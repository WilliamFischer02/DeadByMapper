# UI design - glance philosophy (this document is law for `ui/`)

## The glance contract
The player is in a chase, a loop, or a 45-second repair. The pane gets **one look of under 1 second**,
from peripheral vision. Every pixel has to earn its place by answering one of three questions:

1. **Where am I?** The dot, the heading cone, and the halo, which shows certainty.
2. **Where next?** The ringed generator, the gens-left number, and the gates.
3. **How close is the killer?** A red band around *you*, and the three-segment heartbeat meter under
   the header (it works before there is any dot). You cannot see the killer; you can only see how
   far away they could be.

Anything else lives in the dashboard, which you read when you are not playing.

### Rules
- **Pre-attentive first.** Meaning is carried by shape, then colour, then motion. Text comes last and
  is never needed mid-chase.
- **One number, one line.** The pane shows a single number (gens left) and a single hint line. It
  never shows a second number, a paragraph, a dialog, a toast or a modal.
- **Never steals focus.** The pane is Tool + frameless + always-on-top + `WindowDoesNotAcceptFocus`.
  It is click-through by default, and interaction is opt-in (a hold-modifier unlock in M7).
- **Uncertainty is spatial.** The halo radius equals sigma, ghost rings show the alternative
  hypotheses, and a breathing pip means "still locating". The pane never shows a confidence
  percentage.
- **Calm by default; motion means "act now".** Only these animate:
  - the rank-1 generator ring breathes (1.4 s);
  - a regressing gen pulses (1.1 s);
  - the terror band and the lit heartbeat-meter segments beat at the measured bpm (chase = solid);
  - powered exit-gate rings breathe (1.4 s) until the trial ends;
  - the gens-left number pops once (240 ms) when it drops;
  - the status pip breathes while loading or locating.
  Nothing else moves. After the trial nothing moves at all.
- **Honest states.** BREADCRUMB, NO FIX, LOCATING and LOCKED look different. A "locked-looking" dot
  that is wrong is the worst possible bug (the false-lock rate is benchmarked).
- **Player-facing words, never ids.** Write "breaks the tightest 3-gen", not "g07 rank 1".

## Marker language (shape AND colour, so it works for colour-blind players)
| Thing | Shape | Colour token | States |
|---|---|---|---|
| You | solid 12 px dot, 2 px dark outline, 60-degree heading cone | `player` | halo = sigma; cone only when heading is known |
| Generator | 12 px diamond | `gen` orange | candidate = outline only; spawned = filled; completed = `genDone` green + tick; regressing = `genRegress` vermilion + pulse; rank-1 = breathing ring |
| Exit gate | 15x4 px bar on the map edge, along the wall | `gate` sky blue | candidate = faint; known = solid + outline |
| Hatch | ring | `hatch` purple | M8 |
| Killer distance | annulus around you, from inner to outer radius of the heartbeat tier | `danger` red | chase = solid band; otherwise dashed/translucent; beats at bpm |
| Killer distance, no dot needed | 3 segments under the header; lit count = tier (1 = outer third .. 3 = inner third), unlit = `meterTrack` | `danger` red | hidden while silent; beats at bpm; chase = all 3 solid |
| Gens left | diamond + number in the header | `gen` / `text` | solid diamond = read from your HUD; hollow diamond + dim number = counted from trial sounds, not confirmed yet; gates powered = gate glyph + "GATES" in `gate` blue |
| Survivors | 4 pips after the status word | `textDim` | only once someone is lost; hollow = lost |
| Recording (learn mode) | 6 px dot after the map name | `rec` | only while picture + sound are recorded |
| Alternative positions | thin rings, tap to confirm | `player` at 35 % | only while SEARCHING/CONVERGING |
| Trail | 1.5 px polyline, last ~40 s | `trail` | drawn only when CONVERGING/LOCKED |
| Structures | filled polygons | `structFill`/`structStroke` | solid = blocks movement |
| Grid | one square per 8 m border-wall segment | `grid` | the game's own distance unit |

The palette is Okabe-Ito based. Keep the map layer desaturated (`mapFill`, `structFill`) so the
semantic markers pop. Tokens live in `ui/theme.py` only, and QML never hard-codes a colour.

## Trial timeline on the pane
| State | Pane |
|---|---|
| LOADING | the pane appears; header = map name as soon as it is identified ("LOADING INTO TRIAL" before), pip breathes, word LOADING; map at 60 %, no dot, no counter |
| IN_MATCH, no fix | the map without a dot (a centred dot on a real map would look like a position); the heartbeat meter answers "how close"; the breadcrumb view only when the map has no layout |
| IN_MATCH, locked | dot, cone, halo, trail, ringed next gen |
| Gates powered | counter becomes the gate glyph + GATES, the pane border turns `gateEdge`, gate rings breathe, the gen ring stops, hint "Exit gates powered — get to a gate" (a chase still wins the hint line) |
| Escaped / died (own) | status word ESCAPED / DIED, hint "You escaped/died — this was your route"; meter and band hidden |
| POST_MATCH | the whole trial's route (bolder `route` stroke), no motion; the dashboard comes back with a "Last trial" card |

Hint priority (one line): loading > own outcome / post-match > chase > gates powered > map unknown >
stub map > heartbeat tier >= 2 without a lock > locating guidance > next gen.

## Pane layout (380 x 452 logical px, top-right by default, draggable)
```
┌──────────────────────────────────────┐
│ COAL TOWER •                  ◆ 5    │  header: map name (caps, 12 px DemiBold), rec dot, gens left
│ ● LOCKED  ●●●○                       │  status pip + word, survivor pips (only once someone is lost)
│ ▬▬▬▬▬▬▬▬▬▬ ▬▬▬▬▬▬▬▬▬▬ ──────────     │  heartbeat meter (here tier 2 of 3), hidden while silent
│┌────────────────────────────────────┐│
││            map canvas              ││  north-up, metres, fit to bbox, 8 m grid
││   ◆        ◇          ▬            ││
││        ◎◆ (next)    ·             ││
││    ◆          ◉→  ((killer band))  ││
│└────────────────────────────────────┘│
│ Next gen ringed — breaks the tightest 3-gen │  ONE line of guidance (hint())
└──────────────────────────────────────┘
```
- **See-through glass, no blur.** The frame (header, footer, 8 px side rails) is `paneBase` at
  `settings.ui.pane_opacity` (default 80 %; 40-100 % on the dashboard slider, applied live and saved).
  The map viewport is lighter still (`paneOpacity x paneViewportK`, 48 % by default) so the game
  shows through; the playable area adds `mapFillGlass`, structures `structFillGlass`. Markers and
  text are never translucent. Blur and acrylic make text fuzzy, and crisp is a rule.
- Contrast over bright scenes comes from dark keylines, not from opacity: candidate diamonds have an
  `onLight` keyline, gate bars an `onLight` outline, and the scale bar sits on a small dark backing.
  Checked by compositing the pane over real game frames (`qa_scenes --frames`): dark swamp, red-sky
  lobby, lightning, and a synthetic light-grey worst case.
- **Reference underlay** (optional): the player's own overhead image from the overlays folder, placed
  by the map's `overlay.px_to_m` affine, clipped to the map bbox, at `overlay.opacity x paneOpacity`,
  under the grid and structures. A missing file means no underlay, silently. Only a file NAME is read
  from map data. Never bundled.
- Corner radius 14 px; 1 px hairline border.
- Header and footer text sizes are 12 px and 11 px minimum. This assumes 100 % scale, and Windows
  scaling applies on top.

## Dashboard (outside trials)
A rail with three real pages (vector icons, keyboard reachable): **Live**, **Maps**, **Calibrate**.

Live:
1. **Game link** hero: map picker and Start/Stop trial on the eyebrow line; sensor chips for Process,
   Window, Log, Input, Capture and Audio, each ok/degraded/down/off/disabled with a one-line detail.
   `disabled` is calm (hollow ring, muted text), never a fault; the Log chip is dropped entirely while
   it is disabled (the game encrypts its log).
2. A row of three cards:
   - **Learning**: Normal | Learn switch (calls `App.set_learn`), the recording line, the digest line,
     trials / sessions / storage, one row per learned topic (a level word + bar and a trend chevron,
     never a percentage), the last digest's lines. Empty state: "Nothing learned yet / Play a trial
     in learn mode — nothing to do in game."
   - **Generator plan** during a trial, **Last trial** after it (outcome, gens left, lost, length).
   - **Minimap pane**: opacity slider, click-through state, hotkeys.
3. Footer: the fair-play statement.

Maps: the live pool grouped by realm, with status badges. Calibrate: mouse calibration and hotkeys.

Interaction states: 150 ms hover colour fade, `pressed` while pressed, keyboard focus = a 2 px
`focusRing` outline (Tab order: rail, map picker, trial button, learn switch, opacity slider). No
transition is longer than 200 ms.

The dashboard may be denser, but still uses the same tokens and type ramp:

| Element | Size |
|---|---|
| Display title | 22 |
| Card title | 15 |
| Body | 13 |
| Caption | 11 |

## Crispness checklist (run before every UI merge; screenshots in qa/screens/)
- [ ] Renders at 100 %, 150 % and 200 % scale (`scripts/qa_screens.ps1`, or
      `--screenshot` with `QT_SCALE_FACTOR`).
- [ ] No blurry text: native text rendering, integer font pixel sizes, and
      `HighDpiScaleFactorRoundingPolicy.PassThrough` with pixel-snapped positions.
- [ ] Thin strokes: 1 px lines sit on half-pixel centres (`crisp()` helper in MapCanvas), and shapes
      use CurveRenderer.
- [ ] No raster icons scaled up. Icons are SVG or shapes, and `app.ico` is rendered per size by
      `tools/make_icon.py` (16-256 px, each size rendered natively).
- [ ] Zero QML warnings in the log (tests/test_ui_smoke.py enforces this).
- [ ] Contrast:
      - text on the pane frame (`paneBase` at the default opacity, over a mid-grey scene) is at
        least 7:1 for `text` and at least 4.5:1 for `textDim`;
      - every marker colour is at least 3:1 against `mapFill`.
- [ ] Colour-blind check:
      - simulate deuteranopia, protanopia and tritanopia on the screenshot;
      - every state is still distinguishable by shape.
- [ ] 60 fps: QML profiler shows no binding loops and no per-frame JS allocation in MapCanvas.
- [ ] No AI-generated-looking art: no gradients-for-the-sake-of-it, no glow soup, no random
      decorative blobs, no stock illustrations. Flat, functional, aligned to a 4 px grid.

## Interaction (M7)
- **Tap** the map: "I am here" (`UserFix`). **Tap a ghost ring**: confirm that hypothesis.
- **Drag from the dot**: heading fix. **Long-press a generator**: mark it completed or not spawned.
- **Hold Alt over the pane** to make it interactive while click-through is on (configurable).
  Release to return to click-through.
- **Hotkeys work without touching the pane:**
  - F9 = I'm at a generator;
  - F10 = I'm at an exit gate;
  - F8 = note this moment.

## Visual QA workflow for agents
```
uv run python -m deadbymapper --demo --screenshot qa/screens/<name> --screenshot-delay 45
```
This writes `pane.png` and `dashboard.png`. Every trial state, deterministically (always offscreen):
```
uv run python -m deadbymapper.ui.qa_scenes --out qa/screens/1 [--frames <game screenshots>]
```
`scripts/qa_screens.ps1` runs both at 1 / 1.5 / 2. Composites over game frames are the player's
private screen: qa/ only, never git. Look at them with your image tool, compare them against
docs/design/*.png (the baseline), and list every pixel-level issue you see before you claim a UI
task is done. Re-render at `QT_SCALE_FACTOR=1.5` and `2`.
