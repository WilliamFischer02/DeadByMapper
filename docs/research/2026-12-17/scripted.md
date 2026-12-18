# What the game gives for free: the opening swing and the exit-gate switch auras (lane m20/scripted, 2026-12-17)

Research only. Nothing in `src/`, no learner, no switch. Labels: MEASURED (a script on the owner's recordings / a copy of the
knowledge folder), EYE (I looked at contact sheets, scratch only), READ (a document), GUESS.
Scripts: `docs/research/2026-12-17/scripted/` (run with the repository's `uv run`, `PYTHONPATH=<that folder>`); data, frames,
crops and contact sheets stay in the lane's scratch folder, never in git. The owner's folder was only read; the knowledge
evidence used was COPIED first (no sound, no pictures). Video was decoded with the game closed (checked before every trial),
below-normal priority, two threads. No GPU.

STATUS: in progress (this file is written as the work goes).

## Stop rules (written before each experiment)

- **A1 "the swing is the same every time"**: over >= 30 trials of both machines, the spread (standard deviation / mean) of the
  swing's total TRUE angle between trials below 3 %, and of its duration below 3 %. The true angle is the camera's rotation
  from the essential matrix of matched points (independent of how far the scenery is), not the band phase correlation of
  `camera_motion` (whose gain follows the scenery: odometry.md). Control: the same integration over the same length of
  standing still later in the trial.
- **A2 (degrees per pixel)** and **A4 (metric depth)** are only attempted if A1 passes; they stop if the spread is above 3 %.
- **A3 (start strips)** stands on its own: EYE verdict on 20 strips; "starts repeat per map" needs, for maps with >= 2 trials,
  strip pairs of one map to match better than same-realm pairs AND better than a colour-only control.
- **B (gate auras)**: the reader is built on development trials only and frozen; scored ONCE on held-out trials. Stop: median
  distance of the triangulated point to the gate the player then used above 8 m, or ANY false point in ten trials without power.

## Split for B (chosen before any reader number, by `b1_scan.py split`)

Every trial whose HUD said "gates powered" while the own status was healthy / injured and whose video still exists, in time
order (31 trials); odd positions = development (16), even = held out (15). No-power control: 10 non-starved trials without
power, spread over the list, window 120-180 s of the trial.

- development: 2026-11-10_155752, 2026-11-10_224642 (starved), 2026-12-14_164517 #1, 2026-12-14_210756, 2026-12-15_192747,
  2026-12-15_215247, 2026-12-16_101340, 2026-12-16_121600, 2026-12-16_200253, 2026-12-16_204650, 2026-12-16_220817,
  2026-12-16_225158, 2026-12-17_112007, 2026-12-17_115841, 2026-12-17_150907, 2026-12-17_185401
- held out: 2026-11-10_165507, 2026-11-11_004523, 2026-12-14_204348, 2026-12-14_223818, 2026-12-15_202354, 2026-12-15_221311,
  2026-12-16_105155, 2026-12-16_124845, 2026-12-16_203417, 2026-12-16_213516, 2026-12-16_222953, 2026-12-17_104951,
  2026-12-17_113232, 2026-12-17_145726, 2026-12-17_184331
- no power: 2026-11-09_222643, 2026-11-11_010429, 2026-11-11_174648, 2026-12-14_194422, 2026-12-14_202803, 2026-12-15_194043,
  2026-12-15_201310, 2026-12-15_212701, 2026-12-16_112058, 2026-12-16_202241

## B3. Design note for the fair-play reviewer and the lead (NOT built)

What the game shows (EYE, development trials): about 2 s after the HUD's generator counter turns into the gates-powered
icon, every survivor sees BOTH exit-gate switch boxes through walls for about 9-10 s: the switch drawn white, its orange-red
lamps on top, inside a dark round vignette about twice its height. The aura is drawn in the world (it is cut by the picture's
edge, it does not stick to the edge) and it is the player's own screen. In the same frames the player may also see, at the
same time: teammates' auras (yellow / white human figures; red-orange figures inside the switch vignette when someone stands
at the switch), the hook / sacrifice icon of a hooked teammate (a white skull inside an orange ring - it passed the first
version of the reader: rejected since by the "orange ring" test), the killer's aura when a perk shows it (red), perk auras of
generators / totems / chests (yellow), the own character's Visual Terror Radius heart (red, on her back).

**What a learner / live reader would read, exactly.**
- WHEN: only from the HUD's "gates powered" reading (`gen_counter` / `exit_gates_powered`, already read today) to +15 s, only
  while the own status is healthy / injured (the camera is the player's), never in a spectated trial (`MatchModel.own_trial`),
  never after the own death / escape. Outside that window the reader is not called at all.
- WHICH PIXELS: the 16:9 trial picture at analysis width, outside the HUD boxes (portraits / name column, perks, score feed,
  bottom-left items, map title) and outside the own character's box. Per frame: the white compact blobs (all three channels
  >= 170, spread <= 45), each tested for lamp pixels just above it, a dark ring around it, no orange ring beside / below it,
  upright box shape, not cut by the picture's edge (`docs/research/2026-12-17/scripted/gates_common.py`).
- WHAT IT KEEPS: per accepted icon the time, its horizontal picture position (-> a bearing through the measured field of view)
  and its size. Nothing else: no crop, no pixel, no descriptor, no colour of anything. A rejected blob is dropped without its
  position (a rejected blob may be a teammate's hook icon: where it was is not ours to keep - the research scan already works
  this way). Derived: at most two points per trial ("exit gate here, from its aura"), in the trial's own route frame.
- WHAT IT CAN NEVER STORE: anything about another player (teammate or killer auras, hook icons, positions, bearings), any
  aura other than the switch, anything outside the 15 s window, anything from a spectated or foreign camera.

**How it fails closed.**
- Colour settings: the reader is valid for `ColorBlindMode = 0` only (the only value in all 80 recorded sessions; no
  colour-blind control was possible). Any other value, or an unknown one -> the reader stays off.
- Aura look changed by a patch, a perk or an add-on that recolours auras: three tests must all hold (white, lamps above, dark
  ring); a perk that shows OTHER auras at the same time is harmless as long as those fail the tests, but if more than two
  icons are accepted in one frame, or the accepted icons do not form at most two consistent rays bundles, the whole window
  is dropped (two gates exist, never more).
- No route, a carry / hook inside the window, a camera cut, or the status not healthy / injured -> the rays of that stretch
  are dropped (the heading is not the player's).
- A point is only formed from >= 4 rays, >= 3 m of walking between them and >= 8 deg of crossing; else the bearings stay
  bearings (useful only as "the gate lies along this line").

**What the pane would show.** Only what the player's own screen showed: a gate marker where an aura was seen AND a point was
formed, drawn as an estimate (dimmed, never snapped, `approx` like other finds made under an estimate); while the aura is on
screen the pane may draw nothing new at all (the player sees it). Never a gate the player's screen did not show; never
anything about a teammate.

**Before it may constrain the localizer.** A false-LOCKED bench row of its own (RULES.md 12): the simulator draws two gates
in the outer wall, generates the aura rays with the measured bearing noise and the measured miss rate, plus wrong rays at
the measured false-icon rate and rays from a wrong-FOV assumption (the laptop's ini says 87 while the picture measures about
93, A2), and the bench counts wrong LOCKED runs with and without the new constraint, on fresh seeds (choose on one set, score
on another). Default OFF until that row reads 0 wrong runs and the held-out score below holds on trials recorded after this note.
