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

## A1. Is the opening swing the same every time? (MEASURED, `a2_swing_frames.py`, `a3_swing_table.py`)

Method: frames from 2 s before to 10 s after the trial start (the "intro" state of the timeline), SIFT points outside the
own character's box, the title, the corners and the black name column; pairs 3 frames apart (0.2 s at 15 fps of analysis);
the camera's rotation from the essential matrix (USAC_MAGSAC, 1.5 px) or 0 when the picture stands still (median flow < 1 px);
the homography's rotation beside it. Onset = first rate above 3 deg/s after the cut, end = first rest after that, capped at
`in_match`. A trial is "clean" when the cut was found, the end came before `in_match`, no gap above 0.5 s, at least half the
pairs gave an essential matrix, and the recording is not starved. 37 trials measured (13 desktop, 24 laptop; the job was
stopped there for time), 22 clean (6 desktop, 16 laptop). Control: 6 s of standing still (no key, no count, own status
healthy / injured) later in the same trial, same method.

| | desktop (1920x1080, ini FOV 95), 6 clean | laptop (2560x1600, ini FOV 87), 16 clean |
|---|---|---|
| onset after the cut | 0.51 s (sd 0.03) | 0.46 s (sd 0.13; robust 0.05) |
| end after the cut | 6.33 s (sd 0.15) | 6.36 s (sd 0.12) |
| duration | 5.81 s, sd 0.14 = **2.4 %** (robust 0.7 %) | 5.90 s, sd 0.07 = **1.1 %** (robust 0.5 %) |
| half of the angle reached at | 3.44 s | 3.33 s |
| angle, essential matrix at the ini FOV | 164.0 deg, sd 4.0 = **2.4 %** (robust 1.4 %) | 187.1 deg, sd 6.4 = **3.4 %** (robust 1.9 %; one trial at 207) |
| angle, homography | 151.0 deg (2.2 %) | 151.7 deg (10.1 %) |
| control (standing still, 6 s) | -0.04 deg (sd 0.05) | +0.03 deg (sd 0.13) |

Mouse counts during the swing do not move the picture (pooled slope 0.03 deg per counted deg, r = 0.16; one trial counted
-497 deg and turned like the others): the swing is the game's, not the player's.

What the numbers mean:
- **Timing: the same** - start about 0.5 s after the cut, end about 6.35 s after it, 5.8-5.9 s long, within 2.4 % on both
  machines (within 1 % robustly). One clock for "the player's own camera starts here": about 6.4 s after the cut, i.e. at
  `in_match` (6.6-7.0 s) minus a few hundred ms.
- **Angle: the same within one machine** on the desktop (2.4 %, inside the 3 % rule); on the laptop 3.4 % with one outlier
  (2026-12-14_204348 Dead Dawg, 207 deg), 1.9 % robustly - PARTLY.
- **Between machines the angle cannot be compared directly**: the essential-matrix angle on the orbiting camera grows with the
  focal length one assumes (laptop trial 101340: 211 / 187 / 166 / 140 deg at an assumed FOV of 80 / 87 / 95 / 105) - rotation
  and the orbit's translation trade against each other, and the epipolar residual is flat in the focal (FOV 70-115 within
  5 %), so the essential matrix cannot calibrate itself. The homography's angle hardly depends on the assumed FOV (176 / 173 /
  173 / 177) but is biased low by the parallax of near scenery, and how much depends on the place (laptop spread 10 %). At an
  assumed FOV of 95 the laptop's swing measures about the desktop's angle (166 vs 164 deg, trial 101340; whole laptop set: A2).
- The desktop recordings are of November, the laptop's of December: a patch between them could change the swing; nothing here
  separates that from the FOV question except A2.

Second pass, ALL 66 laptop trials at an assumed FOV of 95 (the picture's measured FOV, A2; `A2_HFOV_16_10=95`, window
-1..+8 s, no control): 36 clean. Essential-matrix angle median **161.1 deg** (desktop at its own FOV 95: 165.4), robust spread
**2.6 %**, plain sd 6.0 %; duration median 5.87 s, robust 1.3 %, plain sd 6.9 %. The plain spread comes from five trials:
three whose swing "ended" at 4.6-5.1 s, one whose onset was found at 2.0 s, and one at 140 deg (Sanctum of Wrath). EYE on one
of the short ones (2026-12-16_130138): the camera kept turning until about 6.4 s along a wall a metre away - the near wall
fills the picture and the measurement reads rest. These are failures of the measurement next to near walls, not different
swings (EYE on one of five; the other four not looked at). At the same assumed FOV both machines measure the same angle
within 2.5 % (161 vs 165).

Verdict A1 (stop rule: spread < 3 % in angle AND duration): **GO for the timing on both machines (robust 0.7-1.3 %); angle
GO on the desktop (2.4 %), PARTLY on the laptop (robust 1.9-2.6 %, plain 3.4-6.0 % because the measurement fails next to near
walls)**. The swing looks like one scripted move (same start, end, half-time and, at the same FOV, the same angle of about
161-165 deg by the essential matrix; its true angle is not known because the essential-matrix angle follows the assumed focal). A2 and A4 are therefore attempted for the desktop rule, with the laptop reported beside.

## A2. The picture's real field of view (MEASURED, `a5_focal.py`)

The essential matrix cannot give the focal length (A1). A camera that turns about its vertical axis maps far scenery by
H = K R K^-1; with the principal point at the centre, f = sqrt(-H[0,2] / H[2,0]) whatever the angle. Per trial: homographies
of frame pairs 3, 5 and 8 frames apart through the swing (0.8-5.8 s; only pairs with a clear turn), the median f. Independent
check: the same on a 5 s window later in the trial where the PLAYER turned the mouse (no key held). Starved recordings left
out; 1280 px wide 16:9 picture (the laptop's letterbox removed).

| | ini FOV | trials (>= 30 pairs) | picture FOV from the swing, median | spread per trial (robust sd) | precision of the median | from the player's own turns |
|---|---|---|---|---|---|---|
| desktop 1920x1080 | 95 | 8 | **95.4 deg** | 2.5 deg | +- 1.1 deg | 98.6 (n = 2) |
| laptop 2560x1600 | 87 | 50 | **96.1 deg** | 3.4 deg | +- 0.6 deg | 94.1 (n = 25) |

(>= 60 pairs: desktop 95.0, 5 trials; laptop 95.8, 34 trials.)

- On the desktop the measured FOV is the ini's (95.4 vs 95). The method is right where the answer is known.
- On the laptop the 16:9 trial picture shows about **95-96 deg**, not the 87 the ini says - measured in the swing AND,
  independently, in the player's own turns (94.1). This matches the odometry lane's finding that the laptop's picture yaw
  gain is lower than the desktop's (0.74 vs 0.85): a picture yaw computed with 87 deg is tan(43.5)/tan(48) = 0.86 of the real
  one, and 0.85 x 0.86 = 0.73. Why the
  game draws ~96 deg at an ini value of 87 on a 16:10 screen is not known (GUESS: the FOV setting is defined for another
  aspect or the letterboxed picture keeps the 16:10 width's angle). Anything that turns picture pixels into degrees on the
  laptop (`camera_motion`, a gate bearing, the live scan) carries a 14 % scale error with the ini value.
- Degrees per pixel at the centre of the 1280 px picture: desktop 0.098, laptop 0.098 (f about 583 px).
- Precision: one trial gives the FOV to about +- 3 deg (robust sd 2.5-3.4; outliers up to 116 when few pairs); ten trials to
  about +- 1 deg. A learner could measure it per setup from the swing, every trial, with no action by the player.

Verdict A2 (attempted under the desktop's A1 GO): **GO as a measurement** - the swing (and the player's own turns) give the
picture's real FOV to +- 1 deg over ten trials, and it already found a 14 % error in the laptop's assumed value. The swing's
angle is NOT a calibration constant by itself (unknown true value, and its essential-matrix angle follows the assumed focal).

## A3. Swing strips and start places (MEASURED / EYE, `a4_strips.py`, `a3b_starts.py`, `a6_strip_match.py`)

21 strips (cylinder mosaics of the swing; the own character's box, title, corners and name column weighted to zero in the
stitch). EYE on all 21: no name text anywhere (the name column is black in the stored video and the stitch leaves a black
notch there); teammates standing at the start appear in 4 strips (they are in the picture the player saw; nothing about them
is extracted or kept).
- 15 of 21 are clear panoramas of 130-207 deg: more of the surroundings than one frame (95 deg), usually two or three
  recognisable things at once (a building edge, a fence line, a tree line, a shack door).
- 6 of 21 are smeared: the start was next to a wall, a stack of crates or corn, and near scenery does not follow the orbiting
  camera like far scenery (Father Campbell's 201310 / 215247, Suffocation Pit 202354, Thompson 004523, Blood Lodge 202803,
  Disturbed Ward 201801 partly). A single mid-swing frame is the better still there.
- As an aid for "where on the map is this?": better than one frame for a person in most cases (EYE), not a place descriptor
  for a program (below).

Do starts repeat per map? Two independent answers, both NO:
- Placed trials (32; the owner's placements give the start in metres): 13 same-map pairs, median 34.7 m apart, 1 of 13 within
  10 m (Dead Dawg, 9.7 m), 1 within 20 m. CONTROL two random points in the same outline: median 52.5 m, 3.2 % within 10 m,
  10.6 % within 20 m. Same-map starts are closer than random (a map's start ring is not the whole map) but not the same place;
  most placements are older rigid ones (few player points), so a single pair can be off by tens of metres - the best-placed
  pair (both keyframed, Freddy Fazbear's 212701 / 103224) is 82 m apart.
- Strip matching (SIFT + fundamental matrix, verified inliers; threshold 25 written before the run): same map 11 pairs, median
  8 inliers, none >= 25; same realm other map 8 pairs, median 8, none; other realm 191 pairs, median 0, three >= 25 (all with one
  Freddy strip: repeated fence texture). Colour-only control: same realm 0.72, same map 0.60, other realm -0.08 - colour says
  the realm, not the place.

Verdict A3: **NO-GO as a place recogniser** (starts do not repeat, strips of one map do not match better than strips of its
realm);
strips are good stills for a person's eye (EYE) - a possible aid on the Routes page, not an input to the localizer.

## A4. Metric depth from the swing (report only)

Not measured. One camera gives rotation and the DIRECTION of translation, never its length: the orbit radius (the "arm",
GUESS about 2.7 m) and every depth scale together. A metric arm needs one known size in the picture - the own character's
height (a GUESS, and it differs per survivor) or the camera height (1.7 m, the GUESS the M17 teacher check uses). With the A1
confound (the essential-matrix angle follows the assumed focal) an arm fitted from parallax would inherit the FOV error. NO-GO
for this lane; the honest way is the teacher check's: per map, against walked distance.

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
96, A2), and the bench counts wrong LOCKED runs with and without the new constraint, on fresh seeds (choose on one set, score
on another). Default OFF until that row reads 0 wrong runs and the held-out score below holds on trials recorded after this note.
