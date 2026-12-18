# What the game gives for free: the opening swing and the exit-gate switch auras (lane m20/scripted, 2026-12-17)

Research only. Nothing in `src/`, no learner, no switch. Labels: MEASURED (a script on the owner's recordings / a copy of the
knowledge folder), EYE (I looked at contact sheets, scratch only), READ (a document), GUESS.
Scripts: `docs/research/2026-12-17/scripted/` (run with the repository's `uv run`, `PYTHONPATH=<that folder>`); data, frames,
crops and contact sheets stay in the lane's scratch folder, never in git. The owner's folder was only read; the knowledge
evidence used was COPIED first (no sound, no pictures). Video was decoded with the game closed (checked before every trial),
below-normal priority, two threads. No GPU.

STATUS: done for this round (2026-12-17 evening). Verdicts:

| question | verdict | one line |
|---|---|---|
| A1 the swing is the same | **GO (timing) / PARTLY (angle)** | starts 0.5 s after the cut, lasts 5.8-5.9 s (robust spread 0.7-1.3 %); angle within 2.4 % on the desktop, laptop robust 1.9-2.6 % but plain 3.4-6.0 % (measurement fails next to near walls) |
| A2 degrees per pixel / real FOV | **GO as a measurement** | the swing gives the picture's FOV to +- 1 deg over ten trials: desktop 95.4 (ini 95), laptop **96.1 (ini 87)** - confirmed by the player's own turns (94.1) |
| A3 strips / do starts repeat | **NO-GO as place recognition**, strips good for the eye | same-map starts are 35 m apart (median); same-map strips match no better than same-realm strips; 15 of 21 strips are clear stills |
| A4 metric depth from the swing | **NO-GO (not measured)** | one camera cannot give the arm's length without a known size |
| B gate-switch auras | **GO by the stop rule, PARTLY in substance** | held out: median 4.0 m from the gate the player used (8 trials), 0 false points in 10 trials without power; but the reader accepted a teammate's shirt in 2 frames and generator pistons in 5, and time-shuffled bearings also form points (closer than chance in 5 of 8 only) |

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
strips are good stills for a person's eye (EYE) - a possible aid on the Routes page (under the playback privacy rules:
teammates are in them), not an input to the localizer.

## A4. Metric depth from the swing (report only)

Not measured. One camera gives rotation and the DIRECTION of translation, never its length: the orbit radius (the "arm",
GUESS about 2.7 m) and every depth scale together. A metric arm needs one known size in the picture - the own character's
height (a GUESS, and it differs per survivor) or the camera height (1.7 m, the GUESS the M17 teacher check uses). With the A1
confound (the essential-matrix angle follows the assumed focal) an arm fitted from parallax would inherit the FOV error. NO-GO
for this lane; the honest way is the teacher check's: per map, against walked distance.

## B1-B2. Exit-gate switch auras: reader and held-out score (MEASURED / EYE, `gates_common.py`, `b1_scan.py`, `b2_summary.py`, `b3_triangulate.py`)

**Reader** (research scripts only): white compact blob + lamp pixels above + dark ring + no orange ring + upright shape +
height >= 28 px at 1280 px + outside HUD boxes and the own character's box + not at the edge. Built on the 16 development
trials. Two freezes, both before any held-out frame was read: the first had a "red ring" test against the hooked-teammate
icon; EYE on the development scan showed it rejected 96 of 96 real switches on Torment Creek (a red-lit map), so it was
switched off and the size test (the hook icon is 16-19 px high, switches 36-130) does that job. Then ONE scan of the
held-out and no-power trials, scored once.

**Firing by time** (frames with an accepted icon / frames; time from the HUD's "gates powered"):

| set | -62..-2 s | 0..2 s | 2..6 s | 6..10 s | 10..14 s | 14..22 s |
|---|---|---|---|---|---|---|
| development (16) | 2 / 11,210 | 122 / 380 | 374 / 748 | 310 / 743 | 111 / 746 | 0 / 1,491 |
| held out (15) | 1 / 11,151 | 119 / 374 | 348 / 744 | 283 / 749 | 165 / 749 | 0 / 1,493 |
| no power (10 trials, 120-180 s) | 7 / 7,635 frames in all | | | | | |

The aura is on screen from about 0.5-2 s after the HUD changes to about 12 s; nothing after 14 s in any trial.

**EYE, development**: every accepted icon of ten trials (601 icons; 2026-11-10_155752, 2026-12-14_164517 #1, 210756,
2026-12-15_192747, 215247, 2026-12-16_121600, 200253, 204650, 225158, 2026-12-17_115841): 599 are exit-gate switches, 2 are not
(164517, 14.7 s and 4.4 s before power: a bright patch at the picture's top edge over barrels). Seen beside accepted switches:
a teammate's aura at the switch (orange figure, 192747), yellow item / generator auras (204650, 215247) - not accepted.
**EYE, false accepts outside the window**: held 2026-12-17_104951, 17.5 s before power: a lit box at the picture's edge;
no-power 2026-11-11_174648: **2 frames on a teammate's white shirt** standing close to the camera; no-power 2026-12-15_201310:
5 frames on white generator pistons while repairing. **EYE, a miss**: held 2026-12-17_145726 (Eyrie of Crows) has 0 accepted
icons; the switch aura is visible at +8..+11 s (EYE) but was not accepted (the player had just been unhooked, the vignette is
pale against a sand-coloured sky; not investigated further - held-out data are not tuned on).

**Points** (rays from the route of `trial_tracks` with the session's turn rate, the bearing through the ini FOV, frozen
parameters: window power..+15 s, >= 4 rays within 5 deg, >= 3 m of walking, >= 8 deg crossing; a point is "reported" if it
passes all). Distance to the gate the player then used (the first exit-gate interaction of the timeline, same route frame);
CONTROL: the same bearings shuffled in time, 20 runs.

| held-out trial | map | reported point to the used gate | shuffled control, median | shuffled runs with a point |
|---|---|---|---|---|
| 2026-11-10_165507 | Mother's Dwelling | 20.3 m | 32.8 m | 19/20 |
| 2026-11-11_004523 | Thompson House | 1.9 m | 13.0 m | 20/20 |
| 2026-12-14_204348 | Dead Dawg Saloon | 6.1 m | 4.0 m | 13/20 |
| 2026-12-15_221311 | Coal Tower | 1.6 m | 6.6 m | 20/20 |
| 2026-12-16_105155 | Sanctum of Wrath | 28.4 m | 28.3 m | 17/20 |
| 2026-12-16_124845 | Disturbed Ward | 1.4 m | 3.5 m | 18/20 |
| 2026-12-16_222953 | Ironworks of Misery | 24.3 m | 22.0 m | 20/20 |
| 2026-12-17_104951 | The Game | 1.0 m | 10.3 m | 19/20 |
| **median (8 scored)** | | **4.0 m** | 11.7 m | |

7 more held-out trials have no score: 5 have a point but no gate interaction afterwards (the player left by the other gate,
died or was opened for), 1 has bearings but no reported point, 1 no icon (the miss above).
- Sensitivity, decided before the held-out read: with the laptop's measured FOV (96) instead of the ini's 87 the median is
  4.7 m and the bearings beat their shuffled control in 7 of 8 trials (5 of 8 with 87).
- Map frame: only one held-out trial has a keyframed placement and a gate pin of the owner (Coal Tower 221311): the
  reported point lies 0.6 m from the map outline and 1.1 m from the owner's gate pin. Development: Suffocation Pit 115841,
  2.6 m from the outline, 11.7 m from the pin. Too few to say more.
- No-power control: 7 accepted icons in 10 trials, **0 points** (none of the windows had 4 consistent rays).
- Minute before power: 1 frame in 15 held-out trials (2 in 16 development trials), no point.
- Colour-blind control: impossible - all 80 recorded sessions have `ColorBlindMode = 0`.

What the controls say: the stop rule is met (median 4.0 m <= 8 m; 0 false points without power). But a reported POINT is
weak evidence by itself: time-shuffled bearings also produce reported points in 13-20 of 20 runs, because the geometry of a
walk toward the gate makes rays cross near the walk's end. The bearings carry real information in 5 of 8 trials at the ini
FOV (7 of 8 at the measured FOV); in 3 trials the point is 20-28 m off - one of the two gates, a wrong pairing, or the
dead-reckoned walk. And the image test is not clean of people: 2 accepts on a teammate's clothing in the no-power control.

Verdict B: **GO by the written stop rule, PARTLY in substance.** It is worth a bench row and a second, stricter reader
version, not app code: (1) a teammate test before anything is kept (the shirt passed white + lamps + ring), (2) a point only
from rays that ALSO beat their own time-shuffle (a per-trial control the live reader can run), (3) the measured FOV per
setup (A2), (4) a false-LOCKED bench row before it may constrain the localizer (B3).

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
- MEASURED RISK: the research reader accepted a teammate's white shirt in 2 frames (no-power control, B2). Before a
  live reader keeps even a position, it needs a test that rejects people (a figure / skin / cloth test, or: keep only
  icons that belong to a ray bundle that stays put in the WORLD for >= 1 s while the camera moves, which a walking
  teammate does not) - and that test needs its own control.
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

## What was not verified / what the owner can do

Not verified: the swing on other maps' starts that were never recorded; whether a patch changed the swing between November
(desktop) and December (laptop); why the laptop draws ~96 deg at an ini FOV of 87 (a check by the owner: set the in-game FOV
to 95 on the laptop for one evening of public matches with Learn mode on - A2 should then read about 104 deg if the offset is
real, or 95 if the ini was simply not what the game used); the aura reader on any colour-blind setting; the reader on 1080p
trials beyond the two development / two held-out desktop ones; the teammate rejection (none built). Accuracy of points in
the MAP frame rests on two placed trials. No app code, no learner, nothing in `src/`.

Owner asks (batched, optional): in the next public matches with Learn mode on, when the gates are powered, stand still for
two seconds and turn the camera slowly once around (it gives clean bearings to both switch auras), then press F10 at the
switch you open - that gives held-out gate positions for the reader's second version.

---

# Second round (lane m21/fov, 2026-12-17 night)

## Stop rules, second round (written before each score; reader v2 frozen in the same commit)

**Part 1, `picture_fov` learner.** REGISTERED only if, reproduced through the learner's own `extract` gates on the 58
measured trials (A2: n >= 30 pairs, not starved): (a) the drawn tests pass (far points within 1 %, a near wall rejected);
(b) per setup the value is stable against the learner's one free choice, the rotation-residual gate (0.75-2 px): it moves
by less than its own predictive sigma; (c) leave one session out, at least 80 % of trials lie within 2 predictive sigma;
(d) the bill is below 15 s per session with video. Otherwise `LEARNERS = []` and a test pins it.

**Part 2, reader v2 for exit-gate switch auras.**
- Material: own trials (begun on screen after a loading screen or lobby, `picture_fov.swing_starts`) in sessions that v1
  NEVER read (`b2dev`, `b2held`, `b2nopower`), video read only from scratch COPIES, `ColorBlindMode` = 0 in the session's
  meta. Frames only from the HUD's "gates powered" to +15 s and only while the own status is healthy or injured (the last
  status before the frame; none known = no frame).
- Reader v2 (`gates_v2.py`) and its two thresholds are frozen in this commit. Thresholds were set on development material
  only (`b4_people.py`: the 970 development switch icons and the 9 v1 false accepts on development / no-power material).
- Bearings with the measured field of view per machine (RULES C: desktop 95.4, laptop 96.1); also reported at +-3 deg
  (part 1 shows the value is uncertain by that much).
- A point COUNTS only if it is `reported` by the frozen B3 rules AND passes its own trial's shuffle check: in 50 runs with
  the trial's picture angles permuted across its icons, at most 5 give a reported point with at least as many rays.
- GO (still research: "a reader worth a bench row", not app code) only if ALL hold: (a) at least 3 held-out trials with a
  counted point and an exit-gate stop after the power; (b) the median distance of a counted point to the nearest such
  stop <= 6 m; (c) 0 counted points in the no-power control (new sessions' own trials without power: 120-180 s, healthy /
  injured frames) and accepted icons in at most 1 % of those frames; (d) the people test holds: v2 accepts none of the 9
  v1 false accepts and the drawn self-test passes (teammate in a white shirt, close up, yellow and red auras, pistons:
  nothing stored).
- Fewer than 3 qualifying held-out trials: INCONCLUSIVE (stays research, nothing built). Any counted point in the control:
  NO-GO for v2.
- The OTHER gate: how often two counted points come from one trial, and the angle between them seen from the route,
  against the same with shuffled angles. No verdict hangs on it unless at least 3 trials give both.

## A2, second round: the `picture_fov` learner (MEASURED; verdict: UNREGISTERED)

Built: `src/deadbymapper/learning/learners/picture_fov.py` (extract / aggregate / evaluate / describe, setup key =
the session's own resolution + ini `FieldOfView`, one-way pooling of keys with an unknown field, published only with
>= 5 trials, a standard error <= 1.5 deg and a value in 70-120 deg; else the ini value stays and the section says so).
Quality gates of its own: the pair turned >= 5 deg; the homography is a pure ROTATION at its focal length (Kabsch fit of
the matched bearings, median residual <= 1 px); >= 30 pairs per trial; the trial began on screen after loading / lobby;
not starved (>= 60 % of the window's frames). Kept per trial: focal, field of view, pair counts, frame window - nothing
of the picture. Tests (`tests/test_picture_fov.py`, drawn frames only, 14 pass): a camera turning over far points at 87
and 96 deg comes back within 1 %, also letterboxed 16:10; a wall 1 m beyond the character on the swing's orbit is
rejected ("not a pure turn"); a still camera gives nothing.

Reproduced through the learner's own estimator on the 58 trials of A2 (desktop 8, laptop 50), per-pair detail kept so
that the one free choice, the rotation gate, could be varied after a single decode (`fov/diag.py`):

| residual gate | laptop (ini 87): trials / value / trial sd / sigma | desktop (ini 95): trials / value |
|---|---|---|
| 0.75 px | 8 / 93.4 / 4.0 / 1.8 | 1 / 90.3 |
| 1.0 px (the learner's) | 17 / 94.7 / 4.3 / 1.3 (published) | 2 / 90.7 |
| 1.25 px | 20 / 95.4 / 5.5 / 1.6 | 3 / 91.2 |
| 1.5 px | 26 / 96.8 / 7.9 / 2.0 | 3 / 91.1 |
| 2.0 px | 36 / 98.2 / 8.9 / 1.9 | 6 / 95.3 |
| off | 50 / 98.5 / 6.5 / 1.1 (published) | 8 / 95.8 |

- Per trial the learner agrees with A2's `a5_focal.py` within 1 deg on 35 of 58 trials (gate off); the rest read higher (up to
  +15 deg: it accepts pairs that A2's `|H02| > 60` rule dropped). One trial's value spreads 89-117 deg on the laptop,
  90-107 on the desktop, in both estimators.
- Stop rule (b) FAILS: the setup's value moves by 5 deg (laptop) across the gate's plausible range, three to four times
  its own sigma. (c) FAILS: leave one session out at the learner's gate, 3 of 8 trials within 2 predictive sigma (only 8
  of the 17 trials can be scored: leaving their session out unpublishes the value). (a) and (d) hold: the bill is 6.8 s per trial with video (median, max
  8.9 s; decode of 5 s + estimate, 2 threads, below normal).
- Why (drawn, MEASURED): a scene at ONE middle distance moves like a turn at another focal length. On the swing's orbit
  (camera 2.7 m behind the pivot) a wall 10 m beyond the character passes the rotation check (median residual 0.30 px)
  and reads 102.6 deg at a true 96; 3 m: 113.5 (residual 2.3 px, rejected); 1 m: 129.5 (rejected). The rotation check
  only sees parallax BETWEEN depths. Parallax inflates the field of view, so the lower values are likelier to be right -
  but desktop trials also read 90-91 at an ini value of 95, so the error is not one-sided either.
- So RULES C's "laptop 96.1" is a median of a wide, biased distribution: its real uncertainty is several degrees, not
  the formal 1. What stands: the laptop's picture is WIDER than its ini 87 (1 laptop trial of 50 reads below 90, none
  below 89.5); how much wider is not measured to better than about +-4 deg.
- `LEARNERS = []`, pinned by `test_the_learner_is_unregistered_and_needs_the_timeline`; the 10 m wall is pinned too.
  Next attempt: an orbit model with per-point depth (the pivot and the boom are fixed in the swing), or far points
  only (sky line, matched across the whole 160 deg).

## B, second round: reader v2 (MEASURED; verdict: INCONCLUSIVE - no qualifying held-out trial)

Reader v2 (`gates_v2.py`, frozen in commit 88feb90 before any new frame was read) adds to v1: a box test (`fill` >= 0.55)
and a round-vignette test (the darkness of the ring around the icon in 7 sectors, top left out: spread <= 0.45 of the
icon's brightness), the colour gate (`ColorBlindMode` must be "0"; unknown = off), at most 2 accepted icons per frame
(else the frame is dropped), and an output of (x, h) per ACCEPTED icon only - a rejected blob leaves a reason count.

**People test (MEASURED, development material - the thresholds were set here, so this is a fit, not a score).** v2
accepts 0 of v1's 9 false accepts (the 2 shirt frames of 2026-11-11_174648, the 5 piston frames of 2026-12-15_201310,
2 pre-power frames) and keeps 929 of 970 development switch icons (95.8 %). Control: a test that dropped 4.2 % of icons
at random would drop both shirt frames with probability 0.002 and all 9 with 4e-13. Drawn self-test
(`python gates_v2.py selftest`): a teammate in a white shirt and dark vest (normal and close up), a yellow teammate aura
figure, a red killer aura figure and white generator pistons - alone and next to a switch - leave nothing; three
switches in one frame leave nothing; the colour gate refuses 1 and unknown.

**Held-out material.** Sessions v1 never read, copied to scratch after their digest: 2026-12-17_191259, _230319,
_231806, _232952 (laptop, `ColorBlindMode` 0). _234007 was still being written (menus) and was not read. Only _230319
had the gates powered - with the owner DOWNED at that moment and through the 15 s after (carried and hooked later), so
the window has no frame under rule 1. Two older sessions with power that v1 skipped were checked too: the owner was
carried, downed or hooked at the power in all of them. **Qualifying held-out trials: 0 of the 3 required** ->
INCONCLUSIVE by the stop rule.

**No-power control (new sessions, MEASURED).** 2226 healthy / injured frames of 120-180 s in three own trials: 0 frames
with an accepted icon, 0 points. v1 also accepted nothing in those frames, so this control has no teeth against v1.

**A second look at v1's held-out trials (NOT a score: these 18 trials were scored in round one).** Same frozen B3 point
rules, the per-trial shuffle check (50 permutations, at most 5 as strong), distance of a counted point to the nearest
exit-gate stop the player made after the power:

| icons | ini FOV | measured - 3 | measured | measured + 3 |
|---|---|---|---|---|
| v1 (round-one scans) | 4.0 m (n 8) | 4.9 m (n 8) | 5.2 m (n 7) | - |
| v2 (new scan) | - | 6.8 m (n 7) | 10.1 m (n 8) | 21.4 m (n 7) |

Per trial the result is two-faced in every row: about half the trials within 1-6 m, the rest 11-29 m off (the dead-
reckoned route's own drift is in that number). v2 is NOT better at placing the gate than v1 (it drops about 4 % of the
switch icons, and the per-trial points change with them), and a wider field of view makes both worse - the bearings
prefer a narrower picture than 96, in line with A2's second round. Had these been the held-out trials, v2 at the
measured field of view would fail rule (b) (10.1 > 6 m).

**The other gate.** Two counted points in one trial: 3 of 18 (at the measured field of view), angles between them 23,
53 and 104 deg seen from the route; in two of the three the nearer point is 21-22 m from the gate the player used. No
verdict (rule: needs 3 trials with both and a known truth); nothing here fixes a route's rotation yet.

**Fair play.** Frames only in the power window and while the own status was healthy / injured; colour gate; nothing of
a rejected blob kept (scan files hold accepted (x, h) and reason counts); no picture kept; all video read from copies
for the new sessions and read-only in place for round one's (finished) sessions.
