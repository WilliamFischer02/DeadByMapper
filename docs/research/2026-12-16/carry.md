# How far, and which way, does the killer carry the player? (lane m16/carry, 2026-12-16)

Owner (2026-12-16): "the program should try to interpret the distance a killer carries the player so the route doesn't become
as easily offset by that event." Until today a carry gave only a radius (`route_edit.gaps_from`: 3.68 m/s x carried time) and the
heading after it was free (`route_edit` pieces, `track.Carry`, `BREAK_PSI_KEEP = 0`).

Labels: MEASURED (a number on the owner's recordings, sessions named), READ (URL), GUESS. Data: the owner's learn sessions
(read only; the newest folder, 2026-12-16_130138, left alone), statuses from the digested `trial_timeline`, debounced (a status
that held < 1 s is dropped). Frames were decoded only with DeadByDaylight-Win64-Shipping.exe not running (checked with
`tasklist /FO CSV /NH` before every session; the check was verified True on running long names), only inside
`playback.safe_video_windows`, and looked at only in the lane's scratch folder (two contact sheets, name column blacked out).
**Fair play:** during a carry the killer is on screen. Every measurement masks a FIXED centre column (x 0.32-0.68, y > 0.18 of
the 16:9 box) where the own character and the carrier stand, plus the HUD edges and the name column. Nothing about the killer is
detected, stored or reported; only the camera's own motion comes out.

Tools: `tools/carry_probe.py` (committed, read only), `localization/carry_motion.py` (committed, pure, NOT wired).

## Short answer

1. **The heading is NOT lost in a carry, nor across the hook.** The game keeps the camera's direction from ALL mouse counts -
   while carried, and while hooked when the view itself is scripted or clamped - and the view returns to it after the unhook.
   From the end of the carry to 0.3-6 s after the unhook the picture turned by the sum of all counts (mod 360) within
   **1.5 deg median (10 well-matched cases, 9 within 4 deg, max 15.6)**; in the 19 cases with >= 20 deg counted while hooked,
   11 were within 10 deg with all counts and **0** with the hooked counts dropped (MEASURED). Shuffling the counts between carries
   gives 5.5 deg median (p5 3.4) against the real 1.5. So: keep integrating the hooked counts (`camera_owner.DROP_CLAMPED_* =
   False`, as today) and keep the counted heading across a carry with **sigma ~14 deg** (heavy-tailed), not a free rotation.
2. **What a carry loses is position, and the picture reads it.** Straight distance pickup -> end of the walk: **median 10.2 m
   (IQR 4.9-17.2, p90 22, max 37 m)** on 101 carries; path 21 m median; straight / path **0.60** (IQR 0.42-0.74). Today's radius
   (3.68 m/s x carried time, median 39 m) is 3.5x the typical carry; no carry used more than 0.87 of it (MEASURED).
3. **On truth it helps.** On the 6 trials with a picture-confirmed revisit across a carry, adding the measured carry vector
   shrank the revisit error in 5: 32 -> 8, 18 -> 14, 61 -> 51, 84 -> 32, 21 -> 1.5 m; one grew 24 -> 44 m. Against the same
   vectors turned to random bearings (500 draws) the measured ones rank 0.00-0.08 in 4 of 6 (combined Fisher p ~ 0.001).
   The owner's pins of 2026-12-15_221311 (5 pins, one rigid fit): RMS 34.3 m without carries, **16.1 m** with the two measured
   carry vectors (random bearings: median 39.7 m, rank 0.05). Few pairs: the covariance cannot be calibrated on them.
4. **Without the picture** (live today): the straight distance is ~1.5 m/s x the walkable time (median), **2.9 m/s at p95**
   (chosen on half of the sessions, covers 98 % of the other half), in a nearly free direction.

## 1. The carries and hooks in the recordings (MEASURED, timelines only)

45 sessions, 116 carries (84 laptop, 32 desktop). Before: downed 95, injured 17, healthy 4 (a grab). End: **hooked 90**,
injured 21, downed 5 (a drop). Carried -> hooked: **10.8 s median** (IQR 8.7-13.3, 3.8-21.0). The 21 "carried -> injured": 3
lasted 18-20 s (wiggle-free: 16 s base, READ below), 6 lasted 7.5-12.5 s (a rescue or a misread), 12 lasted 1.2-4.4 s (most
likely misreads or a drop in the lift) - **not judged by eye**. Hooks: 90; hooked -> own (unhooked) 68 (median 24.4 s, IQR
13.3-35.8), dead 14, trial end 8.

Measured with the picture: **101 carries in 40 sessions** (80 laptop, 21 desktop; 72 down->hook, 9 grab->hook, 20 without a
hook). Not measured: 8 outside the safe windows (fail closed: spectate / no opening), 5 in starved recordings (< 10 fps:
2026-11-10_224642, 231840), 2 with less than half of the pairs measurable.

Where the camera is (frame-pair geometry, below):

| moment | MEASURED |
|---|---|
| lift after a down: the camera starts to translate | **1.53 s** after the carried reading (median, IQR 0.80-1.84, n 85) - shorter than the 2.0 s assumed (`camera_owner.CARRY_LIFT_S`, n 4-5) |
| after a grab (healthy / injured -> carried) | at once (median 0.00 s, max 0.52, n 16) |
| the killer walks | the camera translates in **77 %** of the walkable time (IQR 66-87 %) |
| hook cut | this lane's crude rule (first pair with parallax > 150 px in [-4, +0.5] s): -2.47 s median (IQR -2.95..-1.08, 71 of 81). The by-eye number of m12/camera, **-1.34 s** (n 14), is used |
| hooked phase | 24 s median before the unhook (above) |

**Who turns the camera while carried?** The picture yaw follows the counts where there are counts (53 pairs with > 2 deg
counted, median ratio 0.80; own camera 0.92 on 514 pairs). Without counts (6522 carried pairs), 10.7 % of the pairs turn by
more than 1 deg (the 10.8 % of round 7) but the median is 0.08 deg: the "47 deg absolute turn per carry" measured with the band
yaw (docs/research/2026-12-15/1_camera_and_falls.md A1) was parallax read as a turn. Net uncounted turn over a carry body:
|median| **8.9 deg** (IQR 2.9-18.5, p90 30, max 123), against 1.3 deg per window on the own camera with no counts (151 windows):
real or the estimate's error in carry views - not separable here, kept as heading uncertainty, never applied. While hooked
the picture followed the counts with median ratio 0.95 on 1312 pairs (> 2 deg counted) - in conflict with round 7's 0.10 (band
yaw); unresolved, and irrelevant for the route (point 1: the counts are kept in any case).

## 2. The distance

**Speed (READ).** https://deadbydaylight.wiki.gg/wiki/Movement_Speeds (read 2026-12-16): "Whenever any Killer is in the Carrying
state, their Movement Speed is set to a new value of 3.68 m/s" (92 % of 4.0); no killer is listed as different (Nurse 1.1.2 and
Pig 3.2.1 were brought to it). Agitation: 3.9008 / 4.1216 / **4.3424 m/s** (tiers I-III; the same wiki's
https://deadbydaylight.wiki.gg/wiki/Carrying says +14/16/18 %: the two pages disagree on tiers I-II, agree on +18 % at III). Iron
Grasp, Mad Grit, Breakout do not change the carrier's speed; no Haste / Hindered value for carrying is given. Wiggle-free:
16 s base. Caveat: a community wiki (no BHVR patch note read); its changelog links reach 9.6.0 while the game is 10.2.x, so a
later change is not excluded. 3.68 m/s is the value; 4.34 m/s the hard bound.

**Path and straight distance (MEASURED, 101 carries).** Path = 3.68 m/s x the time the camera translates: median 21.2 m (IQR
12.9-28.7, max 57). Straight distance pickup -> end of the walk (the hook cut, or the end reading): **median 10.2 m (IQR 4.9-17.2,
p90 22.2, max 37.8)**; ratio straight / path **0.60** (IQR 0.42-0.74, n 93 with path > 5 m). Carries without a hook (n 20):
3.7 m median. Direction relative to the pickup heading (74 with > 5 m): ahead 25, side 32, behind 17 - close to free.

| limit for the straight distance | development (20 sessions, 50 carries) | held out (20 sessions, 51) |
|---|---|---|
| today: 3.68 m/s x carried time | covers 50/50, median 38.8 m | 51/51, 39.0 m |
| 3.68 m/s x walkable time (lift 1.5 s after a down, hook cut 1.34 s) | 49/50, 28.6 m | 51/51, 31.2 m |
| **2.9 m/s x walkable** (dev p95 2.91) | - | **98 %** covered |
| 1.5 m/s x walkable (median: TYPICAL) | - | 63 % |

The one development carry beyond 3.68 m/s x walkable reads 4.10 m/s: the hard bound uses 4.34 m/s (Agitation III).

## 3. Direction and heading from the picture

**Method** (`tools/carry_probe.py`). Every stored frame from 4 s before the carried reading to 3 s after its end (6 s after the
unhook) is paired with the next: RootSIFT (1500 points, 640 px, the fixed mask), essential matrix with the game's FOV as
intrinsics (MAGSAC, 1 px), pose recovered. Out: the camera yaw about the vertical (pitch 14 deg), the direction of travel
relative to the camera, the parallax left after the rotation (translating when > 2 px; own camera standing 0.05-0.5 px), a pair
valid with >= 25 inliers and < 60 px parallax. Checked on 151 own-camera windows (12 s, healthy / injured, no interaction, >= 3 s
from a status change; 40 sessions): yaw vs counts per window **gain 0.91** (IQR 0.78-0.97: the counts' turn rate itself varies by
session, CLAUDE.md), yaw with no counts while walking: median 0.00 deg, p95 0.5 deg per pair; travel with W held: **median
-0.2 deg, IQR -4.9..+4.1** (n 5119). Coverage inside carries: 94 % of the time (IQR 89-97 %). Cost: ~47 ms per frame pair incl.
decoding (74 s for 1570 pairs) - offline only; live at 15 fps it would be ~70 % of a core for the length of a carry.

**Across the hook** (end of the walk vs 0.3-6 s after the unhook, best pair by inliers): a match in 32 of 81 hooked carries, 6
with >= 8 occupied grid cells, 10 with >= 7. Error |picture - counted| (mod 360):

| match quality | n | all counts: median, <= 10 deg | hooked counts dropped | "no turn" control |
|---|---|---|---|---|
| >= 7 cells | 10 | **1.5 deg, 9** | 7.2 deg, 6 | 3.3 deg |
| 5-6 cells | 11 | 10.1 deg, 4 | 31.2 deg, 1 | 11.0 deg |
| < 5 cells | 11 | 47 deg, 4 (unreliable) | 153 deg, 0 | 51 deg |
| any, >= 20 deg counted while hooked | 19 | **11 within 10 deg** | **0** within 10 deg | - |

The well-matched cases have small net turns (selection: the views overlap), so "no turn" is close there; the cases with large
hooked counts separate the hypotheses (e.g. 2026-12-15_201310: 308 deg counted while hooked, picture -6.2, all counts -8.3 mod
360; without the hooked counts 49.7 deg off). The heading audit's "+139 / +165 deg on Azarov" (2026-11-09_222643): its one
measurable hook here reads picture 22.8 vs all counts 12.7 (10.1 deg, 5 cells).

**Truth for the position: revisits and pins.** The m14 lane's picture-confirmed revisits across a break (`pairs.jsonl`, ORB >= 60
inliers between two interaction stops): 9 pairs in 7 trials, 3 of them share one carry (2026-12-14_210756), one trial is starved
(2026-11-10_231840, carry not measurable) -> **6 independent trials**. Dead reckoning as the app builds it (`track.integrate`,
each PC's turn rate), the counted heading kept, plus `carry_estimate` rotated by the counted heading at the pickup:

| trial | walked | carries (measured straight) | error without -> with | random bearings: median, rank | Mahalanobis (carry cov + DR 3 m + 9 %) |
|---|---|---|---|---|---|
| 2026-11-10_165507 | 780 m | 25.7 | 32.2 -> **8.4** | 40.5, 0.05 | 0.24 |
| 2026-12-14_204348 | 155 m | 6.8 | 18.1 -> 14.4 | 18.5, 0.29 | 1.75 |
| 2026-12-14_210756 | 608 m | 10.8 | 61.0 -> 50.8 | 62.1, 0.08 | 1.88 |
| 2026-12-15_220254 | 404 m | 20.8, 3.4 | 23.5 -> **44.1** | 30.9, 0.91 | 2.35 |
| 2026-12-15_221311 | 405 m | 37.4, 27.9 | 84.5 -> 32.4 | 89.9, 0.04 | 1.66 |
| 2026-12-15_222445 | 165 m | 22.5 | 21.0 -> **1.5** | 30.9, 0.00 | 0.16 |

Owner's pins, 2026-12-15_221311 (generators 111 / 135 / 229 / 364 s, gate 421 s; one rigid fit, scale 1): RMS 34.3 m without
carries -> **16.1 m** with them (residuals 17 / 17 / 13 / 22 / 6 m); random bearings median 39.7 m, rank 0.05. With a free
scale: 19.4 -> 14.7 m (scale 0.27 -> 0.71). Note: the revisit pair 135 s -> 364 s says "same place" while the owner's pins put
them 20 m apart - one of the two truths is wrong there.

Is the counted heading right after the carry on these trials? Letting a free turn act on everything after the last carry, the
best turn is 10, 60, -85, -35, 0 deg (and 125 on 204348, unconstrained) - but over 155-780 m of walking the dead-reckoning
heading drifts by itself (CLAUDE.md: jumps of 10-25 deg); revisits cannot separate the hook from that. The direct measurement is
the cross-hook table above.

**What could not be scored:** the carry covariance (every closure is dominated by dead reckoning: DR sigma 8-34 m against
2-5 m for the carry; Mahalanobis median 1.7 against 1.18 expected - consistent within 2.4 sigma, not a calibration); the hook cut
time by this lane's rule (crude); the 21 carries that ended "injured" (not judged by eye); whether the uncounted turn in the
carry body is real.

## 4. `localization/carry_motion.py` (NOT wired, `CARRY_MOTION_ENABLED = False`)

`carry_estimate(pairs, *, carried_s, ended_on_hook, after_down=True) -> CarryEstimate(dx, dy, dheading, cov, limit_m,
soft_limit_m, path_m, measured, uncounted_deg, source)`; frame of the counted camera heading at the pickup (+x right, -y ahead);
`to_route_frame(est, heading_deg)` turns it onto the route. `dheading` is always 0 (the counts are kept), its variance
`HEADING_SIGMA_DEG = 14` squared. With the picture (>= 60 % of the carry measured) the vector is the walk read from the picture on
the COUNTED heading (on the revisits the picture's own heading was as good or worse: 8.4 vs 20.8, 1.5 vs 5.0, 32.4 vs 29.0 m) and a
component covariance (travel 6 deg per pair, speed 10 %, heading 14 deg / sqrt 3 across, unseen time, 2 m floor): sd 2.8 m median
over the 101 carries. Without: a centred ring, sigma^2 = (1.5 m/s x walkable)^2 / 2 + 4 per axis (held out: 1 sigma covers
45 %, 2 sigma 100 % - conservative). `limit_m` = 4.34 m/s x walkable (hard); `soft_limit_m` = 2.9 m/s x walkable (p95).
`walkable_s` = carried time - 1.5 s lift (after a down only) - 1.34 s (ended on a hook). Tests: `tests/test_carry_motion.py`.

## 5. What the solver / localizer should use now

- **Heading: keep it across carries and hooks** (counted, all counts incl. hooked): sigma 14 deg with a heavy tail (a robust
  loss or ~10 % outliers; 1 of 10 good matches was 15.6 deg off, weaker matches worse). Today's pieces with a free turn at every
  carry throw this away; that is what turned 2026-12-15_221311's stretches by 143-175 deg. Never switch `DROP_CLAMPED_*` on.
- **Position, offline with the stored video:** `carry_estimate` (via `tools/carry_probe.py`'s pairs; a learner would need a
  version bump and the owner's OK). **Live / no picture:** `Gap.limit_m` = 2.9 m/s x walkable as the working limit (p95, hard
  4.34 m/s x walkable), typical 1.5 m/s x walkable, direction free - instead of 3.68 m/s x carried time (median 39 m -> 23.6 m
  soft, 35 m hard, typical 12 m).
- 2026-12-15_221311: the measured second carry is 27.9 m (soft limit 38 m); the "72 m" the reference solver needed there is not
  a carry - the misfit is in the pins or the dead reckoning around it.

## 6. Next

- A bench row before anything steers: the localizer's false-LOCKED rows with the heading kept across carries (a kept heading is
  a stronger constraint than a free one - the worst bug hides in new evidence paths).
- More truth: a revisit across a carry is rare (6 trials). In the next public matches, F9 at each generator touched is enough;
  a hook in the middle of a trial between two touched generators gives one more pair.
- Live: subsample the two-view to ~5 Hz during a carry (~25 % of a core for ~10 s) - only after the offline gain is benched.
