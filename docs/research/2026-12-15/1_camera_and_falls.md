# Camera cuts, carries, hooks and falls - measured on the owner's recordings (lane m12/camera, 2026-12-15)

Question (the owner's observations): (1) the camera sometimes CUTS on pickup / hook / unhook; (2) while
carried the player moves with no key held; (3) after a fall survivors stagger and movement keys do almost
nothing for a moment, maybe longer for higher falls.

Data: the 24 learn sessions with video in the owner's recordings folder (read only; no digest run, nothing
written there), 28 trials longer than 60 s, 4.94 trial-hours. 16 desktop sessions (1920x1080, FOV 95,
13.5-15 fps except three starved ones at 3.5-7 fps), 8 laptop sessions (2560x1600, the 16:9 trial picture
letterboxed, 11.4-13.2 fps). Statuses: the digested `trial_timeline` evidence (or the live events when they
are fuller), debounced into 233 status changes: own->downed 59, downed->carried 51, carried->hooked 49,
hooked->own 37, own->carried 14, carried->own 14, downed->own 6, carried->downed 2, hooked->carried 1.
Times below are relative to the HUD READING of the status change (the reader lags the screen).

**Held out:** 8 of 24 sessions (9 trials, 1.69 h): 2026-11-10_165507, 2026-11-11_174648,
2026-11-12_222953, 2026-12-14_164517, 2026-12-14_200702, 2026-12-14_204348, 2026-12-14_210756,
2026-12-14_225434. Every threshold was chosen on the other 16 before the held-out numbers were computed.
Frames were looked at only in the lane's scratch folder; none are in git or here.

How things were judged:
- **By eye:** strips of every frame from -2.5 s to +2 s (hooks) or -3 s to +1 s (unhooks) or -2 s to +3 s
  (pickups) around each held-out change, 120 px per frame; contact sheets of the lowest-correlation frame
  pair around every development hook.
- **Picture vs mouse:** per frame pair, the top-band cylinder yaw of the picture (perception/motion_flow)
  against the counted mouse turn of the same pair (input trace, 25 ms picture latency, 0.1087 deg/count
  desktop, 0.1324 laptop); pairs >= 2 s from any status change, sessions >= 10 fps.
- **Heading change across a transition:** ORB matches between frames before and after
  (perception/view_shift heading_loss), and the chained picture yaw over the carried span.
- **Cut detector:** perception/camera_cut.py (section B).

## A. Findings

### A1. Who drives the camera, per status

| HUD status | frames | frames with counts | picture turns, no counts | picture/count ratio, median (IQR) | pairs |
|---|---|---|---|---|---|
| healthy | 105,735 | 38 % | 2.0 % | 0.84 (0.58-1.03) | 14,410 |
| injured | 57,996 | 42 % | 1.4 % | 0.82 (0.55-1.01) | 8,623 |
| downed | 5,437 | 20 % | 0.5 % | 0.80 (0.63-0.94) | 288 |
| carried | 4,150 | 5 % | **10.8 %** | 0.71 (0.04-0.90) | 16 |
| hooked | 16,721 | 18 % | 0.6 % | **0.10 (0.00-0.71)** | 685 |

(The ratio is below 1 in every state because the top band also holds near scenery, which follows the camera
with a gain below 1 - CLAUDE.md "tracked far points"; only the comparison between states matters here.)

- **Downed: the camera is the player's.** Same ratio as healthy. A ~180 deg turn right at a down that looked
  like a cut was the player's own mouse (-57, -61, -48 deg counted in three consecutive frames).
- **Carried: the camera is not the player's.** Few counts, and the picture turns without counts in 10.8 % of
  the measurable frames (5x healthy). Over the 28 carries in which the mouse counted less than 5 deg, the
  picture yaw chained over the measurable frames (median 70 % of the carry) turned 47 deg in absolute terms
  (IQR 29-65), net |22| deg median, 117 deg at most. That is a LOWER bound: the swing after the lift and the
  hook cut are the unmeasurable 30 %. Median carry 9.1 s (IQR 6.2-11.2, max 20).
- **Hooked: new, and it contradicts the heading audit's "hooked ratio 0.94".** The picture follows the mouse
  only within a small range: median ratio 0.10, bimodal. Three trials (2026-11-10_155752,
  2026-11-09_222643, 2026-11-10_165507) show 100-400 deg of counted turn while hooked with 1-100 deg of
  picture turn in no consistent direction (165507: counted -110 deg, picture +1 deg). The hooked camera is
  clamped; counts while hooked are not a heading.
- Observation (2) "carried = moving with no key" is confirmed by the picture: the scene moves and turns while
  keys and mouse are idle. That is what `localizer._on_status` / `track.Carry` already assume.

### A2. Transitions, judged by eye

| transition | judged | hard cut | what the camera does | offset from the HUD reading |
|---|---|---|---|---|
| carried -> hooked (held out) | 15 of 15 | **15** | hard cut to a scripted view of the hook | 14 timed: **-1.0 to -1.7 s, median -1.34 s**; 1 already cut before -2.5 s |
| carried -> hooked (development) | 27 | 21 seen in -2.3..-0.7 s | same | -0.8 to -2.0 s (lowest-correlation pair) |
| downed -> carried | 5 (3 held out, 2 dev) + 4 by ORB | **0** | holds still ~2 s during the lift (ORB 2-8 deg change, 0 counts, 4 of 4), then swings behind the killer within ~0.3-0.5 s | swing at +1.0 to +2.6 s |
| hooked -> own (held out) | 10 | 9 of 10 show a jump | a snap to a new angle, often a second move when control returns | first -0.8 to -1.8 s; second -0.1 to +0.9 s |
| own -> downed | dev strips + detector | 0 seen | a fast drop of the camera at the hit (~-1.2 s), continuous | - |
| hook struggle phase | 6 trials (dev + held out) | 2 cuts each | two cuts ~3 s apart | about +3.3 s and +6.3 s after the hooked reading (2nd hooks) |
| end of the intro fly-by | every trial | yes | - | - |

So observation (1) is: **the hook cuts, the pickup does not, the unhook jumps.** The unhook snap keeps the
heading roughly in the one case that could be measured (2026-11-10_155752: dy +11 px, aligned correlation
0.20); in general the views before and after share too little to tell.

### A3. Heading change across transitions (what could be measured)

ORB heading loss (gain-free, view_shift.heading_loss with relaxed limits) on 21 transitions of the first
development sessions: measurable (>= 5 consistent matches) in 4 of 6 pickups (-7.4, +7.9, +2.4, -5.0 deg
with 0 counted: the lift itself keeps the heading); 0 of 6 downs, 0 of 4 hooks, 0 of 3 unhooks, 0 of 2
carried->own. Chained band yaw residuals are too noisy in chases (median |residual| 23 deg before the
change) to bridge a transition. **The heading across a carry + hook + unhook is not measurable from the
picture with these tools** - it is unknown, not "small".

### A4. Falls (observation 3): not supported, not refuted

Three candidate searches, all on own-status frames with a movement key held:
1. a strong vertical phase-correlation shift followed by near-zero translation;
2. band flow: the near ground (low band) rising faster than the far scenery for >= 0.6 s (168 candidates in
   4.94 h), ranked by low `translating_prob` in the 1.5 s after, keys still held;
3. the top 24 of (2) on contact sheets, two of them frame by frame.

Result: **no fall was verified.** Of the 24: stairs (5), crouch-walking in grass (4), working / healing at an
object, vaults and chases (the rest), and ONE possible drop (2026-11-12_222953 at 394.35 s: the camera drops
from a raised walkway into a room; afterwards W+A stay held and the character moves on within ~0.5 s; whether
that was a stagger cannot be judged at this resolution). Earlier passes with (1) gave grass walking, healing at
a rock, diving into grass and a pallet chase. Stagger duration and residual speed: **not measured** - no
verified example. No fall detector is shipped. What would settle it: section D.

## B. Camera-cut detector (perception/camera_cut.py, NOT wired)

`CameraCutDetector.update(gray, ts_ns, counted_turn_deg=None, camera_is_players=True) -> CameraCut | None`,
pure numpy/OpenCV, tests draw their own images (`tests/test_camera_cut.py`, 11 tests).

Rule (per pair of consecutive analysis frames, 160-px grey, HUD edges cropped): the pair is unexplained by a
translation (aligned NCC < 0.45 after phase correlation, peak < 0.25); both pairs that span it are
unexplained too (< 0.40: a flash is not a cut); each side is explained by the better of its two pairs
(>= 0.45: one shaking frame next to the cut is allowed, a chase is not); the cut pair is >= 0.35 below the
weaker side; a counted mouse turn >= 5 deg vetoes it only while the camera is the player's (not carried /
hooked); no decision across a gap > 0.3 s; 0.3 s refractory. Two frames of latency.

Tuning (development sessions only): the first rule (stable >= 0.70 before, >= 0.60 after, veto always)
found 6 of the 21 development hook cuts confirmed by eye; the misses were a shaking frame before the cut, a
camera still moving after it, and mouse counts during the carry (the owner moves the mouse while carried:
8 of 21 cuts had >= 5 deg counted on the cut pair). No setting separated cuts from the rest cleanly:

| rule (dev) | dev hook cuts found | own-state hits > 10 s from any status change |
|---|---|---|
| v1 (shipped first) | 6 / 21 | 26 in 2.65 h |
| v3, cut 0.45, skip 0.3, side 0.55 | 10 / 21 | 15.5 / h |
| **v3, cut 0.45, skip 0.4, side 0.45 (shipped)** | 13 / 21 | 26.0 / h |
| v3, peak 0.4, skip 0.5, side 0.45 | 16 / 21 | 41.9 / h |

**Held out** (the shipped class run over every stored frame, counted turns and HUD camera owner given):

| measure | held out (9 trials, 1.69 h) | development (16 trials, 2.65 h) |
|---|---|---|
| hook cuts timed by eye, found within 0.2 s | **7 / 14** | - |
| carried->hooked with a hit in [-2.5, +0.5] s | 8 / 15, median -1.28 s | 19 / 27, median -1.27 s |
| struggle phase: carried->hooked with a hit in [+2, +9] s | 8 / 15, median +6.2 s | 15 / 27, median +6.4 s |
| hooked->own with a hit in [-2.5, +1] s | 4 / 11, median -1.74 s | 15 / 21, median -1.43 s |
| downed->carried with a hit in [-1, +3.5] s (the swing) | 3 / 19 | 5 / 26 |
| own->downed with a hit in [-2.5, +1] s | **0 / 18** | 1 / 35 |
| hits in own states > 10 s from any status change | **43 = 25.4 / trial-hour** | 69 = 26.0 / h |
| hits while carried / hooked > 10 s from a change | 22 in 0.19 h (long hooks: the struggle phase starts ~60 s in) | 40 |

What the own-state hits are (10 viewed by eye on development trials): the killer grabbing the player (a real
transition), the camera boom hitting a wall, a tree, hair or a doorway (heading kept), status misreads during
sacrifice cinematics, a fade to black at death, one unclear Entity view. They are real picture
discontinuities, but not heading resets. Precision for "a scripted camera" therefore depends on gating by
the HUD status; ungated it is low.

Cost: 0.21 ms per frame on the 160-px grey (225,173 frames timed), about 0.3 ms with the resize from the
1280-px analysis frame: 0.5 % of one core at 15 fps.

Verdict: the detector is **cheap and correct where it fires, with 50 % held-out recall at hooks**. Its only
unique information is the hook moment 1.3 s before the HUD and the unhook moment ~1.5 s before it. It is
not needed to know WHO drives the camera - the HUD status already says that.

Proposed event (for the lead; `core/events.py` was not touched):

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class CameraCutObserved(Event):
    """The trial picture jumped to an unrelated view (perception/camera_cut.py). ts_ns: first new frame."""
    prev_ts_ns: int = 0             # last frame of the old view
    ncc: float = 0.0                # aligned correlation of the cut pair
    skip_ncc: float = 0.0           # the larger of the two pairs spanning it
    camera_is_players: bool = True  # HUD status at the time: False while carried / hooked
```

Published from the screen pipeline's in-match path (the gray it already makes), with
`camera_is_players` from the latest own status; the counted turn is not available in perception, so live the
flick veto would need the input snapshot or move to the consumer. Replay: the event is reproducible from the
stored video. Tool: `tools/camera_cut_bench.py <session dirs> [--knowledge <dir>]` (read only).

## C. What localization can do with this (numbers)

1. **Heading after a carry: unknown, spread uniform.** The picture turns without counts during the carry
   (A1), the lift swing and the hook cut are unmeasurable, the heading across carry + hook + unhook could not
   be measured once (A3). `CARRY_PSI_KEEP = 0.3` / `CARRY_PSI_SIGMA_DEG = 30` is NOT supported by any
   measurement; if `CARRY_LOSES_HEADING` is switched on, keep 0 % of the old heading. The pickup itself keeps
   the heading (4 of 4 measured within 8 deg) - the loss happens AFTER the lift, so a carry that ends within
   ~2 s of the carried reading (a missed pickup, a wiggle-free during the lift) may keep it; untested.
2. **Do not integrate mouse counts while hooked** (picture/count ratio 0.10, 100-400 deg of counts with no
   matching picture turn). `track.integrate` uses the cumulative yaw `tr.yaw * deg_per_count` without a
   status gate, so the counts of a hook are added to the heading of every later sample. Irrelevant while the
   heading is lost at the carry anyway; it matters for any heading kept across a hook and for turn-scale
   closures that span one (`mouse_yaw` already excludes hooked time).
3. **Downed: keep integrating counts** (ratio 0.80 vs 0.84 healthy); a down is not a cut (0 / 18 held out).
4. **A camera cut in an own state is not a heading reset.** Ignore it unless the HUD status is carried /
   hooked or a change is within ~2 s.
5. **The carry radius is too large by about 3.3 s of carry speed.** The camera holds still (no translation,
   ORB change 2-8 deg) for the lift, ~2 s after the carried reading (swing at +1.0 to +2.6 s; 4 pickups
   measured, 5 seen by eye), and the hook animation starts at the
   hook cut, 1.34 s (1.0-1.7, n = 14 held out) before the hooked reading. With the default carry speed
   3.68 m/s: `radius = carried * max(0, carried_s - 3.3)` instead of `carried * carried_s`; for the median
   9.1 s carry that is 21 m instead of 33 m (an upper bound still: the killer's path is not straight). The
   2 s lift is the weaker number (n = 4-5); a hook cut seen by the detector could end the carry exactly when
   it fires.
6. **Control returns before the HUD says so after an unhook:** the camera snaps at -0.8 to -1.8 s and moves
   again at -0.1 to +0.9 s; mouse control was seen back ~0.9 s before the reading (n = 1). Starting own-state
   dead reckoning at the reading loses under 1 s of movement - not worth a change yet.
7. **Falls:** nothing to model until a fall is verified (A4).

## D. Not judged, and what would settle it

- **Falls / stagger:** one recording would settle it. In a public match with Learn mode on, drop off a high
  ledge on purpose 2-3 times (an upper floor of a main building, a raised walkway) and press **F6** ("I am
  changing floor here", already approved) at the moment of the drop; keep W held for 3 s after landing.
- **Heading across carry + hook + unhook:** not measurable from the picture with ORB / band flow here. A
  landmark seen before the pickup and after the unhook (place recognition) is the only way.
- **Starved sessions** (2026-11-09_183932, 2026-11-10_224642, 2026-11-10_231840) are in the inventory but
  excluded from rates (< 10 fps).
- **Laptop (16:10):** the trial picture is letterboxed to 16:9; the crop is a fraction of the frame, so the
  letterbox rows are partly inside it. The held-out set includes 5 laptop sessions; recall there (3 of 9 hook
  cuts) is lower than on the desktop (4 of 5) - a hint that the lower frame rate (11-13 fps: the camera moves
  more per frame around the cut) or the letterbox costs recall, too few to call it a difference.
- **Not seen at all:** killer HUD, lockers (grab from a locker), wiggle-free / pallet-stun / flashlight
  escapes from a carry (carried->own: 14 changes, not judged by eye), the Entity's second-stage animation
  at the start of a struggle phase on a FIRST hook (~60 s in).
- Thresholds were tuned on 21 development hook cuts; a larger by-eye set (all 49 hooks) would tighten the
  recall figure (7 / 14 held out has a wide interval: 23-77 % at 95 %).
