# Localization - how the dot knows where you are

## The problem
DBD exposes no position to outside programs (and we will not read memory). What we have:
1. **Your inputs** (Raw Input): WASD/sprint/crouch keys and raw mouse counts - the same counts the game
   receives.
2. **Speeds** (datamined): run 4.0, walk 2.26, crouch 1.13, crawl 0.7-1.05 m/s.
3. **Your screen**: whether the camera is actually translating (optical flow), and when you
   *interact* with known objects (generators, exit gates).
4. **The map**: walkable area (bounds minus solid structures) and the *possible* spots of generators
   and exit gates.
Unknowns at spawn: where you are AND which way the camera faces in map terms. Mouse counts only give
*relative* yaw.

## Motion model (dead reckoning)
Survivors move relative to the camera. With yaw_rel = counts x deg_per_count:

    world heading = psi + k * yaw_rel + intent(WASD)        (degrees, clockwise from map-up)
    displacement  = s * speed(gait) * dt * [moving]

- `psi` = unknown offset between camera yaw and map north (estimated);
- `k` ~ 1 = yaw-scale correction absorbing calibration error;
- `s` ~ 1 = speed-scale correction absorbing haste/hindered;
- gait from keys + perceived status: LOCKED while interacting/hooked/in a locker, CRAWL when downed,
  CARRIED = unknown direction (persistent random heading per particle; the breadcrumb stands still,
  wiggle keys are not movement; the outline grid diffuses by carry speed x duration when it ends),
  IDLE with no keys.
- **Stuck gate:** optical flow publishes `translating_prob`; below 0.35 nobody moves (holding W into a
  wall). It is a shared decision, never a per-particle coin flip (that biases every particle's speed).
- Input only counts while the camera is controlled (`InputFocusChanged`: window focus, menu overlays).

## Particle filter (Monte Carlo Localization)
State per particle: (x, y, psi, k, s, log-weight); 5000 particles; numpy-vectorised.
- **Predict** each Tick (60 Hz) with diffusion on psi (1.5 deg/sqrt s), k, s and position.
- **Collisions:** moves into solids/out of bounds slide along walls; the lost distance costs
  log-weight (3 per metre, x translating_prob) - wrong hypotheses walking through buildings die.
- **Landmark update** on `InteractionObserved(generator|exit_gate, active=True)`: mixture of Gaussians
  over the candidate spots (sigma_eff^2 = candidate sigma^2 + ~1 m standoff^2) plus a small floor so a
  missing/mis-authored candidate cannot annihilate the truth.
- **Resample** (systematic) when ESS < 50 %, with small roughening.
- **Estimate:** clusters of particles; report the heaviest cluster, with hysteresis (keep the last
  reported cluster while it holds >= 70 % of the best's mass) so the dot does not flicker between
  hypotheses. Other clusters become tappable "ghost" rings in the UI.

## Global re-localization: PathMatcher (the clever part)
At the first landmark the unknowns are ~13 candidates x 360 degrees - random particles cover that
thinly. So at every landmark event we exhaustively score each (candidate k, psi) on a 1-degree grid:
1. the **breadcrumb** (dead-reckoned relative path, last 90 s), rotated by psi and anchored at k, must
   stay in walkable space;
2. every **earlier landmark event** on that path must land near a candidate of its kind (tolerance grows
   5 % of distance travelled since - dead-reckoning drift).
The posterior over (k, psi) seeds the filter at the first fix, and refreshes 15 % of the population at
later fixes (60-80 % if the filter disagrees or the fix is inconsistent: "sensor resetting"). Cost:
~10-30 ms per landmark, nothing between landmarks.

## User assists (one tap, no typing)
- Tap the map = `UserFix` (2-3 m): the matcher solves the heading from your breadcrumb.
- Tap a ghost ring = confirm that hypothesis.
- (M7) drag from the dot = `UserHeadingFix`.

## Status shown to the player
| Status | Meaning | Pane |
|---|---|---|
| NO_MAP | map unknown / no layout data | breadcrumb trail around a centred dot |
| NO_FIX | map known, no landmark yet | breadcrumb + "repair a generator or tap your spot" |
| SEARCHING | multimodal; on outline maps also "the best placement so far" once a generator / gate was worked on (`Localizer._grid_anchor`) | ESTIMATE: dot + wide halo + ghost rings, route and finds drawn through it |
| CONVERGING | best cluster >= 40 % mass, sigma <= 6 m | dot + halo, trail |
| LOCKED | >= 75 % mass and sigma <= 3 m | crisp dot + heading cone + trail |
| LOST | was locked, sigma > 12 m | halo grows, next landmark re-locks |

On maps located through the outline (no or only learned candidates) LOCKED additionally needs the
outline grid to put >= 75 % of its mass within 5 m of the dot - the filter alone may not claim it.
Since round 3 three more rules hold for every published pose (details in "Round 3" below):
- **the route must fit the map** (absolute fit): when the dead-reckoned route fits inside the outline
  under no placement and no turn scale of the bank, the pane says NO_FIX - no estimate, no hand-over,
  never CONVERGING / LOCKED; a handed-over filter is dropped;
- **the dot never leaves the map**: a map position off the walkable area moves to the nearest walkable
  cell within 3 m; further off it is not published (NO_FIX for that tick);
- CONVERGING / LOCKED / the hand-over need the route to fit well (misfit <= 3 nats per 160 m).
Since round 4 every published pose also says how it may be DRAWN (`display`: none / area / dot,
`localization/display.py`): SEARCHING / LOST is an AREA (soft regions) unless one placement has earned a dot
(mass >= 0.4, twice the next, for 3 s, a limited jump budget); LOCKED / CONVERGING are dots. Details in
"Round 4" below.
Since round 6 LOCKED also needs the placement to be CONFIRMED (`Localizer._hold`): held as the same
placement for 40 m of walking, or confirmed by a fix - a placement a fix against known spots chose among the
filter's hypotheses from before it and left at the LOCKED mass by itself, or one that survived new evidence
about where 10 m or more into its hold. Otherwise the pose stays CONVERGING. Details in "Round 6" below.

## Calibration (deg per count) - learned from normal play, no ritual
`learning/learners/mouse_yaw.py` + `localization/yaw_calibration.py`, measured on learn-mode recordings:
1. Each frame (grey, 640 px wide) is re-projected onto a **cylinder** for a focal length f. On the
   cylinder a pure yaw is an exact uniform horizontal shift of f*yaw at any turn size. Only a band above
   the own character and clear of the HUD is used (rows 20-42 % of the height, |u| <= 40 % of the width).
2. Phase correlation gives the shift; vertical strips are re-correlated around it, and the search
   window is centred on the shift the mouse counts predict (the prior only places the window - the
   peak decides). Without the prior, fast turns (> 1/3 strip per frame at 15 fps) read ~0 (static
   vignette/fog wins).
3. **Which axis is the FOV setting?** With the right f all strips move alike; the quadratic coefficient
   of strip shift vs. angle crosses zero at the true f (bisection). The setting then supplies the exact
   f (flow deg/count scales with 1/f, and the data-only f is parallax-noisy).
4. Latency is the shift that maximises correlation; deg/count = |counts|-weighted median of
   (yaw/frame)/(counts/frame) over frames where no strafe key is held (W-only frames are fine: forward
   motion expands symmetrically). 20-s blocks give independent estimates -> uncertainty.
5. Cross-check: **360-degree closure** inside stationary windows (`input.calibration.
   counts_per_360_from_similarity` reused) - FOV-free and parallax-free; preferred when it exists.
   The ratio flow/closure (orbit-camera parallax) is learned and corrects flow-only sessions later.

Real data (2026-11-09_222643, Azarov, 480 s survivor trial, SurvivorMouseSensitivity 50, FOV 95):
| quantity | value | how sure |
|---|---|---|
| FOV setting axis | **horizontal** (measured focal -> hfov 90-99 deg; vertical reading would be 125 deg) | clear |
| deg/count | **0.0806 +- 0.0108** (1 sigma; ~4470 counts per 360) | flow only, one trial, NOT settled |
| latency input -> captured frame | 15-30 ms | |
| 360 closure | none possible: largest stationary turn ~205 deg | needs a full look-around while standing |
| linearity | per-frame gain falls with turn speed (0.108 -> 0.065 deg/count from slow to fast frames, reproduced by a count-hypothesis NCC scan) | **unresolved**: camera smoothing (harmless for dead reckoning) or a turn-rate cap (not harmless). Folded into sigma as a systematic term |
The 0.04 placeholder the app used so far is ~2x off: on the same trial it moves the reconstructed end
point by 131 m versus 20-35 m for +-1 sigma.

Constants: `MAX_REL_SIGMA_USABLE = 0.25` (a learned value is used by the app - still far better than
the placeholder), `MAX_REL_SIGMA_FOR_USE = 0.08` ("settled"). A learned relative sigma widens the
particles' yaw-scale prior (`Localizer(deg_per_count_rel_sigma=...)`: k ~ N(1, sigma), clipped to
1 +- max(0.2, 3 sigma)).

### Turn-rate prior: the value a trial starts with (round 4, `input/turn_prior.py`, 2026-12-14)
Trigger: a new PC with no knowledge folder, the game at SurvivorMouseSensitivity 50, **FieldOfView 87**
(every recording so far: 95), 2560x1600, 60 fps cap, no Input.ini. The learned rate is filed by settings,
so nothing matched and the app fell back to the 0.04 placeholder (2.6x off). Now `App._apply_turn_rate`
asks `select_prior(knowledge by_settings, game settings, shipped seed)`; a value typed on the calibration
page still wins. The localizer gets the prior's PREDICTIVE sigma (turn-scale bank), unchanged code.

| source (`CalibrationView.source`) | when | sigma |
|---|---|---|
| `learned` | an entry for these settings - also an OLD key (`SurvivorMouseSensitivity=50\|FieldOfView=87`) whose smoothing / frame cap were not recorded | the entry's predictive sigma, + half `CAP_CHANGE_REL` when the cap was unknown |
| `carried` | an entry learned for other settings, transferred (models below) | entry sigma (+) transfer terms |
| `seed` | `data/game/turn_rate_seed.json`: 0.10892 deg/count +- 7.4 % at slider 50, FOV 95 (the three own-camera closures above), `verified: false`, `calibrated: false` | 7.4 % (+) 4 % for another PC / patch (+) transfer terms |
| `placeholder` | no config file (slider or FOV unknown), no seed, or nothing within 100 % | none - the UI says so |

The tightest candidate wins inside a class; `learned` beats everything, `carried` and `seed` compete on
sigma. Wider than 25 % -> handed out AT 25 % (`capped`, the honest one in `rel_sigma_raw`), as the
learner does. `snapshot.calibrated` is true only for `settings` / `learned` (a seed steers, it is not a
calibration of this setup). Transfer models, all UNVERIFIED against the game:
- **FieldOfView**: three equally weighted hypotheses - the engine's FOV scaling is on AND the key is the
  survivor camera's FOV (x FOV_new / FOV_old); scaling is off (x 1); the key is not the survivor's FOV at
  all (x 1; the game's FOV slider, 7.5.0, 87-103, is described as a first-person killer option). In log:
  mean shift log(r)/3, variance (1/3)(2/3) log(r)^2.
- **Slider**: proportional (deg/count x s_new / s_old) - one independent open-source overlay says
  "3344 counts per full turn at 50, the slider scales linearly" (0.10766 deg/count, 1.2 % below our seed;
  `_independent_source` in the seed file) - plus 25 % x |log r| of sigma because nobody here checked it.
- **Smoothing / frame cap** (`MouseSmoothing` = on / off / default (no Input.ini key) / ?, `FrameRateCap`):
  a known change costs 12 % / 5 %, a change to or from unknown / default half, "?" vs "default" nothing.

**This PC (slider 50, FOV 87, no Input.ini, cap 60, no knowledge): `seed`, 0.10577 deg/count +- 9.7 %**
(FOV 95 -> 87 and frame cap ? -> 60). Both readings of the FOV key lie inside one sigma (0.0998 with
scaling on, 0.1089 off / not the survivor's). With the owner's knowledge copied over it would be
`carried`, 0.1058 +- 8.8 %.

**Settings key** (mouse_yaw, `turn_prior.settings_key`): `SurvivorMouseSensitivity=50|FieldOfView=87|
MouseSmoothing=default|FrameRateCap=60`. Evidence and knowledge under the old two-field key are not
re-keyed or orphaned: the aggregate groups by the stored string as before, and every lookup
(`find_learned_entry`, `learned_yaw`, `select_prior`) parses a missing field as "?". The learner version
stays 5: re-extracting an old session would give the same "?" (its meta never held Input.ini).
`extract` also drops stretches the raw-input listener reported as stalled (`input_stall_intervals`,
"input stall N ms" in the `input.raw` health) - absent from older sessions, so their evidence is unchanged.
The game's settings come from the `gamelink.settings` watcher (`GameSettingsObserved`, docs/CAPTURE.md);
a change of a turn-rate key applies at once between trials, else from the next trial, and the latest
event is written into every new session's context.

**First real test of a carried value (2026-12-14, the owner's first two laptop trials).** The trials
started from `carried`, 0.1056 +- 8.2 % (the desktop's 0.1087 at FOV 95, moved to FOV 87). Measured on the
laptop afterwards, three ways that agree: two picture closures in trial 2 (`mouse_yaw`: 0.1324, closure
sigma 0.0023), two returns to a marked generator (round 5: k = 1.237 +- 0.046 -> 0.131), and the
outline-only fit of trial 1 (k >= 1.25). The carried value was **25 % low: 2.7 of its own sigmas, in the
direction none of the three FOV hypotheses allows**. What differs between the two setups is unknown
(Windows pointer speed: 8 / 20 here, 10 / 20 on the desktop, pointer precision off - a game following the
cursor would turn LESS per raw count on the laptop, so that is not it; the mice differ, 1100 dpi on the
desktop, which raw counts do not care about; the optical-flow gain is the same on both PCs, 0.68 and 0.72). Consequences:
- `OTHER_SETUP_REL = 0.20` is added (in quadrature) to anything carried across a FOV difference, the
  only sign of "another setup" in the key: carried / seed at another FOV is now +- 22 %, and the laptop's
  truth is 1.0 sigma from the value it would have started with, not 2.7.
- The laptop has its own learned entry now (`...FieldOfView=87|MouseSmoothing=default|FrameRateCap=60`:
  0.1324 +- 11 %, 2 trials, not settled), so its next trial starts `learned`.
- Open: the settings key holds no resolution, no pointing device and no PC. If the 22 % belongs to one of
  them, a learned entry is silently wrong after such a change. S7 (docs/DATA_COLLECTION.md) on the laptop,
  and the same mouse on both PCs, would tell.

## Dead reckoning checked on the real trial (tools/route_from_recording.py)
- **Camera-relative WASD verified on the picture** (mouse still, cylinder-band flow): W expands the
  view (+7.9 px/rad), S contracts it (-4.5), A moves the scene right (+8.4 px), D left (-6.5 px),
  W+A / W+D combine. Survivors do move in the camera-relative direction of the keys.
- Gaits over 480 s: idle 261 s, run 159 s, walk 52 s, crouch 8 s; path 762 m, extent 86 x 80 m
  (fits inside Azarov's 96 x 144 m outline).
- Movement keys held: the picture shows translation in >= 83 % of frames (forward/back measure only;
  strafes count as 'not seen'), i.e. being stuck / animation-locked while holding keys is real but
  minor. Being carried / hooked late in the trial is not yet known to the localizer from this
  recording (no PlayerStatusObserved) - the vision lane's statuses will lock motion there.
- **Loop closure**: interaction stops at 14 s and 357-362 s show the same generator (79-101 ORB
  inliers, every other stop pair 0-36; verified by eye). Round 1 read the 13.7 m gap after 565 m as
  ~2.4 % drift. **Correction (round 2):** the HUD statuses now known for this trial show the player
  was downed + CARRIED twice between the two stops (198-209 s and 285-291 s, 10.8 s and 6.1 s), so
  the gap includes two unknown carry displacements (up to ~40 m and ~22 m) - it is not a drift
  measurement. With carries frozen (no route motion while carried) the gap is 14.1 m at 0.0806
  deg/count, 2.4 m at 0.090 and 31 m at the learned 0.1017: no conclusion about the turn rate is
  possible from this pair, and the online closure model skips loops across a carry > 14 m.
- Input-only "interact held without moving" stops include heals, not only repairs.

## Global localization from the map outline (maps with bounds, no or only learned landmarks)
`localization/global_match.py` - `StartPoseGrid`: an exhaustive grid over the pose of an anchor point
of the breadcrumb (walkable cells x heading offset). Each 2 m of breadcrumb costs every hypothesis
whose mapped point leaves walkable space by more than the drift tolerance. Every 40 m the grid is
re-anchored at the current point (mass moves to the cell of its current position, psi unchanged,
then a blur for the drift of that stretch), so tolerance stays bounded while evidence accumulates.
Before one place holds 75 % of the mass the pose comes FROM THE GRID: heaviest mode as the dot, the
others as ghost rings (SEARCHING), or the relative breadcrumb (NO_FIX) while nothing stands out. At
75 % the particle filter is created from grid samples and the normal statuses apply; the grid keeps
refreshing 10 % of the particles every 8 m.

Round 2 (2026-11-10) changes, each measured:
- **LOCKED needs the grid to agree.** On the outline path LOCKED additionally requires >= 75 % of the
  grid's mass within 5 m of the dot (checked every 0.5 s). Before, the filter alone could collapse
  onto a wrong pose after the hand-over: with a one-trial turn-rate calibration (15 %) the outline
  path gave **100 % false LOCKED on two of three maps** (bench below). Now 0 %.
- **Turn-rate uncertainty is part of the model** (`grid_feed.py`). A point's tolerance grows by
  sigma_k x |dp/dk| (the breadcrumb's sensitivity to the turn scale since the anchor, accumulated per
  step); each re-anchor widens psi by sigma_k x yaw turned and position by sigma_k x |dp/dk|.
- **Turn-scale bank** (`KBankFeeder`): with an unsettled calibration (sigma > 2.5 %) the grid runs at
  up to 7 turn scales at once (+-2 sigma); a slice's weight = its grid's marginal likelihood (how well
  the route at that scale fits the outline) x the calibration prior x the online turn-scale evidence
  (`turn_scale.py`). Read-outs come from the heaviest slice with its masses scaled by its weight
  (conservative), particles are seeded from all slices with their own k. Slices below 1e-3 weight
  are dropped after 60 m; grid work is queued and run for at most 2 slices per tick.
- **Re-anchor snaps instead of deleting.** A re-anchor target whose 2.5 m cell centre is just outside
  walkable space (a true point 0.6 m inside a wall) used to DELETE that hypothesis' mass (test: the
  truth's mass went to 0). Targets up to 1.5 cells outside now snap to the nearest walkable cell.
- **Carries widen instead of forgetting.** When the HUD says CARRIED -> anything else, the grid is
  re-anchored and diffused by carry speed x duration (3 box passes ~ Gaussian of sigma R/2; psi
  unchanged) instead of being restarted (which threw away all outline evidence so far).
- **Exit gates on the outline** (`outline.py`, maps without gate candidates): opening a gate
  (`InteractionObserved(EXIT_GATE)`) = standing 1-3 m inside the outline (N(1.8 m, 1.5 m) on the
  distance to the bounds edge, 85 % / 15 % uniform); a sighted gate (`ObjectSighted(kind=
  "exit_gate", bearing, range)`) lies ON the outline (sigma 2 m + 15 % of range, 80 % / 20 %
  uniform, each sighting at half weight because they repeat every frame).
- **Speed:** float32 posterior, the outline distance field padded by 20 m and indexed without bounds
  masks: 3-4x faster per update (7-10 ms -> 2.5 ms per point with evidence tracking, ~1 ms without).

| constant | value | why |
|---|---|---|
| `POS_STEP_M` / `PSI_STEP_DEG` | 2.5 m / 4 deg | ~120-160k hypotheses on a 96 x 144 m map; 4 deg = 2.8 m at the 40 m re-anchor distance |
| `GRID_STEP_M` | 2 m | one ~1 ms update per 2 m of route (per bank slice) |
| `BASE_TOL_M` + half a cell | 1 + 1.25 m | outlines and footprints are approximate |
| `DRIFT_FRAC` | 0.04 / m since the anchor | 3 % yaw/speed error + slack |
| `OUTSIDE_COST_PER_M`, cap | 1.2 nats/m, 4 nats per point | one vault / mis-drawn edge can never veto the truth |
| `REANCHOR_M` | 40 m | bounds tolerance at ~3.9 m |
| `LOGP_FLOOR` | 40 nats | a wrongly penalised truth can recover |
| `SNAP_CELLS` | 1.5 cells | re-anchor targets next to walls keep their mass |
| `PAD_M` | 20 m | outline lookups beyond the map saturate the cost long before the pad ends |
| `SUPPORT_K` | 6000 | read-outs use the heaviest 6000 hypotheses; a flat posterior reads LOW, which is conservative |
| `GRID_CONFIRM_MASS` / radius | 0.75 / 5 m | hand-over to the particle filter AND the LOCKED veto |
| `GRID_INJECT_FRAC` / every | 0.1 / 8 m | outline evidence keeps steering the filter after the hand-over |
| `KBANK_MAX` / `KBANK_SINGLE_SIGMA` | 7 / 0.025 | slices cover +-2 sigma; a settled calibration needs one |
| `KBANK_DROP_W` / after | 1e-3 / 60 m | drop slices the outline has ruled out (CPU) |
| `KBANK_SLICES_PER_TICK` | 2 | spreads the bank's grid work over ticks (p99) |
| `GATE_STAND_IN_M` / sigma | 1.8 / 1.5 m (**assumption**) | where the player's root is while opening a gate |
| `OUTLINE_ERR_M` -> `GATE_SIGMA_M` | 2.0 m -> hypot(1.5, 2.0) = 2.5 m (round 5, **assumption**) | the wiki outline is traced at the wall's centre line on a 4 m vertex grid; the gate band adds both |
| `GATE_HIT` | 0.85, rest uniform over 30 m | one gate reading moves the odds by at most ~3.3 nats - never a veto |
| `SIGHT_SIGMA_M` + `SIGHT_RANGE_FRAC` | 2 m + 15 % | projected range from the picture is rough |
| `EXPECTED_GEN_SPOTS` | 14 (**assumption**) | coverage of a LEARNED spot set -> `p_unknown = 1 - learned/14` (clip 0.1..0.9) |

Learned spots are incomplete by nature, so maps whose candidates come from `merge_learned` (ids
`learned_*`) also take this path: a repair is a mixture update `(1 - p_unknown) * mean_k N_k +
p_unknown / walkable area` (same likelihood in the particle filter after the hand-over). Fully
authored maps keep the classic landmark path unchanged.

## The player's own state and the route (motion model additions)
- `PlayerStatusObserved` (HUD): HOOKED / DEAD / ESCAPED / IN_LOCKER lock motion, DOWNED crawls
  (0.875 m/s), CARRIED moves the player by an unknown amount: the breadcrumb stands still (A/D
  wiggling is NOT movement), the particle filter diffuses each particle along its own random
  direction, and at the end of the carry the grid diffuses by 3.68 m/s x duration.
- Offline the same model holds: `track.integrate(..., statuses=...)` (vectorised) returns
  `Route.carries`; recorded optical flow (`MotionObserved.translating_prob`, stored by trial_tracks
  as the `tp` column when the session has it) stops motion below 0.35 like the live stuck gate.

## Turn scale online (`localization/turn_scale.py`)
true camera yaw = k x counts x deg/count. The estimator keeps the breadcrumb for 81 values of k at
once (one vectorised sin/cos per moving tick) and a 1-D posterior (prior = the learned calibration):
- **Loop closures from behaviour.** A repair start is compared with every earlier repair start that
  is >= 30 m of route back and not separated by a carry > 14 m. If some k within 1 sigma of the
  estimate brings the two within 14 m, the gap is scored as a mixture: same generator
  (Gaussian, sigma = hypot(2 m standoff, 3 % of the path, half the carried distance)) with prior 0.8,
  or a different generator (uniform over a 40 m disc but NOT closer than ~12 m - generators stand
  apart). A repair resumed within 5 m of route of the previous one is the same visit (it used to be
  counted again on every resume: four identical "closures" on the real Ormond trial).
- **Optical-flow yaw rate** (`MotionObserved.yaw_rate_dps`) only with a calibrated gain
  (`Localizer(flow_yaw_gain=...)`): the mouse-yaw learner measured flow/closure 0.73 on real data, so
  uncalibrated flow would bias k by ~27 %. Without a gain flow is ignored.
  **The live app does not arm the gain (`app.FLOW_TURN_SCALE_ENABLED = False`, review 3, 2026-11-10):**
  the learned gain is flow-per-count divided by the LEARNED deg-per-count, so live
  `k_flow = (flow / gain) / (counts x learned dpc)` is ~1.0 whatever the learned rate's error is - it
  carries no information about that error, yet adds a likelihood with a 4 % floor. With a settled rate
  of +-6.9 % that is false confidence in k, the cause of false LOCKED before. To switch it on: make the
  flow's systematic floor at least the learned rate's `rel_sigma`
  (`hypot(FLOW_SIGMA_FRAC / sqrt(n), FLOW_SYS_FRAC, dpc_rel_sigma)`), add a `bench_global` row with the
  gain armed and the turn rate biased 7 %, and a test asserting 0 false LOCKED. No bench sets a gain today.
- Consumers: the grid bank (slice weights), the particles (re-weighted by their own k whenever new
  evidence arrives), the grid hand-over (k of the seeding slice), and `Localizer.turn_scale()` (k,
  sigma, closures, flow samples - for the learner / calibration view; on outline maps it is the
  bank's posterior, which includes how well each scale fits the outline).

| constant | value | why |
|---|---|---|
| `ASSOC_GATE_M` | 14 m (**assumption**) | distinct generators stand further apart (not verified per map) |
| `DIFF_MIN_GAP_M` | 12 m | a different generator cannot explain a smaller gap |
| `P_SAME_PRIOR` | 0.8 (**assumption**) | a return within the gate is usually the same generator |
| `ASSOC_SIGMAS` | 1 | no long-shot associations (a 2-sigma bend made a 49 m gap "close" on Ormond) |
| `MIN_CLOSURE_PATH_M` / `SAME_VISIT_M` | 30 m / 5 m | short loops say nothing about k / resumed repairs are one visit |
| `FLOW_SIGMA_FRAC` / `FLOW_SYS_FRAC` / max weight | 25 % / 4 % / 400 samples | correlated frames; the gain itself is uncertain |

## Whole-trial batch alignment (`localization/batch_align.py`)
After the trial the whole route is known: forward-backward smoothing over the re-anchored grid.
Anchors every 40 m and on both sides of every carry (the transition across a carry is a diffusion
of carry speed x duration). The forward pass keeps a snapshot f_j at each anchor; the reverse pass
(the same grid run backwards) gives b_j; s_j = f_j x b_j is the pose of anchor j given the WHOLE
route. Stops take their map position from the nearest anchor (following the start mode's branch),
so their error is the drift over <= 20 m, not over the whole route. The start pose (what the
placement UI pre-positions) is s_0. Turn scale: the forward pass of each candidate k (+-2 sigma of
the calibration, step sigma / 2 >= 2 %) gives the route's marginal likelihood; the best k x prior is
smoothed. Cost on a 96 x 144 m map: ~1.5 s per pass of a 750 m route, 11 passes = ~17 s per trial
(real Azarov trial), checkpointed every 25 points - only between trials.

## Learning the map from play (learners trial_tracks + map_layout, engine `layout_learning.py`)
- `trial_tracks` (v2, requires `trial_timeline`): per survivor trial window of the timeline (menus are
  never analysed), 20 Hz input (yaw counts + keys, base64), the recorded flow column when present,
  the stops labelled from the timeline's action labels (else input-only "interact?"), and the
  player's HUD statuses (downed / carried / hooked / dead).
- `map_layout` (v2) **extract**: the batch alignment of every trial on a map with an outline,
  against the outline and the spots learned so far from OTHER sessions; the evidence item keeps start
  pose, turn scale, k evidence and every stop's smoothed map position, the start-pose posterior is a
  uint8 sidecar (`start_<trial>.npz`, 1/6 nat steps, 42 nats deep).
- `map_layout` **aggregate** (`learn_map`), per map, trusting in this order:
  1. the player's `alignment` labels, read LIVE from every label owner (`<session>.json`,
     `<session>.<owner>.json`; the review screen's `.review.json` wins). Stops after each carry
     count half (`CARRY_TRUST`) because the drawn route breaks there;
  2. the trial's own batch alignment when its confidence >= 0.75;
  3. outline + spots learned from the OTHER placed trials (leave-one-out: a trial never confirms
     itself), stop error 2 % of the route to it; >= 0.75 places the trial, 0.4-0.75 may only CONFIRM
     spots that other trials made (a stop within 3 m of one) - it can never create a spot;
  4. joint alignment through shared repair stops: pairwise RANSAC of >= 3 confidently labelled
     generator stops, each registration verified by the two outline posteriors (joint mass >= 0.75),
     every triangle A->B->C->A must compose to identity (3 m, 6 deg) or all three edges are dropped,
     a lone pair (no loop to check) needs joint mass >= 0.85; the group posterior is the sum of the
     members' start posteriors in the root frame.
  Stops of placed trials are clustered (5 m) into spots; `learned_map` uses spots seen in >= 2 trials.
- `mouse_yaw` (v2, requires `trial_timeline`) decodes only the trial windows, checkpoints every 30
  frames, and counts confident route-vs-map turn scales (batch conf >= 0.75 and k sigma <= 3 %) as
  independent deg/count measurements ("tell the learner what the map found").

## Placing a route (dashboard Routes page; backend for `learning/placement.py`)
`routes_for_placement(store, registry, limit)` lists trials whose map is known and has an outline,
newest first: the route re-integrated at the turn rate its alignment used (the player's placement,
else the batch alignment's turn scale, else the learned rate), thinned for display (>= 1 m steps,
<= 800 points), its stops with player-facing kinds and durations, `placed` from the labels,
`suggestion` + `suggestion_confidence` from the learner's best opinion (batch / spots / joint, any
confidence - the UI shows how sure it is), `auto_placed` when learning already uses the trial.
`apply_placement(store, session, trial, (x0, y0, psi) | None)` replaces only the review owner's
alignment item for that trial (other owners' labels are untouched) and re-learns that map at once
(`relearn_map`, no digest needed). Label format (labels.py `alignment`, two optional fields added):
`{"kind": "alignment", "trial": i, "x0": m, "y0": m, "psi_deg": deg, "dpc": deg/count the route was
drawn with, "placed_unix": s}` - `dpc` makes the placement reproducible after the calibration changes.

## Round 3 (2026-11-10): the route must fit the map, the dot stays on it, wall first, heading anchors
Trigger: the owner's Mother's Dwelling trial (`2026-11-10_165507`): "most of the time my player dot was
off the map / stuck to an edge". Cause 1 (fixed by the lead in `mouse_yaw` v3): the learned turn rate was
corrupted to -0.01188 deg/count (true ~0.1017), so the dead-reckoned route spanned ~400 x 440 m on a
112 x 96 m map. Cause 2 (this round): the localizer still reported CONVERGING for minutes and LOCKED at
321-326 s and 936-940 s (session time). Reproduced offline with `tools/replay_localizer.py
2026-11-10_165507 --dpc -0.01188 --rel-sigma 0.25`: the grid confirmed (handed over) and the filter said
CONVERGING for 474 s.

**Why it happened.** The outline grid's posterior is normalised and re-anchored every 40 m (each
hypothesis moves to the cell of its current point, targets just outside snap back inside). A route that
fits nowhere is then judged 40 m at a time; the least-bad edge-hugging placements keep ~100 % of the
RELATIVE mass and the 75 % hand-over rule confirmed them. Nothing in the grid measured how well the best
placement explains the route in ABSOLUTE terms.

**Absolute fit (`StartPoseGrid.misfit`, `Localizer._update_fit`).** Two tests, both cheap:
1. *Misfit*: before an outline point every hypothesis has logp <= 0 with the best at 0, so
   `-max(logp + ll)` after the point is what the BEST placement paid for it. Summed over the last 160 m
   of route (`FIT_WINDOW_M`) it is ~0 for a route that fits. Measured (gate off, scratch diagnostic):
   simulator trials at the right scale (+2 %, -5 %): median 0.0, max 0.4 nats; the five real trials at
   the learned rate: median 0.0-0.2, max 1.4; the real Mother's trial at -0.01188: median 12, p90 33;
   simulator x0.1: median 30; x0.5: median 1-5, p90 30; x2 and a mirrored (sign-flipped) rate: ~0 -
   an over-turning or mirrored route is compact and fits a map just as well (see the bench rows: the
   other guards keep those honest).
2. *Extent* (`grid_feed.extent_fits`): independent of re-anchoring, the last 200 m and 600 m of route
   must fit the map's walkable bounding box under some rotation (5 deg steps) with the drift tolerance
   of that length (4 m + 4 % of the length + the radius of any carry inside the window). Necessary, not
   sufficient: it catches gross errors (a ~straight 400 m route) the 40 m re-anchoring forgives.
Misfit >= 8 nats or the extent failing = **does not fit**: NO_FIX (relative breadcrumb), no hand-over,
a handed-over filter is dropped, and the bank refits (below). It counts as fitting again only after
misfit <= 3 and extent OK for 80 m of route on end. Hand-over, CONVERGING and LOCKED need misfit <= 3
and extent OK at that moment.

**Turn-scale self-recovery (`KBankFeeder.refit`).** "The route must fit the map" is evidence about k.
When nothing in the bank fits: if the extent rules out every slice, a scan of 41 scales (0.3-3.0,
geometric) finds the run of scales whose extent fits; the new bank is centred on that run (sigma = a
quarter of its width, 0.10-0.35); else the new bank is centred on the slice with the least misfit at
twice the old sigma. The new bank replays only the last 160 m of route from a uniform grid (the older
route did not fit anyway) and its grid work is QUEUED and worked off at 2 operations per tick (~5 s),
never in one tick; the pane says NO_FIX meanwhile. At most 3 refits per trial; the particles' k range
is widened to the new bank. The turn estimator no longer re-centres a refitted bank. A turn rate whose
error the scan cannot reach (x0.1, a sign flip) stays NO_FIX - honest, not fixable from the outline.

**The dot stays on the map (`Localizer._keep_on_map`).** Every published map position is checked
against the walkable area: within 3 m (`OFFMAP_SNAP_M`) it moves to the nearest walkable cell (cluster
means and the sticky estimate's breadcrumb can sit just inside a wall), further off the pose is replaced
by NO_FIX for that tick. The sticky estimate (`_shown_mode`) also drops a kept placement whose current
point walked off the map, instead of following it out.

**The owner's "outer wall first" habit (`Localizer(wall_first=True)`, `settings.localization.wall_first`,
opt-in).** Before the first generator / gate, the first time the input says "pushing forward" (W, W+A,
W+D at run / walk / crouch) while the optical flow says "not moving" (`MotionObserved.translating_prob`
< 0.35, fresh) for 0.6 s, the grid (and the filter, if any) gets `OutlineFields.wall_here_*`: a mixture
0.7 x [root 0.5 +- 1.2 m inside the outline AND the point 2.5 m along the push direction at / beyond it
(facing the wall)] + 0.3 x uniform - a tree, a rock or a teammate costs at most the uniform floor. Used
once per trial. Not built: "a long stretch walked afterwards is parallel to the wall" (psi modulo 90 deg
on axis-aligned outlines) - a candidate for the next round once the first rows are confirmed on real play.

**Heading anchors (`HeadingAnchorObserved`, `TurnScaleEstimator.anchor`).** A far-away feature (moon,
sun) has a fixed world azimuth within a trial, so between two sightings k x (yaw_j - yaw_i) =
bearing_i - bearing_j (mod 360). Consecutive accepted sightings of one anchor id are compared (chain;
a sighting counts once the camera turned >= 60 deg since the previous one); the likelihood is a wrapped
normal (sigma 3 deg x sqrt 2, an assumption: the detector does not exist yet) mixed 0.9 x confidence /
uniform. It feeds the same k posterior as loop closures (bank slice weights, particles' own k). If the
event never arrives nothing changes. The particles' heading offset psi is NOT corrected by anchors (only
k is); per-particle anchor azimuths would be the next step. The simulator emits a virtual moon
(`SimConfig.anchor_azimuth_deg`, 2 Hz while within the 95 deg field of view, 1.5 deg noise).

| constant | value | why |
|---|---|---|
| `FIT_WINDOW_M` / `FIT_MIN_M` | 160 m / 60 m | four re-anchor stretches; no verdict on less |
| `FIT_BAD_NATS` / `FIT_OK_NATS` | 8 / 3 nats per 160 m | fitting routes pay <= 1.4 (real) / 0.4 (sim); x0.1 pays ~30 |
| `FIT_CLEAR_M` | 80 m | a route that stopped fitting must fit again for this long before anything is shown |
| `EXTENT_WINDOWS_M` / tolerance | 200 + 600 m / 4 m + 4 % + carries | the grid's drift model; necessary condition only |
| `EXTENT_SCAN_K` | 41 scales 0.3-3.0 | where a refit may look |
| `REFIT_MAX` / `REFIT_TAIL_M` / sigma | 3 / 160 m / 0.10-0.35 | bounded CPU; a replay is queued, 2 ops per tick |
| `OFFMAP_SNAP_M` | 3 m | cluster means next to walls; beyond = the estimate is off the map, not shown |
| `WALL_BLOCK_S` | 0.6 s | blocked while pushing forward (input vs. optical flow) |
| `WALL_HIT` / stand-in / facing | 0.7 / 0.5 +- 1.2 m / 2.5 m ahead, sigma 1 m (**assumptions**) | the owner "usually" does it; capsule radius |
| `ANCHOR_SIGMA_DEG` / `ANCHOR_HIT` / min turn | 3 deg / 0.9 / 60 deg (**assumptions**) | no detector yet |

### Round 3 benches (2026-11-10; before = round-2 code ff1bbbe, same simulator and bench file)
All rows were run one process at a time on the i5-13600K (the owner may have been playing). New
columns: the turn-scale error at the end (|k estimate - truth|, median) and "dots off the map" = published
map poses off the walkable area, summed over all runs (must be 0).

**Landmark path** (bench_localization, 50 seeds, authored Test Arena): unchanged - fix 1/2/3/4 within
3 m 10 / 22 / 72 / 96 %, final median 1.13 m (p90 1.69 m), first LOCKED median 51 s (29/50), **false
LOCKED 0.00 %**, 1.37 -> 1.41 ms per tick.

**A wrong turn rate the app is not told about** (new false-LOCKED rows; `--scenario trial --carry-at 120
--duration 240 --seeds 10 --dpc-scale X`, told sigma 6.9 %):
| believed deg/count | map | first within 5 m before -> after | LOCKED before -> after | FALSE-LOCKED before -> after | dots off the map before -> after |
|---|---|---|---|---|---|
| x0.1 | Test Arena (outline) | 2/10 -> 2/10 | 2/10 -> 0/10 | **100 % (120/120) -> 0 %** | 35827 -> 0 |
| x0.1 | Azarov-like + 2 structures | 2/10 -> 0/10 | 0 -> 0 | 0 % -> 0 % | 44687 -> 0 |
| sign flipped (x-1) | Test Arena | 8/10 -> 8/10 | 0 -> 0 | 0 % -> 0 % | 7965 -> 0 |
| sign flipped (x-1) | Azarov-like + 2 structures | 6/10 -> 6/10 | 0 -> 0 | 0 % -> 0 % | 9105 -> 0 |
| x0.5 | Test Arena | 4/10 -> 6/10 | 0 -> 0 | 0 % -> 0 % | 20861 -> 0 |
| x0.5 | Azarov-like + 2 structures | 5/10 -> 4/10 | 3/10 -> 0/10 | **100 % (116/116) -> 0 %** | 25656 -> 0 |
| x2 | Test Arena | 5/10 -> 4/10 | 0 -> 0 | 0 % -> 0 % | 19347 -> 0 |
| x2 | Azarov-like + 2 structures | 3/10 -> 3/10 | 0 -> 0 | 0 % -> 0 % | 12605 -> 0 |
The turn-scale refit does NOT recover these gross errors in the simulator (k error at the end 50-90 % for
x0.5 / x2, ~700 % for x0.1): the extent test only rules scales out, and with a 240 s trial on these maps
it rarely singles out the right one. What it buys is honesty: never LOCKED, NO_FIX instead of an edge-
hugging dot. The x2 and mirrored routes are compact and fit the map (misfit ~0); no false LOCKED there,
before or after - the symmetric outlines and the 75 % hand-over rule never let them confirm in 10 seeds.
ms/tick after: 0.35-0.76 mean, p99 4-10 ms.

**Whole trials, right turn rate** (`--scenario trial --carry-at 120 --gate --duration 300`, 20 seeds, +-3 %):
| map | first within 5 m before -> after | settled | within 5 m at the end | FALSE-LOCKED | dots off the map before -> after | ms/tick before -> after |
|---|---|---|---|---|---|---|
| Test Arena (outline) | 15/20: 108 s -> 15/20: 104 s | 6/20 -> 6/20 | 7/20 -> 7/20 | 0 % -> 0 % | 14397 -> 0 | 0.08 / 1.3 -> 0.11 / 1.6 |
| Azarov-like (symmetric) | 12/20: 181 s -> same | 0 -> 0 | 0 -> 0 | 0 % -> 0 % | 26736 -> 0 | 0.11 / 2.0 -> 0.14 / 2.2 |
| Azarov-like + 2 structures | 13/20: 146 s -> same | 0 -> 0 | 0 -> 0 | 0 % -> 0 % | 26176 -> 0 | 0.11 / 1.7 -> 0.14 / 2.0 |
Same accuracy (the absolute-fit test never fires on a fitting route); the dot never leaves the map.

**Outer wall first** (`--start wall|tree --duration 240 --carry-at 120`, 20 seeds, +-3 %; "off" = the
player follows the habit but the switch is off):
| map | habit off | habit on, followed | habit on, NOT followed (bumps into a tree mid-map) |
|---|---|---|---|
| Test Arena: first within 5 m | 16/20: 92 s | 16/20: **75 s** | 13/20: 109 s |
| Test Arena: within 5 m at the end / FALSE-LOCKED | 8/20 / 0 % | 7/20 / 0 % | 4/20 / 0 % |
| Azarov-like + structures: first within 5 m | 6/20: 104 s | **13/20: 76 s** | 7/20: 73 s |
| Azarov-like + structures: at the end / FALSE-LOCKED | 1/20 / 0 % | 2/20 / 0 % | 0/20 / 0 % |
The "tree" column is a different route (it starts mid-map), so it is not a paired comparison; it shows
the mixture keeps a wrong wall assumption from locking. No row LOCKED at all (outline only, 240 s).

**Heading anchor (virtual moon)** (`--turn-sigma 0.07 [--anchor]`, 20 seeds, 240 s): turn-scale error at
the end 1.3 % -> **0.2 %** (Test Arena), 1.5 % -> **0.3 %** (Azarov + structures); position: first within
5 m 16/20 -> 16/20 (126 -> 116 s) and 10/20 -> 8/20; FALSE-LOCKED 0 % both. Cost: 0.67 -> 1.02 ms mean,
p99 8.8 -> 17.2 ms on Azarov - a sharp turn-scale estimate leaves the bank's span and triggers the
existing full bank rebuild (`_apply_turn_evidence`). Dormant (the vision lane found no sky anchor on five
maps); if a detector appears, rebuild the bank incrementally first.

**Real trials, replayed** (`tools/replay_localizer.py <session>`; deg/count 0.10172 +- 6.9 % unless
noted; facts from the recorded events, or for the 2026-11-09 sessions from the trial_timeline evidence,
read only). **No ground truth exists for any of them** - self-consistency only. "inside" = map-frame
poses on the outline's walkable area; jumps = > 15 m between consecutive map poses < 1 s apart.
| trial | before: statuses (s) / inside / jumps | after: statuses (s) / inside / jumps | misfit /160 m (median / max) | closures |
|---|---|---|---|---|
| Azarov's Resting Place, 472 s | NO_FIX 14, SEARCHING 458 / 85 % / 8 | NO_FIX 14, SEARCHING 457 / **100 %** / 7 | 0.2 / 0.4 | 0 |
| Ormond Lake Mine, 640 s | NO_FIX 24, SEARCHING 616 / 83 % / 12 | NO_FIX 29, SEARCHING 611 / **100 %** / 10 | 0.2 / 1.4 | 1 |
| Freddy Fazbear's Pizza, 545 s | NO_FIX 43, SEARCHING 503 / 93 % / 10 | NO_FIX 43, SEARCHING 502 / **100 %** / 8 | 0.1 / 0.6 | 0 |
| Father Campbell's Chapel, 642 s (map by hand) | NO_FIX 46, SEARCHING 597 / 80 % / 6 | NO_FIX 53, SEARCHING 590 / **100 %** / 7 | 0.2 / 1.3 | 0 |
| Mother's Dwelling, 1158 s | NO_FIX 24, SEARCHING 1134 / 88 % / 16 | NO_FIX 36, SEARCHING 1121 / **100 %** / 14 | 0.0 / 0.6 | 4 (k 1.045 +- 0.013) |
| Mother's Dwelling at the corrupted -0.01188 (rel sigma 0.25) | NO_FIX 24, SEARCHING 660, **CONVERGING 474** / 79 % / 58 (live app: CONVERGING 256, **LOCKED 9.3 s**, 89 %, 360 jumps) | NO_FIX 677, SEARCHING 481, never CONVERGING / LOCKED / 100 % / 7 | 1.6 / 27 (4 "does not fit" episodes, 3 refits) | 0 |
| Mother's Dwelling, `--wall-first` (the habit switched on; unknown whether he did it) | - | NO_FIX 36, SEARCHING 1121 / 100 % / 14 | 0.0 / 0.6 | 4 |
Route extent at the learned rate: 64 x 72, 107 x 97, 99 x 62, 137 x 93, 108 x 113 m (maps 96 x 144,
96 x 96, 112 x 96, 96 x 128, 112 x 96 m). No trial reached CONVERGING or LOCKED before or after at the
learned rate. Time to the first map pose is unchanged (14-46 s, from the first generator; Father
Campbell's 46 -> 53 s). In the corrupted-rate replay 481 s of SEARCHING remain: confidence median 0.011,
p90 0.28, max 0.83 (around 600-700 s, after the third refit) - an estimate that is wrong but never
promoted; the remaining weakness of this path. Cost per tick: the replays ran while the machine was
busy and the timings vary run to run (Azarov: before 0.53 ms in one run, new 1.57 / 1.88 ms in two
others; under a profiler old 2.17 vs new 1.88 ms) - **not resolved**; the simulator rows above (paired,
same load) show +0.03 ms; a last unprofiled run of the OLD code on Azarov under the same load gave 1.79 /
32.4 ms, i.e. the machine load, not the new code, explains most of it. The `--wall-first` replay gives the
same numbers as without it (whether a wall push was detected was not logged - unknown).

## Round 4 (2026-12-14, lane `m10/display-governor`): what the pane may draw, honest heading after carries
Trigger: the owner's "the dot jumps around and is often wrong" (7-14 jumps per real trial, Toba 29 in
14 min) and the design report of the same morning (plan items 1-3). Everything below is measured in the
simulator only - this PC has no recordings (see "Not verified" at the end).

**1. Simulator realism (`sim/simulator.py` `Realism`, `--realism [switch ...]` in both benches).** The
clean simulator was optimistic exactly where real trials fail. Six switches, each OFF by default and on its
own random stream (the clean simulator is bit-for-bit unchanged, pinned by a test):
| switch | what it does | size (ASSUMPTION unless cited) |
|---|---|---|
| `heading-jumps` | the camera heading jumps without counts | Poisson, one per 40 s, N(0, 15 deg) (heading audit: 10-25 deg within a minute) |
| `carry-turn` | the killer's walk turns the camera while the counts are zero | direction change U(-60, 60) deg every 1.5 s + wall bumps; the camera follows (Azarov: +139 / +165 deg) |
| `turn-offset` | per-trial true deg/count = configured x exp(N(0, 5 %)) | closures 0.1043 / 0.1078 / 0.1161 |
| `count-bursts` | in 5 % of seconds the counts arrive as one burst 0.2-0.9 s late | starved recordings: p99 silences 560-860 ms |
| `obstacles` | something not in the map stops the player for 0.6-1.5 s while the keys push | one per 60 s of walking |
| `speed-bursts` | haste 1.5 x for 3 s | one per 60 s |

**Display metrics** (bench_global's second table, bench_localization's `display:` line): display jumps per
trial = the drawn dot moved > 15 m MORE than the breadcrumb did between two consecutive dot-level poses
<= 10 s apart (the real-replay definition, extended across short "area" interludes so a governor cannot hide a
jump behind one); "dot shown while > 20 m wrong" = share of dot-level samples; "AREA covers truth" = share of
area-level samples with the truth inside a drawn region, with the mean radius of the heaviest region (a
40 m circle covers a lot - read both); first AREA / DOT / LOCKED / estimate of any kind (and its lead over the
first generator); switches granted / withheld. A pose without `display` (round-3 code) counts as a dot
whenever it is not relative.

**2. `localization/display.py` `DisplayGovernor`** - see its docstring. Every published pose now carries
`display` ("none" / "area" / "dot"), `regions`, `switch_seq`, `reason` (contract frozen by the lead in
54220fd). The governor can only be MORE careful than the status: relative -> none; LOCKED / CONVERGING -> dot
(the localizer's own pose); SEARCHING / LOST -> a dot only when one tracked placement has earned it, else an
area. `Localizer.current_pose()` stays ungoverned and side-effect free (benches, landmark path);
`Localizer.published_pose()` is what goes on the bus. `Localizer.route_points(since_s, max_points)`: the recent
route in map metres through the shown placement, integrated at the turn scale the estimate uses (the grid's
best slice / the filter's mean k), not the k = 1 breadcrumb.
Governor constants (`localization/display.py`; all re-settable in the benches with `--gov NAME=VALUE`):
| constant | value | why |
|---|---|---|
| `DOT_MIN_MASS` | 0.4 | sweep below: at 0.15 / 0.25 the SEARCHING dots it granted were 14 % / 34 % (Azarov-like + structures) > 20 m wrong; at 0.4 none were, in any row |
| `DOT_RATIO` | 2 | a mirror placement on a symmetric outline holds as much as the true one; one placement must clearly lead |
| `DWELL_S` | 3 s | six grid read-outs (0.5 s) in a row: one lucky read-out never earns a dot |
| `DOT_KEEP_FRAC`, `KEEP_RATIO` | 0.8, 1.25 | hysteresis: a shown dot is dropped later than it is earned (no flicker at the threshold) |
| `MASS_TAU_S` | 2 s | log-space EMA per tracked placement; a new placement enters from `UNSEEN_MASS` 1e-3, so one read-out cannot flip the order |
| `SAME_M`, `SAME_DEG` | 10 m, 20 deg | a read-out mode is the same placement as a tracked one (the grid's cells are 4 m, psi bins 4 deg) |
| `JUMP_MIN_M`, `JUMP_TOKENS`, `JUMP_REFILL_S` | 10 m, 2, 30 s | the dot may move to another place at most twice in a row, then once per 30 s (the owner counted 7-14 jumps per real trial) |
| `LOCKED_GRADE_MASS` | 0.75 | with the budget spent only LOCKED-grade mass earns a dot (the LOCKED rule's own mass) |
| `CARRY_WITHHOLD_S` | 2 s | nothing is switched right after a carry (the route is re-anchored, the grid still settles) |
| `REGION_MIN_M` / `REGION_MAX_M`, `MAX_REGIONS`, `REGION_MIN_SHARE` | 6 / 40 m, 3, 0.1 | region radius = sigma / sqrt(mass), clamped: a light placement is a wide circle, never a point |
Routes: `ROUTE_SINCE_S` 40 s and `ROUTE_MAX_POINTS` 160 in `localizer.py` (the trail the pane drew before).

DOT_MIN_MASS sweep (bench_global `--scenario trial --carry-at 120 --gate --duration 300`, 20 seeds; columns:
SEARCHING dot samples > 20 m wrong / trials that ever showed a dot, median first time):
| map | 0.15 | 0.25 | **0.4** |
|---|---|---|---|
| test_arena_nolm | 13.6 % (516 / 3787), 8/20 at 229 s | 0.0 % (0 / 876), 4/20 at 203 s | 0.0 % (0 / 60), 1/20 at 272 s |
| azarov_like | - (no dot) | - | - |
| azarov_like_structures | 52.0 % (526 / 1012), 4/20 at 256 s | 33.8 % (23 / 68), 2/20 at 224 s | - (no dot) |
The cost of 0.4: on outline-only maps a SEARCHING estimate is almost never a dot - it is an area. That is the
honest answer: in the same rows the round-3 dot was > 20 m off 70-90 % of the time. The owner's rule "an
estimate from the first generator on" holds: the first AREA appears at the first generator (+0 s; 5-7 s
in the trial rows, 58-92 s in the wander rows whose first generator comes later).

**3. Heading lost across carries, heavy-tailed heading process - built, switched OFF.**
`global_match.py`: `StartPoseGrid.lose_heading(keep, sigma)` (psi becomes keep x blurred + (1 - keep) x
uniform, per position, one FFT pass) and `reanchor(..., jump_p)` (a heading-jump mixture N(0, 15 deg) per
re-anchor); `grid_feed.py`: a `lose_heading` op at a carry's end (replayed by every bank slice like the
other ops) and `jump_p` per re-anchor, behind `HEADING_JUMPS` / `CARRY_LOSES_HEADING` (both False);
`particle_filter.py`: `lose_heading()` at a carry's end (same switch) and per-particle Poisson heading jumps
behind `HEADING_JUMP_PER_M` (None). New constants: `HEADING_JUMP_P` 0.15 per 40 m, `HEADING_JUMP_SIGMA_DEG`
15, `CARRY_PSI_KEEP` 0.3, `CARRY_PSI_SIGMA_DEG` 30 (all ASSUMPTIONS from the heading audit, never fitted).
Why OFF (20 seeds, Test Arena outline / Azarov-like + structures; within 5 m at the end, first within 5 m):
| row | round-3 heading model | heavy tail only | carry loss only |
|---|---|---|---|
| default trial | 7/20, 15/20 at 104 s / 0/20, 13/20 at 146 s | 4/20, 15/20 at 121 s / 0/20, 9/20 at 68 s | 3/20, 17/20 at 108 s / 0/20, 9/20 at 100 s |
| `--realism carry-turn` | 3/20, 15/20 at 104 s / 0/20, 9/20 at 100 s | - | 1/20, 14/20 at 96 s / 0/20, 11/20 at 106 s |
| `--realism heading-jumps` | 2/20, 14/20 at 143 s / 0/20, 13/20 at 138 s | 3/20, 14/20 at 126 s / 0/20, 12/20 at 97 s | - |
Both cost accuracy on the clean rows and bought nothing clear on the realism rows they model; the particle
version on the authored Test Arena let a wrong cluster reach CONVERGING 54 m off (test_localization seed 106).
What protects the pane after a carry today is the governor: in a 120-degree carry scan (Azarov-like +
structures, 6 learned spots, seeds 3000-3009) the governor at DOT_MIN_MASS 0.25 still drew 468 / 531 and
60 / 60 post-carry dot samples > 20 m wrong on two seeds; at 0.4 none, with either heading model
(`tests/test_localization_round4.py::test_a_120_degree_carry_turn_does_not_end_in_a_confident_wrong_placement`
pins it for both models and checks that the ungoverned pane WAS wrong there).

UI hand-over (bridge only, no QML changed): `bridge.player.display / .switchSeq / .reason`, `bridge.regions`
= [{x, y, r, w}] (metres, heaviest first, only for "area"); for "area" / "none" the bridge sets
`player.relative = True`, so today's MapCanvas shows the map with no dot, trail, finds or ghosts (the UI lane
replaces that with the regions and the reason line); `bridge.trail` uses `route_points` and is empty for
"area" / "none".

### Round 4 benches (before = bca3476: round-3 localizer, round-4 simulator and bench columns; same seeds)
Paired runs, three bench processes in parallel on the dev PC (the ms columns move with the load; the paired
`--gov OFF` measurement below is the one to read). Accuracy is unchanged in EVERY row (the heading switches
are off and the governor never moves a LOCKED / CONVERGING pose), FALSE-LOCKED is 0.00 % in every outline row
before and after. Display columns before -> after:
| bench row (20 seeds; authored: 50) | map | display jumps / trial (max) | dot shown while > 20 m wrong | AREA covers truth, radius | first AREA / first DOT (after) |
|---|---|---|---|---|---|
| bench_localization (authored Test Arena) | test_arena | 36.8 (82) -> 0.0 (0) | 53.9 % -> 2.6 % (LOCKED / CONVERGING dots) | - -> 60 % | from the first fix / 8 s -> 45 s |
| trial (carry 120 s, gate) | test_arena_nolm | 7.8 (12) -> 0.0 | 69.4 % -> 0.0 % (0 / 60) | 63 %, r 29 m | 5 s / 1 of 20 at 272 s |
| | azarov_like | 13.3 (23) -> 0.0 | 90.1 % -> no dot | 52 %, r 34 m | 7 s / never |
| | azarov_like_structures | 11.2 (19) -> 0.0 | 83.8 % -> no dot | 47 %, r 32 m | 7 s / never |
| wander (no carry) | test_arena_nolm | 1.5 (5) -> 0.0 | 56.0 % -> no dot | 64 %, r 28 m | 58 s (1st gen) / never |
| | azarov_like | 0.8 (5) -> 0.0 | 59.0 % -> no dot | 84 %, r 29 m | 92 s / never |
| | azarov_like_structures | 2.2 (5) -> 0.0 | 53.6 % -> no dot | 75 %, r 26 m | 64 s / never |
| trial, 6 learned spots | azarov_like | 6.5 (12) -> 0.0 | 76.7 % -> 0.0 % (0 / 1430) | 48 %, r 26 m | 7 s / 2 of 20 at 199 s |
| trial, turn sigma 7 % | test_arena_nolm | 7.0 (12) -> 0.0 | 71.0 % -> 0.0 % (0 / 60) | 66 %, r 31 m | 5 s / 1 of 20 |
| | azarov_like (+ structures) | 14.0 / 12.9 -> 0.0 | 92.7 / 81.1 % -> no dot | 54 / 52 %, r 36 / 35 m | 7 s / never |
| trial `--realism carry-turn` | test_arena_nolm | 7.8 (13) -> 0.0 | 71.3 % -> no dot | 61 %, r 30 m | 5 s / never |
| | azarov_like (+ structures) | 13.7 / 11.8 -> 0.0 | 90.4 / 85.5 % -> no dot | 50 / 46 % | 7 s / never |
| trial `--realism heading-jumps` | test_arena_nolm | 7.4 (15) -> 0.0 | 74.2 % -> **50 % (15 / 30)** | 60 %, r 29 m | 5 s / 2 of 20 at 277 s |
| | azarov_like (+ structures) | 12.8 / 11.8 -> 0.0 | 88.7 / 82.4 % -> no dot | 51 / 50 % | 7 s / never |
| trial `--realism` (all six) | test_arena_nolm | 8.6 (15) -> 0.0 | 72.7 % -> 1.7 % (3 / 181) | 59 %, r 28 m | 5 s / 2 of 20 at 288 s |
| | azarov_like | 15.9 (29) -> 0.0 | 87.9 % -> no dot | 55 %, r 34 m | 7 s / never |
| | azarov_like_structures | 11.6 (17) -> 0.0 | 87.9 % -> **100 % (30 / 30)** | 42 %, r 32 m | 7 s / 1 of 20 at 278 s |
| bench_localization `--realism` | test_arena (authored) | 33.9 (78) -> 0.24 (2) | 65.2 % -> 37.6 % | 47 % | first DOT 7 s -> 38 s |
Read the bold cells honestly: with the heading jumped, a SEARCHING placement can hold 0.4 of the mass, lead
2 : 1 for 3 s and still be wrong - one trial each, about one second of dot. The "AREA covers truth" column says
how much the area is worth: the truth is inside a drawn region about half of the time, and the regions are
wide (26-36 m). **New finding, not fixed:** with ALL realism switches on, the authored-map filter itself
claims LOCKED wrongly - FALSE-LOCKED 1.02 % before AND after (no single switch does it: carry-turn,
heading-jumps and turn-offset alone each give 0.00 %), and its CONVERGING / LOCKED dots are 37.6 % > 20 m
wrong. The governor deliberately does not touch LOCKED / CONVERGING; this belongs to the localizer's own
vetoes (next round: which combination, then a heading-consistency check before LOCKED).

Cost (`bench_localization --seeds 10`, three runs side by side under the same load): round-3 code 2.34 ms,
round 4 with `--gov OFF` 2.39 ms, round 4 2.48 ms per 60 Hz tick (+0.09-0.14 ms; on the quieter 3-lane run
1.30 -> 2.31 ms was load, see the paired figure). The governor alone: 0.17-0.19 ms mean / 0.35-0.39 ms p99
per publish on the authored map (particle clusters), 0.05-0.06 / 0.33-0.40 ms on the outline grid. The
outline rows' ms/tick moved between -0.17 and +0.42 ms with the load (both directions) - not attributable.

**Replayed on the owner's recordings** (restored late in the round; `tools/replay_localizer.py` now prints a
`display:` line, `--gov OFF` = what the round-3 pane drew; learned rate 0.10172 +- 6.9 %; no ground truth
for position exists in a recording, so "dot wrong" cannot be measured - only jumps and what was drawn):
| recording | display jumps OFF -> ON | drawn ON (s): dot / area / none | first AREA (vs. 1st generator) |
|---|---|---|---|
| Mother's Dwelling `2026-11-10_165507`, 1158 s | 14 -> 0 | 0 / 1121 / 36 | 24 s (+0 s) |
| Azarov `2026-11-09_222643`, 472 s (two carries) | 7 -> 0 | 0 / 457 / 14 | 14 s (+0 s) |
| Toba Landing `2026-11-10_183932`, 891 s (starved - jumps only) | 11 -> 0 | 0 / 821 / 70 | 50 s (+0 s) |
| Ormond `2026-11-09_225642` | not run: no trial window (no recorded match states; its `trial_timeline` evidence awaits the lead's re-digest) | | |
Status times, the inside-outline share and ms/tick are identical ON and OFF (the governor changes only what
is drawn); 0.06-0.09 ms per publish. No real trial earned a SEARCHING dot: on today's maps the governed
pane is an AREA for the whole trial - with today's QML that is NOTHING on the map (relative path) until
the UI lane draws `bridge.regions`.

**Not verified:**
- Whether the area holds the truth on a real trial, and whether 26-36 m regions help on the pane: needs
  the owner's eyes (or placed routes from the Routes page as truth: `learning/placement.py`).
- Carries: Azarov (`2026-11-09_222643`, +139 / +165 deg across two carries) shows no jump either way;
  whether `CARRY_LOSES_HEADING` should go on needs a placed route of that trial to score the post-carry
  area.
- The heading-jump rate and size (`HEADING_JUMP_P`, `HEADING_JUMP_SIGMA_DEG`) are the heading audit's
  ranges, not fits; `tools/heading_audit.py` on Ormond and Mother's would give the per-trial jump list.
- `route_points`, the bridge keys and today's QML were checked by unit tests only, never on the real pane.

## Round 5 (2026-12-14, lane `m10/marks-to-lock`): the owner's marks on outline maps, placing trial 2
**The gap that was closed:** on outline-only maps `Localizer._on_mark` handed F9 / F10 to `_landmark`, which
does nothing without spots - the owner's six generator marks and five gate presses on Thompson House
(`2026-12-14_164517`, trial 2, where the 16:10 HUD was unread so marks were ALL the app had) were dropped.
Marks and perceived interactions now share `_work_at`:
- **F10 / a perceived gate = "the player is at the outer wall"** (`OutlineFields.gate_here_*`, the round-2
  band): the band's sigma now adds the outline's own error, `GATE_SIGMA_M = hypot(1.5, OUTLINE_ERR_M = 2.0)`
  = 2.5 m; the band stays a mixture with a uniform (`GATE_HIT` 0.85), so one reading moves the odds by at most
  ~3.3 nats. One gate counts ONCE: presses / a perceived open within `GATE_SAME_M` = 10 m of an earlier gate
  reading (same breadcrumb frame, reset at a carry) are skipped (`diag_marks["gate_same"]`); the 3 s
  mark-vs-interaction de-dup stays. Switch `MARK_GATE_ON_OUTLINE` (**on**). Layout `exit_gate_hints`
  (`fixed: false`) are NOT used.
- **F9 = a generator stop**: feeds the turn-scale loop closures like a perceived repair
  (`MARK_GEN_CLOSURE`, **on**); "different generators" keep the closure mixture's ~12 m separation. Note:
  under a RIGID placement the distance between two marks is invariant, so "marks > 8 m apart are distinct
  generators" says nothing about where the route is - it matters for closures (turn scale) and for spot
  clustering only.
- **"A generator is inside the outline with clearance"** (`OutlineFields.gen_inside_*`, `GEN_INSIDE_CLEAR_M`
  0.9 m, blurred by `OUTLINE_ERR_M`, floor `GEN_INSIDE_FLOOR` 0.1 = at most ln 10 nats; once per generator,
  `GEN_SAME_M` 5 m). Switch `GEN_INSIDE_FIELD` (**off**: see the bench - a stop is a route point, and every
  route point already pays the outline cost; it moves the first fix earlier but shows more wrong dots).
  Nothing from the tile grid is used: the grid says where tiles CAN be, and its building / shack boxes are
  unverified (`fixed: false`); at most a soft prior after a placed route confirms one.
- `batch_align.forward_pass / smooth / align_trial` take `fields` (per-hypothesis log-likelihoods at route
  samples, e.g. the gate band) and `align_trial` an explicit `k_values` list. Fixed on the way: a term AT the
  first route sample fell between the passes and never reached the smoothed start posterior.
- Simulator: `TrialPlan(marks, perceive, gate_at_s, wrong_gate_mark_at_s)` - F9 after each repair, F10 at a
  gate switch, one FALSE F10 at least `WRONG_MARK_MIN_IN_M` = 15 m inside the map; the default event stream is
  unchanged (test). `tools/bench_global.py --marks --no-perceive --gate-at S --wrong-gate-at S` and a column
  "estimate within 10 m, 5-60 s after the gate".

| constant | value | why |
|---|---|---|
| `OUTLINE_ERR_M` | 2.0 m (**assumption**) | wiki tile diagrams traced at the wall centre line, vertices on a 4 m grid, area exact |
| `GATE_SIGMA_M` | 2.5 m | stance at the switch (1.5 m) and outline error, independent |
| `GATE_SAME_M` / `GEN_SAME_M` | 10 m / 5 m | a gate is ~8 m wide (five presses at one switch); generators are >= 12 m apart |
| `MARK_CONFIDENCE` | 0.9 | a key press is deliberate but can be a mistake (the band's uniform carries the rest) |
| `GEN_INSIDE_CLEAR_M` / `GEN_INSIDE_FLOOR` | 0.9 m / 0.1 | a generator's footprint keeps the player off the wall; never a veto |

### Round 5 benches (paired: "before" = this code with `MARK_GATE_ON_OUTLINE` and `MARK_GEN_CLOSURE` off, same seeds)
The lane switched the two module constants off in a scratch script; since review 9 the bench has the
flags for it: `--no-mark-evidence` (the "before" column) and `--gen-inside` (the `GEN_INSIDE_FIELD` rows).
The numbers below were measured with a gate MARK at full weight (0.9). After review 9 a mark counts half
(`MARK_GATE_WEIGHT = 0.5`; a perceived gate tops it up), so the gain of an F10 alone is smaller than
these rows say - not re-benched yet.

`bench_global --scenario trial --realism --marks --no-perceive --gate-at 100 --carry-at 160 --gate --duration
240` (20 seeds; the app gets marks only, like trial 2):
| row | map | first within 5 m | FALSE-LOCKED | turn-scale error at end | estimate within 10 m, 5-60 s after the gate (median) | dot shown > 20 m wrong |
|---|---|---|---|---|---|---|
| marks | test_arena_nolm | 11 -> 12 / 20 | **1 / 20 trials (107 -> 69 samples), both** | 4.0 -> 2.9 % | 14 -> 18 % (40 -> 39 m) | 3 / 20 trials, both |
| | azarov_like | 8 -> 7 / 20 | 0 | 4.6 -> 3.3 % | 3 -> 3 % (46 -> 47 m) | no dot |
| | azarov_like_structures | 10 -> 11 / 20 | 0 | 4.6 -> 3.7 % | 7 -> 8 % (42 -> 41 m) | 1 / 20, both |
| + a FALSE F10 at 60 s | test_arena_nolm | 11 -> 12 | 1 / 20 (107 -> 80), both | 4.0 -> 2.9 % | 14 -> 20 % (40 -> 36 m) | 3 / 20, both |
| | azarov_like | 8 -> 11 | 0 | 4.6 -> 3.3 % | 3 -> 3 % | no dot |
| | azarov_like_structures | 10 -> 11 | 0 | 4.6 -> 3.7 % | 7 -> 4 % (42 -> 57 m) | 1 / 20, both |
| marks + `GEN_INSIDE_FIELD` | test_arena_nolm | 12 -> 13 (median 107 -> 69 s) | 0 (chance: the same seed) | 2.9 % | 15 % | 3 / 20 (1440 samples vs 1381) |
| | azarov_like | 7 -> 10 (189 -> 98 s) | 0 | 3.3 % | 1 % | no dot |
| | azarov_like_structures | 11 -> 10 | 0 | 3.7 % | 7 % | **2 / 20 (105 vs 60 samples)** |

The wrong mark never produced a LOCKED. **The false LOCKED is NOT from the marks, and it is in the BEFORE
column too:** seed 3002 on the square `test_arena_nolm` (4-fold symmetric outline), heading jumps of +17 / +9 /
+10 deg in the first minute, LOCKED at 126 s (before) / 148 s (after) 72 m wrong with the heading 88 deg off -
the open round-4 problem (full realism, no heading-consistency veto) showing up in a marks-only trial with no
perceived interaction. Next: the heading-consistency veto before LOCKED (round-4 next step). The existing
row `--scenario trial --carry-at 120 --gate` (perceived gate, wider `GATE_SIGMA_M`): identical in every
column except "within 5 m at the end" on test_arena_nolm 5 -> 4 / 20. `bench_localization` (50 seeds,
authored): identical accuracy (10/22/72/96 %, median 1.13 m, p90 1.69 m, FALSE-LOCKED 0.00 %, first LOCKED
51 s), 1.18 -> 0.93 ms/tick (load).

### Trial 2 (Thompson House) placed offline - NOT unique
Scratch tools (not in the repo): route from the recorded input, `batch_align` with the outline, the gate
band at the first F10 and the generator-inside fields at the F9s, turn scales 1.10-1.35 x 0.1056.
- **The carried turn rate is ~20-25 % low on the laptop.** Two revisits of ONE generator each, confirmed in
  the recorded picture (F9 at 65.6 / 144.8 s, and 257.2 / 509.8 s), close at k = 1.249 +- 0.057 and 1.232 +-
  0.076: **k = 1.237 +- 0.046 -> 0.131 deg/count** (carried: 0.1056 +- 8.2 %). The outline alone agrees
  (evidence flat over k 1.175-1.25, falling fast below 1.15), and so does trial 1 on another map (no marks,
  outline only: k >= 1.25). The live k bank replayed with the marks reaches k 1.210 +- 0.028 from three
  closures; at 0.1306 the two true closures close within 2.9 / 8.3 m and the third (false) one disappears.
  The input lane's prior / `mouse_yaw` should hear this (FOV 87 on the laptop).
- Posterior over (x, y, psi, k) with the closure k prior, gate + generator fields: four families -
  start (29, 19) psi 140 (0.24), (81, 26) psi 264 (0.18), (69, 89) psi 340 (0.14), (36, 21) psi 168 (0.11);
  starts 7-70 m apart, rotations up to 200 deg apart. The gate band reshuffles them (it is capped) but does
  not decide; the generator-inside fields change nothing (every family already has all six inside).
- The pictures break part of the tie: g634 is a DIFFERENT generator (on a balcony) from g66/g145, and
  g66/g145 and g257/g510 are one generator each. Families (29, 19) and (69, 89) put g634 within 5 / 1 m of
  g66; family (36, 21) puts the g257/g510 pair 10 m apart - all inconsistent. Only family "(81, 26) psi 264"
  (k 1.25, the closure value; pairs 3 / 4.5 m) is consistent with the pictures, and it puts g634 inside the
  layout's main-building box - but its gate mark lands 16 m inside the outline. The gate frame shows a dark wall with brick pillars at 2 generators left
  (gates unpowered): whether it was a gate is not certain.
- Family "(69, 89) psi 340" puts the gate mark 2 m from the layout's east gate hint (96, 63) - a coincidence
  worth one more trial, not evidence (the hints are unverified).
- **No automatic placement is proposed:** the top family holds 0.24. A rule worth enabling later: accept
  only when the top family holds >= 0.8, leads the runner-up >= 5 : 1 under BOTH a flat and the closure k
  prior, every confirmed same / different generator pair agrees, and the route's misfit stays < 1 nat / 160
  m - with its own false-LOCKED bench row before it learns anything.
- What-if (circular: the spots come from this very trial): with family (81, 26) or (29, 19) written into a
  scratch copy of the map as learned spots, replaying trial 2 gives SEARCHING for 777 s, never CONVERGING or
  LOCKED, no dot (5 learned spots -> `p_unknown` 0.64; the dead-reckoned route still drifts). Even
  self-consistent spots do not buy a lock from one trial.
- Trial 1 (Mother's Dwelling, no marks): six families, the heaviest 0.24; a single perceived generator.

Replays (`tools/replay_localizer.py`, 0.1056 +- 8.2 %, before -> after): Mother's unchanged (no marks);
Thompson: `gate_applied` 0 -> 1, closures 0 -> 3, k 1.164 -> 1.210, SEARCHING 776 -> 777 s, LOCKED 0 both,
display: area for the whole trial, no dot, jumps 0 both. ms/tick 0.29 both.

**Not verified:** the outline error (2 m is an assumption), whether the F10 frame shows a gate, carries in
trial 2 (the HUD was unread: a carry turns the camera without counts and would bend the route), anything on
the real pane.

## Round 6 (2026-12-14, lane `m11/placement`): heading breaks, LOCKED tenure, false marks, strict auto placement
Everything below is simulator or offline work on the owner's recorded evidence (read-only); nothing ran on the
live pane. Benches ran at below-normal priority, one job at a time, while the owner played (ms/tick columns move
with that load).

**1. Heading breaks in the batch alignment** (`track.py` `HeadingBreak` / `heading_breaks`, `integrate(...,
foreign=...)`; `batch_align.py`). The camera is not the player's while downed / carried / hooked and in the intro
(`mouse_yaw.foreign_camera_intervals`); across such an interval the route may be rotated by any amount. A break
is an anchor pair (i0, i1) like a carry: the transition is the position diffusion of the route walked inside the
interval, then `lose_heading(keep = BREAK_PSI_KEEP, sigma = BREAK_PSI_SIGMA_DEG)`; the stop follower may cross a
break with any rotation. An interval that covers the route's start is dropped (the start heading is free anyway).
`smoothed_anchors()` exposes the per-anchor smoothed posteriors (scratch tools, the pair checks below). Without
`foreign` nothing changes (test). `TrialData.route()` (the learner) does NOT pass foreign intervals yet: that is an
`extract` change (learner version bump) and waits for the trial-2 evidence to say the break helps (see 5).
| constant | value | why |
|---|---|---|
| `BREAK_PSI_KEEP` | 0.0 | a free rotation: the killer's walk turned the camera +139 / +165 deg on Azarov |
| `BREAK_PSI_SIGMA_DEG` | 30 | (unused while KEEP = 0; the blur of a partial keep) |

**2. LOCKED needs a confirmed placement - the heading-consistency veto** (`localizer.py` `_hold`,
`_tested_hypotheses`, `LOCK_TENURE_*`, `LOCK_CONFIRM_MIN_M`, `LOCK_PRIOR_*`). Both known false LOCKEDs under full
realism were the same story. bench_global seed 3002 (square outline, marks only): heading jumps of +17 / +9 / +10
deg in the first minute left the true-rotation placement 17 m off; at 124 -> 126 s one wall cut moved the grid
from 0.16 to 0.71 onto the 90-deg twin; the grid handed over at 128 s and the filter - seeded from that grid, so
its mass is the grid's mass, not a second opinion - claimed LOCKED at 148.6 s, 72 m wrong, after ~25 m with no
new evidence about where. bench_localization `--realism` seed 1010 (authored arena): a 24-deg heading jump during
a speed burst at 21 s killed the true hypotheses; the third generator fix (34.5 s) left 0.73 on a twin rotated by
157 deg; LOCKED at 42.7 s, 41 m wrong, no fix in between. Neither the round-4 heavy-tail heading model
(`grid_feed.HEADING_JUMPS`: the twin still reached 0.68) nor a rotated-twin ratio test separates them; what does
is that nothing CONFIRMED the placement after it became heavy. LOCKED (mass >= 0.75, sigma <= 3 m, and on the
outline path the grid's agreement) now also needs the reported placement to be confirmed in one of three ways:
- **held**: the same placement - its position following the breadcrumb rotated by its own psi within
  `LOCK_TENURE_SAME_M`, its psi within `LOCK_TENURE_SAME_DEG` - with at least `LOCK_TENURE_MASS` for
  `LOCK_TENURE_M` of walking;
- **tested by a fix** (`LOCK_PRIOR_*`): a fix against known generator / gate spots, where the placement the
  filter reports on the first pose after the fix was already one of its clusters (>= `LOCK_PRIOR_MASS`, up to
  `LOCK_PRIOR_HYPS`) before it AND the fix by itself left it at `LOCK_PRIOR_MIN_MASS`. The fix chose it among
  hypotheses that existed: a prediction that passed. A placement the fix created (the matcher re-seeds near the
  spots it fits) is a postdiction, and mass that creeps up after the fix with nothing new (seed 1010: 0.73 at
  the fix, 0.75 8 s later) is not the fix's;
- **survived new evidence**: evidence about where (a fix against known spots, an outline gate reading; an F9 on
  an outline map only feeds closures and does not count) that came `LOCK_CONFIRM_MIN_M` or more after the hold
  began.

A carry, another cluster or another rotation restarts the count (`diag_lock`: vetoes, restarts, tested
confirmations; `diag_tested`: the post-fix mass of each tested placement). Only the status changes - pose,
accuracy, CONVERGING and the governor are untouched.

How it got there (authored arena, 50 seeds, `bench_localization`):
| variant | runs locked | first LOCKED median | FALSE-LOCKED | `--realism` FALSE-LOCKED |
|---|---|---|---|---|
| no veto (round 5 code) | 29/50 | 51 s | 0.00 % | **1.02 %** (seed 1010), 12/50 locked |
| metres only (40 m held) | 1/50 | - | 0.00 % | - |
| + evidence 10 m into the hold | 8/50 | 49 s | 0.00 % | - |
| + tested by a fix, any post-fix mass | 29/50 | 51 s | 0.00 % | seed 1010 locks again (41 m wrong) |
| **+ tested by a fix, post-fix mass >= 0.75 (shipped)** | **29/50** | **52 s** | **0.00 %** | **0.00 %**, 11/50 locked, median 50 s (seeds 1000-1049: the seeds 0.75 was CHOSEN on) |
| same rule, FRESH seeds 5000-5099 (lead's check, round 7) | authored 5000-5049: 27/50 | 49 s | 0.00 % | **4.07 %** of LOCKED samples = **1 wrong run of 26 locked** (3.8 %, 95 % interval ~0.1-20 %); without the rule 4.66 %, 28/100 locked |

**Correction (round 7): the veto is NOT proven.** The realism 0.00 % row was scored on the seeds its 0.75 was
chosen on (just above seed 1010's 0.73). On 100 fresh seeds the rule let one rotated twin through its "tested by a
fix" route and it stayed wrong from its first LOCKED sample to the end; at about one wrong run in 25 locked
runs, 50-100 seeds cannot tell "with the rule" from "without it". Round 7 re-examines the routes on 200 choosing
seeds and scores once on 200 others, counting RUNS (see "Round 7").

Why the metres alone failed: the bench's trials end at their 4th fix, and in 20 of the 29 locking seeds the
placement first reaches the CONVERGING mass AT that fix (no hold before it); 7 hold from the 3rd fix (9-35 m),
2 lock 12 m after the 3rd fix without a new one. Measured and rejected as the "tested" criterion (`diag_margin.py`, 50 authored +
50 `--realism` seeds): the fix's own likelihood ratio between the held cluster and its best rival (correct
confirmations 0.04-8 nats, wrong ones under `--realism` up to 5.5) and how well the cluster predicted the fix
(wrong ones up to -0.5 nats from the best particle). The post-fix mass separates them: every wrong tested
placement under `--realism` was left at <= 0.73 (seed 1010 the highest), the authored locks at 0.75-0.97.
That margin is thin - 1010 is 0.02 below - and it is the honest limit of this rule: a fix that by itself
leaves a WRONG placement at >= 0.75 still locks. The `--realism` row says it did not happen in 50 seeds.
| constant | value | why |
|---|---|---|
| `LOCK_TENURE_M` | 40 m | one re-anchor stretch (`REANCHOR_M`); both false locks came 15-30 m after the mass jumped |
| `LOCK_CONFIRM_MIN_M` | 10 m | evidence at the start of the hold is what made it heavy (seed 3002: the F10 0.4 s after the hand-over) |
| `LOCK_TENURE_MASS` | 0.4 | the CONVERGING mass |
| `LOCK_TENURE_SAME_M` / `_DEG` | 5 m / 20 deg | `GRID_CONFIRM_RADIUS_M` / `EST_SAME_DEG` |
| `LOCK_PRIOR_MASS` | 0.05 | a cluster this light is still a hypothesis (`estimate()` stops at 0.02) |
| `LOCK_PRIOR_HYPS` | 6 | clusters looked at before a fix (once per fix: no per-tick cost) |
| `LOCK_PRIOR_MIN_MASS` | 0.75 | the LOCKED mass: the fix alone must make it lock-worthy |

**3. False marks** (`TrialPlan.wrong_gen_mark_at_s`: one F9 8-12 m from an earlier repair spot and >= 8 m
from every generator - closer than "different generators", so it reads as a return with a slightly wrong turn
rate; `WRONG_GEN_MARK_FROM_VISIT_M` 10, `WRONG_GEN_MARK_CLEAR_M` 8). bench_global: `--wrong-gen-mark-at S` and
`--paired` (every seed replayed WITHOUT the false mark too - the same trial, the false marks draw no random
numbers - plus a third table: dots > 20 m wrong / false LOCKED after the false mark, with vs without, and the
trials with such a dot only because of the mark).

Outline rows on the final code (`bench_global --scenario trial --realism --marks --no-perceive --gate-at 100
--carry-at 160 --gate --duration 240 --paired`, 20 seeds per map; before = round 6 without the veto, same
command):
| row | square arena: LOCKED / FALSE-LOCKED samples | first within 5 m (square / Azarov / Azarov + structures) | trials with a > 20 m dot ONLY because of the false mark | false LOCKED after the mark (with / without) |
|---|---|---|---|---|
| false F10 at 60 s, gate weight 0.5, before | 1/20 / **84** | 12 / 8 / 11 | 0 / 0 / 0 | 84 / 83 |
| false F10 at 60 s, gate weight 0.5, after | 0/20 / **0** | 12 / 8 / 11 | 0 / 0 / 0 | 0 / 0 |
| false F10 at 60 s, gate weight 0.9, before | 1/20 / **163** | 12 / 11 / 11 | 0 / 0 / 0 | 163 / 91 |
| false F10 at 60 s, gate weight 0.9, after | 0/20 / 0 | 12 / 11 / 11 | 0 / 0 / 0 | 0 / 0 |
| false F9 at 60 s, after | 0/20 / 0 | 11 / 7 / 11 | 0 / 0 / 0 | 0 / 0 |
A false F9 costs nothing measurable: closures gate on ASSOC_GATE / DIFF_MIN_GAP, and an 8-12 m miss is
absorbed as one more noisy closure. `MARK_GATE_WEIGHT` stays **0.5**: 0.9 doubled the false-LOCKED samples
with a false F10 before the veto (163 vs 91) and its only gain is on Azarov with the false mark itself in the
trial (11 vs 8 runs within 5 m; without the mark 7 vs 6) - and a mark never weighs more than what the HUD saw.
Still open on the square arena: 3 of 20 runs show a CONVERGING dot that is > 20 m wrong (1400 samples, the same
before and after - the veto changes only LOCKED; that is the display governor's dot rule, round 4).

**4. Strict automatic placement - built, OFF** (`layout_learning.py` `AUTO_PLACE`, `auto_place`,
`start_families`, `family_verdict`, `pairs_verdict`; `tools/bench_placement.py`). The rule of round 5: the top
start-pose family (modes within `AUTO_FAMILY_M` / `AUTO_FAMILY_DEG`, times the turn-scale share behind them)
holds >= `AUTO_MIN_MASS` and >= `AUTO_MIN_RATIO` x the runner-up under the trial's own (learned) turn-rate prior
AND a wide one (`AUTO_WIDE_K_SIGMA`), both priors pick the same family, and the placed generator stops are one
generator (<= `AUTO_SAME_M`) or two (>= `AUTO_GEN_GAP_M`), never in between, plus optional explicit same /
different pairs (e.g. read from the picture). ON, it replaces the old self-placement (batch conf >=
`ALIGN_MIN_CONF`) in `learn_map`, computed in `batch_trial` only while ON (no extraction cost and no `extract`
change while OFF; flipping it needs a `map_layout` version bump). Spots made only by auto-placed trials are
`approx`: weight x `AUTO_SPOT_WEIGHT`, sigma >= `AUTO_SPOT_SIGMA_M`, and `merge_learned` never lets one onto the
map before a second trial agrees, whatever `min_trials` says. Pinned OFF by a test.
| constant | value | why |
|---|---|---|
| `AUTO_MIN_MASS` / `AUTO_MIN_RATIO` | 0.8 / 5 | round 5's proposal |
| `AUTO_WIDE_K_SIGMA` | 0.25 | a turn rate carried between setups was 20-25 % off (Thompson House) |
| `AUTO_FAMILY_M` / `AUTO_FAMILY_DEG` | 10 m / 30 deg | the false-placement threshold of the bench |
| `AUTO_SAME_M` / `AUTO_GEN_GAP_M` | 6 / 12 m | two sides of one generator / `turn_scale.DIFF_MIN_GAP_M` (ASSUMPTION) |
| `AUTO_SPOT_WEIGHT` / `AUTO_SPOT_SIGMA_M` | 0.5 / 3 m | an automatic placement is a guess until a second trial agrees |

`tools/bench_placement.py` (3 maps x 20 seeds, 300 s, realism on, a carry at 120 s, a gate, the trial's turn rate
told as N(0, 7 %); FALSE = start pose > 10 m or > 30 deg off):
| map | old rule (batch conf >= 0.75): placed / FALSE | strict rule: placed / FALSE | strict: why not |
|---|---|---|---|
| square arena | 0/20 / 0 | 0/20 / 0 | top family below 0.8 under the learned prior (20) |
| azarov_like | 0/20 / 0 | 0/20 / 0 | top family below 0.8 (20) |
| azarov_like + structures | 0/20 / 0 | 0/20 / 0 | top family below 0.8 (19), no lead (1) |
Neither rule places a single simulated trial, so the bench cannot tell them apart yet; what it does say is that
the strict rule placed nothing false. It stays OFF until a real trial or a harder bench makes it fire.

**5. Trial 2 (Thompson House, marks) offline**: four outer-wall families remain, the top one at 0.28 - not
unique, no placement. The carries are what split the route (heading breaks across them are needed); not
changed further this round.

**Benches on the final code** (below-normal priority while the owner played: ms/tick is inflated by that load
and is not comparable with earlier rounds; the veto adds one `estimate()` per fix, nothing per tick):
| bench | before (round 5 code) | after |
|---|---|---|
| `bench_localization` (authored, 50 seeds) | 10/22/72/96 % within 3 m after fix 1-4, median 1.13 m, p90 1.69 m, 29/50 locked at 51 s, FALSE-LOCKED 0.00 %, 1.96 ms/tick | identical accuracy, 29/50 locked at 52 s, FALSE-LOCKED 0.00 %, 3.12 ms/tick under load; 1.61 ms/tick re-run after merging main (quieter machine) |
| `bench_localization --realism` | 10/22/46/66 %, median 1.70 m, p90 58.35 m, 12/50 locked at 45 s, **FALSE-LOCKED 1.02 %**, 2.72 ms/tick | identical accuracy, 11/50 locked at 50 s, **FALSE-LOCKED 0.00 %** on the tuning seeds, 2.74 ms/tick; fresh seeds 5000-5099: 4.07 % (1 wrong run of 26 locked) |
| bench_global square arena, false F10 | 1/20 LOCKED, 100 % false (84 samples) | 0/20 LOCKED |

## Round 7 (2026-12-15, lane `m12/motion`): the exit tail, whose camera it is, the wrong dot

### The exit tail (`localization/exit_tail.py`)
The owner: an escape walks THROUGH the outer wall, so the end of an escaping route lies off the map. Before,
`_keep_on_map` dropped such a pose (OFFMAP_SNAP_M) and the outline term treated the outer wall as hard for the
whole route - at the end the TRUE placement paid for the escape. Rules (the same as `ui/playback.py`
`exit_from` / `placement_check`; the pure functions `exit_from_ticks`, `trailing_exit`, `EXIT_TAIL_M` are there
for the UI to share):
- leaving is allowed only from the first exit moment - the gates had power (`TrialCueObserved
  EXIT_GATES_POWERED`, the HUD counter at 0), a gate was opened, the player was at a gate (an exit-gate
  interaction, F10) - and never in a trial the player died in;
- only past the OUTER wall (`exterior_mask`: blocked cells connected to the grid's border; buildings are not
  exterior), at most `EXIT_TAIL_M` = **25 m - an ASSUMPTION** (not measured; = `playback.EXIT_TAIL_M`);
- offline (`batch_align ... exit_t=`, `TrialData.exit_t`): the outline term of route points after the moment AND
  within the last 25 m of route length (`exit_index`) uses `exit_outside_field` - the first 25 m past the outer
  wall are free, nothing changes inside buildings. `trial_tracks` v5 stores each trial's exit moments ("cues");
- live: once allowed (`ExitWatch`), the grid feed marks new outline points `exit_ok` (kept across rebuilds and
  bank refits), the filter's motion uses `ExitOccupancy` (walkable + 25 m past the outer wall), and a pose past
  the outer wall is HELD AT THE WALL where it left (`_exit_spot`: the nearest walkable cell) - never dropped,
  never a dot drawn somewhere else inside. A death closes it again. Switch: `exit_tail.EXIT_TAIL_ON` (on).
Live, the end of the route is not known yet, so after the moment every point may leave - the FALSE case of the
bench (power at 60 s, no escape) measures what that costs.

Review fix (`102be4e`): an F10 / a perceived gate is NOT power - the owner presses F10 at every switch, minutes
before the gates have power. `exit_open_t(moments, counter, *, died, complete)` is THE rule (localizer, batch
alignment, Routes page via `exit_from_ticks(ticks, statuses, counter)`): gates powered (a cue or the HUD counter
at 0) or a gate opened opens the wall at that time; an at-gate moment only when the counter was never read
before it or last read 0; offline (whole trial known) a mark counts only in a trial with no power at all. A DEAD
reading closes the tail everywhere (the feed's exit spans and the filter's occupancy); a living own status after
it (a misread DEAD) reopens it as a new span.
Review 11: sound never opens the wall (`Localizer._on_cue` ignores `source == "audio"`; MatchModel also prefers
the HUD), and a counter 0 that a LATER reading > 0 contradicts is taken back (`exit_tail.counter_readings`: the
count never goes up, so that 0 stands for the later value) - live (`ExitWatch` re-decides on every reading and the
tail closes again) and offline alike, unless something else showed power.

`tools/bench_exit.py`, seeds 7000-7019, all realism switches, marks, carry at 160 s, escape 15 m. Cells: samples
(runs). Cases: **escape** (power, out through a gate); **false** (power at 60 s, no escape - the cost of
opening the wall live); **back** (out 15 m, then back in); **f10** (F10 at a switch at 60 s with the counter
above 0, never powered: must equal OFF).

| map | case | tail | false LOCKED | dot > 20 m wrong / dot | truth past the wall: published / dropped | offline top true / confident & FALSE |
|---|---|---|---|---|---|---|
| square arena (outline) | escape | on / off | 0 / 0 | 0 / 0 | 2121 / **0** vs 1155 / **966 (18 runs)** | - |
| square arena | false | on / off | 0 / 0 | 0 / 0 both | identical (0 / 0) | - |
| square arena | back | on / off | 0 / 0 | **97 / 97 (2 of 2 runs)** vs 61 / 61 (1 of 1) | 5949 / 0 vs 4386 / 1563 (18) | - |
| Azarov-like | escape | on / off | 0 / 0 | 0 / 0 both | 2047 / 0 vs 1542 / 505 (11) | 0/20, 0 both |
| Azarov-like | false | on / off | 0 / 0 | 0 / 0 both | identical | 0/20, 0 both |
| Azarov-like | back | on / off | 0 / 0 | 0 / 0 vs 11 / 25 (1 of 2) | 5914 / 0 vs 4832 / 1082 (11) | 0/20 vs 1/20, 0 both |
| Azarov-like | f10 | on / off | 0 / 0 | identical (0 / 0) | identical | identical (1/20, 0) |
| Azarov + structures | escape | on / off | 0 / 0 | 48 / 48 (1 of 1) vs 38 / 38 (1 of 1) | 1903 / 103 (1) vs 1520 / 486 (14) | 1/20, 0 both |
| Azarov + structures | false | on / off | 0 / 0 | 0 / 0 both | identical | 0/20, 0 both |
| Azarov + structures | back | on / off | 0 / 0 | 89 / 89 (2 of 2) vs 69 / 130 (2 of 3) | 5674 / 273 (1) vs 4989 / 958 (14) | 1/20, 0 both |
| Azarov + structures | f10 | on / off | 0 / 0 | identical | identical | identical (1/20, 0) |

Reading: the tail does what it is for (an escaping pose is held at the wall, not dropped: 0 dropped on two maps
of three), costs nothing when the player does not leave (false and f10 equal OFF), and never makes a LOCKED. The
"back" case (out, then back in) is where it is not free: the held-at-the-wall stretch lets a few more wrong dots
through on the square arena (2 runs against 1) - those are CONVERGING dots, the round 7 wrong-dot mechanism
below, not a lock. Offline the true placement is top in 1 of 20 either way (Azarov-like back: 1 -> 0, one run).
ms/tick 0.24-0.42 (with 4 benches in parallel: upper bounds).

### Whose camera is it (`localization/camera_owner.py`; numbers: docs/research/2026-12-15/1_camera_and_falls.md)
- **Hooked: the camera is clamped** (picture / count ratio 0.10, healthy 0.84; 100-400 deg counted in single
  hooks). Built: the counts made while hooked are dropped from the heading by ONE rule (`camera_counts` /
  `CameraCounts`; a test pins that the incremental and the vectorised forms agree), with two switches, both
  **OFF**: `DROP_CLAMPED_LIVE` (`Localizer._snap`, every read of the yaw goes through it) and
  `DROP_CLAMPED_OFFLINE` (`track.integrate`: route_m, the batch alignment, the Routes page). They are separate
  because the risks differ: live a turned heading can earn a wrong dot; offline it only turns the rest of the
  route. Why OFF: bench and real-trial check below. This corrects the heading audit's "hooked ratio 0.94".
- **Carry radius** = carried speed x max(0, seconds - `CARRY_LIFT_S` - `HOOK_CUT_S`): the killer stands still
  ~2 s after the carried reading (`CARRY_LIFT_S` = 2.0, **an ASSUMPTION**: 4-5 pickups) and the hook animation
  starts 1.34 s before the hooked reading (`HOOK_CUT_S`, 14 held-out hooks, 1.0-1.7 s); a carry that does not
  end on a hook subtracts only the lift. For the median 9.1 s carry: 21 m instead of 33 m.
- **Heading at a carry's end: keep 0** (`CARRY_PSI_KEEP` 0.3 -> 0.0: unknown, uniform; nothing supported 0.3 /
  30 deg). `CARRY_LOSES_HEADING` stays **OFF** - bench below (no evidence either way).
- Downed: the player's camera, counts kept. A picture cut in the player's own state is NOT a heading reset
  (the cut detector stays unwired). Falls: nothing verified - no stagger model and no speed hook (it would be
  dead code).
- Hook for later: `Localizer.disturb(psi_keep, psi_sigma_deg, radius_m)` - the breadcrumb frame broke NOW (the
  carry's end calls it; a measured camera cut or fall would).
- Simulator: realism switch `measured-camera` (opt-in, NOT part of "all switches", so the realism rows stay
  comparable): the carried camera turns with the killer, the hooked camera ignores the look-around counts, the
  heading after the unhook is uniform.

Bench (`tools/bench_global.py --scenario trial --carry-at 120 --duration 240 --marks --gate`, outline maps, the
measured-camera world = all realism switches + `measured-camera`; "B" = `DROP_CLAMPED_LIVE` +
`MEASURED_CARRY_RADIUS`). Cells: runs with a dot > 20 m wrong / runs with a dot (samples). 0 LOCKED anywhere.

| world, seeds | B off | B on | B on + carry loses heading (keep 0) |
|---|---|---|---|
| measured, square arena, 7000-7019 | 1/3 (325/470) | 3/4 (1239/1269) | 1/1 |
| measured, Azarov + structures, 7000-7019 | 1/1 (155) | 0/0 | 1/1 |
| default world, square arena, 7000-7019 | 1/1 | 0/0 | - |
| default world, Azarov + structures, 7000-7019 | 1/2 | 1/2 | - |
| measured, square arena, 7000-7099 | 3/5 (423/568); 5/100 within 5 m at the end | 6/8 (1359/1434); 8/100 within 5 m at the end | - |

Decision: **B stays OFF live** for now. These are a handful of runs: they say nothing about the counts (which ARE
wrong on a hook, measured on video); what fails is the dot rule - B lets the filter converge more often, and
under the old rule every convergence was a dot. With `DOT_NEEDS_CONFIRMED` (below) B is to be judged again in the
measured world. Offline (`DROP_CLAMPED_OFFLINE`) is OFF until a real-trial check decides it: heading closures
across a hook need a place seen both before the carry and after the unhook, and a first read-only pass
(scratch `hook_closure.py`, no path prior, symmetric cluster bar) found NO such view pair in the first four hooks
(Azarov, Freddy) - the carry before every hook also turns the camera by an unknown amount (A1), so a closure
across a hook mixes the carry's turn, the hook's counts and the unhook snap. Not decided; left OFF.

### The wrong dot and the wrong LOCKED

Choosing seeds 7000-7199 (authored arena, `--realism`, 200 runs; `bench_localization` + a per-sample diagnosis):
180 of 200 runs showed a dot, **67 of 180 a dot > 20 m wrong** (37 %, 95 % 30-45 %; 24 % of dot samples). By
status: CONVERGING 4207 wrong samples (66 runs), SEARCHING 718 (28), LOCKED 110 (2). CONVERGING (mass >= 0.4,
sigma <= 6 m) was drawn as a dot WITHOUT the governor. Wrong and right CONVERGING dots differ in heading error
(median 99 vs 4 deg) - rotated twins that become unrivalled after the true hypothesis died (heading jumps, count
bursts, obstacles, speed bursts) - and not in mass (median 0.46 vs 0.54), fix count or time since a fix. Nothing
the filter sees separates them except surviving an independent test - which is what the LOCKED veto's `_hold`
asks (held LOCK_TENURE_M, survived new evidence, or a prediction a fix tested). All 65 locked runs were first
locked by "tested"; evidence / metres never produced a LOCK in this bench, so "tested" is the route that
matters and it stays.

**`DOT_NEEDS_CONFIRMED` = True** (`Localizer._govern`): a dot only for the placement `_hold` confirmed
(`_confirmed_xy`, within LOCK_TENURE_SAME_M); any other dot is drawn as an AREA (reason "not sure", the
governor's regions) - and an area pins nothing to the map (`match_model.pose_pin_quality` 0). On outline-only maps
before the grid is confirmed there is no `_hold`, so no dot there (real trials earn none today anyway).

| seeds (200 runs each) | rule | runs with a dot | dot > 20 m wrong: RUNS (95 %) | samples | LOCKED runs | LOCKED > 5 m wrong: RUNS (95 %) |
|---|---|---|---|---|---|---|
| 7000-7199 (choosing) | old (OFF) | 180 | 67 / 180 = 37 % (30-45 %) | 24.0 % | 65 | 2 / 65 > 20 m (diagnosis) |
| 7000-7199 (choosing) | DOT_NEEDS_CONFIRMED | 69 | 3 / 69 = 4.3 % (0.9-12.2 %) | 3.1 % | 65 | 3 / 65 (1.0-12.9 %) |
| **8000-8199 (scored once)** | old (OFF) | 173 | 71 / 173 = 41 % (33.6-48.8 %) | 32.8 % | 51 | 3 / 51 (1.2-16.2 %) |
| **8000-8199 (scored once)** | DOT_NEEDS_CONFIRMED | 54 | **4 / 54 = 7.4 % (2.1-17.9 %)** | 6.5 % | 51 | **3 / 51 (1.2-16.2 %)** |

8000-8199 with the switch: within 3 m after fix 1/2/3/4 4.0 / 16.5 / 40.5 / 58.5 %, final median 1.63 m, p90 57 m,
first dot median 47 s (OFF: 42 s) - fixes, errors and LOCKED identical to OFF (the switch only decides what is
drawn); 2.20 ms/tick (OFF 2.23) (5 processes in parallel: an upper bound).

**The switch does NOT improve LOCKED**: it only decides what is drawn. LOCKED is still wrong in about 3 of 50
locked runs on fresh seeds (round 6's veto; the round-6 "0.00 %" was on 50-100 seeds). No rule tried separates
the wrong locks: trade curve on 7000-7199 (post-hoc, choosing seeds) - confirmed placement 65 locked / 2 wrong;
held >= 20 m 64 / 10; mass >= 0.75 65 / 2; **mass >= 0.9: 28 locked / 0 wrong** (seen afterwards on the
choosing seeds - a CANDIDATE for the next round, to be chosen and scored on fresh seeds; 8000-8199 are spent).

## Round 8 (2026-12-15, lane `m13/leg-review`): why the counted path missed the generators the player moved
On the Routes page the player moves each generator of a recorded trial to where it really was (pins, lead's
`route_bend`). `localization/leg_review.py` (pure) compares, for every stretch between two CONSECUTIVE pinned
stops, the counted chord (rotated by the placement) with the pinned chord; `learning/learners/leg_review.py`
runs it in the digest worker for every session whose pins exist, and the Routes page reads the result with
`leg_reviews(store, session, trial)` (only items made for the CURRENT pins; `leg_reviews_pending` says whether
a review is still owed). A session with no pins costs nothing: the learner's input stamp is empty and no old
session becomes pending (docs/LEARNING.md "Input stamps").

**Per stretch**: `turn_deg` (direction error), `turn_prev_deg` (the same, relative to the previous stretch:
what went wrong INSIDE this stretch), `stretch` (pinned / counted length), sigmas from the pin uncertainty,
`sure`, a machine `cause` and a plain sentence. Causes, first that applies: `too_short` (a chord under 8 m),
`carried` / `hooked` (the killer's or the clamped hook camera inside the stretch, +-5 s like `mouse_yaw`),
`downed` (length only), `starved` (>= 30 % of the stretch in starved capture), `input_stall` (>= 3 s of mouse
counts missing), `floor` (an F6 mark inside the stretch; length only), `turn_rate` (the trial's own turn-rate
fit explains the error), `inherited` (the stretch itself is right, the error came earlier), `ok`, and
`unknown` - when nothing in the recording singles out a cause, it says so ("nothing in the recording explains
it"). Evidence numbers are stored with every item (overlaps, starved fraction, stall seconds, gait fractions,
peak turn rate and flicks, pushing against a still picture, vaults / pallets from `PlaceObserved`).

**Not used, on purpose**: the live optical-flow yaw (`MotionObserved.yaw_rate_dps`) as a "picture turned
without the mouse" detector - measured on the recorded trials its gain is 0.04-0.28 of the counted turn and
own-camera 30 s windows reach 637 deg of "unexplained" turn at p95 against a carried median of 243: it cannot
tell a carry from a flick. The stored video is read only for the stretches that came out wrong (round 8b
below); haste, a vault lunge and a fall are not separated from `unknown` (no evidence stream for them).
Generators are numbered like the Routes page: the N-th generator STOP at the knot's first moment (two stops with
no walk between them are one knot but two numbers; counting knots put every later number one off).

| constant | value | why |
|---|---|---|
| `PIN_SIGMA_M` | 3.0 m | ASSUMPTION: a dragged generator lands within a few metres; no real pins measured yet |
| `MIN_CHORD_M` | 8 m | below it 2 x 3 m of pin error is > 30 deg of direction: `too_short` |
| `LOOP_RATIO` | 3 | path / chord above it: a loop, the chord says little about the path (not `sure`) |
| `SURE_TURN_DEG`, `SURE_LOG_STRETCH` | 10 deg, 0.15 | a stretch is `sure` when its sigmas are below these |
| `SIG_K` | 2.5 | an error counts when it is this many sigmas out AND over `TURN_OK_DEG` / `STRETCH_OK`; 2.0 named pin noise on 6 % of error-free stretches (tuning seeds), 2.5 on 3 % |
| `TURN_OK_DEG`, `STRETCH_OK` | 10 deg, 15 % | smaller errors are never a finding, however sure |
| `PRE_S` | 15 s | evidence window before a stretch (a carry just before the first leg still counts) |
| `STARVED_FRAC`, `STALL_S` | 0.3, 3 s | judged on the stretch itself, not on `PRE_S` |
| `FLICK_DPS` | 300 deg/s | counted turn rate reported as a flick (evidence only, never a cause) |
| `FIT_MIN_PAIRS`, `FIT_SIG_K`, `FIT_MIN_REL` | 3, 2.5, 2 % | turn-rate fit: at least 3 changes between consecutive clean stretches; significant only above 2.5 sigma and 2 % |
| `HEADING_WALK_DEG2_PER_S` | 4 deg^2/s | ASSUMPTION from the heading audit (10-25 deg lost within a minute): causeless wander grows like a random walk, (15 deg)^2 per minute. Fitted on turns instead of changes with this noise, a wander that followed the counted heading read as a turn-rate error in 22 % of trials with heading jumps; with it, 0 % |

**Learned numbers (item 3) - stored and reported, steering NOTHING** (`USE_TURN_RATE`, `USE_SPEED_SCALE`,
`USE_CARRY_TURN` all False in the learner; the aggregate keeps per-setting turn-rate measurements combined with
`mouse_yaw.combine_trials`, a speed scale and the heading lost per carry / hook). No live consumer means no
false-LOCKED row is owed yet; switching one on needs that row first.

Bench `tools/bench_leg_review.py` (simulator, test arena, 240 s trials, pins = truth + N(0, 2-4 m), placement
= truth +-1 m / 3 deg; the truth for a stretch = the same review with noise-free pins). Tuned on seeds
9000-9049; scored ONCE on 9100-9149 (causes) and 9200-9249 (after the carry-loss sigma change). Columns:
`false err` = error-free stretches that got a cause (wrong RUNS in brackets); `named prec` = named causes that
are right; `carry rec` = wrong stretches with a carry in their window named carried / hooked / downed; `misnamed` = a
cause named that the case did not inject.

| case (9100-9149, fresh) | false err (runs) | named prec | carry rec | rate rec | misnamed | sigma cov turn / len |
|---|---|---|---|---|---|---|
| clean | 17/294 (6 %) (11) | - | - | - | 0/1 | 92 / 95 % |
| turn (turn rate off by 4-10 %) | 2/44 (5 %) (2) | 98/98 (100 %) | - | 97/251 (39 %) | - | 94 / 94 % |
| carry | 13/161 (8 %) (10) | 62/62 (100 %) | 62/73 (85 %) | - | 0/13 | 93 / 95 % |
| heading jumps | 4/129 (3 %) (3) | - | - | - | 0/83 | 98 / 95 % |
| haste bursts | 14/270 (5 %) (10) | - | - | - | 0/33 | 93 / 95 % |
| all realism | 5/47 (11 %) (4) | 81/82 (99 %) | 70/75 (93 %) | 4/37 (11 %) | 0/10 | 97 / 95 % |

Read: a named cause is right 99-100 % of the time; a carry is found in 85-93 % of the stretches it spoiled;
haste and heading jumps are never misnamed as a carry or a turn rate - they stay `unknown`, as they should.
The cost is the false findings on error-free stretches (3-8 %, `unknown` on pin noise beyond 2.5 sigma) - the
honest price of 3 m pins on 8-30 m chords. Turn-rate recall per stretch is low (33-39 %): a 4 % error over a
40 deg heading change is 2 deg, below anything a 3 m pin can show; the trial-level fit finds it in 63-68 %.

| learned number (9200-9249, fresh) | trials | median sigma | median abs error | within 2 sigma | false significant |
|---|---|---|---|---|---|
| turn-rate error eps | 152 | 0.024 | 0.010 | 151/152 (99 %) | 0/111 (0 %) |
| walking-speed scale | 193 | 0.046 (log) | 0.034 (log) | 176/193 (91 %) | - |
| heading lost per carry | 62 | 24 deg | 10.6 deg | 50/62 (81 %) | - |

Verdict on item 3: the turn-rate measurement passes (calibrated, no false significance on 111 trials with a
true rate); the speed scale is slightly over-confident (91 % within 2 sigma); the carry loss is measurable but
its sigma does not cover 19 % of the trials once other realism switches are on (heading jumps between the
two stretches) - it fails its bench. All three stay OFF: none has been seen on a real pin, and one pinned trial
(sigma 0.024) is worth about one `mouse_yaw` closure; wiring the turn rate into `mouse_yaw.combine_trials` as
one more measurement is the next step, with its own false-LOCKED row.

Real recordings (plausibility only, no pins exist): zero-error pins were put on the generator stops of 23
recorded trials (27 sessions). Result: only `ok` / `too_short`, never a false cause; 33 of 57 carries fell
inside a reviewed stretch and all 33 were in its evidence; no `carried` evidence without a carry within 20 s;
starved evidence on 16 of 129 stretches, all on the four sessions known to be starved (2026-11-10 155752,
183932, 224642, 231840). Cost per session: parsing the events 0.1-2.7 s, the review 0.02-0.08 s per trial.
Localizer unchanged: `bench_localization.py` (50 seeds) after = before, 96 % within 3 m after fix 4, 0/29
locked runs wrong, 1.02 ms per tick.

Not verified: any real pin (the owner has not moved a generator yet), `PIN_SIGMA_M`, the walk constant, and
whether real carries turn the camera the way `Realism.carry_turn` does.

## Round 8b (2026-12-15, lane `m13/leg-review`): the footage of a stretch that came out wrong
The owner: "observe the footage during, before, and after the time of the moved generator". `leg_footage` (a
learner after `leg_review`, same input stamp) looks at the stored picture of the stretches whose direction is off
or whose cause is `unknown` - first +-`END_S` (10 s) around each moved generator, then along the stretch - and
says WHEN the counted heading left the picture, by how much, with a sigma and the number of view pairs behind it,
and whether movement keys were held while the picture stood still. `localization/leg_picture.py` is pure (the
heading audit's method: ORB keyframes, gain-free losses of pairs whose views overlap, the robust drift curve of
`heading_drift.solve_drift`); `learning/footage.py` reads frames (only inside `ui.playback.safe_video_windows`,
the name column blacked out before anything looks, nothing stored but numbers). The events-only review is
written first (the page has an answer at once); a digest stopped inside the footage leaves the footage owed for
the session (`tests/test_leg_footage.py`). No video any more: the stretch says so and the review stands.

| constant | value | why |
|---|---|---|
| `BUDGET_S` | 150 s of work per session (a pause for a trial is not work; a new move of a generator ends it) | at the worker's idle priority, two threads: ~0.2 s of work per second of trial measured (800 keypoints), so 5-10 stretches with their ends |
| `END_S` | 10 s | before / during / after a moved generator |
| `KF_N` | 800 | keypoints per keyframe: 400 left 41 % of the moments of one trial without a usable pair, 800 31 % |
| `PAIR_WIN_S`, `PAIR_MAX` | 15 s, 16 | pairs per keyframe (the 6 nearest + spread): bounds the matching cost |
| `JUMP_MIN_DEG` | 15 deg | chosen on 5 tuning trials |
| `JUMP_MIN_COVER`, `JUMP_MIN_VIEWS` | 10 pairs, 3 keyframes | 3-7-pair "jumps" were most findings on untouched footage; pairs share keyframes, so the independent count is the distinct frames on the poorer side |
| `SIGMA_FLOOR_DEG` | 2.5 deg | in quadrature: with 1.0 only 73 % of measured sizes were within 2 sigma, with 2.5 89-96 % |
| `STILL_PARALLAX_DEG`, `STILL_MIN_S` | 0.15 deg, 2 s | standing frames show 0.0-0.2 deg residual motion, running 1-8 |

**Validation on REAL recordings** (`tools/bench_leg_picture.py`): the picture's shifts do not depend on the
counts, so the recorded counts were corrupted by a known amount at a known moment - 35 or 20 degrees dropped at a
random moment of a leg-like window (20-80 s), 1.08 over 30 s, nothing (control) - and the forward key injected
over standing spans. 150 s of own play per trial (from 30 s, before the first down / carry). Tuned on 5 trials
(2026-11-09_222643, 2026-11-11_004523, 172957, 180136, 2026-12-14_164517 trial 0), scored on 5 others
(2026-11-11_010429, 174648, 2026-11-12_222953, 2026-12-14_164517 trial 1, 194422) with the thresholds frozen.
Two draws of random moments on the held-out trials (the second is the committed tool's):

| held-out (5 trials, 120 drops each draw) | draw 1 | draw 2 |
|---|---|---|
| dropped counts found at their moment, right size (+-12 deg) | 50/120 (42 %) | 36/120 (30 %) |
| moments some usable view pair spans | 92/120 (77 %) | 76/120 (63 %) |
| found, of those | 50/92 (54 %) | 36/76 (47 %) |
| measured size within 2 sigma | 48/50 (96 %) | 33/36 (92 %) |
| jumps reported elsewhere in corrupted windows | 0 | 0 |
| jumps on untouched windows (60 per draw, 47-48 min) | 1 | 3 |
| scale 1.08 over 30 s read as a jump | 0/60 | 0/60 |
| keys held over a standing span found / still-with-keys on untouched footage | 9/9 / 0 | 9/9 / 0 |

Read: when it speaks it is right about the moment and the size (no misplaced jump in 240 corrupted windows,
sizes calibrated). It is deaf for a third of the moments: across a flick of 150-250 deg between two keyframes
(15 fps recordings) no view overlaps, and a loss there is invisible until the player looks back - the "top-band
correlation cannot follow flicks" limit of the heading audit, again. The jumps on untouched footage (0.02-0.08
per minute) may be real heading losses (the heading audit measured 10-25 deg within a minute) or false; nothing
tells them apart. Hence `PICTURE_CAUSES` stays OFF: the picture is a sentence beside the review ("Footage: at
3:12 the picture seems to turn about 35 degrees without the mouse"; never that it AGREES - silence proves nothing at this
recall), the leg's cause stays the events' own.

Cost: measuring 25-44 s per 150 s of trial at nice 15 with two threads (0.17-0.29 s per trial second); the check
itself 30-150 ms per stretch. End to end on 4 real trials (pins turned 35 deg after the second generator, so 8
stretches wanted the picture; the counts themselves untouched): 36.8 s for one 86 s stretch, 76.8 s for two,
and the budget stopped two sessions at 150 s with 8 of 9 / 5 of 6 windows measured - real stretches are long
(50-400 s between moved generators). 6 of 8 had too little to compare, in 1 nothing stood out, 1 had an
18 deg parting (+- 3, 22 views) on untouched counts - the same unknowable kind as the control jumps above. Not verified: a real stretch with real pins; the 4:3 / 5:4 / 16:10 layouts beyond
the two laptop trials; the StaticMask of the heading audit (status icons that stay put) is not applied.

## Object grouping (2026-12-16, M16 lane `tether`, `localization/route_objects.py`)
One generator worked on from several sides, or revisited after the route drifted, is ONE object - on the live pane
(`world/match_model.py` `_visit` calls `route_objects.decide`), after the trial and on the Routes page
(`route_edit.group_objects(inp, edit=None)` = `route_objects.group`: the same rule replayed over the whole trial - the
stops, the player's F9 / F10 presses `inp.marks` as visits without an end, the HUD readings `inp.counter` - then the
player's joins and splits; an empty `counter` / `marks` means "not known": nothing is taken for done). `tests/test_route_objects.py` pins that the live MatchModel ends a simulated trial with the offline groups.

**Rule.** A new generator / gate visit is compared with every earlier object of its kind whose LAST visit lies in the same
route piece (match-model segment). Likelihood ratio of "the same" (Rayleigh, sigma below) against "another one" (a 40 m
disc that keeps the minimum gap, blurred by the same drift); posterior over all candidates and "new"; merged at
`MERGE_P`. A done generator (counter dropped while the player was at it, let go within 3 s) is 20x less likely to be it
- except right at it, where the minimum gap decides (the drop was a teammate's; it is reopened). Two done groups are never
one. One more object than exist (8 generators, 3 gates) joins the likeliest pair: in one piece by the ratio, across a
carry / hook only pairs that pass the ring test (an unknown turn about the carry point keeps the distance to it, give or
take the carry limit + 3 sigma); `sure` = the pair's share of the evidence. Across a break a merge is a PROPOSAL
(`sure` <= 0.6 < `APPLY_SURE`) unless one pair holds >= 99 % of it. The why sentence says the drift ("the route drifted
about N m between them") and `route_objects.issues` turns it into `third_gate` / `too_many_gens`.

| constant | value | why |
|---|---|---|
| `SIDE_SIGMA_M` / `DRIFT_PER_M` | 2.5 m / 0.042 per m | Rayleigh fit of `ui/around.py`'s MEASURED revisit errors (p90 3 m + 9 %, median 2.5 m + 3.5 % of the walked length; 13 picture-confirmed revisits); the four repair sides of one generator stand ~4-5 m apart |
| `DRIFT_PER_TURN` | 0 | the path direction per metre is dominated by strafing (median 22 deg per metre walked over 127 revisit pairs of the owner's trials) - no evidence beyond the walked length. `RouteInput.yaw` (the signed counted camera heading) exists since the M16 contract; no turn term is built on it yet |
| `GEN_MIN_GAP_M` | 12 m | ASSUMPTION (`turn_scale.DIFF_MIN_GAP_M`). Closest picture-confirmed DIFFERENT pairs: 10.8 m after 56 m walked (Eyrie, 2026-12-14_213709), 12.2 m after 101 m (RPD, 2026-12-14_195606) - consistent with >= 12 m within the drift, not a proof |
| `GATE_SIDE_SIGMA_M` / `GATE_MIN_GAP_M` | 4 m / 24 m | a gate is ~8 m wide (switch and way out) / GUESS: the two gates stand in different stretches of the wall |
| `DONE_FACTOR` | 0.05 | GUESS; picture: a REPAIR 7.3 m from a done generator after 52 m was another one (Dead Dawg 2026-11-10_224642) |
| `MERGE_P` = `APPLY_SURE` | 0.8 | set before scoring (not tuned on the pairs below) |
| `CROSS_SURE_MAX` / `COUNT_CERTAIN` | 0.6 / 0.99 | a merge across a carry is never applied by itself |
| `SAME_VISIT_S` | 6 s | resumed within 6 s and within 2 sigma + 2 m: one visit (not counted twice) |
| `match_model.RETETHER_SPREAD` | on | display only, see below |

Time between visits is used only for `SAME_VISIT_S`: the walked length carries the drift (picture: 250 s and 285 m apart,
8 m off, the same generator - Torment Creek), and the old 20 s window split such revisits. Changed on purpose:
`test_far_or_late_or_done_generators_are_other_ones` ("late" = 13 m after a 40 m walk instead of 7.7 m after 40 s with
8 m walked, which is now the same generator: `test_back_at_it_after_standing_long_is_still_the_same_one`).

**The owner's 50 trials** (knowledge/evidence/trial_tracks, read-only; scratch `m16/tether/measure.py`): 283 generator
stops -> objects: old reference (6 m from the first place, one piece) 209, old live rule (+ 10 m within 20 s) 207, new
197 (198 with the two proposals kept apart). Trials above 7: stops 12, reference 1, old live 1 (Mother's Dwelling
2026-11-10_165507), new 0 (applied only: that one, its 8th object is a proposal). Exit gates above 2: old 1, new 0.
**Pictures** (own trial picture only, `playback.safe_video_windows` + name mask, 24 pairs, nothing left the scratch
folder): merges the new rule makes and an old rule did not - 11 of 11 judged the same generator (0 wrong; 1 unsure,
1 not viewable: no safe window); of 7 near pairs nobody merges (< 15 m, one piece) 5 different, 1 the same (missed:
9.6 m after 74 m with a different generator 10.8 m away competing), 1 unsure. The old live rule missed 7 of the 12
picture-confirmed same pairs, the old reference 10. Proposals: Mother's Dwelling 8th generator (19 m after 614 m,
sure 0.41) looks like a different generator - correctly only a proposal; Sanctum's third gate (across a carry, 0.5) unsure.

**Simulator** (`tools/bench_route_objects.py`, `sim/route_visits.py`, 100 seeds x 600 s, one carry + hook, 3 gate visits;
"off/m" = median metres off per metre walked of true revisits; the owner's median is 0.035):
| drift | off/m | stops / gens | objects ref / old live / new | wrong merges ref / old / new | missed in one piece ref / old / new | missed across a carry (all) | gates (max) |
|---|---|---|---|---|---|---|---|
| 2 % | 0.037 | 5.18 / 3.55 | 3.72 / 3.70 / 3.68 | 0 / 0 / 0 | 4 / 2 / 0 | 13 | 2 |
| 5 % | 0.055 | | 3.82 / 3.78 / 3.70 | 0 / 0 / 0 | 14 / 10 / 2 | 13 | 2 |
| 10 % | 0.089 | | 3.93 / 3.86 / 3.81 | 2 / 2 / 1 | 27 / 20 / 14 | 13 | 2 |
`group()` costs 0.4 ms per trial (median).

**Re-tethering live** (`match_model._retether`, `RETETHER_SPREAD`): back at a generator of the same segment, the drawn
past moves onto the present by the drift's share of the offset since the LAST visit's recorded place (drift variance /
(drift + side variance)) - a touch draws the find at the visit, so a later revisit corrects only what drifted after it;
a carry ends the segment and with it any shift of the older one - in full up to
the last visit and linearly less to nothing at the player: the trail runs back into the generator, which is drawn once.
The recorded places (`rx`, `ry`) stay; `lx`, `ly` and `seg_trail` move. Never an input to the localizer, the display
governor or LOCKED (no event is published). Around-you error at the revisit, before -> after (bench, p90):
| drift | trail between the visits | the object's first place | finds before it |
|---|---|---|---|
| 2 % | 1.9 -> 2.1 m | 2.1 -> 2.0 m | 6.0 -> 6.1 m |
| 5 % | 4.5 -> 3.5 m | 4.1 -> 2.6 m | 14.1 -> 15.2 m |
| 10 % | 6.7 -> 4.3 m | 5.6 -> 3.2 m | 25.5 -> 26.0 m |
Medians move by <= 0.3 m. Older finds do not gain (their error is the heading, which a translation cannot mend); they move
with the trail so that they stay on it. Not wired: a live merge by COUNTING (8th generator / 3rd gate) - wrong merges are
worse live, and on the owner's trials the new rule never needs one inside a segment.

## Placing a route automatically (2026-12-16, M16 lane `placer`, `localization/route_autoplace.py`)
The Routes page asks `propose(inp, map, learned, edit=None, limit=5, *, exclude=None)` off the Qt thread for the best placements of a trial,
best first, each a `RouteEdit` (the player's anchors in `edit` kept as the same objects), a `share` and plain reasons, and
`ask_next(inp, map, learned, edit=None, proposals=None, *, showable=None, exclude=None)` for the one moment worth the
player's answer. `inp.exit_t` (exit_tail.exit_open_t: from when the route MAY run past the wall) and `inp.escaped` come
with the route. `exclude` = the trial itself ((session, start_ns): every trial of that session; or "<session>#<trial>"):
its own visits are taken out of every learned place (weight by their share; a place only it made is gone). Without
`exclude` only places with two or more trials behind them are used, so forgetting it cannot make a trial confirm itself
(test `test_a_trial_is_not_placed_by_its_own_earlier_placement`). Pure and deterministic: nothing is written, nothing is learned
from a proposal, `AUTO_PLACE` stays False, the last two runs are kept in memory (`_RUNS`, keyed by the identity of the
caller's objects: ask `propose` and `ask_next` with the SAME objects). `()` / None when there is nothing to say (no
outline, two floors, `{"waiting_for": "floors"}`, odd input - it never raises).

**Model.** A trial is cut into PIECES at its gaps (carry, hook, ... `RouteInput.pieces`) and each piece into SEGMENTS of
at most `SEG_M` of path. Per segment an exact grid posterior over (turn, start cell); a chain links the segments: inside a
piece the next segment starts where this one ends and its turn differs by a 4 deg core or a 20 deg jump (heading audit),
across a gap the next piece starts anywhere within the gap's `limit_m` (+3 m, soft 3 m edge) with a free turn. Exact
forward-backward gives every segment's marginal. Evidence per segment, each a switch in `Terms` (ablation below):
inside the outline (one point per 4 m, the exit tail allowed past the wall), gates at the wall, an escaped route ends at
the wall, generator groups (`route_edit.group_objects`, the lane `tether` rule) near expected places (learned spots by
quality, published spots at their chance value, tile slots and the main building OFF), and the player's anchors.
Across pieces (outside the chain): two generator groups 4-12 m apart cost 1.5 nats (one generator re-visited, or two at
least 12 m apart), every gate place beyond two costs 3 nats. A tether group with `sure < route_objects.APPLY_SURE` counts
as its separate visits and is never paired with itself; inside one piece no pair term at all (the route's own drift is
in the route sigma).

**Proposals and share.** Every piece is judged at its middle segment. The proposals are the disjoint families (8 m, 20
deg) of the most uncertain of those, each completed by the best placement of every other segment; `share` = P(every
piece's middle lies in this proposal's family), computed exactly by a restricted forward pass for the top
`EXACT_SHARES`, by the same ratio for the rest. Disjoint at the lead, so the shares add up to at most 1. Below
`SURE_SHARE` the first reason says "A guess: ...". The list of places may be wrong for the whole trial (another layout,
a shuffled list): the evidence is a mixture of "the list holds" (`LIST_TRUST`) and "it says nothing", weighted by how
well each explains the trial.

| constant | value | why |
|---|---|---|
| `CELL_M` | 2.5 m | a third of the 8 m "right" radius; 2.0 m cost 1.6x for no measured gain |
| `PSI_STEP_DEG` | 6 | 4.2 m at 40 m from a segment's start; 5 deg cost 1.2x |
| `SCALE_BANK` | (1.0,) | the size bank (0.94, 1.0, 1.06) bought nothing measurable on 24 tuning seeds with a +-4 % speed error (all pieces right: pool 25 vs 21 %, miss25 21 vs 17 % - one seed each) at 2.8x the cost; the segments absorb the size error |
| `SEG_M` | 80 m | rigid pieces were confidently wrong (one 371 m piece: 18 m rms residual of its own best rigid fit, 80 m off at share 0.78); 50 / 120 m in the ablation |
| `HEAD_CORE_DEG` / `HEAD_JUMP_DEG` / `HEAD_JUMP_RATE_S` | 4 / 20 / 1/60 s | turn-rate error over one segment / heading audit jumps (10-25 deg) / autofit's rate |
| `OUT_TOL_M`, `OUT_COST_PER_M`, `OUT_CAP`, `OUT_WEIGHT` | 2 m, 1.2, 4, 0.5 | the outline's drawing error, global_match's cost, a capped corner, points 4 m apart are not independent |
| `ESCAPE_WALL_M` / `P_GATE_ESCAPE` | 4 m / 0.75 | with the gates open (`exit_t` known) an escape ends past the wall or this close inside with probability 0.75, else anywhere inside (the hatch): "escaped" never forces the end to the wall (test `test_an_escape_through_the_hatch_is_not_forced_to_the_wall`); without `exit_t` no escape term at all |
| `ROUTE_SIGMA_M` + `ROUTE_SIGMA_FRAC` | 2 m + 2 % of the segment | where a stop lies in its segment |
| `P_OFF_LIST_MIN` | 0.3 | a generator is on none of the listed places at least this often (missing places) |
| `LIST_TRUST` | 0.7 | prior that the list holds for this trial; 1.0 = the list believed whole (row trust1) |
| `GENS_SAME_M` / `GENS_APART_M` / `GENS_BETWEEN_NATS` | 4 / 12 m / 1.5 | one generator vs two (layout_learning.AUTO_GEN_GAP_M) |
| `THIRD_GATE_NATS` | 3 | at most two gates |
| `EXACT_SHARES` / `MINOR_MODEL_W` | 3 / 0.15 | cost: the rest of the proposals take the exact ones' ratio; a reading of the list under 15 % borrows the main reading's restricted pass (error <= its weight) |
| `TEMPER` | 1.0 | the shares were calibrated within bin noise on the tuning seeds (below); no temper chosen |
| `ASK_SPREAD_M` | 8 m | no question when the remaining placements lie closer than the "right" radius everywhere |
| `ASK_AWAY_S` / `ASK_STEP_S` / `ASK_FIXED_M` | 3 s / 2 s / 5 m | not next to a point already set / moments considered / a piece fixed by two points this far apart |

**ask_next.** A piece nobody has touched first (the longest): its first generator stop + 1 s, else its first moment;
then the moment where the remaining placements lie farthest apart (the posterior spread per moment from the segment
marginals); None when that spread is under `ASK_SPREAD_M` everywhere. Never inside a gap (+-0.5 s), never within 3 s of a
point the player set, never where `showable(t)` says no picture (the caller's predicate: downed, carried, no video).

**Bench** (`tools/bench_autoplace.py`; simulator on six real outlines, 14 Poisson generator places, two gates on the
wall, 70 % of trials carried, half escaped, every third with an extra gap, turn rate off by up to +-5 %, speed by
+-4 %). Lists: `pool` = the 14 true places, `miss25` = a quarter of them missing, `wrong` = the true ones plus as many
false ones, `none`, and the controls `shuffled` (places drawn anywhere) and a wrong map's outline. "Right" = within 8 m
(median) and 20 deg per piece. Chosen on seeds 5000-5029 (and 24 seeds for the size bank), scored ONCE on fresh seeds
7000-7049:

| row (50 fresh seeds) | first piece right | all pieces right | right in top 3 | share >= 0.5: n / right | ms p50 / p90 |
|---|---|---|---|---|---|
| today (batch_trial) pool / miss25 / none | 32 / 20 / 2 % | 10 / 6 / 0 % | - | - | - |
| autofit (m14) pool / miss25 | 40 / 18 % | 6 / 2 % | - | - | - |
| **placer** pool / miss25 / wrong / none | 36 / 18 / 22 / 4 % | 14 / 8 / 10 / 2 % | 24 / 12 / 16 / 4 % | 6/67 %, 3/33 %, 4/50 %, 0 | 570 / 1170 |
| placer, shuffled list (control) | 0 % | 0 % | 4 % | 1 / 0 % (trust1: 4 / 0 %) | |
| placer, wrong map (control) | - | - | - | 0 (mean share 0.02) | |
| + 1 / 2 / 3 player anchors, list miss25 | 42 / 46 / 70 % | 20 / 24 / 36 % | 26 / 34 / 48 % | 9/67, 15/67, 18/72 % | |
| + 1 / 2 / 3 player anchors, no list | 28 / 34 / 62 % | 14 / 10 / 26 % | 16 / 20 / 36 % | 7/57, 9/44, 13/77 % | |

Ablation on `miss25` (first / all pieces right, base 18 / 8 %): outline OFF 2 / 2, learned places OFF 4 / 2, rigid pieces
(`SEG_M` 0) 10 / 2 with 5 sure and 0 right, `SEG_M` 50: 22 / 10 at 1.5x the cost, 120: 16 / 6; gates, escape, two
gates, generators apart, published spots, gap links OFF: within one seed (16-18 / 6-8). The size bank 10 / 8 at 2.8x the
cost. The list-doubt mixture (`LIST_TRUST`): with the list believed whole a shuffled list gave 4 sure placements, all
wrong; with the mixture 1. Only the outline, the places and the segments carry the result today; the terms that
measure nothing here (gates, escape, gens apart) stay because they are the rules the player knows, cost nothing, and the
simulator's gates are random points on the wall.

Calibration on the fresh seeds (all lists incl. the shuffled control): share 0-0.2 -> 3 % right (n 210), 0.2-0.4 -> 9 %
(22), 0.4-0.6 -> 44 % (9), 0.6-0.8 -> 40 % (5), 0.8-1.0 -> 75 % (4); with anchors 0.9 -> 80 % (41). On the tuning seeds
the same bins read 2 / 36 / 60 / 100 / 83 %: the share is somewhat OVERconfident on fresh seeds above 0.2 (few cases).
`TEMPER` stays 1.0; fitting it needs a third seed set. The page must keep "a guess" below 0.5 and show the alternatives.

Real trials (owner's 44 stored trials on a copy of the knowledge folder, each without its own places): 0 of 44 get a
share >= 0.5 - every one is shown as a guess. Agreement with the owner's rigid placement on the first piece (13 of the
placed ones; agreement, not accuracy - those placements are rigid and twisted after carries): within 8 m on 2
(Disturbed Ward 2026-12-14_223818 8 m, Ormond 2026-11-09_225642 7 m), 20 m on one, 39-120 m on the rest. The pinned trial
2026-12-15_221311 (Coal Tower, 5 pins, 3 pieces): with no pin the best proposal finds 1 of 5 within 8 m; with one pin
in the first piece (111 s or 135 s) 3 of the other 4; pins in the second / third piece are found only when a pin of
that piece is shown - the pieces are independent across a carry. Cost on real trials: p50 about 0.8 s, max 3.0 s (a
long Coal Tower and Thompson House trial): over the 2 s goal on the longest trials.

`ask_next` bench (`bench_autoplace.py ask`, fresh seeds 7000-7019, no list of places, answers with 2 m / 4 m noise and one
answer in ten anywhere on the map; answers until every piece is right, at most 6, a failure counts as 7): the rule needs
4.70 / 5.10 answers on average (median 4 / 6), "first, last, middle of the longest piece" 6.10 / 6.35, generators only
5.90 / 6.20, random moments 5.35 / 5.20. The rule saves 1.4 / 1.25 answers per trial against the fixed order, so it
ships. 7-8 of the 20 trials are not right within six answers with any order (three-piece trials: each piece needs its
own two points; and the rule stops asking when the placements agree within 8 m even when they agree on a wrong place).

Cost on one thread, below-normal priority (`bench_autoplace.py cost`, simulator seeds 9000-9009): 3 scales / 2.0 m
cells / exact shares for all: p50 2872, p90 5618 ms; now (1 scale, 2.5 m, exact top three): p50 447, p90 1015, max
1028 ms. Not yet used: the carry lane's kept heading across a gap (`Gap.heading_sigma`, 14 deg) and `Gap.move` - a gap
is still a free turn here; the bench above was measured before that merge.

### Round 2 (2026-12-16, lane `placer`): the kept heading across a gap - built, measured, OFF
Lane carry measured that the counted heading mostly survives carry + hook (`Gap.heading_sigma` 14 deg, heavy-tailed;
`Gap.soft_limit_m`). Built: across a gap the next piece's turn follows (1 - `GAP_HEAD_EPS`) N(0, sigma) + `GAP_HEAD_EPS`
uniform (the forward / backward passes convolve every turn image with the radial term, cv2 channels), and the soft
limit becomes a Gaussian radial term (95 % radius = soft limit + 3 m, `SOFT_RADIAL`). `GAP_HEAD_EPS` 0.05 / 0.2 / 0.4 were
alike on the tuning seeds 5000-5029 (0.2 kept). Fresh seeds 8000-8049, three simulator worlds (`bench_autoplace.py sim
--world kept|free|kept10 --baseline`; kept = N(0, 14 deg) with 10 % outliers per carry and per extra gap; free = the
round-1 simulator, the carried camera is the killer's and the unhook a new view, every gap still CLAIMS a kept heading).
All pieces right, round 1 -> with the kept heading:

| world | pool | miss25 | none | 3 anchors, no list | 3 anchors, miss25 | later pieces' turn right (pool / miss25) | share >= 0.5 and wrong (3 anchors: none / miss25) |
|---|---|---|---|---|---|---|---|
| kept | 7 -> 7 | 2 -> 3 | 0 -> 0 | 10 -> 11 | 19 -> 21 | 15 -> 24 / 8 -> 18 of 49 | 5 -> 9 / 6 -> 6 |
| free | 7 -> 6 | 2 -> 3 | 0 -> 0 | 9 -> 9 | 20 -> 18 (4 lost, 2 gained) | 13 -> 11 / 9 -> 10 | 7 -> 9 / 8 -> 5 |

The turns of the later pieces improve a lot where the heading is kept, the placements hardly: across a carry the
PLACE is still open by the soft radius (12 m sigma), and the first piece is typically 8-10 m off. Tying the pieces together
raises the share, so near misses (8-11 m against the 8 m bar) became confident: confident wrong answers were added in both
worlds. The lead's rule (the free world loses <= 2 trials and adds no confident wrong answer) fails: OFF
(`Terms.gap_heading = 0`, `SOFT_RADIAL = False`; tests pin both and keep the built path working). **What would reopen
it:** a first piece placed to better than about 4 m - for example by two of the player's keyframes - so that the kept
heading carries a well-placed piece instead of spreading a near miss; then re-run the three worlds with `--heading`.
`Gap.move` (the carry vector from the picture) would close the place across the gap; nothing fills it yet.

**Share calibration.** `TEMPER` 1.5 / 2.2 calibrated better (log-loss 0.237 -> 0.194 / 0.165 on seeds 9000-9049, mixed
worlds) but placed worse (first piece right with the full list 18 -> 10 / 6 of 50): it stays 1.0. Instead the share is
mapped by `_calibrated`: sigma(1.15 logit(share) - 0.7) (raw 0.5 -> 0.33, 0.7 -> 0.57, 0.9 -> 0.86), then renormalised
to sum <= 1. Monotone, so the ORDER of the proposals is unchanged (test). Checked against the page's words on the fresh
seeds 8000-8049 (shipped configuration, both worlds, 600 cases): share >= 0.8 right 51 % (37 cases, ALL with three
player anchors), 0.5-0.8 75 % (32), 0.2-0.5 31 % (65), below 0.2 3 % (466). So "a guess" below 0.5 holds; "likely"
at 0.8 does NOT: the misses there are pieces the anchors fix at their middle but that are 8-11 m off in median or bent
more than 20 deg overall. The share judges each piece at its MIDDLE segment, the bench the whole piece. Next: the share
over every segment of a piece (one restricted pass, same cost), then refit the map. Until then the page should not use a
second, stronger word above 0.5.

Also in round 2: at most `MAX_SEGMENTS` = 14 segments per trial (a long real trial gets longer segments: the 3 s cases);
`ask_next` logs and RAISES a failure (None only means "nothing left to ask"), `showable` may be a callable or (t0, t1)
windows; proposals hand out plain floats; only `source == "player"` anchors are evidence ("hold" / "draft" are where
the program drew the route). Cost: the shipped path is the round-1 code plus the segment cap and the map (one thread p50
447 ms measured before round 2; not re-measured, the owner was playing); with the kept heading on +10-25 % (pool 650 ->
710 ms p50, two threads, loaded machine). The 3 s real trials were not re-timed either.

## Route solver (2026-12-16, M16 lane `solver`, `localization/route_solve.py`, entry `route_edit.solve`)

The route editor's keyframes ("I was HERE at t") place a recorded route. A route parts at every carry / hook
(`RouteInput.pieces`); pieces are solved in TIME ORDER and an earlier one never sees a later one (a gap passes on the
position of the next link only - since round 2 neither a turn nor the trial's scales, see "round 2" below). Per piece: (1) a rigid weighted Procrustes fit (one
keyframe moves the piece, two fix turn and size); (2) an elastic step in which the route gives way the way dead
reckoning errs - heading and log-length as random walks, a per-trial turn scale k (heading error = k x counted turn,
`RouteInput.yaw`) - least squares in DUAL form (the system is as large as the measurements: 2 per keyframe, tether,
link; the increments come back by suffix sums), Gauss-Newton on the exact rotating model, keyframes / tethers / the
link robust (Huber). Heading and length are integrated, so a solved route cannot tear, kink or mirror. `strain` per
sample: the bend within 20 s against the walk the law allows (+ 5 deg), the size against the speed scale, k against
its prior, in units of STRAIN_Z = 3 sigmas (1 = the limit). Impossible demands are reported (`anchor_conflict` names
the keyframe that fits least, `gap_too_long`), never absorbed. Pure numpy.

| Constant | Value | Why |
|---|---|---|
| HEADING_WALK_DEG2_PER_S / _PER_M / _PER_DEG | 4 / 2.7 / 0.1 | heading audit: 10-25 deg lost per minute (same as `leg_review`); per metre at 1.5 m/s; per counted degree at ~2 200 deg counted per minute (leg_review evidence of 2026-12-15_221311) |
| HEADING_LAW | "time" ("distance" without `yaw`) | bench: "by turn" beats "by time" in 56 % of trials on both seed sets, below the stop rule's 2/3 (outlook 4.3) |
| TURN_SCALE_SIGMA | 0.074 | learned turn rate +- 7.4 % (mouse_yaw v5); passed on with the posterior computed with the piece's FULL turn / size sigmas (the rigid fit used the same keyframes: counting them twice made k over-sure) |
| LENGTH_WALK_PER_M | 2e-4 | ASSUMPTION: ~10 % over 50 m (haste, obstacles, vault lunges) |
| SPEED_SCALE_SIGMA / LENGTH_SCALE_SIGMA / PIECE_SCALE_SPREAD | 0.05 / 0.15 / 0.05 | strain limit from the simulator's speed error; the size prior is wide because real routes were 16-24 % long (outlook 4.3), so two keyframes can fix a size while one wrong one cannot double it; pieces of a trial differ (ASSUMPTION) |
| FIRST_TURN_SIGMA_DEG, FIRST_ROBUST / LOST_TURN_SIGMA_DEG, LOST_ROBUST | 20, Cauchy / 1000 (flat), off | round 2, below |
| ROOM_TURN_SIGMA_DEG / ROOM_SCALE_SIGMA | 3 / 0.03 | room beyond the rigid fit (a walk must not absorb a 40 deg misplacement two keyframes fix) |
| RIGID_PRIOR_SIGMAS | 0.5 | the reference turn (placement; after a gap the end correction of the piece before) counts like keyframes spread over half their sigma: close keyframes cannot spin a piece |
| ANCHOR_HUBER / LINK_HUBER / TETHER_HUBER | 3 / 2 / 2 sigmas | one wrong keyframe bends the route a bounded amount and stays visible as a miss |
| LINK_SIGMA_M, LINK_TOL_M | 2 m (+ how far the previous end can drift), 3 m or 2 sigma of that drift | the end of a piece is an extrapolation from its last keyframe: walk, its turn / size from its keyframes, k (`_end_var`) |
| tether sigma | `route_objects.sigma_m(0, kind) / sqrt(sure)`; none below APPLY_SURE | the side an object is worked from; NOT sigma_m(walked): its drift term is the elastic walk |
| JUMP_EVERY_S / JUMP_SIGMA_DEG | 0 (off) / 20 | rare heading jumps as a change-point test (rank-1 Bayes factor per step against the odds of a jump per 40 s): no measurable effect at k <= 5 keyframes, kept OFF |
| SOLVE_HZ, GN_ITERS, GN_TOL_M | 2 Hz, 20, 1 cm on every NODE | round 2: keyframes lie between nodes (the node grid no longer depends on them); stopping when only the measured points stood still left two close keyframes' pivot turning |

Bench (`tools/bench_route_solve.py`, test arena, every realism switch, one down/carry/hook per trial, turn rate off by
N(0, 7.4 %), placement +- 2 m / 5 deg, keyframes 2 m rms off; tuned on seeds 1000-1049, scored once on 2000-2049).
Whole-route median error of walked samples (m), fresh seeds; `any` = k keyframes per piece, `stops` = k generator /
gate stops of the trial (route_bend's kind):

| k | rigid (`solve_rigid`) | old `route_bend` (stops) | solver | pieces worse than rigid by > 1 m / > 5 m |
|---|---|---|---|---|
| any 1 | 21.3 | - | 16.2 | 10 % / 4 % |
| any 2 | 7.9 | - | 7.1 | 20 % / 5 % |
| any 3 | 7.9 | - | 4.4 | 7 % / 0 % |
| any 5 | 6.2 | - | 2.6 | 2 % / 1 % |
| stops 2 | 18.7 | 19.6 | 14.0 | 23 % / 8 % |
| stops 3 | 9.7 | 15.6 | 9.4 | 19 % / 6 % |
| stops 5 | 7.7 | 8.0 | 3.3 | 3 % / 2 % |

One of 5 keyframes per piece 20-40 m wrong: median 2.7 -> 4.0 m (rigid 8.6 m); that keyframe named in 74 %, another
one in 1 %. Turn scale fitted vs the injected turn-rate error: corr 0.92, median |k - eps| 0.016 against 0.059 for the
control (another trial's eps). Pieces worse than rigid by > 5 m come mostly from pieces with 1-2 keyframes after a carry
(a heading jump the keyframes cannot locate, a link to a badly anchored end): not ~0 yet. Latency, one solve per drag
step, 30 keyframes, laptop at ~45 % load from other lanes: the longest recorded trial (2026-11-10_165507, 1158 s) as the
page draws it (1500 points) p50 7.9-8.3 ms, p95 9.1-10.6 ms; at full rate (23 158 samples) p95 11-12 ms.

Learning: a placed trial with the player's keyframes is learned from its solved positions (`layout_learning
._solved_points`): a keyframe on a stop is that stop at full weight; other stops drift from the nearest keyframe of their
piece (STOP_DRIFT_FRAC, plus how far that keyframe had to be moved), CARRY_TRUST per break, / strain^2 beyond 1;
keyframes with source "auto" never count. Without keyframes nothing changed (golden test, `tests/test_route_placement.py`).

Case 2026-12-15_221311 (the owner's pins as keyframes): the reference left the last piece 10.1 m from both pins
because a rigid piece may not change size: counted chord 37.8 m, pinned 58.0 m, (58.0 - 37.8) / 2 = 10.1 m per pin.
The carry link (72.3 m vs 58.8 m) joins two extrapolations: the end of piece 2 is 65 s past its last pin, the start of
piece 3 118 m of path before its first. The statuses are complete (downed 288.6 -> carried 294.1 -> hooked 310.1 ->
injured 329.7; 0.4 m crawled, nothing while carried or hooked); the limit (16.0 s x 3.68 m/s) is consistent; the
-355 deg counted while hooked lie inside the gap (dropped from `yaw`; in x / y only a constant turn of the piece). The
short chord is a 38 % size error (beyond anything measured, and real routes erred LONG) or one heading jump of ~43 deg
inside the stretch (one jump near 409 s can explain it; leg_footage saw -27 deg there, "too little to compare"). This
session cannot tell the two apart: one more keyframe between 364 and 421 s would. The solver fits both pins (0.1 m)
and shows strain 2.8 on the piece.

### Route solver, round 2 (2026-12-16): the route must not jump when points are put where they belong

The owner's complaint, reproduced on Coal Tower 2026-12-15_221311 (copy of the session's evidence, the owner's five
pins): keyframes put ON the solved route moved it by 28.1 m, a 10 m move of the generator at 111 s moved piece 2 (held
by one keyframe) by 91.5 m, and every piece showed strain 2.8. Causes, each measured separately: (1) priors centred at
data-dependent fits (the rigid fit of the piece's own keyframes, the translation prior at the rigid start: a 22 m
different start moved the result 28 m through a 1e-6 weight on a long lever); (2) posterior variances, size and turn
scale handed from piece to piece (a "trial scale" one edit re-fits: 19.4 m); (3) the carry link pulling a piece the
player had placed with two keyframes (32.6 m, sim seed 9); (4) keyframes inserted as NODES changed the discretisation
(1.2-1.7 m per keyframe); (5) Gauss-Newton stopping on the measured points while the rest of a piece still turned. A
joint MAP smoother over all pieces was built and rejected: its kept-heading chain spread the last piece's 217 deg turn
back to piece 0 and a 10 m edit moved other pieces 6-10 m.

The solver is now a forward filter with FIXED-CENTRE priors: every prior (turn, size, turn scale, place) is centred at
the placement, never at a fit or at what the pieces before found; a piece hands on only where it ended (for the link
of a piece with fewer than LINK_PULLS_BELOW keyframes) and the solved places of objects (tethers). Then the cost each
piece minimises is a fixed function: a keyframe on its minimum leaves it there. Start-independence checked: the rigid
start turned by 0.15 rad or sized 5 % changes the result by < 1 mm (one minimum, no branch to stay on; the proposed
"stay with the last solution" parameter is not needed and was not added).

| Constant | Value | Why |
|---|---|---|
| FIRST_TURN_SIGMA_DEG, FIRST_ROBUST | 20 deg, Cauchy | two keyframes 1 m apart (one generator's two visits) must not spin piece 0: a 1 m move swung it 31 m at a Gaussian 60 deg, 7.8 m now; two far keyframes that say 90 deg meet almost no pull (Gaussian 20 deg: 86.6 deg) |
| LOST_TURN_SIGMA_DEG, LOST_ROBUST, LOST_FOLLOWS | 1000 (flat), off, off | after a carry the heading is lost; 90 deg left two keyframes of such a piece 6-7 m off. Centred at 0, not at the end turn before (it hands nothing on). A Cauchy 15-90 deg helped 1-keyframe rows a little and cost 2-keyframe rows up to 9 points of "worse" (tuning seeds, before and after damping): off |
| KEPT_HEADING_ON | off | the carry lane's Gap.heading_sigma (14 deg) as a robust prior: tuning seeds, free world, stops 1: -2.1 m of median; fresh seeds: -0.6 m (passes the 1 m ship rule there), but an edit in one piece turned the next by 6.5-6.8 m through it (locality). Built, benched, OFF |
| GN_MAX_TURN_STEP | 0.5 rad | damping, below |
| proposals (`Anchor.source == "auto"`, `route_solve._held`) | rule | with two or more of the player's own keyframes in a piece they count nothing; with one they only say where they lie FROM it (a difference measurement: turn and size about that keyframe, all together weighted like one keyframe); without one they are all the piece has. Measured on the merged code: 30 wrong proposals (sigma 4) held a 300 m piece 150 m off against 2-3 exact keyframes, strain 0.6, no Issue. An anchor_conflict names the player's worst-fitting keyframe before any proposal; any of the player's keyframes left beyond 3 sigma (and 1.5 m) means an Issue (tests) |
| LINK_PULLS_BELOW | 2 | the carry link pulls a piece with 0 or 1 keyframes; with two it is only checked (Link.ok, gap_too_long). 1 or 0: no row improved |
| MOVE_HUBER | 1.5 sigma | Gap.move (carry vector from the picture), when somebody fills it: robust, it was wrong once in six |
| CONTINUITY_LEVER (test) | 1.0 | a 1 m move of a keyframe moves no point by more than 1 + R / separation metres (R: distance from the piece's other keyframe); worst over 200 trials 0.87 of it (before: 0.91) |

Stability, worst cases (`tests/test_route_stability.py`; 200 simulated trials with two carries and two keyframes per
piece, and a synthetic copy of the Coal Tower case; before = the solver of m16/integration):

| property | before | now |
|---|---|---|
| idempotence, 1-5 keyframes on the drawn route, sim (worst of 400) | 9.57 m | 0.00 m |
| idempotence, synthetic Coal Tower | 71.3 m | 0.00 m |
| idempotence, REAL Coal Tower (40 draws, 0-10 keyframes) | 28.1 m | 0.0 m |
| 10 m move in one piece -> another piece with two keyframes, sim | 14.1 m | 0.00 m |
| 10 m generator move in piece 1 -> piece 2 (one keyframe), REAL Coal Tower | 91.5 m | 0.0 m |
| 1 m move of one keyframe, sim: worst / p95 of the per-trial worst | 10.7 / 5.9 m | 8.2 / 5.8 m |
| 1 m move of one visit of the 1 m-apart generator, synthetic / real Coal Tower | 198 / 32.6 m | 7.8 / 9.4 m (the lever of two close keyframes: evidence, smooth) |
| strain per piece, real Coal Tower | 2.8 on every piece | 0.1 / 0.0 / 0.5 |

The owner's 217 deg: on the real case the last piece is turned to 233 deg against 21-27 deg for the others and meets
both pins within 0.3 m, with and without the kept-heading prior: nothing passes a turn on, the keyframes decide.

Accuracy (the runs and cases of `tools/bench_route_solve.py`; tuned on 1000-1049, scored on 3000-3049 - TWICE, honestly:
once before and once after the damping fix below, which a 2-seed smoke run of the tuning set found; whole-route median
m; before = the m16/integration solver; worse = pieces worse than rigid by > 5 m), fresh seeds, world "old":

| k | rigid | before | now | worse > 5 m before / now |
|---|---|---|---|---|
| any 1 | 21.3 | 14.8 | 15.3 | 6 % / 7 % |
| any 2 | 7.2 | 7.7 | 5.4 | 6 % / 1 % |
| any 3 | 6.5 | 3.8 | 3.6 | 1 % / 0 % |
| any 5 | 5.6 | 2.6 | 2.4 | 2 % / 1 % |
| stops 1 | 25.3 | 22.5 | 21.2 | 4 % / 2 % |
| stops 2 | 16.2 | 13.4 | 11.9 | 6 % / 12 % |
| stops 3 | 11.0 | 9.0 | 8.2 | 8 % / 5 % |
| stops 5 | 6.7 | 4.2 | 3.4 | 1 % / 0 % |

Other worlds (before -> now): kept any 1 14.1 -> 14.8, any 2 8.4 -> 5.7, stops 1 16.3 -> 15.2; free any 1 14.9 -> 13.5,
stops 1 18.6 -> 21.7, any 2 8.0 -> 6.3; scale any 1 21.5 -> 24.5, stops 1 26.3 -> 27.3, any 2 11.6 -> 8.7; from 2 keyframes
or 3 stops on, every world is better. "Worse than rigid by > 5 m at most 2 %": met at any 2-5 in world "old" (1 %, 0 %,
1 %) and at 3+ keyframes everywhere; NOT met at one keyframe or 1-2 stops (2-17 % across worlds, stops 2 old 12 %, scale
any 1 17 %). What those pieces share: a piece after a carry with ONE keyframe has no turn evidence but the link
inequality - inside the killer's limit its turn is a flat valley. Rigid keeps the placement's turn (the simulator's
carries mostly leave it right), the round-1 solver handed the previous piece's end turn on - exactly what made one edit
swing the next piece (91.5 m on the real case). Stability won (M16 rule: the route must not jump); with one keyframe
the page says "one more keyframe here would settle it".

GN_MAX_TURN_STEP = 0.5 rad (damping): in that flat valley a full Gauss-Newton step with a pulling link spun a piece by
40 rad and threw it 800 m off (tuning seeds 1000 / 1001, world "scale", one keyframe: medians of 422-641 m in the
smoke run, hidden in the medians of 50 seeds). Damped, the 1-keyframe rows of the fresh set moved any 1 17.0 -> 15.3,
stops 1 21.8 -> 21.2, worse 12 % -> 7 % and 17 % -> 2 %. A piece without keyframes is centred where it follows on
(the end before plus the recorded offset); one WITH keyframes keeps the placement as its (1e-6) place centre - centred
at the end before, the flat valley let that weight swing a 1-keyframe piece 12 m with an edit before it.
A Gaussian 180 deg instead of flat would make the valley unique, but moved that piece 2.2 m and failed the misplaced-
truth tests: flat stays.

Latency, the longest recorded trial (2026-11-10_165507, 1158 s, three pieces) as the page draws it (1500 points),
30 keyframes, one drag step, laptop shared with other lanes: cold p50 10-11 ms, p95 12-16 ms; ``warm=<last Solved>``:
drag in piece 0 p95 4.9-6.9 ms, in piece 1 p95 7.5-7.9 ms (it re-solves piece 2 too: that one has fewer than two
keyframes, its link pulls); a keyframe inside a gap 0.2 ms. At full rate (23 158 samples) warm p95 9.6 / 13.5 ms. Warm reuses the pieces before the change, any later piece whose own inputs are unchanged and
the object grouping: bit-identical to a cold solve (test).

### Route solver, round 3 (2026-12-16): one vote per free motion, guards, whose word a keyframe is

The lead checked round 2 with inputs its simulator does not make (scratch `stay2.py`: 80 m map, exact shape, pieces
turned at random; `stay.py`: wide walks, sizes 0.65-1.5) and found two faults. (A) The placement's turn argued with two
exact keyframes: size right, 2 keyframes per piece, error p90 17.3 m where the rigid answer is exact. (B) It could fly
apart: pins put on the drawn route moved it by p95 42.8 m, worst 220 m (809 / 1870 m in the lead's run), keyframes
missed by up to 17 m. One cause under all of it: when two votes act on ONE free motion (the turn of a piece held by
one keyframe, or by two close ones) and disagree by a hair, the cheapest compromise is to BEND the free stretch of
walk beyond the keyframes. A pin that later ended one of the votes released the bend: the route moved where nobody
touched it. Each vote below was found that way, measured, and given exactly one job.

| Constant / rule | Value | Why |
|---|---|---|
| piece 0's turn: a CHORD vote, not a start-heading prior (FIRST_TURN_SIGMA_DEG, CHORD_HUBER; FIRST_ROBUST removed) | sigma chord x tan(20 deg), Huber 2 | a prior on the start heading bent the stretch before the first keyframe (lead's p90 17 m) |
| TURN_KEYS_M | (1.5, 4.0) m, smoothstep | the vote fades while the keyframes learn to tell the turn: their largest distance, on the map AND along the route. (4, 12): exact pairs 4-7 m apart stayed off (p90 0.48 m); never voting: Coal Tower swung 111 m; always: p90 23.9 m |
| CHORD_LOCAL, CHORD_MIN_M | on, 60 m | with keyframes the chord is centred on them: from the free start, a vote that argued with the 1 m pair bent 111 s of free walk (a pin: 1.5 m); 10 m long it held only the loop between the two visits (a 1 m drag of one visit: 25 m). Hard case at 10 / 40 / 60 / 120 m: idempotence 0.59 / 0.52 / 0.49 / 0.50 m, 1 m visit 25 / 5.2 / 3.6 / 2.9 m (chosen on the test case: say so) |
| place prior beside a keyframe | its centre follows the solution | a 2-D vote on a 1-D freedom: at 1000 m it still bent 180 s of free walk by 8 deg when the placement's start lay a few hundred metres off (35 m) |
| turn prior beside a keyframe | its centre follows the solution | flat (1000 deg) it still bent 146 s by 0.2 deg (0.8 m), and against the link's hinge beside one keyframe 0.9 m. With no other vote the piece keeps the turn it started from (the prior's) |
| the carry link (LINK_PULLS_BELOW removed; LINK_TURN_ONLY) | pulls while the keyframes cannot tell the turn (same fade); beside keyframes a TURN-ONLY hinge | counting keyframes (2+: no pull) let a pin 1 s beside the only keyframe drop the link: 177-220 m. A 2-D hinge on the start bent the free walk when the circle was out of reach of a turn (5-17 m); a fixed bearing broke locality (piece 1 of the hard case swung 14 m with a generator of piece 0). The turn-only hinge counts only the part across the radius from the keyframes, beyond what the limit leaves, and nothing inside the circle. Switch off: same accuracy on tuning seeds |
| starts | the rigid fit with and without the piece's own size (the cheaper); with keyframes too close to tell the turn also a start at the prior's turn and one turned toward the link; the cheapest end wins, a tie keeps the first | two keyframes 1 m apart gave a Procrustes turn 44 deg off and a minimum 177 m away |
| GN_BACKTRACK | 6 halvings | the full cost (walk, priors, robust measurements) must fall at every step, or Gauss-Newton stops |
| FALLBACK_ON_MISS, Issue `rigid_fallback` | on | a result that costs more than the rigid fit, or misses a player's keyframe by more than 3 sigma (and 1.5 m) that the rigid fit meets, is replaced by the rigid fit and says so ("This piece could not bend to its keyframes; it is shown placed as a whole."). Without the miss rule, stay.py missed keyframes by up to 104 m |
| GIVES_WAY, YIELD_HUBER | ("hold", "draft"), 1 sigma | `Anchor.source` (contract): "hold" and "draft" lie where the PROGRAM drew the route - they hold it like a firm point and count for rule A like the player's, but give way: Huber at 1 sigma, never named in an anchor_conflict, and if a player's keyframe is still missed by more than 3 sigma the piece is solved again without them (test) |
| walk terms of a step of no length | 0 | 0/0 made the cost NaN, and a NaN cost made the line search and the fallback comparisons silently false |

Before / after (the lead's scripts, copies in the solver lane's scratch folder):

| check | round 2 | round 3 |
|---|---|---|
| stay.py, pins on the drawn route: median / p95 / worst | 0.13 / 42.84 / 220 m | 0.00 / 0.00 / 0.00 m |
| stay.py, keyframe misses: worst; unreported | 4.02 m; - | 1.07 m; none |
| stay.py, 10 m edit -> other pieces with 2+ keyframes | 0.00 m (60 of 60) | 0.00 m (60 of 60) |
| stay2.py, size right, +-180 deg, 2 keyframes: error p90 | 17.31 m | 0.00 m |
| stay2.py, size right, +-180 deg, 3 keyframes: error p90 | 2.37 m | 0.00 m |
| stay2.py, size 1.5, 2 keyframes: pins move worst / keyframe miss worst | 28.5 / 16.97 m | 0.17 / 0.40 m |
| sim, 100 trials: idempotence / 1 m move worst / lever ratio / locality | 0.00 / 8.2 / 0.86 / 0.00 m | 0.00 / 7.05 / 0.86 / 0.00 m |
| synthetic hard case: idempotence (12 test draws; 20 draws) / 1 m of one visit | 0.00 m / 7.8 m (with the 20 deg start prior) | 0.49 m; 0.52 m / 3.6 m |
| real Coal Tower copy: idempotence (40 draws) / 10 m generator -> piece 2 / 1 m move | 0.0 / 0.0 / - | 0.0 / 0.0 / 2.6 m |

The hard case's 0.5 m is rule A, not a fault: its piece 0 is held by one generator's two visits 1 m apart, which
cannot tell a turn, so the placement's vote holds it and misses each visit by 0.15 m. A pin far enough away tells the
turn, the vote ends, and the free end 110 s beyond the pair turns by about 0.2 deg: the player sees the far end of
that piece move about half a metre and the keyframes not at all.

Accuracy, scored ONCE on fresh seeds 4000-4049 (`cmp.py`, the runs of `tools/bench_route_solve.py`; whole-route
median m; round 2 = the m16/integration solver), bar: nothing worse than round 2 by more than 0.5 m:

| case | old r2 / r3 | kept r2 / r3 | free r2 / r3 | scale r2 / r3 |
|---|---|---|---|---|
| any 1 | 19.3 / 16.0 | 13.3 / 12.9 | 15.9 / 15.4 | 24.2 / 20.9 |
| any 2 | 5.1 / 5.4 | **5.0 / 5.8** | **5.6 / 6.3** | **8.4 / 9.7** |
| any 3 | 3.6 / 3.7 | 3.6 / 3.8 | 3.9 / 4.0 | 5.0 / 4.7 |
| any 5 | 2.2 / 2.2 | 2.4 / 2.4 | 2.3 / 2.3 | 2.4 / 2.5 |
| stops 1 | 23.7 / 22.6 | 16.6 / 15.2 | 21.1 / 21.1 | 27.6 / 25.2 |
| stops 2 | 13.6 / 13.4 | 12.8 / 11.6 | 13.3 / 13.4 | 17.7 / 17.7 |
| stops 3 | 7.4 / 7.3 | 7.4 / 7.6 | 7.9 / 8.1 | 11.7 / 11.8 |
| stops 5 | 3.3 / 3.5 | 3.4 / 3.4 | 3.4 / 3.6 | 4.3 / 4.1 |

The bar is MISSED in "any 2" in three worlds (+0.7 to +1.3 m). On the tuning seeds (1000-1049, world scale) the same
row is 7.9 / 9.1 m, and 8.2 m with a vote that never fades (TURN_KEYS_M at 1e6 m): most of the loss is rule A itself -
the simulator's placement turn is close to the truth, so its vote helped wherever two keyframes sit in one piece; the
turn-only link is not it (9.1 m either way). Rule A was asked for (exact keyframes must give the rigid answer); the
trade is the lead's call.

Latency (`latency_real.py`, the longest recorded trial, 30 keyframes, one drag step; same script and laptop for both):
drawn route (1500 points) cold p50 / p95 18.3 / 23.3 -> 33.4 / 43.4 ms, warm last piece 0.3 / 0.5 -> 0.3 / 0.6 ms; full
rate cold 25 / 30 -> 41 / 47 ms, warm first piece 11.7 / 14.1 -> 18.3 / 25.1 ms, warm middle 15.2 / 21.4 -> 25.0 / 29.9 ms.
The cost of the guards (a cost evaluation per step, backtracking, extra starts beside close keyframes); every drag stays
under 50 ms p95. (Round 2's own numbers above came from a different script.)

## Simulator benchmarks (2026-11-10, round 2; before = round-1 code 4f5c871 with the same simulator and bench)
Outline columns: runs (of 20) whose dot was ever within 5 m of the truth, median [p25-p75] time when
it first was; "settled" = from then on >= 80 % of samples within 5 m; FALSE-LOCKED = LOCKED samples
with error > 5 m (must be 0); runs within 5 m at the end; cost per 60 Hz tick mean / p99. One core
of the i5-13600K, sometimes with a second bench running.

**Landmark path** (tools/bench_localization.py, 50 seeds, Test Arena, authored candidates, 1.5 % yaw
error) - authored maps are unchanged by this round:
| After landmark fix | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Within 3 m, before and after | 10 % | 22 % | 72 % | 96 % |
Before and after identical: final error median 1.13 m (p90 1.69 m); first LOCKED median 51 s (29/50
runs); **False-LOCKED 0.00 %**; 1.16 -> 1.21 ms per tick.

**Outline only, roaming** (tools/bench_global.py, 20 seeds x 180 s, no landmark knowledge, speed
+-3 %; turn rate +-3 % uniform, or N(0, 15 %) told to the localizer = one trial of mouse-yaw learning):
| map | turn | first within 5 m before -> after | settled before -> after | FALSE-LOCKED before -> after | ms/tick before -> after |
|---|---|---|---|---|---|
| Test Arena, landmarks stripped | +-3 % | 11/20: 78 s -> 10/20: 80 s | 2/20 -> 3/20 | 0 % -> 0 % | 0.30 / 6.3 -> 0.11 / 1.8 |
| Azarov-like (symmetric) | +-3 % | 6/20: 156 s -> 6/20: 150 s | 0/20 -> 0/20 | 0 % -> 0 % | 0.39 / 7.7 -> 0.20 / 3.1 |
| Azarov-like + 2 structures | +-3 % | 13/20: 133 s -> 14/20: 153 s | 5/20 -> 4/20 | 0 % -> 0 % | 0.31 / 6.1 -> 0.15 / 2.2 |
| Test Arena, landmarks stripped | 15 % | 8/20: 94 s -> 9/20: 122 s | 1/20 -> 1/20 | **100 % (106/106) -> 0 %** | 0.21 / 3.5 -> 0.47 / 5.5 |
| Azarov-like (symmetric) | 15 % | 7/20: 133 s -> *incomplete* | 1/20 -> *incomplete* | 0 % -> *incomplete* | 0.34 / 7.1 -> - |
| Azarov-like + 2 structures | 15 % | 11/20: 116 s -> *incomplete* | 0/20 -> *incomplete* | **100 % (15/15)** -> *incomplete* | 0.35 / 6.6 -> - |
The two incomplete rows were stopped at hand-over. The same rows with the turn-scale-aware drift
model but before the turn-scale bank: 1/20 and 7/20 first within 5 m, **0 % false LOCKED**.

**Whole trials** (`--scenario trial --carry-at 120 --gate --duration 300`: 7 generators repaired,
35 % of repairs interrupted by a chase and 60 % of those resumed = loop closures, downed + carried +
hooked at 120 s, an exit gate at the end with sightings; the app knows the outline only). "after" =
commit ec5a12b (turn-scale bank); the later closure fixes (1-sigma association, same-visit dedupe,
no double spot evidence on returns) were not re-run here:
| map | turn | first within 5 m before -> after | settled before -> after | within 5 m at the end | FALSE-LOCKED before -> after | ms/tick after |
|---|---|---|---|---|---|---|
| Test Arena, landmarks stripped | +-3 % | 12/20: 155 s -> 16/20: 95 s | 0/20 -> 5/20 | 1/20 -> 8/20 | 0 % -> 0 % | 0.08 / 1.5 |
| Azarov-like (symmetric) | +-3 % | 6/20: 185 s -> 6/20: 224 s | 0/20 -> 0/20 | 1/20 -> 0/20 | 0 % -> 0 % | 0.13 / 2.5 |
| Azarov-like + 2 structures | +-3 % | 2/20: 182 s -> 9/20: 241 s | 1/20 -> 0/20 | 1/20 -> 0/20 | 0 % -> 0 % | 0.14 / 2.3 |
| Test Arena, landmarks stripped | 15 % | 10/20: 207 s -> 12/20: 128 s | 0/20 -> 1/20 | 2/20 -> 2/20 | **100 % (14/14) -> 0 %** | 0.21 / 3.0 |
| Azarov-like (symmetric) | 15 % | 3/20: 224 s -> 5/20: 161 s | 1/20 -> 0/20 | 1/20 -> 0/20 | 0 % -> 0 % | 0.34 / 5.0 |
| Azarov-like + 2 structures | 15 % | 4/20: 278 s -> 6/20: 245 s | 0/20 -> 0/20 | 0/20 -> 0/20 | **100 % (29/29) -> 0 %** | 0.33 / 4.5 |
On the symmetric Azarov-like outline at +-3 % the new code is not better (first fix later, no run
ends within 5 m vs. 1/20): the outline alone is information-starved there and the turn-scale and
carry models make the grid more conservative. Within noise at 20 seeds; not a regression in honesty.

**Learned spots shorten the search** (`--scenario trial --spots N --maps azarov_like`: N of the 14 true
generator spots known as LEARNED spots, 0.7 m error, sigma 2 m; +-3 %; no carry / gate):
| learned spots | first within 5 m before -> after | settled before -> after | LOCKED before -> after | FALSE-LOCKED before -> after |
|---|---|---|---|---|
| 0 (whole-trial table above, with carry + gate) | 6/20: 185 s -> 6/20: 224 s | 0 -> 0 | 0 -> 0 | 0 % -> 0 % |
| 3 | 13/20: 134 s -> 12/20: 138 s | 5/20 -> 3/20 | 1/20 -> 0/20 | 0 % -> 0 % |
| 6 | 14/20: 102 s -> 13/20: 149 s | 8/20 -> 9/20 | 1/20 -> 0/20 | 0 % -> 0 % |
| 10 | 20/20: 116 s -> 17/20: 88 s | 15/20 -> 12/20 | 7/20 (183 s) -> 4/20 (201 s) | 0 % -> 0 % |
"after" here is the final code. Without the return guard (commit ec5a12b) the same runs gave
**23-56 % false LOCKED**: returning to an UNLEARNED generator re-applied its spot evidence as an
independent observation and the outline grid became confidently wrong (traced on seed 3006: locked
25 m off at 151 s). Now a repair the turn-scale bank recognises as a return adds no spot evidence.
Learned spots are the strongest lever measured: 10 spots settle 12/20 trials within 5 m (outline only:
0/20); the new code is a little more conservative than round 1 (fewer LOCKED) and never wrong.

**Learning spots from play with zero / one / two manual placements** (tools/bench_learning.py,
rewritten for the new engine): **incomplete - not run at hand-over.** Diagnostic on the same setup
(10 learning trials, 2 placed, `learn_layout`): 4 spots seen in >= 2 trials, all within 2.1 m of a
true generator, 0 wrong (round 1: 4 / 0 at N = 10); the two placed trials' spots are confirmed by
automatically aligned trials (confirm tier), no trial is placed automatically at >= 0.75 (the
highest automatic confidences, 0.56 and 0.37, were both right). With 0 placements and 100-200 m
trials the batch alignment has no opinion (confidence ~0): zero-touch learning on the Test Arena
needs longer trials, structures, or a first placement.

## Real trials, replayed
Recorded input + the timeline's interactions and HUD statuses as the live app now publishes them;
deg/count 0.10172 +- 6.9 % (the current learned value).
No ground truth exists for these trials; what matters is what the pane would say.
| trial | before (round 1 code) | after |
|---|---|---|
| Azarov's Resting Place (480 s, 3 carries) | NO_FIX all trial | NO_FIX all trial; never LOCKED; 0.14 ms/tick |
| Ormond Lake Mine (640 s) | NO_FIX, SEARCHING from 193 s | NO_FIX, SEARCHING from 210 s; one loop closure (35.8 m loop, 4.4 m gap) -> k 0.98 +- 0.035; never LOCKED |
| Freddy Fazbear's Pizza (545 s) | NO_FIX all trial | NO_FIX all trial |
The lead's earlier "SEARCHING at ~2.5 min" on Azarov was with another turn rate; with the learned one
the outline alone does not single out a pose on any of the three maps in a whole trial (neither old
nor new code). Batch alignment of the finished trials (map_layout extract): Azarov conf 0.05,
k 0.97 +- 0.06; Ormond conf 0.13, k 1.10 +- 0.03 (the outline prefers a ~10 % faster turn rate than
the Ormond closure gave - unconfirmed); Freddy conf 0.0. All three now get a placement SUGGESTION
(low confidence) instead of none. Extraction cost 17 s (Azarov) / 30 s (both Ormond-session trials).
What each further trial buys there: with one placed route, its 5 repair stops become single-trial
spots; a second trial on the same map that repairs at two of them confirms them (>= 2 trials ->
used live) and is itself placed from the outline + spots when its stops agree.

## What the player's own actions can buy (ranked, round 3)
Measured cheaply where possible (simulator, the five recorded trials); costs are what the PLAYER pays.
1. **Place the route after a trial** (Routes page, ~10 s, exists). Learned generator spots are the
   strongest lever measured (round 2: 10 spots settle 12/20 simulated trials within 5 m, outline only
   0/20). Every placed trial makes the next one on that map better.
2. **Return to a generator worked on before** (free, exists - loop closure -> turn scale). Fired in the
   replays: Mother's Dwelling 4 closures (k 1.045 +- 0.013 at the end, vs. the prior 6.9 %), Ormond 1,
   Azarov / Freddy / Father Campbell's 0. Common in real play, nothing to ask.
3. **One slow full camera circle while repairing** (~4 s, once after a sensitivity / FOV change). The
   camera is free while M1 is held; "stationary" in the mouse_yaw learner means no movement key, so a
   repair window qualifies, and the 360-degree closure (FOV- and parallax-free) needs >= 0.6 x 360 deg
   of turn inside one such window. Real trials (`scratch: repair_turns.py`): of 29 repairs, two already
   contain >= 360 deg of still-standing turn (Ormond 364 deg, Mother's Dwelling 726 deg); the largest
   still-standing turns per trial are 289 / 730 / 456 / 543 / 726 deg. Whether the closure detector fires
   on those windows is NOT verified (the learner has only reported a closure-free Azarov session). Buys:
   a settled turn rate (closure sigma ~0.6 % vs. 6.9 % from flow), i.e. the dominant heading drift
   shrinks ~10x. A LIVE version (closure inside the current trial) needs the frames -> vision lane;
   offline it already benefits the next trial. Recommended as a one-line tip on the calibration page.
4. **Outer wall first** (opt-in, built this round): see the bench rows - a few seconds' detour the owner
   already takes "usually".
5. **Touch a corner** (not built): blocked twice in perpendicular directions within a few metres = an
   outline corner (<= 4-8 per map) - the strongest outline fix there is, for a few seconds' detour.
   Natural extension of the wall habit once that is confirmed on real play.
6. **Heading anchor in view** (moon / sun, nothing to do but look; depends on the vision lane's detector):
   see the anchor bench rows - it pins the turn scale during the trial.
7. **Being hooked / unhooking at a hook** (free): hooks are fixed objects - a learned "hook" spot kind
   would give 3-6 landmarks per trial; needs a map-model field (lead / map lane).
8. **Exit gate**: already "on the outer wall" (position). Its FACING is not usable: the camera is free
   while the switch is held, and the gate's side is not known on outline-only maps.
9. **Tap the map** (`UserFix`, exists): exact, but needs a hand off the keyboard mid-trial - last resort.

## Heading audit (2026-11-10, lane `m5/heading-audit`): where counted heading and camera part ways

Question: the place lane measured the dead-reckoned heading (gated mouse X counts x 0.10172) losing
+139 / +165 deg on Azarov and 4-20 deg elsewhere between two visits of one place. Where and why?
Tool: `tools/heading_audit.py <session>`; code: `perception/view_shift.py` (picture side),
`localization/heading_drift.py` (solver, jumps, offline correction). Times: seconds since the session's
first event.

**Method (and what did NOT work).** A frame-pair yaw from the picture is not one number: the camera
orbits the character, so far scenery shifts by ~the turn, the object at the pivot (the generator being
repaired) by ~0.2 of it, near walls by parallax. On Azarov, lag-1 frame pairs while standing gave
picture/counted ratios with an IQR of 0.30-0.97 (single "consensus" shift) and still 0.50-0.87 with
the farthest-moving cluster; flick brackets (last still frame before / first after a turn) were as noisy.
Chaining such pairs cannot locate a 10-deg loss. What works is GAIN-FREE: two keyframes whose views
overlap with a small shift say `loss = counted turn - shift` directly - a pair whose counted turn is
140 deg but whose views coincide measures a 140-deg loss without any gain. Keyframes ~4/s (camera
nearly still), every pair within 60 s / 20 m of path / no carry in between, solved robustly for
d(t) = counted - picture heading. Two traps found on the way and fixed:
- **Screen-space HUD.** Status-effect icons + labels (ELUSIVE / HASTE / ENDURANCE after an unhook,
  right edge, outside `place.PLACE_MASK_OUT`) match at zero shift whatever the heading and faked
  +106 / +129-deg "losses" on Azarov 946-950 s (seen on the stills). `view_shift.StaticMask` learns
  such points per trial (keypoints that keep their screen position across a >= 15-deg counted turn)
  and drops them: 18-58 cells per trial. **The place lane's signatures have the same blind spot**
  (only the score pop-up corner is masked on the right).
- **Pivot / small clusters.** Inside a single generator stop (true loss ~0) clusters of < 40 points
  claimed |loss| > 10 deg in 2.5 % of pairs (all gain artefacts: counted 7, shift 3); at >= 40 points
  spanning >= 25 deg: 0 % (Chapel 119-198 s, 3453 pairs; 412-457 s, 12006 pairs). Clusters below the
  horizon near the screen centre (the pivot object) are never used.
- Latency: the recorded picture is ~25 ms behind the input timestamps (best correlation of lag-1
  pairs, Azarov, 0.844 at +25 ms vs 0.822 at 0).

**Cross-check with the place lane (same labelled returns, independent matcher, >= 20-point clusters):**

| return (stops, s) | place lane | this audit, view pairs | drift curve d(B) - d(A) |
|---|---|---|---|
| Chapel 7 -> 8 (394 -> 412) | +9.6 | +10.7 (226 pairs, 100 % agree) | +3.9 |
| Chapel 7 -> 9 (394 -> 450) | +9.7 | +11.0 (174, 100 %) | +9.2 |
| Ormond 7 -> 8 (3028 -> 3132) | +20.4 | +18.2 (287, 80 %) | +16.4 |
| Mother's 13 -> 16 (650 -> 715) | +3.8 | +3.9 (473, 84 %) | -3.5 |
| Toba 5 -> 7 (885 -> 926) | -20.4 | -19.5 (463, 96 %) | -16.9 |
| Azarov 2 -> 7 (786 -> 976), 1 -> 10/11 | +139 / +165 | no cluster >= 20 points | not observed (carry) |

Sign and size agree on all five measurable returns (within 1-2 deg for the view pairs). The curve is
coarser: 3-7 deg off on four of seven returns - that is the precision of d(t) itself. Azarov was checked
BY LOOKING: the visit-A frame whose counted heading is visit B's minus 139 deg (813.3 s vs 977.8 s) shows
the same generator / tyre stack / trees from the same side; no visit-A frame exists near "minus 3".

**Verdicts** (six trials; times since the session's first event; the intro fly-by before the first own
status is cut - it is the game's camera, and "losses" of 30-40 deg there rested on 1-2 pairs):
- **H2 confirmed for CARRIES - the large losses.** While carried the counts are zero (Azarov 903.9-914.6:
  0-2 mouse events per 0.2 s) and the picture turns: lag-3 pairs 909.6-911.9 shift +3...+4.5 deg per
  0.2 s on 61-151 points, the killer turning the survivor's camera. Azarov 2 -> 7 and 1 -> 10/11, the only
  returns that straddle a carry, are the only ~150-deg losses; every carry-free return loses 3-20 deg.
  No pair can span a carry (the player is elsewhere afterwards), so the size per carry is NOT measured;
  `heading_drift.lost_heading_intervals` marks carried + 2 s as heading-lost.
- **H1 (camera locked while we count): killed for the states seen - CONTRADICTED for hooks (round 7).** Lane
  m12/camera (docs/research/2026-12-15/1_camera_and_falls.md A1, 24 sessions, 685 hooked pairs) measured the
  hooked picture/count ratio at **0.10** median (IQR 0.00-0.71, bimodal; healthy 0.84), with 100-400 deg counted
  during single hooks and 1-100 deg of picture turn - the hooked camera is clamped, and since round 7 the counts
  made while hooked are dropped (`localization/camera_owner.py`). The 50 / 62 pairs here were too few and probably
  the struggle-free stretches where the camera follows within its small range. Original text: lag-1
  counted/picture ratio while hooked 0.944 (Azarov, 50 pairs) / 0.893 (Chapel, 62), at generators 0.885 / 1.001, healing 0.956 /
  0.738 - the camera follows the mouse. While carried the player hardly moves the mouse, so H1 for carries
  is untestable and irrelevant (the counts are ~0).
- **H3 (speed-dependent gain): not supported.** Observed drift change per category (all six trials):
  links with a peak counted rate >= 300 deg/s are 8-58 s per trial and their net change is -41...+31
  (sign varies by trial), the same order as slow links. At generator stops large turns produce ALTERNATING
  excursions of 10-25 deg (Ormond 2756-2776, 2858-2876, 3028-3104; Toba 479-538), and 6 of 11 Ormond
  ones with |counted| > 30 deg have the OPPOSITE sign to the turn (a clamp would give the same sign).
  These excursions are the method's noise floor in close-up generator scenes, or a real effect that
  cancels - not separable on this data.
- **H4 (gating at focus / menu changes): killed.** No InputFocusChanged inside any of the six trials;
  0 counts dropped by the gate.
- **H5 (recording): counts are not lost but arrive LATE when threads are starved.** Toba 420-1140 s
  (the lead measured 3-6 fps capture there - the background digest held the GIL): 33-77 % of the counts
  per minute come in events of > 200 counts after silences of p99 560-860 ms (Azarov, 30 fps: 0-1 %,
  p99 120-400 ms; Toba's own last two minutes at 30 fps: 0-1 %). The counted heading lags the camera by up
  to ~0.9 s during a stall; such stretches are a different regime for both sensors. **Toba numbers below
  (and Chapel 7-126 s, 11 fps) come from starved stretches.** Azarov, Ormond, Freddy and Mother's were
  recorded at a clean 30 fps.
- **Turn-rate scale: not the cause.** d = a x counted heading fits with a = +0.025, -0.033, -0.053,
  +0.001, -0.003, +0.045 (Azarov, Ormond, Freddy, Chapel, Mother's, Toba): no common sign; rms 5.9-20 deg
  either way.

**Per trial (drift curve after the intro; "observed" = links spanned by at least one pair):**

| trial | observed (standing / moving) | d range | net d standing / moving | well-covered jumps |
|---|---|---|---|---|
| Azarov 222643 | 48 % (80 / 19) | -51..+13 | +6 / -15 | 4, all 7-8 deg |
| Ormond 225642 | 62 % (93 / 19) | -8..+91 | +42 / +27 | 27, alternating at gen stops |
| Freddy 225642 | 59 % (86 / 15) | -12..+40 | +20 / -2 | 4 (largest -15 at 3913) |
| Chapel 155752 | 53 % (80 / 21) | -14..+37 | +19 / +2 | 8 (401-410: -7, -18, +21) |
| Mother's 165507 | 50 % (86 / 15) | -51..+22 | -17 / -22 | 12, 6-12 deg |
| Toba 183932 (starved) | 42 % (87 / 4) | -30..+52 | -21 / -3 | 28, alternating at gen stops |

Where the carry-free losses accrue: Chapel 7 -> 9 mostly at 401-426 s (the player crouch-strafes along
a wall into a building, then repairs; looked at 407.5-410.5 s frame by frame: no visible camera snap -
not explained); Ormond 7 -> 8 within one generator stop 3028-3110 s with many flicks (excursions of
+-10-27); Toba 5 -> 7 as a creep of 1-3 deg/s around interaction changes 888-894, 909-912, 924-931 s
(starved). Interaction starts / ends in general: |change| median 2 deg (15 events) against 0.6 / p90
6 deg in random windows - no camera snap at interactions.

**How much of the route error it explains.** The pieces of each route BETWEEN carries already have
these sizes (min bounding box over rotations, m): Toba 172 x 36 (map 110 x 93) before its first carry,
Ormond 89 x 109 (96 x 96, no carry until 3211 s), Mother's 93 x 118 (112 x 96), Azarov 89 x 52, Chapel
60 x 83 / 46 x 78, Freddy 57 x 75. Carries explain the 150-deg loop-closure errors (Azarov) but NOT
Toba's oversized route: its first carry-free piece alone is longer than the map (1672 m dead-reckoned in
881 s = 1.9 m/s vs 1.4-1.6 on the other trials; the picture never stood still while the route moved).
Applying the picture-observed drift (without carries) does not make routes fit better (Chapel 76 x 160
-> 138 x 101, Azarov 73 x 71 -> 54 x 90): its 5-7-deg precision and 50 % coverage are not a correction.

**Correction built (offline, pure, not wired):** `heading_drift.solve_drift(..., free_intervals=
lost_heading_intervals(statuses))` frees the heading across carries so that a return measured from the
picture places the loss inside the carry (tested), and `correct_samples` re-integrates a stored track
with d(t) removed. No before/after on the real routes: the dominating cause (carries) needs a return
across the carry, and no automatic matcher accepted one on these trials (Azarov 2 -> 7: no cluster of
>= 20 points under the strict thresholds; the place lane's 2 of 2 were below its own acceptance line).

**Proposed live contract (lead decides; nothing changed in core/app/match_model):**
1. No new event for the carry: `PlayerStatusObserved(CARRIED)` exists. Consumer: Localizer - from the
   carry start to 2 s after the next status, treat the heading as LOST: widen the per-particle heading
   offset to uniform +-180 (or a heading bank) and keep the route pieces apart in `trial_tracks`
   (`Route.carries` already splits position). False-LOCKED risk: lower, not higher - it removes a false
   certainty; risk is losing a correct lock after a hook (bench row: carry with a known 120-deg turn,
   LOCKED before / after).
2. Later, `HeadingLossObserved(t_a_ns, t_b_ns, loss_deg, sigma_deg, source)` from perception (view-shift
   pairs, place returns) -> Localizer applies it as a heading constraint between two poses. Risk: a wrong
   match (HUD, pivot asset, repeated generator) rotates every particle consistently -> confident wrong
   pose; needs the same bench rows plus a "wrong match" row before it is armed.

Cost: ORB on ~4 keyframes/s + matching against the last 60 s: 214-430 s per trial offline (one thread).
Not checked: other HUD scales / FOV settings, killer trials, whether a hook drop or a mori also turns the
camera (no return straddles a hook without a carry), the exact size of any single carry's loss.


## Turn rate truth (2026-11-11, lane `m9/turn-rate-truth`, mouse_yaw v4)

Trigger: one Treatment Theatre digest moved the live turn rate 0.10433 -> 0.11330 deg/count (+8.6 %)
with a claimed rel. sigma of 2.9 %. Times below: seconds since the session's first event.

**Every closure candidate of the nine clean trials** (scratch audit: v4 analysis with only starved
stretches excluded, each window marked with its overlap of the new foreign-camera intervals):

| trial | window | turned (counts) | status | own camera? | result |
|---|---|---|---|---|---|
| Ormond 225642#0 | 2749.7-2777.7 (p 2760.6, q 2770.8) | 3577 | healthy, gen repair | yes | **0.10776**, 2 pairs |
| Ormond 225642#0 | 3207.3-3368.2 (p 3216.6, q 3249.7) | 7073 | downed 3207.9, carried 3211.3, HOOKED 3216.9 | **no** | 0.09562, 2 pairs - half of the stored 0.10172 |
| Mother's 165507#0 | 650.0-688.8 (p 662.1, q 673.2) | 7135 | healthy, gen repair | yes | **0.10432**, 3 pairs (the 720-deg return 650.2 -> 667.5 gives 0.1032) |
| Mother's 165507#0 | 366.2-405.0 / 1182.9-1261.0 | 4990 / 2931 | carried / hooked | no | rejected (best NCC 0.866 / static) |
| Mother's 165507#0 | 208.6-284.3, 415.0-439.4, 586.2-598.8 | 2518-3287 | healthy / injured | yes | rejected (NCC <= 0.72) |
| Treatment Theatre 174648#0 | 598.0-635.2 (p 602.1, q 610.4) | 3861 | healthy, gen repair | yes | **0.11614**, ONE pair (NCC 0.918) |
| Treatment Theatre 174648#0 | 309.9-386.1 | 3146 | healthy | yes | rejected (NCC 0.58) |
| Azarov, Ormond#1, Chapel, Gas Heaven | one window each | 2802-5337 | downed / carried | no | rejected |
| Thompson 004523 | 196.4-230.2 | 6283 | healthy | yes | rejected (NCC 0.68) |
| Midwich 172957, Disturbed Ward 180136 | - | - | - | - | no stationary full turn |

- Checked BY LOOKING (stills of p / q): the three accepted own-camera closures are real view returns,
  all at a generator, all made of fast flicks (~4000 counts/s). The Treatment Theatre one is NOT in the
  downed / carried phase (that starts at 703 s) - the lead's split run said the same.
- The residual turn is 0.2-0.3 deg on all of them: the focal length (hfov measured 80.9 deg indoors vs
  setting 95) changes the closure by < 0.01 %. It does change the flow slope (~1/f).
- **Left vs right, fast vs slow (gain-free, scratch `returns_audit`):** view returns with no full turn in
  between (36 of 38 returns: Mother's 16, Treatment Theatre 6, Ormond 7, Thompson 9; Azarov none): the
  views coincide when the net counts are ~0 (median |net| 30 counts of ~1690 turned): left and right
  gains agree within ~2 % (pooled ratio 1.00). Fast vs slow is weakly identified (0.79-0.95 per trial,
  few slow counts): not settled. Within a trial the rate is consistent (Mother's 360 and 720 agree to 1 %).
- **So the three trials disagree by 11 % with each one self-consistent.** Cause not identified (not the
  carry, not direction, not the focal length, not the game settings - identical in every meta.json;
  candidates: the game's frame rate on that map, or counts lost by the recorder under load). The honest
  model is a per-trial rate scattering by tau ~ 5 % around a mean: that is what v4 learns.

**What changed (v4):**
1. Own camera only (`foreign_camera_intervals`): no frame pair, flow sample or closure window inside
   a status other than healthy / injured (an `unknown` read keeps the last status), within
   `STATUS_MARGIN_S` = 5 s of a change into or out of one (pickup / drop / hook animations ~2-3 s + HUD
   read lag), or in the first `INTRO_GUARD_S` = 10 s (intro fly-by). A false 0.2-s `carried` costs 10 s.
2. Starved stretches out (`starved_intervals`: the session's own `ServiceHealth capture.wgc` fps < 20
   marks the time to the next report); a trial starved > 50 % is not analysed; a route-vs-map turn scale
   from a trial starved > 10 % is not used (`ROUTE_MAX_STARVED_FRAC`). Chapel 155752 is 18 % starved.
3. Closures stored with times and status context (`closures`: a_s/b_s window, p_s/q_s median pair,
   counts turned, pairs, spread, residual, NCC, the last status before and every read within 30 s),
   accepted or not. Residual converted with the closure itself (no flow gain in it).
4. Aggregate (`combine_trials`): ABSOLUTE measurements only (closures, clean route fits); flow is
   relative (its parallax factor comes from the closures - counting it again was double counting) and
   decides only when no absolute measurement exists. Hierarchical model in log(deg/count): Student-t
   (nu = 4) per trial with scale hypot(sigma_i floored at 3 %, tau), tau ~ HalfNormal(5 %), posterior
   mean on a fixed grid: continuous in every input. `rel_sigma` is PREDICTIVE (mean sd + tau): it
   steers the next trial. "Settled" needs two absolute measurements.

| constant | value | why |
|---|---|---|
| `STATUS_MARGIN_S` | 5 s | pickup / drop / hook animation + HUD read lag; flicker costs 2 x margin only |
| `INTRO_GUARD_S` | 10 s | intro fly-by "loses" 30-40 deg in 8-9 s (heading audit) |
| `STARVED_FPS` / skip / route | 20 fps / 50 % / 10 % | lead's capture-rate survey: clean 30, starved 3-9 |
| `TAU_PRIOR_REL` | 5 % | between-trial spread of the owner's own closures (log sd ~0.055) |
| `T_NU` | 4 | a far-off trial's pull redescends |
| `MIN_ABSOLUTE_FOR_SETTLED` | 2 distinct session#trial | no single trial decides (a closure and a route fit of ONE trial are one) |
| `UNKNOWN_OWNER_MIN_REL_SIGMA` | 10 % | a trial with no status read at all (HUD not readable) cannot exclude carries: still measured (`camera_owner_known: false`), its closures get >= 10 % (an unnoticed hook biased one by -11 %, a 40-deg killer turn +12.5 %) and never count toward "settled"; v3 evidence (no field) is treated the same |
| `MAX_REL_SIGMA_USABLE` cap | 25 % | absolute measurements that disagree widely are handed out at 25 % (`sigma_capped`, raw value in `rel_sigma_raw`, never settled): without a value the app falls back to the 0.04 placeholder, ~2.6x off |

Review 7 (2026-11-11): `combine_trials` accumulates one measurement at a time into a (T, M) grid
(~1.6 MB; the (T, M, N) version needed 967 MB at 200 trials), identical numbers. A `capture.wgc`
report without an fps number (black frames, callback error, re-attach) counts as starved until the
next report.

Bench (`tools/bench_turn_rate.py`) on the owner's evidence:

| evidence | combination | deg/count | rel sigma | largest leave-one-out | largest add-one |
|---|---|---|---|---|---|
| v3 (3 closures + 10 flow + Toba route) | v3 weighted median | 0.11330 | 2.9% | 7.9% | 10.2% |
| v3 (same) | v4 posterior mean | 0.11043 | 7.5% | 1.9% | 2.2% |
| v4 (3 own-camera closures) | v4 posterior mean | 0.10892 | 7.4% (predictive; mean alone 3.7%) | 2.7% | 3.8% |

A full turn with the killer turning the camera 40 deg mid-turn (drawn views): v3 accepts the closure,
+12.5 % deg/count; v4 accepts none. The live consequence of rel_sigma 7.4 %: still "settled" (< 8 %,
two+ closures), the turn-scale bank runs (sigma > 2.5 %) over +-2 sigma = +-15 %, which spans all three
closures (0.1043 .. 0.1161).
**Needed to decide the cause of the scatter** (one deliberate recording, see the m9 report): slow and
fast full turns in both directions on two maps and at two frame-rate caps.

## Truth ledger (2026-12-16 night, M17 lane `truth`, `localization/truth_ledger.py`, `tools/truth_ledger.py`)
The owner's own keyframes (`source: player`) on two densely pinned trials, hidden one group at a time and found again by
the route solver. Full numbers, controls and the caveat: docs/research/2026-12-16/truth.md. Headline (MEASURED, the
solver as shipped): leave-one-out median 5.3 m (Ormond, p90 11.6) and 4.8 m (Dead Sands, p90 20.5); two points per piece
6.6 / 14.5 m where the simulator promised 5-6 m. Controls: a random time of the piece 17 / 46 m, the other trial's route
29-34 m. The points were placed on a page that showed the program's route: agreement is partly the suggestion's.
No solver constant was changed: no correction (length scale, turn scale, heading walk, length sigma) helped both trials.

| constant | value | why |
|---|---|---|
| `DUP_S` | 1.5 s | the page left several of the owner's points < 1 s apart; hiding one while its twin stays scores nothing |
| `CHORD_MIN_M` | 8 m | a chord between two groups shorter than this says nothing about turn (2 m pins: +-14 deg) |
| `LONG_CHORD_M` | 20 m | the length ratio only from chords this long: a ratio of noisy short lengths is biased upwards |
| `SIM_PROMISE_M` | 16 / 5.5 / 4 / 2.4 m | what the solver bench promised with 1 / 2 / 3 / 5 keyframes per piece (READ, outlook.md) |

## The picture's turn as a second heading record (2026-12-17, lane `m20/odometry`): NO-GO, nothing built
`camera_motion` (the band yaw of every stored frame pair) against the counted turn on 76 clean trials; full numbers in
docs/research/2026-12-17/odometry.md. MEASURED: clean at rest (p95 0.12-0.15 deg per pair), but its gain is set by how near
the scenery is (0.38-0.94 per trial; r 0.20 with the `mouse_yaw` closures; two trials of one map with the same closure 17 %
apart), it reads 1.3 deg/s of false turn while running without the mouse and misses three of four flicks. No speed-dependent
turn gain (whole turn episodes, fast / slow 1.02-1.04), no left / right asymmetry. Across 11 pinned carries it predicts the
heading jump at chance level (r 0.20, shuffled control p 0.25); inside a piece r 0.07. A fused heading (picture inside carries,
at rest, or a per-pair filter) raised the leave-one-out hidden-point error on held-out trials by 9 % / 31 % (stop rule: -20 %).
Do not feed the band yaw to the localizer or the solver as a heading; a gain-free comparison (two views of one place) is the
only picture heading that has worked here (heading audit above). No new constant.

## Known limitations / roadmap
- Outline alone is weak on real maps (no structures yet): NO_FIX / SEARCHING, never LOCKED. Main
  building / shack footprints as solids are used immediately (occupancy) when the map lane adds them.
- Stuck-against-a-wall evidence: evaluated, not implemented. On outline-only maps the thing that
  stops the player is almost never in the map (trees, rocks, tile walls), so the likelihood ratio is
  bounded near 1/p_unmapped ~ 1.25; worth it once structures are mapped.
  **The owner's variant (2026-11-10) changes that:** he usually walks to the nearest OUTER wall first and
  follows the perimeter to his first generator, and offered to do so by default (not always). If the app
  may assume that habit (an opt-in switch, e.g. "I start at the outer wall"), the first blocked-forward
  moment before the first generator IS the outer wall with high probability: position on the boundary
  band, facing its normal (4 rotations on these axis-aligned outlines), and a stretch walked parallel to
  it is wall-following (corner-to-corner lengths identify the wall). Reuse `OutlineFields.gate_here_grid`
  as the field; keep it a mixture (p ~ 0.7) so a tree cannot make it confidently wrong; it needs its own
  false-LOCKED row (habit followed / not followed) before it may feed anything but the estimate.
  **Built in round 3** (opt-in, see "Round 3"); the wall-following part (psi modulo 90 deg) is not.
- The estimate shown from the first generator (see the status table) is only as good as the outline
  posterior: in the owner's trial on Father Campbell's Chapel the heaviest placement held 1-2 % of the
  mass for most of the trial. What makes it good: learned generator spots (place routes), main building
  and shack footprints, the wall habit above.
- Hooks are fixed objects the player is put on / unhooks at (3 + 2 times in the Azarov trial): a
  learned "hook" spot kind would add landmarks every trial - needs a map-model field (lead).
- Mouse gain vs. turn speed (smoothing or cap) is unresolved; a >= 360 deg look-around while
  standing gives a closure and settles it.
- A turn-scale bank rebuild (estimate leaves the bank's span) replays the trial on the dispatcher
  thread (up to ~2 s for a long trial) - rare, but a worker thread would be better.
- Online fixed-lag smoothing of pre-lock interactions: offline it is done (batch smoother); online
  the UI maps route-frame objects through the pose's psi/rel_xy.
- Floors, vault/pallet lunges, killer mode, KLD-adaptive particle count: unchanged from round 1.
- **The estimate still jumps** (owner's Toba Landing trial `2026-11-10_183932`, build 23be04d: > 15 m
  between consecutive poses 29 times in 14 min at ~2 % mass; the replays above show 7-14 per trial).
  The sticky estimate switches at 1.5x mass; at 2 % mass, two placements are both near-meaningless and
  each switch is a jump. Not addressed this round (needs: no switch unless the new placement holds a
  minimum absolute mass, or show the halo only).
- **Finds and the route are drawn through the k = 1 breadcrumb** (the UI maps `rel_xy` rigidly through the
  current pose's psi). When the best bank slice's turn scale is not 1 the older part of the route lands
  elsewhere than the estimator believes (Toba Landing: three of five generators outside the map through
  the final pose). This branch does NOT yet expose a k-consistent track of past route points; the data is
  there (`KBankFeeder.best` is a `GridFeeder` with its own `k` and the full `steps` list, so the route at
  that k is one cumsum away) - a `Localizer.route_points(...)` read-out for the UI is the fix (contract:
  lead).
- Gross turn-rate errors (x0.1, x0.5, x2, sign flip) are NOT recovered by the refit in the simulator; only
  the honesty (NO_FIX, no LOCKED) is guaranteed by the benches.

## Simulator benchmarks, round 1 (2026-11-09, kept for reference)
**Landmark path** (tools/bench_localization.py, 50 seeds, Test Arena, authored candidates, 1.5 % yaw
error) - identical before/after the M5 changes (2026-11-09):
| After landmark fix | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Within 3 m | 10 % | 22 % | 72 % | 96 % |
Final error median 1.13 m (p90 1.69 m); first LOCKED median 51 s (29/50 runs); **False-LOCKED 0.00 %**;
1.46-1.55 ms per 60 Hz tick (the latter with a second benchmark running).

**Outline only** (tools/bench_global.py, 20 seeds x 180 s of roaming, no landmark knowledge,
+-3 % yaw and speed error per seed):
| map | first within 5 m (median t / walked) | settled within 5 m | LOCKED | FALSE-LOCKED | within 5 m at the end | ms/tick mean / p99 |
|---|---|---|---|---|---|---|
| Test Arena, landmarks stripped | 11/20: 78 s / 288 m | 2/20: 140 s | 0/20 | 0.00 % | 2/20 | 0.62 / 18.3 |
| Azarov-like outline (symmetric) | 6/20: 156 s / 569 m | 0/20 | 0/20 | 0.00 % | 0/20 | 0.51 / 9.4 |
| Azarov-like + 2 structures | 13/20: 133 s / 484 m | 5/20: 140 s | 0/20 | 0.00 % | 5/20 | 0.44 / 9.2 |
The outline alone is weak evidence while roaming a large interior: the true pose stays among the
plausible ones (tested) but rarely singles out within 3 minutes. Honest output: NO_FIX / SEARCHING
with ghosts, never LOCKED. Before the grid-pose read-out the same path cost 3.8-4.5 ms/tick mean
(p99 ~50-60 ms: particle clustering of a spread-out cloud at every publish).

**Learning spots from play** (tools/bench_learning.py, Test Arena with generators unknown; first 2
learning trials placed on the map by the player, the rest automatic; 1 % yaw/speed error; 10
held-out trials per row):
| learning trials N | spots (>= 2 trials) correct / wrong of 13 | spot error | settled within 5 m | LOCKED | FALSE-LOCKED |
|---|---|---|---|---|---|
| 0 | 0 / 0 | - | 0/10 | 0/10 | 0.00 % |
| 3 | 1 / 0 | 1.6 m | 0/10 | 0/10 | 0.00 % |
| 6 | 1 / 0 | 1.6 m | 0/10 | 0/10 | 0.00 % |
| 10 | 4 / 0 | 2.3 m | 0/10 | 0/10 | 0.00 % |
| 16 | 6 / 1 | 2.0 m | 1/10 | 0/10 | 0.00 % |
| 24 | 5 / 1 | 1.6 m | 1/10 | 0/10 | 0.00 % |
`ALIGN_MIN_CONF = 0.75` (was 0.45: 4-5 wrong spots at N = 16-24). With the classic landmark path,
3 learned spots gave 100 % false LOCKED before the unknown-spot mixture - now 0 %. Locating with a
partial spot set stays conservative (no LOCKED in 3 min): the remaining gap is alignment of trials
without a label, not the estimator.

