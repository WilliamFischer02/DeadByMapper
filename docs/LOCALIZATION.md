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
| SEARCHING | multimodal | dot + halo + ghost rings |
| CONVERGING | best cluster >= 40 % mass, sigma <= 6 m | dot + halo, trail |
| LOCKED | >= 75 % mass and sigma <= 3 m | crisp dot + heading cone + trail |
| LOST | was locked, sigma > 12 m | halo grows, next landmark re-locks |

On maps located through the outline (no or only learned candidates) LOCKED additionally needs the
outline grid to put >= 75 % of its mass within 5 m of the dot - the filter alone may not claim it.

## Simulator benchmarks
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
then a 3-tap blur per axis for the drift of that stretch), so tolerance stays bounded while evidence
accumulates. Before one place holds 75 % of the mass the pose comes FROM THE GRID: heaviest mode as
the dot, the others as ghost rings (SEARCHING), or the relative breadcrumb (NO_FIX) while nothing
stands out. At 75 % the particle filter is created from grid samples and the normal statuses apply;
the grid keeps refreshing 10 % of the particles every 8 m. A symmetric outline keeps two modes ~50/50,
so it never confirms and never locks.

| constant | value | why |
|---|---|---|
| `POS_STEP_M` / `PSI_STEP_DEG` | 2.5 m / 4 deg | ~120-160k hypotheses on a 96 x 144 m map; 4 deg = 2.8 m at the 40 m re-anchor distance |
| `GRID_STEP_M` | 2 m | one ~2-4 ms update per 2 m of route |
| `BASE_TOL_M` + half a cell | 1 + 1.25 m | outlines and footprints are approximate |
| `DRIFT_FRAC` | 0.04 / m since the anchor | 3 % yaw/speed error + slack (real trial: 2.4 %) |
| `OUTSIDE_COST_PER_M`, cap | 1.2 nats/m, 4 nats per point | one vault / mis-drawn edge can never veto the truth |
| `REANCHOR_M` | 40 m | bounds tolerance at ~3.9 m |
| `LOGP_FLOOR` | 40 nats | a wrongly penalised truth can recover |
| `SUPPORT_K` | 6000 | read-outs use the heaviest 6000 hypotheses (argpartition, ~3 ms per 0.5 s); a flat posterior reads LOW, which is conservative |
| `GRID_CONFIRM_MASS` / radius | 0.75 / 5 m | hand-over to the particle filter |
| `GRID_INJECT_FRAC` / every | 0.1 / 8 m | outline evidence keeps steering the filter after the hand-over |
| `EXPECTED_GEN_SPOTS` | 14 (**assumption**) | coverage of a LEARNED spot set -> `p_unknown = 1 - learned/14` (clip 0.1..0.9) |

Learned spots are incomplete by nature, so maps whose candidates come from `merge_learned` (ids
`learned_*`) also take this path: a repair is a mixture update `(1 - p_unknown) * mean_k N_k +
p_unknown / walkable area` (same likelihood in the particle filter after the hand-over). Before this,
3 learned spots on the Test Arena produced **100 % false LOCKED** through the classic landmark path
(a repair at an unlearned generator collapsed onto a learned one). Fully authored maps keep the
classic landmark path unchanged.

## Learning the map from play (learners trial_tracks + map_layout)
- `trial_tracks` stores each trial's INPUT (20 Hz yaw counts + key bitmask, base64) so routes are
  re-integrated whenever the mouse calibration improves, plus stops (>= 2 s without movement keys)
  labelled from `trial_timeline` interactions when present, else input-only ("interact?").
- `map_layout` re-integrates every trial, aligns it to the map (outline + structures; from the 2nd
  pass also the spots learned so far; a manual `alignment` label wins), clusters interaction stops
  of confidently aligned trials into spots with visit/trial counts and a sigma.
  `learned_map(store, map)` merges spots seen in >= 2 trials into a `MapData`.
- Honest limits found in simulation: a single 100-250 m trial does not align to an outline on its
  own (posterior stays flat - correctly reported as low confidence); co-registering trials by their
  stop constellations (RANSAC, implemented, OFF by default) chained chance 3-stop matches into a
  confidently WRONG group on the Test Arena, so it needs loop-consistency checks first. What works:
  one or two routes placed on the map by the player after a trial (outside the match), then normal
  trials align against outline + learned spots; spots need >= 2 trials, which filters most wrong
  single-trial alignments.

## Known limitations / roadmap
- Mouse gain vs. turn speed (smoothing or cap) is unresolved; one look-around of >= 360 deg while
  standing (e.g. while repairing) gives a closure and settles it.
- Trial-to-trial co-registration needs loop-consistency (A->B->C->A) before it may run unattended.
- Fixed-lag smoother: associate interactions that happened before lock (retro-mark generators).
- Floors (multi-level maps): stairs/drop detection + per-floor occupancy.
- Visual landmarks (M8): detected gens/gates/pallets as bearing measurements (ObjectSighted).
- Vault/pallet lunges, on-hit sprint (6.6 m/s for 1.8 s) as perceived events -> speed bursts.
- Killer mode (first-person, 4.4/4.6 m/s) - same machinery, different motion model.
- KLD-adaptive particle count; bench on real map data once M5 authors maps.
