# Localization round 4 - design (research only, nothing in the repo changed)

Scope: the owner's request - "a positional detection program that triages many inputs, a turn rate that
calibrates itself live, outliers removed so the minimap is smooth and accurate as early as possible" -
turned into a design for THIS code (`localization/`, `sim/`, the pose contract). Read: docs/LOCALIZATION.md
(all), docs/MAP_DETECTION.md (place recognition, sky compass, optical flow), HANDOFF 2026-11-11 evening,
CLAUDE.md section 8, and the code listed in the brief. This PC has no recordings and no knowledge folder:
every proposal below is benchable in the simulator first, and names the recording that would confirm it.

One new measurement was made for this design (scratch scripts next to this file, not in the repo:
`display_probe.py`, `coverage_probe.py`; they import `tools/bench_global.py` unchanged, main = `cfcb58c`).

---------------------------------------------------------------------------------------------------------

## 0. What the simulator says about the pane TODAY (new measurement)

Whole trials, outline only (`--scenario trial --carry-at 120 --gate --duration 300`, 12 seeds, seeds
3000-3011). "jumps" = > 15 m between consecutive map poses < 1 s apart (the real-replay definition);
"shown within 10 m" = share of published map poses whose dot is within 10 m of the truth.

| map | turn rate | jumps / trial (max) | dot shown | shown dot within 10 m | median error of the shown dot |
|---|---|---|---|---|---|
| Test Arena (outline) | +-3 % | 6.1 (10) | 97 % | 17 % | 30 m |
| Test Arena (outline) | N(0, 7 %) told 7 % (= the owner's state) | 5.8 (12) | 97 % | 14 % | 37 m |
| Azarov-like + 2 structures | +-3 % | 8.1 (14) | 95 % | 6 % | 58 m |
| Azarov-like + 2 structures | N(0, 7 %) told 7 % | 9.8 (22) | 95 % | 7 % | 42 m |

Error of the shown dot by its published confidence (= mass of the shown placement), all poses pooled
(median error / share within 5 m):

| confidence | Test Arena +-3 % | Test Arena 7 % | Azarov-like + str. +-3 % | Azarov-like + str. 7 % |
|---|---|---|---|---|
| < 0.02 | 39 m / 0 % | 42 m / 2 % | 55 m / 2 % | 42 m / 1 % |
| 0.02 - 0.05 | 36 m / 3 % | 34 m / 5 % | 56 m / 1 % | 46 m / 1 % |
| 0.05 - 0.15 | 39 m / 10 % | 33 m / 9 % | 39 m / 4 % | 30 m / 7 % |
| 0.15 - 0.40 | 24 m / 22 % | 12 m / 27 % | 32 m / 1 % | 48 m / 3 % |
| >= 0.40 | 3.7 m / 56 % (n = 409) | 4.1 m / 100 % (n = 109) | (never) | **14 m / 0 % (n = 176)** |

The last cell matters: on the symmetric outline a placement can reach 0.4 mass and be the wrong (mirror)
one - no mass threshold alone makes a dot honest there; the runner-up rule ("2 x the next placement") and
the grid-agreement veto have to stay in the rule.

Does ANY published hypothesis (the shown placement + up to 3 ghosts) cover the truth? (7 % turn rate,
12 seeds; "mass" = the summed mass of the published hypotheses)

| confidence | Test Arena: top / any within 10 m (mass) | Azarov-like + str.: top / any within 10 m (mass) |
|---|---|---|
| < 0.05 | 9 % / 27 % (0.05) | 5 % / 8 % (0.03) |
| 0.05 - 0.15 | 14 % / 51 % (0.21) | 21 % / 25 % (0.14) |
| 0.15 - 0.40 | 40 % / 64 % (0.41) | 17 % / 19 % (0.28) |
| >= 0.40 | 100 % / 100 % (0.57) | 0 % / 18 % (0.50) |

Three conclusions that drive the whole design:
1. **The simulator reproduces the owner's symptom**: 6-10 jumps per 5-minute trial (real replays: 7-14 per
   trial, Toba 29 in 14 min). So the display problem is benchable without recordings.
2. **Below ~0.4 mass the dot is not an estimate, it is a guess**: median 30-60 m off on maps of 96 x 96 to
   96 x 144 m (the symmetric Azarov-like outline puts it at the mirror pose, ~55 m away). Hysteresis alone
   cannot fix that. I tried three display rules on the same pose streams (keep the shown placement
   unless the new one holds >= R x its mass, >= an absolute floor F, for >= T s; F 0.05-0.10, R 1-3, T 0-5
   s): jumps drop from 6-10 to 0.1-2 per trial, but the held dot is just as wrong (median 27-56 m; shown
   within 10 m 5-24 %) and appears much later (first shown 60-278 s instead of 6-9 s). **A calm dot that is 50 m wrong is worse than a jumping one**: it looks
   trustworthy. What the pane must show at low mass is the AMBIGUITY (section 2), and what makes it
   accurate is evidence (sections 1, 3, 4) - not smoothing.
3. Showing the ghosts helps where the map has structure (Test Arena: the truth is near one of the published
   hypotheses 51-64 % of the time against 14-40 % for the top one alone) but hardly on the symmetric
   outline (8-25 % vs 5-21 %): there the published modes hold only 3-28 % of the mass and the truth is in
   the long tail. So below ~0.4 mass the pane should draw the AMBIGUITY (weighted regions, and "two places
   look alike" in words) rather than one dot - and on symmetric maps only new EVIDENCE (spots, footprints,
   spawn prior, hooks) can help; no display rule will.

---------------------------------------------------------------------------------------------------------

## 1. Evidence inventory and the triage architecture

### 1.1 Inventory

Legend - constrains: H heading offset psi, K turn scale, S speed scale, P absolute position, R relative
(between two times of this trial), G gait / motion regime. "eps" = the outlier share the robust
likelihood should carry (assumption unless a measurement is cited). Latency = from the event to the
localizer.

| # | source (event) | exists? | constrains | nominal error model | OUTLIER mode (what breaks it) | latency | gate |
|---|---|---|---|---|---|---|---|
| 1 | mouse X counts (`MouseDelta` via InputState) | yes | H relative, via K | k = true/believed rate: long-run 0.109 deg/count +-7.4 % predictive, per-trial offset tau ~5 % (closures 0.1043 / 0.1078 / 0.1161) | (a) heading JUMPS 10-25 deg within a minute, alternating at generator stops (heading audit, 6 trials); (b) CARRY: camera turned by the killer while counts are 0, ~150 deg on Azarov; (c) intro fly-by 30-40 deg in the first 8-9 s; (d) starved recording: counts arrive late in bursts (p99 560-860 ms silences) | ~ms | `InputFocusChanged`; foreign-camera statuses (downed / carried / hooked + 5 s) |
| 2 | WASD / sprint / crouch (`KeyEvent`) | yes | G, intent direction (camera-relative, verified on the picture) | speeds run 4.0 / walk 2.26 / crouch 1.13 / crawl 0.875; s ~ N(1, 4 %) | haste / hindered / exhausted-perk bursts (systematic, seconds), stuck on a teammate or prop, vault / pallet lunges, menus | ~ms | stuck gate from #5 |
| 3 | blocked-forward (keys say W, flow says still >= 0.6 s) | yes (wall-first, once) | P near an obstacle, H (facing it) | outer wall: root 0.5 +- 1.2 m inside, facing it | the obstacle is not in the map (tree, rock, tile wall, teammate, killer): on outline maps ~80 % of blocks; only the owner's habit makes "outer wall" likely | 0.6 s | before the first generator only; mixture 0.7 / 0.3 |
| 4 | interactions (`InteractionObserved`): generator | yes | P (learned spots), R (returns = loop closure -> K) | standoff 1 m, spot sigma 2 m | spot not learned (p_unknown = 1 - learned/14); misread label; a resumed repair counted twice (fixed); a different generator 12-14 m away taken for a return | ~0.5-1 s (label OCR, estimate) | dedupe 3 s, same-visit 5 m |
| 5 | optical flow `translating_prob` | yes | G (stuck gate) | AUC 0.95-0.97, TPR 0.88-0.96 / FPR 0.05-0.15 at 0.5 | slow crouch in featureless snow reads "still"; low texture -> 0.5 | 0.1 s (10 Hz) | stale after 0.6 s -> 1.0 |
| 6 | optical flow `yaw_rate_dps` | yes, NOT armed | K relative only | per-pair abs error ~2.1-2.5 deg / 0.13 s; slope within +-10 % per trial | orbit gain D/(D+r): 0.73 vs closures and scene-dependent; flicks > 200 deg/s -> None; circular with the learned rate (review 3) | 0.1 s | quality >= 0.5, 25-300 deg/s |
| 7 | exit gate opened (`InteractionObserved(EXIT_GATE)`) | yes | P on the outline band (1.8 +- 1.5 m inside) | | gate hint wrong / gate not on the outer wall (some maps); misread | ~1 s | dedupe 3 s, 0.85 / 0.15 |
| 8 | exit gate sighted (`ObjectSighted`) | contract yes, detector silent (appearance not learned) | P (on outline), H via bearing | sigma 2 m + 15 % of range | false sighting (other lit object), range from the picture is rough | 0.1 s | conf >= 0.3, half weight (repeats) |
| 9 | own HUD status (`PlayerStatusObserved`) | yes | G (crawl / locked / carried), P at a HOOK (hooked) | | flicker (red ring: 20 healthy<->injured on Gas Heaven); false `carried` from the progress label | 0.5 s (portraits read every 0.5 s) | the vision lane's own flicker rules; a false `carried` costs a carry diffusion |
| 10 | being hooked / unhooking a teammate (status HOOKED, `InteractionObserved(HOOK)`) | status yes, hook spots NO (no map field) | P at a hook (fixed object, 3-6 per trial) | standoff ~1 m | hooks not learned; basement hooks (floor) | 0.5 s | needs a `hooks` candidate kind |
| 11 | heal / totem / chest / locker / pallet / window (`InteractionKind`) | kinds exist, only some labels read | heal: nothing (anywhere); chest, totem: learned spot kinds (weak); locker: inside a building footprint; pallet / window: inside a tile (16 m grid), near a structure | | heals are everywhere; tile contents are random per trial | 0.5-1 s | per-kind eps |
| 12 | place revisit (`perception/place.py`) | research, held back | R: same position +- 2 m, heading loss | drift agrees within 1-5 deg on accepted pairs | identical assets (105 inliers between two DIFFERENT generators), HUD effect icons at zero shift; recall 8/45, 0/14 for returns > 1 min | 50-600 ms after the stop (off-thread) | spread >= 14, StaticMask |
| 13 | view-shift loss pairs (`perception/view_shift.py`) | offline only | R heading (gain-free), 1-2 deg | | pivot object, small clusters (2.5 % > 10 deg at < 40 points) | offline (214-430 s / trial) | >= 40 points spanning >= 25 deg |
| 14 | live 360-degree closure (NEW, from `yaw_calibration.closure_descriptor`) | offline in mouse_yaw only | K absolute, ~0.1-0.3 % per closure | residual 0.2-0.3 deg per turn | NCC false match (half / double turn), killer turning the camera mid-turn (+12.5 % in a drawn test), hooked camera | end of the turn | own camera, no movement key, >= 0.6 x 360 deg |
| 15 | heading anchor (`HeadingAnchorObserved`) | contract + consumer yes, detector NO (no moon on 5 maps) | K (and H once a map's azimuth is learned) | 3 deg (assumption) | lamps, fires, windows look moon-like (az spread at the null) | 0.5 s | dormant |
| 16 | terror radius / chase (`TerrorRadiusObserved`) | yes | NOTHING positional (killer position unknown, and must stay so) | | | 0.25 s | used only as a REGIME flag: chase = vaults, pallets, flicks, speed bursts -> widen motion noise, raise eps of #1 / #2 |
| 17 | teammate-hooked AURA (a hooked survivor's aura is shown to all survivors) | NO detector | bearing to a hook (fixed object) -> H + P once hooks are learned | bearing a few deg | aura of a teammate in a locker / perk auras (Bond, Kindred) look alike | 0.1 s | M8 vision; needs hook spots |
| 18 | exit-gate auras when powered (to verify on a recording) | NO detector | bearings to two gates on the outline -> H and P at once | | | | M8 vision |
| 19 | status-effect icons HASTE / HINDERED / EXHAUSTED (right edge; the heading audit saw ELUSIVE / HASTE / ENDURANCE labels at 946-950 s on Azarov) | NO reader (only masked as a trap) | S (speed regime switch) | | other icons; HUD scale | 0.5 s | whitelisted phrases via `TextSpotter` |
| 20 | spawn prior (learned start poses) | data exists (`start_<trial>.npz` sidecars of `map_layout`), not aggregated | P (+ H?) at t = 0 | | a new spawn set after a patch; teammates' spawn spots | at trial start | mixture with uniform |
| 21 | the owner's wall habit | yes (opt-in) | P band + H facing | see #3 | habit not followed | 0.6 s | once, before the first generator |
| 22 | tile grid (16 m) + main building / shack footprints (`structures`, `fixed: false`, 9 maps) | data partly exists; localizer ignores `fixed: false` | P (soft solids / "inside a building" for lockers, indoor generators); H mod 90 from axis-aligned walls | | one published layout of several (iterations rotate); diagrams may predate reworks | static | soft (mixture), never a hard solid |
| 23 | user tap (`UserFix`) | yes | P exact | 2-3 m | mis-tap | instant | last resort |

What is NOT worth building (cheap to say, saves a lane): optical-flow translation as a speed sensor (depth
unknown -> only a ratio, already covered by the stuck gate); terror radius as position (fair-play line and
no information); stereo generator sound bearings (sounds are not published - every cue is withheld - and
a bearing needs calibrated stereo; later, if ever).

### 1.2 Three fusion designs, compared honestly

**A. Keep the start-pose grid + k-bank + particle filter; make every likelihood robust.**
Today the grid (`global_match.StartPoseGrid`) is the global engine on outline maps: exhaustive over
~120-160k (cell x psi) hypotheses per turn-scale slice, multimodal by construction, ~1 ms per update,
deterministic. Several likelihoods are already robust mixtures (landmark `p_unknown`, wall 0.7 / 0.3, gate
0.85 / 0.15, anchor 0.9 / uniform, closure "same / different generator"). What is missing: (i) the
PROCESS model is Gaussian - psi gets a 3-tap blur per re-anchor and particles 1.5 deg/sqrt(s), so a 20-deg
heading jump or a 150-deg carry turn is an outlier the model cannot represent, and the grid "explains" it
by moving mass to a wrong placement; (ii) no source is checked against the current belief before it is
applied (no innovation gate); (iii) RELATIVE constraints (place revisit, heading loss) have no entry
point except the turn-scale bank's per-k breadcrumbs; (iv) nothing is smoothed for display.
Cost of fixing: all local, < 0.1 ms per tick extra; contract changes small.

**B. Fixed-lag factor-graph smoother with robust kernels** (iSAM2-style; switchable constraints / DCS /
GNC). Natural for (iii) and for smoothing: poses every 2 m, heading-drift and k as variables, place
revisits as between-factors, robust kernels for outliers. But the dominant measurement here - "the route
stays inside a non-convex outline" - is a massively multimodal, non-differentiable likelihood (mirror
symmetries: the Azarov-like outline keeps two placements ~55 m apart alive for whole trials). Local
optimisation needs one good initial placement; it cannot do the global search, and it would need a new
dependency (GTSAM is heavy for the PyInstaller exe) or a hand-written solver. Verdict: right tool for
REFINING one chosen placement, wrong tool as the engine.

**C. Multi-hypothesis tracker over placements** (each hypothesis = (x0, y0, psi, k) + its own local
refinement and association history; spawn from grid modes, prune by score). Natural for the display
problem and for audit ("why do we believe this?"). But the grid already IS an exhaustive mixture over
placements, cheaper and without pruning errors; an MHT duplicates it and adds the classic MHT failure
(the truth pruned early on a symmetric map).

**Recommendation: A, plus a thin slice of C for the display.** The grid / k-bank stays the engine;
(1) a robust evidence layer wraps every source (per-source outlier share eps, predictive-surprise gate,
heavy-tailed heading process, heading-LOSS at carries); (2) relative constraints keep entering through
the bank's per-k breadcrumbs (closures, anchors) and later a small "heading-drift bank" (psi offset
slices, like the k slices); (3) a fixed-lag BACKWARD pass over the last few anchors (the offline
`batch_align` machinery, amortised online) gives a smoothed, k-consistent recent route; (4) a
`DisplayGovernor` keeps 1-4 tracked placements (the MHT slice: identity, age, mass history) and decides
what the pane shows. All heavy work goes through the existing deferred op queue (`GridFeeder.defer`,
`KBANK_SLICES_PER_TICK`): deterministic (benches and replays reproduce exactly - a worker thread would
not) and bounded per tick, which is how the < 1 ms bus-handler rule is kept on average and p99 stays where
it is today (1.5-5 ms in the round-2 / round-3 whole-trial rows).

### 1.3 The robust evidence layer (concrete)

New pure module `localization/evidence.py`, used by `Localizer`:

```
@dataclass(frozen=True)
class SourceModel:
    name: str          # "gen_spot", "gate_outline", "wall", "closure", "live_closure", "hook_spot", ...
    eps: float         # outlier share of the robust mixture (table 1.1)
    surprise_nats: float   # predictive-surprise gate (see below)
    max_per_trial: int | None   # e.g. wall = 1
    weight: float = 1.0
```

- **Robust likelihood = marginalised switch variable**: ll = log((1 - eps) L_in + eps L_out), L_out uniform
  over the walkable area (position sources) or over 360 deg (heading sources). This is what switchable
  constraints / max-mixtures do in a factor graph, in closed form for a grid (Sunderhauf & Protzel 2012;
  Olson & Agarwal 2013). Most sources already do it; the layer makes eps a per-source constant in ONE table
  with a test per row, instead of literals in five files.
- **Predictive-surprise gate (the NIS analogue for a non-Gaussian belief)**: before applying, compute the
  evidence under the current posterior, `log E_p[L]` - the grid already computes it when `track_evidence`
  is on (`apply_loglik`), the particle filter returns it (`ParticleFilter.update`). Compare with what the
  same observation would score if the belief were right: `log max L` (the peak). Surprise = peak - evidence.
  For a Gaussian this is the NIS / chi-square test (Bar-Shalom et al. 2001); here it is exact for any
  mixture. Rules: surprise <= gate -> apply at full weight; above -> apply at the source's eps floor only
  (the observation is kept in the fixed-lag buffer, section 2.3, and re-scored once more route exists);
  three gated observations of one source in a row -> that source is suspended for the trial and the pane
  says so in diagnostics (a sensor that keeps contradicting a confident belief is either broken or the
  belief is wrong - the second case is caught by the absolute-fit test that already exists). The gate is
  OFF while the belief is diffuse (top mass < 0.2): a surprise test against a flat belief only rejects the
  truth.
- **Heavy-tailed heading process** (the biggest modelling gap): measured heading losses are discrete
  (10-25 deg within a minute; ~150 deg across a carry) - not Gaussian drift. Grid: at each re-anchor convolve
  psi with a mixture kernel `(1 - p_j) N(0, sigma_drift) + p_j N(0, SIGMA_JUMP)`, p_j per 40 m from the
  heading audit (4-28 well-covered jumps per trial of 6-25 deg -> start with p_j = 0.15, SIGMA_JUMP = 15 deg,
  assumptions to be fitted on the audit's drift curves). One circular convolution over 90 psi bins per
  re-anchor - negligible. Particles: a per-particle Poisson jump (rate p_j per 40 m) with N(0, 15 deg).
  Literature: robust MCL with mixture proposals (Thrun et al. 2001), Student-t process noise (Roth et al.
  2013).
- **Heading LOST across a carry** (heading audit proposal 1, never built): at the carry's end, psi is
  convolved with a WIDE kernel (0.3 x N(0, 30 deg) + 0.7 x uniform; assumption - the size of a single
  carry's turn was never measured), position diffused as today. Particles: psi re-drawn the same way. The
  turn-scale bank already breaks closures across carries > 14 m. This removes a false certainty, so the
  false-LOCKED risk goes DOWN; the cost is a slower re-lock after a hook (bench row).
- **Motion regime flag** (chase from #16, downed, "speed effect" from #19): widens speed sigma and raises
  eps of the stuck gate. Cheap, and the only honest use of terror radius in positioning.

---------------------------------------------------------------------------------------------------------

## 2. Outlier rejection and smoothness of what the pane shows

### 2.1 Diagnosis (code + measurement)
- `Localizer._shown_mode` keeps the shown placement until another holds 1.5 x its mass. Masses are
  RELATIVE and tiny (median ~0.02 on real trials); at 0.02 vs 0.03 the ratio is noise, and each switch
  moves the dot tens of metres (section 0: 6-8 jumps per sim trial, 7-14 per real trial).
- The dot below 0.4 mass is median 30-60 m off (section 0). Smoothing it cannot make it right.
- The trail (`bridge._trail`) and un-pinned finds are drawn through the CURRENT pose's psi and the k = 1
  breadcrumb (`localizer.rel_path` is integrated at k = 1, `PoseEstimate.rel_xy` too), while the grid's best
  slice may run at k = 0.93 or 1.08: the older route lands elsewhere than the estimator believes (Toba: three
  of five generators outside the map).
- `match_model._on_pose` clears the trail on a jump > `TRAIL_JUMP_M` only for LOCKED / CONVERGING; the
  estimate path draws its trail from the breadcrumb, so a switch swings the whole 40-s trail across the map.

### 2.2 The display layer: `localization/display.py` (`DisplayGovernor`, pure, O(modes) per publish)

Input per publish (30 Hz; the read-out itself stays at `GRID_READOUT_S` = 0.5 s): the grid's top modes with
ABSOLUTE masses (already scaled by the slice weight in `KBankFeeder.modes`), each mode's psi and the slice's k,
the absolute-fit verdict, the localizer status. Output: what the pane draws.

Representation by evidence level (the owner's "estimate from the first generator" is kept - but as an
honest AREA until it is earned):

| level | condition (all on the TRACKED placement, see below) | pane shows | counts as |
|---|---|---|---|
| none | NO_FIX / does not fit / no generator yet | breadcrumb only (today's NO_FIX) | - |
| AREA | top mass < `DOT_MIN_MASS` (proposal 0.25), or two placements within 2x of each other, or jump budget spent | 1-3 soft regions (rings sized by each mode's sigma, opacity by mass), NO crisp dot, no heading cone; finds drawn `approx` in the region of the heaviest | SEARCHING (estimate) |
| DOT (estimate) | top mass >= 0.25 AND >= 2 x the runner-up AND held for `DWELL_S` (3 s) AND fit OK | dimmed dot + halo (sigma), ghosts for the others | SEARCHING / CONVERGING as today |
| LOCKED | unchanged rules (mass >= 0.75, sigma <= 3 m, grid agreement, fit) | crisp dot + cone | LOCKED |

`DOT_MIN_MASS` comes from the measured error-by-confidence table (0.15-0.40: median 12-48 m; >= 0.40: ~4 m
on Test Arena but 14 m - the mirror pose - on the symmetric outline), i.e. a dot only where it is usually
within a halo of itself, and never without the runner-up ratio. The exact threshold (0.25 vs 0.4) is a
bench output (row "dot shown while > 20 m wrong", must be small), not a guess.

**Tracked placements (the MHT slice).** The governor keeps up to 4 placements with an identity: (psi,
origin x0, y0 in the route frame AT ITS OWN k, mass history, age). A new read-out is associated to tracked
placements by `_same_placement` (10 m / 20 deg, as today). Masses are smoothed per placement in log space
(EMA, tau 2 s) so a single read-out cannot flip the order.

**Switching rules.**
- Absolute floor + ratio: a switch of the SHOWN placement needs new mass >= `DOT_MIN_MASS` and >= 2 x the
  shown one's smoothed mass, held for `DWELL_S`. Below the floor nothing switches - the AREA view shows
  both.
- **Jump budget**: a switch that moves the shown dot more than `max(10 m, 3 sigma)` spends one token; 1 token
  per 30 s, bucket of 2. With the bucket empty the governor falls back to AREA until a placement reaches
  LOCKED-grade mass (>= 0.75) - a flapping estimator is shown as ambiguous, which it is.
- **Animated, never teleported**: a granted switch is a 400 ms cross-fade in QML (old dot fades out, new
  fades in, the trail is re-drawn through the new placement at once - no line across the map), plus a
  `switch_seq` counter so the UI can play it. Position corrections < 10 m inside one placement are tweened
  (critically damped, 250 ms) - this is display-only; the published pose stays the estimator's.
- **Withholding**: during `catching_up` (refit replay) and within 2 s after a carry, no switch is granted.

**Innovation gating on the dot itself** (the display analogue of section 1.3): the shown position may only
move by what the breadcrumb moved (it is propagated rigidly through its placement) plus a correction
bounded by `sigma` of that placement per read-out; a larger move is either a granted switch (budget) or
withheld.

**Never LOCKED when it is not**: the governor can only DOWNGRADE (LOCKED stays the localizer's decision with
all its vetoes; the governor never upgrades a status). A test pins that over every bench seed.

### 2.3 Fixed-lag smoothed, k-consistent route (`Localizer.route_points`)

Two steps, the first is tiny:
1. **k-consistent read-out (no smoothing yet)**: `KBankFeeder.best` is a `GridFeeder` with its own k and the
   full `steps` list; the route at that k is one cumsum. `Localizer.route_points(since_s, max_points)`
   returns map-frame points of the recent route through the shown placement at ITS k (not k = 1). The
   bridge's `_trail` and un-pinned finds use it instead of `rel_path` x psi. Contract: a read-out (the
   bridge already calls `localizer.rel_path`), no event change; lead to approve.
2. **Fixed-lag smoother**: the forward grid keeps a snapshot of its posterior at each of the last `L` = 4
   anchors (160 m; each snapshot = the float32 logp, ~2200 cells x 90 psi = ~0.8 MB on a 96 x 144 m map -> best slice only, ~3.2 MB). Every
   anchor (40 m of route) a BACKWARD pass from the current anchor to anchor j - L re-runs the stored points
   in reverse on a fresh grid (exactly `batch_align`'s reverse pass) and multiplies: s_j = f_j x b_j.
   Cost: 20 points per anchor x 4 anchors x 1-2.5 ms = ~80-200 ms of grid work per 40 m of route, queued at 2 ops /
   tick (done ~1.5 s after the anchor). Output: smoothed anchor poses for the last 160 m -> (a) route points
   between anchors are mapped through their OWN smoothed anchor pose (the drift is then <= 20 m of route,
   not the whole stretch), (b) finds made before a lock are re-associated retroactively (roadmap item:
   "interactions before lock get associated retroactively"). Two-filter smoothing (Briers, Doucet & Maskell
   2010); fixed-lag variant as in Kitagawa 1996.
   Pins: CLAUDE.md says never re-map an old route point through the pose of the MOMENT. The smoother maps it
   through the smoothed pose of ITS OWN anchor - the opposite of the forbidden thing - but it changes the
   pin rule in `match_model` (a pin made under an estimate may move again when the smoothed mass at its
   anchor beats the mass it was pinned under). That is the lead's decision.

### 2.4 Uncertainty instead of a jumping dot (UI asks, ui-engineer)
- AREA level: up to 3 rings, radius = mode sigma (clamped 6-40 m), fill opacity = smoothed mass /
  `DOT_MIN_MASS` (so nothing below the floor looks solid), label "estimate" as today.
- The heading cone only at DOT and LOCKED.
- A one-line reason in the pane when nothing is shown ("route does not fit the map", "waiting for a
  generator", "two places look alike") - the governor exposes `reason`.

---------------------------------------------------------------------------------------------------------

## 3. Live self-calibration of the turn rate

### 3.1 What is observable, when

| observable | when it happens | precision | outlier mode | absolute? |
|---|---|---|---|---|
| live 360-deg closure while standing (#14) | a repair / heal with >= 0.6 x 360 deg of still-standing turn: 2 of 29 real repairs had >= 360 deg; largest still turns per trial 289-730 deg; accepted own-camera closures in 3 of 9 clean trials | ~0.1-0.3 % per closure (residual 0.2-0.3 deg per turn) | NCC false match at a half / double turn; foreign camera (the learner already refuses: own-camera intervals) | YES - FOV-free, parallax-free |
| behavioural loop closure (repair returns) | 0-4 per trial (Mother's 4: k 1.045 +- 0.013) | a few % per closure | different generator nearby; carries | yes, but drift-limited |
| route fit to the outline (k-bank) | continuously | weak on symmetric maps (bank k error 1.3-1.5 % in sim with a 7 % prior) | wrong map data | yes |
| flow vs counts (#6) | every turn at 25-300 deg/s | slope +-10 % per trial; orbit gain D/(D+r) varies by scene | circular with the learned rate | NO for scale - but YES for a STEP (ratio change) |
| heading anchors | no map seen has one | 3 deg (assumed) | lamps / fires | yes, dormant |
| view returns with net counts ~0 | constantly at generators | 1-2 deg | | says nothing about scale |

### 3.2 Estimator (extends what exists; no new state engine)

Hierarchical, in x = log(deg/count):
- **Across trials** (exists): `mouse_yaw.combine_trials` - Student-t per trial, tau ~ HalfNormal(5 %),
  posterior mean on a fixed grid, PREDICTIVE sigma (mean sd + tau) handed to the localizer. Keep.
- **This trial** (exists, extend): `TurnScaleEstimator` holds a 1-D grid posterior over k (81 bins) with prior
  N(1, predictive sigma). Add a live-closure input: `closure(counts_per_turn, rel_sigma, ncc)` ->
  Student-t (nu = 4) likelihood on k = (360 / counts_per_turn) / dpc with sigma = hypot(rel_sigma, 0.5 %),
  mixed with eps = 0.1 uniform over the bank span (false match). That is all: the bank weights, particles'
  own k and the bank re-centring already consume `loglik_at`. Plausibility: k in [0.5, 2.0] of the prior and
  dpc in `DPC_PLAUSIBLE`; anything outside is dropped and counted.
- **Per-trial offset on top of the long-run value**: this is exactly the within-trial posterior above, with
  the long-run predictive sigma as its prior - no separate state. Exposed at the trial end
  (`turn_scale()` already exists) for the learner as a LIVE measurement, but the learner keeps using its own
  offline closure of the same window (no double counting: the live one is diagnostics only).
- **First 30 s**: before any closure the bank runs at the predictive sigma (7.4 % -> 7 slices +-15 %); what
  the first seconds can add is only the route fit, which needs >= 60 m (`FIT_MIN_M`). So: no special path;
  the dot is not shown before the first generator anyway. **First-ever trial (no learned value)**: today the
  placeholder 0.04 is ~2.6x off. Better: a WIDE prior (bank refit over the extent scan 0.3-3.0, which exists)
  centred on the placeholder, status NO_FIX until a closure or a fit narrows k to < 10 %; plus the
  Calibrate page's one-line tip "turn a full circle once while repairing" (the live closure then settles it
  in that trial). If the sensitivity setting differs from a key that IS learned, prior = learned x
  (new sensitivity / old) with sigma 25 % (assumption: linear in the setting; the calibration recording
  can check it at two settings).

### 3.3 Detecting a changed sensitivity / DPI (a step, not drift)
- In-game sensitivity is read from the config at trial start (`settings_key`) - a changed key starts a
  fresh learned entry already. A DPI change is invisible to the config.
- **Step detector** on r_t = log(|flow yaw| / |counts x dpc|) per accepted flow sample (own camera, 25-300
  deg/s, quality >= 0.5). The orbit gain makes r_t biased and noisy (~0.3-0.5 per sample) but STATIONARY;
  a DPI change from 800 to 1600 shifts it by log 2 = 0.69. Two-sided CUSUM on r_t minus its running median
  over the previous 120 s (Page 1954), threshold h = 8 sigma-units: ~20-40 turning samples (a few seconds
  of turning) to detect, false alarms rare at h = 8 (to be benched). Bayesian online changepoint detection
  (Adams & MacKay 2007) is the more principled option if CUSUM's false alarms are too many.
- **Second, independent witness**: a live closure whose k lies > 4 predictive sigma from 1.
- **Action**: never act on the flow alone. A flagged step re-centres the bank on exp(-delta r) with sigma
  0.35 (the existing `refit` path), marks the trial `turn_rate_changed` (diagnostics + the learner splits
  the settings key by a "dpi epoch" so the old and new rates never mix), and the pane drops to NO_FIX until
  the route fits again (the existing 80 m rule). Flow stays OUT of the scale estimate (review 3's argument
  holds: it is circular).

---------------------------------------------------------------------------------------------------------

## 4. "Accurate as soon as possible" on an outline-only map

### 4.1 What gives the earliest fix (ranked, with the sim evidence that exists)
1. **Learned generator spots** (exists; needs placed routes): 10 spots -> 17/20 trials within 5 m at a
   median 88 s, settled 12/20 (outline only: 6/20 at 224 s, settled 0/20). Strongest lever measured.
2. **Structures in the occupancy** (exists for authored structures): roaming, Azarov-like 6/20 -> 13-14/20
   first within 5 m with two structures. The 9 maps with layout-diagram main buildings / shacks do NOT use
   them (`fixed: false`).
3. **Outer-wall habit** (exists, opt-in): 92 -> 75 s (Test Arena), 6/20 -> 13/20 and 104 -> 76 s
   (Azarov-like + structures).
4. **Heading anchor** (dormant): k error 1.3 % -> 0.2 %, position barely (no anchor seen on real maps).
5. **Turn scale from closures**: helps k (Mother's 4 closures), position effect not separately benched.
No bench exists yet for spawn priors, hook spots, soft footprints, live closures.

### 4.2 Which NEW map knowledge moves time-to-first-estimate most (expected ranking, each to be benched)
1. **Spawn prior** (learned start poses). Hypothesis: survivors start at a handful of spawn points per map;
   a prior that is 70 % right collapses the search space at t = 0 - before the first generator, which is
   when today's pane has nothing. Data exists: `map_layout` stores each trial's smoothed start-pose posterior
   (`start_<trial>.npz`); aggregate as a mixture of the confident ones (>= 0.75 or placed by the player) +
   30 % uniform. Map schema: `survivor_spawns[]` exists (empty). Bench: sim spawns from 4 fixed points per
   map; rows prior right / prior from another map (wrong) / no prior; false-LOCKED for each.
2. **Hook spots** (3-6 hook events per trial: being hooked, unhooking) - more landmarks per trial than
   generators, and the hook is where a carry ENDS (the carry's diffusion collapses at once). Needs a
   `hooks[]` candidate kind (schema change - lead) and the learner's stop labels (hook stops are already in
   the timeline). Bench: `--hook-spots N`.
3. **Main building / shack footprints as SOFT solids**: occupancy cost x p_present (0.7) instead of a hard
   solid, and "locker / indoor generator => inside a footprint" as a mixture. The layout diagrams exist for 9
   maps. Bench: footprint right / shifted by one tile (16 m) / absent.
4. **Exit-gate wall hints** (9 maps): restricts the gate-opened band from the whole outline to ~2 short
   segments - a strong late fix but late (end of trial); cheap once the field exists (`exit_gate_hints`).
5. **Tile grid (16 m)**: weakest - heading mod 90 from axis-aligned walls when blocked (players do not push
   perpendicular; eps high). Bench it only after 1-4.

### 4.3 Bench rows to add (every new evidence path gets its own false-LOCKED row)
`tools/bench_global.py` gains display columns and realism switches; `tools/bench_localization.py` stays the
authored-map yardstick (paste both in every report).
- New columns: jumps / trial, dot shown while > 20 m wrong (% of DOT-level samples), AREA covers truth (%),
  time to first AREA / DOT / LOCKED, switches granted / withheld.
- `--realism` bundle in `sim/simulator.py` (each also a separate flag): heading jumps (Poisson, 1 per
  ~40 s, N(0, 15 deg)); carry turns the camera (truth heading rotates with the killer's path, counts 0);
  per-trial turn offset (true dpc = believed x exp(N(0, 5 %))); count bursts (counts delayed up to 0.9 s in
  5 % of seconds); unmapped obstacles (blocked pushes mid-map); speed bursts (haste 1.5 x for 3 s, Poisson).
  The current simulator has none of these: its carry does not turn the camera and its counts are perfect,
  so today's benches are optimistic exactly where the real trials fail.
- Rows (each with FALSE-LOCKED): display governor on/off x 3 maps x {+-3 %, 7 % told}; heading jumps on /
  off; carry with a camera turn, heading-loss model on / off; live closure correct / false (half-turn match);
  DPI step x2 at 120 s (detection latency, false alarms per hour on step-free runs); spawn prior right /
  wrong; hook spots N = 0 / 3 / 6; soft footprints right / shifted / absent; robust gate on / off with 10 %
  corrupted interactions (random wrong `InteractionObserved`).

---------------------------------------------------------------------------------------------------------

## 5. Ranked implementation plan

| # | item | files | contract changes (lead) | tests / bench rows | risk | without recordings? | real recording that confirms |
|---|---|---|---|---|---|---|---|
| 1 | **Simulator realism + display metrics** | `sim/simulator.py`, `tools/bench_global.py`, `tools/bench_localization.py` (jump + "dot wrong" columns) | none | sim unit tests per realism flag; re-baseline all round-3 rows with `--realism` | low (benches only); numbers will get WORSE - that is the point | yes | - |
| 2 | **DisplayGovernor + k-consistent route read-out** | new `localization/display.py`; `localizer.py` (publish path, `route_points`); bridge / QML by ui-engineer | `PoseEstimate`: optional `display: str` ("none"/"area"/"dot"), `switch_seq: int`, `reason: str` (defaults keep old records valid); `Localizer.route_points()` read-out for the bridge | governor never upgrades a status (all seeds); jumps / trial, dot-wrong rate, first AREA / DOT; ms / publish | medium (UX change the owner sees; must keep "estimate from the first generator") | yes | Toba `2026-11-10_183932` (29 jumps; starved - judge only jumps), Mother's `2026-11-10_165507` (14), Ormond `2026-11-09_225642` (10): `tools/replay_localizer.py` jump column before / after |
| 3 | **Heading loss at carries + heavy-tailed heading process** | `global_match.py` (reanchor psi kernel, carry kernel), `grid_feed.py` (carry event), `particle_filter.py` (jump process, carry psi re-draw) | none | sim `--realism` carry-turn + heading-jump rows, false-LOCKED; test: a 120-deg carry turn no longer leaves a confident wrong placement | low-medium (slower re-lock after hooks) | yes | Azarov `2026-11-09_222643` (the +139 / +165 deg returns across carries) |
| 4 | **Robust evidence layer** (per-source eps table, predictive-surprise gate, per-source suspension, diagnostics) | new `localization/evidence.py`; `localizer.py`, `measurements.py`, `outline.py`, `turn_scale.py` call sites | none (diagnostics stay internal; optional `ServiceHealth` detail) | corrupted-interaction row (10 % random wrong events), false-LOCKED; test per source that the gate is off while the belief is diffuse | medium (a gate that rejects the truth is the classic failure - hence "off when diffuse" and "eps floor, never zero") | yes | any clean trial: count gated events per source (should be ~0 at the learned rate) |
| 5 | **Live 360 closure + DPI step detector** | perception: closure detector on the band descriptor ring (vision lane, `perception/`); localization: `turn_scale.py` (`closure()` input, Student-t), step CUSUM in `localization/turn_step.py` | new event `TurnClosureObserved(counts_per_turn, rel_sigma, ncc, t0_ns, t1_ns)`; optional `ServiceHealth`/diag for "turn rate changed"; learner: dpi-epoch split of the settings key | sim emits closures on full turns (new `look_around` full-turn behaviour), false-closure row (half-turn), DPI x2 row (latency, false alarms / h); k error at the end | medium (a false closure moves k for the trial - the mixture + 0.5 % floor + plausibility bound it) | detector logic yes; the NCC operating point needs frames | the owner's calibration recording (asked for in the handoff); Mother's 650-689 s, Ormond 2749.7-2777.7 s, Treatment Theatre 598-635 s |
| 6 | **Fixed-lag smoother** (snapshots at the last 4 anchors, amortised backward pass) -> smoothed recent route, retroactive association of pre-lock finds | `grid_feed.py`, `batch_align.py` (share the reverse pass), `localizer.py` | `match_model` pin rule (a pin under an estimate may move to its anchor's SMOOTHED pose) - lead | route error of the drawn trail vs truth (new column), pins within 5 m; p99 ms / tick | medium (memory ~3 MB, queue latency ~1.5-3 s) | yes | Mother's `165507` (generator 649.8 / 714.6 s is the same object 2.5 m apart: smoothed pins should coincide) |
| 7 | **Soft footprints** (main building / shack of the layout diagrams as p = 0.7 solids; "locker / indoor => inside") | `occupancy.py` (soft cost layer), `global_match.py` (cost), `particle_filter.py` (collision cost x p) | lead: allow `fixed: false` structures to inform the ESTIMATE (never drawn on the live pane - that rule stays) | right / shifted 16 m / absent rows, false-LOCKED | medium (a wrong diagram biases the estimate; the mixture bounds it) | yes | any of the 9 maps with diagrams that the owner has played twice |
| 8 | **Learned spawn prior + hook spots** | `layout_learning.py` (aggregate start posteriors, hook stops), `localizer.py` (prior at trial start, hook landmark incl. carry end) | map schema: `hooks[]` candidate kind (lead + map lane); `survivor_spawns` from learning | spawn right / wrong rows; hook spots 0 / 3 / 6 rows; false-LOCKED each | medium (cross-trial evidence needs repeat maps - none of the 14 trials repeats a map) | yes (sim) | two learn sessions on ONE map (none exist yet - batch the ask with the calibration recording) |
| 9 | **Speed regime from status-effect icons** (HASTE / HINDERED / EXHAUSTED) | vision: `TextSpotter` whitelist + reader; localization: `motion_model.py` speed prior switch | `PlayerStatusObserved.detail` or a new `SpeedEffectObserved(effect, active)` | sim speed bursts row (route length error, first within 5 m) | low | detector needs frames | Azarov 946-950 s (ELUSIVE / HASTE / ENDURANCE after an unhook) |
| 10 | KLD-adaptive particle count | `particle_filter.py` | none | ms / tick at equal accuracy on the landmark bench | low; little gain on outline maps (the grid dominates) | yes | - |

Order rationale: 1 makes every later number honest; 2 and 3 address the two things the owner sees (jumps,
a confidently wrong dot after a hook) and need nothing from recordings; 4 hardens all evidence paths before
new ones arrive; 5 is the "self-calibrating mouse" ask; 6-8 make the estimate accurate EARLY (evidence, not
smoothing); 9-10 are refinements.

### Contract changes the lead must freeze first (all optional fields / new events, record-compatible)
- `PoseEstimate`: `display: str = ""`, `switch_seq: int = 0`, `reason: str = ""` (item 2).
- `Localizer.route_points(since_s, max_points)` read-out used by `ui/bridge.py` (item 2).
- `TurnClosureObserved(counts_per_turn, rel_sigma, ncc, t0_ns, t1_ns)` (item 5).
- `match_model` pin rule for smoothed re-pins (item 6).
- Policy: `fixed: false` structures may inform the estimate as soft evidence (item 7).
- Map schema `hooks[]` (item 8); `SpeedEffectObserved` or a `detail` convention (item 9).

---------------------------------------------------------------------------------------------------------

## Literature (one line each, where it shaped a decision)
- Sunderhauf & Protzel, "Switchable constraints for robust pose graph SLAM", IROS 2012 - the per-source
  mixture is the marginalised switch variable.
- Agarwal et al., "Robust map optimization using dynamic covariance scaling", ICRA 2013 - DCS = closed-form
  switch; relevant only if a local refiner (design B) is ever added.
- Olson & Agarwal, "Inference on networks of mixtures for robust robot mapping", IJRR 2013 - max-mixtures for
  multimodal factors (the "same / different generator" closure is one).
- Yang, Antonante, Tzoumas & Carlone, "Graduated non-convexity for robust spatial perception", RA-L 2020 -
  why a local robust solver still needs a global search on symmetric maps.
- Thrun, Fox, Burgard & Dellaert, "Robust Monte Carlo localization for mobile robots", AIJ 2001 (mixture
  proposals) and Lenser & Veloso, "Sensor resetting localization", ICRA 2000 - the grid injection already
  does sensor resetting; the heavy-tailed heading process follows the same idea.
- Fox, "Adapting the sample size in particle filters through KLD-sampling", IJRR 2003 - item 10.
- Burgard et al., "Estimating the absolute position of a mobile robot using position probability grids",
  AAAI 1996 - the start-pose grid is a Markov-localization grid; it stays the engine.
- Briers, Doucet & Maskell, "Smoothing algorithms for state-space models", AISM 2010; Kitagawa, "Monte Carlo
  filter and smoother", JCGS 1996 - two-filter / fixed-lag smoothing (item 6).
- Rai et al., "Zee: zero-effort crowdsourcing for indoor localization", MobiCom 2012 - map-constrained PDR
  with backward belief propagation once the particle cloud converges: the same pattern as items 2 + 6.
- Wang et al., "No need to war-drive: unsupervised indoor localization (UnLoc)", MobiSys 2012 - organic
  landmarks learned from use = learned spots / hooks / spawns (items 7-8).
- Woodman & Harle, "Pedestrian localisation for indoor environments", UbiComp 2008 - map-matching PDR, heading
  errors dominate; outline-only maps behave like their "no WiFi" runs.
- Bar-Shalom, Li & Kirubarajan, "Estimation with applications to tracking and navigation", 2001 - NIS / chi-square
  gating; generalised here to predictive surprise.
- Roth, Ozkan & Gustafsson, "A Student's t filter for heavy tailed process and measurement noise", ICASSP 2013 -
  heavy-tailed heading process.
- Page, "Continuous inspection schemes", Biometrika 1954 (CUSUM); Adams & MacKay, "Bayesian online changepoint
  detection", 2007 - DPI step detector.
- Schneider et al., "Observability-aware self-calibration of visual and inertial sensors", IEEE Sensors 2019 -
  calibrate only in segments where the parameter is observable (= own camera, full turns; never flow).
- Reid, "An algorithm for tracking multiple targets", IEEE TAC 1979 - MHT; only its track-identity idea is used
  (display governor).

## What I did NOT verify
- The aura facts (#17 hooked teammate visible to survivors - standard DBD behaviour; #18 gate auras when
  powered - unverified) need one look at a recording before any vision work.
- All eps / kernel constants above marked "assumption" are starting points for the benches, not measured.
- The display-rule numbers in section 0 come from a crude offline replay of published poses (the governor
  rules applied to the localizer's output stream, without the governor's own mass smoothing); they show the
  direction (jumps go away, accuracy does not come with it), not the final operating point.
