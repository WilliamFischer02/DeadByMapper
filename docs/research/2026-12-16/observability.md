# M14 - Observability: can this product lock, and what to buy first (lane `m14/observability`)

Independent sceptic's report. Nothing shipped changed. New: `tools/study_observability.py` (an ideal-observer
information study on the repo's real map outlines). Labels: **MEASURED** (a number this lane produced, with the
command), **READ** (a page loaded, URL given; the survey was done by a research assistant of this lane who loaded
each page - pages it could not load are marked UNREAD), **GUESS** (my judgement). Everything in section 2 is
SIMULATION - no recording, no game data was used, and no simulator result is a result on the owner's footage.

---------------------------------------------------------------------------------------------------------

## 0. The answer in nine points

All numbers are SIMULATION with an ideal observer on the repo's real outlines (section 2), 100 seeds per row.
1. **The pose is not observable within 90 s on a survivor's evidence, even for an ideal observer.** The best realistic
   combinations give a correct unique pose by 90 s in 29-32 % of trials (rows C4, H8, K5); only a complete interior
   map gives 97 %, and none can exist because tiles are random. Realistic target: correct in about half the trials by
   2-2.5 minutes, an honest "area" before that.
2. **The outline alone gives ~0 bits in 4 minutes**, at any heading quality (1 deg/min, perfect speed: 0.2 bits). The
   limit is lack of constraint, not symmetry. Revisits: 0.07-0.11 per 90 s, and they carry no absolute bits.
3. **Generators**: a repair is worth ~3 bits against a sigma-2 m list, 1 at 5 m, 0.3 at 10 m. A published-quality list
   (chance level) gives 0.1-1.3 bits in 3 minutes and not one unique run in 300. Generators sit on random tiles, so no
   list can beat ~5 m (slot level): **the sigma-2 rows are out of reach**.
4. **Best buy: recognise the main building and the shack** (fixed, unique). With slot-level generator spots they lift
   correct-by-90 s from 4 % to 29 % and unique-by-4 min from 36 to 86 (K5 vs C10) - the sigma-2 level without a sigma-2
   list. Only with MEASURED positions: a box 10 m off makes 9 of 27 first locks wrong (K6).
5. **Second**: heading at 5 deg/min (visual odometry) doubles it (C9 -> C8: 9 -> 19 %); **third**: depth rays + blocked +
   sightings as second witnesses at checkpoints (C2 -> C8 -> C4: 0 -> 19 -> 32 %). Each alone, on the outline: ~1 bit.
6. **Wrong locks come from wrong lists, not from symmetry**: 1-3 % of unique runs when every model is right, 9-33 %
   when 30 % of spots or a landmark are a tile off (M3, H6, M1, K6).
7. **Learning spots from play** needs 10-20 correctly placed trials per map; with systematic (mirror) placement errors
   at p >= 0.5 the learned list turns symmetric or mirrored and never gives a correct lock. The owner's placements
   (chance agreement on 3 of 5 maps) cannot teach a map; ground truth must come first.
8. **Ground truth, owner alone**: stand in outline corners and press F8 (existing key) in public matches; offline the
   corner sequence identifies true poses (section 4). One look first at the tutorial bot match (map fixed or not).
9. **LOCKED** = unique in the outline frame, led by layout-free evidence (outline, main building, shack); evidence on
   random tiles may only confirm. Show the trial's own local map always, the published map only when LOCKED.

---------------------------------------------------------------------------------------------------------

## 1. What the literature says, and what transfers

Our setting, stated the way a localisation paper would: global localisation ("kidnapped robot" at t = 0) of a
walker with (a) wheel-odometry-like dead reckoning whose HEADING drifts in jumps (10-25 deg per minute,
docs/LOCALIZATION.md "Heading audit") and whose scale is known to +-7-11 %; (b) a prior map that holds only the
OUTER WALL (+-2 m) and, at best, lists of possible landmark spots of IDENTICAL-looking objects, a random subset of
which is present; (c) an interior that is partly re-randomised every run; (d) a third-person camera in fog at 15 fps;
(e) a budget of ~90 s. Every published system below is easier on at least two of (a)-(d).

### 1.1 Floor-plan localisation from images (needs the interior walls in the map)
| work | what it does | numbers | needs | transfers? |
|---|---|---|---|---|
| F3Loc, CVPR 2024 (READ https://arxiv.org/abs/2403.03370) | per-column depth rays from mono / multi-view images, histogram filter over (x, y, theta) on a 2-D floor plan | single frame R@1 m 36.6 % mono / 45.2 % multiview (Gibson); sequential success @1 m 89.2 % mono, "tracks firmly" after ~10 steps in an 18 x 16 m plan; 27 Hz on a laptop RTX 3070 Ti. Failures: repeated corners / walls, ambiguous hallways, in-place rotation | the complete floor plan (every wall the camera sees) | The FILTER transfers (it is the same histogram filter as `StartPoseGrid` and this study's observer). The OBSERVATION does not: its rays are matched to walls that are in the plan; ours hit tiles that are not. Code: README says MIT, LICENSE file 404 (READ https://github.com/felix-ch/f3loc); weights on a Drive with no licence. |
| LASER, CVPR 2022 (READ https://arxiv.org/abs/2204.00157; not 2024) | renders pose hypotheses into a learned latent space from the floor map, MCL | R@1 m 13.0 % (Gibson, from F3Loc's table) | floor map | idea only; no official code found |
| LaLaLoc / LaLaLoc++ (ICCV 2021 / ECCV 2022, READ https://arxiv.org/abs/2104.09169) | panorama <-> room-layout embedding | "within 8.3 cm" in rooms | correct room layout | no - one room, correct layout; MIT (https://github.com/ActiveVisionLab/LaLaLoc) |
| PF-net, CoRL 2018 (READ https://arxiv.org/abs/1805.08975) | differentiable particle filter, learned models | global localisation from a uniform belief over ALL rooms: 46 % (500 particles) / 76 % (3000) success; a classical beam model with LIDAR: 86 % on walls-only maps, **25 % once furniture is present** | schematic floor map | **The furniture result IS our case**: a map that omits what the sensor sees breaks a hand-made likelihood. MIT, Py2.7 / TF1.5. |
| OrienterNet, CVPR 2023 (READ https://arxiv.org/abs/2304.02009) | neural BEV from one image matched exhaustively over (x, y, theta) against OSM | single image R@3 m 48.7 %; KITTI sequential (20 s) > 95 % at 3 m / 3 deg; AR glasses 3-6 % at 1 m. Failures: few distinctive features, features missing from the map, repeated features: tens of metres and ~180 deg flips | a SEMANTIC map whose content is actually there, and a GPS prior of 64-128 m | the exhaustive warp-and-multiply fusion transfers; the matcher needs map semantics we do not have. Weights CC-BY-NC (README) - not shippable. |
| Brubaker, Geiger, Urtasun, "Lost!", CVPR 2013 / TPAMI 2016 (READ project page https://www.cs.toronto.edu/~mbrubake/projects/map) | visual odometry + the OSM ROAD GRAPH only | "within about 3 m after only a few seconds of driving" over > 2,150 km of roads; UNREAD (snippet): ~4 m after 52 s on KITTI; grid / Manhattan layouts are the slow cases | road graph | **The closest analogue** (odometry + map shape, nothing else) - and the warning: it works because a car is confined to a 1-D road network; turn SEQUENCES pin it. Our walker moves in 2-D with only an outer wall: the constraint per metre is orders of magnitude weaker (section 2 measures it). Code "personal and research use only". |

### 1.2 Pedestrian dead reckoning + map, classic MCL (the honest baseline)
- PALMS, 2024 (READ https://arxiv.org/html/2410.15694v1): VIO odometry (far better than ours) + floor plan, uniform
  start: "converges" after **75.9 s / 130 m - and after convergence RMSE 31.5 m, only 16 % under 1 m**; with a
  plan-derived start heat map 59 s / 110 m, RMSE 4.7 m. Lesson: a declared convergence is often the wrong mode,
  and the START PRIOR matters more than the filter.
- Sensors 2020 spatial study (READ https://pmc.ncbi.nlm.nih.gov/articles/PMC7700450/): wall constraints cut the
  error 7.8 -> 3.3 m at corners, 3.5 -> 1.5 m in corridors, **0 in open space** (7.8 m both). A DBD trial is open
  space plus one outer wall.
- Woodman & Harle, UbiComp 2008 (READ https://www.cl.cam.ac.uk/~rkh23/site/publication/pub0): foot-mounted IMU,
  0.73 m (95 %) after convergence on 8,725 m2 of building; they needed WiFi to INITIALISE because symmetry delays
  or prevents convergence (UNREAD snippet of the follow-up).
- Fox, Burgard, Thrun, JAIR 1999 (READ abstract https://arxiv.org/abs/1106.0222): grid Markov localisation, global
  from scratch - the repo's `StartPoseGrid` is this. Thrun et al., AIJ 2001 (READ abstract
  https://www.cs.cmu.edu/~thrun/movies/papers/thrun.robust-mcl.html): plain MCL fails in kidnapping and with very
  accurate sensors; mixture proposals fix it. Sanchez et al. 2002 (READ https://arxiv.org/abs/cs/0204044): MCL
  "often fails" in symmetric environments because samples impoverish - keep mass per cluster (the repo's grid +
  governor already do; the study's exact filter has no sampling at all).

### 1.3 Identical landmarks: robust registration cannot invent information
TEASER++ (READ https://arxiv.org/abs/2001.07715, MIT), CLIPPER (READ https://arxiv.org/abs/2011.10202) and its
all-to-all version (READ https://arxiv.org/html/2402.07284v1), GNC (READ https://arxiv.org/abs/1909.08605) are
excellent at rejecting RANDOM outliers. CLIPPER 2024 states its assumption plainly: noise and outliers "random and
unstructured"; repetitive geometry violates it and equal-size "competing cliques" cannot be told apart. With identical
generators the association is all-to-all (inlier ratio <= 1/14 per sighting), the consistency threshold must be
4-20 m (spot error + drift) against ~14 m spot spacing, so most pairs are "consistent" (GUESS, from the papers'
definitions). **No robust estimator chooses between equally good registrations; only more evidence does.** That is
the whole case against "try every generator against every place with bending" as an algorithmic fix (section 5).

### 1.4 Aligning a locally built map to a prior plan
Boniardi et al., IROS 2019 (READ https://ar5iv.labs.arxiv.org/html/1903.01804): layout edges + MCL on a floor plan,
22-25 cm RMSE - but POSE TRACKING only, initialised within 10 cm / 15 deg. Auto-Complete Graph (Mielle et al. 2019,
READ https://www.mdpi.com/2218-6581/8/2/40/htm): graph SLAM fused with an inaccurate prior map using robust kernels,
works to 40 % odometry noise - and **needs a user-given initial pose**; partial views bend the prior wrongly.
iS-Graphs (READ abstract https://arxiv.org/abs/2305.09295): situational graphs matched to architectural plans, LIDAR.
Lesson: the field fuses a local map with a prior map routinely, but the GLOBAL alignment is assumed given. Ours is
exactly the part they assume away.

### 1.5 Place recognition (revisits)
| model | size | R@1 (their tables) | code / weights licence |
|---|---|---|---|
| AnyLoc 2023 (READ https://arxiv.org/abs/2308.00688) | DINOv2 ViT-G, 49k-D VLAD | Baidu Mall 75.2, Hawkins 65.2 | BSD-3; DINOv2 weights (Meta's terms) |
| SALAD, CVPR 2024 (READ https://arxiv.org/abs/2311.15937) | fine-tuned DINOv2, 8448-D | MSLS-val 92.2, Pitts30k 92.3 | **GPL-3.0** (study only) |
| MegaLoc 2025 (READ https://arxiv.org/abs/2502.17237) | DINOv2-base + SALAD, 228 M params | Pitts30k 94.1, Baidu 87.7 | MIT; weights licence not stated (HF) |
All retrieve against a DATABASE of the same place. Tiles move per trial, so there is no fixed database per map; they
could only recognise places WITHIN a trial (revisits) or static parts (outer-wall features, fixed main buildings)
from images the owner collects. None is evaluated on fog, 15 fps or a character in the middle of the view; the repo's
own place recogniser reached recall 8/45 (0/14 for returns after more than a minute, docs/MAP_DETECTION.md "Place
recognition"). And a revisit carries **zero bits about the absolute pose** under a rigid placement (it is invariant,
docs/LOCALIZATION.md round 5) - its value is the heading drift it removes (section 2.4).

### 1.6 Practitioners
- ROS AMCL global localisation (UNREAD snippet of ROS Answers): "you cannot be sure it converges to the correct
  localization due to aliasing" - verify before trusting, re-scatter, add distinctive features.
- "How far can we go with pixels alone?" (Dark Souls / Elden Ring / Wukong navigation, READ
  https://arxiv.org/html/2602.18981): even research groups localise in games by NCC template matching against
  designer-captured reference frames per level; full-route success 0-50 %. **No open project was found that
  estimates a game player's absolute position from pixels + input without a minimap or memory.** We are not behind
  a known solution; there is none.
- Newson & Krumm, HMM map matching (READ abstract
  https://www.microsoft.com/en-us/research/publication/hidden-markov-map-matching-noise-sparseness/): map
  CONNECTIVITY does the work and the method breaks down as observations get sparse - our checkpoints come once a
  minute.

### 1.7 What transfers to us (GUESS, ranked)
1. Keep an exact (grid) posterior with all modes until evidence decides (Markov localisation, Sanchez): already the
   repo's design; it is right.
2. The START PRIOR dominates (PALMS: RMSE 31 m -> 4.7 m with a plan-derived heat map).
3. Uniqueness comes from CONSTRAINT GEOMETRY that the motion has to fit (Brubaker's turn sequences). Open space with
   one outer wall offers almost none: information must come from landmarks with known positions or an absolute
   heading.
4. Learned depth / layout observations need the observed structure IN the map (PF-net furniture: 86 % -> 25 %).
5. Robust registration rejects random outliers, not symmetric twins.

---------------------------------------------------------------------------------------------------------

## 2. Information budget by simulation

All numbers in this section are **MEASURED in simulation** by `tools/study_observability.py` (no game data). They are
upper bounds: the observer is an exact Bayes filter that knows the true error model of every source, so a row that
fails here fails for every estimator; a row that passes is only a candidate.

### 2.0 Method (what was simulated, and the error models)

- **Maps**: the repo's real outlines (`data/maps/*.json`): Thompson House (main runs), Azarov's Resting Place (exactly
  180 deg symmetric), Badham Preschool (4-fold symmetric); four more for the symmetry table.
- **Observer**: exact discretised Bayes filter over (x, y, psi), 2 m cells, 4 deg psi bins, 1 s steps; prior uniform
  over the walkable outline and psi (or a spawn prior). Outline cost as the repo's localizer (1.2 nats/m beyond 1 m).
- **Truth routes** (one per seed, shared by every row: paired comparison): spawn, a 5-35 s wander, then generators
  repaired one after the other (7 spawned of 14 candidate places at >= 14 m spacing, the nearest of 2-3 chosen,
  30-70 s per repair). Median **2** repairs started by 90 s (93 of 100 routes: exactly 2; 6: one), which matches the
  real first-generator times (14-50 s) and repair lengths in docs/LOCALIZATION.md.
- **Heading "today"** (docs/LOCALIZATION.md rounds 3-8): random walk 5 deg/sqrt(min) + jumps N(0, 15 deg) once per 40 s
  + a per-trial turn-rate offset N(0, 5 %) acting on the net counted yaw (360 deg spin once per 30 s running, looking
  around during repairs). Other conditions: random walk 15 / 5 / 1 deg/min without jumps. Speed N(1, 4 %), haste
  1.5x 3 s per minute, a push into an obstacle (0.6-1.5 s) once per minute of walking, counted as movement unless the
  row has "blocked knowledge". Clutter boxes (one per 120 m2) that are NOT in the map: rays and sightings see them.
- **Evidence models**: *spots* = a repair matched against a list of all 14 candidate places with sigma 2 / 5 / 10 m (plus
  1 m stand-off), as a mixture with 5 % "not on the list"; *published-quality list* = 4 of the 14 true places at sigma
  10 m plus 4 false places (the coordinator's finding: wiki sentences, 0-10 spots per map, hardly better than chance),
  trusted at 0.3 or (wrongly) at 0.95; *mis-specified* = 30 % of listed spots 16 m (one tile) from the truth while
  the filter believes the stated sigma; *rays* = 10 depth rays over +-45 deg, 25 m range, every 3 s while moving,
  Gaussian noise 2 / 1 / 0.5 m, 30 % see-through (a fence, a gap: no reading of the wall behind), one-sided against
  the outline (a short ray is consistent with anything; only "free space where the outline says wall" is evidence);
  *full interior* = the same rays against the complete truth raster incl. clutter (an upper bound no map file has);
  *sightings* = a generator seen at a distance: bearing 10 deg, log-range 0.25 (about 20-25 %), 80 % true / 20 %
  false; *blocked* = "a key held into a wall" with 30 % of blocks at the outer wall (ASSUMPTION: research 2026-12-14
  says ~80 % are against things not in the map); *spawn prior* = 6 spawn spots, sigma 4 m, right in 70 % of trials;
  *compass mod 90* = heading known modulo 90 deg (an outline wall seen square), *compass 360* = absolute heading;
  *unique landmarks* (K rows) = two fixed, unique structures (main building, shack) at simulator-drawn places >= 25 m
  apart, listed with sigma 3 m; seen at 3-40 m inside the +-45 deg view (a low obstacle hides them 30 % of the time),
  one reading per landmark at most every 5 s with probability 0.3 per s, bearing 10 deg, log-range 0.25, 90 % true
  (median 6 readings per 4-minute run; 4 runs in 100 never see one); K6 lists each 10 m from where it stands.
- **Unique** = >= 0.9 of the posterior inside a 5 m disc. **Wrong** = that disc's centre > 10 m from the truth.
  **Bits** = log2(walkable cells) - entropy of the xy marginal. Thompson has 9728 m2 walkable = 11.2 bits to one 2 m
  cell; a 5 m disc is ~7 bits, and "unique" (0.9 of the mass in it) was reached at 6-8 bits in the runs. 100 seeds
  per row (seeds 20000-20099, the same routes for every row), 240 s per run. Intervals are Wilson 95 %.

### 2.1 Bits per event

One repair matched against a 14-place list (median over 20 seeds, entropy 11.2-11.5 bits before):
| map | sigma 2 m | sigma 5 m | sigma 10 m |
|---|---|---|---|
| Thompson House | 3.11 | 1.05 | 0.28 |
| Azarov's Resting Place | 3.31 | 1.22 | 0.34 |
| Badham Preschool | 3.06 | 1.02 | 0.26 |

So a checkpoint is worth log2(places / overlap): about 3 bits at sigma 2 m, 1 bit at 5 m, nothing at 10 m. A unique
pose needs ~7 bits, and successive checkpoints do not add fully (each one is ambiguous among the same places).
**Three precise checkpoints are the minimum, and they come at one per 60-80 s** - so a lock from spots alone arrives
at 3-4 minutes, never at 90 s. Other sources per 90 s of the "today" route (from the rows below):
outline alone ~0 bits, rays 1 m vs outline ~1.3, a spawn prior ~0.2, rays vs a full interior map ~9.

### 2.2 Time to a unique pose, and how often it is wrong (Thompson House, 100 seeds per row)

`uv run python tools/study_observability.py --maps thompson_house --rows <rows> --seeds 100 --duration 240 --out <scratch>`
(rows in four batches; the same seeds and routes in every batch). "never" = fewer than half the runs became unique.

| row | evidence | n | unique by 90 s / by 240 s | median time to unique | correct unique by 90 s | first unique WRONG (of unique runs) | runs ever unique-and-wrong | bits 30 / 60 / 90 / 180 s |
|---|---|---|---|---|---|---|---|---|
| R0 | outline only, heading today (jumps + 5 % turn offset) | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 0.0 / 0.0 / 0.0 / 0.1 |
| R3 | outline only, heading 1 deg/min, perfect speed (symmetry floor) | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | -0.0 / 0.0 / 0.0 / 0.2 |
| R4 | outline + blocked knowledge, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 0.0 / 0.0 / 0.0 / 0.1 |
| R5 | outline + spots sigma 10 m, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 0.4 / 0.4 / 0.5 / 0.5 |
| R6 | outline + spots sigma 5 m, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 1.1 / 1.1 / 1.2 / 1.4 |
| R7 | outline + spots sigma 2 m, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 2.8 / 2.8 / 3.1 / 3.5 |
| R9 | outline + rays 1 m noise, heading today | 100 | 1 / 2 | never (< half) | 1 | 0 / 2 | 0 (0-4 %) | 1.0 / 1.2 / 1.3 / 1.5 |
| R10 | outline + rays 0.5 m noise, heading today | 100 | 2 / 3 | never (< half) | 1 | 1 / 3 | 1 (0-5 %) | 1.1 / 1.2 / 1.4 / 1.6 |
| R11 | outline + rays 1 m vs FULL interior map (upper bound) | 100 | 97 / 100 | 6 s | 97 | 0 / 100 | 6 (3-12 %) | 8.8 / 8.6 / 9.1 / 9.2 |
| R14 | outline + rays 1 m, OPAQUE walls (see-through 0.05) | 100 | 1 / 5 | never (< half) | 1 | 0 / 5 | 0 (0-4 %) | 1.3 / 1.4 / 1.7 / 2.1 |
| R12 | outline + spots 5 m + sightings, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 1.4 / 1.4 / 1.8 / 2.2 |
| R13 | outline + spawn prior, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 0.3 / 0.2 / 0.1 / 0.2 |
| C1 | heading 5 + spots 5 m | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 1.1 / 1.1 / 1.2 / 1.7 |
| C2 | heading 5 + spots 2 m | 100 | 0 / 19 | never (< half) | 0 | 1 / 19 | 1 (0-5 %) | 2.8 / 2.8 / 3.2 / 4.4 |
| C3 | heading 5 + spots 5 m + blocked + sightings | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 1.4 / 1.5 / 1.9 / 3.0 |
| C4 | heading 5 + spots 2 m + blocked + sightings + rays 1 m | 100 | 33 / 94 | 120 s | 32 | 1 / 94 | 2 (1-7 %) | 4.2 / 4.4 / 6.1 / 7.6 |
| C6 | heading 5 + spots 2 m + spawn prior | 100 | 0 / 32 | never (< half) | 0 | 1 / 32 | 1 (0-5 %) | 3.0 / 3.1 / 3.6 / 4.9 |
| M1 | MIS-SPECIFIED: heading 5 + spots 2 m, 30 % of generators 16 m off their spot | 100 | 0 / 8 | never (< half) | 0 | 2 / 8 | 2 (1-7 %) | 2.9 / 2.9 / 3.3 / 4.2 |
| M2 | MIS-SPECIFIED: heading today + spots 2 m, 30 % moved 16 m | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 2.9 / 2.9 / 3.2 / 3.6 |
| C8 | heading 5 + spots 2 m + rays 1 m (C4 without blocked / sightings) | 100 | 20 / 82 | 152 s | 19 | 2 / 82 | 3 (1-8 %) | 3.7 / 3.9 / 4.9 / 7.0 |
| C9 | heading today + spots 2 m + rays 1 m | 100 | 9 / 63 | 210 s | 9 | 1 / 63 | 1 (0-5 %) | 3.7 / 3.7 / 4.5 / 5.7 |
| C10 | heading 5 + spots 5 m + rays 1 m | 100 | 4 / 36 | never (< half) | 4 | 0 / 36 | 1 (0-5 %) | 2.0 / 2.1 / 2.5 / 4.2 |
| M3 | MIS-SPECIFIED: C8 with 30 % of generators 16 m off their spot | 100 | 13 / 58 | 210 s | 12 | 5 / 58 | 7 (3-14 %) | 3.8 / 4.0 / 4.6 / 5.7 |
| H8 | compass mod 90 + heading 1 + spots 2 m + rays 1 m | 100 | 29 / 94 | 124 s | 29 | 1 / 94 | 3 (1-8 %) | 4.0 / 4.7 / 6.1 / 7.6 |
| P1 | PUBLISHED-quality list (4 true of 14 places, sigma 10 m, + 4 false), honest trust 0.3, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 0.1 / 0.1 / 0.1 / 0.2 |
| P2 | PUBLISHED-quality list, TRUSTED like a real list (0.95), heading 5 | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 0.7 / 0.6 / 0.7 / 1.1 |
| P3 | PUBLISHED-quality list, honest trust 0.3, compass 90 + heading 1 + spawn prior | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 0.7 / 0.7 / 0.9 / 1.3 |
| K1 | outline + 2 unique landmarks sighted (sigma 3 m), heading today | 100 | 2 / 9 | never (< half) | 2 | 0 / 9 | 0 (0-4 %) | 0.1 / 0.6 / 1.3 / 2.8 |
| K2 | heading 5 + landmarks 3 m + spots 5 m (slot-level) | 100 | 6 / 37 | never (< half) | 6 | 0 / 37 | 0 (0-4 %) | 1.3 / 1.7 / 2.7 / 4.8 |
| K3 | heading today + landmarks 3 m + spots 5 m + spawn prior | 100 | 6 / 29 | never (< half) | 6 | 0 / 29 | 0 (0-4 %) | 1.6 / 2.1 / 2.8 / 3.9 |
| K4 | compass mod 90 + heading 1 + landmarks 3 m + spots 5 m | 100 | 9 / 56 | 220 s | 8 | 2 / 56 | 2 (1-7 %) | 1.3 / 2.1 / 3.7 / 5.8 |
| K5 | heading 5 + landmarks 3 m + spots 5 m + blocked + sightings + rays 1 m | 100 | 29 / 86 | 139 s | 29 | 1 / 86 | 3 (1-8 %) | 3.0 / 4.3 / 5.6 / 6.7 |
| K6 | MIS-SPECIFIED: K2 with each landmark 10 m from its listed place (believed 3 m) | 100 | 6 / 27 | never (< half) | 2 | 9 / 27 | 14 (9-22 %) | 1.2 / 1.6 / 2.4 / 4.8 |
| H1 | compass mod 90 + heading 1 deg/min, outline only | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 0.0 / 0.0 / 0.1 / 0.5 |
| H2 | compass mod 90 + heading 1 + spots 2 m | 100 | 0 / 61 | 222 s | 0 | 2 / 61 | 2 (1-7 %) | 2.8 / 2.8 / 4.1 / 5.8 |
| H3 | compass mod 90 + heading 1 + spots 5 m | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 1.1 / 1.1 / 1.5 / 2.5 |
| H4 | compass mod 90 + heading 1 + spots 2 m + spawn prior | 100 | 4 / 74 | 194 s | 4 | 3 / 74 | 3 (1-8 %) | 3.4 / 3.5 / 4.9 / 6.6 |
| H6 | MIS-SPECIFIED: compass 90 + spots 2 m, 30 % moved 16 m | 100 | 0 / 33 | never (< half) | 0 | 9 / 33 | 10 (6-17 %) | 2.9 / 2.9 / 4.1 / 5.0 |
| H7 | compass 360 (absolute) + heading 1 + spots 5 m | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 1.6 / 1.8 / 2.8 / 4.1 |

### 2.3 Symmetric outlines (Azarov 180 deg, Badham 90 deg; 100 seeds per row)

Outline self-overlap (IoU of the walkable area with itself rotated about its centre; 1.0 = indistinguishable):
| map | 90 deg | 180 deg | 270 deg |
|---|---|---|---|
| Thompson House | 0.73 | 0.65 | 0.73 |
| Azarov's Resting Place | 0.38 | **1.00** | 0.38 |
| Badham Preschool | **1.00** | **1.00** | **1.00** |
| Mother's Dwelling | 0.73 | 0.90 | 0.73 |
| Shelter Woods | 0.87 | 0.87 | 0.87 |
| Coal Tower | 0.61 | 0.89 | 0.61 |
| Ormond Lake Mine | 0.89 | 0.83 | 0.89 |

**Azarov's Resting Place**

| row | evidence | n | unique by 90 s / by 240 s | median time to unique | correct unique by 90 s | first unique WRONG (of unique runs) | runs ever unique-and-wrong | bits 30 / 60 / 90 / 180 s |
|---|---|---|---|---|---|---|---|---|
| R0 | outline only, heading today (jumps + 5 % turn offset) | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | -0.0 / -0.0 / -0.0 / 0.1 |
| R7 | outline + spots sigma 2 m, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 2.9 / 2.9 / 3.4 / 4.0 |
| R11 | outline + rays 1 m vs FULL interior map (upper bound) | 100 | 97 / 100 | 6 s | 97 | 0 / 100 | 4 (2-10 %) | 9.4 / 9.0 / 9.8 / 9.5 |
| C4 | heading 5 + spots 2 m + blocked + sightings + rays 1 m | 100 | 44 / 97 | 96 s | 43 | 1 / 97 | 2 (1-7 %) | 4.6 / 4.9 / 7.3 / 8.0 |
| H2 | compass mod 90 + heading 1 + spots 2 m | 100 | 1 / 73 | 200 s | 1 | 3 / 73 | 3 (1-8 %) | 3.0 / 2.9 / 4.4 / 6.6 |
| H4 | compass mod 90 + heading 1 + spots 2 m + spawn prior | 100 | 6 / 75 | 180 s | 6 | 1 / 75 | 1 (0-5 %) | 3.7 / 3.6 / 5.4 / 7.0 |
| H6 | MIS-SPECIFIED: compass 90 + spots 2 m, 30 % moved 16 m | 100 | 1 / 38 | never (< half) | 1 | 11 / 38 | 11 (6-19 %) | 3.1 / 3.0 / 4.5 / 5.7 |

**Badham Preschool**

| row | evidence | n | unique by 90 s / by 240 s | median time to unique | correct unique by 90 s | first unique WRONG (of unique runs) | runs ever unique-and-wrong | bits 30 / 60 / 90 / 180 s |
|---|---|---|---|---|---|---|---|---|
| R0 | outline only, heading today (jumps + 5 % turn offset) | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | -0.0 / -0.0 / -0.0 / 0.0 |
| R7 | outline + spots sigma 2 m, heading today | 100 | 0 / 0 | never (< half) | 0 | 0 / 0 | 0 (0-4 %) | 2.7 / 2.7 / 3.0 / 3.4 |
| R11 | outline + rays 1 m vs FULL interior map (upper bound) | 100 | 99 / 100 | 6 s | 99 | 0 / 100 | 2 (1-7 %) | 9.1 / 8.9 / 9.4 / 9.1 |
| C4 | heading 5 + spots 2 m + blocked + sightings + rays 1 m | 100 | 31 / 94 | 130 s | 31 | 1 / 94 | 1 (0-5 %) | 4.2 / 4.4 / 5.6 / 7.5 |
| H2 | compass mod 90 + heading 1 + spots 2 m | 100 | 0 / 62 | 220 s | 0 | 0 / 62 | 0 (0-4 %) | 2.7 / 2.7 / 3.9 / 5.7 |
| H4 | compass mod 90 + heading 1 + spots 2 m + spawn prior | 100 | 0 / 70 | 188 s | 0 | 1 / 70 | 1 (0-5 %) | 3.3 / 3.2 / 4.9 / 6.4 |
| H6 | MIS-SPECIFIED: compass 90 + spots 2 m, 30 % moved 16 m | 100 | 0 / 25 | never (< half) | 0 | 4 / 25 | 4 (2-10 %) | 2.8 / 2.8 / 4.0 / 4.9 |

Two findings. (a) **The symmetry floor is not the binding limit at these horizons**: the outline gives ~0 bits in 4
minutes on the asymmetric Thompson as on the symmetric Badham (row R0 on all three; on Thompson R3 adds 1 deg/min
heading and perfect speed: still 0.2 bits). A rectangle-ish outline constrains only routes that touch it, and survivors walk between generators, not
along walls. (b) **A spot list breaks the outline's symmetry** (the simulated lists are asymmetric by construction):
Azarov and Badham do as well as Thompson in every spot row (C4 correct by 90 s: Azarov 43 %, Badham 31 %, Thompson
32 %). A REAL list breaks it only if the spots themselves are
not symmetric - a list learned from wrongly placed trials is (section 2.6).

### 2.4 Revisits

Opportunities in the truth routes (back within 2.5 m of an earlier point, >= 30 s and >= 30 m of route later): **0.11 per run within 90
s, 0.54 within 240 s** on Thompson (Azarov 0.10 / 0.67, Badham 0.07 / 0.44). A revisit carries no absolute bits (it
is invariant to where the whole route sits); it only removes drift between two moments. In the first 90 s there is
nothing to recognise.

### 2.5 The 90-second question

**No combination of evidence a survivor has reaches a correct unique pose within 90 s in most trials - not even
for the ideal observer.** Correct unique by 90 s, best rows first (100 seeds each; Thompson unless noted):
| row | evidence | correct unique by 90 s | unique by 240 s (median time) | first unique wrong |
|---|---|---|---|---|
| R11 | rays vs a FULL interior map (does not exist: tiles are random) | 97 % (Azarov 97, Badham 99) | 100 (6 s) | 0 / 100 |
| C4 | heading 5 + spots **2 m** + blocked + sightings + rays 1 m | 32 % (Azarov 43, Badham 31) | 94 (120 s) | 1 / 94 |
| H8 | compass mod 90 + heading 1 + spots 2 m + rays 1 m | 29 % | 94 (124 s) | 1 / 94 |
| K5 | heading 5 + **unique landmarks** 3 m + spots **5 m** + blocked + sightings + rays 1 m | 29 % | 86 (139 s) | 1 / 86 |
| C8 | heading 5 + spots 2 m + rays 1 m | 19 % | 82 (152 s) | 2 / 82 |
| C9 | heading today + spots 2 m + rays 1 m | 9 % | 63 (210 s) | 1 / 63 |
| K4 | compass mod 90 + heading 1 + landmarks + spots 5 m | 8 % | 56 (220 s) | 2 / 56 |
| K2 | heading 5 + landmarks + spots 5 m | 6 % | 37 (-) | 0 / 37 |
| C10 | heading 5 + spots 5 m + rays 1 m | 4 % | 36 (-) | 0 / 36 |
| H4 | compass 90 + heading 1 + spots 2 m + spawn prior | 4 % (Azarov 6, Badham 0) | 74 (194 s) | 3 / 74 |
| all others | incl. every outline-only, sigma 10 m, published-quality and spawn-only row | 0-2 % | | |

The ~7 bits of a unique pose do not fit into 90 s because a survivor touches ~2 generators in that time and each is
worth 1-3 bits; the other sources add 1-2 bits per minute. **A realistic target is a correct unique pose in about half of the
trials by 2-2.5 minutes** (K5 median 139 s, C4 96-130 s), and an honest "area" until then.

**The improvements that matter (paired rows, same seeds):**
1. **Recognising the unique fixed structures (main building, shack) with VERIFIED positions.** K5 vs C10 (identical
   but for the landmarks): correct by 90 s 4 % -> 29 %, unique by 240 s 36 -> 86; K2 vs C1 (no rays): 0 % -> 6 % by 90 s, never unique -> 37 unique by 4 min. This is the only
   way found to reach the C4 level without sigma-2 generator lists (which random tiles rule out, section 3). The
   catch is row K6: the same evidence with each landmark 10 m from its listed place gives **9 of 27 first locks
   wrong** (14 runs ever wrong) - the positions must be measured (section 4), not taken from the diagrams.
2. **Heading at ~5 deg/min (or mod-90 compass + 1 deg/min)** instead of today's jumps: C8 vs C9: 9 % -> 19 % by 90 s,
   63 -> 82 unique; H8 (compass) 29 %. Heading alone does nothing (outline rows R0, R3, H1: <= 0.5 bits in 3 minutes).
3. **Depth rays + blocked knowledge + generator sightings, together with a spot list**: C2 (spots 2 m alone) 0 % by
   90 s, 19 unique by 240 s; + rays (C8) 19 % / 82; + blocked + sightings (C4) 32 % / 94. Rays against the outline
   alone are worth ~1.3 bits in 90 s (R9) - they pay only as a second witness at a checkpoint. With sigma-5 spots the same extras alone do not make a pose unique within 4 minutes (C1, C3, H3: 0 of 100
   each) - at slot-level spots the landmarks are what carries the lock.

**What adds almost nothing on its own:** a better heading on the outline alone (R0, R3: ~0 bits in 4 min); a spawn prior (R13: 0.1-0.3
bits; C6 vs C2: 0 % -> 0 % by 90 s); revisits (0.1 per 90 s, no absolute bits); an absolute compass with sigma-5 spots
(H7: never unique); a published-quality list (P1-P3: 0.1-1.3 bits after 3 minutes, never unique, trusted or not);
sigma-10 lists (R5: 0.5 bits); blocked knowledge alone (R4: 0.0 bits - it cleans dead reckoning, it does not place you); a mod-90 compass on the
  outline alone (H1: 0.5 bits in 3 minutes).

### 2.6 Learning spots from play (the coordinator's question)

`uv run python tools/study_observability.py --learn-spots --maps thompson_house --seeds 100 --seed0 30000` (MEASURED,
Thompson House outline only, 100 repetitions x 20 trials per cell; the Azarov run was stopped for time). Model:
generator places = N fixed points (14 or 24, >= 12 m apart); per trial 7 of them spawn and the player repairs 4; each
placed trial puts its stops on the map with 3 m noise if the placement is right, and with probability p the whole
trial is placed WRONG - either "random" (an arbitrary rotation + 15 m shift: errors that do not repeat) or "twin"
(the outline's own 180 deg alternative: the SAME wrong answer every time - what a symmetric or near-symmetric outline
produces; round 5's first marked Thompson trial still fit four ways). A spot = stops of >= 2 trials within 5 m.
Score = expected log2 likelihood ratio of a repair AT A TRUE PLACE against the learned list (an honest mixture with
"not on the list"); a perfect list of all places scores **6.65 bits (N 14) / 5.88 (N 24)** on this scale (it is
not the filter's bits of section 2.1: it is taken at the exact place). "Twin" = the same score at the true place's
180 deg twin: when it equals the first, the list cannot tell the map from its mirror; when it is larger, the list
points to the WRONG side.

| N places | error | p wrong | score after 5 / 10 / 20 placed trials | twin score after 20 | false spots after 20 |
|---|---|---|---|---|---|
| 14 | - | 0.0 | 0.98 / 3.38 / 5.65 | 1.09 | 13 % |
| 14 | random | 0.3 | 0.59 / 2.06 / 5.10 | 1.12 | 22 % |
| 14 | random | 0.5 | 0.36 / 1.29 / 4.32 | 1.10 | 31 % |
| 14 | random | 0.7 | 0.24 / 0.77 / 3.06 | 0.98 | 48 % |
| 14 | twin | 0.3 | 0.65 / 2.27 / 4.91 | 2.60 | 32 % |
| 14 | twin | 0.5 | 0.39 / 1.58 / 3.91 | **4.03** | 52 % |
| 14 | twin | 0.7 | 0.26 / 1.00 / 2.58 | **4.89** | 71 % |
| 24 | - | 0.0 | 0.31 / 1.04 / 3.81 | 1.15 | 10 % |
| 24 | random | 0.5 | 0.12 / 0.45 / 1.74 | 0.57 | 29 % |
| 24 | twin | 0.5 | 0.15 / 0.52 / 2.22 | **2.17** | 46 % |
| 24 | twin | 0.7 | 0.10 / 0.37 / 1.60 | **2.80** | 66 % |
(N 24 random 0.3 / 0.7: 2.41 / 1.11 after 20; twin 0.3: 2.76 vs twin 1.56.)

What it means (numbers MEASURED, conclusions GUESS):
- **How many trials until a list helps.** A place becomes a spot only after two correct visits; with 4 repairs per
  trial that is ~2N / (4 (1 - p)) trials per map: 7 trials (N 14, all placements right), 14 (p 0.5), 24 (N 24, p 0.5).
  The measured curve agrees: half of the perfect score after ~10 placed trials (N 14, p 0), ~15 (p 0.5), ~20 (p 0.7);
  N 24 needs ~20 trials at p 0. Maps arrive at random from 47, so that is 10-20 PLACED trials per map, ~500-900 in
  all - and every one of them needs a placement the owner can make.
- **Random errors wash out; systematic ones do not.** With "random" wrong placements the list still converges (the
  wrong stops rarely agree with each other; the false-spot share grows, the twin score stays at its 1.1 baseline).
  With "twin" errors at p >= 0.5 the learned list is SYMMETRIC (p 0.5: 3.91 vs 4.03) or points to the wrong side (p
  0.7: 2.58 vs 4.89) - and more trials make it surer, not righter: the error is the same every time.
- **The owner's placements** agree between trials no better than chance on 3 of 5 maps. If a placement is right with
  probability 1 - p, two of them agree about (1 - p)^2 of the time plus chance: "at chance" means p is large on those
  maps, and the errors of a hand placement on a near-symmetric outline are the twin kind. **On those maps a list
  learned from the owner's placements can never reach a correct lock: it converges to the mirror, or to a symmetric
  list that no estimator can break.** Only placements that come with ground truth (section 4: the corner protocol;
  or the unique main building / shack seen in the trial) can teach a map.
- And the model above is the OPTIMISTIC one: it assumes N fixed generator places. If generators stand on random
  tiles in fixed slots (section 3), there are no fixed places to learn - stops of one slot spread over the tile
  variants and rotations, and the learned list converges to slot-level sigma (~5 m, ~1 bit per repair at best).

### 2.7 Corner presses, LIVE (coordinator's follow-up)

The player walks to the outer wall and presses F8 standing in each outline corner reached (consecutive corners, one
direction). Filter evidence per press: "in some corner of the outline" (all polygon corners, inset 1.5 m; sigma 1.5 m,
row Q4w 3 m; the filter allows 10 % false presses in every row); rows QH: the legs between presses follow the wall
(evidence "within ~1.5 m of the outline" every 2 s). Errors: E1 10 % of presses not at a corner (pressed >= 5 m from
any corner), E2 the filter's outline has an 8 x 8 m notch at one long edge (one 8 m wall segment wrong), E3 turn rate
off by 10 % (every 360 deg look-around then costs 36 deg), E4 all three. After the presses the player plays
generators with no further evidence. 100 routes per map, FRESH seeds 50000-50099 (the rows were debugged on 20000-
20002), 120 s each, ideal observer. "Reached" = a correct unique pose (0.9 of the mass in 5 m, centre <= 10 m from
the truth) at some moment before t; "held" = still unique and correct AT t.
`uv run python tools/study_observability.py --maps <map> --rows Q1,Q2,Q3,Q4,Q4w,Q4h,QH2,QH4,QH4h,QL4,E1,E2,E3,E4
--seeds 100 --seed0 50000 --duration 120`

**azarovs_resting_place** (100 routes, seeds 50000+)

| row | last press (median) | correct unique reached by 60 / 90 / 120 s | held at 60 / 90 / 120 s | first unique WRONG | runs ever unique-and-wrong (longest episode) |
|---|---|---|---|---|---|
| Q2 | 14 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| Q3 | 21 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| Q4 | 31 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| QH2 | 14 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| QH4 | 31 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| QH4h | 31 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| QL4 | 31 s | 43 / 46 / 46 | 15 / 11 / 5 | 0 | 0 (0 s) |
| E4 | 30 s | 4 / 4 / 4 | 0 / 0 / 0 | 10 | 10 (16 s) |

**badham_preschool** (100 routes, seeds 50000+)

| row | last press (median) | correct unique reached by 60 / 90 / 120 s | held at 60 / 90 / 120 s | first unique WRONG | runs ever unique-and-wrong (longest episode) |
|---|---|---|---|---|---|
| Q2 | 41 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| Q3 | 66 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| Q4 | 90 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| QH2 | 41 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| QH4 | 90 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| QH4h | 90 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| QL4 | 90 s | 42 / 66 / 73 | 21 / 33 / 18 | 0 | 3 (12 s) |
| E4 | 88 s | 2 / 18 / 21 | 0 / 4 / 2 | 40 | 42 (43 s) |

**garden_of_joy** (100 routes, seeds 50000+)

| row | last press (median) | correct unique reached by 60 / 90 / 120 s | held at 60 / 90 / 120 s | first unique WRONG | runs ever unique-and-wrong (longest episode) |
|---|---|---|---|---|---|
| Q2 | 40 s | 4 / 4 / 4 | 0 / 0 / 0 | 1 | 1 (2 s) |
| Q3 | 54 s | 42 / 47 / 47 | 2 / 1 / 1 | 2 | 3 (4 s) |
| Q4 | 61 s | 51 / 80 / 82 | 18 / 8 / 3 | 2 | 3 (3 s) |
| QH2 | 40 s | 48 / 48 / 48 | 7 / 3 / 0 | 3 | 3 (50 s) |
| QH4 | 61 s | 76 / 99 / 99 | 44 / 22 / 6 | 6 | 13 (19 s) |
| QH4h | 61 s | 86 / 99 / 99 | 68 / 57 / 33 | 7 | 15 (25 s) |
| QL4 | 61 s | 93 / 99 / 99 | 52 / 27 / 12 | 3 | 14 (19 s) |
| E4 | 60 s | 65 / 90 / 90 | 28 / 15 / 2 | 19 | 27 (12 s) |

**thompson_house** (100 routes, seeds 50000+)

| row | last press (median) | correct unique reached by 60 / 90 / 120 s | held at 60 / 90 / 120 s | first unique WRONG | runs ever unique-and-wrong (longest episode) |
|---|---|---|---|---|---|
| Q1 | 10 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| Q2 | 22 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| Q3 | 33 s | 42 / 42 / 42 | 5 / 3 / 0 | 0 | 0 (0 s) |
| Q4 | 48 s | 77 / 78 / 78 | 8 / 3 / 1 | 0 | 1 (3 s) |
| Q4w | 48 s | 46 / 47 / 47 | 3 / 1 / 0 | 0 | 0 (0 s) |
| Q4h | 48 s | 87 / 90 / 91 | 53 / 32 / 6 | 0 | 0 (0 s) |
| QH2 | 22 s | 36 / 36 / 36 | 5 / 0 / 0 | 0 | 0 (0 s) |
| QH4 | 48 s | 100 / 100 / 100 | 30 / 9 / 3 | 0 | 4 (3 s) |
| QH4h | 48 s | 100 / 100 / 100 | 74 / 45 / 13 | 1 | 6 (5 s) |
| QL4 | 48 s | 100 / 100 / 100 | 32 / 14 / 8 | 0 | 4 (3 s) |
| E1 | 47 s | 98 / 98 / 98 | 28 / 9 / 3 | 4 | 8 (2 s) |
| E2 | 48 s | 100 / 100 / 100 | 28 / 9 / 3 | 2 | 7 (2 s) |
| E3 | 48 s | 98 / 98 / 98 | 28 / 11 / 2 | 3 | 8 (12 s) |
| E4 | 47 s | 94 / 94 / 94 | 24 / 10 / 2 | 6 | 14 (37 s) |

**wreckers_yard** (100 routes, seeds 50000+)

| row | last press (median) | correct unique reached by 60 / 90 / 120 s | held at 60 / 90 / 120 s | first unique WRONG | runs ever unique-and-wrong (longest episode) |
|---|---|---|---|---|---|
| Q2 | 17 s | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 (0 s) |
| Q3 | 26 s | 1 / 1 / 1 | 0 / 0 / 0 | 0 | 0 (0 s) |
| Q4 | 34 s | 32 / 32 / 32 | 4 / 2 / 0 | 0 | 0 (0 s) |
| QH2 | 17 s | 20 / 20 / 20 | 3 / 0 / 0 | 0 | 1 (1 s) |
| QH4 | 34 s | 70 / 70 / 70 | 9 / 5 / 0 | 0 | 2 (2 s) |
| QH4h | 34 s | 71 / 71 / 71 | 31 / 21 / 6 | 0 | 3 (44 s) |
| QL4 | 34 s | 79 / 81 / 82 | 19 / 18 / 5 | 1 | 4 (1 s) |
| E4 | 33 s | 57 / 57 / 57 | 3 / 2 / 0 | 12 | 15 (60 s) |

(Thompson ran all 14 rows; the other four maps ran 8 rows for time. Wrecker's Yard: 16 corners; Garden of Joy: a
near-rectangle with one step; Azarov exactly 180-degree symmetric; Badham a square.)

What it means (numbers MEASURED in simulation, conclusions GUESS):
- **Corners give a correct FIX fast, on outlines without a symmetric twin**: 4 corners with the legs along the wall
  (QH4) reach a correct unique pose by 60 s in 100 % of Thompson routes (last press at a median of 48 s), 70 % on
  Wrecker's Yard, 76 % on Garden of Joy (99 % by 90 s). 2 corners are not enough anywhere (0-48 %); 3 corners help on
  Thompson only with luck (42 %). Walking along the wall between presses matters as much as the presses (Q4 -> QH4:
  77 -> 100 % on Thompson, 32 -> 70 % on Wrecker's Yard). Sigma 3 m instead of 1.5 m halves it (Q4w 46 %).
- **The fix is not HELD**: the player leaves the wall for a generator and nothing replaces the evidence; with
  today's heading only 30 % of Thompson runs are still unique at 60 s and 9 % at 90 s (heading 5 deg/min: 74 % / 45 %).
  The corner fix is a starting pose, not a lock for the trial - what it buys is that every generator touched in the
  next minute is placed in the TRUE frame (spots with ground truth, section 2.6), and the pane can honestly show a
  dot for ~30-60 s after the last press.
- **Symmetry leaves the twins open, completely**: Azarov (180 deg) and Badham (square) never become unique from
  corners, in any row. Only the landmark rows break them (QL4: Azarov 46 %, Badham 73 % by 120 s).
- **Errors turn the twins into WRONG locks**: with all three errors (E4), first locks are wrong in 10 of 14 unique
  runs on Azarov, 40 of 61 on Badham (a square: the notch in the filter's outline is the only asymmetry it sees, and
  it is false), 19 of 95 on Garden of Joy, 12 of 65 on Wrecker's Yard, 6 of 96 on Thompson. One wrong 8 m wall
  segment in the outline is enough to make a symmetric map lock on the wrong side. Near-symmetric outlines (Garden of
  Joy) produce wrong first locks even without errors (QH4: 6 first wrong, 13 runs ever wrong; episodes up to 19 s).
  On Thompson the single errors each cost a few wrong first locks (E1 4, E2 2, E3 3), all episodes short (<= 12 s).
- **Verdict**: corners are a cheap, honest START FIX on asymmetric outlines (about half of the maps by the symmetry
  table), worth a dot for a minute and true spots for the generators touched then; on symmetric outlines they must
  never confirm anything, and every map needs its outline checked before its corners are trusted (E2 / E4).

---------------------------------------------------------------------------------------------------------

## 3. Randomised layouts: what can be locked at all

What the sources say (READ, docs/research/2026-12-14/5_game_rules_as_evidence.md rows 1.1, 1.6, 1.7, C1 - wiki
Realms / Maze_Tiles / Patch 9.3.0): map variations are off in public matches since 8.6.0 (one layout FAMILY per
map); trial grounds are "semi-procedural": major tiles with large structures "tend to remain in the same location",
minor tiles "can be placed and rotated randomly"; maze tiles keep their general location but the iteration changes;
even main buildings move on some maps (9.3.0). Nothing published says whether a GENERATOR spot belongs to a fixed
anchor or to a tile that moves. Nobody in this repo has ever measured a generator spot twice (no map has two placed
trials).

The coordinator's reading of the published sources for this milestone (relayed to this lane; READ by the
coordinator, not re-checked here): **fixed per trial** - the outline, the main building and the shack (position;
possibly rotated), the tile CATEGORY of each slot; **random per trial** - which tile fills a slot, its rotation, and
where the exit gates sit on the outer wall. Published generator spot lists exist only as wiki sentences / tile
categories: 0-10 spots per map, sigma 4-16 m, and against 92 hand-placed stops they are hardly better than chance (17
within 8 m vs 13.3 expected, p 0.17). The owner's own hand placements of one map agree between trials no better than
chance on 3 of 5 maps.

What that does to the evidence (GUESS from the rule, numbers MEASURED in section 2):
- A generator stands on a RANDOM tile in a fixed slot. The best any list can say about it is the slot: a point
  uniform in a 16 m slot has a per-axis sigma of 16 / sqrt(12) = 4.6 m, and tile variants x rotations make it
  multi-modal on top. **The sigma 2 m rows are therefore out of reach for generators on any map whose generators live
  on minor tiles**; the sigma 5 m rows (R6, C1, C3, C10, K2-K6) are the ceiling. A checkpoint is then worth ~1 bit.
- The main building and the shack are the only objects that are both FIXED and UNIQUE (no association ambiguity:
  seeing "the shack" is not "one of 14 generator places"). Rows K1-K6 put them in.
- An exit gate says "on the outer wall", nothing more (the repo already treats it so).

**What is invariant, and therefore lockable, per trial:**
| frame | defined by | lockable? |
|---|---|---|
| A. the outline frame | the outer wall (8 m posts), exit gates (on the wall), fixed major tiles (if verified) | yes in principle - but the outline alone gives ~0 bits in 3 minutes (rows R0-R3) and is exactly symmetric on some maps (Azarov 180 deg, Badham 90 deg: section 2.3) |
| B1. the fixed-structure frame | main building, shack (fixed position, possibly rotated), slot categories | yes - the only unique fixed landmarks; but their positions in our map files are `fixed: false` diagram boxes until verified, and a box 10 m off is row K6 |
| B2. the random-tile frame | generators, pallets, tile walls (which tile, which rotation: random) | only to slot level (sigma ~5 m); a spot that moved one tile (16 m) with the list claiming 2 m is the M1 / M3 / H6 rows: **this is where wrong locks come from** |
| C. this trial's own frame | the generators found so far, dropped pallets, the route itself | always (it is relative): a local map, no placement claim |

**Proposed definition of "locked" for randomised maps (GUESS, to be benched):**
LOCKED = the pose in frame A is unique (>= 0.9 of the posterior inside 5 m and 20 deg) AND confirmed by evidence
that does NOT depend on the randomised layout (frames A and B1: outline, main building, shack), collected at least
10 m after the placement became heaviest (the existing `_hold` rule). Layout-dependent evidence (frame B2: listed
spots on random tiles, pallets, tile walls) may
CONFIRM a placement that layout-free evidence already leads with, never create one, and each such spot carries a
per-map "moved" probability learned from the trials that disagreed with it (start at 0.3 until two placed trials
agree). Frame-C state is shown always (trail + finds as an ego-centric local map, north = the first heading, no
outline drawn under it) - honest, useful ("where were the gens I touched"), and immune to a wrong placement. The
pane draws the published map under the local map only when LOCKED, and zooms in only then (the owner's wish).

**SLAM alternative (a per-trial map loosely attached to the published one).** A pose graph per trial: nodes every
few metres from dead reckoning, landmark nodes for every generator worked on (HUD), edges from revisits (place
recognition) and same-generator returns (closures, `turn_scale.py` already does the association), with the
heading-jump model as a robust (switchable) edge prior. Attachment to the published map = a multi-hypothesis
registration of that graph (outline containment + listed spots, all placements kept, `StartPoseGrid` is exactly
this) that the pane uses only when unique. What it buys: the local map stays right while the attachment is
ambiguous (frame C above), finds keep their relative geometry, and a later attachment re-places the whole trial at
once (the batch alignment does that offline already). What it does NOT buy: information. A local map is a
relative object; every bit about where it sits on the published map still has to come from frame-A / frame-B
evidence (section 2). And the local map itself is only as straight as the heading: at 15 deg/min the graph bends
~15 deg per minute between closures, and closures are rare (repo place recognition recall 8/45). GUESS: build the
per-trial graph for what the owner SEES (frame C), not as a localisation shortcut.

---------------------------------------------------------------------------------------------------------

## 4. Ground truth the owner can make ALONE

Sources (READ by this lane's research assistant): the game has an in-game tutorial with "single-player Tutorial Bot
Matches" since 5.0.0 (https://deadbydaylight.wiki.gg/wiki/Patch_5.0.0), and "Killer Bots are not yet available aside
of an AI-controlled The Trapper in the In-Game Tutorial matches" (https://deadbydaylight.wiki.gg/wiki/Bots). In
Custom Games survivor slots can be bots, the killer "must be a Player" (https://deadbydaylight.wiki.gg/wiki/Custom_Game,
Bots page: 6.4.0). Up to 5 Custom Game spectators can watch any player's perspective (same page, 9.0.0). No replay
system exists (director quoted 8 Aug 2026, READ https://www.pcgamesn.com/dead-by-daylight/dbd-ama-survivor-chat-wheel).
No item or mode shows a survivor's own position (the Map item shows pallet / window / generator auras only, READ
https://deadbydaylight.wiki.gg/wiki/Maps). UNREAD: which map the tutorial bot match uses, whether its layout is fixed,
and whether it runs offline (the wiki does not say). **Nobody in this repo has seen the tutorial bot match on screen:
step 0 below is one look, not a script.**

So no in-game source of TRUE positions exists. What exists is geometry the player can stand against:
- the outer wall, whose posts stand exactly 8 m apart (READ in the 2026-12-14 survey: wiki Distances), traced in the
  outlines at the wall centre on a 4 m vertex grid;
- outline CORNERS: a rectilinear outline has 4-24 of them; standing IN a corner fixes the position to ~1-2 m and the
  heading modulo 90 deg (the two walls), without any detector.

Why this is needed now: the owner's hand placements of one map agree between trials no better than chance on 3 of 5
maps (section 3), so they are not ground truth, and a list learned from them converges to the mirror on symmetric
outlines (section 2.6). Truth has to come from geometry the player touches, not from a placement after the fact.

**The cheapest experiment (owner alone, ~45 s per trial, no new code, no new key):**
0. One look (5 min): in Tutorials, is there a bot match against the AI Trapper, on which map, and is the map the same
   twice in a row (intro title, first frame)? If it is a fixed map, it is the best TEST RANGE there is: same layout
   every time, a killer that exists, no other humans. If not, use public matches (S9).
1. Learn mode on. At the start of the trial run straight to the nearest outer wall, then ALONG it (wall on one side)
   to the first corner; stand in the corner facing it for 3 s and press **F8** (`note`, exists); continue along the
   next wall to the next corner, F8 again; two to four corners. Count posts if you like - the route does it anyway.
2. Then play normally; press F9 on each generator as today.
Offline (a scratch tool, nothing live): the counted lengths and the left / right turn sequence between F8 corners are
matched against the outline's edge sequence (a 1-D problem with few solutions on asymmetric outlines; on Azarov and
Badham the symmetric twins stay - use other maps first). Each identified corner is a TRUE pose: position ~2 m,
heading mod 90 deg plus the corner's identity -> absolute. That gives, per trial and without any lock: (a) the true
start of the route, so every generator touched in the first minute gets a position to ~3-5 m (dead reckoning over
<= 60 m from a known pose) - the first real spot lists (section 2 says sigma <= 3 m is what counts); (b) a direct test
of "do generator spots move between trials" (question 3) once a map repeats; (c) the turn rate and speed scale along
walls of known length (S7 without a friend); (d) the outline error (`OUTLINE_ERR_M`, an assumption today); (e) a
held-out truth set for every bench: a false-LOCKED row on real footage, the thing the repo has never had.
Cost and risk: ~45 s of a public trial spent on walls (the owner already walks the wall first by habit); a wrong
corner identification is visible offline as a misfit and that trial is dropped. Fair play: nothing new is read or
shown; the marks are the owner's own key presses.

**The owner's instruction (four lines; replaces steps 1-2 above):**
1. At the start, run to the nearest OUTER wall or fence of the map (not a building, rock or tile wall) and keep it at your side.
2. Follow it in one direction; in each corner of it, stand right in the corner (touching both walls) and press F8.
3. Do three or four corners in a row without skipping one; if you are not sure it is the outer wall, do not press.
4. If the killer comes (heartbeat, chase), stop and play; the corners already pressed still count. Then F9 on generators as today.

**The offline fit** (`tools/corner_fit.py`, tests `tests/test_corner_fit.py`, synthetic trials only): input = the
dead-reckoned route in the odometry frame + the F8 times; it enumerates consecutive corner sequences (one press may
be "not a corner"), scores each leg's length ratio and heading offset (a drift / jump mixture between legs) and the
pinned route's excursion outside the outline (with a tolerance that grows away from the pinned corners), keeps every
distinct placement and calls the trial UNIQUE only at a likelihood ratio >= 20 over the runner-up; the true pose
track pins each leg at its two corners. MEASURED on synthetic trials (heading jump N(0, 15 deg) mid-route, scale
N(1, 8 %), 0.5 m noise, one false press in ten; 40 trials per cell, seed 60000):
| outline | 2 presses unique / wrong | 3 presses | 4 presses |
|---|---|---|---|
| Thompson House | 0 / 0 | 20 / 0 | 38 / 0 |
| Azarov (180 deg symmetric) | 0 / 0 | 0 / 0 | 0 / 0 |
| Badham (square) | 0 / 0 | 0 / 0 | 0 / 0 |
| Wrecker's Yard (16 corners) | 0 / 0 | 9 / **1** | 16 / 0 |
| Garden of Joy (near-rectangle with a step) | 0 / 0 | 28 / 0 | 39 / 0 |
**Done since: `--session <folder>`** (corner presses stay OUT of the live app; this is ground truth offline). Read only:
the session's events (map, trial span, own HUD status), the route from the knowledge folder's `trial_tracks` evidence if
it is there (else the same `track.integrate` on the recorded input), the turn rate the app would use (learned for the
session's settings, else the seed), the F8 notes inside the trial. Presses while downed / carried / hooked are
ignored, presses within 3 s merged, and a new leg set starts after every such stretch (the heading is lost there).
Per unique leg set it reports the true pose track over the pressed stretch and the errors nobody has measured yet: turn rate
(deg/count; the heading offset per leg regressed on the counts turned), speed scale (outline / route length), heading
drift per minute (residual offset between legs), the outline scale per leg, and the median corner error after re-integrating
with the measured rate and scale. One sentence on the console, the JSON at `--out` (refuses the user folder).
MEASURED end to end on synthetic session folders (recorder format; truth 0.110 deg/count, speed 0.95; integrated
at 0.100; two leg sets split by down / carry / hook with a 120 deg heading jump and no counts, a press while hooked, a
double press per set, one false press, heading noise 4 deg per leg; 12 sessions = 24 leg sets per map):
| map | unique / right / ambiguous | median corner error | measured turn rate |
|---|---|---|---|
| Thompson House | 21 / 21 / 3 | 0.8 m | 0.113 |
| Garden of Joy | 24 / 24 / 0 | 0.8 m | 0.111 |
| Wrecker's Yard | 8 / 8 / 16 | 0.6 m | 0.111 |
| Azarov | 0 / 0 / 24 | - | - |
| Badham | 0 / 0 / 24 | - | - |

**Which mapped maps are worth it** (the same fit on every `partial` outline; dead reckoning with heading jumps N(0, 15 deg) and
scale N(1, 8 %); 16 synthetic trials each with 3 and with 4 presses; unique / wrong. MEASURED on the outlines, which are
themselves `verified: false`). Long walls, few corners, no twin under rotation:
- Best (4 presses: 15-16 of 16 unique, 0 wrong): Lampkin Lane, Dead Dawg Saloon, Nostromo Wreckage, Gas Heaven, Pale Rose,
  Ormond Lake Mine, Grim Pantry (3 presses: 1 wrong of 11), Thompson House, Garden of Joy, Coal Tower, Mother's Dwelling.
- Good (13-14 of 16): Blood Lodge, Fractured Cowshed (3 presses: 1 wrong of 14), Fallen Refuge, Family Residence, Ironworks of Misery.
- Middling (9-12): Toba Landing, Rancid Abattoir, Dead Sands, Torment Creek, Disturbed Ward, Groaning Storehouse,
  Temple of Purgation (1 wrong of 11), Father Campbell's Chapel.
- Weak (5-7): Wrecker's Yard, Eyrie of Crows, Greenville Square, Shelter Woods, Freddy Fazbear's Pizza, The Game (also two floors).
- Useless (0 of 16, a twin under rotation or no long distinct wall): Badham Preschool, Shattered Square, Suffocation Pit,
  Midwich (squares), Azarov's Resting Place, Mount Ormond Resort, Sanctum of Wrath, Treatment Theatre, Wretched Shop, Rotten Fields.

A stronger variant that needs a fair-play decision first (not proposed for now): a Custom Game as the KILLER against
survivor bots shows every generator's aura to the killer (base kit, READ in the 2026-12-14 survey: wiki Generators) -
all seven spawned generators of that layout in one frame. It would measure spot lists fast, but it is killer-side
information turned into survivor-side map data; the fair-play reviewer must rule on it before anyone records it.

---------------------------------------------------------------------------------------------------------

## 5. Blunt: what will not work on this evidence

Ideas in the brief (docs/../BRIEF of M14, the owner's list) that will not deliver a LOCK on this evidence, and why.
"Will not" means: the information is not in the inputs, measured in section 2 or argued from the sources in section 1.

1. **"Try every detected generator against every expected generator place, with drift and slight bending, live and
   offline."** There is no list of expected generator places for any map (CLAUDE.md section 1: "No generator / gate /
   hook spots - they are learned from play"); the published lists are wiki sentences at chance level (section 3), and
   the P rows (a list of that quality) give 0.1-1.3 bits after 3 minutes and not one unique run in 300, trusted or not. With a list of sigma 10 m a repair is worth 0.3 bits, with 5 m
   1 bit (section 2.1); a unique pose needs ~7, and generators on random tiles cap any list near sigma 5 m. Bending makes it worse, not
   better: every bend is a degree of freedom that absorbs exactly the misfit that would reject a wrong placement, and
   identical generators make the association all-to-all (section 1.3). It is the right OFFLINE tool once a list with
   sigma <= 3 m exists, and it must keep every competing fit (the M rows show what one wrong list entry does).
2. **"A 3-D extruded map painted in as the player moves, from what the camera sees (surround view)."** A car's surround
   view knows where the car is and paints the 5 m around it; we do not know where the player is. A painted map in the
   PUBLISHED frame inherits the 10-25 deg/min heading loss (it smears) and every wrong placement (it paints the wrong
   place). As a per-trial ego-centric picture (frame C, section 3) it is honest and possibly nice - but it is not
   evidence: depth against an outline-only map is one-sided (rows R9 / R14 vs R11: the full-interior row is the only one
   where depth pays, and no such maps exist because tiles move).
3. **"Walls and depth understood; a key held into a wall is not movement."** Worth doing for dead reckoning (it removes
   2-6 m of false travel per push), but as POSITION evidence it is weak on outline maps: most blocks are against
   things that are not in the map (row R4, `q` = 0.3 of blocks at the outer wall, an assumption; docs/research/
   2026-12-14/3 table row 3: "~80 % of blocks").
4. **Pallets, vaults, tile walls recognised as landmarks.** Pallets are re-randomised per trial (9.3.0, READ in the
   2026-12-14 survey) and tiles are random in their slot - no absolute information, only revisits. The exception is
   the brief's own "shack / main building": fixed per trial (section 3) and UNIQUE. That one is NOT on this list - it
   is the best buy in section 2.5 - with two conditions: their positions in our files are `fixed: false` diagram
   boxes (a box 10 m off is row K6: 9 of 27 first locks wrong), and "possibly rotated" means the detector must say WHICH building,
   not which side of it.
5. **"Unlisted maps learned" / "how far until this map is good".** Learning needs placed trials; automatic placement
   has never fired on a real or simulated trial (round 6: 0/60). The map improves only through the owner's placements
   or a ground-truth protocol (section 4) - and the owner's placements of one map do not agree between trials better
   than chance on 3 of 5 maps (section 3), so they are not yet a teacher (section 2.6 for what a wrong-placement share
   does to a learned list). A "map quality" number is honest only if it is the expected bits per repair of its spot
   list (section 2.1) - and today that number is 0 for every map.
6. **Visual odometry for heading** helps only in combination: heading 5 or 1 deg/min with the outline alone is still
   ~0 bits (rows R0, R3). Its value appears only next to precise spots or a spawn prior (compare C2 / H2 with R7).
7. **Revisits / place recognition** give no absolute bits (placement-invariant); their only value is drift removal,
   and the repo's recogniser recalls 8/45 (0/14 after a minute). The truth routes of this study offer
   0.07-0.11 revisit opportunities in the first 90 s (section 2.4) - there is nothing to recognise yet.
8. **"Lock within 90 s".** In 90 s a survivor STARTS two generators (section 2.0: median 2 repairs begun by 90 s in
   the simulated routes, matching the real first-generator times of 14-50 s), each worth 1-3 bits. The ~7 bits of a
   unique pose are not in that window: the best realistic rows reach a correct unique pose by 90 s in 29-32 % of the
   trials (C4, H8, K5, section 2.5), the full-interior upper bound in 97 % (no such map exists). Target 2-2.5 minutes
   for half the trials, and say "area" honestly before that.

**Risks of looking good on the simulator only (this study included):**
- The generator spot lists, spawn spots and clutter here are drawn by the simulator: random, independent, with a
  KNOWN sigma. Real lists (if ever made) have unknown, correlated errors and moved tiles - the M rows show a 30 %
  moved share already turns "unique" into "wrong"; the real share is unknown.
- Heading: the "today" model (random walk 5 deg/min + N(0, 15 deg) jumps once per 40 s + a 5 % turn offset on the net
  counted yaw) is taken from docs/LOCALIZATION.md; carries, hooks, the intro fly-by, starved capture and HUD misreads
  are NOT simulated. Real trials will be worse than "today".
- The observer is IDEAL: it knows the true error model of every source. A real estimator does worse; a row that fails
  here fails everywhere, a row that passes here is only a candidate.
- Rays and sightings are geometric toys: a "depth ray" is the true distance + Gaussian noise with a see-through share
  of 0.3 (ASSUMPTION; 0.05 in R14 / R11 shows the sensitivity); sightings fire with a fixed probability. Monocular
  depth from a 15 fps orbit camera in fog is not this; generator detection in fog is not this.
- The landmark rows (K) draw the main building and the shack at random places >= 25 m apart. Real main buildings
  often stand near the middle of the map: a landmark at the centre of a 180-degree-symmetric outline tells the two
  twins apart only through the bearing at which it is seen (and the building's own shape, "possibly rotated"). The
  detection rate (0.3 per s within 40 m, in view) is an assumption; no detector exists. Row K6 (a box 10 m off) is
  the realistic case until the positions are measured.
- Paired seeds make rows comparable, not true: 100 seeds x 3 outlines say nothing about maps with floors (Midwich,
  The Game) or indoor maps.
- The bits measure is on 2 m cells of the xy marginal; heading bits are not counted (a unique xy with a wrong heading
  would still be caught by the "wrong" column only once the route moves on).
