# R-landmarks - can a map's own fixed buildings be recognised AS SUCH from the kept pictures? (lane m20/landmarks, 2026-12-17)

Question (lead's brief): the matchers note (`matchers.md`) found that no matcher tells a map from another map of its realm - the realm's
shared assets (the killer shack above all) match as strongly as a true revisit. The program needs ONE trustworthy sighting: "the player is
looking at THIS map's main building now". Offline research on the owner's kept pictures (`knowledge/evidence/trial_pictures`, copied to
the lane's scratch; the owner's folder was only read). Nothing is wired into the app.

Labels: MEASURED = counted by a script; EYE = I looked at contact sheets (scratch only, never in git); READ = a document / repository
file; GUESS = inference. No picture, descriptor or weight is in git.

STATUS: finished 2026-12-17 night. Verdict: NO-GO on every step; no learner was built (step 5 was conditional).

## 0. The answer
| step | what | result at 0 false, held out | bar (written before) | verdict |
|---|---|---|---|---|
| 1 | shared-asset filter from same-realm negatives (m18's RootSIFT / LoMa matches, MegaLoc bank of all 25 422 kept pictures) | 1-2 of 15 (one fold); the other fold never reaches 0 false; in-sample ceiling 3/31 RootSIFT, 6/31 LoMa | >= 6 of 31 held out | **NO-GO**, road closed |
| 2 | per-realm "which map" classifier on MegaLoc, nested split by trial; clusters seen in >= 2 trials = landmarks | classifier mostly learns LIGHT / ground cover: colour statistics alone name the map for 27 of 42 held-out trials, MegaLoc 30 of 42; confident pictures are grass, fog, red vegetation (EYE) | landmarks of structures, not light | **NO-GO** |
| 2b | distinctiveness from free negatives (no classifier) | 0 of 22 | - | **NO-GO** |
| 3 | sighting in a held-out trial of a map with >= 2 other trials | **3 of 22** (Disturbed Ward 2/6, Pale Rose 1/3; first at 24-31 s) at 0 of 49 same-realm (trial, map) and 0 of 78 cross-realm controls; EYE: 3 of the 4 sighting pictures are generic grass / reeds / forest, one a stone wall with a sign (repeated asset or the same wall: unsure). Shuffled labels: 0/22, 0/22, 0/22 | >= 11 of 22 at <= 1 false in 30 | **NO-GO** |
| 4 | metres | the only sighting between two placed trials is 75 m from its landmark picture's place; over 13 placed same-map trial pairs a higher MegaLoc cosine does NOT bring the two positions closer (cos 0.45-0.55: median 39-45 m, random pairing 44-45 m) | a region narrower than the control | **NO-GO** (nothing to measure; the basis does not hold) |
| 5 | learner `landmark_sightings` | not built | steps 2-4 hold | not started |

In one sentence: with 2-6 trials per map, nothing in the kept pictures lets a global descriptor - or a classifier on it - tell "this
map's own building" from "this realm's look"; the maps of a realm differ mostly in light and ground cover, and the true cross-trial returns
(MegaLoc cosine 0.4-0.55) sit BELOW the realm's shared assets (same-realm false pairs up to 0.73).

How many maps could be scored at all: 10 maps have >= 3 trials; 6 of them have a recorded sibling map in their realm (the same-realm control
needs one). Four maps (Underground Complex, Treatment Theatre, Mother's Dwelling, Trickster's Delusion) are the only recorded map of their realm:
nothing to tell them from, so no landmark by construction (the brief's control) - and no same-realm control for anything found there.
More matches per map: NOT estimable from these data. Disturbed Ward, with 5 other trials for every held-out one, is found in 2 of 6;
Father Campbell's (3 others) in 0 of 4; the trade-off (every second extra hit costs one false same-realm trial) did not improve with
more trials. The Learning page's forecast should NOT quote a landmark number.

## 1. Material (MEASURED unless said)
- Kept pictures: 78 trials, 25 422 pictures, 38 maps (inventory of the copied evidence, 2026-12-17 evening). Desktop trials (1920x1080,
  FOV 95) are 640x360; laptop trials (2560x1600, FOV 87) are 640x400 with the game's own 16:9 letterbox (20 rows top and bottom), cropped
  to the 16:9 trial box before anything is computed.
- Maps with 3 or more trials: Disturbed Ward 6, Father Campbell's 4, Mother's Dwelling 4, Blood Lodge 3, Pale Rose 3, Underground
  Complex 3, Treatment Theatre 3, Suffocation Pit 3, Trickster's Delusion 3, Freddy Fazbear's 3 (10 maps). Of these, 6 are in a realm
  with a second recorded map (Blood Lodge, Pale Rose, Disturbed Ward, Father Campbell's, Suffocation Pit, Freddy Fazbear's); Underground
  Complex, Treatment Theatre, Mother's Dwelling and Trickster's Delusion are the only recorded map of their realm.
- Model: MegaLoc (github.com/gmberton/MegaLoc, commit `5fe0dd6`; LICENSE file: MIT, "Copyright (c) 2024 Gabriele Berton, Carlo Masone",
  READ; weights `gberton/MegaLoc` on Hugging Face, model card metadata "License: mit", no licence text and no training data named on the
  card, READ 2026-12-17; file `model.safetensors` sha256 `d4f9f2bc...ffb4f8`, the copy m18 downloaded into `scratchpad/models/megaloc`).
  Torch only in the lane's scratch venv.

## 2. Step 1 - a shared-asset filter from free negatives
Stop rule (written before): fewer than 6 of 31 same-map trial pairs found at 0 false on the held-out fold (thresholds from the other fold)
= this road is closed.

Set: m18's experiment B unchanged (31 same-map trial pairs on 8 maps, 30 same-realm + 81 other different-map pairs, two folds split by
realm, the verified frame pairs of `scratchpad/m18/match/B/m`, read-only). A frame of trial X is "shared" when it matches a picture of a
trial of ANOTHER map of X's realm - never one of the two trials of the pair under test (else every same-realm null would be removed by
its own partner). Shared frames do not count for the pair score. The filter level and the pair threshold are chosen on one fold (most
same-map pairs at 0 false there) and scored once on the other.

(a) Filter from m18's own verified frame matches (`step1_frames.py`, MEASURED): a frame is shared when it has >= f inliers (x-spread >= 0.15)
against a frame of a sibling-map trial.

| method | tune f1 -> f2 (15) | tune f2 -> f1 (16) | in-sample 0-false ceiling, best filter |
|---|---|---|---|
| RootSIFT, VLAD-3 | no filter chosen: 2 found, 0 false | no filter: 1 found, 1 other false | 2/31 at every filter level |
| RootSIFT, MegaLoc-3 | no filter: 2, 0 false | no filter: 1, 0 false | 3/31 (none or f >= 60) |
| LoMa-B, VLAD-3 / MegaLoc-3 | f 150, thr 333: 4, 1 same-realm false | no filter: 2, 1 same-realm false | 2/31 (f <= 200; 0 without) |

The strongest same-realm false matches do not fall (RootSIFT 90 / 93 / 93 inliers at every filter level): the frame of Gas Heaven that
matches Blood Lodge's shack has no verified match to a THIRD sibling trial inside m18's top-3 shortlists, so nothing marks it. That is
a coverage limit of (a); (b) uses every kept picture of every sibling trial.

(b) Filter from MegaLoc against the full bank of kept pictures (`step1_mega.py`, MEASURED): a catalogue frame is shared when its MegaLoc
(masked) cosine to ANY of the 25 422 kept pictures of a sibling-map trial (pair members excluded) is >= tau; tau in {none, 0.8 ... 0.35}.

| method | tune f1 -> f2 (15 same-map, 6 same-realm, 40 other) | tune f2 -> f1 (16, 24, 41) | in-sample 0-false ceiling |
|---|---|---|---|
| RootSIFT, VLAD-3 | tau 0.4, thr 94: **2**, 0 false | tau 0.4, thr 65: 7, but **3 same-realm + 3 other false** | 3/31 (tau <= 0.4) |
| RootSIFT, MegaLoc-3 | no filter: **2**, 0 false | tau 0.4, thr 65: 7, **2 same-realm + 3 other false** | 3/31 at every tau |
| LoMa-B, VLAD-3 | tau 0.55, thr 333: 4, **1 same-realm false** | tau 0.4, thr 289: 7, **3 same-realm false** | 6/31 (tau <= 0.4) |
| LoMa-B, MegaLoc-3 | tau 0.55, thr 360: **1**, 0 false | tau 0.35, thr 289: 5, **2 same-realm false** | 6/31 (tau <= 0.4) |

**Verdict step 1: NO-GO, road closed (stop rule met).** Held out, at 0 false, the filter finds 1-2 of 15 (the f2 -> f1 direction never
reaches 0 false: the tuning fold has only 6 same-realm nulls, so its threshold is too low for fold 1's 24). Even the in-sample ceiling,
chosen on the very pairs it is scored on, is 6 of 31 for LoMa and 3 of 31 for RootSIFT - at the bar, not above it. The filter lowers
the worst same-realm false matches (LoMa 446 -> 332, RootSIFT 93 -> 64-76 at tau 0.35-0.4) but the next shared match is as strong, and
the same-map pairs lose their own best frames with them (AUC moves 0.825 -> 0.857 at most). What a realm shares is not a few frames that
can be cut out; it is most of what two trials of one map have in common.

## 3. Step 2 - recognising the unique thing directly
Stop rule (written before, the brief's step 3 bar): ship nothing unless a sighting is found in at least half of the held-out trials at no
more than 1 false trial in 30 same-realm controls; and no landmark may come from a realm with one recorded map, nor survive shuffled labels.

Descriptors (MEASURED): MegaLoc of every kept picture, 25 422 in 854 s on the GPU (30 pictures/s incl. WebP decode), three versions of the
aggregation (the backbone always sees the whole picture; masked tokens get no weight, so no input is blacked out): `masked` (HUD, own
character, perks, heart: m18's rectangles), `bands` (masked + the top 30 % and the bottom 20 %: the sky / fog / floor control), and a
colour-only descriptor (HSV histogram + means + brightness per band: the light control).

Method A - a per-realm classifier (PCA 128 + logistic regression, every trial weighted alike), split by TRIAL, nested: for a held-out
trial X nothing is fit on X; landmark candidates are pictures of M's other trials that an inner model WITHOUT that trial (and without X)
gives to M with p >= th; a landmark picture is a candidate that has a candidate of ANOTHER trial of M within cosine >= s. A sighting of
M in X: k pictures within 20 s whose best cosine to M's landmark pictures is >= s2 and whose outer probability of M is >= th2.
Folds by REALM: A = Crotus Prenn, Coldwind, Dvarka, Forsaken Boneyard; B = Autohaven, Backwater, MacMillan, Withered Isle, Ormond, Raccoon
City, Yamaoka. Eligible held-out trials (map with >= 2 other trials, realm with >= 2 maps): A 10 (Disturbed Ward 6, Father Campbell's 4),
B 12 (Blood Lodge, Pale Rose, Suffocation Pit, Freddy Fazbear's, 3 each). Controls: every (trial, other map of its realm) pair, and every
trial of another realm against each table built from all of a realm's trials. Grid: th 0.7-0.98, s 0.5-0.8, s2 0.5-0.9, th2 0-0.95, k 1-3.

How well the realm classifier tells the maps apart on held-out trials (MEASURED, `diag.py`, only trials whose map has another trial):

| realm | maps | trials | picture accuracy (chance) | trial accuracy | pictures with p(own) >= 0.9 / p(wrong) >= 0.9 |
|---|---|---|---|---|---|
| Autohaven | 5 | 5 | 0.36 (0.20) | 3/5 | 0.000 / 0.000 |
| Backwater | 2 | 3 | 0.97 (0.50) | 3/3 | 0.057 / 0.000 |
| Coldwind | 3 | 2 | 0.54 (0.33) | 2/2 | 0.002 / 0.002 |
| Crotus Prenn | 2 | 10 | 0.63 (0.50) | 6/10 | 0.028 / 0.005 |
| Dvarka | 2 | 4 | 0.95 (0.50) | 4/4 | 0.373 / 0.000 |
| Forsaken Boneyard | 2 | 2 | 0.54 (0.50) | 2/2 | 0 / 0 |
| MacMillan | 3 | 5 | 0.40 (0.33) | 2/5 | 0.000 / 0.005 |
| Ormond | 2 | 2 | 1.00 (0.50) | 2/2 | 0.036 / 0 |
| Raccoon City | 2 | 2 | 0.74 (0.50) | 2/2 | 0 / 0 |
| Withered Isle | 4 | 7 | 0.38 (0.25) | 4/7 | 0.003 / 0.002 |

Most pictures of a map are not told from its realm siblings at all (picture accuracy near chance in Autohaven, MacMillan, Withered Isle,
Crotus Prenn). Where the classifier is sure, EYE (contact sheets `sheets/conf_masked_*.jpg`, the 12 most confident held-out pictures per
map): Disturbed Ward = tall grass, fog and generators anywhere outdoors; Toba Landing (Dvarka, 37 % of pictures confident) = the red alien
vegetation that covers the map; Pale Rose / Ormond Lake Mine likewise the map's ground cover and light. Freddy Fazbear's is the exception
by eye: its confident pictures are the pizzeria's inside (checkered floor, party tables, balloons) - the main building, but a whole
building's inside, not a spot. So the classifier mostly learns a map's BIOME and LIGHT (the trap the brief named), not a building.

The light control says the same in numbers (MEASURED, same classifier on other inputs): colour statistics alone (137 numbers per picture,
no structure at all) name the right map for 27 of 42 held-out trials, `bands` (MegaLoc without sky and floor tokens) 27 of 42, `masked`
30 of 42. Colour alone is SURER than MegaLoc: 22 % of pictures at p >= 0.9 (Dvarka 93 %, Ormond 54 %, Withered Isle 35 %) against 6 %.
What tells the maps of a realm apart is mostly their light and ground cover; the structure adds 3 trials of 42.

Method B - no classifier, distinctiveness from the free negatives (`step2_knn.py`): a landmark picture of M comes back in ANOTHER trial of
M within cosine >= s and is at least `margin` closer to that return than to any kept picture of any other map of the realm; a sighting is
k pictures of X within 20 s at cosine >= s2 to a landmark picture.

Cosines first (MEASURED, `dbg.py`): the best MegaLoc cosine of a held-out picture to ANY picture of another trial of its map is 0.35-0.38
in the median, 0.52-0.63 at the 99th percentile, 0.54-0.68 at most. m18 measured the strongest SAME-REALM false pair at 0.727. True
cross-trial returns live below the realm's shared assets; the first grid (s, s2 >= 0.5) was above almost everything and was widened down to
0.3 before any score of the second fold was read for the widened grid (the first grid's held-out result: 0 of 22 for both methods).

Held-out score at 0 false (thresholds chosen on one fold, scored once on the other; MEASURED, `step2_eval.py` / `step2_knn.py`):

| method | tune A -> test B (12 eligible) | tune B -> test A (10 eligible) | in-sample best at 0 false (A / B) |
|---|---|---|---|
| A, classifier + clusters | 1/12 (Pale Rose, first sighting 30 s); 0/33 same-realm, 0/78 cross-realm false | 2/10 (Disturbed Ward, 24 s and 31 s); 0/16, 0/78 false | 3/10 / 1/12 |
| B, distinctiveness kNN | 0/12; 0/38, 0/78 false | 0/10; 0/14, 0/78 false | 1/10 / 0/12 |

Hits against false trials over the whole grid (in-sample per fold, method A, `frontier.py`): fold A 3 hits at 0 false, 4 at 2, 6 at 3,
10 of 10 only at 17 false (8 of 16 same-realm pairs); fold B 1 at 0, 3 at 1, 5 at 5, 9 at 14 false. Method B: fold A 1 / 2 / 4 / 6 at
0 / 1 / 3 / 5 false, fold B 0 / 2 / 4 / 5 at 0 / 1 / 3 / 4 false. There is no threshold region where sightings are common and
same-realm sightings rare: every second hit costs about one false same-realm trial.

Controls (MEASURED): shuffled labels (map names permuted among the trials of each realm, the whole tune-then-test procedure re-run, 3
seeds): held out 0/22, 0/22, 0/22; in-sample at 0 false fold A 1, 4 and 0 of 10 against 3 of 10 with the true labels - the true labels
are not better than shuffled ones inside the tuning fold. Realms with one recorded map: no landmark (by construction; no negatives).

## 4. Step 3 - held-out score (MEASURED, once per fold, `step2_eval.py`)
- Sighting in a held-out trial: **3 of 22** (fold B 1/12: Pale Rose `2026-12-16_113834` at 30 s; fold A 2/10: Disturbed Ward
  `2026-11-11_180136` at 24 s and `2026-12-16_124845` at 31 s). False: 0 of 49 same-realm (trial, map) controls (38 trials), 0 of 78 trials
  of other realms against each fold's tables (counted per trial). The bar was a sighting in at least 11 of 22 at no more than 1 false in 30.
- EYE (scratch `sheets/hits_masked.jpg`, sighting next to the landmark picture it matched): Pale Rose = reeds against reeds; Disturbed Ward
  t 102 = tall grass against tall grass by a brick ruin; `124845` t 31 = forest against a generator; `180136` t 24 = a low stone wall with a
  yellow sign against a similar wall (Disturbed Ward has many such walls: the same wall or a repeated asset, unsure). None is a main building.
- The only sighting between two trials the owner placed (`180136` t 102 against `2026-12-14_201801` t 12, both old rigid placements):
  the two positions are 75 m apart.

## 5. Step 4 - what a picture match is worth in metres (MEASURED, `step4_positions.py`, `step4_pairs.py`)
With 3 sightings there is no landmark to place. The question underneath it - does a stronger cross-trial picture match mean the player
stood closer to the same spot? - can be asked of every picture: for 13 pairs of placed trials of one map (32 placed trials; positions from
`route_solve` with the owner's keyframes where there are any, else the old rigid hand placement), each picture of trial A against its best
MegaLoc match in trial B, the distance between the two placed positions; control: the same pictures paired with a random picture of B.

| best cosine | pictures | median distance | share < 10 m | random pairing: median, share < 10 m |
|---|---|---|---|---|
| < 0.30 | 2430 | 38 m | 0.05 | 44 m, 0.03 |
| 0.30-0.40 | 1652 | 45 m | 0.05 | 50 m, 0.04 |
| 0.40-0.45 | 385 | 43 m | 0.07 | 49 m, 0.05 |
| 0.45-0.50 | 101 | 39 m | 0.03 | 44 m, 0.04 |
| 0.50-0.55 | 20 | 45 m | 0.00 | 45 m, 0.05 |
| 0.55-0.60 | 7 | 9 m | 0.57 | 39 m, 0.14 |
| >= 0.60 | 6 | 46 m | 0.33 | 52 m, 0.00 |

Up to a cosine of 0.55 the best match is barely nearer than a random picture (38-45 m against 44-50 m); 13 pictures in 4 601 lie above.
The one pair placed with keyframes on both sides (Freddy Fazbear's `2026-12-15_212701` x `2026-12-16_103224`): the top 5 % of matches are
58 m apart in the median, all matches 32 m, random 54 m. Caveat: 11 of the 13 pairs rest on rigid hand placements that the M14 note found
agreeing at chance on 3 of 5 maps, and the keyframes were set with the program's route in view; a wrong placement blurs a true effect,
it cannot make one. The maps' `main building` boxes were not used (nothing to compare).

## 6. Step 5 - the learner
Not built: its condition (steps 2-4 hold) failed. Nothing was added to `src/`. What a later attempt would need, so it is written down:
- A learner `learning/learners/landmark_sightings.py`, `LEARNERS = []` pinned by a test, the descriptor net through `nets.open_net`
  (MegaLoc exported to ONNX: MIT code and weights tag, card with sha256 `d4f9f2bc...` of the source file; the export is not made).
- Before any sighting may steer the localizer, a false-LOCKED bench row: sightings fed as a soft region constraint into the solver on the
  placed trials AND on the same-realm sibling maps' trials (a sighting there must not lock anything), counted in wrong RUNS on sessions
  not used to choose the thresholds, against a control of the same number of sightings at random times.

## 7. Not verified / limits
- Sample: 22 eligible held-out trials on 6 maps, two realm folds of very different make-up (fold A is Crotus Prenn's 10 trials). A
  method that finds 3 of 22 could be a method that finds 20 % - or chance; the shuffled controls found 0 held out, 0-4 of 10 in-sample.
- One descriptor family (MegaLoc, DINOv2-based, 322x322 square resize of a 16:9 picture: the picture is squeezed). DINOv2 tokens with
  patch-level matching, or a model fine-tuned on our own same-map / same-realm pairs, were not tried: the measured cosines say global
  similarity is dominated by light and ground cover, which a fine-tune on 2-6 trials per map would learn first (GUESS).
- The kept pictures are 1 a second while walking, 1 per 4 s standing; the slowest-camera frame of each second. A building passed quickly
  may be in no picture of a trial (not measured).
- Positions (step 4) rest mostly on rigid hand placements of unknown quality; no blind keyframes exist.
- Grids were widened downward once after the first grid (s, s2 >= 0.5) gave 0 for both methods held out; the widened grid's thresholds
  were still chosen on the other fold only.

## 8. What the owner would have to do
Nothing for this road: more trials of the same maps would not change the measured picture (the light separates the maps, the returns
are weaker than the realm's shared assets). The next road that the data allows is the outlook's proposal 6: the PLAYER says "this still
shows the main building" (yes / no on stills the program picks, after the trial, on the Routes page). Each yes is a positive example of a
building no model could find alone, placed in metres by the route at that time; with 3-5 such answers on one map, a same-realm-controlled
detector of THAT building can be trained and tested. Maps to start with, because they have the most trials and a recorded sibling for
the control: Disturbed Ward (6) and Father Campbell's Chapel (4), then Freddy Fazbear's (3; its pizzeria inside is the one structure the
classifier picked out by eye).

## 9. Scripts (research only, `docs/research/2026-12-17/landmarks/`; not shipped, not wired)
Set `DBM_SCRATCH` to the lanes' scratchpad; a venv with torch, safetensors, scikit-learn, opencv; the MegaLoc clone of m18 and the weights
under `models/megaloc`. Every script runs below normal priority with two threads and stops when the game starts. Order: `inventory` ->
`extract` (GPU, 15 min) -> `step1_frames`, `step1_mega` (step 1) -> `step2_cache masked|bands|colour [seed]` -> `gram masked` ->
`diag`, `step2_eval`, `step2_knn`, `frontier`, `hits`, `sheet_conf` / `sheets` (EYE, scratch) -> `step4_positions` (repository
interpreter, on a COPY of the knowledge folder) -> `step4_pairs`.
