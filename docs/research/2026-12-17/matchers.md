# R-matchers - do LoMa-B and MegaLoc recognise a place of a map again better than what we have? (lane m18/matchers, 2026-12-17)

Question: the "virtual GPS" needs (a) the same place across a carry within a trial and (b) a map's FIXED buildings (main building, shack)
across trials. Do two learned models - LoMa-B (local matcher, commercial weights) and MegaLoc (place retrieval) - do better than today's
RootSIFT + VLAD + `two_view`? Offline research; nothing is wired into the app.

Labels: MEASURED = counted by a script on the owner's recordings; EYE = I looked at contact sheets (scratch only, never in git);
READ = a document or a repository file; GUESS = inference. No frame, descriptor or weight is in git.

## 0. The answer
| | today (RootSIFT + two_view) | LoMa-B | MegaLoc alone | verdict |
|---|---|---|---|---|
| A: same-place returns in a trial, 0 false of 249 (16 returns) | ORB 2-3, XFeat 2 | **3** (AUC 0.91 vs 0.60) | 4 (AUC 0.945) | LoMa: stop rule met (< 6 of 17) |
| B: same-map trial pairs found at 0 false, threshold from the OTHER fold (incl. same realm) | 2/15 + 1/16 | 0/15 + 2/16 | 1/15 + 5/16 (4 false) | nothing usable |
| B: same at 0 false over all 111 different-map pairs, in-sample | 2-3/31 | **0/31** | 3/31 | nothing usable |
| B: strongest same-realm false match | 93 inliers (same-map best 155) | **446** inliers (same-map best 432) | 0.727 (same-map best 0.79) | the realm's shared shack beats everything |
| B: trial-level ranking AUC same-map vs different-map | 0.82 | 0.80-0.83 | 0.886 (0.967 on all 539 nulls) | MegaLoc ranks best |
| C: strongest 40 same-map matches, EYE: fixed building / same place / repeated / wrong / unsure | 6 / 5 / 17 / 4 / 8 | 5 / 2 / 18 / 5 / 10 | - | LoMa no better |
| D: cost | 39 ms/pic + 5.3 ms/pair, CPU | 287 ms/pic + 8.3 ms/pair GPU; CPU > 10 min/pic (bf16 path) | 30 ms/pic GPU, 0.56 s/pic CPU | |

**LoMa-B: NO-GO** for both uses. **MegaLoc: NO-GO as a decider, conditional GO as a ranking/shortlist** (with a check behind it that
knows about the realm's shared assets). Section 8 has the next step. Sample sizes: 16 returns (A), 31 same-map trial pairs on 8 maps and 111
different-map pairs (B) - enough to say "no gain at 0 false", NOT enough to rank RootSIFT against MegaLoc-shortlisted RootSIFT (one or two
pairs apart).

## 1. Material and licences (READ, 2026-12-17)
| part | source | licence as read | note |
|---|---|---|---|
| LoMa code | github.com/davnords/LoMa, commit `ecc947d` | MIT (the repository's only LICENSE file) | `loma.py` says its matcher is "reference code from LightGlue" (LightGlue: Apache-2.0); its DINOv2 files point to "the LICENSE file" (DINOv2: Apache-2.0). The outlook's "matcher Apache-2.0" is not what the repository says today: one MIT file. |
| LoMa-B commercial weights | `commercial_loma_B.pt` (757 887 713 bytes), release `loma` of github.com/davnords/storage | the storage repository is MIT; the release itself has NO text; the LoMa README says "trained on only commercially licensed datasets" | The file holds the WHOLE model: detector (194 tensors), descriptor incl. the frozen DINOv2-L (707), matcher (235); 341.6 M parameters. Whether its detector part differs from DaD's own weights was not checked (those were not downloaded). |
| MegaLoc code | github.com/gmberton/MegaLoc, commit `5fe0dd6` | MIT | self-contained (its own DINOv2 code, no hub download) |
| MegaLoc weights | `model.safetensors` (914 577 436 bytes), Hugging Face `gberton/MegaLoc` | model card tag `license:mit` | the training sets' own terms (street-view collections) were not checked |

Loading (MEASURED): LoMa's constructor would download three files (DaD detector, DINOv2-L, the NON-commercial `loma_B.pt`). The lane's loader
(`matchers/lomalib.py`) replaces torch.hub's download function: the detector and DINOv2 slots are filled FROM the commercial file, any other
download raises, then the commercial state dict is loaded and compared: 1136 of 1136 keys, 0 missing, 0 unexpected, 0 tensors different
from the file. torch.hub's cache holds no LoMa, DaD or DINOv2 file afterwards. MegaLoc loads `strict=True`; my forward reproduces the published
one to 1.5e-5. The two repositories were cloned into scratch `m18/match/dl/` and are the only downloaded code that ran. No GPL / AGPL /
non-commercial code or weight was used.

## 2. Method
- Frames: only frames inside `playback.safe_video_windows`, the other players' name column blacked out first, the 16:9 trial box at 640x360.
  A: cut anew from the recordings (`prep_a.py`); B: the frames the m14 landmarks and m17 fixed lanes already cut with the same rules
  (15 400 frames, 49 trials; 1 frame/s moving, 1 per 4 s still; no new frame read).
- Masks: the picture each model sees is whole (names black only). Keypoints inside the HUD / own-character / perks / heart rectangles are dropped
  AFTER detection and BEFORE matching (LoMa) or before the descriptor match (SIFT). MegaLoc: the published descriptor ("plain") and one in which
  DINOv2 tokens whose centre lies in those rectangles get no weight in the aggregation ("masked"); the masked one is the shortlist. Plain and
  masked rank alike (A: AUC 0.945 both; B: 0.971 / 0.967).
- LoMa recipe as published (detector at 1024 px long side, descriptor at 784x784, 2048 keypoints, median ~800 left after the mask). The batched
  versions (features; a padded matcher with the padding masked out of every attention and of the dual softmax) were checked against the published
  single calls: identical keypoints, identical match sets on 40 pairs.
- Geometric check in B: `cross_trial_links.two_view`'s own essential-matrix check (each trial's FOV) for every method; RootSIFT descriptor
  matching on the GPU with two_view's rule (ratio 0.85, one-to-one), identical to two_view itself on 300 random and 300 shortlisted frame pairs.
  A frame pair counts with its inliers when their x-spread is >= 0.15 (the m17 rule). A keeps the m14/odometry bench's fundamental-matrix
  "spread" score unchanged.

## 3. A - same-place returns within a trial (MEASURED)
Rebuilt from `places_dump.py` (m14/odometry, the STOPS table of docs/MAP_DETECTION.md, copied unchanged) and scored with `places_match.py`'s
rule unchanged. Faithful except one trial: `2026-11-10_155752` has NO safe video window (as the fixed-places note found), so its 8 stops are
out - 1 of the 17 same-place pairs (`ch_gen`) and 27 of the 276 different-place pairs. ORB re-run on the rebuilt frames against the old log, pair
by pair: mean difference -0.15 spread, correlation 0.74 (JPEG and colour path differ); on these pairs old ORB accepts 2 / 16, re-run ORB 3 / 16.

| method (16 same-place pairs, 249 different-place pairs) | accepted at 0 false | of them returns > 60 s (10) | ranking AUC same vs different |
|---|---|---|---|
| ORB spread (old log, these pairs) | 2 | - | 0.58 |
| XFeat spread (old log, these pairs) | 2 | - | 0.74 |
| ORB spread (re-run) | 3 | 3 | 0.60 |
| **LoMa-B spread** | **3** | 3 | 0.91 (inlier count: 0.94) |
| MegaLoc cosine, plain / masked (no geometry) | 4 / 4 | 3 / 3 | 0.945 / 0.945 |

- The outlook's stop rule (fewer than 6 of 17 at 0 false = no gain) is MET: LoMa-B finds 3 of 16. It ranks much better (AUC 0.91 against
  0.60), but the best different-place pair (Mother's Dwelling stops at 433 s and 946 s: 376 inliers, spread 55) beats 13 of the 16 returns.
- EYE, the six strongest different-place pairs (scratch `A/diff_top.jpg`): long, parallel, horizontal inlier lines - matches of the dark
  forest / fog band and of generator bodies, which a fundamental matrix with horizontal epipolar lines cannot reject. One of them (433 s vs
  946 s, a generator beside a tree in both) may be a true return that the labels call "different" (unsure). The thresholds here are chosen on
  the same 265 pairs they are scored on (the bench has no held-out half): an optimistic reading, and still under the bar.

## 4. B - the same map across trials (MEASURED)
Set: the 8 maps with 3 or more trials (Disturbed Ward 5; Father Campbell's, Underground Complex, Freddy Fazbear's, Mother's Dwelling,
Treatment Theatre, Pale Rose, Trickster's Delusion 3 each): 31 same-map trial pairs. Two folds split by REALM, so a same-realm pair never
crosses the split (fold 1: Crotus Prenn, Hawkins, Autohaven, Ormond, Glenvale, Silent Hill, MacMillan - 24 trials; fold 2: the rest - 25
trials). Different-map pairs inside a fold: all 30 same-realm ones (Autohaven 9, Disturbed Ward x Father Campbell's 15, Freddy's x Greenville
3, Coldwind 2, Dvarka 1) and a seeded sample of 81 others (cost; the remaining 428 are scored by MegaLoc alone). Shortlists: VLAD (today's
m14 codebook) and MegaLoc-masked, top 3 both ways (2 000-5 600 frame pairs per trial pair). Today's recipe uses VLAD top 8; top 3 was used
for cost, for every method alike. Thresholds: 1 + the highest score of the tuning fold's different-map pairs, scored once on the other fold.

| method | tune fold 1 -> fold 2 (15 same-map) | tune fold 2 -> fold 1 (16 same-map) | all 111 nulls, in-sample 0 false (31) | AUC |
|---|---|---|---|---|
| RootSIFT, VLAD-3 (today, at K 3) | thr 109: 2, false 0 | thr 94: 1, false 1 other | 2 | 0.825 |
| RootSIFT, MegaLoc-3 | thr 94: 2, false 0 | thr 94: 1, false 0 | 3 | 0.817 |
| LoMa-B, VLAD-3 | thr 447: 0 | thr 360: 2, false 1 same-realm | 0 | 0.829 |
| LoMa-B, MegaLoc-3 | thr 447: 0 | thr 360: 2, false 1 same-realm | 0 | 0.798 |
| MegaLoc cosine alone | thr 0.728: 1, false 0 | thr 0.608: 5, false 3 same-realm + 1 other | 3 | 0.886 (0.967 with all 539 nulls) |

The brief's other view - threshold from OTHER-realm different-map pairs only, same-realm false rate separately (both folds, 30 pairs):
| method | tune f1 -> f2: same-map found, other false, same-realm false | tune f2 -> f1 |
|---|---|---|
| RootSIFT, VLAD-3 | thr 109: 2/15, 0/40, 0/30 | thr 46: 10/16, 10/41, 11/30 |
| RootSIFT, MegaLoc-3 | thr 68: 6/15, 0/40, 5/30 | thr 46: 9/16, 9/41, 12/30 |
| LoMa-B, MegaLoc-3 | thr 282: 8/15, 0/40, 9/30 | thr 206: 8/16, 10/41, 13/30 |
| MegaLoc alone | thr 0.629: 3/15, 0/40, 3/30 | thr 0.388: 16/16, 5/41, 29/30 |

- The two folds disagree by a factor of two in threshold (RootSIFT 109 vs 46 against other-realm nulls): the maximum over 40 null pairs is
  not a stable number. Read every row as "a few pairs, give or take a few".
- The SAME REALM decides it. Strongest false matches: LoMa 446 inliers Gas Heaven x Blood Lodge (higher than every same-map pair but two),
  359 Greenville x Freddy's, 332 Azarov's x Blood Lodge, 302 Disturbed Ward x Father Campbell's; RootSIFT 93 / 93 / 90 / 84 on the same kind
  of pairs (and 108 on one other-realm pair, Suffocation Pit x Father Campbell's); MegaLoc 0.727 Gas Heaven x Blood Lodge. EYE (scratch
  `B/sheets/loma_null_0.jpg`, the 6 strongest LoMa false matches): five are the realm's killer shack - red lockers, plank walls, the
  generator inside it - one a generator in a plank room. The shack is a REALM asset, as the fixed-places note already said; it confirms a
  map the title named, never identifies one or places the player.
- Excluding the same realm, LoMa finds more same-map pairs than RootSIFT (8/15 vs 2/15 in fold 2) - but at that threshold it calls 9 of 30
  same-realm pairs "same map". The gain is the matcher matching MORE of everything, the shared assets included.
- Time to the first verified match (leave-one-out over known-trial subsets, m17 `early.py` logic, in-sample 0-false threshold): RootSIFT
  VLAD-3 within 3 min 0.05 / 0.06 / 0 / 0 with 1 / 2 / 3 / 4 known trials (62 / 51 / 20 / 5 combinations); RootSIFT MegaLoc-3 0.05 / 0.06 /
  0 / 0 (ever 0.10 / 0.20 / 0.30 / 0.40); LoMa 0 everywhere (no pair reaches 447); MegaLoc alone 0.08 within 3 min with 1 known trial. With
  same-realm controls in the null set, no method gives the forecast a usable "trials until a known place" curve. (The m17 table, 0.22 / 0.39 /
  0.60 / 0.80, had other-map nulls only at THR 60 - a threshold that here lets through 5 of 30 same-realm pairs for RootSIFT.)

## 5. C - what the strongest matches show (EYE)
The 40 strongest verified same-map frame pairs of each matcher (at most one per trial pair and 20 s), inlier lines drawn (scratch
`B/sheets/loma_pos_*.jpg`, `sift_pos_*.jpg`; the counts in `B/sheets/eye_count.json`):

| | fixed building / static room | same place, fixedness unknown | repeated asset | wrong | unsure |
|---|---|---|---|---|---|
| LoMa-B, MegaLoc-3 | 5 (2 of them "likely") | 2 | 18 | 5 | 10 |
| RootSIFT, VLAD-3 | 6 (1 "likely") | 5 | 17 | 4 | 8 |

- Fixed: Freddy's pizzeria inside (checkered floor, arcade, restroom), Lery's waiting room and nurses' station, Pale Rose's ship deck
  (likely), Trickster's neon club floor (likely), Mother's log house (likely). Same place, fixedness unknown: Trickster's streets (spawn alley,
  food stall, bar, convenience store, neon alley). Repeated: generators (9), the red-locker shack wall (7), Hawkins lab rooms / stairs /
  catwalks, Lery's peeling-plaster pillars, plank walls.
- LoMa's inliers sit in the top band of the picture (ceilings, sky, fog, light strings) and run parallel - the same look as in A. LoMa does not
  put more fixed buildings in front than RootSIFT; with "same place" counted, it has fewer (7 vs 11 of 40).
- So about 1 in 7 of the strongest matches is a fixed building, for both. The m17 count (10 fixed of 30) was on other trial pairs and with
  VLAD-8; this set has more Trickster's / Hawkins pairs. A repeated pallet stack or shack is a "correct" match and useless - that is most of
  what comes back.

## 6. Cost (MEASURED; RTX 5070 Laptop, two CPU threads, below-normal priority)
| | GPU | CPU, 2 threads |
|---|---|---|
| LoMa-B features (published recipe; DINOv2-L at 784x784) | 287 ms / picture, 2.8 GB peak allocated | published CPU path (bf16 autocast): one picture plus the 12 s load did NOT finish in ~13 min, run stopped by its time limit; fp32 not measured (the game started) |
| LoMa-B matcher (~850 keypoints each) | 28.8 ms / pair single, 8.3 ms / pair in batches of 16 | not measured (the game started) |
| essential-matrix check | - | 4.6 ms / pair (LoMa: 50-400 matches) |
| MegaLoc (322x322) | 30 ms / picture (22 in batches of 16), 1.5 GB | 564 ms / picture |
| RootSIFT (1000 points) + two_view | - | 39 ms / picture, 5.3 ms / pair |
- Process memory: the GPU run's process held 8.2 GB of commit (CUDA context + both models) and 3.5 GB working set. The B run (49 trials x
  ~3 000 shortlisted frame pairs) took about 4 GPU-hours with the features; most of it was LoMa's matcher plus the CPU check of its many matches.
- A live budget of ~10 % of one core at 15 fps rules out LoMa features on the CPU outright and on the GPU next to the game (the GPU is the
  game's). MegaLoc at 1 picture/s would be ~0.5 s CPU per second - after the trial only.

## 7. Not verified / limits
- The sample: 16 returns (A), 31 same-map trial pairs on 8 maps and 111 different-map pairs with full matching (B), 2 folds whose thresholds
  disagree by 2x. "No gain at 0 false" is supported; small differences between RootSIFT variants (1-2 pairs) are not.
- Shortlists at top 3 (today's recipe uses top 8) for cost; a wider shortlist can only add false matches as well as true ones.
- LoMa ran at its published recipe only (2048 keypoints, filter 0.1). A stricter LoMa filter or an affine check was not tried; nothing in
  sections 4-5 suggests the problem is the matcher's precision - its false matches are real matches of shared assets.
- No metre error: no trial here is placed on its map, so "fixed" is judged by eye plus READ.
- Labels in A: a "different" stop pair can be a true return (one is suspect, above).
- The commercial file's detector part was not compared with DaD's MegaDepth-trained weights; MegaLoc's training data terms were not read.

## 8. Decision and next step
- **LoMa-B: NO-GO.** A: 3 of 16 at 0 false (stop rule < 6 of 17). B: 0 of 31 at 0 false; its strongest false match (446, a shared shack)
  is above all but two true ones. C: no more fixed buildings than RootSIFT. Cost: ~7x RootSIFT per picture, on a GPU. Do not download or ship
  more LoMa; the scratch copy may be deleted.
- **MegaLoc: conditional GO, as a RANKING only.** Best trial-level separation measured (AUC 0.886 on 111 nulls, 0.967 on 539), cheap on the
  GPU, MIT. It is not a decider (3 of 31 at 0 false, beaten by the realm's shack like everything else) and as a shortlist it did not change
  RootSIFT's result (2-3 of 31 either way). Use: after the trial, to pick which frames of the known trials to compare - not to say "here".
- Next (in this order, cheapest first):
  1. A shared-asset filter learned from what is free: every match between two maps of ONE realm is a false match (outlook proposal 5's
     negatives). The 30 same-realm pairs here already give thousands of labelled shack / generator / locker matches. Test: does masking
     matches that also match a same-realm OTHER map raise the same-map count at 0 false? Stop if not above 6 of 31 held out.
  2. A sighting of a FIXED building, not a place: proposal 6 (yes / no about the main building, the player confirms). The eye count says only
     ~1 in 7 strong matches is a fixed building, so the building has to be recognised as such, not found by matching.
  3. Record the scores against same-realm controls from now on: any forecast number without them overstates (the m17 curve did).

Scripts (research only, not wired, not shipped; read recordings read-only and write to the lane's scratch only): `matchers/` - `lomalib.py`
(commercial-only LoMa loader, batched matcher), `megalib.py` (MegaLoc with token mask), `prep_a.py` / `exp_a.py` / `ana_a.py` / `sheet_a.py`
(A), `catalogue.py` / `pairs_b.py` / `feat_b.py` / `match_b.py` / `ana_b.py` / `mega_all.py` / `sheet_b.py` / `top_nulls.py` (B, C),
`cost_d.py` / `cost_cpu.py` (D), `keys.py` / `smoke_*.py` (weight and equivalence checks).
To re-run: set `DBM_SCRATCH` to the lanes' scratchpad (it must hold `m14/landmarks`, `m17/fixed`, the two clones under `m18/match/dl/` and the
weights under `models/`), use a venv with torch + the clones installed, run below normal priority with the game closed (every script exits by
itself when the game starts). Order: `prep_a` -> `exp_a` -> `ana_a`; `catalogue` -> `pairs_b` -> `feat_b` -> `match_b 141` -> `ana_b`, `mega_all`.
