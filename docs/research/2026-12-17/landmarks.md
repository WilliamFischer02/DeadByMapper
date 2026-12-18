# R-landmarks - can a map's own fixed buildings be recognised AS SUCH from the kept pictures? (lane m20/landmarks, 2026-12-17)

Question (lead's brief): the matchers note (`matchers.md`) found that no matcher tells a map from another map of its realm - the realm's
shared assets (the killer shack above all) match as strongly as a true revisit. The program needs ONE trustworthy sighting: "the player is
looking at THIS map's main building now". Offline research on the owner's kept pictures (`knowledge/evidence/trial_pictures`, copied to
the lane's scratch; the owner's folder was only read). Nothing is wired into the app.

Labels: MEASURED = counted by a script; EYE = I looked at contact sheets (scratch only, never in git); READ = a document / repository
file; GUESS = inference. No picture, descriptor or weight is in git.

STATUS: in progress (this file is written as the lane goes; if it stops, the last section filled says where it was).

## 0. The answer
(filled at the end)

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
## 4. Step 3 - held-out score
## 5. Step 4 - what a sighting is worth in metres
## 6. Step 5 - the learner
## 7. Not verified / limits
## 8. What the owner would have to do
