# Lane m20/detector: static map objects in the player's own picture (2026-12-17, evening)

Status: DONE for this round. Verdict: GO for `generator` (research evidence, held-out maps: EYE precision 89-94 %, recall 12/12 visible,
proxy 83 %); NO-GO for pallet, locker, hook, exit gate, window, chest, totem and the killer shack (the zero-shot teacher cannot box them).
The learner `object_sightings` is built, tested and UNREGISTERED.

Round 2 (same day, night; section "Round 2" at the end): the learner runs on the graphics card (7.2 min for all 81 kept trials
against about 6 h on two cores) and lets go of the model when the worker pauses (71 MiB of video memory stay with the process).
Bearing from a box: usable to about 10 m only (the approached generator is boxed in 1-6 % of the pictures beyond 10 m); range from
the box width: NO (31 % median error at 10 m on the larger set: bearing only); on the player's placed maps the sightings carry NO
information the controls do not (hit rate 39 % against 41 % for another trial's sightings): NOT worth building on. No design
written (step 5 needs step 4 to hold).

## Material (MEASURED)
- 25 422 kept pictures (`trial_pictures`, 640 px, own trial only, names blacked out), 78 trials, 38 maps, 77 sessions; copied to
  the lane's scratch. 20 314 at 640x400 (laptop, 16:10, the game's own bars top and bottom), 5 108 at 640x360 (desktop).
- Weak labels from `trial_timeline` interactions (picture inside an interaction, 0.3 s off both ends): generator 3 325 pictures,
  heal 658, hook 249, exit gate 86, totem 21.
- Split, fixed BEFORE any teacher ran (seed 20261217, `scripts/index.py`): 7 whole maps held out for the final score -
  Wreckers' Yard, Grim Pantry, Dead Dawg Saloon, Coal Tower, Mount Ormond Resort, Ormond Lake Mine, Family Residence
  (10 sessions, 2 661 pictures; the whole Ormond realm is unseen). The rest by SESSION: train 19 202, val 3 559.

## Stop rules (written before the experiments)
1. Teacher: per class, >= 60 EYE-checked boxes from different sessions, counted right / wrong object / own character / HUD.
   A class under 70 % right is re-prompted once; still under 70 %: dropped from the student.
2. Student: a class ships only at >= 80 % precision with >= 50 % recall on the held-out maps, at ONE threshold per class chosen
   on the validation sessions. If `generator` misses it, the detector is a NO-GO for now.
3. Control: the same model on non-trial pictures must be silent (none are kept by `trial_pictures`; see the control section
   for what was used instead).
4. ONNX: boxes equal the torch boxes on 50 pictures (max corner difference under 1 px at 640 px, same classes).

## Licences (READ)
- Grounding DINO base (`IDEA-Research/grounding-dino-base`, model card front matter): `license: apache-2.0`.
- OWLv2 base (`google/owlv2-base-patch16-ensemble`, model card front matter): `license: apache-2.0`.
- RF-DETR (`rfdetr` 1.13.2 wheel, `LICENSE`: Apache License 2.0; README: "RF-DETR Nano, Small, Medium and Large detection ...
  are released under the Apache 2.0 license"; Atto / Femto / Pico / XL / 2XL are PML 1.0 in `rfdetr[plus]`, not installed).

## Teacher pilot (120 train pictures, 40 of them inside a REPAIR; EYE on contact sheets)
- Grounding DINO base, all prompts in one text: the stock post-processing glues neighbouring phrases ("generator engine machine");
  rewritten to give each query the phrase whose tokens score highest. Even then: EYE on 12 whole pictures, "locker" boxes on the
  blacked-out name column, "totem" on the own character, the generator of a REPAIR boxed as "totem", one generator found in 12.
  Grounding DINO is NOT used as the teacher.
- OWLv2 base: far cleaner. Prompt variants compared on the same 120 (each box takes the best phrase of all 23):
  "engine machine" = generator, 24 crops EYE: about 21 right (0.15 and up). "treasure chest": nearly all HUD icons and perks - dropped.
  "totem": trees, portraits - junk. "locker": 8 of 10 right (red lockers). "window": 12 crops, all windows of ONE house facade
  (real windows, but not the vault windows a map needs). Very few hooks / pallets / gates above 0.15 on 120 pictures.
- Final prompts (`prompts_final.json` in scratch): generator "engine machine" / "machine with pistons and lights"; hook "meat hook" /
  "a large metal hook hanging from a pole"; pallet "wooden pallet"; window "window"; locker "locker" / "metal locker"; exit gate
  "large metal gate" / "exit gate"; chest "wooden chest"; totem "bone totem with skulls".
- Speed: OWLv2 base on the RTX 5070 laptop GPU 3.6 pictures/s at batch 4 (MEASURED), 0.1/s on 2 CPU threads.
- A process note: the first RF-DETR call downloaded its weights into `%USERPROFILE%\.cache\roboflow` and the HF download left
  two ref files there; moved into scratch / removed the same minute (only what this lane created).

## Teacher audit (OWLv2, final prompts, first 1 300 of 4 819 teacher pictures; 64 crops per class at >= 0.15, round-robin over sessions; EYE)
| class | boxes >= 0.15 in 1 300 | right object | wrong object | own character | HUD / name mask | verdict |
|---|---|---|---|---|---|---|
| generator | 841 | about 57 of 64 (89 %); 9 of the 57 box only the pistons | 5 (tyres, a wheel, a pole) | 0 alone (many boxes include her standing in front) | 0 | KEPT |
| pallet | 77 | about 20-28 of 64 (stacked planks, crates, stairs, wood walls are the rest) | most | 0 | 1 | DROPPED (< 70 %) |
| locker | 104 | about 25-30 of 64 (the red lockers) | doors, shelves, cabinets | 0 | 2 (one on the name mask) | DROPPED |
| exit gate | 110 | 1-2 of 64 | fences, mesh, lockers, cars | 0 | 2 | DROPPED |
| chest | 212 | about 3 of 64 (two real chests with the ornament) | crates, boxes, drawers | 0 | 2 | DROPPED |
| hook | 8 | - | - | - | - | DROPPED (8 boxes in 1 300 pictures: no recall) |
| window | 159 | pilot: windows of house facades, not the vault windows | - | - | - | DROPPED (not the object a map needs) |
| totem | 3 | - | - | - | - | DROPPED |
Re-prompting (stop rule 1) was done once for all classes in the pilot (23 phrases); no phrase lifted pallet / locker / gate / chest / hook
over 70 %. Two of the 57 "generator" crops are wrong in the worst way: a box on a figure (a teammate in aura colours) - the student must be
checked for that too.

Second opinion from the timeline (MEASURED, `weak_check.py`, same 1 500 pictures): a generator box touching the middle of the picture in
REPAIR pictures vs. pictures outside any interaction: >= 0.10: 78.8 % vs 10.8 %; >= 0.15: 75.5 % vs 7.1 %; >= 0.20: 68.9 % vs 4.8 %;
>= 0.30: 40.5 % vs 2.6 %. (Some REPAIR pictures do not show the generator: the camera may be turned away.)

Decision: the student learns ONE class, `generator`: label at teacher score >= 0.20, ignore band 0.10-0.20, plus the own-character and
HUD ignore boxes.

## Killer shack (the lead's extra class; OWLv2, 600 random train pictures, EYE)
"wooden shack" (252 boxes >= 0.10, 92 >= 0.15), "small wooden cabin" (29 / 9), "shed" (109 / 55). EYE on 48 + 32 crops at >= 0.15: "wooden
shack" boxes any near wooden plank wall (tiles, fences, houses, the main building) and some HUD / name-mask corners; perhaps 3-5 of 48 are the
shack, no way to tell them from the rest at any score. "shed" boxes the red lockers. DROPPED: the teacher cannot box the killer shack as
such, so the question "how often does a trial show it" stays open (it would need hand labels, see "What the owner could do").

## Student: RF-DETR Nano, one class `generator` (MEASURED unless marked)
- Data: 3 984 train pictures (1 200 inside a REPAIR, all hook / gate / totem interaction pictures, 2 500 random), 835 validation pictures,
  teacher labels 1 142 / 174 generator boxes. Ignore regions in the LOSS (`scripts/train.py`: an "ignore" category is taken out of the
  targets before matching; unmatched queries whose box lies >= 70 % inside an ignore box get no background loss). The input is never
  blacked out. About 2.5 % of the queries were masked per batch.
- Training: 384 px, batch 8 x 2, lr 2e-4, RTX 5070 laptop GPU, about 3 min per epoch; mAP50 against the TEACHER's validation labels
  0.346 / 0.366 / 0.369 (epoch 3, best) / 0.347 ... 0.350 (epoch 10, stopped by the 36-min GPU turn). The model of epoch 3 is the one scored.
- Threshold chosen on the validation sessions ONLY (EYE, 32 crops per score band, all 3 559 validation pictures): 0.30-0.40 about 30 of 32
  generators, 0.40-0.50 about 31 of 32, 0.50-0.60 about 27 of 32 (two figures / auras, three dark). Threshold 0.30.
- One box per object (added after the first test count, threshold unchanged): the model boxes a generator AND its row of pistons, 1 142 boxes
  in 525 held-out pictures; with the rule (`suppress_overlaps`: same class, IoU > 0.5 or 80 % of the smaller box inside) 527 boxes.

### Score on the 7 held-out maps (2 661 pictures, 10 trials), threshold 0.30, ONCE
| measure | value | label |
|---|---|---|
| precision, 64 boxes round-robin over the 10 trials | 57-60 of 64 = 89-94 % (4 wrong: an exit-gate-like panel, bushes, a pole by a pallet, one box on the own character; 3 unsure: poles / backlit shapes) | EYE |
| recall, 12 REPAIR pictures + 24 random others, whole pictures | 12 of 12 clearly visible generators boxed, 0 clear false boxes; 1-2 distant generators not boxed (unsure whether visible) | EYE |
| recall proxy: REPAIR pictures with a generator box touching the middle | 351 / 423 = 83.0 % (teacher on train/val: 67-69 %) | MEASURED |
| same, pictures outside any interaction | 135 / 2 130 = 6.3 % | MEASURED |
| boxes on the own character / HUD that the screen filter dropped | 125 before one-box-per-object; EYE on 32: 2 on the HUD / name column, 1-2 on her, the rest piston rows of the generator being repaired (duplicates of a kept box) | EYE |
| boxes on the own character that the filter did NOT drop | 1 of 64 checked (a snowy back view with no generator) | EYE |
| pictures with a generator box per trial | 9 % - 29 % (median about 19 %); 163 of the 525 pictures lie OUTSIDE every interaction (new information: today's app knows a generator only by REPAIR) | MEASURED |
| far generators (box narrower than 15 % of the width) | 33 of 527 boxes: the detector mostly sees near generators | MEASURED |
| control: the same pictures cut in 4 x 4 tiles and shuffled | REPAIR 52.5 % vs 83.0 %; outside 2.8 % vs 6.3 % (583 boxes) - tiles keep whole piston rows, so this control is weak | MEASURED |
| control on menus / loading screens | NOT RUN: RULES.md rule 1 lets a model see the own trial picture only; the lead may decide | - |

Stop rule 2: `generator` reaches >= 80 % precision with >= 50 % recall on the held-out maps by both counts -> **GO for generator** (as research
evidence; not hand-boxed truth). Every other class: NO-GO at the teacher stage (see the audit).

What is NOT verified: no hand-drawn boxes exist; precision and recall are one rater's EYE counts on 64 boxes and 36 pictures, recall of
DISTANT generators is unmeasured, box tightness is not scored (piston-row and generator-plus-character boxes count as right), the threshold
band check used 96 validation crops.

### ONNX and the app's path
- Export: `rfdetr` `export()`, opset 17, 107.6 MB, input `input` 1 x 3 x 384 x 384, outputs `dets` 1 x 300 x 4, `labels` 1 x 300 x 3
  (generator, the training's "ignore", spare; the learner reads only the card's classes).
- ONNX vs torch, 50 held-out pictures, same preprocessing: the same number of boxes >= 0.10 in 50 / 50, largest corner difference 0.001 px
  (raw outputs of low-score queries differ up to 0.87 in logit: query order of near-ties). DirectML vs CPU: same boxes >= 0.30 in 200 / 200.
- Through `nets.open_net` (card, licence and hash gate) and `object_sightings.preprocess/decode`: CPU at 2 threads 539-548 ms per picture,
  DirectML 15.7-16.7 ms per picture (model only, MEASURED on 200 / 2 661 / 3 559 pictures).
- Card and install: `tools/install_net.py` into a throw-away user folder (scratch) - "installed object_detector generator-1 (Apache-2.0)".

### The learner on three copied held-out sessions (CPU, 2 threads, scratch user folder, MEASURED)
| session | pictures | time | ms / picture (decode + model) | sightings | evidence |
|---|---|---|---|---|---|
| 2026-11-09_225642 (2 trials) | 590 | 330 s | 560 | 83 | 22 kB |
| 2026-12-14_210756 | 397 | 223 s | 560 | 115 | 31 kB |
| 2026-12-16_123024 | 471 | 356 s | 756 | 101 | 26 kB |
Private bytes: 55 MB before, 189 MB with the model loaded, 263 MB peak over 40 pictures. So about 4-6 min of 2 CPU cores per match in the
digest worker (DirectML would be about 8 s per match, but the worker runs beside the game's next trial only when paused - the lead decides),
and 20-30 kB of evidence per match. Registering it would put this bill on every new session and, through `input_stamp`, on every session whose
pictures are kept (about 78 trials: about 6 h of 2 cores once).

## Not done
- Step 7 (does the bearing of a detected generator from the placed route point at a generator the player later repaired, against a
  randomly turned route): not started - the time went to the teacher audit and the held-out score. It is the next experiment; the learner's
  `sighting` items (time, box) plus the trial's placed route and the camera heading give the bearing (box centre x -> angle through the hfov
  of the session, `trial_pictures` items carry `hfov`).
- A hand-boxed test set. The scores above are EYE counts of boxes and pictures, not IoU against drawn boxes.
- Classes other than generator, and the killer shack: the zero-shot teacher cannot box them on this game (audit above).

## What the detector would need from the OWNER (only if the lead wants more than generator)
- For pallet, locker, hook, exit gate, window (vault), chest, totem, killer shack: hand labels. A small tool that shows a kept picture with
  the teacher's proposals and asks "right / wrong / missing" per box (no drawing) would give 200 checked pictures in about 30-40 min (GUESS:
  6-10 s per picture); drawing missing boxes doubles that. 200 pictures give roughly 50-150 boxes per common class (pallet, locker, window)
  and too few for hook / gate / totem / chest / shack, which need a filtered sample (the timeline's UNHOOK / gate / CLEANSE moments) of
  about 100 pictures each, about 15 min per class.
- For generator: nothing is needed to use it as research evidence. Before it may steer anything, 100 hand-checked held-out pictures with
  distant generators (the unmeasured part).

## Licences (READ) and the models budget
OWLv2 base (Apache-2.0, 593 MB) and RF-DETR Nano COCO weights (Apache-2.0, 350 MB) are in `scratchpad/models/`; Grounding DINO base
(Apache-2.0, 892 MB) was downloaded, judged useless and deleted. Our model file: 107.6 MB ONNX, trained here.


## Round 2 (lead's brief of 2026-12-17 night): GPU, bearing, range, what a sighting is worth on the map

Stop rules: the lead's, as given in the brief BEFORE any run of this round (range: worse than 30 % at 10 m = bearing only; map:
median miss under 5 m at ranges up to 20 m AND at most half the controls' hit rate). Material: a fresh copy of the owner's
knowledge folder (85 sessions, 81 trials with kept pictures, 26 121 pictures; `trial_tracks`, `mouse_yaw`, `map_layout`, labels)
in the lane's scratch, `DBM_USER_DIR` pointed there. Main merged first (`3b4bccd`).

### Step 1: the learner on the graphics card (MEASURED, this laptop, RTX-class GPU through DirectML)
- `object_sightings` asks `open_net(..., gpu=True)` and falls back to two CPU cores (`load_detector`). The model is held by one object
  per session (`_GpuHold`): each checkpoint runs the worker's wait on a helper thread; a wait longer than 0.25 s (the game needs the
  machine) drops the model BEFORE the wait goes on and opens it again afterwards; the session's end drops it too. Tests with a fake
  net: a long pause frees the model (weak reference dead during the pause), a short one keeps it (opened once), CPU fallback.
  `version` 2 (the scan item carries `provider`).
- All 81 kept trials (79 sessions, 26 121 pictures): **433 s in all (7.2 min), 16.6 ms a picture with decoding, 11.7 ms the model**,
  5.3 s per trial. The same NUMBER of sightings as the CPU run on the session both measured (83 on 2026-11-09_225642; boxes
  DirectML vs CPU were compared in round 1: 200 of 200 pictures).
- Sightings per trial: median 48, p10 18, p90 94, max 115; one trial with none. 4 255 in all.
- Video memory (`nvidia-smi`, whole card, nothing else running; 46 MiB idle): **272 MiB while loaded (+226), 117 MiB 4 s and 8 s
  into a simulated pause and after the session (+71), 46 MiB again once the process ended.** The 71 MiB are what
  onnxruntime-directml keeps per PROCESS (its DirectML / D3D12 device); dropping the session does not return them and the Python
  API has no call that does. Holding nothing through a trial would need the GPU work in a child process that ends at the pause, or
  the worker restarting after a GPU learner (lead's call; the worker is already a process of its own).
- (First measurement was wrong and is not used: its scripted pause sat in the second wait of a checkpoint, after the release point.)

### Step 2: bearing from a box (MEASURED; both FOVs shown)
Bearing of a box centre = atan((2 cx - 1) tan(hfov / 2)). Two FOVs: the ini (desktop 95, laptop 87) and lane m20/scripted's
measured picture FOV (desktop 95.4, laptop 96.1; the laptop's ini is 14 % off).
- **REPAIR scatter** (largest generator box during a generator stop): desktop 386 of 479 pictures with a box, median +0.5 deg, half
  within 9.8-9.9 deg, IQR -8 / +13, 37 % within 5 deg; laptop 1 926 of 2 325, median -2.1 (ini) / -2.4 (measured), half within
  11.4 (ini) / 13.4 (measured), IQR +-11.5 / +-13.3, 20-23 % within 5 deg. The generator is NOT within a few degrees of straight
  ahead: it is next to the own character, wherever the camera looks. **Which FOV it prefers: neither** - the median is near 0 under
  both and the FOV only stretches the spread.
- **Approach runs** (pictures of the last 20 s before a generator stop, same piece; the generator 1.5 m beyond where she stood, along
  her last metre walked; the camera 3 m behind her - both chosen on the training maps' sessions, D >= 5 m). Share of pictures in
  which the approached generator (in view by dead reckoning) is boxed within 12 deg, and the error of those:

| distance | laptop, training maps | laptop, held-out maps | desktop, training maps |
|---|---|---|---|
| 2-5 m | 76 % boxed, median abs 8.6 deg (ini) / 12.6 (measured) | 80 %, 3.3 / 6.8 | 66 %, 12.7 |
| 5-10 m | 40 %, 6.7 / 7.9 | 45 %, 4.5 / 5.8 | 38 %, 6.3 |
| 10-20 m | **4 %**, 16-19 | **3 %**, 10-11 | **1 %** (1 picture) |
| 20-40 m | 4 %, 26 | 5-6 %, 38-43 | 2 % |

  Control: a random expected bearing finds a box within 12 deg in 3.7-3.9 % of the same pictures - beyond 10 m the "boxed" share is
  at the control's level. On one fixed set of pictures (one box, every camera distance in view; no matching window) the median
  |error| is 12-15 deg on the laptop (n = 92) and 5.6-11 deg on the desktop (n = 13) for every FOV from 87 to 100 and camera distance
  0-6 m: dead reckoning and the generator's place dominate; the data cannot tell 87 from 96 deg (laptop 12.1 vs 13.6, the narrower
  FOV is ahead within the noise). A least-squares FOV from the matched pairs (D >= 5 m) gives 87 deg on both machines with the
  measured FOV used for matching (laptop CI90 84-90) and 80 with the ini (77-83): it follows the matching window and the camera
  distance, it is not a measurement. **Use lane m20/scripted's measured FOV**; my geometry cannot overrule it.
- Verdict: a box gives a bearing to about +-6-8 deg (median) at 5-10 m when it is the right box; beyond 10 m the generator is
  almost never boxed (the student sees near generators: 33 of 527 held-out boxes were narrower than 15 % of the width).

### Step 3: range from the box width (MEASURED) - verdict: BEARING ONLY
w x D x 2 tan(hfov/2) = k: k = 2.33 m (ini FOV) / 2.61 m (measured FOV), the median over 108-116 matched training-map pictures
(boxes cut by the picture's edge not used). Single-picture range error, median (p90), measured FOV:

| distance | fit: training maps (both machines) | held-out maps, laptop | held-out maps, desktop |
|---|---|---|---|
| 3-7.5 m | 20 % (46 %), n = 108 | 12 % (58 %), n = 16 | 17 %, n = 1 |
| 7.5-15 m | **31 % (54 %), bias +21 %**, n = 24 | 24 % (65 %), n = 8 | 27 %, n = 1 |
| 15-30 m | 77 %, n = 3 | 48 %, n = 1 | - |

With the ini FOV: 21 / 32 / 76 % on the fit set, 18 / 20 / 48 % held-out laptop. At 10 m the larger set is over the 30 % line and
the held-out numbers rest on 8 pictures; at 20 m there are no data (no boxes). The generator is not round: front and side give
different widths.

### Step 4: what a sighting is worth on the map (MEASURED) - verdict: NOT worth building on
- Material: **11** trials hold the player's own keyframes (`Anchor.source == "player"`), not 32: the other 21 review files hold a
  placement without keyframes. 48 generator pins (the player's `generator` points). Pose at the picture's time: the route solved
  through all the player's points (`solve_route`, the truth ledger's `load`), heading = counted heading + solved turn, camera 3 m
  behind her, measured FOV. Only keyed pieces, nothing in a gap. Sanity check of the heading: the sightings AT a generator stop
  (335) point at that stop's pin within a median 22 deg (79 % pass within 5 m) against 63 deg (36 %) turned at random.
- (a) The 152 sightings away from generator stops: median miss 4.4 m, but at a median angle of 41 deg; within 5 m of a pin 39 % -
  **another trial's sightings on the same route: 41 %** (median miss 3.4 m), heading turned at random 15 %. Where she stood 6 m or
  more from every pin (97): 8 % against 11 % (other trial) and 6 % (turned). The "hits" are the pins being near, not the rays.
- (b) Triangulation: 17 clusters in 11 trials (0 or 1 in ten trials, 10 in one), 4 of them within 5 m of a pin, 11 more than 8 m
  from every pin; 4 of 48 pins found. A trial has 7 generators in 1v4 (game rules note 2.5: 7 spawn, 5 to repair; 4 / 2 in
  custom games): the sightings do not recover them.
- (c) Pieces after a carry (20 pieces with other pieces' pins): the player's placement beats all seven turned versions (30-180 deg)
  in 5, all are zero hits in 10, a turned version scores more in 7. Not an answer to the solver's question.
- Why: the kept pictures are about one per 1.5-2 s and most generator boxes are of the generator being repaired or walked to; far
  generators are not boxed; the poses between keyframes and the heading carry metres and degrees of their own.
- **What it is good for**: "a generator is in view / at hand" in a picture (REPAIR proxy 83 % vs 6 % outside), and the bearing of a
  near (< 10 m) generator. Not map evidence. Step 5 (design for `map_layout` / the Routes page and its false-LOCKED bench row): not
  written, as the brief says.

### A person boxed as a generator? (held-out predictions, EYE, all 527 boxes at 0.30 after the furniture filter)
0 of 527 boxes lie on a person alone. Persons INSIDE a generator box are common: the own character working or standing at it (most
of the near boxes) and possibly teammates repairing the same generator (a crouched, dark-clothed figure on about 7 crops of one
trial; from the crops alone I cannot tell her from the own character) - the box is the generator's; nothing about a person is
stored (a sighting is class, box, score, time).
Seen wrong instead (not persons): car wrecks and junk piles, debris walls, an exit-gate-like panel - about 20-25 of 527 (4-5 %),
consistent with the 89-94 % precision. One crop shows red spiked legs in front of a generator (a killer's?) - the box is on the
generator.

### Not verified (round 2)
- The camera distance (3 m) and the generator offset (1.5 m) are fitted, not measured; every approach number depends on them and
  on dead reckoning over 20 s.
- The FOV question is open in MY data (step 2); lane m20/scripted's homography and mouse measurements decide it.
- Step 4 rests on 11 trials and 152 rays; the player's keyframes were placed on a page that showed the program's route (the truth
  ledger's caveat).
- The 71 MiB residual: measured with `nvidia-smi` on the whole card (WDDM shows no per-process figure).

### Scripts (round 2, `detector/`)
`gpu_run.py` (all trials on the GPU, video memory, a scripted pause), `sight_geometry.py` (steps 2-3, `--fov ini|measured`),
`sight_map.py` (step 4, `--in-stops` = the heading sanity check). Outputs live in the lane's scratch only.
