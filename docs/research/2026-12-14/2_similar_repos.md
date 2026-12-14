# R2 - what other open-source projects can teach a no-minimap position estimator

Date: 2026-12-14. Research only; nothing in the repo was changed, no cloned code was run.
Sources were read as raw files into `r2_similar_repos/src/` (single files, no clones) or as READMEs.

**How to read the marks**
- **[SRC]** = I read the source file(s) named. **[README]** = README / licence text only.
- **[META]** = only the public repo metadata (licence field, description) was checked. Treat every technical
  statement about a [META] repo as **UNVERIFIED**.
- **UNVERIFIED** in a sentence = from memory or inference, not confirmed by reading a primary source.
- All runtime costs are the authors' published numbers where quoted, otherwise my estimates (marked).
  None was measured on the target PC.

**Licence rule of thumb for a distributed exe:** MIT / BSD / Apache-2.0 can be used with attribution.
GPL-3.0 / AGPL = ideas only, never code. "No licence" = all rights reserved = ideas only.
CC-BY-NC weights cannot ship.

---

## 0. The short version

Nobody found does what this app does. Every screen-based position tracker I could find matches an
**in-game minimap** against a known map image (Genshin, Apex), or
gets coordinates from a file / addon / API (Tarkov logs and screenshot events, WoW addon pixels, New
World through Overwolf, Trackmania OpenPlanet). One 2026 paper tries screen-only navigation in a 3D game without a minimap and concludes
it is not reliable. So there is no ready-made localiser to copy.

What does transfer is narrower and comes from three places:
1. **Robotics / computer vision**: an *absolute* heading sensor from straight structure lines
   (Manhattan-world vanishing points), and rotation from epipolar geometry instead of screen shift.
   Neither has been tried in this repo (no hit for "vanishing", "Manhattan", "essential" in code or docs).
2. **Mouse-sensitivity tooling and Unreal Engine's input code**: Unreal's default mouse smoothing is a
   concrete, checkable candidate for the unexplained 11 % turn-rate scatter.
3. **The two DBD HUD tools**: how they handle HUD scale / aspect ratio, the TAB-menu map text, and a
   ten-language map-name table under Apache-2.0.

---

## 1. Repos studied

| # | Repo | Licence | Read | What it does / what was learned |
|---|---|---|---|---|
| 1 | [H4RDC0RN/dbd-overlay](https://github.com/H4RDC0RN/dbd-overlay) (C#) | Apache-2.0 | SRC: `Core/ImageProcessing/ImageReader.cs`, `Core/Extensions/BitmapExtensions.cs`, `.../Languages/LanguagesManager.cs`, `MapNamesContainer.cs`, `AutoMode.cs` | DBD map name by Tesseract OCR. Two regions as screen fractions: intro title "Auto" `(x .04, y .81, w .56, h .05)`, Esc/TAB panel "Manual" `(x .34, y .80, w .32, h .08)` whose text is `REALM - MAP\n`. OCR is retried over a sweep: upscale 1-3x and binarise at sum(R+G+B) thresholds 750 -> 300 in steps of 50 until the text parses. Survivor status = binarised crop compared pixel-wise with stored icons, accept > 0.9, edge-triggered per survivor. Ships map names for 10 languages (deu, eng, spa, mex, fra, ita, pol, por, tur, rus) and the TAB heading ("MAP INFO", "KARTENINFO", ...). |
| 2 | [olm1ghty/dbd-hook-counter](https://github.com/olm1ghty/dbd-hook-counter) (C#) | **none** (ideas only) | SRC: `Scaler.cs`, `ScreenChecker.cs`, `SurvivorStateHooked.cs`, `SurvivorStateUnhooked.cs`, `GameStateManager.cs`, `GameSettings.cs`, README | Killer-side hook counter. HUD read by EmguCV `MatchTemplate(CcoeffNormed)` on greyscale, thresholds 0.5-0.6 (0.75 for the colour "blood splatter" = next hook stage). **`Scaler.cs` is the interesting file**: all ROIs are authored at 2560x1600 and transformed by resolution x user-entered HUD scale (70-100 % in 5 % steps), X anchored left, Y anchored to the **bottom of a 16:9 safe area** (black-bar offset computed for 16:10), menu items anchored bottom-right with the separate Menu scale. Templates are resized with `Inter.Area`. HUD presence = hook/mori icon template; 10 consecutive misses = HUD gone, and no unhook is accepted while it is missing; a 3 s "temporary pause" stops monitoring (its trigger was not read). |
| 3 | [GengGode/cvAutoTrack](https://github.com/GengGode/cvAutoTrack) (C++) | MIT | SRC: `algorithms.rotation.h`, `algorithms.visual.odometer.h`, `filter/filter.kalman.h`, `genshin.match.position.cpp`, `SurfMatch.cpp` (scan) | Genshin minimap -> world map. SURF keypoints of the whole map cached; minimap matched with ratio test + `estimateAffinePartial2D(RANSAC)`. Camera heading from a **polar unwrap** of the minimap's view cone: two edges found, accepted only if they are 90 +- 15-20 deg apart, else the last value is kept. ORB "odometer" between consecutive minimaps is the *control input* of a Kalman filter; global match is the measurement; "odometer failed but global match succeeded" = teleport -> filter re-initialised. |
| 4 | [babalae/better-genshin-impact](https://github.com/babalae/better-genshin-impact) (C#) | GPL-3.0 (ideas only) | SRC: `GameTask/Common/Map/CameraOrientation.cs`, `Maps/Base/SceneBaseMap.cs`, `SceneBaseMapByTemplateMatch.cs` (scan) | Same problem, bigger project (an automation bot; only the vision part was read). SIFT with map split into blocks, **local search around the previous position first, global fallback**; second path = coarse masked template match then exact match. Camera heading from a predictor that returns a confidence (`PredictRotationWithConfidence`; whether it is learned was not read); below 0.2 it falls back to a second method. |
| 5 | [overtrack-gg/overtrack-cv](https://github.com/overtrack-gg/overtrack-cv) (Python) | AGPL (custom text; ideas only) | SRC: `games/apex/processors/minimap/minimap_processor.py` (scan), README, LICENSE | Apex / Overwatch / Valorant stat tracker, screen only. Minimap is first passed through a small **learned filter (TFLite)** into a canonical image, then template-matched against a pre-filtered map; compass bearing read by OCR and range-checked 0-360; two hypotheses (minimap rotates / does not) are both scored and the better kept. Architecture: a pipeline of per-state "processors" behind short-circuits, each with a `samples/` folder of frames it is run against. |
| 6 | [Toufool/AutoSplit](https://github.com/Toufool/AutoSplit) (Python) | GPL-3.0 (ideas only) | SRC: `src/compare.py` | Speedrun auto-splitter. Masked image comparison three ways (L2 norm, 8x8x8 colour-histogram Bhattacharyya, pHash) normalised to 0-1, plus Tesseract text with Levenshtein ratio on lower-cased text. Code comments document two traps (section 3). |
| 7 | [KovaaK/SensitivityMatcher](https://github.com/KovaaK/SensitivityMatcher) (AutoIt) | GPL-3.0 (ideas only) | SRC: `SensitivityMatcher.au3`, `HelpMessages.au3` (scan) | Measures a game's degrees per mouse count by **bracketing**: repeat N full turns, mark over- / undershoot, keep an upper and lower bound; error shrinks with the number of turns. It **sends synthetic mouse input** - forbidden here - but the bracketing maths and its warnings transfer. |
| 8 | [felix-ch/f3loc](https://github.com/felix-ch/f3loc) (Python) | **none** (ideas only) | SRC: `utils/localization_utils.py`, `eval_filtering.py` (scan), README | Image -> 2D floorplan localisation (CVPR 2024). A network predicts a 1-D row of "floorplan depths"; `get_ray_from_depth` resamples it to 11 rays 10 deg apart; `localize` compares them with a precomputed per-cell, per-orientation ray table by L1 distance, `exp(-L1/40)`; `transit` is a histogram filter (grouped convolution per orientation). Structurally the same as this repo's `StartPoseGrid`. |
| 9 | [cvg/VP-Estimation-with-Prior-Gravity](https://github.com/cvg/VP-Estimation-with-Prior-Gravity) | MIT | README | Vanishing points of a Manhattan world when gravity is known. Solver table: calibrated image + known gravity = `calibrated_100g` (**one line is a minimal sample**). Needs CMake + Ceres to build; line detectors LSD (pytlsd) or DeepLSD. |
| 10 | [trackmania-rl/tmrl](https://github.com/trackmania-rl/tmrl) | MIT | SRC: `custom/tm/utils/tools.py` (`Lidar`, partly) | "LIDAR from pixels": 19 beams from a fixed road point walk outward until a pixel is darker than a threshold. Other observations come from an OpenPlanet socket (game API), not from vision. |
| 11 | [openai/Video-Pre-Training](https://github.com/openai/Video-Pre-Training) | MIT | README | Inverse dynamics model: predicts the keys and mouse movement a player made from video alone. README: the released script "is designed to be a demo of the IDM, not code to put it into practice". |
| 12 | [Nortrom1213/VisualNavigation](https://github.com/Nortrom1213/VisualNavigation) + [arXiv 2602.18981](https://arxiv.org/abs/2602.18981) | MIT | README + abstract | The only screen-only, no-minimap 3D-game work found (Dark-Souls-style levels). Detects "transition points" and drives a state machine; milestones by template matching. Authors: the visual model limits reliability; pure vision is "unlikely to be a general solution". It navigates, it does not localise. |
| 13 | [the-hideout/TarkovMonitor](https://github.com/the-hideout/TarkovMonitor) | GPL-3.0 | README | Position comes from the game's own log files and screenshot events, not from vision. Not transferable (DBD's log is encrypted and stays that way). |
| 14 | [Xian55/WowClassicGrindBot](https://github.com/Xian55/WowClassicGrindBot) | none | README | A Lua addon inside the game paints state into pixels; the bot decodes them and sends input. Not transferable (DBD has no addon API) and it is an input bot. |
| 15 | [CptWesley/NewWorldMinimap](https://github.com/CptWesley/NewWorldMinimap) | - | README | Position from Overwolf's game-events API, not from the screen. Not transferable. |
| 16 | [trOOnies/dbdie_ml](https://github.com/trOOnies/dbdie_ml) | GPL-3.0 | README | DBD end-scorecard extraction with per-field croppers and classifiers. Post-match only; confirms the "crop by settings, classify per crop" pattern. |
| 17 | [cvg/LightGlue](https://github.com/cvg/LightGlue) | Apache-2.0 (code + LightGlue weights) | README | Matcher for SuperPoint / DISK / ALIKED / SIFT features. 150 FPS at 1024 keypoints on an RTX 3080 (compiled), 20 FPS at 512 keypoints on an i7-10700K CPU. **SuperPoint weights carry a restrictive licence** - use ALIKED or DISK. |
| 18 | [verlab/accelerated_features](https://github.com/verlab/accelerated_features) (XFeat) | Apache-2.0 | README | Learned keypoints + 64-D descriptors; "real-time sparse inference on CPU for VGA images (i5 laptop)", > 150 FPS single-image on GPU; optional LighterGlue matcher; semi-dense mode. |
| 19 | [Shiaoming/ALIKED](https://github.com/Shiaoming/ALIKED) | BSD-3-Clause | README | Light keypoint/descriptor net, models `aliked-t16 / n16 / n16rot / n32`; pairs with LightGlue. |
| 20 | [gmberton/EigenPlaces](https://github.com/gmberton/EigenPlaces), [CosPlace](https://github.com/gmberton/CosPlace), [MegaLoc](https://github.com/gmberton/MegaLoc), [VPR-methods-evaluation](https://github.com/gmberton/VPR-methods-evaluation) | MIT (all four) | README (EigenPlaces, MegaLoc); META (others) | Place-recognition global descriptors. EigenPlaces is trained for viewpoint robustness; ResNet-18 with 256/512-D output exists. MegaLoc outputs 8448-D. The evaluation repo wraps 10+ models behind one switch - a ready harness. |
| 21 | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | Apache-2.0 code; **only the Small weights (24.8 M params) are Apache-2.0**, Base/Large/Giant are CC-BY-NC | README | Relative monocular depth; separate metric-depth fine-tunes exist. |
| 22 | [facebookresearch/OrienterNet](https://github.com/facebookresearch/OrienterNet), [google-research/snap](https://github.com/google-research/snap) | CC-BY-NC (model + weights) / Apache-2.0 | README | Image -> 2D map localisation against OpenStreetMap rasters. Needs a semantic map of what is visible; DBD maps have only an outline. Not transferable. |
| 23 | [princeton-vl/DPVO](https://github.com/princeton-vl/DPVO), [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM), [luigifreda/pyslam](https://github.com/luigifreda/pyslam), [UZ-SLAMLab/ORB_SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) | MIT / BSD-3 / GPL-3.0 / GPL-3.0 | META (DPVO README: Ubuntu + CUDA only) | Full visual odometry / SLAM. See "will not transfer". |
| 24 | [AnyLoc/AnyLoc](https://github.com/AnyLoc/AnyLoc), [amaralibey/MixVPR](https://github.com/amaralibey/MixVPR), [serizba/salad](https://github.com/serizba/salad), [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | BSD-3 / none detected / GPL-3.0 / Apache-2.0 | META (DINOv2 README: ViT-S/14 = 21 M params) | Heavier or licence-encumbered place recognition. DINOv2 ViT-S is the only small permissive backbone here. |
| 25 | [borglab/gtsam](https://github.com/borglab/gtsam), [ros-navigation/navigation2](https://github.com/ros-navigation/navigation2) (AMCL), [cvg/DeepLSD](https://github.com/cvg/DeepLSD) (MIT), [iago-suarez/ELSED](https://github.com/iago-suarez/ELSED) (Apache-2.0), [RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0) | see cells; GTSAM and nav2 licence fields read "NOASSERTION" | META | Back-end / helper libraries named in section 2. |

Also looked for and **not found**: a PUBG or Valorant minimap *position* tracker worth reading, a
Minecraft position-from-screen project without F3, a vision-only Elden Ring / Zelda tracker (the ones I
know of read memory or emulator state - UNVERIFIED, not studied), a vision-only OSRS localiser
(`kelltom/OS-Bot-COLOR` has moved; not studied). Sentdex/pygta5 (MIT), farzaa/DeepLeague (no licence)
and Oleffa/LeagueAI (GPL-3.0) were checked at metadata level only: lane following and minimap icon
detection, nothing for this problem.

**Exists, excluded:** DBD auto-skill-check, ESP and memory-reader projects and the object-detection
datasets built for them turn up in every search. None was opened or linked.

---

## 2. Ranked: the most transferable techniques

Confidence = my estimate that the technique yields a measurably useful signal **on the recorded DBD
trials**, not that it works in general.

### 1. Manhattan-world compass: absolute heading (mod 90 deg) from structure lines - confidence ~55 %
- **What.** Border walls are axis-aligned 8 m sections and tiles sit on a square grid (docs/RESEARCH.md
  section 1), so walls, fences, shack and building edges run along two map axes. Horizontal 3-D lines of
  one family meet in a vanishing point on the horizon; its image x gives the camera's azimuth relative to
  that family: `a = atan((x_vp - cx) / f)`. With zero camera roll and known focal length (FOV setting 95
  deg horizontal, already established) a **single line segment votes for an azimuth**. A histogram of
  votes folded to 0-90 deg has one peak = camera yaw relative to the map grid, modulo 90.
- **Where.** `cvg/VP-Estimation-with-Prior-Gravity`, solver `calibrated_100g` (MIT; README only read -
  the 1-line solver is a few lines of maths, re-implement rather than build its CMake/Ceres stack). Line
  segments: OpenCV LSD, ELSED (Apache-2.0) or DeepLSD (MIT, wants a GPU).
- **Cost (estimate, UNVERIFIED).** LSD or ELSED on a 640 px grey frame: a few ms on one core; 2-5 Hz is
  enough -> 1-3 % of a core. No model, no GPU.
- **Input.** Grey frame, HUD + character masked (`view_shift.StaticMask`, `PLACE_MASK_OUT` exist), camera
  pitch (from vertical lines' vanishing point, or a small search over the horizon row).
- **Plugs in as.** An absolute heading measurement, period 90 deg. The dormant
  `HeadingAnchorObserved` -> `TurnScaleEstimator.anchor` path is the consumer for the turn scale, but the
  larger win is **psi**: the outline grid searches 90 heading bins (`PSI_STEP_DEG` 4); a compass leaves 4.
  It also replaces "heading lost" after a carry with 4 hypotheses, or with none if lines stay visible
  through the carry (the heading audit measured 3-4.5 deg per 0.2 s while carried - far below the 45 deg
  per sighting at which the fold would be lost).
  Contract change (lead): a period field on the anchor event, and psi must be corrected, not only k -
  the virtual-moon bench improved the turn scale (1.3 % -> 0.2 %) but not the position, and by design it
  never corrected psi.
- **Failure modes.** No straight structure in view (open forest, swamp, corn), fog and darkness killing
  contrast, sloped roof lines, diagonal assets (car piles, rocks), a main building not on the grid
  (**whether every DBD structure is grid-aligned is UNVERIFIED** - tiles "can rotate", I assume by 90 deg
  steps). A wrong pitch biases the azimuth. A confident wrong peak rotates every hypothesis together: the
  wrong-LOCKED risk the gotchas warn about.
- **Bench.** Exactly the sky-compass test in docs/MAP_DETECTION.md: per frame `z = compass azimuth`,
  `(counts x deg/count - z) mod 90` must be far more concentrated than the shuffled-yaw null, per trial,
  between carries. Then: fitted deg/count per trial vs the three closures (0.1043 / 0.1078 / 0.1161); the
  jump across the Azarov carry vs the place lane's +139 / +165 (mod 90: 49 / 75); the carry-free losses
  (Chapel +10.7, Ormond +18.2, Toba -19.5). Before arming: `bench_global` rows with a compass that is 20 %
  outliers locked to a 45-deg structure, and one with a pitch bias; 0 % false LOCKED required.

### 2. Check Unreal's mouse smoothing before modelling the turn rate any further - confidence ~35 % that it explains the scatter, ~75 % that it is switched on
- **What.** Unreal's `UPlayerInput::SmoothMouse` runs on mouse axes when
  `bEnableMouseSmoothing` is set, and **the engine default is true** (`BaseInput.ini`, call site
  `PlayerInput.cpp` - confirmed on a third-party cvar index, not in Epic's gated source). Community posts
  say DBD ships with it on and recommend `bEnableMouseSmoothing=False` in `Input.ini` under
  `[/script/engine.inputsettings]`. From memory (**UNVERIFIED - I could not open the function body**) the
  function rescales each frame's movement by `DeltaTime / (MouseSamplingTime x SampleCount)`, with the
  sampling time estimated at run time. That is not count-conserving: the degrees per count then depend on
  the game's frame time and on how many mouse reports arrive per frame.
- **Why it matters here.** It would produce exactly the two open observations in docs/LOCALIZATION.md:
  per-frame gain falling with turn speed (0.108 -> 0.065), and three self-consistent trials that disagree
  by 11 % with "the game's frame rate on that map" already listed as a candidate.
- **Where.** Sensitivity tools treat `yaw = counts x constant` as valid only with smoothing and
  acceleration off; `KovaaK/SensitivityMatcher` `HelpMessages.au3` warns that the send rate must not
  exceed the frame rate and that non-raw-input games clip large per-frame movements.
- **Cost.** None at run time. The app already reads the game's ini files (`gamelink/game_config.py`).
- **Plugs in as.** (a) Read and show the three flags (`bEnableMouseSmoothing`, FOV scaling, view
  acceleration) on the calibration page. (b) If smoothing is on, the honest model is a per-trial (really
  per-frame-rate) rate, which mouse_yaw v4/v5 already approximates with tau = 5 %. (c) Whether the owner
  turns smoothing off in his own `Input.ini` is his decision and a fair-play question for him, not
  something the app may do.
- **Will not transfer.** Sensitivity Matcher's method itself (it injects input).
  Its *bracketing* does: N consecutive full turns bound the rate N times tighter than one - the 720-deg
  Mother's Dwelling window is already used that way.
- **Bench.** `tools/bench_turn_rate.py` plus two columns per closure: game frame rate (capture fps is a
  proxy) and mouse reports per frame in the window. One deliberate recording - the same full turn at two
  frame-rate caps - decides it; this is the recording the m9 report already asks for.

### 3. Rotation from epipolar geometry instead of screen shift - confidence ~50 %
- **What.** The heading audit found frame-pair "yaw" is not one number because the camera orbits the
  character (far scenery x D/(D+r), pivot object ~0). Screen shift mixes rotation and parallax; the
  essential matrix separates them. Track points (KLT), `cv2.findEssentialMat` (5-point + RANSAC) with the
  known intrinsics, `cv2.recoverPose` -> rotation, take yaw. Because roll is zero and pitch is small, a
  cheaper variant is a 1-D search over yaw that maximises epipolar inliers.
- **Where.** OpenCV (Apache-2.0) only. Reference pipelines: `uoip/monoVO-python` (no licence, [META]),
  pySLAM (GPL) - ideas only; the calls are standard.
- **Cost (estimate, UNVERIFIED).** 300 KLT points at 640 px + RANSAC: 3-6 ms per pair on one core. Only
  needed while the camera is not the player's (carried, intro fly-by) and for audits.
- **Plugs in as.** Yaw rate during `foreign_camera_intervals`, i.e. the heading across a carry, which
  today is simply lost (+139 / +165 deg on Azarov). Not for the turn scale: it would be circular with
  nothing, but it is noisy.
- **Failure modes.** Near-pure rotation makes the essential matrix degenerate - the rotation is still
  recoverable but needs a rotation-only model as the alternative hypothesis; few trackable points in
  fog; motion blur and 15 fps at flicks; moving things (the killer's arm and weapon fill the view when
  carried, grass, other survivors); integrated yaw drifts.
- **Bench.** Gain-free ground truth already exists: over the three accepted own-camera closures the
  integrated visual yaw must read 360 / 720 deg within a few degrees; over the audit's view-pair returns
  it must reproduce the loss (Chapel 7->8 +10.7 etc.) from frames alone. Then the simulator row the audit
  proposed: carry with a known 120-deg turn, LOCKED before / after.

### 4. HUD geometry from the game's own settings, anchored like the HUD is - confidence ~75 %
- **What.** `dbd-hook-counter/Scaler.cs` supports every HUD scale from 70 to 100 % and 16:9 / 16:10 with
  one authored ROI set: X scales from the left edge, Y from the **bottom of the 16:9 safe area**, both
  times HUD scale; menu elements from the bottom-right with the Menu scale; templates resized with area
  interpolation. That tool makes the user type the two scales in; this app can read `HudScaleFactor` /
  `MenuScaleFactor` from the config it already parses.
- **Licence.** None on the repo: do not copy code or its reference coordinates; re-derive the anchor rule
  on the owner's recordings at two HUD scales.
- **Plugs in as.** `capture/regions.py`: one transform instead of a `hud_regions` file per scale. Closes
  "other HUD scales: never seen" cheaply. Nothing for position.
- **Failure modes.** Their constants are for the killer's view of the survivor column and an older
  layout; the survivor HUD's anchors may differ per element (the perk diamonds are bottom-right).
- **Bench.** `tools/perception_probe.py` on one short learn session at HUD 85 % against the same session
  type at 100 %.

### 5. Map name: the TAB/Esc panel, a threshold sweep, and a ten-language table - confidence ~80 % for the table, ~50 % for the region
- **What.** `dbd-overlay/ImageReader.cs`: the Esc/TAB panel shows `REALM - MAP` (their "manual, more
  precise" mode), region about x 34-66 %, y 80-88 % of the screen; OCR is retried over upscales and
  binarisation thresholds until the text parses; Roman-numeral suffixes are repaired
  (`I L | 1 !` -> `I`, `№` -> `IV`, `\/` -> `V`). `MapNamesContainer.cs` holds `REALM.MAP` names in ten
  languages, `LanguagesManager.cs` the panel heading in each.
- **Licence.** Apache-2.0: the tables can be imported with attribution (they are the game's public text).
- **Plugs in as.** Source 4 in docs/MAP_DETECTION.md ("Menu OCR: not started") gets its layout and a
  heading word to key on; registry aliases for nine more languages without a learn session per language.
- **Failure modes.** Last pushed 2026-04: region and names may predate the current patch; the table uses
  ASCII-folded upper case with underscores; whole-line matching (`match_title`) must stay the rule.
- **Bench.** `tests/test_maps.py` alias cases per language; one recording that opens the TAB panel.

### 6. Learned local features in the existing place / view-shift / gate matchers - confidence ~45 %
- **What.** Swap ORB for XFeat (Apache-2.0) or ALIKED (BSD-3) + LightGlue (Apache-2.0). More repeatable
  keypoints in low texture and blur is what these are built for.
- **Cost.** XFeat: real-time on a laptop i5 CPU at VGA per its README. LightGlue: 20 FPS at 512 keypoints
  on CPU. Both fit the digest worker; live only at stop time (a few frames per stop).
- **Plugs in as.** `perception/place.py` (place identity + heading offset between visits),
  `perception/view_shift.py`, the exit-gate sighter (bearing + range).
- **Will not transfer.** "Other side of the same generator" shares no visible surface - no matcher fixes
  that. The asset trap (identical generators on every map) gets *worse* with better descriptors; keep
  the cross-map asset filter. Do not use SuperPoint weights.
- **Bench.** The labelled set exists: 45 same / 412 different pairs; report "same accepted at 0 false
  accepts" (ORB: 8 / 45) and the two hard subsets (returns after > 1 min: 0 / 14; gap >= 10 s: 5 / 24).

### 7. A self-supervised "what would the mouse have done" regressor - confidence ~35 %
- **What.** The inverse-dynamics idea from VPT: learn video -> input. Here the labels are free: on
  own-camera frames the recorded mouse counts are the truth. A small CNN on two stacked low-resolution
  grey frames predicts **equivalent counts**; during a carry it supplies the counts the mouse did not
  make. Predicting in count units sidesteps the flow gain and the orbit parallax (the net learns which
  pixels are far).
- **Where.** `openai/Video-Pre-Training` (MIT) for the idea only; its model is far too large and
  Minecraft-specific.
- **Cost (estimate, UNVERIFIED).** < 1 M parameters, well under 1 ms on GPU or a few ms on CPU; trained in
  the digest worker from the user's own sessions, stored in the knowledge folder (no game art in git).
- **Failure modes.** The carried camera sits on the killer's shoulder: different height and pivot, so a
  distribution shift exactly where it is needed; starved recordings must be excluded from training;
  it inherits the per-trial turn-rate scatter as label noise.
- **Bench.** Leave-one-session-out error in counts per second on own-camera frames, then the same 360 /
  720 closures as technique 3, then against technique 3 on carries (two independent estimates).

### 8. Global place descriptors for long returns - confidence ~30 %
- **What.** One vector per view; cosine similarity instead of keypoint voting. EigenPlaces ResNet-18,
  512-D (MIT) is small and trained for viewpoint change; MegaLoc (MIT, 8448-D) is the strong, heavy
  option; DINOv2 ViT-S (Apache-2.0, 21 M) + VLAD is the AnyLoc recipe at a small size.
  `gmberton/VPR-methods-evaluation` (MIT) is a ready harness.
- **Plugs in as.** Retrieval stage in front of the keypoint verifier in `place.py` (place identity only,
  no heading).
- **Will not transfer as-is.** All are trained on street imagery; here the scene is dark, the pivot
  object dominates the centre and is the same asset everywhere. Mask the lower centre and use the upper
  band, as the audit learned. AnyLoc proper (ViT-G) and SALAD (GPL) are out.
- **Bench.** Same 45 / 412 pairs; this only earns a place if it recognises some of the 0 / 14 long returns.

### 9. One-sided free-space rays against the outline - confidence ~30 %
- **What.** F3Loc matches predicted wall distances to a floorplan symmetrically - that needs a complete
  plan. On an outline-only map interior obstacles are unknown, but they can only *shorten* a ray. So a
  ray that sees free ground out to r metres in direction theta says: the outline is at least r away
  there. A one-sided likelihood over the same (cell, heading) grid, never penalising short rays.
- **Range source.** Ground-plane geometry (fixed camera height: distance = h / tan(angle below horizon))
  at no model cost, or Depth Anything V2 **Small** (Apache-2.0, 24.8 M) scaled on the ground plane.
- **Plugs in as.** Range-to-obstacle lower bounds -> `StartPoseGrid` likelihood (a precomputed
  ray-to-outline table per cell and heading is what F3Loc's "desdf" is).
- **Failure modes.** Fog caps the visible range, so the constraint mostly bites near walls and corners;
  uneven ground and hills break the flat-ground range; a depth model beside the game costs GPU time and
  frame pacing (keep it at <= 1 Hz or offline). F3Loc itself has no licence and assumes indoor scenes.
- **Bench.** Simulator first (truth is known there): a `bench_global` row with simulated rays, 30 % of
  them wrong, 0 % false LOCKED required. On the recorded trials there is no ground truth - only check
  that the posterior's support shrinks while the misfit of the best placement stays near 0.

### 10. Every HUD action as a within-trial landmark, solved as a robust graph - confidence ~40 %
- **What.** ActionSLAM (Hardegger et al., IPIN 2012; abstract read) is this app's "learned spots" idea
  for pedestrians: recognised location-bound actions correct inertial drift in a particle filter; its
  3-D follow-up reports 0.59 m landmark error and 93 % of runs converging, and that more elaborate action
  recognition did not help. Two things to take: (a) use all location-bound actions already read from the
  HUD - totem cleanse, being hooked / unhooking, gate - as loop-closure candidates, not only repairs;
  (b) for the offline cross-trial alignment replace pairwise RANSAC + triangle checks by a pose graph
  with robust (switchable / max-mixture) factors, carries as edges with free rotation. GTSAM is the
  usual library (BSD per its docs; licence field unverified).
- **Failure modes.** Heals are not location-bound; whether hook and totem positions repeat across trials
  is UNVERIFIED (within a trial they are fixed, which is all a loop closure needs).
- **Bench.** `tools/bench_learning.py` (spots correct / wrong) and the false-LOCKED rows; a new closure
  kind needs its own row.

### 11. A sighted-landmark detector for the 3-D view - confidence ~25 %, largest effort
- **What.** A small detector for fixed objects the player can see (generator, hook, exit gate, shack) ->
  `ObjectSighted(kind, bearing, range)` without an interaction. Training data harvested like
  `gate_appearance`: at REPAIR start the generator is at the pivot.
- **Licences.** YOLOX and RT-DETR are Apache-2.0 (UNVERIFIED, from memory); Ultralytics YOLO is AGPL-3.0.
- **Limits.** On outline-only maps a bearing to an object of unknown position is only a within-trial
  SLAM landmark. It must never detect the killer or other players (fair play). Public DBD detection
  datasets are mostly built for cheats - excluded, and they are game screenshots anyway.

---

## 3. What will NOT transfer (so nobody spends a lane on it)

- **Minimap matchers** (cvAutoTrack, BetterGI, OverTrack): there is no minimap. Only their plumbing
  transfers: local-then-global search, a sanity check on the measured angle, odometry as control with a
  global fix as measurement, re-initialise on teleport - all of which this localiser already has in
  stronger form (grid + particle filter, sensor resetting, carries).
- **Full visual SLAM / learned VO** (ORB-SLAM3, DPVO, DROID-SLAM, pySLAM): GPL for two of four; DPVO is
  Ubuntu + CUDA; monocular scale is unknown; the tracked character and the killer are large moving
  objects in the centre; and the map they build is per trial (procedural tiles), in their own frame -
  it still has to be registered to the outline, which is the actual problem.
- **Image-to-map networks** (OrienterNet, SNAP, LASER, LaLaLoc): need a semantic or geometric map of what
  the camera sees; OrienterNet is CC-BY-NC. Absolute pose regression per map fails for the same reason
  cross-trial place recognition is in doubt: the interior changes every trial.
- **Coordinates from a side channel** (Tarkov logs, WoW addon pixels, Overwolf events, OpenPlanet):
  no equivalent exists for DBD that stays inside the fair-play rule.
- **Pixel "LIDAR"** (tmrl): depends on a black track border under a fixed camera.
- **Heuristic drift elimination** from pedestrian dead reckoning (snap the heading to a dominant building
  direction while walking straight): known to make things worse when the walker is not following a
  corridor (**from memory, UNVERIFIED**), and DBD players rarely run axis-aligned. Technique 1 gets the
  same benefit from what is seen, not from an assumption about how the player walks.

---

## 4. Pitfalls others documented

| Source | Pitfall | Relevance here |
|---|---|---|
| dbd-overlay `ImageReader.HandleBadhamIssues` | Tesseract reads trailing Roman numerals as `I L | 1 !`, `IV` as `№`, `V` as `\/` | Variant suffixes (Badham I-V, Coal Tower I/II) need a repair rule or a digit-confusion table |
| dbd-overlay `GetMapInfo` | One threshold never works for the title: it sweeps 10 thresholds x up to 3 scales | Fog and fire behind semi-transparent text - the same 20 % unreadable counter reads reported in MAP_DETECTION.md |
| dbd-overlay `KillerOverlayController` | Hook state is edge-triggered per survivor (count once on not-hooked -> hooked) and the binarisation threshold is a user setting | Worth comparing with the open 13-hook storm on one slot: their count can only rise on a state change |
| dbd-hook-counter `SurvivorStateHooked` | "additional check to prevent false unhooks"; unhook ignored while the HUD is missing | The HUD vanishing (Esc menu, cut-scenes) must suspend state changes, not produce them |
| dbd-hook-counter README + `Scaler.cs` | Needs Windowed Fullscreen; user must enter HUD and UI scale; 16:10 needs a black-bar offset | Read the scales from config; letterbox maths for non-16:9 |
| Both DBD tools | Ship HUD icon templates (game art) in the repo | Not allowed here - keep harvesting at run time |
| cvAutoTrack `rotation_calculation` | Angle accepted only if the two cone edges are 90 +- 15-20 deg apart; otherwise the last value is reused | A geometric self-check on every heading measurement; a compass (technique 1) needs the same (two peaks 90 deg apart) |
| cvAutoTrack `get_avatar_position` | Odometer invalid + global match valid = teleport -> re-initialise the filter | Same logic as a carry |
| BetterGI `CameraOrientation` | Learned predictor trusted only above confidence 0.2, else classical fallback | Learned sensors (techniques 7, 8) need a confidence and a fallback |
| OverTrack `MinimapProcessor` | OCR'd bearing rejected outside 0-360; rotated / unrotated hypotheses both scored | Range-check every OCR number; score alternatives, do not assume |
| AutoSplit `compare.py` comments | pHash is "not going to be very helpful for large masks"; OpenCV's pHash is inaccurate unless the image is first resized with area interpolation; OCR confuses letter case | Avoid pHash on masked HUD crops |
| SensitivityMatcher help text | Non-raw-input games lose movement above half the resolution per frame; send rate above the frame rate corrupts the measurement; drift "can take many cycles to become observable"; do two sessions and compare | Counts per frame and frame rate belong in every closure record |
| Unreal default config | Mouse smoothing is on by default | Technique 2 |
| LightGlue README | SuperPoint weights have a restrictive licence | Use ALIKED or DISK |
| Depth Anything V2 README | Only the Small model is Apache-2.0 | Do not ship Base / Large |
| Licence fields | hook-counter, F3Loc, MixVPR, WowClassicGrindBot, DeepLeague, monoVO-python: no licence; OverTrack AGPL; AutoSplit, BetterGI, SensitivityMatcher, pySLAM, ORB-SLAM3, SALAD GPL-3.0 | Ideas only from all of these |
| VPT README | The IDM script is "a demo ... not code to put it into practice" | Build a small one, do not adopt theirs |
| arXiv 2602.18981 | Screen-only agents are limited by the visual model; pure vision "unlikely to be a general solution" | Confirms the design here: inputs + map constraints first, vision as a corrector |
| F3Loc `localize` | Symmetric L1 between predicted and map rays | Breaks with unmapped obstacles - hence the one-sided form in technique 9 |
| General (my note) | A model on the same GPU as the game competes for frame time | Prefer CPU at low rate, or the digest worker; measure frame pacing, not only milliseconds |

---

## 5. Suggested order of work

1. **Technique 2 first** - it costs one config read and one comparison column, and it decides how much
   of the turn-rate work is modelling a real, frame-rate-dependent effect.
2. **Technique 1 as a scratch test** with the sky-compass harness on the six recorded trials. One
   afternoon tells whether DBD scenes carry a grid direction. If yes it is the largest single gain
   available: psi from 90 bins to 4, and heading survives carries.
3. **Technique 3** on the same recordings, benchmarked on the closures; it covers the frames where
   technique 1 sees no lines.
4. Techniques 4 and 5 are independent vision-lane chores with no localisation risk.
5. Techniques 6 and 8 share one bench (the 45 / 412 pairs); run both in one pass, offline.
6. Techniques 7, 9, 10, 11 only after 1-3 have been measured.

## 6. What was not done

- No code was run and nothing was measured on the recordings: every "confidence" is a judgement.
- The body of Unreal's `SmoothMouse` was not read (Epic's source is gated; two public mirrors returned
  403). Only the default value and the call site were confirmed.
- [META] repos in the table were not opened beyond their metadata.
- Audio detection in other projects was not surveyed.
- The claim that all DBD structures are aligned to the tile grid is an assumption; technique 1's first
  bench is the test of it.
