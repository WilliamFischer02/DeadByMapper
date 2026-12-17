# Training our own metric depth model (lane depth, M17, 2026-12-16 23:25-00:05)

Result in one line: **no student was trained.** The teacher (MapAnything) is not metric on our masked frames, and the
independent metric reference (motion stereo with a walked baseline) has far fewer than the ~300 frames the lead set as
the floor for training. What was built: teacher depth for the two pinned trials (for lane recon, with its scale
checks), `perception/scan_depth_model.py` (a `DepthSource` that loads an ONNX from a path - not wired on), timings.
MEASURED / READ / GUESS marks every number.

## Teacher: MapAnything (Apache-2.0 code and weights), known intrinsics
- Input: the 16:9 trial picture (16:10 letterbox cropped), 518 px wide, the name column (every candidate layout at the
  recorded HUD scales), the HUD boxes and the own character box blacked out; frames only inside
  `playback.safe_video_windows`. Files and format: `scratchpad/m17/depth/teacher/README.md` (scratch, never in git).
- 5 s windows with 0.5 s between frames FAILED (MEASURED): the camera turns 100-400 deg per 5 s and the model returned
  almost no motion, camera displacement 0.04x (masks black) / 0.10x (masks filled with noise) of the walked distance.
- Black masks shared by all frames pull the poses towards "no motion"; they are filled with fresh noise per frame.
- Dense windows (10 frames over 1.6 s, one per 5 s of the trial), scale checks that do not ask the teacher (MEASURED):

| pinned trial (laptop, FOV 87) | windows | camera height over floor, median (p10-p90) | camera motion / walked distance | kept (height OR walk ok) |
|---|---|---|---|---|
| 2026-12-16_130138 (Mount Ormond Resort) | 90 | 2.11 m (1.63-3.09) | 0.28x (n 30) | 32 |
| 2026-12-16_164926 (Dead Sands) | 125 | 2.41 m (0.97-3.15) | 0.15x (n 51) | 6 |

  Measured camera height on recordings: 1.64-1.73 m (depth.md). "ok" = height 1.45-1.95 m, or walk ratio 0.75-1.33
  (walked distance from lane recon's hand-placed route, camera 2.7 m behind the character, only when it moved >= 3 m).
  So the teacher's depth scale is about +25 to +40 % and varies more from frame to frame than Depth Anything's own, and
  its camera motion is 3-7x too short. **The teacher is no source of metres.** Its depth shape may still be useful
  (recon: rescale per window, never trust `c2w` translation).

### Retest the odometry lane's way (lead's request, 23:43-23:47)
Differences to `m14/odometry/ma_run.py` (READ): they masked ONLY the name column (HUD and own character left in), 504 px,
consecutive recorded frames (about 12 fps, chunks of 32), same pinhole intrinsics from the FOV; this lane masked name
column + HUD + character (about 60 % of the picture black), 518 px, 10 frames over 1.6 s. 12 windows of 30 frames over
2.5 s on low-turn walking stretches of the pinned routes, names-only masks, character masked in the OUTPUT only (the walk
check's heading corrected to cam + turn - `turn` already holds psi, lane recon; that moved the earlier ratios 0.28x ->
0.30x and 0.15x -> 0.15x):

| trial | camera height, per window (m) | motion / walked, per window |
|---|---|---|
| 130138 Mount Ormond | 2.25 1.73 1.73 1.65 1.76 1.39 (median 1.73) | 1.41 1.16 1.08 0.82 1.13 1.04 (median 1.11) |
| 164926 Dead Sands | 2.37 3.16 2.79 2.16 2.69 2.68 (median 2.69) | 2.42 2.34 2.14 1.01 2.01 1.53 (median 2.08) |

So the masks WERE the main fault on Mount Ormond (height and motion right in 4-5 of 6), but on Dead Sands both
independent checks say the teacher's scale is about 1.6-2x too large: the teacher has the same "scale changes with the
map" disease as Depth Anything. Within 15 % / 20 % for "most windows": 4 of 12 heights, 6 of 12 motions - not met, so
per the lead's rule nothing was regenerated and nothing was trained.

## Metric reference that is not the teacher: motion stereo (`tools/bench_depth.py`, from m14/depth)
- Windows: forward key held, mouse still for 1.6 s, picture "moving", healthy/injured, 3 s from any status change.
- Candidate windows before the tracking filters (MEASURED): 45 in 12 training sessions (0-8 per trial); on the held-out
  pinned trials 0 and 5. 45 windows x 1 frame is far below 300 frames: per the lead's rule, **no training on these
  metres.** (Training on teacher depth rescaled to a 1.70 m floor alone was prepared and NOT run: floor-height scaling is
  what left Depth Anything 26-37 % off.)
- Untrained Depth Anything V2 Small on the 5 held-out stereo windows (Dead Sands, MEASURED): per-window scale robust CV
  13 % (n = 5, too few to mean much); model/stereo shape against the window median: 3-6 m 0.78 (CV 23 %), 6-12 m 0.84
  (CV 32 %), 12-25 m 1.27 (CV 41 %). No trained model to compare it with; no swap control was run because no student
  exists.

## Time per frame (MEASURED on the laptop, while other lanes ran; Depth Anything V2 Small ONNX, onnxruntime 1.24)
| input | CPU, 2 threads | DirectML device 0 | DirectML device 1 |
|---|---|---|---|
| 196 x 350 | 154-222 ms wall, 306-425 ms CPU | 158 ms wall | 51 ms wall |
| 280 x 504 | 342 ms wall, 667 ms CPU | 401 ms | 93 ms |

Which DirectML device is the Intel UHD iGPU and which the RTX 5070 is a GUESS (device 0 slow = iGPU). The app ships
CPU onnxruntime only (via rapidocr): 0.3 CPU-s per frame means at most about 0.3 frames per second inside the
perception budget (10 % of one core). A learned depth source for the live scan is only affordable at a low rate.

## What exists for the lead
- `src/deadbymapper/perception/scan_depth_model.py` + `tests/test_scan_depth_model.py`: `ScanDepthModel(path)` is a
  `DepthSource` ("model"): None without a file or runtime, masks HUD / name column / own character in the INPUT and
  returns NaN there, focal-ratio rescale between FOV 87 and 95 (canonical camera from a sidecar JSON), `metric` True only
  when the sidecar says the scale was verified. Nothing is wired; there are no weights to wire.
- `tools/bench_depth.py`, `perception/depth.py`, `perception/depth_stereo.py` taken unchanged from m14/depth.

## Next, if anyone continues
1. More metric reference: motion stereo is starved by "mouse still for 1.6 s" - survivors almost never stop turning.
   Triangulating with the turn known from mouse counts (rotation compensated, as the yaw rate is learned) would turn
   most running seconds into stereo windows. That is the real enabler, not a bigger teacher.
2. Only then train the head (`scratchpad/m17/depth/code/train_head.py`: per-frame affine on frozen Depth Anything,
   sparse stereo points as the metric term, teacher shape optional), holding out whole maps and both pinned trials.

Licences: Depth Anything V2 Small - Apache-2.0; MapAnything (apache variant) - Apache-2.0; all data are the owner's own
recordings. Whether any trained weights may be SHIPPED is the owner's decision.
