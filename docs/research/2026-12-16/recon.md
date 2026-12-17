# Offline 3-D scan of a map from a hand-placed trial (lane m17/recon, 2026-12-16 night)

Question: with a route the owner placed by hand (camera place and heading known through the whole trial), can the
stored video become a scan of the map - walls, buildings, obstacles with a height, in MAP coordinates?
Code: `localization/scan_map.py` (pure grid, geometry, controls), `tools/scan_map.py` (stages `depth`, `scan`,
`teacher`), local-window experiment `scratchpad/m17/recon/local.py`. Numbers: MEASURED unless tagged. Settings were
chosen on `2026-12-16_130138` (Mount Ormond) and scored once on `2026-12-16_164926` (Dead Sands). Frames and depth
were kept in scratch only. Nothing feeds the live app.

**Verdict: NO-GO for a map-frame scan today.** It does not beat controls that know nothing. Inside 25 s windows the
depth repeats on one of two trials, but it is not right: walked-through places come out as structure more often than
under the random-bearing control. Map-frame pose error (median 2.8 m at the owner's points, about 5 m between them,
lane truth) is far beyond what a repeatable local scan tolerates (about 1 m / 2 deg).

## Method
Depth Anything V2 Small (ONNX, 3 CPU threads, 1 frame/s, about 0.4 s per frame). Each frame's scale comes from either:
- the floor (camera 1.64 m, pitch 14 deg, from m14), or
- ORB points triangulated with the solved poses 1-3.5 s apart.

Map heading = counted camera heading + the solver's `turn`. `turn` already contains psi: cam + turn is off by 0.1 deg
on forward-only straight runs, cam + psi + turn by 119-141 deg. The camera sits 1.8 m behind the character.

The grid has 0.5 m cells: floor (< 0.35 m), structure (0.5-8 m), free (carved along rays), height band, independent
views (10 s apart).

Controls:
- every frame turned to a random bearing;
- the finished scan mirrored or rotated;
- two passes compared with kappa (agreement beyond chance);
- locally: B frames placed at random bearings, or another window's pictures shown at B's poses.

## Table 1 - whole trial in the map frame (ground scale), score vs random-bearing control
| | 130138 (chosen) | 164926 (held out) |
|---|---|---|
| walked cells read as structure (lower = better) | 0.05 vs 0.05 | **0.10 vs 0.05** |
| outer wall (published outline) structure within 1.5 m | 0.87 vs 0.72 | 0.68 vs 0.81 |
| generator: structure within 1 m, 0.9 m ahead at repair start | 2/4 vs 0/4 | 6/6 vs 2/7 (n tiny) |
| pass agreement kappa, 0.5 / 1 / 2 m cells | -0.01 / -0.03 / 0.02 (ctrl -0.03 / -0.01 / -0.07) | -0.02 / 0.00 / 0.01 (ctrl 0.02 / 0.03 / 0.05) |
| main building box: structure share inside / outside | 0.16 / 0.18 | - (no box seen) |
| frames < 5 s from an owner's point: walked-as-structure | 0.088 vs 0.148 | 0.070 vs 0.079 |

Two other depth sources were worse:
- motion-derived scale: walked-as-structure 0.25 vs 0.16 on 130138;
- lane depth's teacher (MapAnything, rescaled to 1.70 m by the floor height): 0.415 vs 0.113 on 130138.

## Table 2 - local scans (25 s windows; A = first 10 s, B = last 10 s, so at least 5 s apart; same frame)
kappa A vs B; the controls are B at random bearings ("rand") and another window's pictures at B's poses ("other").

| | 130138 (11 windows) | 164926 (18 windows, held out) |
|---|---|---|
| everything from 0.5 m, 0.5 m cells | 0.008 (rand 0.023, other 0.045) | **0.201** (rand 0.036, other 0.073) |
| everything, 1 m cells | 0.027 (0.020, -0.010) | **0.211** (0.064, 0.056) |
| tall only (> 1.2 m), 0.5 m cells | 0.046 (0.019, 0.031) | **0.223** (0.053, 0.074) |
| walked later in the window = structure (real vs rand) | 0.151 vs 0.125 | 0.158 vs 0.125 |
| 164926, B moved by 1 m / 2 deg, 0.5 m cells | | 0.100 (1 m cells 0.169) |
| 164926, B moved by 2 m / 5 deg | | 0.089 (rand 0.060) = control |
| 164926, B moved by 5 m / 10 deg | | 0.005 |

Frames whose motion and floor scales agree within 20 %: 31 of 319 and 36 of 531. That is too few: no window had two
in both A and B, so that row could not be scored. Tall things agree slightly better than everything (0.22 vs 0.20).

## Causes, with one number each
- **Depth, the first bottleneck.**
  - Locally, where pose cannot be the cause, agreement is chance on Ormond (0.01-0.05) and real on Dead Sands (0.20).
  - Even there, walked-later places read as structure more often than under the control. The scan repeats a bias:
    sloped ground or dunes lifted above 0.5 m by a scale error.
  - Motion scale exists in 46 % of frames, its spread within a frame is 21 %, and against the floor scale the median
    ratio is 0.69 (p90 factor 5.9).
- **Pose, the second bottleneck.**
  - Heading is fine: picture vs pose rotation over about 1 s agrees to a median 1.3 deg (control 11.2) / 1.2 deg
    (control 4.5).
  - Place is not: the route misses the owner's own points by a median of 2.2 / 2.8 m (p90 3.9 / 5.5).
  - The local test says a scan tolerates about 1 m / 2 deg. At 2 m / 5 deg it is at control level.
- **Coverage.** 29 % / 33 % of seen cells have 2 or more independent views. The median frame-to-frame turn at 1 frame/s
  is 37 deg.

## What the next trial needs
- **From the owner:**
  - an exact point every 10-15 s along the whole route, not only at generators; the pose is good only within about
    5 s of a point;
  - a few slow straight walks of 3-5 s with the mouse still, past buildings and walls;
  - the same building passed twice from different sides at least 30 s apart.
- **From the program:**
  - depth whose scale is fixed by motion in most frames: about 6 fps rather than 1, with tracks rather than 1 s ORB
    jumps;
  - a floor model that allows slopes;
  - a visual-odometry correction between the owner's points, to get the map-frame error under 1 m.
- Until then, the 3-D map should not show scanned walls. Wall pieces (`scan_map.wall_segments`) exist but are not wired.
