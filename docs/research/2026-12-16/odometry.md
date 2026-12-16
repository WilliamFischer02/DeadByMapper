# The picture as the judge of keys and mouse: body motion, odometry, compass (lane m14/odometry, 2026-12-16)

Question (owner, 2026-12-15): the position is keys x an assumed speed and the heading is mouse counts x a turn rate.
Both lie - a key held into a wall counts as walking, the heading is lost in jumps of 10-25 deg. Can the picture tell
(1) whether and how the body moves, (2) give visual odometry good to < 5 deg of heading over minutes, (3) give a cheap
drift-free compass?

Evidence labels: MEASURED (a number on the owner's footage, with the sessions), READ (URL), GUESS.
Data: the owner's learn sessions with video (read only; nothing written under `%LOCALAPPDATA%\DeadByMapper`), the 1920x1080
desktop sessions of 2026-11 and the 2560x1600 laptop sessions of 2026-12 (stored 1280 px wide, 11-15 fps). Starved
sessions (2026-11-10_183932, 224642, 231840) are left out of every rate. Times: seconds since the session's first event.
Frames were looked at only in the lane's scratch folder, portraits / name column blacked out; nothing of them is in git.

<!-- SECTION 1 -->

## 2. Visual odometry / SLAM: what exists, what may ship, what runs here

Licences READ from each project's own LICENSE / model card (URLs below; read 2026-12-15). "Ship" = may go into the
closed-source exe. None of the sources discusses a third-person camera orbiting a character; every method assumes a
static scene, so the character (and the HUD) must be masked - trivial for sparse features, documented for VGGT.

| project | code | weights | ship? | compute (as stated) | notes |
|---|---|---|---|---|---|
| DPVO / DPV-SLAM | MIT | not stated separately (UNVERIFIED) | code yes, weights unclear | CUDA, several GB GPU memory | intrinsics required, no metric scale |
| DROID-SLAM | BSD-3 | `droid.pth`, licence not stated | weights unclear | GPU >= 11 GB | intrinsics required |
| MASt3R-SLAM, MASt3R, DUSt3R | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 (+ dataset terms) | **no** | CUDA (RTX 4090, 15 fps for the SLAM) | study only |
| CUT3R | CC BY-NC-SA 4.0 | unstated, 32 training sets | **no** | CUDA | study only |
| Pi3 / Pi3X | BSD-3 | GitHub README: CC BY-NC 4.0 "strictly non-commercial" (the HF card says otherwise; the two conflict) | **no** without the authors' permission | 1 B params | |
| VGGT | VGGT License (commercial allowed, acceptable-use limits, licence passed on) | `VGGT-1B` non-commercial; `VGGT-1B-Commercial` gated | only the commercial checkpoint | 1 B params, GPU "under a second" | offline at best |
| VGGT-SLAM | BSD-2 | inherits VGGT | as VGGT | GPU | projective ambiguity uncalibrated |
| ORB-SLAM3 | GPLv3 | - | **no** (a paid licence exists) | CPU real time | study only |
| COLMAP / GLOMAP / pycolmap | BSD | - | yes (check linked deps) | CPU, Windows wheels | offline SfM |
| XFeat | Apache-2.0 | in the repo (Apache assumed, UNVERIFIED) | yes (likely) | "real time on a laptop CPU" at VGA | best live front end candidate; no official ONNX |
| LightGlue | Apache-2.0 | Apache with ALIKED / DISK; never with SuperPoint | yes with ALIKED / DISK | ~50 ms per pair at 512 points on a desktop CPU | ONNX: fabio-sim/LightGlue-ONNX (Apache-2.0) |
| ALIKED | BSD-3 | BSD-3 | yes | CPU via LightGlue's torchvision port | |
| DISK | Apache-2.0 | implied Apache | likely | U-Net | |
| SuperPoint | Magic Leap non-commercial | same | **no** | - | also rules out SuperPoint+LightGlue exports |

URLs read: github.com/princeton-vl/DPVO (+ raw LICENSE), arxiv.org/abs/2208.04726, arxiv.org/abs/2408.01654,
github.com/princeton-vl/DROID-SLAM (+ LICENSE), github.com/rmurai0610/MASt3R-SLAM (+ LICENSE.md), arxiv.org/abs/2412.12392,
github.com/naver/mast3r, github.com/naver/dust3r, github.com/facebookresearch/vggt (+ LICENSE.txt),
huggingface.co/facebook/VGGT-1B-Commercial, arxiv.org/abs/2503.11651, github.com/MIT-SPARK/VGGT-SLAM, arxiv.org/abs/2505.12549,
github.com/CUT3R/CUT3R (+ LICENSE), arxiv.org/abs/2501.12387, github.com/yyfz/Pi3, huggingface.co/yyfz233/Pi3,
github.com/UZ-SLAMLab/ORB_SLAM3 (+ LICENSE), colmap.github.io/license.html, colmap.github.io/pycolmap/index.html,
github.com/colmap/glomap (+ LICENSE), github.com/verlab/accelerated_features (+ LICENSE, PR #5), arxiv.org/abs/2404.19174,
github.com/cvg/LightGlue (+ LICENSE, lightglue/aliked.py, lightglue/superpoint.py), github.com/fabio-sim/LightGlue-ONNX (+ LICENSE),
github.com/Shiaoming/ALIKED (+ LICENSE), arxiv.org/abs/2304.03608, github.com/cvlab-epfl/disk,
github.com/magicleap/SuperPointPretrainedNetwork (LICENSE).

What decides it here is not the matcher but the footage (docs/LOCALIZATION.md round 8b, MEASURED there): the view-pair
heading check is deaf for a third of the moments because at 11-15 fps a flick of 150-250 deg leaves NO overlapping view
between two keyframes, and the dense methods above need overlap just as much. A better matcher can only help where views
do overlap but ORB fails - wide-baseline returns (the place lane: 0 of 14 returns after more than a minute recognised).
That is the one question worth a measurement, below. The GPU methods were not run: the owner played on this PC all night
(brief: no NVIDIA GPU while the game runs), and none of the shippable ones is a CPU method at "a few ms per frame".

### 2b. Does a learned matcher find the wide-baseline returns? (MEASURED, CPU, below-normal priority, 2 threads)

The labelled same-place stops of docs/MAP_DETECTION.md (4 desktop trials, 2026-11-09_222643, 225642, 2026-11-10_155752,
165507): 431 frames of the stops at 640x360, HUD / portraits / character masked, seven frames per stop; every pair of
stops within a trial scored by the best frame pair: MAGSAC fundamental-matrix inliers and their spread over the frame
(occupied cells of an 8x8 grid - inlier COUNTS alone are fooled by repeated grass / fog texture). XFeat (Apache-2.0,
weights in the repo; github.com/verlab/accelerated_features, CPU torch) against ORB (OpenCV, 1000 points, ratio test).

| | same-place pairs found at 0 false accepts (276 different-place pairs) | of them returns after > 60 s | ranking AUC same vs different | cost per frame |
|---|---|---|---|---|
| XFeat spread | 3 / 17 | 2 / 10 | 0.75 | 107 ms |
| ORB spread | 2 / 17 | 2 / 10 | 0.58 | 14 ms |

XFeat ranks better but buys one extra pair at the safe threshold, at 7x the cost; neither turns returns into a usable
loop-closure signal (most different-place pairs share fog, grass and the same tile kit, and the best of them out-scores
14 of 17 true returns). This does not support a GPU SLAM run either: a dense method needs the same overlap a sparse
one does, and the footage does not provide it at 11-15 fps (above). Not run: DPVO / DROID / VGGT (GPU forbidden while
the game ran; not shippable or not CPU). GUESS: an offline SfM (pycolmap) over a whole trial would register short
stretches only and break at every flick and carry - worth one try on a recording made at 30 fps with slow turns, not before.

## 3. The cheap absolute compass

**Sky features: already measured negative** (docs/MAP_DETECTION.md round three, five maps): moon-like blobs, the
brightest part of the sky band - no fixed far feature, constant azimuth only while the player stands still. Not
repeated.

**Manhattan vanishing points: built, measured, NEGATIVE on this footage.** `perception/vo_compass.py` (pure, tested on
drawn scenes: yaw mod 90 and pitch recovered within 2 deg, `tests/test_vo_compass.py`). DBD's tiles sit on a square grid
in 90-degree steps, and vanishing points depend only on the camera's rotation - immune to the orbit parallax that
spoils every flow / keypoint heading. Method: LSD line segments (>= 12 px at 480 px, outside HUD and character), pitch
from the vertical vanishing point, then every yaw in [0, 90) scored by the segments that point at one of its two
horizontal vanishing points. If the scene is Manhattan, `counted heading + reading` is constant mod 90 within a trial.

MEASURED on three indoor trials (2026-11-11_174648 Treatment Theatre, 2026-11-12_222953 Underground Complex, desktop;
2026-12-14_205553 Underground Complex, laptop), a reading every 0.5 s outside carried / hooked:

| check | result |
|---|---|
| pairs 0.4-3 s apart with > 15 deg of counted turn, readings within 3 deg of each other (chance 7 %) | 20 % / 21 % / 33 % (margin >= 1.6); median disagreement 9.4 / 7.6 / 6.0 deg |
| the same with the field of view 7 deg off the setting | no better (174648: 21 % at 88 deg vs 20 % at the setting 95; the others worse) - the focal length is not the problem |
| a whole trial (174648): concentration R of heading + reading | 0.13 against a shuffled null of 0.05 (p95 0.10) |
| 62-70 untouched 90-s windows (no carry inside): jump > 10 deg reported | 36-40 of them |
| an inserted 20 / 35 deg loss recovered within 7 deg (the estimate is shift-equivariant) | 20-25 of 62-70 (30-36 %) |

Why (looked at overlays of 8 frames, scratch only): the trial picture is dark, foggy and organic; long straight
horizontal edges in perspective are few (a handful per frame), vertical edges dominate, and the strongest lines are
often props, hair, grass or HUD-adjacent glow. With a handful of segments the vote is decided by one wrong line. A
real heading loss of 10-25 deg per minute exists in these windows too, so part of the "jumps" may be true; that does
not rescue it - even 3-second pairs agree in only a fifth to a third of the cases. Cost 32 ms per reading at 480 px
(one thread), so it could only run at ~1 Hz anyway. Verdict: no drift-free heading from this; not wired, not proposed.
Indoor maps with lit, rectilinear rooms (the laptop's Underground Complex was the best case) might clear a bar with a
segment classifier, but nothing measured here says it would reach < 5 deg.

## 4. Proposed contract (for the lead; `core/events.py`, `app.py` and the pipeline were NOT touched)

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class BodyMotion(Event):
    """The player's body motion, judged from the picture, the keys and the HUD (perception/body_motion.py)."""

    mode: str = "unknown"  # standing | running | walking | crouching | crawling | blocked | carried | hooked | interacting | unknown
    moving: bool = False  # the body translates (False for standing, blocked, hooked, interacting)
    speed_factor: float | None = None  # measured / expected speed of the keyed gait; None = not measured
    confidence: float = 0.0
```

Producer: the screen pipeline's in-trial path, next to `motion_flow` (same 160-px grey). `BodyMotionEstimator`
computes everything `FlowMotionEstimator` does (band yaw, residual, expansion, texture) plus the orbit-free terms, so
one of the two can go: publishing `MotionObserved` from the same `FlowFeatures` saves the second Farneback.
Inputs it needs that perception does not have today: the movement keys and the counted turn of the frame pair (the
input snapshot, as the camera-cut proposal of round 7 also needs) and the latest own status / running interaction
(the pipeline has both). Consumers: the localizer's stuck gate (`MotionCommand.translating_prob` today; a BLOCKED
sample = no translation), `trial_tracks` offline (instead of the recorded `translating_prob`). Replay: reproducible
from the stored video and input.
