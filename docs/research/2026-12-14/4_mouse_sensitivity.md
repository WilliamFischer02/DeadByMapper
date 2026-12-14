# R4 - Mouse sensitivity: how DBD turns counts into yaw, why our rate scatters, live self-calibration

Research and design only. Nothing in the repo or under `%LOCALAPPDATA%\DeadByDaylight` was changed.
Everything marked UNVERIFIED is inference or a community claim that I did not check against the game.
Scratch files are in this folder: `sim_smooth.py` (a simulator of UE's mouse smoothing) and `dl_ue/` (a
public UE4 fork's `PlayerInput.cpp`, `SceneViewport.cpp` and `BaseInput.ini`, fetched to read the engine code).

---------------------------------------------------------------------------------------------------

## 1. How DBD turns counts into yaw

**There is no published formula from the 0-100 slider to deg/count.** mouse-sensitivity.com lists DBD in its
calculator, but the site answers automated requests with 403 and its own moderators say DBD "can not be converted
from UE4 directly" and has a "very limited" range. The BHVR forum and Steam threads describe the symptoms but give
no numbers. The game's own constant is NOT FOUND.

**What the engine does by default (verified in UE4 source, a public fork; DBD-specific use is UNVERIFIED).** In the
legacy input path (`UPlayerInput::MassageAxisInput`, then `APlayerController::AddYawInput`):

    yaw_deg_per_frame = counts_this_frame
                        x AxisConfig[MouseX].Sensitivity      (BaseInput.ini default 0.07)
                        x game multiplier(SurvivorMouseSensitivity slider)   <- DBD-specific, unknown
                        x InputYawScale                        (APlayerController default 2.5)
                        x [FOVScale x current camera FOV]      (only if bEnableFOVScaling; default
                                                                true, FOVScale 0.01111 = 1/90)
                        x SmoothMouse(...) gain                (only if bEnableMouseSmoothing; default true)

- `BaseInput.ini [/Script/Engine.InputSettings]` (UE4 fork, and the UE 5.4 config wiki agrees for the two flags):
  `bEnableMouseSmoothing=true`, `bEnableFOVScaling=true`, `FOVScale=0.01111`, MouseX `Sensitivity=0.07f`.
- With the engine defaults and the slider multiplier set to 1, that gives 0.175 deg/count x FOV/90. The owner's
  0.109 at FOV 95 would mean a slider-50 multiplier of about 0.59 with FOV scaling on, or 0.62 with it off. That is
  arithmetic, not evidence.
- **The FOV term.** UE multiplies by `PlayerCameraManager->GetFOVAngle()`. That is the CURRENT camera FOV, not the
  settings slider. If DBD keeps the default, the yaw per count follows the `FieldOfView` setting, and it also
  follows any in-game FOV change (zooms, power cameras). UNVERIFIED for DBD.
- **Smoothing.** Community guides say DBD "like practically every UE4 game" ships with smoothing ON. The usual
  workaround is `[/script/engine.inputsettings]` with `bEnableMouseSmoothing=False` (plus
  `bDisableMouseAcceleration=True`) in `...\Saved\Config\WindowsClient\Input.ini`. Users report that this removes
  a "joystick" feel. UNVERIFIED (user posts only, no BHVR statement).
- **What it does NOT depend on.** DPI changes counts per centimetre, not degrees per count. Windows pointer speed
  and "Enhance pointer precision" do not touch Raw Input, and UE reads raw input while the cursor is captured.
  Resolution: UE does not scale mouse deltas by resolution. 16:10 vs 16:9 changes only the vertical FOV, because
  the FOV setting is horizontal, as we measured. Engine logic, high confidence; UNVERIFIED in DBD.
- **What it CAN depend on** (engine defaults, if DBD kept them): the FOV setting and the current camera FOV, the
  smoothing state (see 2), and the slider.
- **UE5 caveat.** If BHVR moved the survivor camera to Enhanced Input (the 7.7.0 UE5 port or later), smoothing and
  FOV scaling would be input modifiers instead (`UInputModifierSmooth`, `UInputModifierFOVScaling`), with a
  different maths. A 9.1.0 bug report (2025-07-30, "Under Review") says survivor mouse look "now acts like a
  controller stick ... at a set speed no matter how fast the mouse moves". That is a sign that something in the
  survivor mouse path changed in 9.1.0. UNVERIFIED.

## 2. What can make the EFFECTIVE yaw per count differ by ~10 % between trials

Ranked by fit to OUR data (docs/LOCALIZATION.md):

**A. UE mouse smoothing (`UPlayerInput::SmoothMouse`): best explanation, medium confidence (~50 %).** Code read in
the UE4 fork:
- `SampleCount` is the number of mouse-move events in the frame (`FSceneViewport::NumMouseSamplesX`, one per
  WM_INPUT).
- `MouseSamplingTime = MouseSamplingTotal / MouseSamples` is a running average of seconds per report. It is
  accumulated over every frame with X motion since the PlayerInput was created or last cleared (a hitch over
  0.25 s, a time-dilation change). So it is effectively PER TRIAL: the map load creates a new PlayerController.
- Frame output = raw x DeltaTime / (MouseSamplingTime x SampleCount) when reports are dense. Frames with
  "fewer samples than expected" pass unscaled. The first frame of a movement passes unscaled.
- So the gain is not 1. It depends on (a) how dense the mouse's reports are in this frame, and (b) the trial's
  HISTORY of report density. A mouse reports only when it has moved: slow look-around at under ~1000 counts/s
  gives sparse reports, which raises the average interval, and then fast flicks are scaled down.
- Simulated with `sim_smooth.py`: fast-flick gain relative to slow turns is 0.87 after a flick-heavy history, and
  0.2-0.3 after a slow-heavy one. The frame cap barely matters (60 vs 30 fps: 0.873 vs 0.873). A 4 kHz poll rate
  makes it worse. The extreme values are larger than anything we measured, so either the owner's history is
  flick-dominated or DBD's version differs.

How it fits what we saw:
- (i) Every trial is self-consistent: Mother's 360 and 720 agree to 1 %, because the running average has settled.
- (ii) The trials differ, because each trial's history differs. All three closures were fast flicks at about
  4000 counts/s, which is exactly the regime that is scaled.
- (iii) Left and right agree, because smoothing is symmetric.
- (iv) "Per-frame gain falls with turn speed, 0.108 -> 0.065, slow -> fast" (Azarov), and the gain-free returns
  audit found fast/slow 0.79-0.95 per trial.
- (v) The forum symptoms match: "the camera briefly pans faster than the set sensitivity when you start turning,
  then settles" (BHVR thread "Camera panning speed is inconsistent"), and "sensitivity is nearly always incorrect
  unless the camera moves in the same direction for a long period of time".
- Against it: the heading audit found no common drift on fast links (H3 "not supported"). Its precision there was
  5-20 deg.

**B. FOV scaling (`bEnableFOVScaling`): possible, untested, matters NOW.** The recordings were all at
FieldOfView 95 and this PC is at 87 (see 3). If the scaling is on, the new PC turns 87/95 = 0.916 as far per
count: -8.4 %. It does not explain the scatter between the old trials (same setting), unless the camera's real FOV
differs per map or state. The indoor hfov "80.9 vs 95" points the wrong way for that (Treatment Theatre had the
HIGHEST rate) and is probably parallax. Low confidence for the scatter (~10 %), but it must be decided before the
old rate is carried over.

**C. Frame-rate effects.** I found no BHVR statement that survivor mouse look depends on the frame rate.
- UE's mouse path accumulates counts per frame and does not multiply by DeltaTime (no frame-rate dependence),
  except through the smoothing in A.
- A per-frame turn cap exists for some killer powers: 4.7.1 "maximum turn rate per frame" for Blight's rush, and
  power-specific sensitivity modifiers (Chainsaw Sprint 7.5.0, Slaughtering Strike 9.2.3). These are killer-only.
- At a 60 fps cap with VSync, a flick at 4000 counts/s is ~67 counts and ~7 deg per frame, far below any plausible
  cap.
- Rating: speculation for survivors (~10 %). The owner caps at 60 (`FPSLimitMode=60`, `FrameRateLimit=60`,
  `bUseVSync=True`).

**D. State-dependent rates (injured, crouched, repairing, chase).** No source found for survivors. Our own
counted/picture ratios while hooked, at generators and while healing (0.89-1.0) show the camera follows the mouse.
All three closures were taken at generators. Speculation (~5 %).

**E. Map-specific camera, camera collision, spring arm.** These change where the camera sits, not its yaw per
count. A closure is a yaw return, so it is immune. Speculation (~5 %).

**F. Lost or late counts in OUR recorder.** Measured: counts arrive LATE under starvation, they are not lost (H5).
The three closures came from clean 30 fps stretches. Raw Input has no sequence number, so loss can only be
inferred (see 4e). Low (~10 %), but a guard is cheap.

**G. USB polling bursts and Raw Input coalescing.** These change how counts are grouped, not their sum. They
matter only through A, where the report count per frame is the variable. Our `MouseDelta` sums reports for
4 ms and drops that count today.

**Overall:** A, the engine's own smoothing making the yaw per count depend on speed and on the trial's history, is
my best explanation for the 11 % (medium confidence). B is a separate risk that must be decided now, because this
PC's FOV differs from the recordings. Both are decided by one recording (section 5).

## 3. This PC's config (read-only)

Folder `%LOCALAPPDATA%\DeadByDaylight\Saved\Config\`:
- `WindowsClient\GameUserSettings.ini` and `WindowsClient\Engine.ini`, both modified 2026-12-14 00:02.
- `CrashReportClient\...` (not relevant).
- **There is no `Input.ini`**, so every input setting is the game's shipped default, whatever DBD's DefaultInput
  sets. Smoothing state is unknown, probably ON (UNVERIFIED). No `WindowsNoEditor` or `WinGDK` folder.

Relevant keys in `[/Script/DeadByDaylight.DBDGameUserSettings]` and `[/Script/Engine.GameUserSettings]`:

| group | keys = values |
|---|---|
| sensitivity | `SurvivorMouseSensitivity=50`, `KillerMouseSensitivity=50`, `SurvivorCameraSensitivity=50`, `KillerCameraSensitivity=50`, `SurvivorControllerSensitivity=50`, `KillerControllerSensitivity=50`, `K44PillarMouseSensitivity=50`, `K44PillarControllerSensitivity=50`, `AimAssist=True`, `ControlType=1` |
| invert / quick turn | `SurvivorInvertYAxisMouse=False`, `KillerInvertYAxisMouse=False`, `InvertY=False`, `UseAtlantaSurvivorQuickTurn=True`, `UseAtlantaKillerQuickTurn=True` (probably controller-only; UNVERIFIED) |
| smoothing | none in any file |
| FOV | **`FieldOfView=87`** (the recordings had 95) |
| frame cap | `FPSLimitMode=60`, `FrameRateLimit=60.000000`, `bUseVSync=True`, `bUseDynamicResolution=False` |
| resolution / window | **`ResolutionSizeX=2560`, `ResolutionSizeY=1600`** (16:10; the recordings were 1920x1080), `DesiredScreenWidth/Height` the same, `FullscreenMode=1` (windowed fullscreen), `PreferredFullscreenMode=1`, `ScreenRenderSize=100`, `sg.ResolutionQuality=100` |
| HUD | `HudScaleFactor=100`, `MenuScaleFactor=100`, `SkillCheckScaleFactor=100`, `HUDConstrainedAspectRatio=False`, `LargeText=False`, `Language=en` |

Account-like keys (login token, shared login information, cached client id) were deliberately not quoted.

**What `gamelink/game_config.py` reads today:**
- `read_display_settings`: resolution, `FullscreenMode`, and every key matching "sensitiv". On this PC that is the
  eight keys above, all 50.
- `read_perception_settings`: the `PERCEPTION_KEYS` list, including `FieldOfView`, `SurvivorMouseSensitivity`,
  `KillerMouseSensitivity` and `FPSLimitMode`.
- It does NOT read `FrameRateLimit`, `bUseVSync`, `SurvivorCameraSensitivity`, or anything from Input.ini (smoothing
  and FOV-scaling flags), and it only looks at GameUserSettings.ini.

**What this means today:**
- `mouse_yaw` keys its knowledge by `SurvivorMouseSensitivity=50|FieldOfView=95`. This PC is
  `...|FieldOfView=87`, and `%LOCALAPPDATA%\DeadByMapper\knowledge` does not exist on this PC.
- So the live app would run on the **0.04 placeholder (2.6x off)**, even if the old knowledge were copied over:
  the key differs.
- Prediction for FOV 87: **0.0998 deg/count with FOV scaling on, 0.109 with it off**. Until that is tested:
  **0.104 +- 9 %** (both hypotheses weighted equally, half the gap combined with the 7.4 % between-trial sigma).
- A formula from the slider alone: not possible (section 1).
- The 16:10 resolution is also a first for perception: HUD regions and the 1280-px analysis width were verified
  only at 1920x1080. That is outside this lane, flagged for the lead.

## 4. Design: live self-calibration

**(a) Prior at the first second of the first trial (learner + localization).**
- Key the knowledge by a *regime*: (`SurvivorMouseSensitivity`, `FieldOfView`, smoothing flag from Input.ini or
  "default", FPS cap). Today the key is the first two only.
- Lookup order:
  1. The exact regime (learned, predictive sigma).
  2. The same slider at another FOV, transferred with a FOV model whose state is {unknown: mixture of x1 and
     x FOV_new/FOV_old; confirmed on; confirmed off}. The sigma includes the mixture spread.
  3. Another slider value: an affine slider model with 30 % sigma until two slider values have been measured.
     UNVERIFIED mapping.
  4. A shipped prior "slider 50, FOV 95: 0.109 +- 9 %" (deg/count does not depend on DPI, so it carries to other
     users), FOV-transferred.
- Never the 0.04 placeholder again when the slider is 50.

**(b) Online estimator inside a trial (localization).**
- Keep `turn_scale.py`'s k-posterior. Add two absolute live observations:
  - **Live 360 closures:** standing still (no WASD), own camera (healthy or injured, the `foreign_camera` rules),
    a band descriptor per captured frame, `closure_from_turn` on monotonic turns over 330 deg. This gives deg/count
    with no FOV or parallax error.
  - **Gain-free view returns** (heading audit): net counts vs a ~0 view shift.
- Each enters as a Student-t likelihood on log k.
- If test 5 confirms smoothing, the localizer feeds the integrator through a pure `ue_smooth_emulator(counts,
  reports, frame_dt)`, a port of `SmoothMouse` with a 60 Hz frame clock from `FrameRateLimit`. Then one constant
  is learned instead of a per-trial scatter, and the slow/fast drift is removed at its source.

**(c) Change detection (gamelink + localization).**
- Watch GameUserSettings.ini and Input.ini (mtime and size every 5 s, shared read) and re-read the regime keys.
  When one changes, publish `GameSettingsObserved` and the localizer switches prior (old samples are kept but
  tagged with the old regime).
- In the data: a Bayesian online change-point (run length) on closure residuals. A step needs 2 independent
  closures beyond 3 sigma. It flags "your turn rate changed - settings?" on the dashboard and never silently
  mixes regimes.

**(d) Guided 10-second calibration (dashboard, optional, once) and the passive version.**
- The dashboard button arms it. The app waits for the next healthy, standing-still moment in a trial and shows
  one line: "turn right one full slow turn, then two fast full turns, stop". No new hotkey (F9 can mark the
  start).
- Measured: closures per segment (`counts_per_360_from_similarity` / `closure_from_turn`), slow vs fast.
- Valid when:
  - at least 2 returns, spread at most 2 %;
  - NCC at least 0.85;
  - no WASD and the own status healthy or injured;
  - capture at least 25 fps and no input stall over 200 ms.
- It reports deg/count, and slow/fast ratio as "smoothing detected yes/no".
- **Passive version:** the same detector runs on every standing-still turn in normal play. It needs nothing from
  the user and already exists offline in `mouse_yaw`; it moves to a live observer.

**(e) Coalescing and missed counts (input).** Raw Input has no sequence numbers, so loss is never certain. Measure
the risk:
- reports per batch;
- `GetRawInputBuffer` filling its 64 KiB (possible overflow);
- the wake-to-drain delay;
- the longest silence inside continuous motion;
- per-device report rate (median inter-report interval while moving gives the poll rate).

All of it goes into the `input.raw` health detail and into the recording ("degraded: input stalled 0.6 s").
Closures that overlap a stall are rejected.

**Ownership:**
- **input/**: report count per MouseDelta, poll-rate estimate, stall and overflow diagnostics, the guided flow's
  input side (WASD-free check).
- **gamelink/game_config.py** (lead): Input.ini keys, the regime, the file watch.
- **localization/**: smoothing emulator, live closure observer, k-posterior, change-point.
- **learner `mouse_yaw`**: regime-keyed aggregation, FOV / slider transfer models, smoothing-model fit on stored
  sessions.

**Contract changes for the lead:**
1. `MouseDelta.reports: int = 1`, the raw reports summed into this event (default keeps old records valid).
2. New `GameSettingsObserved(values: dict[str,str], source: str)`, with whitelisted keys only.
3. New `TurnRateEstimate(deg_per_count, rel_sigma, regime, source, settled)` for the dashboard and recordings.
4. Settings: none required. Calibration results belong in knowledge per regime, not `settings.json`, which the app
   rewrites from memory.

## 5. One recording that decides it (under 5 minutes)

Custom Game, survivor, bot killer, Learn on (`uv run python -m deadbymapper --learn`). Do not get downed (do it at
the start, before the killer arrives).

Before starting, write down the mouse's DPI and polling rate (mouse software).

In an open outdoor spot, look at a distinctive far landmark, stand still, never press WASD. Each "full turn" is a
bit more than 360 degrees, then 2 s still.

1. **F9.** 40 s of SLOW looking around only (no fast moves). **F9.** Two slow full turns right (~5 s each), two
   fast full turns right (flicks).
2. **F9.** 40 s of FAST flicks left/right only. **F9.** Two slow full turns left, two fast full turns left.
3. Esc, Settings, set Field of View 87 -> 103, back. **F9.** Two slow + two fast full turns right.
4. Esc, set FOV back to 87 and the FPS limit 60 -> 30 (or 120). **F9.** Two slow + two fast full turns right. Set
   the FPS limit back.

Then tell the lead the session folder, DPI and polling rate.

**How to read it (closures per F9 window):**

| result | means |
|---|---|
| slow = fast within 2 %, and set 1 = set 2 | smoothing ruled out |
| fast < slow, and fast(set 1) < fast(set 2) | UE smoothing confirmed (history-dependent) |
| set 3 / set 1 = 1.18 (103/87) | FOV scaling on; 1.00 means off |
| set 4 differs from set 1 | frame-rate dependence |

If nothing differs, the 11 % is per map or per session, and the next step is one more map with the same script.
Improvements over the HANDOFF script: it isolates history (sets 1 vs 2) and FOV (set 3) in one trial on one map,
instead of a second map load.

If smoothing is confirmed, the owner MAY turn it off himself in Input.ini. The app must never write game files;
that is a fair-play-review question.

## Sources

- BHVR forum thread "Camera panning speed is inconsistent": https://forums.bhvr.com/dead-by-daylight/discussion/453133/camera-panning-speed-is-inconsistent
- BHVR forum threads on the 9.1.0 survivor mouse change: https://forums.bhvr.com/dead-by-daylight/discussion/comment/3972922 and https://forums.bhvr.com/dead-by-daylight/discussion/comment/3976521
- BHVR forum thread "PC camera sensitivity messed up by controllers": https://forums.bhvr.com/dead-by-daylight/discussion/454347/pc-camera-sensitivity-messed-up-by-controllers
- Steam DBD discussions on smoothing and Input.ini: https://steamcommunity.com/app/381210/discussions/0/3730701400343858143 and https://steamcommunity.com/app/381210/discussions/5/2788173147748192965
- mouse-sensitivity.com DBD threads (seen only as search snippets; the site returns 403): https://mouse-sensitivity.com/forums/topic/7028-dead-by-daylight-config-sensitivity and https://www.mouse-sensitivity.com/forums/topic/8452-dead-by-daylight-sensitivity-inaccurate/
- UE 5.4 config wiki: https://indxzero.github.io/ue544cvarwiki/articles/benablemousesmoothing and https://indxzero.github.io/ue544cvarwiki/articles/benablefovscaling
- UE4 source, public fork `windystrife/UnrealEngine_NVIDIAGameWorks`: `PlayerInput.cpp`, `SceneViewport.cpp`, `BaseInput.ini`
- Killer turn caps and sensitivity modifiers in DBD patch notes: 4.7.1, 7.5.0, 9.2.3
