# Killer distance from the heartbeat (audio lane, M6)

## What the player already hears (docs/RESEARCH.md)
- The **terror radius (TR)** is centred on the killer: 32 m for most 4.6 m/s killers, 24 m for
  4.4 m/s killers, and exceptions such as Mastermind's 40 m. Perks, add-ons, powers and Undetectable
  change it or remove it.
- The **heartbeat** gets louder and faster as the killer gets closer. The TR music has layers:
  layers 1-3 split the radius into three equal bands (far, middle and near thirds), and in a chase
  the chase music replaces layer 3.
- The heartbeat is **non-directional**: you know *how far*, not *where*. So the pane draws an
  **annulus around you** (from inner to outer radius of the current band) and never a direction or a
  dot.

## Pipeline
```
WASAPI loopback (process-specific preferred)  ->  MonoResampler16k (downmix, anti-alias, 16 kHz, stateful)
  -> HeartbeatAnalyzer.feed()  -> every 100 ms analyze():
       band energy 30-140 Hz (1024-pt FFT, 10 ms hop) -> onset = positive diff of the log envelope
       -> autocorrelation over 4 s -> tempo (40-180 bpm) + periodicity score
       -> TierModel(bpm) -> tier 0..3   (silence / no periodicity -> tier 0)
       (M6: level-based TierModel if tempo turns out constant; chase flag from a chase-music detector)
  -> TerrorRadiusObserved(tier, bpm, confidence, source=AUDIO)   [publish on change + <= 1 Hz keep-alive while tier > 0]
  -> MatchModel: inner = TR*(3 - tier)/3, outer = TR*(4 - tier)/3   (tier 3: 0..TR/3; tier 1: 2TR/3..TR)
  -> TerrorRing.qml: annulus, eased 380 ms, opacity beats at bpm
```

## Unknowns that MUST be measured (never invent them)
| Unknown | How to measure (one KYF / custom game with a friend or bots) |
|---|---|
| bpm (or level) per tier | Survivor stands still while the killer walks in from 40 m in a straight line, stopping for 10 s at 30, 20 and 10 m. Record with `--record` and F8 marks at each stop, then fit the thresholds in `TierModel`. |
| Does tempo change, or only loudness/layering? | The same recording shows it. If only the level changes, switch `TierModel` to level ratios against a per-session baseline. |
| Chase music signature | Have the killer chase you, F8 at chase start and end, then train a tiny template matcher on the chase stinger. |
| Interference | Record with Discord voice, music and other killers' power sounds (Nurse blinks, Huntress lullaby). Process loopback isolates DBD from other apps, but not from the game's own sounds. |

Until then, `TierModel.calibrated = False`, confidence is capped at 0.5, and the ring is drawn as
"approximate".

## Alternative / complementary input: Visual Terror Radius
DBD has an accessibility option (Settings > Accessibility, off by default) that draws a beating heart
in the survivor's chest, in sync with the heartbeat. If the player enables it, the vision lane can
read the heart's beat and colour from a fixed ROI. That path is more robust than audio in noisy
setups. Make it a dashboard option ("I use Visual Terror Radius").

## Killer-specific radius
`KillerTerrorRadiusSet` comes from the player choosing the killer in the dashboard once they
recognise it in the trial. The player can perceive that, so it is allowed. **Never** infer the
killer from lobby logs or files (docs/FAIR_PLAY.md).

The default is 32 m. Show a hint chip: "Smaller ring? Set the killer (24 m for 4.4 m/s killers)."

## Failure behaviour
- No audio device, or loopback not available: the ring is hidden and the `Audio` chip turns amber
  or red.
- Device loopback only, so other apps are mixed in: health shows `degraded` with the hint "mute
  music/voice for best results".
- Undetectable or an empty band: no ring. Never draw a ring the player could not have heard.

## Budget
`analyze()` takes about 0.05 ms per tick (measured), so the pipeline analyses at 10 Hz. The audio
callback only copies, downmixes and enqueues; resampling and analysis run on the `audio.heartbeat`
thread. The latency target from heartbeat change to ring change is 400 ms or less.

## Implementation status (M1, branch m1/audio-loopback)
Code: `audio/loopback.py` (service + supervisor), `audio/sources.py` (backends),
`audio/wasapi_com.py` (ctypes COM), `audio/pipeline.py` (analysis thread), `audio/blocks.py` (pure
helpers), `audio/resample.py`, `audio/heartbeat.py`. Probe: `tools/audio_probe.py`.

| Piece | State |
|---|---|
| Device loopback (PyAudioWPatch 0.2.12.9, `get_default_wasapi_loopback`, callback stream, float32 with int16 fallback) | **Working, verified on the user's PC** (Volt 2 interface, 44.1 kHz stereo). |
| Process loopback (`ActivateAudioInterfaceAsync` + `AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK`, `INCLUDE_TARGET_PROCESS_TREE`, 16-bit 48 kHz stereo via AUTOCONVERTPCM, event-driven `IAudioCaptureClient`) | **Working, verified on the user's PC** (Windows build 26300): a child process's tone is captured (RMS 0.14), a tone from another process is not (RMS 1e-5), silence after the child stops is 1e-5. Also opened against the real `DeadByDaylight-Win64-Shipping.exe` (menu music, about -37 dBFS). |
| Mode selection (`auto` / `process` / `device`) | `auto` = process while the DBD pid is known (`GameProcessChanged` + one start-up psutil lookup), device otherwise or when process loopback fails (retried after 30 s). `process` = never falls back (health "degraded: waiting"). |
| Device change / unplug | Default endpoint id polled every 2 s (IMMDeviceEnumerator); a dead stream or a changed default reopens with exponential backoff (0.5 s to 10 s). Health "down" with the error while retrying. |
| Gaps / underruns | Gaps longer than 200 ms are filled with silence so the tier decays to 0. PortAudio status flags and WASAPI `DATA_DISCONTINUITY` are counted as xruns. The queue drops the OLDEST block when full (64 blocks, about 640 ms) and counts drops. |
| Tier mapping | Still the placeholder `TierModel` (`calibrated: false`, confidence <= 0.5). No bpm values are known. M6: when a learned presence model is loaded (`audio/learned.py`), it decides tier 0 vs > 0 and the tier is an uncalibrated intensity ordering - see "M6" below. |
| Lullaby / chase flags | Not detected yet (always False). |

Health strings (dashboard Audio chip):
- `ok`: `process loopback: Dead by Daylight (pid N), 48000 Hz`
- `degraded`: `device loopback: <device> (captures ALL system audio; process loopback unavailable: <reason>)`
- `degraded`: `process loopback: waiting (<reason>)` (game not running: `auto` and `process` modes capture
  NOTHING without the game - device loopback is only a fallback while DBD runs, so Discord/music are never
  analysed for no purpose; `device` mode forced in settings is the exception)
- `down`: `no loopback capture: <error>; retrying in <s> s`

Measured on the user's PC (i5-13600K, idle desktop + background audio):
- CPU: about 4 % of ONE core for the whole process in steady state: analysis thread 2.3 %, PortAudio
  callback thread 1.3 %, supervisor 0.1 %.
- Capture latency (PlaySound call -> block reaches the analyser): 3-17 ms.
- In-band latency (80 Hz tone start -> 0.3 s band level +6 dB at an analysis tick): about 130 ms.
- The 4 s band level needs 230-410 ms for +6 dB, and the TEMPO estimate needs 1-2 s (it is an
  autocorrelation over 4 s). So a tempo-based tier cannot meet the 400 ms budget; a level-based tier
  (`HeartbeatDiag.level_fast_db`, relative to a per-session baseline) can. Decide in M6 from S3.

### Probe during a custom game (user)
`uv run python tools/audio_probe.py --mode auto --seconds 120` while a killer bot or friend walks
toward you (stop at about 30, 20 and 10 m). Each line shows the mode, device, levels, the bpm
candidate, periodicity, tier and the queue stats. It ends with the published tier timeline. The WAV
(the analyser input, mono 16 kHz) is written to `%LOCALAPPDATA%\DeadByMapper\probes\audio\` and
never leaves the machine.

### Next step (M6)
1. Session S3 (see above) -> fit `TierModel` (bpm and/or `level_fast_db` vs. distance) from the
   probe WAVs/recordings. Mark `calibrated: true` only then.
2. Choose the tier feature (tempo vs. level) from the S3 data. If tempo changes, add tempo
   hysteresis. If only the level changes, add a level-ratio TierModel against the session baseline.
3. Chase-music detector, lullaby handling, tier hysteresis, confusion matrix on held-out clips.

## M6: what the first real recording showed (2026-11-09, branch m6/audio-cues)
Data: ONE learn-mode session (`2026-11-09_222643`, process loopback of the game at 48 kHz mono, 986 s;
one survivor trial on Azarov's Resting Place, HUD 274-745.5 s after the first video frame; the
player had the Visual Terror Radius option ON and was sacrificed at the end). Labels were read off the
video by the audio lane (contact sheets of the generator counter and the portrait column) and stored
as manual labels in the knowledge dir - never in the repo. Everything below is fitted on that one
trial; models say so (`calibrated: false`) and re-learn from every new session automatically.

### Heartbeat on real audio (A4)
| Question | Measured |
|---|---|
| Does the M1 tempo detector work in a real trial? | **No.** 30-140 Hz periodicity stays 0.1-0.5 whether or not the TR is audible; survivor footsteps (~0.375 s, 160/min) and the TR music are just as periodic. Its tiers vs. the visual heart: in-TR detected 50.7 %, out-of-TR correct 65.6 % (balanced 58 %, i.e. close to chance). |
| Can the heartbeat bpm be read? | Not from this data: neither the audio onset envelope nor the visual heart's red-pixel pulse (camera moves) gives a stable period. **No bpm values were derived; none are invented.** Whether tempo changes with distance stays OPEN (needs the S3 walk-in). |
| What does separate in-TR from out-of-TR? | The **spectrum**: in-TR seconds are 4-7 dB louder from ~60 Hz to ~1.4 kHz (heartbeat + TR music layers). A shrinkage-LDA on [mean, std] of 24 log bands over 0.5 s: blocked cross-validated (6 time blocks, 5 s guard) AUC 0.97, balanced accuracy 92-93 %. Window 0.3 / 0.5 / 1.0 / 2.0 s -> balanced 91.1 / 92.4 / 93.2 / 94.2 %; 0.5 s chosen for latency. |
| Replay through the live pipeline (in-sample) | Learned model: in-TR detected 93.1 %, out-of-TR correct 93.8 %. Confusion (0.25 s samples, rows = published tier): tier 0: 669 absent / 45 present; tier 1: 25 / 161; tier 2: 11 / 191; tier 3: 8 / 252. |
| Latency | Synthetic step through the pipeline (0.1 s ticks): tier > 0 within 0.4 s of the TR layer starting (test), back to 0 within ~0.9 s after it stops (the 0.5 s window has to drain; erring late is the safe side). Against the visual heart the measured offsets scatter from -1.9 s to +2.5 s (the heart's appearance is itself not an exact clock), median +1.0 s - the 400 ms budget can be verified only with a scripted S3 session. |
| Tiers 1-3 | **Not distance-calibrated.** When the model says "present", the tier is the tercile of the presence score among in-TR seconds (an intensity ordering, `tiers.calibrated: false`, confidence <= 0.5). Down-moves need 2 ticks (hysteresis), up-moves are immediate. |

Implementation: `audio/tr_presence.py` (model, fit, hysteresis gate), `HeartbeatAnalyzer.presence`
(decides tier 0 vs > 0 when a model is loaded; without one the M1 behaviour is unchanged), learner
`learning/learners/heartbeat.py` (section `heartbeat`; ground truth = timeline items
`{"kind": "terror", "present": true|false|null}` from the vision lane or manual labels; `null` = heart
not visible, e.g. carried/hooked/sacrificed - those seconds are not used).

### Trial cues (A1-A3)
How many labelled examples this ONE session gives: **generator completed 0** (the counter shows 5
for the whole trial), **exit gates powered 0**, **exit gate opened 0**, **survivor hooked 7** (3 of
them the player), **survivor sacrificed 2** (another survivor at 697 s, the player at 745 s).

What they sound like (spectrograms around each label, scratch only):
| Cue | Sound | Onset vs. HUD change | Duration | Band | Level |
|---|---|---|---|---|---|
| Hook | the hooked survivor's scream: a harmonic stack (f0 ~0.9-1.1 kHz for the player's character, a denser stack for others) + a broadband "clank" (100-500 Hz) ~0.6 s after the scream starts | scream onset -0.1 to -0.6 s (median -0.4 s) before the portrait splash | 2-3 s | 0.5-5 kHz (scream), 100-500 Hz (clank) | +5 to +12 dB in 0.7-2.8 kHz over the preceding 2 s for the player's own screams; distant survivors' screams only a few dB |
| Sacrifice | a broadband swell (60 Hz - 5 kHz, strong 40-120 Hz rumble at first) starting abruptly and ending with the portrait skull | **-10.7 / -10.9 s** (the sound comes ~11 s BEFORE the HUD) | ~11 s | broadband | rms +6-10 dB over the trial ambience; heard for another survivor's death too |
| Trial end | everything cuts to near silence at the fade-out | 745.5 s | - | - | -20 dB |
| Hit / injury scream | the same voice as the hook scream, ~1 s, no clank | - | ~1 s | as hook | look-alike: with a 0.8 s pattern the hook model fired 3 times in-trial at moments where a portrait turned injured/dying (420, 553, 713 s); a 2 s pattern (scream body + clank) removed them |

Detector (`audio/cues.py`): 24 log bands (60-7000 Hz) on the 16 kHz stream -> 0.1 s steps -> patch
= the last P steps minus the per-band median of the B steps before (volume-independent "what just
appeared") -> shrinkage-LDA score per cue -> threshold -> `TrialCueObserved(source="audio")` with a
per-cue refractory. Models come only from the knowledge base (`audio_cues.json` + `audio_cues/models.npz`).
A cue model publishes from 3 examples (`min_examples`); fewer are scored for diagnostics only.
Learning (`learning/learners/audio_cues.py`): each labelled moment -> a 16 kHz snippet; background ->
6 s snippets every 12 s of trial audio away from labels (<= 3 min/session); onsets aligned by the
band-weighted rise; threshold between held-out example scores (leave-one-out) and the 99.9th
percentile of held-out background scores (5-fold); shrinkage picked from {0.3, 0.5, 0.8} by that
held-out separation. The M1 resampler's anti-alias filter had its first null at 2 kHz (fine for the
heartbeat, fatal for screams/chimes); it is now a Kaiser-windowed sinc, flat to 6 kHz.

Results on the recording (knowledge learned from it, so the replay is IN-SAMPLE; held-out numbers
come from the learner's leave-one-out evaluation):
| Cue | Examples | Held-out detection | Replay hits (in-sample) | Fired vs. HUD | In-trial false alarms (replay) |
|---|---|---|---|---|---|
| hook (2 s pattern) | 7 | 5/7 (0.71) | 7/7 | +0.6 to +1.9 s (median ~+1.4 s) | 0 in 7.9 min |
| sacrifice | 2 (not publishing) | 1/2 | 2/2 | -9.1 s (before the skull) | 1 (the trial-intro swell at 278 s) |
| generator, gates powered, gate opened | 0 | - | - | - | - |
Outside trials (menus/lobby music, 8.6 min) the hook model fired once and the sacrifice model several
times; the live detector is muted outside `IN_MATCH`.

Synthetic, executable: with the same noisy world and held-out test, a model learned from 8 examples
detects >= 30 percentage points more cues than one learned from 1 example, without more false alarms
(`tests/test_audio_cues.py::test_more_examples_make_a_more_accurate_model`).

CPU (i5-13600K, one core): cue detector with 5 models ~5.7 ms per second of audio (0.6 %); analyser
with the presence model 5.2 ms/s vs. 3.9 ms/s without; resampler 1.8 ms/s.

### Trial cues on clean recordings (2026-11-11, branch m9/audio-cues-truth, `audio_cues` v3)
- **Every trial starts out of digital silence.** Process loopback is silent through the loading screen
  (-120 dB steps until IN_MATCH), and ~17 s later the intro's camera cut fades the sound to -80..-90 dB
  for ~2 s. A patch measured against a silent background saturates (+45 dB in every band), so generator,
  gate-opened and sacrifice fired 1-2 s after IN_MATCH in all five clean trials (and gen + gate again at
  +19 s on Midwich). Now: a patch whose background holds silence (`SILENCE_DB`) or a dropout (a step
  `DROPOUT_DB` below the median of the last 15 s) is not scored, and each cue has a game-rule
  `earliest_s` after the trial start (generator 30 s, hook 20 s, sacrifice 60 s, gates 120 s) before
  which the detector never publishes (`CueDetector.trial_started`, set from IN_MATCH).
- **Starved recordings lost 60-80 % of their audio blocks** (183932: 518 s of sound in 1613 s;
  224642: 155 s in 805 s); `session.audio` glued the surviving blocks together, so the 44 examples from
  those sessions (34 hooks, 10 generators - the exact-0.0 held-out scores) were 0.6-4 s pieces at wrong
  times. `audio16k` now refuses a span with missing blocks; those sessions no longer train.
- **Examples must be confirmed by their sound**: the patch at the aligned onset must correlate
  (>= `CONFIRM_CORR`) with the element-wise median of the other confirmed examples - a run of false HUD
  hook labels cannot drag a median. Rejected examples (and why) are listed in the section (`rejected`).
- **Publishing needs held-out quality**: detection >= 50 % and estimated precision >= 80 % on sessions
  the model did not learn from (`PUBLISH_MIN_*` in the learner); otherwise `publish: false`, a
  `withheld` reason, and the health line says "not trusted yet".
- Whole-trial leave-one-session-out bench: `tools/audio_cue_bench.py` (scratch folder outside the repo).
- The opening guard is armed only when IN_MATCH follows a loading screen (not on a late join, a
  re-entry or a manual start), and a guarded crossing does not start the cue's refractory period.
- Known limit: the dropout gate may leave a real cue unscored in the seconds after loud chase music
  stops (the background is then more than 20 dB below the 15 s median).
- Known limit: the held-out false-alarm count divides by all background time, including steps the gate
  did not score, so the false-alarm rate is slightly optimistic.
- On the owner's evidence of 2026-11-11 every cue is withheld (held-out background of 5-13 min per cue
  cannot show 80 % precision; the rule-of-three bound needs about 2 h of alarm-free background).

### Recordings that would improve what
| Recording | Improves |
|---|---|
| 2-3 survivor trials where generators get done (play normally; ideally finish gens yourself and escape) | generator completed / exit gates powered / gate opened models (currently 0 examples - nothing is detected); exit-gate cues need an escape |
| more trials of any kind | hook screams of other survivors' voices (3 of 4 non-player screams scored low), sacrifice (needs 3 to publish), background coverage (menu-music and chase look-alikes) |
| S3 walk-in (killer bot/friend stops at ~30/20/10 m, F8 at each stop) | distance tiers (calibration) and the open tempo question; the 400 ms latency check |
| a trial with Visual Terror Radius OFF | shows the presence model works without the heart (it only uses audio, but its labels came from the heart) |

Replay any session against the current knowledge: `uv run python tools/audio_replay_eval.py <session>`.
