# What the game gives for free: the opening swing and the exit-gate switch auras (lane m20/scripted, 2026-12-17)

Research only. Nothing in `src/`, no learner, no switch. Labels: MEASURED (a script on the owner's recordings / a copy of the
knowledge folder), EYE (I looked at contact sheets, scratch only), READ (a document), GUESS.
Scripts: `docs/research/2026-12-17/scripted/` (run with the repository's `uv run`, `PYTHONPATH=<that folder>`); data, frames,
crops and contact sheets stay in the lane's scratch folder, never in git. The owner's folder was only read; the knowledge
evidence used was COPIED first (no sound, no pictures). Video was decoded with the game closed (checked before every trial),
below-normal priority, two threads. No GPU.

STATUS: in progress (this file is written as the work goes).

## Stop rules (written before each experiment)

- **A1 "the swing is the same every time"**: over >= 30 trials of both machines, the spread (standard deviation / mean) of the
  swing's total TRUE angle between trials below 3 %, and of its duration below 3 %. The true angle is the camera's rotation
  from the essential matrix of matched points (independent of how far the scenery is), not the band phase correlation of
  `camera_motion` (whose gain follows the scenery: odometry.md). Control: the same integration over the same length of
  standing still later in the trial.
- **A2 (degrees per pixel)** and **A4 (metric depth)** are only attempted if A1 passes; they stop if the spread is above 3 %.
- **A3 (start strips)** stands on its own: EYE verdict on 20 strips; "starts repeat per map" needs, for maps with >= 2 trials,
  strip pairs of one map to match better than same-realm pairs AND better than a colour-only control.
- **B (gate auras)**: the reader is built on development trials only and frozen; scored ONCE on held-out trials. Stop: median
  distance of the triangulated point to the gate the player then used above 8 m, or ANY false point in ten trials without power.

## Split for B (chosen before any reader number, by `b1_scan.py split`)

Every trial whose HUD said "gates powered" while the own status was healthy / injured and whose video still exists, in time
order (31 trials); odd positions = development (16), even = held out (15). No-power control: 10 non-starved trials without
power, spread over the list, window 120-180 s of the trial.

- development: 2026-11-10_155752, 2026-11-10_224642 (starved), 2026-12-14_164517 #1, 2026-12-14_210756, 2026-12-15_192747,
  2026-12-15_215247, 2026-12-16_101340, 2026-12-16_121600, 2026-12-16_200253, 2026-12-16_204650, 2026-12-16_220817,
  2026-12-16_225158, 2026-12-17_112007, 2026-12-17_115841, 2026-12-17_150907, 2026-12-17_185401
- held out: 2026-11-10_165507, 2026-11-11_004523, 2026-12-14_204348, 2026-12-14_223818, 2026-12-15_202354, 2026-12-15_221311,
  2026-12-16_105155, 2026-12-16_124845, 2026-12-16_203417, 2026-12-16_213516, 2026-12-16_222953, 2026-12-17_104951,
  2026-12-17_113232, 2026-12-17_145726, 2026-12-17_184331
- no power: 2026-11-09_222643, 2026-11-11_010429, 2026-11-11_174648, 2026-12-14_194422, 2026-12-14_202803, 2026-12-15_194043,
  2026-12-15_201310, 2026-12-15_212701, 2026-12-16_112058, 2026-12-16_202241
