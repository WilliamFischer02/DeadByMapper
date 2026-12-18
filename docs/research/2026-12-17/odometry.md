# The picture's turn against the mouse's turn, on every stored trial (lane m20/odometry, 2026-12-17)

Question (lead's brief): the route's heading is mouse counts x a learned turn rate, and it is lost in jumps (10-25 deg a
minute, 150 deg once; 8 / 40 / 62 / 84 deg across four pinned carries), the turn rate scatters by up to 11 % between clean
closures and drifted between days on the desktop. Since M18 the knowledge folder holds a SECOND record of every turn: the
camera's yaw between every pair of stored frames (`camera_motion` v1, the band phase correlation of
`perception/body_motion.flow_features` at 160 px, about 12 pairs a second). Nobody had compared the two across all
sessions. What can the picture record tell, and does a fused heading place routes better where the owner's points are?

**Verdict: NO-GO for a fused heading (Q4 fails its stop rule on development AND held-out trials; nothing was built, no
switch, no learner version bump).** The picture record is a good *stillness* witness and a fair *timing* witness, but
not a turn witness: its gain is set by how near the scenery is (the camera orbits the character), changes by 7 % from
minute to minute and by up to 17-40 % between two trials of one map, and integrating it adds heading error faster than
it removes any. Details and what it IS good for in "What the picture record is good for" at the end.

Labels: MEASURED (a script on the owner's evidence), EYE (looked at), READ (a document), GUESS.
Data: a COPY of the owner's knowledge folder (`camera_motion`, `trial_tracks`, `trial_timeline`, `mouse_yaw`, `map_layout`,
`labels`; no pictures, no sound) and the recorded input of each session's `events.jsonl` (read only). No video was decoded,
no GPU used, nothing was written under `%LOCALAPPDATA%\DeadByMapper`. 79 trials in 77 sessions (10 desktop 1920x1080 FOV 95,
66 laptop 2560x1600 FOV 87, 3 starved desktop trials left out of every rate: 2026-11-10_183932, 224642, 231840).
Clock: seconds since the TRIAL start (the `camera_motion` / `trial_tracks` zero).
Scripts: `docs/research/2026-12-17/odometry/` (data stays in the lane's scratch): `extract_pairs.py` puts per frame pair
the counts (with the picture's 25 ms latency, heading audit), keys, own status, `mouse_yaw.foreign_camera_intervals`,
starved and input-stall masks next to the `camera_motion` columns; then one script per question. Run time: extraction
about 30 s per session, every analysis under a minute, the Q4 solves about 1 s per trial and variant.

## Stop rules (written before each experiment)

- **Q1** A trial is used for Q2-Q4 only if it is not starved (<= 10 % of its time under 20 fps, `mouse_yaw` rule), the
  picture gives a turn for >= 60 % of its own-camera pairs, and its noise at rest is p95 <= 0.5 deg per pair.
- **Q2** "The picture explains the closure spread" needs, over the trials with an accepted `mouse_yaw` closure: the
  picture's deg/count correlating with the closure's at r >= 0.7, AND the spread of closure / picture ratio less than half
  the spread of the closures. "The gain depends on turn speed" needs the within-trial ratio (slow bin / middle bin) to
  differ from 1 by > 5 % in the same direction in >= 75 % of trials (sign test p < 0.05). "The desktop's drift between
  days is a scale" needs the day means of the picture/count ratio to differ by more than 2 standard errors.
- **Q3** A "parting" is a stretch of <= 3 s in which picture and counts disagree by >= 10 deg (after the trial's own
  picture gain); a kind of parting counts as found when it is >= 3x more frequent in its context (status / action / key
  state) than in a matched control context.
- **Q4** (the lead's) (b) or (c) must lower the median hidden-point error by >= 20 % on held-out trials and raise it on
  none of them by more than 10 %; the picture record of ANOTHER trial of similar length must not help. Else OFF.
  Split chosen before any Q4 number: the 11 trials with the player's own points in time order, development = positions
  1, 3, 5, 7, 9 (2026-12-15_212701, 2026-12-16_103224, 164926, 225158, 2026-12-17_112007), held out = the other six
  (2026-12-15_221311, 2026-12-16_130138, 222953, 2026-12-17_104951, 113232, 115841).
- **Q5** report only; something is built only if the picture predicts the length error of pinned pieces at |r| >= 0.6.

## Q1. Sanity of the new evidence (MEASURED, 76 non-starved trials)

Per machine, median (IQR) over trials. "Own" = healthy / injured / unknown, outside `foreign_camera_intervals` (intro
10 s, carried, hooked, downed, 5 s around each change), not starved, no input stall, camera control. "Rest" = own, no
movement key, zero counts in the pair. Gains are picture deg / counted deg (counts x the trial's turn rate).

| | desktop (10) | laptop (66) |
|---|---|---|
| frame pairs per second | 11.5-12.7 | 11.3-12.7 |
| pairs more than 150 ms apart (lost frames) | 0 % (max 0.07 %) | 0 % (max 0.18 %) |
| own pairs with a picture turn ("turn seen") | 0.91 (0.89-0.92) | 0.87 (0.85-0.89) |
| **noise at rest**, p95 deg per pair | **0.15** (0.10-0.17) | **0.12** (0.08-0.17) |
| drift at rest, deg/s (abs) | 0.05 (0.03-0.12) | 0.04 (0.01-0.07) |
| **keys held, zero counts** (running past things), p95 deg per pair | **2.1** (1.6-2.8) | **2.5** (2.1-3.0) |
| ... its drift, deg/s (abs) | 1.4 (0.6-1.9) | 1.3 (0.5-2.4) |
| gain, slow turns (2-25 deg per pair, < 300 deg/s) | 0.85 (0.77-0.93) | 0.74 (0.69-0.77) |
| flicks (> 300 deg/s counted): share with a turn | 0.33 (0.29-0.36) | 0.26 (0.21-0.31) |
| flicks: gain of the ones seen | 0.77 (0.68-0.85) | 0.74 (0.70-0.79) |
| intro (first 10 s): picture turn / counted turn, deg | 211 / 228 | 177 / 201 |
| carried: picture turn, deg/s, while the counts are ~0 | 11.3 (7.4-12.6) | 7.9 (4.7-10.1) |
| carried: net picture - counted per trial, deg (abs) | 45 (26-68) | 44 (19-77) |
| hooked: gain (picture on counts, pairs > 2 deg counted) | 0.43 (0.00-0.66) | **0.03** (0.00-0.28) |

Verdict: the evidence is clean where nothing moves (0.12-0.15 deg p95 per pair, < 0.05 deg/s drift) and has no lost
frames. It is blind in three of four flicks (12 pairs a second, a flick of 150-250 deg leaves no overlap) and it reads
1.3-1.4 deg/s of false turn, with a sign that changes per trial, whenever the body moves without the mouse - the orbit
parallax of the band above the character. While hooked the picture does not follow the counts (laptop gain 0.03: the
clamped hook camera of round 7, while `carry.md` found the view returns to the all-counts heading after the unhook; both
can be true). Two trials fail the rest-noise rule (2026-12-16_111018 p95 0.90, 2026-12-17_115841 0.72) and are left out
of Q2; no trial fails "turn seen". Per-trial table: scratch `q1.md`.

## Q2. Turn rate from the picture (MEASURED)

Picture deg/count = robust slope (through 0, 3-MAD trim) of the picture yaw on the raw counts, own pairs, no strafe key,
2-25 deg counted, < 300 deg/s. Closure = `mouse_yaw` evidence `closure_deg_per_count` (accepted, gain-free).

**Q2a: does the picture follow the closures?** Trials with a closure:

| trial | pc | map | picture deg/count | standing only | closure | picture / closure |
|---|---|---|---|---|---|---|
| 2026-11-09_225642 #0 | desktop | Ormond Lake Mine | 0.090 | 0.088 | 0.108 | 0.834 |
| 2026-11-09_225642 #1 | desktop | Freddy Fazbear's | 0.083 | 0.090 | 0.108 | 0.769 |
| 2026-11-10_165507 | desktop | Mother's Dwelling | 0.098 | 0.097 | 0.104 | 0.940 |
| 2026-11-11_174648 | desktop | Treatment Theatre | 0.108 | 0.108 | 0.115 | 0.936 |
| 2026-12-14_164517 #0 / #1 | laptop | Mother's / Thompson | 0.107 / 0.112 | 0.111 / 0.111 | 0.132 | 0.808 / 0.847 |
| 2026-12-15_212701 | laptop | Freddy Fazbear's | 0.093 | 0.103 | 0.135 | 0.690 |
| 2026-12-15_213836 | laptop | Badham Preschool | 0.051 | 0.037 | 0.134 | 0.383 |
| 2026-12-15_215247 | laptop | Father Campbell's | 0.103 | 0.104 | 0.133 | 0.771 |
| 2026-12-15_220254 | laptop | Ormond Lake Mine | 0.089 | 0.085 | 0.124 | 0.717 |
| 2026-12-15_221311 | laptop | Coal Tower | 0.090 | 0.079 | 0.134 | 0.675 |
| 2026-12-16_101340 | laptop | Torment Creek | 0.118 | 0.118 | 0.135 | 0.871 |
| 2026-12-16_103224 | laptop | Freddy Fazbear's | 0.109 | 0.109 | 0.135 | 0.808 |
| 2026-12-16_105155 | laptop | Sanctum of Wrath | 0.105 | 0.106 | 0.134 | 0.783 |
| 2026-12-16_113834 | laptop | Pale Rose | 0.113 | 0.112 | 0.133 | 0.847 |
| 2026-12-16_121600 | laptop | Underground Complex | 0.107 | 0.098 | 0.136 | 0.786 |
| 2026-12-16_124845 | laptop | Disturbed Ward | 0.113 | 0.110 | 0.134 | 0.846 |
| 2026-12-16_210220 | laptop | Mother's Dwelling | 0.106 | 0.107 | 0.132 | 0.803 |
| 2026-12-16_220817 | laptop | Father Campbell's | 0.099 | 0.099 | 0.130 | 0.763 |
| 2026-12-16_222953 | laptop | Ironworks of Misery | 0.104 | 0.092 | 0.134 | 0.783 |
| 2026-12-17_145726 | laptop | Eyrie of Crows | 0.102 | 0.094 | 0.130 | 0.782 |

| summary | laptop | desktop |
|---|---|---|
| trials with a closure | 18 | 4 |
| r(closure, picture deg/count) | **0.20** | 0.58 (n 4) |
| closure CV / picture CV / (picture / closure) CV | 2.0 % / 14.2 % / 13.8 % | 3.7 % / 9.8 % / 8.3 % |
| picture deg/count over all trials | 0.1053, CV 11 % (66) | 0.0975, CV 15 % (10) |
| same map, same closure: Freddy Fazbear's 212701 / 103224 | picture 0.093 / 0.109 (+17 %), closures 0.1353 / 0.1352 | |
| same map, picture spread (no closure needed) | Disturbed Ward 0.066-0.117 (5 trials), Badham 0.051 / 0.083, Coal Tower 0.091 / 0.110, The Game 0.090 / 0.113 | |
| in-sample r(picture / closure gain, parallax per degree of turn `resid_h`) | -0.84 (17; driven by Badham, 0.38) | 0.15 |
| leave one out: rate from the picture corrected by that line / closure | CV **16 %**, 0.48-1.17 | - |

The picture's absolute rate is NOT a turn-rate measurement: on the laptop it scatters 7x more than the closures and
does not follow them (r 0.20, stop rule r >= 0.7: fails). Its gain (0.38-0.94) follows how near the scenery is - the
camera orbits the character, so the band shows D / (D + r) of the turn (CLAUDE.md) - and a parallax-based correction
does not survive leave-one-out. The desktop's 11 % (Mother's 0.1043 vs Treatment Theatre 0.1152) IS mirrored by the
picture (0.098 vs 0.108, ratios 0.940 / 0.936) but at a scatter of 8-17 % per trial that agreement is not evidence.

**Q2b/c: speed, direction, pitch, time (scenery shared within a trial, so ratios WITHIN a trial are fair).**

| within-trial ratio | laptop (66) | desktop (10) |
|---|---|---|
| pair slope, counted 10-50 deg/s / whole-trial slope | 0.951 (IQR 0.896-0.990), < 1 in 53/65 | 1.218 (1.107-1.316), > 1 in 10/10 |
| ... 50-150 deg/s | 0.997 (0.968-1.019) | 1.035 (0.983-1.055) |
| ... 150-300 deg/s | 0.950 (0.917-0.991), < 1 in 32/40 | 0.929 (0.884-0.955), < 1 in 8/8 |
| impulse response (share of the picture turn at lag k pairs of ~85 ms; k > 0 = picture later) | k -1 / 0 / +1: 0.03 / **0.96** / 0.04 | 0.09 / **0.84** / 0.11 |
| WHOLE turn episodes (rest to rest, every pair seen), picture / counted, by peak speed < 150 / 150-300 / 300-600 deg/s | 0.83 / 0.88 / 0.89 (223 / 241 / 73 episodes) | 0.97 / 0.98 / 1.00 (37 / 65 / 44) |
| within trial, fast (peak >= 300) / slow episodes | 1.02 (1.01-1.04), 3 trials with >= 5 of each | 1.04 (1.01-1.04), 3 trials |
| left / right slope | 1.015 (0.961-1.050) | 0.978 (0.905-1.023) |
| lower / upper half of the cumulative pitch counts | 1.033 (0.977-1.108) | 1.023 (0.991-1.044) |
| per-minute CV of the slope within a trial | 7.2 % | 7.7 % |

- **No speed-dependent gain.** The per-pair bins dip at both ends, but whole turn episodes, which do not care about
  timing, give the same ratio at every peak speed (fast / slow 1.02-1.04). The desktop's slow-bin excess (1.22 in 10 of
  10 trials) is TIMING, not gain: its picture is spread over the neighbouring pairs (impulse response 0.84 at lag 0
  against the laptop's 0.96, and symmetric - GUESS: jitter between input and frame timestamps rather than mouse
  smoothing, which would put the spread on one side only), so the small-count pairs at the start and end of a turn collect picture from the larger ones. The same
  effect is the "gain falls with turn speed 0.108 -> 0.065" of the first desktop calibration (docs/LOCALIZATION.md). It
  is harmless for dead reckoning (integrated it vanishes) - the speed stop rule fails (laptop 4.9 %, desktop opposite
  signs in the two outer bins), consistent with docs/research/2026-12-16/odometry.md 2e.
- **No direction asymmetry** (+-2 % medians), **no pitch effect** worth the name (pitch counts are clamped by the game
  at unknown limits, so the split is rough).
- **Lost frames: none** (Q1), so they cannot explain the 11 %.
- **The desktop's drift between days:** picture deg/count by day 2026-11-09 0.080 (SE 0.0065, n 3), 2026-11-11 0.095
  (SE 0.0072, n 5): +18 %, 1.5 standard errors - the direction of the +9..10 % of the closures, but below the 2-SE rule.
  Scale or events cannot be told from the picture: its per-minute scatter (7 %) and per-trial scatter (15 %) are larger
  than the effect. (That it is a scale and not events was shown from closures in docs/research/2026-12-16/odometry.md 2e:
  the error changes sign with the direction of the turn.)
- **Field of view**: the picture's own focal length comes from the setting; a wrong focal scales every picture yaw of a
  machine alike (`mouse_yaw` measured 80.9 deg indoors vs 95 set) - one reason the machines' absolute gains differ
  (0.74 vs 0.85). It changes nothing in a ratio within a machine.

What CAN be concluded from the picture's rate: ratios within a trial (speed, direction, timing) to about 2-5 %, and that
a per-trial rate change is not visible below ~15 %. What CANNOT: any absolute turn rate, any between-session rate
difference smaller than ~15-20 % (all the ones in question: 2 %, 7 %, 11 %).

## Q3. Where do the two records part? (MEASURED)

**Inside the trial** (3-s windows, 1-s step, all trials; picture divided by the trial's own slow-turn gain; "blind" =
< 70 % of the pairs have a picture turn while >= 10 deg were counted). Partings per minute of each context:

| context | minutes | counts, no picture turn | picture turn, no counts | both, disagree | picture blind | all partings / min | median size deg |
|---|---|---|---|---|---|---|---|
| intro (< 10 s) | 11.3 | 1.1 | **25.2** | 19.6 | 2.6 | 45.8 | 67 |
| carried | 30.5 | 1.1 | **8.3** | 3.6 | 6.8 | 12.9 | 26 |
| hooked | 62.4 | 2.4 | 2.0 | 6.8 | 3.3 | 11.2 | 27 |
| downed | 29.9 | 1.5 | 1.8 | 12.6 | 5.2 | 15.9 | 21 |
| status change +-3 s | 40.9 | 2.7 | 1.0 | 21.1 | 14.6 | 24.8 | 31 |
| interaction start / end +-2 s | 89.1 | 2.5 | 1.4 | 22.2 | 7.8 | 26.1 | 27 |
| interacting | 195.9 | 0.4 | 0.3 | 6.6 | 0.5 | 7.3 | 20 |
| own, running, no flick | 141.0 | 5.1 | 2.8 | 27.2 | 8.3 | 35.1 | 30 |
| own, standing, no flick | 27.9 | 2.7 | 2.6 | 9.7 | 0.6 | 14.9 | 22 |
| own, flick (> 300 deg/s) | 119.3 | 2.5 | 0.9 | 29.9 | 14.2 | 33.3 | 33 |

Found by the >= 3x rule: **picture turn without counts in the intro** (25.2 / min against 2.6 standing: the game's fly-by,
known) and **while carried** (8.3, 3x standing: the killer turning the camera, or the parallax of being walked - not
separable here; `carry.md` found mostly parallax with RootSIFT). Everything else is "both, disagree": the picture's local
gain differs from the trial's by more than 10 deg over a window that turned 100 deg or more, at 27-30 per minute while
running or flicking. That is the scenery gain of Q2 seen window by window, not a heading event. No context makes counts
without a picture turn 3x more often than standing (running: 1.9x). Not separately visible: vaults, pallet stuns, the
gate (they are not in the timeline; their windows fall under "running" or "interaction start / end").

**Across carries and hooks, against the owner's points** (`truth_ledger.gap_jumps`: the solved map-minus-recorded turn
after a gap minus before it; "picture - counted" = sum over the gap of picture / trial gain - counted, pairs with a turn):

| trial | gap (s) | both pieces pinned | pinned jump | picture coverage | counted in the gap | picture - counted | of it carried / hooked |
|---|---|---|---|---|---|---|---|
| 2026-12-15_212701 | 52-92 | no | -110.9 | 0.89 | 738 | -107.3 | 50 / -158 |
| 2026-12-15_212701 | 290-324 | yes | 84.8 | 0.85 | -28 | 63.9 | 57 / 7 |
| 2026-12-15_221311 | 162-185 | no | -0.8 | 0.74 | 78 | -81.5 | -83 / 2 |
| 2026-12-15_221311 | 294-330 | no | -159.0 | 0.74 | -127 | 282.8 | 118 / 165 |
| 2026-12-16_103224 | 126-155 | yes | 118.3 | 0.75 | -178 | -46.6 | 4 / -50 |
| 2026-12-16_103224 | 201-232 | yes | -91.0 | 0.83 | -50 | -50.6 | -52 / 1 |
| 2026-12-16_130138 | 135-184 | yes | 8.5 | 0.78 | 248 | -7.3 | 17 / -25 |
| 2026-12-16_130138 | 343-383 | yes | -39.7 | 0.81 | 228 | 19.2 | 45 / -25 |
| 2026-12-16_164926 | 428-445 | yes | -83.9 | 0.80 | -176 | 88.8 | 60 / 29 |
| 2026-12-16_164926 | 545-557 | yes | -62.5 | 0.64 | -155 | 5.7 | 7 / -1 |
| 2026-12-16_225158 | 371-417 | yes | -43.7 | 0.87 | 106 | -121.1 | -118 / -3 |
| 2026-12-17_104951 | 218-273 | yes | -24.5 | 0.87 | 122 | -34.4 | 0 / -34 |
| 2026-12-17_113232 | 139-183 | yes | 111.8 | 0.92 | 89 | 107.6 | 6 / 102 |
| 2026-12-17_113232 | 258-294 | yes | -102.0 | 0.81 | -237 | 35.6 | 36 / 0 |

(2026-12-17_115841's two gaps have no picture: its `camera_motion` covers only the first minutes, M19. Five more gaps
of 222953 / 225158 / 112007 with one side unpinned: scratch `q3_gaps.md`.)

Pinned on both sides, n 11: r(picture - counted, jump) = **0.20**; median |jump| 83.9 deg (the "kept heading" answer),
median |jump - picture| 58.9 deg, against 79.3 when the picture values are shuffled between the gaps (2000 draws; 25 %
of the draws do as well as the real values: **not significant**). Of all gaps two match within 4 deg (212701 52-92 s,
one side unpinned; 113232 139-183 s, almost all of it in the hook); of the 11, three are off by more than 100 deg. Note the size of the jumps themselves:
median 84 deg on 11 pinned gaps, far beyond the `KEPT_HEADING_SIGMA_DEG = 14` of the route model (it IS heavy-tailed by
design; this says the tail is the body of the distribution on the owner's pinned trials - for the solver lane).

**Inside a piece, against the owner's points** (consecutive chords of one piece, `truth_ledger.chords`; the pinned
change of the chords' turn against the change the picture's cumulative uncounted turn predicts): 45 chord pairs,
r = **0.07**; median |pinned change| 18.3 deg, median |picture prediction| 57.4 deg, median |pinned - picture| 61.0 deg
against 60.1 shuffled. Integrated over a piece, the picture's gain error grows faster than any real heading loss.

Verdict Q3: the moments where the records part are found only where they were known (the intro, being carried); a lost
heading inside the player's own camera cannot be put on a moment by this record, and across a carry its prediction is
not better than chance on the owner's pins.

## Q4. Does a fused heading place routes better? (MEASURED, route solver as shipped, leave one group out)

Variants (corrections are added to the counted heading per frame pair, re-integrated with `track.integrate` at the
trial's own turn rate, then `route_input_from` + `truth_ledger.leave_one_out`):
(a) counts only, as today; (b) `b_gaps`: the picture's uncounted turn inside carried / hooked pairs (the moments of Q3),
`b_rest`: also own pairs with no key and zero counts, `b_gaps_rest`: both; (c) a per-pair filter: weight q^2 / (q^2 + p^2)
on the picture's uncounted turn, p = picture noise (0.15 deg standing, 0.5 / 2 deg with keys, + 10 % of the counted turn,
infinite in flicks / blind / foreign pairs), q = prior on an uncounted camera turn per pair (0.3 / 1 / 3 deg), the
picture gain per trial or local (+-30 s).

Development (5 trials; pooled median of the hidden-point errors, m; per-trial medians):

| variant | pooled | 212701 | 103224 | 164926 | 225158 | 112007 |
|---|---|---|---|---|---|---|
| (a) counts | **5.98** | 2.4 | 6.8 | 4.8 | 32.0 | 1.8 |
| (b) gaps | 5.98 | 2.4 | 6.8 | 4.8 | 32.1 | 1.8 |
| (b) rest | 6.81 | 2.2 | 7.8 | 5.0 | 32.0 | 3.2 |
| (b) gaps + rest | 6.81 | 2.2 | 7.9 | 5.0 | 32.1 | 3.2 |
| (c) q 0.3, run 0.5 | 7.26 | 5.0 | 4.7 | 6.2 | 29.3 | 2.9 |
| (c) q 0.3, run 2 | 7.22 | 4.0 | 7.7 | 4.9 | 31.4 | 3.2 |
| (c) q 1, run 0.5 | 10.99 | 8.1 | 14.0 | 9.9 | 35.3 | 4.2 |
| (c) q 1, run 2 | 7.18 | 4.6 | 7.6 | 6.1 | 28.2 | 2.9 |
| (c) q 3, run 0.5 | 13.63 | 8.8 | 28.5 | 12.3 | 36.8 | 3.6 |
| (c) q 3, run 2 | 10.95 | 9.3 | 16.3 | 9.9 | 34.9 | 4.0 |
| (c) any of the above with the local gain | within 0.2 of the same row | | | | | |

Nothing beats (a) on development; the more weight the picture gets, the worse. Chosen for the single held-out score
(the best non-(a) of each kind): (b) = gaps, (c) = q 1, run 2.

Held out (6 trials), scored once:

| variant | pooled | 221311 | 130138 | 222953 | 104951 | 113232 | 115841 |
|---|---|---|---|---|---|---|---|
| (a) counts | **8.04** | 2.1 | 5.3 | 61.2 | 11.6 | 12.7 | 7.2 |
| (b) gaps | 8.77 (+9 %) | **22.5** | 5.3 | 61.2 | 11.6 | 12.7 | 7.2 |
| (c) q 1, run 2 | 10.55 (+31 %) | **27.5** | 6.8 | 65.9 | 11.8 | 14.5 | 7.2 |
| CONTROL (b) with the picture of the trial of most similar length | 9.33 | 27.7 | 6.3 | 61.2 | 11.7 | 14.8 | 7.2 |
| CONTROL (c) with the picture of the trial of most similar length | 11.04 | 32.6 | 7.0 | 44.9 | 20.8 | 14.9 | 7.0 |

**Stop rule: fails** (needed -20 % pooled and no trial worse by > 10 %; got +9 % / +31 % and 221311 ten times worse). The
real picture record does only slightly better than another trial's record (control), i.e. it adds mostly noise. (b) is
identical to (a) wherever both pieces of a gap carry the player's points (the solver lets the points decide the turn
across a gap); it only acts where a piece is thinly pinned - 221311 (5 points), where it rotates a piece wrongly.
Caveats: the owner placed these points on a page that SHOWED the counted route (truth.md), which favours (a); but the
in-piece chord test above (r 0.07, the pinned turn changes are 18 deg, so the points do depart from the counted route)
and the control say the same thing without that bias. 115841 has picture only for its first minutes. Simulator: not
used (it has no second heading record; brief).

## Q5. Steps: does the picture predict the length error of dead-reckoned pieces? (MEASURED, report only)

39 chords >= 20 m between consecutive pinned groups of one piece with movement keys held (`truth_ledger.chords`,
`LONG_CHORD_M`): map / route length median 1.044. Correlation of log(map / route) with the share of keys-held pairs the
shipped `body_motion` translating model calls "not translating" (P < 0.35; median share 1.3 %): r = **0.05**; with the
picture's forward-speed proxy (`vdiv`, median over keys-held pairs): r = **0.09**. Stop rule |r| >= 0.6: fails; nothing
built. Consistent with docs/research/2026-12-16/odometry.md section 1 (blocked movement is rare: < 0.1 m per minute) and
its negative speed result (the flow's scale follows scene depth, not speed).

## What the picture record is good for, and what not (so nobody tries again blind)

GOOD for (MEASURED above):
- **Stillness**: at rest it reads 0.12-0.15 deg p95 per pair and < 0.05 deg/s drift. "The camera did not turn while the
  player stood still" is reliable - e.g. to see the game turning the camera with no counts (the intro: 25 partings a
  minute; being carried: 8).
- **Timing**: the lag between input and picture per machine (laptop concentrated at lag 0, desktop spread over +-1 pair:
  the desktop recordings have input-to-frame jitter). Any per-pair comparison on desktop sessions must allow +-1 pair.
- **Ratios inside one trial** to 2-5 %: speed (no speed-dependent turn gain: whole turn episodes 1.02-1.04 fast / slow),
  direction (left / right within 2 %).
- **Frame health**: no lost frame runs in 76 trials (max 0.18 % of pairs > 150 ms).

NOT good for:
- **An absolute or per-session turn rate** (gain 0.38-0.94 by scenery; 17 % apart on two trials of one map with the same
  closure; leave-one-out parallax correction still 16 %). The closures stay the only turn-rate truth.
- **A heading integrated over a piece** (7 % gain change per minute; over a piece it predicts 57 deg of heading change
  where the owner's points show 18).
- **The heading across a carry / hook** (r 0.20 on 11 pinned gaps, chance level).
- **Flicks** (three of four unseen at 12 pairs a second) and **running without the mouse** (1.3 deg/s false turn).
- **Speed or blocked steps** (Q5).

What would change the answer: a gain-free comparison (two views of the same place: the heading audit's keyframe pairs,
`perception/view_shift.py`), which needs pictures, not a per-pair yaw. The kept `trial_pictures` (1 a second) can do that
only at returns, not through turns; a `camera_motion` v2 that also stored the yaw of the FAR part of the band only (the
pixels whose flow agrees with the largest shift) might lift the gain to ~1 and halve the scenery spread - GUESS, untested,
and a learner version bump (re-extraction needs the video, which is deleted for old sessions).

## Benches

No file under `src/` changed: `tools/bench_localization.py` (50 seeds) was run once on this branch to have the numbers
at hand (below); `bench_global.py` was not run (nothing it reads changed). No false-LOCKED row was added because nothing
new can steer the localizer.

`uv run python tools/bench_localization.py` (defaults, this branch = 71d225e + docs only), MEASURED:

```
map=test_realm.test_arena seeds=50 visits=4 particles=5000 dpc_error=+1.5% realism=None
  after fix 1:  10.0% within 3 m  (n=50)
  after fix 2:  22.0% within 3 m  (n=50)
  after fix 3:  72.0% within 3 m  (n=50)
  after fix 4:  96.0% within 3 m  (n=50)
  final error: median 1.13 m, p90 1.69 m, max 58.96 m
  first LOCKED at: median 52 s (29/50 runs locked)
  FALSE-LOCKED: 0.00% of LOCKED samples had error > 5 m; RUNS: 0/29 locked runs ever > 5 m wrong while LOCKED (95 % 0.0-11.9 %)
  cost: 1.73 ms per 60 Hz tick
  dot RUNS: 31/50 runs showed a dot; 0/31 of them a dot > 20 m wrong (95 % 0.0-11.2 %)
  display: jumps/run 0.00 (max 0), dot shown while > 20 m wrong 0.00 % (0/4931), AREA covers truth 66 % (71203 samples), first DOT median 52 s (31/50)
  switches granted / withheld: 0 / 0
  governor: 0.135 ms mean / 0.41 ms p99 per publish
```
