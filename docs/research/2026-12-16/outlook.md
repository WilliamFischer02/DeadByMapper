# Outlook: what to add to, change in, or drop from the way the program finds the player (M16, lane `outlook`)

2026-12-16. Research only, no code in `src/`. Every claim is MEASURED (here, or in the named document of this repo), READ (a page
opened for this document, section 7) or GUESS. "Pilot" = a quick look made for this document on stored evidence; every pilot chose its
settings on the same trials it was scored on, so a pilot says "worth an experiment", never "works".

## 0. The answer in six lines

1. The position is not lost in one place. It is never *found*: no real trial has ever been LOCKED, and no automatic cue we have or
   could add in this milestone carries enough information to find it alone.
2. The player's click does. In simulation three well-chosen pins bring a route piece from 43 m to 3-6 m. Two exit-gate sightings, the
   best new automatic cue found here, leave the best guess 44 m off.
3. So the next algorithm is: the program prepares, asks the ONE question that splits its own hypotheses, and learns from the answer.
4. The same pins are the first ground truth this project has. Score every detector against them before building another one.
5. Two automatic additions are worth their cost: the turn scale as an unknown of each trial, and the exit-gate switch auras.
6. Stop looking for position in the picture's geometry without links (walls from depth, vanishing points, sky, light,
   walking direction). Five tries, five negatives.

## 1. The algorithm today, as a chain

| Stage | Measures | Measured error | Source |
|---|---|---|---|
| Keys x speed | distance walked | 16-24 % too LONG (2 laptop trials, against MapAnything); stalls and diagonals are named sources | odometry.md |
| Mouse counts x turn rate | heading | a scale error per session, -4..+10 %; desktop 0.109 +-7 %, laptop 0.132 +-11 % deg/count | odometry.md, LOCALIZATION.md |
| Camera that is not the player's | (nothing: counts are 0) | a carry turns the view by 47 deg median, up to 165; hooked: 10 % of the counts arrive | 2026-12-15/1_camera_and_falls.md |
| HUD and action labels | "at a generator / gate / hook now" | good in time, says nothing about WHICH generator | CLAUDE.md |
| Outline + particle filter / grid | where the route fits | about 0 bits in 4 min from the outline alone; about 7 bits are needed | observability.md |
| Batch alignment after the trial | one rigid placement | agrees with the owner's hand placement at chance on 3 of 5 maps | observability.md |
| Placing on lists of generator places | which place | right 90-96 % with the trial's 7 true places, a third or less with 21+, confidently wrong 1-5 of 48 | m14/autofit |
| Links between views (same place seen twice) | closure | offline 168 consistent, 0 false of 60 by eye; live 1 link in 45 breaks; across trials 2 links in 14 pairs, 0 false in 154 null runs | landmarks.md, cross_trial_links.md |
| `DisplayGovernor` | whether to show a dot | no recorded trial earns one | LOCALIZATION.md |

**Where the position is lost, in order of size**

1. *At the start.* Nothing says where on the map the trial began. Everything later is relative to that.
2. *At every carry.* 47 of 50 stored trials contain at least one, 122 in all (MEASURED, counted here). Heading and place restart each time.
3. *Along the route.* Heading and length each cost 30-50 m at the end of 8 min (odometry.md).
4. *In the map.* The places we could recognise (main building, shack) are drawn from unverified pictures, and a box drawn 10 m off
   makes 9 of 27 first locks wrong (observability.md, K6).

The one pinned trial (2026-12-15_221311, Coal Tower, two carries) shows all four: generator 70 m off, gate 97 m off.

**What the rest of the field does.** The closest competition is the floor-plan track of the Hilti-Trimble SLAM Challenge 2026: the best
teams reach 0.24-0.50 m, all by matching interior WALLS to the plan, and every team was GIVEN the starting pose; that "shifted the task
from global place recognition to local map matching" (READ, S1). PALMS+ without a start pose gets 30 % of single views within 1 m / 30 deg
in buildings (READ, S2). UMLoc halves its drift with a plan that has walls (12.1 % -> 5.9 %, READ, S3). We have neither the walls nor the
start. The walls cannot be had (observability.md); the start can be asked for.

## 2. Pilots made for this document

All on stored evidence, CPU, two threads, the game closed. Scripts and contact sheets stay in the lane's scratch folder, never in git.

**P1. Which moment should the player pin?** (simulation: 38 real outlines, 83 real route pieces, a pin is good to 4 m = GUESS)

| median error of the whole piece, m (90th percentile) | no pin | 1 pin | 2 pins | 3 pins |
|---|---|---|---|---|
| random moments | 43 (70) | 14 (37) | 5.7 (18) | 4.3 (8.5) |
| first, last, middle | 43 (70) | 17 (45) | 4.6 (8.5) | 3.2 (6.1) |
| where the placements spread most | 43 (70) | 18 (43) | **3.5 (6.5)** | 3.1 (6.0) |
| same, route bent 7 % per turn and 18 % long | 43 (73) | 18 (42) | 5.7 (9.3) | 5.6 (9.3) |

Reading: the second question matters most (5.7 -> 3.5 m; the bad cases 18 -> 6.5 m). The FIRST question must not be the most-spread moment:
a random one is better there. "First, last, middle" gets most of the gain without any mathematics. On bent routes a third pin adds
nothing to a rigid fit, so the solver must be allowed to bend (proposal 3). 143 and 148 simulated pieces, one run each.

**P2. Exit-gate switch auras.** When the gates are powered the game shows survivors both switches through walls for 12 s (READ, S4;
named in 2026-12-14/5_game_rules_as_evidence.md, never looked at). By eye, on frames at about 1 per second: visible in 11 of 11 trials,
both machines, dark, fog, indoor. A 30-line colour-and-shape test fires on 43 of 119 frames inside the 13 s, 1 of 298 in the minute before,
2 of 159 after; by eye about 3 of the 43 are something else (the sun, the own character's glowing heart, another aura) and many icons are missed.
- Four of ten trials give a point with a bounded error; the others have too few sightings or walk straight at the gate.
- In three trials the player then used that gate. Distance from the triangulated point to the stop: 3.3, 2.5, 4.8 m. With the bearings
  shuffled: 13, 33, 5.3 m. The third proves nothing (the player ran straight at it).
- In a fourth trial the player stopped at a gate 52 m from the point, whose error along the ray was 85 m. Not usable, possibly the other gate.
- The icon does not shrink with distance (21-30 px from 48 m to 13 m): no range from its size.

*What it is worth* (simulation on the same outlines, 147 runs): route inside the outline 1.7 bits, one gate 3.2, both 4.7. Best guess
within 10 m: 2 % -> 4 % -> 12 %. No run put half its weight on the right place. So a strong addition to pins, and no fix by itself.

**P3. The trial's first 6 s.** This repo only ever excludes the "intro fly-by". By eye on 5 trials it is no fly-by: the camera makes about a
half turn AROUND the standing character, front to back, no mouse involved, then hands over. See proposal 8.

**P4. Negative: walking directions as a compass** (heuristic drift elimination, until now dismissed here "from memory"). Four-fold
concentration of straight walks 0.375 against 0.353 / 0.336 for three- and five-fold controls (62 outdoor windows). Players do not walk
along the map's grid. The literature agrees that it can "even damage" the result away from straight corridors (READ, S5).

**P5. Negative: light direction as a compass**, with the own character as the light probe (11 860 frames, 30 segments). The two halves of a segment
agree within 30 deg in 20 % of cases, chance is 17 %. The whole picture's brightness reaches 30 % and follows the place, not the heading.

**P6. Sound.** The recorder stores game sound in mono (`recording/media.py`). Whether a running generator can be heard left or right cannot be
tested on any recording made so far.

## 3. Candidates from the literature

Licences: code / weights, read in the repository or on the model card unless marked. "After" = after the trial.

| Candidate | What it would measure here | Licence | Cost | Why it should survive this footage | Verdict |
|---|---|---|---|---|---|
| LoMa-B (2026), local matcher the size of LightGlue | the same place from another side, across a carry | code MIT, matcher Apache-2.0; a set of weights "trained on only commercially licensed datasets" exists, its own licence text not opened | after; speed not published | 68.8 mAA on WxBS, the hard wide-baseline test, against 55.4 for RoMa v2 (READ, S6, S7; two different evaluations) | try first (proposal 5) |
| RoMa v2 (2025), dense matcher | same | code MIT "except DINOv3", which has its own licence | 4.8 GB at batch 8 on an H200 | gives an error estimate per pixel | second choice |
| MatchAnything / MINIMA | same | MatchAnything: own "Project Registration" licence, use by a company must be registered with contact details; MINIMA: Apache-2.0 code, weights not checked | after | trained across picture types | MatchAnything no; MINIMA spare |
| Doppelgangers++ | "same place or only the same tile?" | CC BY-NC-SA 4.0 | - | average precision 0.95-0.97 on street pictures (READ, S8) | idea only: train our own small head |
| MapAnything | metric motion over <= 5 s | code Apache; use the `-apache` weights | 5 GB, 22 min per 10-min trial (odometry.md) | 0.3-0.7 m per piece, measured here | keep as the yardstick |
| Depth Anything 3 small / base | same, smaller (0.08 / 0.12 B) | weights Apache-2.0; code licence not checked | streaming version "less than 12GB", too much for 8 GB | no evidence on game footage | only if MapAnything is too slow |
| VGGT-SLAM 2.0, VGGT-Long | whole-trial reconstruction | VGGT's own licence | robot with a Jetson Thor | the 2026 survey: loop closure lowers 30.1 to 10.0 m on long runs, and "relative poses compound" (READ in part, S9) | no: chained it already failed here |
| VIStream (2026), camera + inertial | our mouse counts as the gyroscope | no licence stated, code only promised | - | right idea, no code | watch |
| ViPE | camera path with moving things masked | Apache-2.0 except one non-commercial part (project page, search result); estimates the lens, which we know | GPU | masks the own character | no gain over MapAnything |
| Qwen3-VL-4B | "is the main building / shack in this still?" | Apache-2.0 | about 3 GB at 4 bits (third party) | the generation before it got 43-47 % on relative direction with chance at 25 % (READ, S10): names things, cannot place them | teacher for names only (proposal 6) |
| MegaLoc / SALAD | place recognition | MegaLoc MIT; SALAD GPL-3 | small | single views on repeated tiles: already 8 of 45 here | only as a pre-filter for proposal 5 |
| MH-iSAM2, max-mixtures | keeping several answers alive | MH-iSAM2 licence not checked | CPU | built for "which of the identical objects" (READ, S11, S12) | the m16 solver keeps several proposals already; borrow the pruning rule (drop what fails its own 95 % test) |
| HitL-SLAM | human corrections as constraints | LGPL-3 | CPU | a map of over 3 000 poses needed 16 corrections; on four maps errors of up to 3.3 m fell to 0.06 m or less (READ, S13) | idea: "this wall and that wall are the same line" is a valid correction too |
| Crowd mapping (Walkie-Markie) | map from many walks | paper | CPU | 5-6 rounds gave a good map BECAUSE radio marks tied the walks (READ, S14) | confirms m15: no links, no map |
| Ninjabrain Bot (speedrunning) | a place from a few bearings plus the game's placement rules | GPL-3, study only | - | same problem as the gate auras: noisy angles, known rules, certainty shown to the player (READ, S15) | copy the idea: let the player calibrate the angle error once |

Game analytics (League of Legends, Apex, Call of Duty write-ups) all read a minimap or a compass on screen. This game has neither. No write-up was
found that places a third-person camera on a map without one.

## 4. Proposals, ranked by expected gain on this footage per effort

Gains are GUESSES from the measurements named. Every one that can move the dot needs its own false-LOCKED row before it goes live.

### 1. Ask the one question that helps most (editor, after the trial)
- *What.* After a trial the program opens the still of one moment and asks "where were you here?" First question: the start of the longest piece
  or a generator stop, whichever the player will recognise. After that: the moment where the remaining placements lie furthest
  apart. When two or three placements remain, show them as A / B / neither. Stop asking when the spread is under 8 m.
- *Attacks* losses 1 and 2. *Gain:* a piece from about 43 m to 4-6 m with two or three answers (P1); on bent real routes less. A typical trial has
  2-4 pieces, so the next question may well be on another piece.
- *Evidence elsewhere:* a robot that chose its questions by information gain ended with 86 % less uncertainty than without
  questions, and 67 % less than with the same number of random questions (two guided tours, READ, S16).
- *Effort* 2-3 days on top of the m16 editor. *Risk:* the player does not recognise the still. Always offer "not sure, another one".
- *Experiment.* (a) In the solver lane's simulator: this rule against random, against "first, last, middle", against "generators only"; count
  answers needed until the route is within 8 m. (b) Five real trials, pinned completely by the owner, replayed as if asked one by one.
- *Control:* the same rule on shuffled placements. *Stop:* if it saves less than one answer per trial against "first, last, middle", ship that order.

### 2. The truth ledger: score everything against the pins (after the trial)
- *What.* One table. Each pin is hidden in turn, the route is solved from the others, and the error at the hidden pin is written down in metres. The same
  pins then score turn scale, length, carry handling, links, gate bearings, the autofit, and whether a "70 %" proposal is right 70 % of the time.
- *Two rules make it truth.* The first pins of a trial are placed BLIND, with the still shown and the program's route hidden. And one pin in five is
  asked twice on another day, which gives the player's own error. Without these the ledger measures agreement with the program's own suggestion. A trial
  with 2 784 annotators found that needing to type a correction lowers the number of corrections (READ, S17); it could not measure the pull of the
  suggestion itself.
- *Attacks* nothing directly. It decides every other line here, and ends the state in which no real error in metres is known.
- *Effort* 1-2 days. *Risk:* few pins; report trials, not pins.
- *Experiment.* Ten trials on at least five maps, 5 or more pins each, two per piece. *Controls:* pins moved to random times; the route turned at random; the
  wrong map. *Stop:* if the player's own repeat error is above 10 m, pins may place a route but may not score a detector.

### 3. The turn scale and the length as unknowns of each trial (solver, after the trial; live later)
- *What.* The solver gets one turn scale and one length scale per trial, with today's sigma as the prior, and bends the route in proportion to the
  turns COUNTED, not to time.
- *Attacks* loss 3. Already measured offline: closures fall from 34 to 23 deg on the desktop, 7.1 to 4.0 on the laptop. *Gain:* a third of the heading drift,
  perhaps 10-15 m at the end of a long piece; plus the 16-24 % length error.
- *Effort* 1-2 days in the solver. *Risk:* a free scale swallows a wrong pin. Keep the prior, show the value.
- *Experiment.* Hidden-pin error with three laws: bend by turn, by time, by distance. *Control:* scales swapped between trials of the same machine. *Stop:* no
  scale if "by turn" does not beat "by time" in two thirds of at least ten trials.

### 4. Exit-gate switch auras (after the trial first, then live)
- *What.* Read the white switch icons in the 12 s after "gates powered"; two bearings per moment, joined with the short walk in between, give one or two
  points that must lie on the outer wall.
- *Attacks* loss 2 on the LAST piece, the one with the fewest anchors. *Reach:* gates powered in 20 of 50 stored trials, own camera in 16. *Gain:* about 1.5 bits
  per gate (P2); it decides between placements that pins or generators have left, and feeds "two gates at most, on the wall" without a visit.
- *Effort* 3-4 days including the reader at 15 fps. *Risk:* colours can be changed in the game's settings; perk auras look similar; walking
  straight at a gate gives no distance.
- *Fair play.* The icon is on the player's own screen. Teammates' and the killer's auras are in the same frames: the reader must reject them and store
  nothing about them. To be passed by the fair-play reviewer BEFORE it is built.
- *Experiment.* Freeze the pilot's reader; score once on trials recorded from now on. Distance from the triangulated point to the gate the player then uses,
  and to the gate pins. *Controls:* bearings shuffled in time; the minute before power. *Stop:* median above 8 m, or any false point in ten trials without power.

### 5. A modern matcher plus our own "same place or same tile?" check, across carries (after the trial)
- *What.* For the two sides of a break, match candidate stills with LoMa-B, and let a small classifier trained on OUR negatives decide. Negatives are free:
  two different maps can never be the same place, so every match between them is a lie to learn from.
- *Attacks* loss 2: 122 breaks. Today XFeat returns 3 of 17 and ORB 2 of 17 at 0 false in 276. *Gain:* GUESS 6-8 of 17, which would join perhaps a quarter of
  the pieces without a question.
- *Effort* 4-6 days; weights are a download the owner must allow. *Risk:* same realm, same tiles: cross-map negatives from one realm are the ones that count.
- *Experiment.* The existing bench of 17 returns and 276 null pairs, unchanged, once. *Control:* the null pairs, plus same-realm pairs. *Stop:* fewer than 6 of 17
  at 0 false.

### 6. Yes / no questions about the two fixed buildings, prepared by a local model (after the trial)
- *What.* Main building and shack are the only unique things on a map. A small model picks stills that may show them; the player says yes or no. Each yes is a
  label for a detector of our own AND a check of the drawn box.
- *Attacks* loss 4 and the largest simulated gain there is: correct by 90 s from 4 % to 29 % when both are recognised (observability.md).
- *Effort* 3 days, a 4-8 GB download to be allowed. *Risk:* box errors of 10 m make it harmful; pins must verify the box first.
- *Experiment.* 100 stills from 10 trials. *Control:* the same question on stills from maps without that building. *Stop:* fewer than 60 % of the proposed stills
  right, or fewer than one right still per trial.

### 7. Count how many generator places a map has, from the pins (after the trial)
- *What.* Whether a map has 14 or 40 possible places decides whether a list can ever place a route (90 % against a third). Ecologists estimate unseen species from
  how many were seen once and twice: `seen + once^2 / (2 x twice)`, a lower bound (READ, S18). Pinned generators give exactly those counts.
- *Gain:* none in metres; it closes or opens the whole autofit branch for a few hours' work. *Effort* half a day after proposal 2. *Risk:* needs about 4 pinned trials
  on ONE map; today 4 maps have 3 or more trials.
- *Experiment.* First on simulated pools of 14, 28 and 40. *Control:* pins with 5 m of extra noise. *Stop:* if the simulation cannot tell 14 from 40 with 5 trials.

### 8. The opening half turn: a free panorama of the start (nobody here has thought of it)
- *What.* For about 6 s the game itself swings the camera around the standing character (P3). The movement needs no mouse, its centre is the exact start of the route,
  and the camera travels a half circle about 5 m wide (GUESS, from the 2.7 m camera arm). That is a wide baseline with a known size, once per trial.
- *Uses.* (a) Metric depth of the surroundings at the start, without keys or turn rate. (b) If the swing is identical every time, the true turn per pixel of the session, to check
  the lens. (c) The best possible still for question 1: "where is this?" with a view of 180 deg and more.
- *Attacks* loss 1. *Gain:* GUESS; (c) is nearly free and may raise the share of questions the player can answer.
- *Effort* half a day for the measurement. *Risk:* the own character covers the middle; the swing may differ between trials.
- *Experiment.* The picture's turn over the first 6 s in 20 trials. *Control:* 6 s of standing still later in the trial. *Stop for (a) and (b):* spread between trials above 3 %.
  (c) stands on its own: can the owner place 10 starts from the strip, against 10 single stills?

**Start with 1 and 2.** They share one thing only the owner can give: about ten trials with at least five pins each, the first two per trial placed blind. Until those
exist, run 1(a) in the simulator and 7's simulation, and prepare 4's frozen reader.

Below the line: learned walking corrections from MapAnything pieces (two trials of evidence, wait for the ledger); stereo sound (needs a recorder change and an owner's yes first;
one test match would answer it).

## 5. What to stop doing

| Stop | Because |
|---|---|
| Trying to LOCK on the outline alone, or expecting a better heading to fix it | about 0 bits in 4 min; better heading moves 9 % to 19 % at best |
| Placing routes on published generator lists | a third or less right with 21+ places, confidently wrong; wait for proposal 7 |
| Judging a method by the old hand placements of whole routes | a rigid route cannot be right after a carry; agreement was at chance on 3 of 5 maps |
| Live loop closures | 1 link in 45 breaks for 8-12 % of a core; keep them after the trial |
| Walls from depth or motion | 90.9 % "right" against 90.4 % for randomly turned data |
| The wall-contact detector and hand-labelled strips for it | recall 0.09, raters agree on 11 of 20, about 1 m per trial at stake |
| Compasses from vanishing points, sky, light, walking direction | four negatives against controls (two of them here) |
| Building a map from play without links or pins | shape alone joins wrong; 16 links per trial needed, 2 found in 14 pairs |
| Whole-trial chained visual odometry | unusable here, and the survey of 66 set-ups names the same cause |
| Sound cues as a position source | no cue passes its bar; the HUD is better |

## 6. Limits of this document

- P1 and P2's simulation use outlines that are `verified: false`, uniform gate places (the rule is "random in the outer wall"; minimum distances are not known), a 4 m pin, and one rigid piece
  at a time. They rank ideas; they do not predict the real error.
- P2's reader was written while looking at the trials it was scored on. Ten trials with detections, three checks, one of them empty.
- Only abstracts were read for some sources (marked below). Speeds on the laptop's GPU are unknown for every new model: none was downloaded.

## 7. Sources

Opened for this document; (a) = abstract only, (p) = opened in part.

S1 Hilti-Trimble SLAM Challenge 2026, arxiv.org/html/2607.06464. S2 PALMS+, arxiv.org/html/2511.09724v1. S3 UMLoc, arxiv.org/html/2601.06602v1. S4 Exit gates, deadbydaylight.wiki.gg/wiki/Exit_Gates.
S5 eHDE, pmc.ncbi.nlm.nih.gov/articles/PMC7070454. S6 LoMa, github.com/davnords/LoMa (README, LICENSE) and arxiv.org/abs/2604.04931 (a). S7 RoMa v2, arxiv.org/html/2511.15706v2 (p),
github.com/Parskatt/RoMaV2 (README, LICENSE); DINOv3 licence, github.com/facebookresearch/dinov3 (p). S8 Doppelgangers++, arxiv.org/html/2412.05826v2, LICENSE and CHECKPOINTS_NOTICE in
github.com/doppelgangers25/doppelgangers-plusplus. S9 survey of streaming 3-D reconstruction, mdpi.com/1424-8220/26/23/7450 (p, first half). S10 ViewSpatial-Bench, arxiv.org/html/2505.21500v2. S11 MH-iSAM2,
publications.ri.cmu.edu/resolve/2019/07/Hsiao19icra.pdf (p). S12 max-mixtures for ambiguous objects, arxiv.org/abs/2107.09265 (a). S13 HitL-SLAM, ar5iv.labs.arxiv.org/abs/1711.08566, LICENSE in
github.com/umass-amrl/hitl-slam. S14 Walkie-Markie, usenix.org/conference/nsdi13/technical-sessions/presentation/shen (a). S15 Ninjabrain Bot, github.com/Ninjabrain1/Ninjabrain-Bot. S16 Hemachandra and Walter 2015,
ttic.edu/ripl/publications/hemachandra15a.pdf (p). S17 "Bias in the Loop", arxiv.org/html/2509.08514v1 (p). S18 Chao1, pmc.ncbi.nlm.nih.gov/articles/PMC9828287.

Also opened: VIStream arxiv.org/abs/2612.04142 (a); VGGT-SLAM 2.0 arxiv.org/abs/2601.19887 (a) and README; SotonMV arxiv.org/abs/2510.17739 (a); KnowNo arxiv.org/abs/2307.01928 (a); simulation-based calibration
arxiv.org/abs/1804.06788 (a); a Call of Duty position write-up, cgcooke.github.io (2020-12-18); READMEs or licence files of ViPE, MapAnything, Depth Anything 3, VGGT-Long, MASt3R (CC BY-NC-SA), MatchAnything, MINIMA, SALAD;
model cards or their licence tags of Qwen3-VL-4B, Qwen3.5-4B, MapAnything-apache, DA3-SMALL / BASE, MegaLoc.

**Not opened, so not used as evidence:** the UnLoc paper (2012; two addresses failed, only press summaries seen); the fandom wiki (refuses automated reading; wiki.gg used instead); the LoMa weights release page and
the RoMa v2 model card (licence of the weights themselves unconfirmed); KnowNo and VGGT-SLAM 2.0 beyond their abstracts. Image Matching Challenge 2025 write-ups and Substack posts on this problem: searched, none found.
