# R-fixed - do the fixed parts of a map come back from one trial to the next? (lane m17/fixed, 2026-12-16 23:44-00:20)

Question: can the program recognise, in a new trial, a place it saw in an earlier trial of the same map - the parts that never
move (main building, shack, outer wall) - and how many trials of a map does that take? `learning/forecast.py` "Locks on" and
`observability.md` wait for this number.

Labels: MEASURED = counted by a script on the owner's recordings; EYE = I looked at contact sheets (scratch only, never in git);
READ = a document; GUESS = inference. No frame, descriptor or weight is in git.

## 1. Method (unchanged from m15/links)
- Code: `perception/cross_trial_links.py` taken from branch `m15/links` byte for byte (its 10 tests pass here), frozen
  `LinkParams()` defaults (chosen there on 5 tuning maps; nothing re-tuned). Frames: the landmarks lane's recipe re-run on the
  NEW trials only (`fixed_places/prep.py`): inside `playback.safe_video_windows`, name column blacked out before anything,
  downed / carried / hooked / dead / escaped +-2 s and the intro out, 1 frame/s moving, 1 per 4 s still; RootSIFT on the
  masked 640x360 box (HUD, perks and the own character masked). Matching (`fixed_places/xl.py`): VLAD top 8 both ways with
  the landmarks codebook, `two_view` (each trial's own FOV), then `find_links`; controls per pair: B shuffled (5 seeds) and B
  reversed in time. The old pairs' frames and matches are the m15 lane's (scratch `m15/links/xm`).
- The m15 run used a "repeated view" filter (self-matches of each trial). I did not compute self-matches for the new trials;
  re-running the frozen test on all 45 old pairs WITHOUT that filter gives the identical result (2 same-map links, 1
  control link, 0 in 70 shuffled / 14 reversed runs - MEASURED), so the numbers below are comparable.
- New trials with video: 11 prepared on the 8 maps that have 3 or more trials (Azarov's, Nostromo and Toba new trials, 2 per map, were not run for time; `2026-11-10_155752`, a Father Campbell's trial, yields no frame
  inside a safe window and is out). Pairs = every new trial against every other trial of its map that has frames.

## 2. Links (MEASURED, frozen thresholds)
| set | pairs | pairs with >= 25-inlier matches | links | pairs with a link | B shuffled (5 per pair) | B reversed |
|---|---|---|---|---|---|---|
| m15 (old) same-map pairs | 14 | 14 | 2 | 2 | 0 / 70 (with m15 filter 1 / 70) | 0 / 14 |
| NEW same-map pairs (this lane) | 20 | 18 | 6 | 4 | 5 / 100, all on Father Campbell's `220817`/`215247` | 0 / 20 |
| m15 different-map pairs | 31 | - | 1 (Autohaven: Azarov's vs Blood Lodge) | 1 | - | - |
| NEW different-map pairs (2 finished of 4 queued) | 2 | 2 (52 and 1 matches) | 1, THREE places (Withered Isle: Freddy's vs Greenville Square, section 6) | 1 | 0 / 10 | 0 / 2 |

New same-map links per map: Underground Complex 3 (in 2 of 2 pairs), Trickster's Delusion 1 (1 of 1 computed), Father
Campbell's 2 (in 1 pair, whose shuffled controls also give links - not credible); 0 in Treatment Theatre (2 pairs, 33-35
strong matches each), Mother's Dwelling (2 pairs, 27-37), Freddy's (2), Disturbed Ward (6 pairs, 1-49), Pale Rose (3 pairs,
0-8). Strong matches: Pale Rose 0 and 0 between the old and each new trial.

## 3. What is in the picture (EYE)
Contact sheets of every link and of the strongest matches (scratch `m17/fixed/*.jpg`), 54 moments looked at:
- Underground Complex, new trial `121600` against both older ones: 3 links. (a) an arched bulkhead door, then a corridor with
  crates 5-9 s later in both trials (A 273-278 s / B 350-359 s); (b) a teal lab room with vines and barrels (A 26-29 s / B
  594-597 s); (c) a GENERATOR in front of a control-panel wall, then a crate corridor 15 s on (A 139-154 s / B 121-215 s).
  All three look like the same place, but every one rests on lab / storage interiors, which READ says come in 8 slots of two
  repeated types, and (c) on a generator slot; links (a) and (b) are in the same pair of segments and disagree by 56 deg in
  turn. Same place: plausible; fixed place: NOT shown.
- Father Campbell's Chapel, `220817` vs `215247`: 2 links, and the SAME pair gives 5 links in 5 shuffled controls, so the
  test is not specific on it. Link 0 is the exit-gate corridor in the end-game collapse (both escape through a gate: a
  repeated asset at every gate slot - which gate is unknown); link 1 a plank wall with a red locker (A repairs a generator
  beside it, B passes it at 27 s). The strongest single matches (78-86 inliers) are plank fences: repeated. Not usable.
- Trickster's Delusion, `185525` vs `222106` (both new): 1 link, an alley with posters and stairs, then a street corner with
  a parked car (A 692-696 s / B 204-206 s). Same place by eye; whether that street tile is fixed is unknown.
- Strongest matches without a link: Freddy Fazbear's (6 looked at): 5 are the MAIN BUILDING (the pizzeria entrance seen
  through the door, its brick side with a lamp, the neon sign, the facade with the checkered band, a picnic table under its
  awning) - fixed by every source; 1 birch forest (unsure). Treatment Theatre (8): 3 the waiting room (planter, chairs:
  a static room per the 2.7.0 notes), 1 a pillar with the TV cart, 4 the peeling-plaster pillar texture in different
  surroundings (repeated). Mother's Dwelling (6): 1 the main building's log wall with stairs, 1 a log corner (main building
  or shack, unsure), 4 repeated (big tree trunks x2, a pallet stack x2). Underground (4 extra): 2 same, 1 plausible, 1 one
  B frame matching two different A places (repeated room).
- Totals (EYE, 30 strongest single matches): same place 15, repeated asset / wrong 13, unsure 2. Of the 15: a fixed main
  building or static room 10 (Freddy's 5, Lery's waiting room / TV-cart pillar 4, Mother's 1), a Hawkins room 3 (type
  repeated), a street / locker tile 2. How many different places per map: Freddy's 1 building (seen from 4 sides), Lery's
  2, Mother's 1, Hawkins 3-4, Trickster's 2.

## 4. How many trials until a new trial re-sees a known place (MEASURED, leave one trial out)
Here a weaker event than a link: ONE verified picture match (two_view inliers >= THR, inlier spread >= 0.15) between the
new trial and any earlier trial of the same map; "when" = the new trial's time of its first such match (seconds after the
safe window opens). Every trial of a map plays "new" once against every subset of the others (`fixed_places/early.py`; old
pairs from m15, new pairs from this lane). Control: the same statistic on 35 pairs of DIFFERENT maps (31 from m15 + this
lane's null pairs).

| known trials of the map | combos | THR 60: by 90 s | by 3 min | ever | THR 40: by 90 s | by 3 min |
|---|---|---|---|---|---|---|
| 1 | 74 | 0.14 | 0.22 | 0.54 | 0.32 | 0.45 |
| 2 | 51 | 0.22 | 0.39 | 0.67 | 0.41 | 0.61 |
| 3 | 20 | 0.15 | 0.60 | 0.80 | 0.35 | 0.70 |
| 4 | 5 | 0.20 | 0.80 | 1.00 | 0.40 | 0.80 |
| different maps (control) | 35 pairs | 0.00 | 0.03 | 0.09 | 0.17 | 0.26 |

- THR 40 is useless: a different map "re-sees" something in 17 % of pairs within 90 s. THR 60 is clean against other maps
  (0 of 35 within 90 s, 1 within 3 min) - but not against repeated assets of the SAME map: by eye (section 3) about half of
  the strong matches are the same place and about a third are a fixed building or static room.
- Maps with 3-5 trials that carry the rows 3 and 4: Disturbed Ward, Treatment Theatre, Underground Complex, Mother's
  Dwelling, Freddy's, Pale Rose, Father Campbell's (one trial without frames), Trickster's (pairs partly computed). Rows 3 and
  4 rest on few maps (20 and 5 combos): read them as a trend, not a rate.
- The first 90 s barely reach a known place whatever the number of trials (0.14-0.22): players spawn at random and walk to the
  nearest generator; the first known place comes later. By 3 min it grows with every known trial.

## 5. Coverage or matcher?
Two looks, about 54 moments:
- MATCHER / TEST side (the place is in both, no link): Freddy's main building came back in 5 of the 6 strongest matches and
  gave no link; Lery's waiting room 3 times, no link. Why, read off the matches (MEASURED, `xl.py` rows): the frames that see
  a big building see it from 10-30 m away and from different sides, so "same view" is not "same spot" and the length test
  (6 m + 10 % of walked) fails (Freddy's: the two places are 17 m apart in A and 30 m in B); the Lery's waiting-room frame in
  the new trial turns at 438 deg/s and is dropped by the 150 deg/s filter; most other matches are one place per stretch
  (two distinct places are required). Count: of the 15 same-place moments, 6 became part of a link, 9 did not (60 %).
- COVERAGE side (the players never stood where the other did): Pale Rose, 24 sampled frames of two trials side by side: the
  older (394 s) trial never shows the ship (the main building); the new one walks its deck at 407-511 s; everything else is
  reeds, trees and generator wrecks - 0 strong matches between them. Disturbed Ward `124845` (577 s, 127 usable frames,
  much of it downed / hooked) has 1-7 strong matches with each older trial. Count: of 24 sampled Pale Rose moments, 0 show a
  place the other trial shows.
- So both happen; on the maps with a main building in the routes (Freddy's, Lery's, Mother's) it is the TEST, on swamp /
  open maps it is coverage. Next step, in that order: (1) a fixed-place re-sighting that does NOT need two places or metric
  agreement (one strong, eye-checked view of a big fixed structure is enough to say "this trial passed the main building
  here"; that is what the forecast needs), scored with the different-map nulls; (2) a learned matcher (LoMa or similar,
  needs the owner's yes for a download) only after that, because the matcher already finds the buildings.

## 6. What this means for the forecast
- Number for `learning/forecast.py` (MEASURED where stated, GUESS for the eye correction): a new trial meets a place seen in an
  earlier trial of its map within 3 min with probability about 0.22 / 0.39 / 0.60 / 0.80 after 1 / 2 / 3 / 4 known trials
  (THR 60; rows 3-4 from few maps). Corrected for "is it a fixed place" (about 1 in 3 strong matches by eye) the 50 % point
  for a FIXED place moves from about 3 known trials to about 5-6 (GUESS). Within the first 90 s: not reached with 4 trials.
- A LINK (two places, a transform the localizer could use) stays rare: 4 credible links in 20 new same-map pairs (Hawkins
  x3, Trickster's x1; Father Campbell's 2 more fail their own shuffled control), 6 in all 34 same-map pairs; and 2 false links
  in 35 different-map pairs, BOTH same realm (Autohaven; Withered Isle with THREE places: a generator beside the realm's
  shared red-locker shack corner, seen in Freddy Fazbear's and Greenville Square). So a shack is a realm asset, not a map
  asset: it can only confirm a map the title already named, never identify one; and a link's precision (about 6 / 34 true
  rate against 2 / 35 false, so roughly 3 in 4 links right) is far from what a lock may rest on.
- "Locks on" therefore cannot be forecast from links yet. The forecast may count "trials until a new trial passes a known
  fixed place" (above), labelled as an estimate from 8 maps, and must not promise a lock.

## 7. Not verified
- Whether a re-seen place is FIXED is judged by eye plus READ (Lery's rooms static, Hawkins room slots fixed but lab / storage
  type and doors random; main buildings fixed): no trial of these maps is placed on its map, so no metre error exists.
- 1 fps index, top-8 shortlist: recall is unknown; a denser index (the 15 fps video around a match) was not tried.
- The Hawkins links rest on lab / storage room interiors and a generator slot: repeated room types can fake a place (the
  m15 note already found one control-panel wall that repeats).
- Learned-matcher alternatives (LoMa and similar) need a download the owner must allow; not downloaded, not tried.

Scripts (research only, not wired, not shipped): `docs/research/2026-12-16/fixed_places/` (`prep.py`, `xl.py`, `early.py`,
`sheet.py`; they read the owner's recordings read-only and write only to the lane's scratch folder).
