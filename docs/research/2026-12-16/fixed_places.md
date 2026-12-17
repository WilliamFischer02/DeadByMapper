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
- New trials with video (recorded 2026-12-16): 14 prepared (`2026-11-10_155752`, a Father Campbell's trial, yields no frame
  inside a safe window and is out). Pairs = every new trial against every other trial of its map that has frames.

## 2. Links (MEASURED, frozen thresholds)
TABLE_LINKS

## 3. What is in the picture (EYE)
LOOKED

## 4. How many trials until a new trial re-sees a known place (MEASURED, leave one trial out)
EARLY

## 5. Coverage or matcher?
WHY

## 6. What this means for the forecast
FORECAST

## 7. Not verified
- Whether a re-seen place is FIXED is judged by eye plus READ (Lery's rooms static, Hawkins room slots fixed but lab / storage
  type and doors random; main buildings fixed): no trial of these maps is placed on its map, so no metre error exists.
- 1 fps index, top-8 shortlist: recall is unknown; a denser index (the 15 fps video around a match) was not tried.
- The Hawkins links rest on lab / storage room interiors and a generator slot: repeated room types can fake a place (the
  m15 note already found one control-panel wall that repeats).
- Learned-matcher alternatives (LoMa and similar) need a download the owner must allow; not downloaded, not tried.

Scripts (research only, not wired, not shipped): `docs/research/2026-12-16/fixed_places/` (`prep.py`, `xl.py`, `early.py`,
`sheet.py`; they read the owner's recordings read-only and write only to the lane's scratch folder).
