# m20/sights - the player's word on kept pictures ("Help it learn this map", lane m20/sights, 2026-12-17)

Question (lead's brief, after `landmarks.md` found no automatic way to recognise a map's own building): give the player a
cheap way to say what a few kept pictures show - main building / shack / neither / can't tell - so that a labelled set
exists. Built: storage + choice of pictures (`learning/sights.py`), the Routes page card, one line on the Learning page.
Nothing learns from the answers yet.

Labels: MEASURED = counted by a script; EYE = I looked at contact sheets (scratch only, never in git); READ = code or a
document; GUESS = inference. No picture is in git; tests and QA renders DRAW their pictures.

STATUS: built, tested offscreen, not seen on the owner's screen.

## What it does (READ: the code of this lane)
- Storage `knowledge/labels/<session>.sights.json`, app only, replaced whole, read strictly before each write. One
  entry per picture: `picture`, `t_ns`, `what`, `picked`, `map_id`, `answered_unix`. `picked` (near_box / spread /
  random) was asked for by the lead; `map_id` is an ADDITION so that `totals` can count maps without opening evidence.
- Choice (`sights.pick`, no model, deterministic per trial): up to 3 `near_box` (route placed by the PLAYER, within
  30 m of a drawn main building / shack box and the heading within the half field of view of it, 8 s apart), then
  `spread` (a share per route piece, slowest camera first, farthest from what is already chosen), then at least 2
  `random`. Never an answered picture; answered ones stay in the list so the pager does not shift.
- `digest.thin_pictures` (lead's file, 6 lines): a trial with a building answer is thinned last.

## On the owner's knowledge (MEASURED, a copy in scratch, read only)
- 81 trials with kept pictures; every one offers 8 pictures. Picks: 414 spread, 162 random, 72 near_box.
- 32 trials have a player-placed route, 54 are on a map with a drawn main building / shack box, 24 have both - and
  each of those 24 gets 3 near_box picks.
- `sights.pick` takes 0.15 s per trial (it runs off the Qt thread, `ui/views/sights.py` `SightsJob`).

## What the near_box pictures show (EYE, 12 placed trials, 36 near_box pictures, contact sheets in scratch only)
- Most show NEAR things: a generator being repaired, a wall, grass, a pallet - the own character in the middle. Perhaps
  a third show a large wall or an interior that could belong to the main building (saloon tables, a lodge porch, a
  wooden floor inside a building); I cannot tell main building from other structures myself on most of them.
- So `near_box` is a weak hint, as expected: placements are tens of metres off and the boxes are "reference, may
  differ". The answer is the player's - which is the point of asking.
- "Slow camera first" (from the brief) favours generator repairs: close-ups of a generator. GUESS: a pick that avoids
  REPAIR spans would show more of the surroundings; not built (the brief said slow camera).
- Pictures can show the killer (the player's own picture, as stored); nothing in this feature reads or keeps that.

## Follow-up (lead, same day): no close-ups, moving first (MEASURED / EYE)
Rule: no picture inside an action span (+- 1 s, `trial_timeline`) or while downed / carried / hooked / in a locker /
dead / escaped; fewer than 8 allowed -> fewer asked. Spread prefers pictures taken while a movement key is held, then
far apart in time and place (1 s = 1 m), a sharp picture only as the tie-break. `random` is random among the allowed.
- MEASURED (81 trials): 26 % of all kept pictures fall in a blocked time (6 842 of 26 121). Before the rule, 176 of the
  648 offered pictures (27 %) did; after, 0. Every trial still offers 8 (81 of 81, before and after). The offers overlap
  89 of 648.
- EYE, the same 12 placed trials, all 96 offered pictures each time, "shows surroundings a person could judge" (not a
  close-up of a machine / wall / person, not dark, not crouched in grass): before 57 of 96, after 61 of 96. Generator
  close-ups: about 11 before, none after. My call per picture is subjective; the gain is modest.
- What is left that cannot be judged (EYE): crouching in tall grass (a movement key is held, so it counts as moving),
  walls at arm's length, chases with the killer close, dark corners. GUESS: preferring "not crouched" (`K_CROUCH`, as
  cheap as the movement keys) would remove the commonest; not built.

## Not verified
- The owner's screen, real DPI, real kept pictures in the card (renders use drawn pictures).
- Whether the owner finds the questions answerable. If "Can't tell" dominates, the choice needs changing, not the UI.
