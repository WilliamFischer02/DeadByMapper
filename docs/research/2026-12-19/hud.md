# The HUD portrait column, part 2: C2 and one score on fresh matches (lane m22/hud, 2026-12-19)

Continues docs/research/2026-12-18/hud.md (read it first: method, the m21 reader, why it stayed OFF). Labels as there:
MEASURED, EYE (one rater, strips in scratch), READ, GUESS. Scripts: `docs/research/2026-12-19/hud/` (copies of the
2026-12-18 scripts with the changes named in their headers; `uv run`, `PYTHONPATH=<that folder>`, `DBM_USER_DIR=<scratch
copy>`). Strips, crops and the truth tables stay in the lane's scratch folder, never in git.

## Material

- **Development** = every survivor trial recorded BEFORE 2026-12-18 (both halves of lane m21/hud; its held-out half was
  scored once and is used up as a test set, so it may now be looked at freely). The C2 rule is chosen here only.
- **Fresh test set** = the six public survivor matches of 2026-12-19 on the laptop (2560x1600, HUD 100, en), recorded by
  the installed build with the v6 reader live: `2026-12-19_022714`, `_024729`, `_030115`, `_031406`, `_032435`,
  `_033908`. Scored ONCE. Sessions of 2026-12-18 are in neither set.
- Method change (both sets, both readers): the tracker is driven over EVERY portrait read of the trial span at the
  pipeline's cadence (2026-12-18: only reads inside the safe windows), as the live pipeline and the learner do. Reads
  outside `playback.safe_video_windows` are computed on, never rendered, never labelled, never scored by eye.

## Stop rules for the 2026-12-19 set (written and committed BEFORE either reader ran on these sessions)

Scored code: v6 = `PortraitTracker(legacy=True)`; m21 = `PortraitTracker(legacy=False)` with the C2 rule as frozen in
the commit named under Results (frozen before the first m21 or v6 output of the fresh set is computed). Same replay,
same truth, same matching for both (2026-12-18 method: hook RUNS chained into episodes, +-2 s, `h5_score.py`).

**Truth (EYE), all of it before any score is printed.** Moments drawn as in 2026-12-18 (sources U, S, C, F, X, N;
seed 4); hook runs drawn from BOTH readers' glyph reads in one go; every run longer than 60 s also as a dense strip.
Drawing the strata needs reader outputs (raw classes, state changes) to be COMPUTED; no event list, count or score of
the fresh set is printed or looked at before every label is written. Truth moments are labelled from ENLARGED tiles,
twice, both passes blind; a disagreement is settled by a third look. Runs are labelled once (dense strips for long
ones). The truth tables (session, time, slot, state; run id, code sequence) are kept as JSON in the lane's scratch folder.

**m21 passes only if ALL of the following hold** (the 2026-12-18 criteria in their STRICT reading, plus deaths):

1. Teammate FALSE hook runs: m21 <= 0.5 x v6, or m21 = 0 when v6 < 4.
2. Teammate MISSED hook runs: m21 <= v6 + max(1, 5 % of the true teammate hooks).
3. Own hooks: MISSED m21 < v6 when v6 > 0, and m21 = 0 when v6 = 0; FALSE own hooks m21 <= v6.
4. Per-read precision of "hooked", teammates and own separately: m21 >= v6 in BOTH tables (the debounced state in
   effect at t, and the read's own class). Per-read recall of every true state, own and teammates separately, in BOTH
   tables: m21 >= v6 - 5 points. Judged where the true state has n >= 10 slot-labels; smaller n is reported only.
   (2026-12-18 failed on this, read strictly: teammate "carried", read's own class, 17/17 -> 16/17.)
5. The reader beats a random-timing control on teammate hook runs (both FALSE and MISSED lower), as in 2026-12-18.
6. **Teammate deaths (new).** A slot is dead when a labelled run or truth moment of it shows the skull. m21 MISSED
   teammate deaths = 0, and m21 FALSE deaths (a `survivor_sacrificed` for a slot never seen dead, a second one, or one
   more than 2 s before the first skull) <= v6. A cue for a dead slot counts at any time in the trial at or after its
   first skull (-2 s), also outside the safe windows (reader output is not a picture); a cue for a slot that is never
   seen in a safe window after it is "not judged" and reported. Reason for zero: the HUD is the MatchModel's authority
   on lost survivors (the sacrifice sound is ignored once the column was read), so one missed death keeps the
   survivor count one low for the rest of that trial with nothing to correct it; v6 missed 0 of 36 on 2026-12-18, and a
   reader that is better on hooks but loses deaths trades one wrong number on screen for another.

No threshold, template or rule is changed after the score. If a criterion fails, m21 stays OFF and this note says
which criterion failed, with the examples; the fresh set is then used up as well.

**What "pass" means.** All six hold -> the lane recommends switching on (`hud_reader.PORTRAITS_M21_LIVE = True`;
`trial_timeline.PORTRAITS_M21_FROM` = a full session timestamp later than the newest session digested under v6). The
lead decides. A pass does not cover C4 (the reader has never run live on the owner's screen): it is a statement about
the recordings. Not judged, reported: the live v6 events of each session against the v6 replay of its video (the first
look at C4 for the shipped reader), the MatchModel hook count per trial, own-status recall, per machine (the fresh set
is laptop only: nothing here says anything new about the desktop).

## C2 on development data (after the stop rules were committed, before the fresh set was replayed)

All MEASURED on the 80 development trials (every read of the trial span), EYE where a strip is named; scripts
`h7_skulls.py`, `h7b_safeonly.py`, `h7c_deathdiff.py`, `h7d_rules.py`, `h7e_compare.py`.

- **A bug of this lane's replay, found and fixed before the C2 rule was frozen.** `h2_replay.py new` built the tracker
  without `legacy=False`; since 2026-12-18 the switch is OFF, so "new" silently replayed v6. The first C2 analysis was
  done on that (it suggested a second rule, "5 skulls among the last 7 reads"). The replay now asks for each reader
  explicitly and asserts which one ran; everything below is on the real m21 reader (`m21pre` = m21 without C2).
- **Where the 2026-12-18 losses came from.** Part of them is the old replay itself: it fed the tracker only the safe-
  window reads: on development the m21 tracker (with C2) gives 14 death cues with every read that it does not give on
  the safe reads alone (`h7b_safeonly.py`) - 11 whose skull came after the player's own death or escape, 3 whose skull
  began within ~2 s of the last safe read (the "skull in the last read of the trial window" of 2026-12-18). The live
  pipeline and the learner read every frame; this lane's scores do too.
  What remains with every read: m21 has 76 teammate death cues on 240 slots; v6 and m21 differ on 9 slots
  (`h7c_deathdiff.py`). Three are real deaths m21 misses, all the same shape - the skull for 2-4 reads, then the slot
  is EMPTY: 2026-12-15_213836 slot 3 (hooked, 4 skulls, then the row is gone; EYE - the HUD drops a dead survivor's
  row; v6 caught it), 2026-12-15_194043 slot 1 (downed, 2 skulls at the trial's end; EYE on the one safe tile; v6 missed
  it too), 2026-12-16_104238 slot 1 (hooked, 2 skulls at the end, outside the safe windows: not checkable; v6 missed it
  too). One more (2026-12-16_202241 slot 1: one skull read before the end) is not checkable. The others: two v6 deaths
  on slots m21 reads as a healthy face throughout (GUESS: v6's false deaths, not checked), m21's one death v6 lost
  (2026-12-16_222106 slot 2, EYE: real, a skull over a yellow scene that v6 read as injured), and slots with a few skull
  reads that are escape doors (EYE on 2026-12-16_121600 slot 1: the door over a red scene) or single reads.
- **The rule (frozen in the commit that adds this section).** `DEAD_THEN_EMPTY = 2`: a teammate whose last >= 2 reads
  were skulls (empty reads do not break the streak, anything else does) and who has no death yet is dead at the first
  empty read, or - when the trial ends first - at the trial's end (`PortraitTracker.finish`, called by the pipeline's
  `_end_trial`; stamped at the last skull read). m21 only; v6 is untouched (`finish` returns nothing; the legacy pin
  passes unchanged). The "result screen" of the brief is used as the END of the trial, not read for teammates: the
  scoreboard's per-player rows sit next to the players' names and nothing reads them.
- **Choosing k** (adds over `m21pre`, all trials): k = 1 adds 4 (the three above + the unchecked single read), k = 2
  adds the three, k = 3 and 4 add only 2026-12-15_213836. Rejected: "m of the last w reads are skulls" - (5, 7) and
  (4, 7) each add 2026-12-16_121600 slot 1, an escape door (EYE): a false death.
