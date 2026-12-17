# The truth ledger: the first real errors in metres (M17 lane `truth`, 2026-12-16 night)

Code: `src/deadbymapper/localization/truth_ledger.py` (pure), `tools/truth_ledger.py` (run on a COPY of the knowledge folder),
`tests/test_truth_ledger.py`. Nothing here feeds the live app; no constant of the solver was changed.

**The caveat that goes with every number.** The owner placed these points on the Routes page while it SHOWED the program's
route. Part of any agreement between the solver and the points can come from that suggestion. No point is `blind`
(outlook.md 4.2). The numbers below therefore measure "the solver against the owner's word", and the owner's word was
not given without seeing the program's.

## Material (READ from the owner's labels, copied 2026-12-16 23:2x)
| trial | map | player points | groups (< 1.5 s apart = one) | pieces | turn rate used |
|---|---|---|---|---|---|
| 2026-12-16_130138 | Mount Ormond Resort | 19 | 17 | 3 | 0.1364 deg/count |
| 2026-12-16_164926 | Dead Sands | 25 | 25 | 3 | 0.1338 |
| 2026-12-15_221311 | Coal Tower | 5 | 5 | 3 | 0.1351 (too few points: kept as a row, not a result) |

The three trials are on three different maps, so "do two trials give the same generator places" cannot be asked yet.

## 1. Hidden-point error (MEASURED, solver as shipped, law "time")
Each group is hidden in turn (its times also leave the joins), the route is solved from the rest, and the error at the
hidden point is measured.

| | Ormond | Dead Sands | simulator promise (whole route, READ) |
|---|---|---|---|
| leave one out: median / p90 | **5.3 / 11.6 m** (n 17) | **4.8 / 20.5 m** (n 25) | - |
| keep 1 per piece | 8.8 / 25.5 | 12.4 / 27.9 | 16 |
| keep 2 per piece | 6.6 / 23.2 | 14.5 / 37.0 | 5-6 |
| keep 3 per piece | 7.2 / 45.3 | 10.0 / 40.1 | 4 |
| keep 5 per piece | 5.7 / 9.7 | 7.3 / 19.9 | 2.4 |
| CONTROL: the hidden point vs a random time of its piece | 17.4 / 67.3 | 45.6 / 79.1 | - |
| CONTROL: the other trial's route with these points | 33.9 / 49.9 | 29.0 / 71.3 | - |
| law "turn" / "distance" (leave one out, median) | 5.2 / 5.9 | 4.8 / 4.9 | - |

(keep-k: 8 random draws, every hidden group of every draw pooled.) Reading: with one point per piece the real error is
about the simulator's; with 2-5 points per piece it stays 2-3x WORSE than the simulator promised, with a long tail
(p90 20-45 m). The worst single points: Dead Sands 595.6 s (a generator on a piece with one other point, 88 m) and
564.5 s (32 m), Ormond 384.0 s (28 m, just after a carry). Both controls are far worse than the solver, so the solver
does carry information beyond "somewhere on the route". "Turn" vs "time" vs "distance": no difference on two trials
(outlook's stop rule needs ten).

## 2. What the points say about dead reckoning (MEASURED from chords between consecutive groups of one piece)
| | Ormond | Dead Sands |
|---|---|---|
| length scale, map / route chord, chords >= 20 m | 1.00 (4 chords) | 1.08 (7) |
| turn spread within a piece (1.48 MAD) | 3.4 deg | 6.3 deg |
| largest turn slope in a piece (>= 3 chords) | 27 deg/min (a 45 s piece; noise) | 0.7 deg/min over 6.5 min |
| turn scale k from the points (turn = a + k x counted) | -1.6 % | -1.9 % |
| carries: place moved (limit) / heading jump | 21.5 m (62) / +8 deg; 7.6 m (37) / -40 deg | 6.4 m (55) / -84 deg; 15.2 m (40) / -62 deg |

* **Length**: no sign that dead reckoning is 16-24 % too long on these two trials: 0 % and +8 % (the route a little
  SHORT). GUESS why the earlier figure differs: it came from the desktop and a turn rate since corrected.
* **Heading**: within a piece the turn stays within 3-6 deg for minutes (Dead Sands piece 1: 6.5 min, 14 chords, slope
  0.7 deg/min). The solver's heading walk (4 deg^2/s, i.e. 15 deg per sqrt(min)) is 3-5x looser than that. BUT: a page
  that showed a rigidly placed route invites points along it, which makes exactly this pattern. Not proof.
* **Turn scale**: both trials say -1.6 / -1.9 %, inside the learned rate's +-1.8 %. Changing the turn rate by +-2 % or
  +-4 % moves the hidden-point error by <= 0.7 m (flat; the solver's own turn scale absorbs it).
* **Carries**: places move 6-22 m (the carry note's median 10 m, p90 22 m: consistent). The heading jumped by 40-84 deg in
  three of four carries (both pieces carry >= 2 groups; jump = solved turn after minus before). The carry note's
  "heading kept, sigma 14 deg" does NOT hold for these four: KEPT_HEADING_ON stays off.

### Corrections trial A -> trial B (leave-one-out median, MEASURED)
| applied | Ormond -> Dead Sands | Dead Sands -> Ormond |
|---|---|---|
| none | 4.85 m | 5.29 m |
| length scale of the other trial | 4.84 | 5.23 |
| turn scale of the other trial | 4.88 | 5.65 |
| heading walk 1.0 deg^2/s (all trials) | 5.19 | 5.12 |
| heading walk 0.25 + length sigma 0.05 | 5.16 | 4.21 |

No correction helps both ways by a clear margin. **Nothing is shipped, no switch added.**

## 3. The outline (MEASURED distance of the owner's wall points from the published outline)
Every gate point was snapped by the page (0.0-0.25 m by construction: says nothing). The three unsnapped "outer wall"
points (Dead Sands 21-31 s) lie 1.7-2.1 m from the outline. The owner put them by eye onto the drawn outline, so this
says the owner accepts the drawing within ~2 m, not that the outline is right.

## 4. The automatic placement against the pins (MEASURED; `route_autoplace.propose_placed`, this trial's spots excluded)
| | Ormond | Dead Sands | Coal Tower |
|---|---|---|---|
| best guess, median at the points | 23.2 m | 26.7 m | 14.6 m |
| best of 5 | 23.2 | 26.0 | 14.6 |
| share of the best guess | < 0.001 | < 0.001 | < 0.001 |
| ask_next from the best guess, after 1 / 2 / 3 answers | 21.4 / 9.2 / 6.2 m | 15.9 / 10.8 / 10.3 | 14.0 / 12.0 / 40.3 |
| ... from the owner's own whole-route placement (upper bound) | 20.0 / 8.8 / 6.0 | 7.0 / 6.4 / 5.9 | 5.4 / 5.4 / 0.5 |

Answers are the place the route solved through ALL the owner's points has at the asked moment (the owner's word as far as
it goes). The guess is 15-27 m off, and it says so (share below 0.001 on all three: the share is honest, it claims nothing). Two to
three guided answers bring Ormond to 6 m and Dead Sands to 10 m; the third question on Coal Tower (36.5 s, 75 s from any
point of the owner) made it worse: a question far from anything known is answered badly by anyone.

## 5. What the owner should do next time (so that the ledger measures the program, not its own suggestion)
1. Place the first 3-4 points of a trial BLIND (route hidden; the page has `Anchor.blind`). Only blind points may score.
2. Two points per piece at least, far apart (>= 20 m along the route), one right after each carry / hook.
3. Re-place one point in five on another day: that gives the owner's own error, the floor of every number here.
4. Pinned trials on the SAME map (two or three of one map) - only then can generator places be compared across trials.
5. "Outer wall" without snapping, where you really touched the wall: that is the only test of the published outline.

Run: `uv run python tools/truth_ledger.py --knowledge <copy of the knowledge folder> --json <out>` (about 20 s).
