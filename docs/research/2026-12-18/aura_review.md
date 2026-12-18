# Reading another player's aura: the fair-play reviewer's verdict (2026-12-18)

Asked before any work on "a hooked teammate's aura as a compass for the player's OWN heading". The research that
followed stopped at its first step (`compass.md`, NO-GO). The verdict stays valid for any later idea of this kind.

**Short answer.** As research on the owner's own recordings: allowed, under R1-R6. In the app: ONLY with (1) the
owner's explicit, dated yes on record, (2) the aura confirmed on recordings as something every survivor is shown,
(3) conditions A1-A10. Without (1) it is a no.

**Why the owner must say yes.** Under `docs/FAIR_PLAY.md` the information is perceived (the table forbids "other
survivors' positions (no aura)": the bracket carves auras out; "hidden auras" does not apply to one that is drawn)
and the output is the player's own heading. But it would be the first input built from another player's in-game
state, the project's own line is "nothing about other players", "aura hacks" are the most common cheat category, and
a machine measures a bearing more finely than a person. That is account risk; only the owner can accept it.

**Research (scratch only, the owner's recordings).**
- R1. First prove on recordings that the aura appears with no perk, for the whole hook, at any distance.
- R2. Bearings and any hook point live in memory or scratch and are deleted when the lane ends.
- R3. Into git go only aggregate numbers and the method: no per-trial bearing tables, hook positions, crops, sheets.
- R4. Contact sheets stay in scratch and are deleted; only frames inside `playback.safe_video_windows`.
- R5. Stop rules and the held-out split written first; controls: time-shuffled bearings, a wrong-trial bearing set.
- R6. Nothing in `src/`, no learner, no event type.

**App.**
- A1. Runs only while: exactly ONE teammate slot reads hooked; no slot reads carried or downed; it is the player's
  own trial (not spectate); own status healthy or injured; not died or escaped; some seconds after the hook reading.
  The HUD's hook reading had false storms: the reader needs its own robustness check.
- A2. Kept per frame: time and the horizontal bearing of the ONE accepted candidate. Not kept: shape, size beyond the
  immediate test, crop, colour statistics, slot number, portrait, name, status history.
- A3. Zero or more than one candidate: nothing from that frame. A rejected candidate is dropped without its position.
- A4. Bearings never go on the EventBus (the recorder writes every event), nor into logs, evidence, knowledge,
  settings or calibration. A replay derives them again from the stored video.
- A5. A route-relative hook point only in memory, for the length of the hook; dropped at the unhook, `MapCleared`,
  trial end, spectate, the player's own death. Stored is only the RESULT for the player's own route (a heading
  correction, a piece link) as the program's own evidence (`source: "auto"`), never a landmark coordinate.
- A6. Never shown: no teammate or hook marker, arrow or pill; nothing in the match model, the strategy, the Routes page.
- A7. No use in killer or terror reasoning; no "hook = the killer is here".
- A8. It corrects the heading only, never confirms a position by itself; its own false-LOCKED bench row on fresh
  seeds; default OFF; never the only evidence for LOCKED.
- A9. Off at a `ColorBlindMode` other than 0 or unknown, at an unknown HUD layout, at a starved capture rate.
- A10. A row in `docs/FAIR_PLAY.md` and in `docs/DECISIONS.md` with the owner's dated yes, as for new keys.

**The line.** A bearing used in the moment and discarded is not "a position kept". The route-relative hook point IS a
teammate's place: acceptable only in memory, for the hook at most. The test: with the app's saved files, logs and
screen after the trial, could someone tell where a teammate was? The answer must be no.

**Neighbours a reader must provably reject:** a CARRIED teammate's aura (the killer's place: off while any slot reads
carried), the killer's aura from perks (Kindred shows it near the hook in exactly this window), downed or moving
teammates' auras (Bond, Empathy, Aftercare), hook auras (Saboteur), object auras (gates, generators, chests, totems),
the HUD's own hooked icon. Tests: each neighbour drawn in code stores nothing; a candidate counts only if its bearings
stay consistent with ONE fixed point while the player walks (a moving figure must fail); any red-hued candidate kills
the frame; an eye audit on development trials, held-out scored once - one accepted killer or carried aura there means
NO-GO, with no tuning afterwards.

**Objects are different.** The exit-gate switch auras (drawn for every survivor when the gates are powered) are
objects, not people: allowed in principle. Before app code: only from the HUD's gates-powered reading to +15 s, own
trial, healthy or injured; keep only (time, horizontal position, size) of ACCEPTED icons; a people-rejection test with
its own control; off at a `ColorBlindMode` other than 0; a dimmed approximate marker for this trial only; its own
false-LOCKED bench row, default OFF.
