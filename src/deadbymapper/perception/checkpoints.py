"""Checkpoints: the player stood at a generator (an exit-gate switch, a hook) - found without any key.

Lane m14/checkpoints (2026-12-15). The owner forgets F9 at some generators. A checkpoint is one VISIT of the
player to a fixed object, with the time of the first evidence, its kind and a confidence. Evidence - all of
it on the player's own screen, read through ``TextSpotter`` (whitelisted phrases only):

* the ACTION LABEL above the progress bar (``progress_label``, the pipeline's 3 Hz read): REPAIR while the
  player works on a generator, OPEN ESCAPE at a gate switch, UNHOOK at a hook. One read opens a visit: the
  label shows only while the action happens. A one-second touch in a chase reads once - the interaction
  debounce (two agreeing reads) lost it (2026-12-14_204348 215.2).
* the OFFER in the context-prompt row (``interaction_prompt``): "[mouse] REPAIR" whenever the player is
  within arm's reach of a generator they are not working on (before the first touch, after letting go, or
  merely passing by), "[mouse] OPEN ESCAPE" at a powered gate switch. An offer proves the place without any
  repair. :class:`OfferReader` reads it at <= ``OFFER_HZ`` behind a cheap light-text gate.
* the language-free progress BAR keeps an open visit alive while the label is unreadable: the small grey
  REPAIR over light ground or snow is not read by OCR at all (2026-12-14_204348 165-169 s,
  2026-12-15_203427 419-423 s and 481-490 s, MEASURED: no read with plain / binarised / 2x / 3x crops). The
  bar never opens a visit: other actions draw it too (a killer power's CHAIN, healing).

One checkpoint per visit, emitted when the visit OPENS (the first read). A visit ends when no evidence came for
``VISIT_GAP_S``, when the player's own state takes them away (downed, carried, hooked, dead), or - for a
generator - when the HUD counter drops at the moment the player's REPAIR stops (that generator is done; the
next REPAIR is another one). A later visit is a NEW checkpoint: whether it is the same object again is the
route's question (the match model merges finds by distance), and ``revisit_of`` stays -1 here. The match
model takes a checkpoint and the action label that follows it for one visit. The localizer does not use
checkpoints (it needs its own false-LOCKED bench row first).
"""

from __future__ import annotations

import enum
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

S = 1_000_000_000


class CheckpointKind(enum.StrEnum):
    GENERATOR = "generator"
    EXIT_GATE = "exit_gate"
    HOOK = "hook"


# whitelisted phrase -> kind. Label: the action HAPPENS (prompts.en.json "entries", where=progress). Offer: the
# player is within reach (where=prompt, kind generator / exit_gate) - only phrases verified on captured frames.
LABEL_KINDS = {
    "REPAIR": CheckpointKind.GENERATOR,
    "OPEN ESCAPE": CheckpointKind.EXIT_GATE,
    "UNHOOK": CheckpointKind.HOOK,
}
OFFER_KINDS = {"REPAIR": CheckpointKind.GENERATOR, "OPEN ESCAPE": CheckpointKind.EXIT_GATE}

VISIT_GAP_S = 6.0  # no evidence for this long: the visit is over (a skill check / let-go pause is shorter)
# With the player's movement keys known (``moving``): a visit ends only when they WALKED away - movement keys
# held for MOVE_AWAY_S since the last evidence (and at least MOVE_GAP_S without evidence) - or after VISIT_LONG_S
# without evidence. Walking round a generator to another side takes ~2 s (2026-12-14_204348 187-190 s).
MOVE_AWAY_S = 3.0
MOVE_GAP_S = 2.5
VISIT_LONG_S = 20.0
DONE_WINDOW_S = 3.0  # a counter drop this close to the player's last REPAIR read ... (the counter VALUE the tracker
# sees lags the repair stopping by up to 1.7 s: 2026-11-11_172957 256.3 -> 258.0 s; 1.5 s merged two generators there)
DONE_PAUSE_S = 2.0  # ... and the next REPAIR after at least this pause: that generator was done, this is another
CONF_LABEL = 0.9
CONF_OFFER = 0.75
CONF_BOTH = 0.95
# own states in which the player is not at an object by choice: a running visit ends at once
AWAY_STATES = frozenset({"downed", "carried", "hooked", "dead", "escaped"})


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """One visit of the player to a fixed object. Emitted ONCE, when the visit opens."""

    kind: CheckpointKind
    ts_ns: int  # first evidence of the visit (the player was there then)
    visit: int  # 0, 1, ... per trial, all kinds together
    confidence: float
    source: str  # "label" | "offer"
    revisit_of: int = -1  # the visit this one returns to, when the evidence says so (else -1)


@dataclass
class _Visit:
    kind: CheckpointKind
    start_ns: int
    last_ns: int
    index: int
    sources: set[str] = field(default_factory=set)
    last_label_ns: int | None = None
    emitted: bool = False
    moved_ns: int = 0  # movement keys held since the last evidence
    after_drop_ns: int | None = None  # first evidence after the pause that follows a counter drop


@dataclass(frozen=True, slots=True)
class VisitSpan:
    """A closed visit (offline summary: start, end, how it was seen, why it ended)."""

    kind: CheckpointKind
    start_ns: int
    end_ns: int
    visit: int
    sources: tuple[str, ...]
    why: str = ""  # "gap" | "away" | "done" | "trial_end"


class CheckpointTracker:
    """Label / offer / bar / counter reads in time order -> one :class:`Checkpoint` per visit, at once."""

    def __init__(
        self,
        *,
        gap_s: float = VISIT_GAP_S,
        move_away_s: float = MOVE_AWAY_S,
        move_gap_s: float = MOVE_GAP_S,
        long_s: float = VISIT_LONG_S,
    ) -> None:
        self.gap_ns = int(gap_s * S)
        self.move_away_ns = int(move_away_s * S)
        self.move_gap_ns = int(move_gap_s * S)
        self.long_ns = int(long_s * S)
        self.reset()

    def reset(self) -> None:
        self._open: dict[CheckpointKind, _Visit] = {}
        self._count = 0
        self._gens: int | None = None
        self._drop_ns: int | None = None  # the counter dropped then, while a generator visit was open
        self._bar_foreign = False  # the last action label read was not a checkpoint's (HEAL ...): not our bar
        self._moves_known = False  # movement-key state has been handed in this trial
        self._moving = False
        self._last_ts: int | None = None
        self.closed: list[VisitSpan] = []

    @property
    def open_kinds(self) -> frozenset[CheckpointKind]:
        return frozenset(self._open)

    def _close(self, v: _Visit, why: str) -> None:
        self._open.pop(v.kind, None)
        if v.kind == CheckpointKind.GENERATOR:
            self._drop_ns = None
        self.closed.append(VisitSpan(v.kind, v.start_ns, v.last_ns, v.index, tuple(sorted(v.sources)), why))
        if len(self.closed) > 64:  # bounded: the offline caller drains it, the live one does not need it
            del self.closed[:-64]

    def _over(self, v: _Visit, ts_ns: int) -> bool:
        """Is the visit over at ``ts_ns`` (no evidence since ``v.last_ns``)?"""
        gap = ts_ns - v.last_ns
        if not self._moves_known:
            return gap > self.gap_ns
        return gap > self.long_ns or (gap > self.move_gap_ns and v.moved_ns >= self.move_away_ns)

    def _expire(self, ts_ns: int) -> None:
        for v in list(self._open.values()):
            if self._over(v, ts_ns):
                self._close(v, "gap")

    def _evidence(self, kind: CheckpointKind, ts_ns: int, source: str) -> None:
        v = self._open.get(kind)
        start_ns = ts_ns
        if v is not None and kind == CheckpointKind.GENERATOR and self._drop_ns is not None:
            if v.last_label_ns is None or abs(self._drop_ns - v.last_label_ns) > DONE_WINDOW_S * S:
                self._drop_ns = None  # the drop is not this repair stopping
            elif ts_ns - v.last_label_ns >= DONE_PAUSE_S * S:
                if v.after_drop_ns is None:
                    v.after_drop_ns = ts_ns  # first evidence after the pause: where the next generator starts
                if source == "label":
                    # the counter dropped as the player's REPAIR stopped, and REPAIR is read again after a pause:
                    # the generator they were at is done (a done generator offers nothing) - this is another one.
                    # Offers / the bar right after the drop decide nothing (seen fading out: 2026-11-11_172957
                    # 256-257 s, the next generator's REPAIR at 260 s was merged into the done one).
                    start_ns = v.after_drop_ns
                    self._close(v, "done")
                    v = None
                    self._drop_ns = None
            elif source == "label":
                self._drop_ns = None  # repairing on through the drop: a teammate's generator was done
        if v is not None and not self._over(v, ts_ns):
            v.last_ns = max(v.last_ns, ts_ns)
            v.moved_ns = 0
            v.sources.add(source)
            if source == "label":
                v.last_label_ns = ts_ns
            return
        if v is not None:
            self._close(v, "gap")
        self._open[kind] = _Visit(kind, start_ns, ts_ns, self._count, {source}, ts_ns if source == "label" else None)
        self._count += 1

    def _emit(self) -> list[Checkpoint]:
        out: list[Checkpoint] = []
        for v in self._open.values():
            if v.emitted:
                continue
            v.emitted = True
            src = "label" if "label" in v.sources else "offer"
            both = {"label", "offer"} <= v.sources
            conf = CONF_BOTH if both else (CONF_LABEL if src == "label" else CONF_OFFER)
            out.append(Checkpoint(v.kind, v.start_ns, v.index, conf, src))
        return out

    def update(
        self,
        ts_ns: int,
        *,
        label: Iterable[str] = (),
        offer: Iterable[str] = (),
        bar: bool = False,
        own: str = "",
        gens: int | None = None,
        moving: bool | None = None,
    ) -> list[Checkpoint]:
        """One moment's reads (any may be empty: not read now). ``bar``: the progress bar is visible and no
        label was read; ``own``: the player's own status; ``gens``: the HUD generator counter; ``moving``: a
        movement key is held now (None: not known - the plain ``gap_s`` rule applies)."""
        if self._last_ts is not None and self._moving and ts_ns > self._last_ts:
            for v in self._open.values():
                v.moved_ns += ts_ns - self._last_ts
        self._last_ts = ts_ns if self._last_ts is None else max(self._last_ts, ts_ns)
        if moving is not None:
            self._moves_known = True
            self._moving = moving
        if own in AWAY_STATES:
            for v in list(self._open.values()):
                self._close(v, "away")
            return []
        if gens is not None:
            if self._gens is not None and gens < self._gens and CheckpointKind.GENERATOR in self._open:
                self._drop_ns = ts_ns
                self._open[CheckpointKind.GENERATOR].after_drop_ns = None
            self._gens = gens
        self._expire(ts_ns)
        label = tuple(label)
        if label:
            # whose bar is it: after HEAL / MEND / ... the bar belongs to that action until REPAIR (or another
            # checkpoint label) is read again. A heal next to a generator kept a visit alive across 3.7 s of
            # walking (2026-11-11_004523 895-906 s): OCR missed HEAL on most reads, the bar did not.
            self._bar_foreign = not any(p in LABEL_KINDS for p in label)
        for p in label:
            k = LABEL_KINDS.get(p)
            if k is not None:
                self._evidence(k, ts_ns, "label")
        for p in offer:
            k = OFFER_KINDS.get(p)
            if k is not None:
                self._evidence(k, ts_ns, "offer")
        if bar and not self._bar_foreign:
            for v in self._open.values():  # keeps an open visit alive; never opens one
                if not self._over(v, ts_ns):
                    v.last_ns = ts_ns
                    v.moved_ns = 0
        return self._emit()

    def flush(self, ts_ns: int) -> None:
        """The trial is over: close what is open (nothing new is emitted)."""
        for v in list(self._open.values()):
            self._close(v, "trial_end")


# --------------------------------------------------------------------------- reading the offer row
OFFER_HZ = 3.0  # chosen on the laptop sessions (m14): 3 Hz found a 1.3 s offer that 2 Hz missed (2026-12-15_203427
# 419.3 s; mean delay after the first touch 0.23 -> 0.11 s over 80 visits); the ink gate keeps the cost ~1.4 ms a read


def load_offer_vocab(lang: str = "en", path=None) -> tuple[str, ...]:
    """Offer phrases of ``prompts.<lang>.json`` that name a checkpoint kind - verified entries only."""
    import json

    from ..config.paths import data_dir
    from .screen_text import normalise

    raw = json.loads((path or data_dir() / "game" / f"prompts.{lang}.json").read_text(encoding="utf-8"))
    return tuple(
        normalise(e["keyword"])
        for e in raw.get("entries", [])
        if e.get("verified") and e.get("where") == "prompt" and normalise(e["keyword"]) in OFFER_KINDS
    )


@dataclass
class OfferCost:
    reads: int = 0
    ocr: int = 0
    skipped_dark: int = 0
    skipped_same: int = 0
    ms: float = 0.0


class OfferReader:
    """The context-prompt row at <= ``hz``: whitelisted checkpoint offers ("REPAIR", "OPEN ESCAPE").

    A cheap gate first (``player_acts.feed_gate``: light grey strokes with an edge; about a millisecond):
    no light text -> nothing is offered; the same crop as last time -> the last phrases stand. OCR goes
    through ``TextSpotter`` (whitelisted phrases only, every possible place of a name blacked out)."""

    def __init__(self, spotter, region, *, lang: str = "en", hz: float = OFFER_HZ, gate: bool = True) -> None:
        self.spotter = spotter
        self.region = region
        self.vocab = load_offer_vocab(lang)
        self.period_ns = int(S / hz)
        self.gate = gate
        self.cost = OfferCost()
        self.reset()

    def reset(self) -> None:
        self._last_ns = -(10**18)
        self._last_sig = None
        self._last: tuple[str, ...] = ()

    def set_region(self, region) -> None:
        self.region = region
        self._last_sig = None

    def due(self, ts_ns: int) -> bool:
        return bool(self.vocab) and ts_ns - self._last_ns >= self.period_ns

    def read(self, image_bgr, ts_ns: int) -> tuple[str, ...] | None:
        """The offers on screen now, or None when not due (rate) - the caller passes None on as "not read"."""
        if not self.due(ts_ns):
            return None
        from .player_acts import GATE_SAME, feed_gate

        t0 = time.perf_counter()
        self._last_ns = ts_ns
        self.cost.reads += 1
        try:
            crop = self.spotter.masked_crop(image_bgr, self.region)
            if self.gate:
                has_text, sig = feed_gate(crop)
                if not has_text:
                    self.cost.skipped_dark += 1
                    self._last_sig, self._last = None, ()
                    return ()
                if (
                    self._last_sig is not None
                    and getattr(sig, "shape", None) == self._last_sig.shape
                    and float(abs(sig.astype("int16") - self._last_sig.astype("int16")).mean()) < GATE_SAME
                ):
                    self.cost.skipped_same += 1
                    return self._last
                self._last_sig = sig
            self.cost.ocr += 1
            self._last = self.spotter.phrases_in_crop(crop, self.region, self.vocab, binarize_fallback=True)
            return self._last
        finally:
            self.cost.ms += (time.perf_counter() - t0) * 1000.0
