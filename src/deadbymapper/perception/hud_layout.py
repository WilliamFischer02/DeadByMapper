"""Which HUD layout model the game uses at this aspect ratio - decided from what READS, never asked.

At 16:9 there is nothing to decide (the regions were measured there). At any other aspect ratio
``capture/regions.candidate_layouts`` offers several models (height / width / box / stretch) and the
screen classifier evaluates its language-free geometry under EACH of them while the question is open:

    loading   the loading screen's thin bar lies inside the model's ``loading_bar`` region
    perks     the four perk diamonds sit at the model's slot centres, at the model's size
    text      a menu / tally button word (or MATCH RESULT) is read in the model's own button region

Each such observation names the models that read ("hits"). A model gets a VOTE only for a believable
reading that does not hold for every candidate (if all of them read, it tells nothing), at most one
vote per kind of evidence per ``VOTE_PERIOD_NS``. A model is DECIDED once it has ``DECIDE_VOTES``
votes and at least ``DECIDE_RATIO`` times as many as any other - a counter that ends the search counts
believable results only (CLAUDE.md, the title-reader gotcha). Until then:

* the classifier labels a frame from ANY model that reads (a region of the wrong model must not make
  the HUD look absent), and the HUD readers use the model leading the votes (ties: the one that read on
  the latest frame, then the group's measured preference, then the prior order);
* the text readers OCR the union of the candidate boxes (the label is found whichever model is right).

A decision is saved per (client resolution, HUD scale) in the per-PC calibration file
(``CalibrationStore``) with how it was reached, and used directly next time. It is audited cheaply: every
``AUDIT_PERIOD_NS`` all candidates are evaluated on one frame; ``AUDIT_REVERT`` audits in a row in which
another model reads and the decided one does not re-open the question (the record says so).

Scope groups (2026-12-14, first real 16:10 frames): the game does NOT lay out everything by one rule - at
2560x1600 the trial HUD sits in a centred 16:9 box while the menu screens follow a full-screen rule. So
there is one arbiter per layout group (``capture/regions.LAYOUT_GROUPS``: "trial", "menu"), each fed only
with its own kind of evidence (the trial HUD: perk diamonds; the menus: loading bar, menu / result words)
and saved under its own key.

Models that read TOGETHER on every observation that voted (never one without the other) cannot be told
apart by anything the group reads: their tie is no reason to stay undecided. Once such a set has the votes
(``DECIDE_VOTES``, ``DECIDE_RATIO`` against every model outside it) the first of them in ``prefer`` order
(else the candidate order) is used, and the record and the status line say they were equivalent.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from ..capture.regions import CalibrationStore, HudLayout, aspect_name

log = logging.getLogger(__name__)

DECIDE_VOTES = 6
DECIDE_RATIO = 3.0
VOTE_PERIOD_NS = 500_000_000
AUDIT_PERIOD_NS = 5_000_000_000
AUDIT_REVERT = 5
EVIDENCE_WORDS = {"loading": "loading-screen bar", "perks": "perk diamonds", "text": "menu / result words"}
GROUP_WORDS = {"trial": "trial HUD", "menu": "menus"}


class LayoutArbiter:
    """Votes between candidate HUD layouts; ``layout`` is the one to read with now."""

    def __init__(
        self,
        candidates: list[HudLayout],
        *,
        store: CalibrationStore | None = None,
        client_size: tuple[int, int] | None = None,
        group: str = "trial",
        prefer: Iterable[str] = (),
    ) -> None:
        if not candidates:
            raise ValueError("at least one candidate layout")
        self.group = group
        self.prefer = tuple(prefer)  # which of several EQUIVALENT models to read with (first that is one)
        self.candidates = list(candidates)
        self.by_model = {c.model: c for c in self.candidates}
        self.store = store
        self.client_size = client_size
        self.votes: dict[str, int] = {c.model: 0 for c in self.candidates}
        self.kinds: dict[str, set[str]] = defaultdict(set)
        self._last_vote: dict[tuple[str, str], int] = {}
        self._recent: tuple[str, ...] = ()
        # models seen reading WITHOUT each other on a voting observation (they can be told apart)
        self._split: set[frozenset[str]] = set()
        self.equivalent: tuple[str, ...] = ()  # the decided model and those it could not be told from
        self.decided: str | None = None
        self.how = ""
        self.source = "assumed"  # "reference" | "measured" | "saved" | "assumed"
        self._audit_ns = -(10**18)
        self._contradictions = 0
        self.changes = 0  # bumps whenever ``layout`` or the status may have changed (cheap change test)
        if len(self.candidates) == 1:
            self.decided = self.candidates[0].model
            self.source = "reference"
            self.how = "authored aspect (16:9)"
            return
        rec = store.layout(group) if store is not None else None
        if rec is not None and rec.get("decided") and rec["model"] in self.by_model:
            self.decided = str(rec["model"])
            self.source = "saved"
            self.how = str(rec.get("how", "saved decision"))
            eq = rec.get("equivalent") or ()
            self.equivalent = tuple(m for m in self.by_model if m in eq) if self.decided in eq else ()

    # ------------------------------------------------------------------ state
    @property
    def reference(self) -> bool:
        return len(self.candidates) == 1

    @property
    def layout(self) -> HudLayout:
        if self.decided is not None:
            return self.by_model[self.decided]
        return self.by_model[self.leader()]

    def leader(self) -> str:
        best = max(self.votes.values())
        tied = [c.model for c in self.candidates if self.votes[c.model] == best]
        tied = [m for m in self.prefer if m in tied] + [m for m in tied if m not in self.prefer]
        recent = [m for m in tied if m in self._recent]
        return (recent or tied)[0]

    def evaluate_all(self, ts_ns: int) -> bool:
        """Should this frame be read under every candidate? Always while undecided; once decided only
        for the periodic audit (never at 16:9)."""
        if self.reference:
            return False
        if self.decided is None:
            return True
        return ts_ns - self._audit_ns >= AUDIT_PERIOD_NS

    def status(self) -> str:
        """One line for ServiceHealth / the dashboard: which model, decided or assumed, and how."""
        if self.reference:
            return "HUD layout: 16:9 as measured"
        lay = self.layout
        asp = aspect_name(lay.aspect, 1.0) if lay.aspect else "?"
        return f"HUD layout at {asp}: {self.status_part()}"

    def status_part(self) -> str:
        """This group's part of the status line (without the aspect prefix)."""
        what = GROUP_WORDS.get(self.group, self.group)
        lay = self.layout
        if self.decided is not None:
            src = "decided on this PC" if self.source == "saved" else "decided"
            eq = ""
            if len(self.equivalent) > 1:
                others = " = ".join(f"'{m}'" for m in self.equivalent if m != self.decided)
                eq = f", equivalent to {others} for everything read"
            return f"{what} '{self.decided}' {src}{eq} ({self.how})"
        total = sum(self.votes.values())
        if total == 0:
            n = len(self.candidates)
            return f"{what} not known yet - trying {n} models, reading with '{lay.model}'"
        return f"{what} undecided ({self._vote_text()}) - reading with '{lay.model}' for now"

    def _vote_text(self) -> str:
        return ", ".join(f"{m} {v}" for m, v in sorted(self.votes.items(), key=lambda kv: -kv[1]) if v)

    def record(self) -> dict[str, Any]:
        lay = self.layout
        return {
            "model": lay.model,
            "decided": self.decided is not None,
            "group": self.group,
            "equivalent": list(self.equivalent),
            "how": self.how,
            "votes": dict(self.votes),
            "evidence": {m: sorted(k) for m, k in self.kinds.items()},
            "aspect": aspect_name(lay.aspect, 1.0),
            "client": list(self.client_size) if self.client_size else None,
            "hud_scale": lay.hud_scale,
        }

    # ------------------------------------------------------------------ evidence
    def observe(self, ts_ns: int, kind: str, hits: tuple[str, ...] | set[str] | list[str]) -> bool:
        """One believable reading of ``kind`` held under the models in ``hits`` (and NOT under the other
        candidates evaluated on this frame). Returns True when the decision changed."""
        if self.reference:
            return False
        hit = tuple(m for m in (c.model for c in self.candidates) if m in set(hits))
        if not hit:
            return False
        self._recent = hit
        self.changes += 1
        if len(hit) == len(self.candidates):
            return False  # every model reads: says nothing about which one is right
        if self.decided is not None:
            return self._audit(hit)
        hs = set(hit)
        self._split.update(frozenset((a, b)) for a in hs for b in self.by_model if b not in hs)
        for m in hit:
            key = (m, kind)
            if ts_ns - self._last_vote.get(key, -(10**18)) < VOTE_PERIOD_NS:
                continue
            self._last_vote[key] = ts_ns
            self.votes[m] += 1
            self.kinds[m].add(kind)
        lead = self.leader()
        # models with the lead's votes that never read without it (nor it without them): equivalent
        same = [
            m
            for m in self.by_model
            if m == lead or (self.votes[m] == self.votes[lead] and frozenset((m, lead)) not in self._split)
        ]
        others = max((v for m, v in self.votes.items() if m not in same), default=0)
        if self.votes[lead] >= DECIDE_VOTES and self.votes[lead] >= DECIDE_RATIO * others:
            pick = next((m for m in self.prefer if m in same), same[0])
            self.decided = pick
            self.equivalent = tuple(same) if len(same) > 1 else ()
            self.source = "measured"
            words = " + ".join(EVIDENCE_WORDS.get(k, k) for k in sorted(self.kinds[pick]))
            self.how = f"{words} read under it: {self.votes[pick]} votes" + (
                f" against {others}" if others else " and none for the others"
            )
            if self.equivalent:
                self.how += "; nothing read tells " + " / ".join(self.equivalent) + f" apart - reading with '{pick}'"
            log.info("HUD layout (%s) decided: %s (%s)", self.group, pick, self.how)
            self._save()
            return True
        return False

    def audited(self, ts_ns: int) -> None:
        """The classifier evaluated every candidate on this frame (call once per audit frame)."""
        self._audit_ns = ts_ns

    def _audit(self, hit: tuple[str, ...]) -> bool:
        assert self.decided is not None
        if self.decided in hit or any(m in hit for m in self.equivalent):
            self._contradictions = 0
            return False
        self._contradictions += 1
        if self._contradictions < AUDIT_REVERT:
            return False
        old = self.decided
        log.warning("HUD layout %r contradicted %d times by %s - deciding again", old, self._contradictions, hit)
        self.decided = None
        self.equivalent = ()
        self._split = set()
        self.source = "assumed"
        self.how = f"'{old}' re-opened: {self._contradictions} audits read under {', '.join(hit)} and not under it"
        self.votes = {c.model: 0 for c in self.candidates}
        self.kinds = defaultdict(set)
        self._last_vote = {}
        self._contradictions = 0
        self._save()
        return True

    def _save(self) -> None:
        if self.store is not None:
            self.store.save_layout(self.record(), self.group)
