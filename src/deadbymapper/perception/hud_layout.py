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
  the latest frame, then the prior order);
* the text readers OCR the union of the candidate boxes (the label is found whichever model is right).

A decision is saved per (client resolution, HUD scale) in the per-PC calibration file
(``CalibrationStore``) with how it was reached, and used directly next time. It is audited cheaply: every
``AUDIT_PERIOD_NS`` all candidates are evaluated on one frame; ``AUDIT_REVERT`` audits in a row in which
another model reads and the decided one does not re-open the question (the record says so).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from ..capture.regions import CalibrationStore, HudLayout, aspect_name

log = logging.getLogger(__name__)

DECIDE_VOTES = 6
DECIDE_RATIO = 3.0
VOTE_PERIOD_NS = 500_000_000
AUDIT_PERIOD_NS = 5_000_000_000
AUDIT_REVERT = 5
EVIDENCE_WORDS = {"loading": "loading-screen bar", "perks": "perk diamonds", "text": "menu / result words"}


class LayoutArbiter:
    """Votes between candidate HUD layouts; ``layout`` is the one to read with now."""

    def __init__(
        self,
        candidates: list[HudLayout],
        *,
        store: CalibrationStore | None = None,
        client_size: tuple[int, int] | None = None,
    ) -> None:
        if not candidates:
            raise ValueError("at least one candidate layout")
        self.candidates = list(candidates)
        self.by_model = {c.model: c for c in self.candidates}
        self.store = store
        self.client_size = client_size
        self.votes: dict[str, int] = {c.model: 0 for c in self.candidates}
        self.kinds: dict[str, set[str]] = defaultdict(set)
        self._last_vote: dict[tuple[str, str], int] = {}
        self._recent: tuple[str, ...] = ()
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
        rec = store.layout() if store is not None else None
        if rec is not None and rec.get("decided") and rec["model"] in self.by_model:
            self.decided = str(rec["model"])
            self.source = "saved"
            self.how = str(rec.get("how", "saved decision"))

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
        if self.decided is not None:
            src = "decided on this PC" if self.source == "saved" else "decided"
            return f"HUD layout at {asp}: '{self.decided}' {src} ({self.how})"
        total = sum(self.votes.values())
        if total == 0:
            n = len(self.candidates)
            return f"HUD layout at {asp}: not known yet - trying {n} models, reading with '{lay.model}'"
        return f"HUD layout at {asp}: undecided ({self._vote_text()}) - reading with '{lay.model}' for now"

    def _vote_text(self) -> str:
        return ", ".join(f"{m} {v}" for m, v in sorted(self.votes.items(), key=lambda kv: -kv[1]) if v)

    def record(self) -> dict[str, Any]:
        lay = self.layout
        return {
            "model": lay.model,
            "decided": self.decided is not None,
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
        for m in hit:
            key = (m, kind)
            if ts_ns - self._last_vote.get(key, -(10**18)) < VOTE_PERIOD_NS:
                continue
            self._last_vote[key] = ts_ns
            self.votes[m] += 1
            self.kinds[m].add(kind)
        lead = self.leader()
        others = max((v for m, v in self.votes.items() if m != lead), default=0)
        if self.votes[lead] >= DECIDE_VOTES and self.votes[lead] >= DECIDE_RATIO * others:
            self.decided = lead
            self.source = "measured"
            words = " + ".join(EVIDENCE_WORDS.get(k, k) for k in sorted(self.kinds[lead]))
            self.how = f"{words} read under it: {self.votes[lead]} votes" + (
                f" against {others}" if others else " and none for the others"
            )
            log.info("HUD layout decided: %s (%s)", lead, self.how)
            self._save()
            return True
        return False

    def audited(self, ts_ns: int) -> None:
        """The classifier evaluated every candidate on this frame (call once per audit frame)."""
        self._audit_ns = ts_ns

    def _audit(self, hit: tuple[str, ...]) -> bool:
        assert self.decided is not None
        if self.decided in hit:
            self._contradictions = 0
            return False
        self._contradictions += 1
        if self._contradictions < AUDIT_REVERT:
            return False
        old = self.decided
        log.warning("HUD layout %r contradicted %d times by %s - deciding again", old, self._contradictions, hit)
        self.decided = None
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
            self.store.save_layout(self.record())
