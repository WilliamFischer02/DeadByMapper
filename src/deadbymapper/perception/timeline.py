"""Offline: run the live perception pipeline over a recorded session and turn its output into
timeline items (schema: learning/labels.py; plus the ``terror`` kind added by the vision lane).

    {"kind": "state", "t_ns", "state": "menu"|"lobby"|"loading"|"intro"|"in_match"|"post_match", "conf"}
    {"kind": "trial", "index", "start_ns", "end_ns", "role", "map_id", "map_text", "map_score", "outcome"}
        (+ m14: "map_why" when no map: "title not seen" | "title unreadable" | "unlisted", and "map_unlisted":
        the id of an unlisted map - a hash, never the text read; map_title.unlisted_id_of)
    {"kind": "gen_counter", "t_ns", "remaining", "conf"}
    {"kind": "interaction", "t0_ns", "t1_ns", "what", "conf"}           (+ "detail": "being_healed")
    {"kind": "status", "t_ns", "status", "conf"}                         (+ "hook": n for hooked)
    {"kind": "cue", "t_ns", "cue", "conf"}                               (+ "detail": "slot 2")
    {"kind": "terror", "t_ns", "present", "bpm", "level", "conf"}        NEW, on change + every 5 s
    {"kind": "checkpoint", "t_ns", "what", "visit", "conf", "source"}    NEW (m14): the player stood at a
        generator / exit-gate switch / hook - one item per visit, at its first evidence (checkpoints.py)
    {"kind": "trial_fragment", "start_ns", "end_ns", "map_id", "why"}    a "trial" shorter than
        MIN_TRIAL_S (a session that rotated mid-trial, a lost connection): NOT a trial item, so no
        learner treats it as play (a 7.5 s fragment once corrupted the learned turn rate)

Trial boundaries follow the live state machine: the game's Esc menu during a trial is an overlay and
ends nothing unless it stays MENU_ENDS_TRIAL_NS (pipeline.py); a trial's end is its last trial frame,
never a menu frame.

Nothing here contains raw OCR text: ``map_text`` is the matched map's own name as the registry spells it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ..core.events import (
    Event,
    GenCounterObserved,
    InteractionObserved,
    PlayerStatus,
    PlayerStatusObserved,
    TerrorRadiusObserved,
    TrialCueObserved,
)
from .pipeline import FrameResult, PerceptionPipeline

STATE_OF_LABEL = {
    "menu": "menu",
    "lobby": "lobby",
    "loading": "loading",
    "intro": "intro",
    "in_match": "in_match",
    "tally": "post_match",
}
STATE_HOLD = 2  # readings a label must hold before it becomes a timeline state
TERROR_REFRESH_NS = 5_000_000_000
MERGE_GAP_NS = 2_500_000_000  # interactions of the same kind closer than this are one action
MIN_TRIAL_S = 45.0  # a shorter "trial" is a fragment: reported, but never as a trial (no learner input)


@dataclass
class TimelineRun:
    items: list[dict[str, Any]] = field(default_factory=list)
    frames: int = 0
    seconds: float = 0.0
    stage_ms: dict[str, tuple[int, float]] = field(default_factory=dict)
    ocr_calls: int = 0
    ocr_mean_ms: float = 0.0
    ocr_max_ms: float = 0.0
    title_reads: list[dict[str, Any]] = field(default_factory=list)
    readings: list[tuple[int, str, float]] = field(default_factory=list)  # (t_ns, label, conf) every frame


class TimelineBuilder:
    """Feed FrameResults in time order; ``finish`` returns the items."""

    def __init__(self, *, min_trial_s: float = MIN_TRIAL_S) -> None:
        self.min_trial_s = min_trial_s
        self.items: list[dict[str, Any]] = []
        self._label: str | None = None
        self._cand: tuple[str, int, int, float] | None = None  # label, first ts, count, conf
        self._open: dict[str, tuple[int, float, str]] = {}  # interaction kind -> (t0, conf, detail)
        self._trial: dict[str, Any] | None = None
        self._trials = 0
        self._hooks = 0
        self._terror_present: bool | None = None
        self._terror_last_ns = -(10**18)
        self._last_ts = 0
        self._pipeline: PerceptionPipeline | None = None  # for the title reader's verdict when a trial closes

    def _state(self, r: FrameResult) -> None:
        lab = r.reading.label
        if lab == "unknown":
            return
        if self._cand and self._cand[0] == lab:
            self._cand = (lab, self._cand[1], self._cand[2] + 1, max(self._cand[3], r.reading.confidence))
        else:
            self._cand = (lab, r.reading.ts_ns, 1, r.reading.confidence)
        if self._cand[2] >= STATE_HOLD and lab != self._label:
            self._label = lab
            self.items.append(
                {"kind": "state", "t_ns": self._cand[1], "state": STATE_OF_LABEL[lab], "conf": round(self._cand[3], 3)}
            )

    def _event(self, e: Event) -> None:
        if isinstance(e, GenCounterObserved):
            last = next((i for i in reversed(self.items) if i["kind"] == "gen_counter"), None)
            if (
                last is None
                or last["remaining"] != e.remaining
                or (self._trial and last["t_ns"] < self._trial["start_ns"])
            ):
                self.items.append({"kind": "gen_counter", "t_ns": e.ts_ns, "remaining": e.remaining, "conf": 0.9})
        elif isinstance(e, InteractionObserved):
            k = e.kind.value
            if e.active:
                self._open[k] = (e.ts_ns, e.confidence, e.detail)
            elif k in self._open:
                t0, conf, detail = self._open.pop(k)
                prev = next((i for i in reversed(self.items) if i["kind"] == "interaction"), None)
                if prev is not None and prev["what"] == k and t0 - prev["t1_ns"] <= MERGE_GAP_NS:
                    prev["t1_ns"] = e.ts_ns  # one action, the label just flickered (OCR miss / skill check)
                    return
                item = {"kind": "interaction", "t0_ns": t0, "t1_ns": e.ts_ns, "what": k, "conf": round(conf * 0.85, 3)}
                if detail:
                    item["detail"] = detail
                self.items.append(item)
        elif isinstance(e, PlayerStatusObserved):
            item = {"kind": "status", "t_ns": e.ts_ns, "status": e.status.value, "conf": round(e.confidence, 3)}
            if e.status == PlayerStatus.HOOKED:
                self._hooks += 1
                item["hook"] = self._hooks
            self.items.append(item)
            if self._trial is not None and e.status in (PlayerStatus.DEAD, PlayerStatus.ESCAPED):
                self._trial["outcome"] = e.status.value
        elif isinstance(e, TrialCueObserved):
            item = {"kind": "cue", "t_ns": e.ts_ns, "cue": e.cue.value, "conf": round(e.confidence, 3)}
            if e.detail:
                item["detail"] = e.detail
            self.items.append(item)
        elif isinstance(e, TerrorRadiusObserved):
            present = e.tier > 0
            if present != self._terror_present or (present and e.ts_ns - self._terror_last_ns >= TERROR_REFRESH_NS):
                self._terror_present = present
                self._terror_last_ns = e.ts_ns
                self.items.append(
                    {
                        "kind": "terror",
                        "t_ns": e.ts_ns,
                        "present": present,
                        "bpm": e.bpm,
                        "level": None,
                        "conf": round(e.confidence, 3),
                    }
                )

    def feed(self, r: FrameResult, pipeline: PerceptionPipeline) -> None:
        ts = r.reading.ts_ns
        self._last_ts = ts
        self._state(r)
        if r.in_trial and self._trial is None:
            self._trial = {
                "kind": "trial",
                "index": self._trials,  # trials are numbered densely: a fragment takes no number
                "start_ns": pipeline.trial_start_ns or ts,
                "end_ns": ts,
                "role": "survivor",
                "map_id": None,
                "map_text": "",
                "map_score": 0.0,
                "outcome": "",
            }
            self._hooks = 0
        for e in r.events:
            self._event(e)
        self._pipeline = pipeline
        for c in r.checkpoints:
            self.items.append(
                {
                    "kind": "checkpoint",
                    "t_ns": c.ts_ns,
                    "what": str(c.kind),
                    "visit": c.visit,
                    "conf": round(c.confidence, 3),
                    "source": c.source,
                }
            )
        if self._trial is not None:
            if r.in_trial and r.reading.label != "menu":  # an Esc menu over the trial does not extend it
                self._trial["end_ns"] = ts
            reads = [x for x in pipeline.title.reads if x.map_id]
            if reads and not self._trial["map_id"]:
                ids = [x.map_id for x in reads]
                best = max(set(ids), key=ids.count)
                top = max((x for x in reads if x.map_id == best), key=lambda x: x.score)
                if ids.count(best) >= 2 or top.score >= 97:
                    self._trial.update(map_id=best, map_text=top.title, map_score=round(top.score, 1))
            if (
                r.heart is not None
                and self.items
                and self.items[-1]["kind"] == "terror"
                and self.items[-1]["level"] is None
            ):
                self.items[-1]["level"] = round(pipeline.heart.level, 3) if pipeline.heart else None
            if not r.in_trial:
                self._close_trial()

    def _close_trial(self) -> None:
        if self._trial is not None:
            for k, (t0, conf, detail) in list(self._open.items()):
                item = {"kind": "interaction", "t0_ns": t0, "t1_ns": self._trial["end_ns"], "what": k, "conf": conf}
                if detail:
                    item["detail"] = detail
                self.items.append(item)
            self._open.clear()
            t = self._trial
            p = self._pipeline
            title = getattr(p, "title", None)
            if not t["map_id"] and hasattr(title, "unlisted_id"):  # (a stand-in pipeline may have no title reader)
                unlisted = title.unlisted_id()
                if unlisted:
                    t["map_why"], t["map_unlisted"] = "unlisted", unlisted
                else:
                    t["map_why"] = "title unreadable" if title.title_seen else "title not seen"
            if (t["end_ns"] - t["start_ns"]) / 1e9 < self.min_trial_s:
                self.items.append(
                    {
                        "kind": "trial_fragment",
                        "start_ns": t["start_ns"],
                        "end_ns": t["end_ns"],
                        "map_id": t["map_id"],
                        "why": f"shorter than {self.min_trial_s:.0f} s",
                    }
                )
            else:
                self.items.append(t)
                self._trials += 1
            self._trial = None

    def finish(self) -> list[dict[str, Any]]:
        self._close_trial()
        key = {"interaction": "t0_ns", "trial": "start_ns", "trial_fragment": "start_ns"}
        return sorted(self.items, key=lambda i: int(i.get(key.get(i["kind"], "t_ns"), 0)))


def run_frames(
    frames: Iterator[tuple[int, Any]],
    pipeline: PerceptionPipeline,
    *,
    on_result: Callable[[int, FrameResult], None] | None = None,
    checkpoint: Callable[[], None] | None = None,
    checkpoint_s: float = 0.5,
    min_trial_s: float = MIN_TRIAL_S,
) -> TimelineRun:
    """``checkpoint`` is called at least every ``checkpoint_s`` seconds of wall time (and before the
    first frame); it may raise (``DigestInterrupted``) to abandon the run - nothing is returned then."""
    t0 = time.perf_counter()
    b = TimelineBuilder(min_trial_s=min_trial_s)
    run = TimelineRun()
    seen_title = 0
    next_check = t0
    for ts, img in frames:
        if checkpoint is not None:
            now = time.perf_counter()
            if now >= next_check:
                checkpoint()
                next_check = now + checkpoint_s
        r = pipeline.process(img, ts)
        b.feed(r, pipeline)
        run.frames += 1
        run.readings.append((ts, r.reading.label, r.reading.confidence))
        if len(pipeline.title.reads) < seen_title:  # reset at a new trial
            seen_title = 0
        for tr in pipeline.title.reads[seen_title:]:
            # No OCR text is kept at all: a matched read carries the map's own name (``TitleRead.title``
            # is the registry's spelling), an unmatched one carries nothing - it may be anything that
            # was in that corner of the screen, chat or a name (docs/FAIR_PLAY.md).
            matched = tr.map_id is not None
            run.title_reads.append(
                {
                    "t_ns": tr.ts_ns,
                    "text": tr.title if matched else "",
                    "realm": tr.realm if matched else "",
                    "map_id": tr.map_id,
                    "score": round(tr.score, 1),
                }
            )
        seen_title = len(pipeline.title.reads)
        if on_result is not None:
            on_result(ts, r)
    run.items = b.finish()
    run.seconds = time.perf_counter() - t0
    run.stage_ms = pipeline.stats.summary()
    st = pipeline.spotter.stats
    run.ocr_calls, run.ocr_mean_ms, run.ocr_max_ms = st.calls, st.mean_ms, st.max_ms
    return run
