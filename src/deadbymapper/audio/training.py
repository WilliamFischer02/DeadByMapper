"""Turning a recorded session + its timeline into training material for the audio learners.

Pure helpers shared by ``learning/learners/audio_cues.py`` and ``learning/learners/heartbeat.py``:
timeline gathering (vision ``trial_timeline`` evidence + manual labels, manual preferred), trial
spans, cue moments derived from the HUD (generator counter decrements, gates powered, cue items),
terror-radius presence intervals, and 16 kHz audio snippets resampled exactly like the live stream.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.events import TrialCue
from ..learning.labels import items_of, manual_labels
from .resample import MonoResampler16k

DEDUPE_S = 3.0


@dataclass(frozen=True, slots=True)
class CueMoment:
    cue: TrialCue
    t_ns: int
    source: str  # "manual" | "timeline"
    conf: float = 1.0


def timeline_of(session: Any, ctx: Any) -> list[dict[str, Any]]:
    """Vision timeline items for this session plus manual labels (both shapes per learning/labels.py)."""
    items = list(ctx.evidence_of("trial_timeline")) if ctx is not None else []
    if ctx is not None:
        items += manual_labels(ctx.store, session.id)
    # The timeline learner already merges manual labels into its evidence, so the same label can
    # arrive twice: keep one copy of identical items (a doubled trial span would count every second twice).
    seen: set[str] = set()
    unique = []
    for item in items:
        key = json.dumps({k: v for k, v in item.items() if k != "_session"}, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def trial_spans(session: Any, timeline: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """(start_ns, end_ns) of each trial: manual 'trial' items win, then the timeline's, then the
    recorded match states."""
    trials = items_of(timeline, "trial")
    manual = [t for t in trials if t.get("source") == "manual"]
    chosen = manual or trials
    spans = [(int(t["start_ns"]), int(t["end_ns"])) for t in chosen if "start_ns" in t and "end_ns" in t]
    if not spans:
        spans = [(t.start_ns, t.end_ns) for t in getattr(session, "trials", [])]
    merged: list[tuple[int, int]] = []
    for a, b in sorted(spans):  # overlapping spans are one trial: no second may be labelled twice
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _in_any(t: int, spans: list[tuple[int, int]]) -> bool:
    return any(a <= t <= b for a, b in spans)


def cue_moments(timeline: list[dict[str, Any]], spans: list[tuple[int, int]] | None = None) -> list[CueMoment]:
    """Labelled cue moments, de-duplicated (a manual label beats a detected one within 3 s)."""
    raw: list[CueMoment] = []
    for it in items_of(timeline, "cue"):
        try:
            cue = TrialCue(it["cue"])
        except (KeyError, ValueError):
            continue
        raw.append(CueMoment(cue, int(it["t_ns"]), it.get("source", "timeline"), float(it.get("conf", 1.0))))
    # generator counter: every decrease is a completed generator; reaching 0 also powers the gates.
    # Manual and timeline counters are walked separately (each is a consistent sequence).
    for src in ("manual", "timeline"):
        seq = [i for i in items_of(timeline, "gen_counter") if (i.get("source") == "manual") == (src == "manual")]
        prev: int | None = None
        prev_trial: tuple[int, int] | None = None
        for it in seq:
            t = int(it["t_ns"])
            trial = next(((a, b) for a, b in (spans or []) if a <= t <= b), None)
            if trial != prev_trial:
                prev = None
                prev_trial = trial
            try:
                rem = int(it["remaining"])
            except (KeyError, TypeError, ValueError):
                continue
            if prev is not None and rem < prev:
                conf = float(it.get("conf", 1.0))
                raw.append(CueMoment(TrialCue.GENERATOR_COMPLETED, t, src, conf))
                if rem == 0:
                    raw.append(CueMoment(TrialCue.EXIT_GATES_POWERED, t, src, conf))
            prev = rem
    if spans:
        raw = [m for m in raw if _in_any(m.t_ns, spans)]
    raw.sort(key=lambda m: (m.t_ns, 0 if m.source == "manual" else 1))
    out: list[CueMoment] = []
    for m in sorted(raw, key=lambda m: 0 if m.source == "manual" else 1):
        if any(o.cue == m.cue and abs(o.t_ns - m.t_ns) < DEDUPE_S * 1e9 for o in out):
            continue
        out.append(m)
    return sorted(out, key=lambda m: m.t_ns)


def terror_intervals(timeline: list[dict[str, Any]], spans: list[tuple[int, int]]) -> list[tuple[int, int, bool]]:
    """(start_ns, end_ns, present) from on-change 'terror' items, clipped to trials. ``present`` null
    (unknown: heart not visible) or missing ends an interval without starting a labelled one. Manual
    items replace timeline items for a session that has any."""
    items = items_of(timeline, "terror")
    manual = [i for i in items if i.get("source") == "manual"]
    items = manual or items
    out: list[tuple[int, int, bool]] = []
    for a, b in spans:
        seq = [i for i in items if a <= int(i["t_ns"]) <= b]
        for k, it in enumerate(seq):
            start = int(it["t_ns"])
            end = int(seq[k + 1]["t_ns"]) if k + 1 < len(seq) else b
            p = it.get("present")
            if isinstance(p, bool) and end > start:
                out.append((start, end, p))
    return out


MAX_GAP_S = 0.05  # recorded audio blocks further apart than this are not one continuous piece of sound
MIN_COVERAGE = 0.97


def audio16k(session: Any, start_ns: int, end_ns: int) -> tuple[np.ndarray, int] | None:
    """16 kHz mono (float32) of a session span through the live resampler, and the session time of its
    first sample. None when the session has no audio there, or when blocks are MISSING inside the span:
    a recording made while the app was starved (2026-11-10 18:39 / 22:46 / 23:18: 30-70 % of the blocks
    lost) glues the surviving blocks together, so the "snippet" is short and its times are wrong - 44 of
    the examples learned until v2 were such pieces (their held-out score was an exact 0.0)."""
    x, sr = session.audio(start_ns, end_ns)
    first = session.audio_start_ns(start_ns)
    if x.size == 0 or first is None:
        return None
    want_s = (end_ns - max(start_ns, first)) / 1e9
    if want_s > 0 and x.size / sr < MIN_COVERAGE * want_s - MAX_GAP_S:
        return None
    y = MonoResampler16k(sr).process(x)
    # ``audio`` starts at the first sample of the first overlapping block: trim to the request
    skip = max(0, int((start_ns - first) * 16000 // 1_000_000_000))
    first += int(skip * 1e9 / 16000)
    y = y[skip : skip + int((end_ns - start_ns) * 16000 // 1_000_000_000)]
    return y.astype(np.float32), first


def to_pcm16(y: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(y) * 32767.0), -32768, 32767).astype(np.int16)


def from_pcm16(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float32) / 32767.0


def continuous_runs(session: Any, start_ns: int, end_ns: int, min_s: float = 5.0) -> list[tuple[int, int]]:
    """(start_ns, end_ns) pieces of a span in which the recorded audio has no gap (``MAX_GAP_S``). A
    session without an index (tests) is one piece."""
    idx = getattr(session, "audio_index", None)
    if not idx:
        return [(start_ns, end_ns)] if (end_ns - start_ns) / 1e9 >= min_s else []
    sr = 48_000
    try:
        import wave

        with wave.open(str(session.dir / f"audio_{idx[0][0]:03d}.wav"), "rb") as w:
            sr = w.getframerate()
    except (OSError, AttributeError, EOFError):
        pass
    sel = [(int(ts) - int(n * 1e9 / sr), int(ts)) for _seg, _off, n, ts in idx if start_ns <= ts <= end_ns]
    runs: list[tuple[int, int]] = []
    for a, b in sel:
        if runs and a - runs[-1][1] <= MAX_GAP_S * 1e9:
            runs[-1] = (runs[-1][0], b)
        else:
            runs.append((a, b))
    return [(max(a, start_ns), b) for a, b in runs if (b - max(a, start_ns)) / 1e9 >= min_s]
