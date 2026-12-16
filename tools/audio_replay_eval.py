"""Replay a recorded session's audio through the live audio pipeline with the learned knowledge and
score it against the session's labels (manual labels + the vision timeline evidence, if any).

    uv run python tools/audio_replay_eval.py <session dir or name> [--hits]

What runs is exactly the live path: recorded source-rate blocks (with their recorded timestamps) ->
HeartbeatPipeline (resampler, analyser with the learned TR-presence model, 0.1 s ticks as live, change-only
publisher) + a cue detector with EVERY learned model on ``pipeline.taps`` (the live app scores only the models
that may publish, audio/learned.py; this tool scores the withheld ones too). A second pipeline
without learned knowledge runs alongside as the M1 baseline.

Prints: per labelled cue moment hit/miss and when the detector fired relative to the HUD change;
false alarms inside and outside trials (per hour); terror-radius presence confusion (published tier
> 0 vs the Visual Terror Radius labels) for the learned model and the baseline; the latency of tier
changes after a labelled change. Knowledge comes from ``KnowledgeStore()`` (honours DBM_USER_DIR).
If that knowledge was learned from this same session the numbers are IN-SAMPLE - say so when quoting.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.audio.blocks import AudioBlock  # noqa: E402
from deadbymapper.audio.cues import CUE_SPECS, SECTION, CueDetector, models_from_knowledge  # noqa: E402
from deadbymapper.audio.heartbeat import HeartbeatAnalyzer  # noqa: E402
from deadbymapper.audio.learned import install_audio_knowledge  # noqa: E402
from deadbymapper.audio.pipeline import HeartbeatPipeline  # noqa: E402
from deadbymapper.audio.training import cue_moments, terror_intervals, trial_spans  # noqa: E402
from deadbymapper.config.paths import recordings_dir  # noqa: E402
from deadbymapper.core.clock import ManualClock  # noqa: E402
from deadbymapper.core.events import TerrorRadiusObserved  # noqa: E402
from deadbymapper.learning.labels import manual_labels  # noqa: E402
from deadbymapper.learning.session import SessionData  # noqa: E402
from deadbymapper.learning.store import KnowledgeStore  # noqa: E402


class _Bus:
    def __init__(self) -> None:
        self.events: list = []

    def publish(self, e) -> None:
        self.events.append(e)

    def subscribe(self, *_a, **_k):
        return lambda: None


def _tier_at(pub: list[TerrorRadiusObserved], t_ns: int) -> int:
    ts = [e.ts_ns for e in pub]
    k = int(np.searchsorted(ts, t_ns, side="right")) - 1
    return pub[k].tier if k >= 0 else 0


def own_cue_detector(store: KnowledgeStore) -> CueDetector:
    """Every cue model in the knowledge, published or withheld (as tools/audio_cue_bench.py): the live
    detector holds only those that may publish, and this tool would print "no model" for the others."""
    return CueDetector(models_from_knowledge(store.section(SECTION), Path(store.root) / SECTION), active=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--hits", action="store_true", help="list every detector threshold crossing")
    args = ap.parse_args()
    sdir = Path(args.session)
    sdir = sdir if sdir.is_dir() else recordings_dir() / args.session
    session = SessionData(sdir)
    store = KnowledgeStore()
    timeline = manual_labels(store, session.id)
    doc = store.evidence_doc("trial_timeline", session.id)
    if doc:
        timeline += doc.get("items", [])
    spans = trial_spans(session, timeline)
    moments = cue_moments(timeline, spans)
    intervals = terror_intervals(timeline, spans)
    t0 = session.frames_index[0][2] if session.frames_index else session.audio_index[0][3]

    def rel(t_ns: int) -> float:
        return (t_ns - t0) / 1e9

    idx = session.audio_index
    seg0 = idx[0][0]
    with wave.open(str(sdir / f"audio_{seg0:03d}.wav"), "rb") as w:
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    clock = ManualClock(idx[0][3])
    learned_pub: list[TerrorRadiusObserved] = []
    base_pub: list[TerrorRadiusObserved] = []
    pipe = HeartbeatPipeline(clock, HeartbeatAnalyzer(), learned_pub.append, tick_s=0.1)
    base = HeartbeatPipeline(clock, HeartbeatAnalyzer(), base_pub.append, tick_s=0.1)
    bus = _Bus()
    know = install_audio_knowledge(bus, clock, pipe, store, require_trial=False)
    detector = own_cue_detector(store)
    pipe.taps.append(detector.feed)
    pipe.set_source_rate(sr)
    base.set_source_rate(sr)
    for seg, off, n, ts in idx:
        if seg != seg0:
            continue
        x = pcm[off : off + n].astype(np.float32) / 32768.0
        if ts < clock.now_ns():
            continue
        clock.set_ns(ts)
        for p in (pipe, base):
            p.process_block(AudioBlock(ts_ns=ts, mono=x))
            p.maybe_analyze(ts)
    print(f"session {session.id}: {len(idx)} blocks, {pcm.size / sr:.0f} s of audio at {sr} Hz")
    print(f"knowledge: {store.root}  [{' / '.join(know.health())}]")
    print("NOTE: if the knowledge was learned from this session, everything below is in-sample.\n")

    # ---------------------------------------------------------------- cues
    hits = list(detector.hits)
    used: set[int] = set()
    print("cue moments (label = HUD change):")
    print(f"  {'cue':<22}{'label s':>9}  {'result':<8}{'fired at':>9}{'vs label':>10}{'score':>7}")
    for m in moments:
        spec = CUE_SPECS.get(m.cue)
        if spec is None:
            continue
        lo = m.t_ns + int((spec.search[0] - 0.5) * 1e9)
        hi = m.t_ns + int((spec.search[1] + spec.pattern_s + 1.5) * 1e9)
        match = [i for i, h in enumerate(hits) if h.cue == m.cue and lo <= h.ts_ns <= hi and i not in used]
        if match:
            i = match[0]
            used.add(i)
            h = hits[i]
            print(
                f"  {m.cue.value:<22}{rel(m.t_ns):9.1f}  {'HIT':<8}{rel(h.ts_ns):9.1f}"
                f"{(h.ts_ns - m.t_ns) / 1e9:+10.2f}{h.score:7.2f}"
            )
        else:
            known = any(mm.cue == m.cue for mm in detector.models)
            print(f"  {m.cue.value:<22}{rel(m.t_ns):9.1f}  {'miss' if known else 'no model':<8}")
    in_trial = sum((b - a) / 1e9 for a, b in spans)
    total = pcm.size / sr
    fa_in = [h for i, h in enumerate(hits) if i not in used and any(a <= h.ts_ns <= b for a, b in spans)]
    fa_out = [h for i, h in enumerate(hits) if i not in used and not any(a <= h.ts_ns <= b for a, b in spans)]
    print(
        f"\nfalse alarms: {len(fa_in)} in trials ({in_trial / 60:.1f} min -> {len(fa_in) / in_trial * 3600:.1f}/h), "
        f"{len(fa_out)} outside trials ({(total - in_trial) / 60:.1f} min -> "
        f"{len(fa_out) / max(total - in_trial, 1) * 3600:.1f}/h; the live detector is muted outside trials)"
    )
    for h in fa_in + fa_out:
        print(f"  FA {h.cue.value:<22} at {rel(h.ts_ns):8.1f} s  score {h.score:.2f}")
    if args.hits:
        for h in hits:
            print(f"  crossing {h.cue.value:<22} {rel(h.ts_ns):8.1f} s  score {h.score:.2f}")
    published = [e for e in bus.events if type(e).__name__ == "TrialCueObserved"]
    print(f"published TrialCueObserved (models with enough examples): {len(published)}")

    # ---------------------------------------------------------------- terror radius presence
    if not intervals:
        print("\nno terror labels for this session")
        return 0
    print("\nterror radius: published tier vs Visual Terror Radius labels (0.25 s samples, 1 s guard)")
    for name, pub in (("learned", learned_pub), ("M1 baseline", base_pub)):
        conf = np.zeros((4, 2), dtype=int)  # tier x (absent, present)
        for a, b, p in intervals:
            for t in np.arange(a + 1e9, b - 1e9, 0.25e9):
                conf[min(_tier_at(pub, int(t)), 3), int(p)] += 1
        pos, neg = conf[:, 1].sum(), conf[:, 0].sum()
        tpr = conf[1:, 1].sum() / max(pos, 1)
        tnr = conf[0, 0] / max(neg, 1)
        print(f"  {name}: in-TR detected {tpr:.1%}, out-of-TR correct {tnr:.1%}, balanced {0.5 * (tpr + tnr):.1%}")
        print("      tier | label absent | label present")
        for k in range(4):
            print(f"      {k:>4} | {conf[k, 0]:>12} | {conf[k, 1]:>13}")
    lat_on, lat_off = [], []
    for k in range(1, len(intervals)):
        a, _b, p = intervals[k]
        _pa, pb, pp = intervals[k - 1]
        if pb != a or pp == p:
            continue
        for e in learned_pub:
            if e.ts_ns < a - int(3e9) or e.ts_ns > a + int(10e9):
                continue
            if (e.tier > 0) == p:
                (lat_on if p else lat_off).append((e.ts_ns - a) / 1e9)
                break
    if lat_on:
        print(f"  tier>0 after a labelled heart appearance: median {np.median(lat_on):+.2f} s  {np.round(lat_on, 2)}")
    if lat_off:
        med = np.median(lat_off)
        print(f"  tier 0 after a labelled heart disappearance: median {med:+.2f} s  {np.round(lat_off, 2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
