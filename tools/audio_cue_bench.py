"""Leave-one-session-out bench of the learned trial-sound detector on WHOLE recorded trials.

    uv run python tools/audio_cue_bench.py --knowledge <knowledge dir> [--evidence <audio_cues evidence dir>]
        [--extract] --scratch <dir> <session id ...>

For every session S given: the ``audio_cues`` learner aggregates the evidence of every OTHER session
(the knowledge the app would have without S), then S's trials are streamed through the live
``CueDetector`` exactly as the app does (16 kHz blocks through the same resampler, muted outside
IN_MATCH, told when the trial starts) and every PUBLISHED cue is matched against the HUD-derived
moments of S (generator counter, hook/sacrifice portraits, manual labels; ``audio/training.py``).

    --knowledge   the knowledge folder whose ``trial_timeline`` evidence / labels give the truth
                  (only READ: sections and models are written to --scratch)
    --evidence    the ``audio_cues`` evidence to learn from (default: <knowledge>/evidence/audio_cues)
    --extract     first re-extract ``audio_cues`` evidence for every session that still has media
                  (recordings folder) into <scratch>/evidence with the CURRENT learner, and learn from that
    --sessions-from   extra session ids to extract/learn from without benching them
    --recordings  the recordings folder to READ (default: the app's own; give it when DBM_USER_DIR points at a scratch
                  copy without recordings - every bench run sets DBM_USER_DIR to a scratch folder)

Clock: every time printed is seconds since the trial's IN_MATCH (the session clock is in the JSON as
``*_session_s``: seconds since the session's first event).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")  # before numpy: a bench must not take every core from the game

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.audio import cues as cuelib  # noqa: E402
from deadbymapper.audio.resample import MonoResampler16k  # noqa: E402
from deadbymapper.audio.training import cue_moments, trial_spans  # noqa: E402
from deadbymapper.config.paths import recordings_dir  # noqa: E402
from deadbymapper.core.events import MatchState, MatchStateChanged, TrialCue  # noqa: E402
from deadbymapper.learning.labels import manual_labels  # noqa: E402
from deadbymapper.learning.learner import LearnerContext  # noqa: E402
from deadbymapper.learning.learners.audio_cues import AudioCuesLearner  # noqa: E402
from deadbymapper.learning.session import SessionData  # noqa: E402
from deadbymapper.learning.store import KnowledgeStore  # noqa: E402


class _SplitStore(KnowledgeStore):
    """Sections and models in ``root`` (scratch); ``audio_cues`` evidence read from elsewhere."""

    def __init__(self, root: Path, evidence_root: Path) -> None:
        super().__init__(root)
        self._ev = evidence_root

    def _evidence_root(self, learner: str) -> Path:
        return self._ev if learner == "audio_cues" else super()._evidence_root(learner)


def _evidence(root: Path, exclude: str) -> list[dict[str, Any]]:
    out = []
    for p in sorted(root.glob("*.json")):
        doc = json.loads(p.read_text())
        sid = doc.get("session", p.stem)
        if sid == exclude:
            continue
        out.extend({**it, "_session": sid} for it in doc.get("items", []))
    return out


def _timeline(know: KnowledgeStore, sid: str) -> list[dict[str, Any]]:
    doc = know.evidence_doc("trial_timeline", sid) or {}
    items = list(doc.get("items", []))
    return items + manual_labels(know, sid)


def _in_match_starts(session: SessionData) -> list[int]:
    out, prev = [], None
    for e in session.events_of(MatchStateChanged):
        if e.state == MatchState.IN_MATCH and prev != MatchState.IN_MATCH:
            out.append(e.ts_ns)
        prev = e.state
    return out


def replay(session: SessionData, models: list[cuelib.CueModel], spans: list[tuple[int, int]]) -> list[Any]:
    """Stream each trial (20 s before IN_MATCH to its end) through the live detector; published events."""
    published: list[Any] = []
    starts = _in_match_starts(session)
    for a, b in spans:
        s0 = min([t for t in starts if a - 30e9 <= t <= b] or [a])
        x, sr = session.audio(s0 - int(20e9), b)
        first = session.audio_start_ns(s0 - int(20e9))
        if x.size == 0 or first is None:
            continue
        y = MonoResampler16k(sr).process(x)
        det = cuelib.CueDetector(models, publish=published.append, active=False)
        blk = 160
        for i in range(0, len(y), blk):
            ts = first + int((i + blk) * 1e9 / 16000)
            if not det.active and ts >= s0:
                det.active = True
                if hasattr(det, "trial_started"):
                    det.trial_started(s0)
            det.feed(y[i : i + blk], ts)
    return published


def _recordings(args: argparse.Namespace) -> Path:
    return Path(args.recordings) if getattr(args, "recordings", None) else recordings_dir()


def bench_session(sid: str, args: argparse.Namespace, know: KnowledgeStore, ev_root: Path) -> dict[str, Any]:
    session = SessionData(_recordings(args) / sid)
    t_first = session.events[0].ts_ns
    timeline = _timeline(know, sid)
    spans = trial_spans(session, timeline)
    moments = cue_moments(timeline, spans)
    scratch = Path(args.scratch) / "stores" / sid
    scratch.mkdir(parents=True, exist_ok=True)
    store = _SplitStore(scratch, ev_root)
    learner = AudioCuesLearner()
    if hasattr(learner, "held_out_quality"):
        learner.held_out_quality = args.quality
    ctx = LearnerContext(store=store)
    t0 = time.monotonic()
    section = learner.aggregate(_evidence(ev_root, sid), ctx)
    fit_s = time.monotonic() - t0
    # what the app would publish: the cues judged good enough on THIS session's setup (volume, headphones, resolution)
    setup = cuelib.setup_of(session.game_settings)
    models = cuelib.models_from_knowledge(section, store.section_dir(cuelib.SECTION), setup)
    verdict = {
        m.cue.value: ("publish" if m.publish else f"withheld: {m.withheld or 'too few examples'}") for m in models
    }
    if args.all_models:  # measure every learned model as if it published (the verdict is reported apart)
        for m in models:
            m.publish = True
    pub = replay(session, models, spans)
    starts = _in_match_starts(session)
    trial_h = sum((b - a) / 1e9 for a, b in spans) / 3600.0

    def trial_start(t: int) -> int:
        return max([s for s in starts if s <= t] or [spans[0][0]])

    rows: dict[str, Any] = {}
    used: set[int] = set()
    for cue in cuelib.CUE_SPECS:
        spec = cuelib.CUE_SPECS[cue]
        ms = [m for m in moments if m.cue == cue]
        hits, lags = 0, []
        for m in ms:
            lo = m.t_ns + int((spec.search[0] - 0.5) * 1e9)
            hi = m.t_ns + int((spec.search[1] + spec.pattern_s + 1.5) * 1e9)
            cand = [i for i, e in enumerate(pub) if e.cue == cue and lo <= e.ts_ns <= hi and i not in used]
            if cand:
                used.add(cand[0])
                hits += 1
                lags.append((pub[cand[0]].ts_ns - m.t_ns) / 1e9)
        fas = [e for i, e in enumerate(pub) if e.cue == cue and i not in used]
        model = next((m for m in models if m.cue == cue), None)
        rows[cue.value] = {
            "labels": len(ms),
            "hits": hits,
            "false": len(fas),
            "false_first_10s": sum(1 for e in fas if e.ts_ns - trial_start(e.ts_ns) < 10e9),
            "fa_per_trial_h": round(len(fas) / trial_h, 1) if trial_h else None,
            "lag_vs_hud_s": [round(v, 1) for v in lags],
            "false_at_s": [round((e.ts_ns - trial_start(e.ts_ns)) / 1e9, 1) for e in fas],
            "false_at_session_s": [round((e.ts_ns - t_first) / 1e9, 1) for e in fas],
            "labels_at_s": [round((m.t_ns - trial_start(m.t_ns)) / 1e9, 1) for m in ms],
            "verdict": verdict.get(cue.value, "no model"),
            "examples": model.examples if model else 0,
        }
    return {
        "session": sid,
        "trial_h": round(trial_h, 4),
        "fit_s": round(fit_s, 1),
        "cues": rows,
        "section_cues": {
            k: {kk: v for kk, v in d.items() if kk not in ("held_out_scores", "onsets_s")}
            for k, d in section.get("cues", {}).items()
        },
    }


def extract_all(sids: list[str], know: KnowledgeStore, scratch: Path, recordings: Path) -> Path:
    ev_root = scratch / "evidence"
    ev_root.mkdir(parents=True, exist_ok=True)
    learner = AudioCuesLearner()
    for sid in sids:
        sdir = recordings / sid
        if not (sdir / "audio.idx").exists():
            continue
        session = SessionData(sdir)
        out = ev_root / sid
        out.mkdir(exist_ok=True)
        tl = (know.evidence_doc("trial_timeline", sid) or {}).get("items", [])
        ctx = LearnerContext(
            store=_SplitStore(scratch / "x", ev_root), session_evidence={"trial_timeline": tl}, sidecar_dir=out
        )
        items = learner.extract(session, ctx)
        doc = {"learner": "audio_cues", "session": sid, "version": learner.version, "items": items}
        (ev_root / f"{sid}.json").write_text(json.dumps(doc))
        print(f"extracted {sid}: {sum(1 for i in items if i['kind'] == 'positive')} positives", flush=True)
    return ev_root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--knowledge", required=True)
    ap.add_argument("--evidence")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--sessions-from", nargs="*", default=[])
    ap.add_argument("--recordings", help="recordings folder to read (default: the app's own)")
    ap.add_argument("--out", default="bench.json")
    ap.add_argument(
        "--no-quality",
        dest="quality",
        action="store_false",
        help="aggregate without the held-out test (fast; nothing would publish)",
    )
    ap.add_argument("--all-models", action="store_true", help="count every learned model's cues, published or not")
    args = ap.parse_args()
    if sys.platform == "win32":  # a bench must never compete with a running game
        import ctypes

        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    scratch = Path(args.scratch).resolve()
    if scratch == ROOT or ROOT in scratch.parents:
        # extracted evidence is the game's own audio: one `git add -A` away from the repository
        ap.error(f"--scratch must be outside the repository ({ROOT})")
    know = KnowledgeStore(Path(args.knowledge))  # after the check: opening a store creates its folder
    if args.extract:
        ev_root = extract_all(sorted(set(args.sessions) | set(args.sessions_from)), know, scratch, _recordings(args))
    else:
        ev_root = Path(args.evidence) if args.evidence else Path(args.knowledge) / "evidence" / "audio_cues"
    results = []
    for sid in args.sessions:
        r = bench_session(sid, args, know, ev_root)
        results.append(r)
        print(
            json.dumps(
                {
                    "session": sid,
                    **{
                        c: {k: v for k, v in d.items() if k in ("labels", "hits", "false", "false_first_10s")}
                        for c, d in r["cues"].items()
                    },
                }
            ),
            flush=True,
        )
    (scratch / args.out).write_text(json.dumps(results, indent=1))
    print("\ncue                    labels  hits  rate   false  first10s  FA/trial-h  median lag")
    for cue in cuelib.CUE_SPECS:
        lab = sum(r["cues"][cue.value]["labels"] for r in results)
        hit = sum(r["cues"][cue.value]["hits"] for r in results)
        fa = sum(r["cues"][cue.value]["false"] for r in results)
        f10 = sum(r["cues"][cue.value]["false_first_10s"] for r in results)
        h = sum(r["trial_h"] for r in results)
        lags = [v for r in results for v in r["cues"][cue.value]["lag_vs_hud_s"]]
        rate = f"{hit / lab:.0%}" if lab else "-"
        lag = f"{np.median(lags):+.1f}" if lags else "-"
        print(f"{cue.value:<22}{lab:7d}{hit:6d}  {rate:>4}  {fa:6d}  {f10:8d}  {fa / h if h else 0:10.1f}  {lag:>10}")
    _ = TrialCue
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
