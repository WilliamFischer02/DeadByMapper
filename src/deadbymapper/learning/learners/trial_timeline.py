"""trial_timeline (vision lane): what happened when in a recorded session, read from the screen.

``extract`` runs the LIVE perception pipeline (perception/pipeline.py) over the session's video and
returns timeline items exactly as specified in learning/labels.py (state, trial, gen_counter,
interaction, status, cue), plus three kinds added by the vision lane (existing kinds unchanged):

    {"kind": "terror", "t_ns", "present", "bpm", "level", "conf"}   Visual Terror Radius heart (on change
                                                                    + every 5 s while present)
    {"kind": "map_read", "t_ns", "text", "realm", "map_id", "score"}  one intro-title OCR read (map
                                                                    names are public game text)
    {"kind": "eval", ...}                                           detector-vs-manual-label counts
    {"kind": "trial_fragment", "start_ns", "end_ns", "map_id", "why"}  a "trial" under 45 s (a session
                                                                    that rotated mid-trial): NOT a trial
    {"kind": "checkpoint", "t_ns", "what", "visit", "conf", "source"}  the player stood at a generator /
                                                                    gate switch / hook, one per visit (m14)

``checkpoint`` items were added FORWARD-ONLY (no version bump, 2026-12-15): sessions digested before carry none;
a re-digest would add them (5-10 min per session) - nothing that already exists changes.

Manual labels (knowledge/labels/<session>.json) win: a detected item of the same kind within 3 s of a
manual one (or overlapping it, for intervals and trials) is dropped, and the manual item is used. The
comparison is kept as one ``eval`` item so ``evaluate`` can report detector accuracy over time.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from ..labels import TIMELINE_KINDS, manual_labels
from ..learner import LearnerContext
from ..session import SessionData

MATCH_NS = 3_000_000_000
ANALYSIS_FPS = 15.0  # every recorded frame: the heart beat needs the full rate
MIN_VIDEO_WIDTH = 640  # below this the HUD text and digits are not readable (verified at 1280)
# The portrait column's m21 reader (perception/hud_reader.py, docs/research/2026-12-18/hud.md) for sessions recorded
# from this moment on: a FULL session timestamp "YYYY-MM-DD_hhmmss", later than the newest session already digested
# under version 6 (a bare date would re-read that day's digested sessions with the new reader under the same version).
# Every older session, and every session whose id is not a timestamp, is read as v6 did, so re-digesting it under
# version 6 writes what it wrote. None: v6 for every session (the lead decides; a version bump would be the other way).
PORTRAITS_M21_FROM: str | None = None
_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{6})(?!\d)")


def portraits_legacy(session_id: str) -> bool:
    """True: read this session's portraits with the v6 reader (its digest must not change under version 6)."""
    cut = PORTRAITS_M21_FROM
    if cut is None or not _STAMP.fullmatch(cut):
        return True  # off, or a cut that is not a full timestamp: fail closed
    m = _STAMP.match(session_id)
    return m is None or m.group(1) < cut


def _span(item: dict[str, Any]) -> tuple[int, int]:
    if item["kind"] == "interaction":
        return int(item["t0_ns"]), int(item["t1_ns"])
    if item["kind"] == "trial":
        return int(item["start_ns"]), int(item["end_ns"])
    t = int(item.get("t_ns", 0))
    return t, t


def _near(a: dict[str, Any], b: dict[str, Any]) -> bool:
    a0, a1 = _span(a)
    b0, b1 = _span(b)
    return a0 - MATCH_NS <= b1 and b0 - MATCH_NS <= a1


def _same_value(a: dict[str, Any], b: dict[str, Any]) -> bool:
    key = {"state": "state", "gen_counter": "remaining", "interaction": "what", "status": "status", "cue": "cue"}
    k = key.get(a["kind"])
    return k is None or a.get(k) == b.get(k)


def merge_with_manual(detected: list[dict[str, Any]], manual: list[dict[str, Any]]) -> tuple[list, dict]:
    """(merged items, eval counts). Manual items win over nearby detections of the same kind."""
    stats: dict[str, Any] = {"kind": "eval"}
    out: list[dict[str, Any]] = list(manual)
    for kind in TIMELINE_KINDS:
        man = [m for m in manual if m["kind"] == kind]
        det = [d for d in detected if d["kind"] == kind]
        if man:
            hit = sum(1 for m in man if any(_near(m, d) and _same_value(m, d) for d in det))
            false = sum(1 for d in det if not any(_near(m, d) and _same_value(m, d) for m in man))
            stats[kind] = {"manual": len(man), "detected": len(det), "matched": hit, "unmatched_detections": false}
        out.extend(d for d in det if not any(_near(m, d) for m in man))
    out.extend(d for d in detected if d["kind"] not in TIMELINE_KINDS)
    return out, stats


def _recorded_calibration(gs: dict[str, str], hud: float):
    """The live app's per-PC HUD calibration for the resolution the session was recorded at, READ-ONLY
    (regions measured on this PC, the HUD layout decided at another aspect ratio). The worker never
    writes it: offline the layout is decided again from the session's own frames when nothing is saved."""
    from ...capture.regions import CalibrationStore, calibration_file
    from ...config.paths import user_dir

    try:
        client = (int(gs["ResolutionSizeX"]), int(gs["ResolutionSizeY"]))
    except (KeyError, TypeError, ValueError):
        client = None

    def factory(width: int, height: int):
        size = client if client and abs(client[0] / client[1] - width / height) < 0.02 else (width, height)
        return CalibrationStore(calibration_file(user_dir() / "calibration", *size, hud), readonly=True), size

    return factory


def _with_movement(session: SessionData, pipeline, frames):
    """Hand the pipeline whether a movement key was held at each frame (the session's recorded, gated input):
    the checkpoint tracker ends a visit only when the player walked away. No key events: unknown (None)."""
    from ...core.events import KeyEvent
    from ...input.keymap import Action, KeyMap

    km = KeyMap.load()
    moves = (Action.MOVE_FORWARD, Action.MOVE_BACK, Action.MOVE_LEFT, Action.MOVE_RIGHT)
    move = set().union(*(km.bindings.get(a, set()) for a in moves))
    keys = [(e.ts_ns, e.vk, e.down) for e in session.events_of(KeyEvent) if e.vk in move]
    if not keys:
        yield from frames
        return
    held: set[int] = set()
    i = 0
    for ts, img in frames:
        while i < len(keys) and keys[i][0] <= ts:
            _t, vk, down = keys[i]
            (held.add if down else held.discard)(vk)
            i += 1
        pipeline.on_move(bool(held))
        yield ts, img


class TrialTimelineLearner:
    name = "trial_timeline"
    title = "Reading the game screen"
    version = 6  # 6: off 16:9 the trial HUD and the menus get separate layout decisions; the game's own
    # 16:9 letterbox at 16:10 is no intro (16:9 sessions extract the same as v5)
    # 5: portrait references only at a real trial start; an outcome word only under MATCH RESULT
    # 4: portraits judged against each slot's own start-of-trial portrait; a teammate hook
    # needs a down / carry before it, at most 3 per slot (false hooks fed the audio lane's examples)
    # 3: Esc menu is an overlay, trial fragments < 45 s are not trials, own state ends actions
    # 2: gates-powered icon, collapse cue, bar-continuous actions, new labels, inferred gates
    requires: tuple[str, ...] = ()
    needs_media = True
    ocr_factory = None  # tests inject a fake OCR backend; None = the best installed one
    min_trial_s = 45.0  # shorter "trials" are fragments (perception/timeline.py MIN_TRIAL_S), never trials

    # ------------------------------------------------------------------ extract
    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        manual = manual_labels(ctx.store, session.id)
        if not session.has_video:
            return manual
        first = session.read_frame(0)
        width = 0 if first is None else int(first.shape[1])
        if width < MIN_VIDEO_WIDTH:
            return [*manual, {"kind": "eval", "skipped": f"video {width} px wide - HUD text unreadable"}]
        import cv2

        from ...perception.ocr import best_backend
        from ...perception.pipeline import PerceptionPipeline
        from ...perception.timeline import run_frames
        from ...world.map_registry import MapRegistry

        cv2.setNumThreads(1)
        from ...gamelink.game_config import field_of_view, hud_scale

        gs = session.game_settings
        hud = hud_scale(gs) or 1.0  # unknown (absent, 0, junk): the default, as the live app does
        lang = (gs.get("Language") or "en").lower()
        ocr = self.ocr_factory() if self.ocr_factory else best_backend("en-US" if lang.startswith("en") else None)
        fov = field_of_view(gs) or 95.0  # horizontal (measured by the localization lane)
        pipeline = PerceptionPipeline(
            MapRegistry.load(),
            ocr,
            hud_scale=hud,
            hfov_deg=fov,
            store_factory=_recorded_calibration(gs, hud),
            portraits_legacy=portraits_legacy(session.id),
        )
        # Video decoding + OCR take minutes per trial: yield to a starting trial (DigestInterrupted).
        ctx.checkpoint()
        run = run_frames(
            _with_movement(session, pipeline, session.iter_frames(every_s=1.0 / ANALYSIS_FPS)),
            pipeline,
            checkpoint=ctx.checkpoint,
            min_trial_s=self.min_trial_s,
        )
        detected = list(run.items)
        detected += [{"kind": "map_read", **tr} for tr in run.title_reads]
        merged, stats = merge_with_manual(detected, manual)
        stats.update(
            {
                "frames": run.frames,
                "seconds": round(run.seconds, 1),
                "ocr": pipeline.spotter.available,
                "ms_per_frame": round(sum(n * ms for n, ms in run.stage_ms.values()) / max(run.frames, 1), 2),
                "gen_reads": pipeline.gens.reads,
                "gen_unreadable": pipeline.gens.unreadable,
                "hud_scale": hud,
            }
        )
        if not pipeline.portraits.legacy:  # which portrait reader made the items; no mark = v6 (output unchanged)
            stats["portraits"] = "m21"
        arb = pipeline.classifier.arbiter
        if arb is not None and not arb.reference:  # another aspect ratio than 16:9: which HUD layout
            stats["hud_layout"] = pipeline.layout_status
        merged.append(stats)
        merged.sort(key=lambda i: _span(i)[0] if i["kind"] in TIMELINE_KINDS else int(i.get("t_ns", 0) or 0))
        return merged

    # ------------------------------------------------------------------ aggregate
    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        trials = [e for e in evidence if e.get("kind") == "trial"]
        reads = [e for e in evidence if e.get("kind") == "map_read"]
        maps: dict[str, dict[str, Any]] = {}
        texts: dict[str, Counter[str]] = defaultdict(Counter)
        for r in reads:
            mid = r.get("map_id")
            if not mid:
                continue
            m = maps.setdefault(mid, {"reads": 0, "best_score": 0.0, "trials": 0})
            m["reads"] += 1
            m["best_score"] = max(m["best_score"], float(r.get("score", 0.0)))
            texts[mid][str(r.get("text", ""))] += 1
        for t in trials:
            if t.get("map_id"):
                maps.setdefault(t["map_id"], {"reads": 0, "best_score": 0.0, "trials": 0})["trials"] += 1
        for mid, c in texts.items():
            maps[mid]["texts"] = dict(c.most_common(5))  # how the title reads on this PC (OCR variants)
        n_trials = len(trials)
        with_map = sum(1 for t in trials if t.get("map_id"))
        outcomes = Counter(t.get("outcome") or "unknown" for t in trials)
        evals = [e for e in evidence if e.get("kind") == "eval"]
        agreement: dict[str, dict[str, int]] = {}
        for ev in evals:
            for kind in TIMELINE_KINDS:
                s = ev.get(kind)
                if isinstance(s, dict):
                    a = agreement.setdefault(
                        kind, {"manual": 0, "detected": 0, "matched": 0, "unmatched_detections": 0}
                    )
                    for k in a:
                        a[k] += int(s.get(k, 0))
        counts = Counter(e.get("kind") for e in evidence)
        return {
            "trials": n_trials,
            "trials_with_map": with_map,
            "map_read_rate": round(with_map / n_trials, 3) if n_trials else 0.0,
            "maps": dict(sorted(maps.items())),
            "outcomes": dict(outcomes),
            "items": {k: counts.get(k, 0) for k in (*TIMELINE_KINDS, "terror", "map_read", "checkpoint")},
            "agreement": agreement,
            "sessions_with_ocr": sum(1 for e in evals if e.get("ocr")),
        }

    # ------------------------------------------------------------------ evaluate
    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {
            "trials": float(knowledge.get("trials", 0)),
            "map_read_rate": float(knowledge.get("map_read_rate", 0.0)),
        }
        for kind, a in knowledge.get("agreement", {}).items():
            if a.get("manual"):
                out[f"{kind}_recall"] = round(a["matched"] / a["manual"], 3)
            if a.get("detected"):
                out[f"{kind}_precision"] = round(1.0 - a["unmatched_detections"] / a["detected"], 3)
        evals = [e for e in evidence if e.get("kind") == "eval" and e.get("gen_reads")]
        reads = sum(int(e["gen_reads"]) for e in evals)
        if reads:
            out["gen_counter_readable"] = round(1.0 - sum(int(e["gen_unreadable"]) for e in evals) / reads, 3)
        return out

    # ------------------------------------------------------------------ player-facing
    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        n = int(knowledge.get("trials", 0))
        if not n:
            return []
        maps = len(knowledge.get("maps", {}))
        plural = "s" if n != 1 else ""
        lines = [f"Followed {n} trial{plural} on screen, recognised the map in {knowledge.get('trials_with_map', 0)}"]
        if maps:
            lines.append(
                f"Knows how {maps} map title{'s' if maps != 1 else ''} look{'s' if maps == 1 else ''} on your screen"
            )
        items = knowledge.get("items", {})
        if items.get("interaction"):
            lines.append(f"Saw {items['interaction']} actions (repairs, heals, unhooks) from the action labels")
        return lines

    def level(self, knowledge: dict[str, Any]) -> float:
        n = int(knowledge.get("trials", 0))
        return min(1.0, n / 10.0) * (0.5 + 0.5 * float(knowledge.get("map_read_rate", 0.0)))


LEARNERS = [TrialTimelineLearner()]
