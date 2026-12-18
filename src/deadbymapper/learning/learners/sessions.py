"""Reference learner: how much has been recorded and played. Needs no media, so it also documents
the minimal shape of a learner (see ../learner.py for the contract)."""

from __future__ import annotations

from typing import Any

from ..learner import LearnerContext
from ..session import SessionData


class SessionsLearner:
    name = "sessions"
    title = "Play time"
    version = 2  # 2: trials come from the screen timeline when it exists (what really happened)
    requires: tuple[str, ...] = ()
    uses: tuple[str, ...] = ("trial_timeline",)  # soft: read when present, run after it
    needs_media = False

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [
            {
                "kind": "session",
                "duration_s": round(session.duration_s, 1),
                "has_video": session.has_video,
                "has_audio": session.has_audio,
                "events": len(session.events),
            }
        ]
        # The timeline re-derives trials from the recorded picture; the recorded match states are only
        # what the app believed live (older builds believed nothing without a manual Start).
        # Numbered like every other learner numbers them (trial_tracks, the rejected trials: ``rejected.Sieve`` matches
        # items by number): the timeline item's own index, else its place in the timeline - never a count of its own,
        # which shifted after a merged pair (checked on the owner's evidence 2026-12-17: 78 of 78 sessions agreed).
        seen = [
            {**t, "index": int(t.get("index", pos))}
            for pos, t in enumerate(ctx.evidence_of("trial_timeline"))
            if t.get("kind") == "trial" and "start_ns" in t
        ]
        if seen:
            trials: list[dict[str, Any]] = []
            for t in sorted(seen, key=lambda t: int(t["start_ns"])):
                # a detected trial and a manual label of the same trial overlap: one trial, not two
                if trials and int(t["start_ns"]) < int(trials[-1].get("end_ns", trials[-1]["start_ns"])):
                    if not trials[-1].get("map_id") and t.get("map_id"):
                        trials[-1] = {**trials[-1], "map_id": t["map_id"]}
                    continue
                trials.append(t)
            for t in trials:
                items.append(
                    {
                        "kind": "trial",
                        "index": t["index"],
                        "duration_s": round((int(t.get("end_ns", t["start_ns"])) - int(t["start_ns"])) / 1e9, 1),
                        "map_id": t.get("map_id"),
                        "outcome": t.get("outcome", ""),
                    }
                )
            return items
        for t in session.trials:
            items.append(
                {
                    "kind": "trial",
                    "index": t.index,
                    "duration_s": round(t.duration_s, 1),
                    "map_id": t.map_id,
                    "outcome": t.outcome,
                }
            )
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        sessions = [e for e in evidence if e.get("kind") == "session"]
        trials = [e for e in evidence if e.get("kind") == "trial"]
        by_map: dict[str, int] = {}
        for t in trials:
            if t.get("map_id"):
                by_map[t["map_id"]] = by_map.get(t["map_id"], 0) + 1
        return {
            "sessions": len(sessions),
            "recorded_s": round(sum(float(s.get("duration_s", 0.0)) for s in sessions), 1),
            "trials": len(trials),
            "trial_s": round(sum(float(t.get("duration_s", 0.0)) for t in trials), 1),
            "trials_by_map": dict(sorted(by_map.items())),
        }

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {"sessions": float(knowledge.get("sessions", 0)), "trials": float(knowledge.get("trials", 0))}

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        if not knowledge.get("sessions"):
            return []
        minutes = float(knowledge.get("recorded_s", 0.0)) / 60.0
        trials = int(knowledge.get("trials", 0))
        maps = len(knowledge.get("trials_by_map", {}))
        line = f"{knowledge['sessions']} sessions, {minutes:.0f} min recorded"
        if trials:
            line += f", {trials} trials" + (f" on {maps} maps" if maps else "")
        return [line]


LEARNERS = [SessionsLearner()]
