"""Reference learner: how much has been recorded and played. Needs no media, so it also documents
the minimal shape of a learner (see ../learner.py for the contract)."""

from __future__ import annotations

from typing import Any

from ..learner import LearnerContext
from ..session import SessionData


class SessionsLearner:
    name = "sessions"
    version = 1
    requires: tuple[str, ...] = ()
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
