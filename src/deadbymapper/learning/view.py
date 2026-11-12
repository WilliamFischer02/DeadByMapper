"""Immutable snapshot of learn mode for the UI (part of ``AppSnapshot``)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LearnTopic:
    """One thing the app has learned, in player-facing words."""

    key: str  # learner / knowledge section name
    title: str  # e.g. "Generator sounds"
    detail: str  # e.g. "14 examples from 4 trials"
    level: float = 0.0  # 0..1 how well-established this knowledge is (drives a meter, never shown as a number)
    trend: float = 0.0  # change of ``level`` contributed by the most recent digest (0 = unchanged)


@dataclass(frozen=True, slots=True)
class LearnView:
    enabled: bool = False  # learn mode is on (sessions are recorded with picture + sound)
    recording: bool = False  # media is being written right now
    paused: str = ""  # why nothing is recorded although learn mode is on: "" | "disk" (too little free space)
    free_gb: float = 0.0  # with paused == "disk": what the drive has left ...
    need_gb: float = 0.0  # ... and the floor below which learn mode does not write
    session: str = ""  # current session folder name
    recorded_min: float = 0.0  # minutes of video in the current session
    media_gb: float = 0.0  # raw media currently on disk (pruned automatically after digestion)
    sessions_digested: int = 0
    sessions_pending: int = 0
    trials_learned: int = 0
    digest_state: str = "idle"  # "idle" | "waiting" (trial in progress) | "digesting" | "error"
    digest_detail: str = ""  # one line: what is being digested / what went wrong
    topics: tuple[LearnTopic, ...] = ()
    last_gain: tuple[str, ...] = ()  # player-facing lines from the most recent digest ("+2 generator spots ...")
