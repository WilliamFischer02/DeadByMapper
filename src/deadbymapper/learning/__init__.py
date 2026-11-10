"""Learn mode: turn the player's own recorded sessions into knowledge that makes the app more accurate.

    recorded session (events + picture + sound)      recordings/<stamp>/        large, pruned after digest
        -> evidence   (small labelled slivers)        knowledge/evidence/...     kept forever, per session
        -> knowledge  (aggregated models)             knowledge/<section>.json   what the live app loads

Every stage is a pure function of the stage before it, so knowledge can be rebuilt from the evidence
at any time (a better algorithm re-learns from everything ever played). docs/LEARNING.md.
"""

from .learner import Learner, LearnerContext
from .session import SessionData, Trial
from .store import KnowledgeStore
from .view import LearnView

__all__ = ["KnowledgeStore", "LearnView", "Learner", "LearnerContext", "SessionData", "Trial"]
