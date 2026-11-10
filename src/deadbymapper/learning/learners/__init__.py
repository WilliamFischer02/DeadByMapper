"""Registry of learners. Each lane adds its learners to ``all_learners`` (order does not matter;
``requires`` decides the extraction order).

| learner | lane | learns |
|---|---|---|
| ``sessions`` | lead | play time and trial counts (also the framework's reference learner) |
"""

from __future__ import annotations

from ..learner import Learner
from .sessions import SessionsLearner


def all_learners() -> list[Learner]:
    return [SessionsLearner()]
