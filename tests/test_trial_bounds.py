"""The offline pipeline and the live state machine end a trial on the same screens (m14/integrity, item 3).

The pipeline ended a trial on tally / lobby only; the state machine also on a loading screen. With the
scoreboard and the lobby both missed, the pipeline ran the first trial on through the second one's loading
screen, so the second trial never "began" there and got no map-title window. The opposite fault is as bad:
one misread loading frame must never end a running trial."""

from __future__ import annotations

import numpy as np
import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import GameProcessChanged, MatchState, MatchStateChanged
from deadbymapper.perception.ocr import NullOcr
from deadbymapper.perception.pipeline import PerceptionPipeline
from deadbymapper.perception.state_classifier import ScreenReading
from deadbymapper.perception.state_machine import AGREE, MatchStateMachine
from deadbymapper.world.map_registry import MapRegistry

S = 1_000_000_000  # one read per second


def _sm_spans(labels: list[str]) -> list[tuple[int, int]]:
    bus = EventBus(synchronous=True)
    sm = MatchStateMachine(ManualClock())
    sm.attach(bus)
    spans: list[list[int]] = []
    bus.subscribe(
        MatchStateChanged,
        lambda e: (
            spans.append([e.ts_ns, -1])
            if e.state == MatchState.IN_MATCH
            else (spans[-1].__setitem__(1, e.ts_ns) if spans and spans[-1][1] < 0 else None)
        ),
    )
    bus.publish(GameProcessChanged(ts_ns=0, running=True))
    for i, label in enumerate(labels):
        bus.publish(ScreenReading(ts_ns=(i + 1) * S, label=label, confidence=0.9).to_event())
    return [(a, b) for a, b in spans]


def _pipeline_spans(labels: list[str]) -> list[tuple[int, int]]:
    p = PerceptionPipeline(MapRegistry.load(), NullOcr(), heart_enabled=False, flow_enabled=False)
    queue = iter(labels)
    p.classifier.read = lambda img, ts, gray=None: ScreenReading(ts_ns=ts, label=next(queue), confidence=0.9)
    img = np.zeros((360, 640, 3), np.uint8)
    spans: list[list[int]] = []
    for i in range(len(labels)):
        ts = (i + 1) * S
        before = p.in_trial
        p.process(img, ts)
        if p.in_trial and not before:
            spans.append([p.trial_start_ns, -1])
        elif before and not p.in_trial:
            spans[-1][1] = ts
    return [(a, b) for a, b in spans]


def _same(sm: list[tuple[int, int]], pl: list[tuple[int, int]]) -> None:
    """Same trials; the state machine starts on the AGREE-th HUD read, the pipeline on the first; a trial that
    ends on a loading screen ends on the same read in both."""
    assert len(sm) == len(pl), (sm, pl)
    for (a, b), (c, d) in zip(sm, pl, strict=True):
        assert 0 <= a - c <= (AGREE - 1) * S, (sm, pl)
        assert b == d, (sm, pl)


TRIAL = ["intro"] * 5 + ["in_match"] * 60


@pytest.mark.parametrize(
    "labels",
    [
        # scoreboard and lobby both missed: trial, loading screen, the next trial
        ["menu"] * 3 + ["loading"] * 5 + TRIAL + ["loading"] * 6 + TRIAL + ["loading"] * 4,
        # one misread loading frame in a trial (and a short Esc menu) end nothing
        ["loading"] * 4
        + TRIAL[:30]
        + ["loading"]
        + ["in_match"] * 5
        + ["menu"] * 3
        + ["loading", "loading"]
        + ["in_match"] * 20
        + ["loading", "unknown", "loading", "in_match"]
        + TRIAL[30:]
        + ["loading"] * 3,
    ],
    ids=["tally-and-lobby-missed", "misread-loading-frames"],
)
def test_pipeline_and_state_machine_end_trials_on_the_same_screens(labels):
    sm, pl = _sm_spans(labels), _pipeline_spans(labels)
    _same(sm, pl)


def test_the_second_trial_gets_its_own_title_window():
    labels = ["loading"] * 5 + TRIAL + ["loading"] * 6 + TRIAL + ["loading"] * 4
    pl = _pipeline_spans(labels)
    assert len(pl) == 2
    second_intro = (5 + len(TRIAL) + 6 + 1) * S
    assert pl[1][0] == second_intro  # began on the second trial's intro (its title is read from there)
