"""The simulator's measured flow-gate imitation (Realism.flow_model) reproduces the rates it was calibrated to."""

from __future__ import annotations

import numpy as np
import pytest

from deadbymapper.sim.simulator import REALISM_OPT_IN, FlowImitation, Realism


@pytest.mark.parametrize(("model", "miss", "false"), [("old", 0.061, 0.289), ("new", 0.008, 0.445)])
def test_flow_imitation_rates(model: str, miss: float, false: float) -> None:
    f = FlowImitation(model, np.random.default_rng(3))
    dt = 1 / 15
    # long steady stretches (the lag of "new" only matters at the switches)
    mv = [f.step(True, dt) for _ in range(30000)]
    st = [f.step(False, dt) for _ in range(30000)]
    m, s = np.array(mv[300:]), np.array(st[300:])
    assert abs(float((m < 0.35).mean()) - miss) < 0.01
    assert abs(float((s >= 0.35).mean()) - false) < 0.03


def test_new_model_lags_and_switch_is_opt_in() -> None:
    f = FlowImitation("new", np.random.default_rng(1))
    f.sigma = 0.0  # mean only
    for _ in range(60):
        f.step(False, 1 / 15)
    p = [f.step(True, 1 / 15) for _ in range(15)]
    assert p[0] < 0.5 < p[-1]  # tau 0.4 s: not there at once, there within a second
    assert {"flow-old", "flow-new"} <= REALISM_OPT_IN
    assert Realism.from_names(None).flow_model == ""  # "all switches" leaves the ideal flow
