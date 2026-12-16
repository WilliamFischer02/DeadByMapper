"""One turn-rate lookup and one placeholder constant (m14/integrity, item 5).

``layout_learning.trial_data_from_track`` looked the learned rate up by the EXACT settings key, while the app
and ``trial_tracks`` go through ``turn_prior.find_learned_entry`` (an older key that recorded less counts, the
tightest usable entry wins, implausible rates are refused). The same route got two different rates."""

from __future__ import annotations

import pytest

from deadbymapper.input import turn_prior as tp
from deadbymapper.localization import layout_learning, localizer

GS = {"SurvivorMouseSensitivity": "50", "FieldOfView": "95", "FPSLimitMode": "60"}
FULL_KEY = tp.settings_key(GS)
OLD_KEY = "SurvivorMouseSensitivity=50|FieldOfView=95"  # an older entry that did not record smoothing / cap


def _track(settings: str, **extra) -> dict:
    return {
        "samples": {"t_ms": [0, 50, 100], "yaw": [0, 10, 20], "keys": [0, 1, 1]},
        "settings": settings,
        "stops": [],
        "trial": 0,
        **extra,
    }


def _entry(dpc: float, rel: float = 0.07, usable: bool = True) -> dict:
    return {"usable": usable, "deg_per_count": dpc, "rel_sigma": rel, "trials": 5}


def test_routes_take_the_rate_the_app_takes():
    yaw = {"by_settings": {OLD_KEY: _entry(0.109)}}
    assert tp.find_learned_entry(yaw["by_settings"], GS) is not None  # what the app would use
    td = layout_learning.trial_data_from_track(_track(FULL_KEY, dpc_used=0.04, dpc_source="placeholder"), yaw)
    assert td is not None
    assert td.dpc == pytest.approx(0.109) and td.k_sigma == pytest.approx(0.07)


def test_an_implausible_learned_rate_is_refused_here_too():
    yaw = {"by_settings": {FULL_KEY: _entry(50.0)}}  # an impossible rate written by an older build
    td = layout_learning.trial_data_from_track(_track(FULL_KEY, dpc_used=0.1, dpc_source="learned"), yaw)
    assert td is not None and td.dpc == pytest.approx(0.1)


def test_the_fallback_is_the_localizers_placeholder(monkeypatch):
    monkeypatch.setattr(localizer, "UNCALIBRATED_DEG_PER_COUNT", 0.05)
    td = layout_learning.trial_data_from_track(_track("", dpc_used=None), {"by_settings": {}})
    assert td is not None and td.dpc == pytest.approx(0.05)


def test_trial_tracks_names_the_same_placeholder():
    from deadbymapper.learning.learners import trial_tracks

    assert trial_tracks.PLACEHOLDER_DPC == localizer.UNCALIBRATED_DEG_PER_COUNT
