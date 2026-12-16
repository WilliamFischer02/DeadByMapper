"""Turn-rate prior (input/turn_prior.py): which deg/count a trial starts with, and how sure it is."""

from __future__ import annotations

import math
import time

import pytest

from deadbymapper.input import turn_prior as tp

# This PC (2026-12-14): slider 50, FOV 87, no Input.ini, 60 fps cap - and no knowledge folder.
THIS_PC = {
    "SurvivorMouseSensitivity": "50",
    "FieldOfView": "87",
    "FPSLimitMode": "60",
    "FrameRateLimit": "60.000000",
    "bUseVSync": "True",
    "ini.GameUserSettings": "present",
    "ini.Input": "absent",
}
OLD_KEY_95 = "SurvivorMouseSensitivity=50|FieldOfView=95"  # mouse_yaw v1-v5 key
OLD_KEY_87 = "SurvivorMouseSensitivity=50|FieldOfView=87"


def _entry(dpc: float, rel: float, *, settled: bool = False, trials: int = 3) -> dict:
    return {"deg_per_count": dpc, "rel_sigma": rel, "sigma": dpc * rel, "usable": True, "settled": settled,
            "trials": trials}  # fmt: skip


@pytest.fixture(scope="module")
def seed() -> dict:
    s = tp.load_seed()
    assert s is not None
    return s


# --------------------------------------------------------------------------- settings key
def test_settings_key_gains_smoothing_and_frame_cap():
    assert tp.settings_key(THIS_PC) == (
        "SurvivorMouseSensitivity=50|FieldOfView=87|MouseSmoothing=default|FrameRateCap=60"
    )
    # a session recorded before round 4: Input.ini never looked at, frame cap from FPSLimitMode only
    old = {"SurvivorMouseSensitivity": "50", "FieldOfView": "95", "FPSLimitMode": "60"}
    assert tp.settings_key(old).endswith("MouseSmoothing=?|FrameRateCap=60")
    assert tp.settings_key({}) == "SurvivorMouseSensitivity=?|FieldOfView=?|MouseSmoothing=?|FrameRateCap=?"
    assert tp.mouse_smoothing({"bEnableMouseSmoothing": "False", "ini.Input": "present"}) == "off"
    assert tp.mouse_smoothing({"bEnableMouseSmoothing": "True"}) == "on"
    assert tp.mouse_smoothing({"ini.Input": "unreadable"}) == "?"
    assert tp.frame_cap({"FrameRateLimit": "0.000000"}) == "none"
    assert tp.frame_cap({"FrameRateLimit": "144.000000", "FPSLimitMode": "60"}) == "144"


def test_old_keys_parse_with_unknown_regime_fields():
    assert tp.parse_key(OLD_KEY_95) == {
        "SurvivorMouseSensitivity": "50",
        "FieldOfView": "95",
        "MouseSmoothing": "?",
        "FrameRateCap": "?",
    }
    assert tp.parse_key("a") is None and tp.parse_key("") is None and tp.parse_key("x=1") is None


def test_mirrored_constants_agree_with_the_learner():
    from deadbymapper.learning.learners import mouse_yaw as my

    assert tp.DPC_PLAUSIBLE == my.DPC_PLAUSIBLE
    assert tp.MAX_REL_SIGMA_USABLE == my.MAX_REL_SIGMA_USABLE
    assert tp.MAX_REL_SIGMA_CAPPABLE == my.MAX_REL_SIGMA_CAPPABLE
    assert my.settings_key(THIS_PC) == tp.settings_key(THIS_PC)
    assert my.SETTINGS_KEYS == ("SurvivorMouseSensitivity", "FieldOfView")


# --------------------------------------------------------------------------- the four cases
def test_a_learned_entry_for_these_settings_wins(seed):
    by = {tp.settings_key(THIS_PC): _entry(0.112, 0.05, settled=True, trials=4)}
    p = tp.select_prior(by, THIS_PC, seed)
    assert p.source == "learned" and p.deg_per_count == pytest.approx(0.112)
    assert p.rel_sigma == pytest.approx(0.05) and p.settled and p.trials == 4 and not p.capped
    # even a wider learned value beats the seed: it is the player's own measurement for these settings
    by = {tp.settings_key(THIS_PC): _entry(0.112, 0.2)}
    assert tp.select_prior(by, THIS_PC, seed).source == "learned"


def test_old_key_evidence_is_still_found_as_unknown_smoothing_and_cap(seed):
    by = {OLD_KEY_87: _entry(0.105, 0.06, settled=True)}
    p = tp.select_prior(by, THIS_PC, seed)
    assert p.source == "learned" and p.deg_per_count == pytest.approx(0.105)
    # frame cap "?" -> 60 costs half of CAP_CHANGE_REL; "?" -> game-default smoothing costs nothing
    assert p.rel_sigma == pytest.approx(math.hypot(0.06, 0.5 * tp.CAP_CHANGE_REL))
    assert p.settled and "frame cap ? -> 60" in p.detail
    assert tp.find_learned_entry(by, THIS_PC) == (OLD_KEY_87, by[OLD_KEY_87])
    # other primary settings are never "learned for these settings"
    assert tp.find_learned_entry({OLD_KEY_95: _entry(0.109, 0.074)}, THIS_PC) is None


def test_old_key_evidence_aggregates_and_is_found_by_the_learner(tmp_path):
    from deadbymapper.learning.learners import mouse_yaw as my
    from deadbymapper.learning.store import KnowledgeStore

    items = [
        {"kind": "yaw_estimate", "settings": OLD_KEY_87, "closure_deg_per_count": v, "closure_sigma": 0.001,
         "camera_owner_known": True, "deg_per_count": v, "_session": f"s{i}", "trial": 0}
        for i, v in enumerate((0.104, 0.106, 0.105))
    ]  # fmt: skip
    knowledge = my.aggregate_yaw(items)
    assert list(knowledge["by_settings"]) == [OLD_KEY_87]  # old evidence keeps its own key (nothing orphaned)
    store = KnowledgeStore(tmp_path / "k")
    store.write_section("mouse_yaw", knowledge)
    got = my.learned_yaw(store, THIS_PC)
    assert got is not None and got[0] == pytest.approx(0.105, rel=0.02)
    assert my.learned_yaw(store, {**THIS_PC, "FieldOfView": "95"}) is None


def test_a_fov_change_is_carried_with_both_hypotheses_inside_the_sigma(seed):
    # the owner's knowledge at FOV 95 (an old key), this PC at FOV 87
    by = {OLD_KEY_95: _entry(0.109, 0.074, settled=True, trials=3)}
    p = tp.select_prior(by, THIS_PC, seed)
    assert p.source == "carried" and not p.settled and p.trials == 3
    scaled, unscaled = 0.109 * 87 / 95, 0.109  # FOV scaling on / off (or the key is not the survivor's)
    assert scaled < p.deg_per_count < unscaled
    assert p.deg_per_count == pytest.approx(0.109 * (87 / 95) ** (1 / 3))  # weight 1/3 on "scales"
    for v in (scaled, unscaled):
        assert abs(math.log(v / p.deg_per_count)) < p.rel_sigma  # both inside one sigma
    assert 0.21 < p.rel_sigma < 0.23 and "FOV 95 -> 87" in p.detail
    # the first real test of this transfer: the laptop measured 0.132 where 0.1056 +- 8 % was carried
    # (2.7 sigma). With the measured miss in the sigma the truth is about one sigma away, not three.
    assert abs(math.log(0.1324 / p.deg_per_count)) < 1.1 * p.rel_sigma
    assert p.rel_sigma < tp.MAX_REL_SIGMA_USABLE and not p.capped  # still a value the localizer gets
    # carried beats the seed here (same numbers, the seed adds its own transfer sigma)
    assert tp.select_prior(by, THIS_PC, seed).source == "carried"


def test_this_pc_with_no_knowledge_starts_from_the_seed_not_the_placeholder(seed):
    p = tp.select_prior({}, THIS_PC, seed)
    assert p.source == "seed" and p.deg_per_count is not None
    assert p.deg_per_count == pytest.approx(0.1058, abs=0.0005)
    assert 0.21 <= p.rel_sigma <= 0.23, p.rel_sigma  # the model's 9-10 % and the one measured miss (20 %)
    assert abs(math.log(0.0998 / p.deg_per_count)) < p.rel_sigma  # "FOV scaling on" covered
    assert abs(math.log(0.109 / p.deg_per_count)) < p.rel_sigma  # "off / not the survivor's key" covered
    assert not p.settled and p.trials == 0 and not p.capped
    assert p.deg_per_count / 0.04 > 2.5  # the placeholder would have been 2.6x off
    # at the seed's own settings the seed is used as measured, plus its transfer sigma (and the cap "?")
    at95 = tp.select_prior({}, {**THIS_PC, "FieldOfView": "95"}, seed)
    assert at95.deg_per_count == pytest.approx(0.10892)
    assert at95.rel_sigma == pytest.approx(math.sqrt(0.074**2 + 0.04**2 + (0.5 * tp.CAP_CHANGE_REL) ** 2))


def test_nothing_known_is_the_placeholder(seed):
    assert tp.select_prior({}, {}, seed) == tp.PLACEHOLDER  # no config file: slider unknown
    assert tp.select_prior({}, THIS_PC, None) == tp.PLACEHOLDER  # no seed shipped
    assert tp.select_prior({}, {**THIS_PC, "FieldOfView": "?"}, seed).source == "placeholder"  # FOV unread
    assert tp.select_prior({}, {**THIS_PC, "SurvivorMouseSensitivity": "0"}, seed).source == "placeholder"
    far = tp.select_prior({}, {**THIS_PC, "SurvivorMouseSensitivity": "2"}, seed)
    assert far.source == "seed" and far.capped and far.rel_sigma_raw > 0.8  # 25x away: a wide value at the cap
    # 50x away is past what may be handed out at all (MAX_REL_SIGMA_CAPPABLE)
    assert tp.select_prior({}, {**THIS_PC, "SurvivorMouseSensitivity": "1"}, seed).source == "placeholder"
    assert tp.PLACEHOLDER.deg_per_count is None and tp.PLACEHOLDER.source == "placeholder"


def test_a_slider_change_is_scaled_linearly_and_widened(seed):
    p = tp.select_prior({}, {**THIS_PC, "SurvivorMouseSensitivity": "60", "FieldOfView": "95"}, seed)
    r = math.log(60 / 50)
    assert p.source == "seed" and "unverified" in p.detail
    assert p.deg_per_count == pytest.approx(0.10892 * 60 / 50)  # proportional (one outside source says so)
    assert p.rel_sigma_raw == pytest.approx(
        math.sqrt(0.074**2 + 0.04**2 + (0.5 * tp.CAP_CHANGE_REL) ** 2 + (tp.SLIDER_SPREAD * r) ** 2)
    )
    assert p.rel_sigma_raw > math.sqrt(0.074**2 + 0.04**2 + (0.5 * tp.CAP_CHANGE_REL) ** 2)  # widened
    # the outside source's own number (3344 counts per turn at 50, linear) lands inside one sigma at 60
    theirs = 360.0 / (3344 * 50 / 60)
    assert abs(math.log(theirs / p.deg_per_count)) < p.rel_sigma
    big = tp.select_prior({}, {**THIS_PC, "SurvivorMouseSensitivity": "10", "FieldOfView": "95"}, seed)
    assert big.capped and big.rel_sigma == tp.MAX_REL_SIGMA_USABLE and big.rel_sigma_raw > 0.25


def test_smoothing_and_frame_cap_changes_cost_sigma():
    base = tp.regime(THIS_PC)
    t = tp.transfer({**base, "MouseSmoothing": "on"}, {**base, "MouseSmoothing": "off"})
    assert t is not None and t.var == pytest.approx(tp.SMOOTHING_CHANGE_REL**2) and not t.only_unknown
    t = tp.transfer({**base, "MouseSmoothing": "default"}, {**base, "MouseSmoothing": "off"})
    assert t is not None and t.var == pytest.approx((0.5 * tp.SMOOTHING_CHANGE_REL) ** 2) and not t.only_unknown
    t = tp.transfer({**base, "MouseSmoothing": "?"}, base)
    assert t is not None and t.var == 0.0 and t.only_unknown
    t = tp.transfer({**base, "FrameRateCap": "120"}, base)
    assert t is not None and t.var == pytest.approx(tp.CAP_CHANGE_REL**2)
    assert tp.transfer({**base, "FrameRateCap": "60.0"}, base).var == 0.0  # type: ignore[union-attr]
    assert tp.transfer({**base, "FieldOfView": "?"}, base) is None  # unknown on one side only


def test_the_tightest_transfer_wins_between_carried_and_seed(seed):
    # a learned value at slider 5 is far from this PC's 50; the seed (slider 50, another setup) is closer
    by = {"SurvivorMouseSensitivity=5|FieldOfView=87|MouseSmoothing=default|FrameRateCap=60": _entry(0.0106, 0.05)}
    p = tp.select_prior(by, THIS_PC, seed)
    assert p.source == "seed"
    # the player's own measurement on THIS setup at slider 80 beats a seed from another setup (since the
    # first real carry between setups missed by 25 %: OTHER_SETUP_REL)
    by = {"SurvivorMouseSensitivity=80|FieldOfView=87|MouseSmoothing=default|FrameRateCap=60": _entry(0.17, 0.05)}
    p = tp.select_prior(by, THIS_PC, seed)
    assert p.source == "carried" and p.deg_per_count == pytest.approx(0.17 * 50 / 80)
    # an unusable or implausible entry is never a candidate
    bad = {tp.settings_key(THIS_PC): {**_entry(0.11, 0.05), "usable": False},
           "SurvivorMouseSensitivity=50|FieldOfView=87": {**_entry(-0.01, 0.05)}}  # fmt: skip
    assert tp.select_prior(bad, THIS_PC, seed).source == "seed"


def test_the_shipped_seed_is_labelled_honestly(seed):
    assert seed["verified"] is False and seed["calibrated"] is False
    assert seed["settings"]["SurvivorMouseSensitivity"] == "50" and seed["settings"]["FieldOfView"] == "95"
    assert seed["deg_per_count"] == pytest.approx(0.109, abs=0.001) and seed["rel_sigma"] == pytest.approx(0.074)
    text = (seed["_source"] + seed["_caveats"]).lower()
    assert "unverified" in text and "fieldofview" in text and "killer" in text


def test_a_broken_seed_file_is_no_seed(tmp_path):
    p = tmp_path / "seed.json"
    p.write_text('{"deg_per_count": -1, "rel_sigma": 0.07, "settings": {}}', encoding="utf-8")
    assert tp.load_seed(p) is None
    p.write_text("not json", encoding="utf-8")
    assert tp.load_seed(p) is None
    assert tp.load_seed(tmp_path / "missing.json") is None


# --------------------------------------------------------------------------- the app
def _wait_for(pred, timeout_s: float = 5.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_the_app_starts_this_pc_from_the_seed_and_follows_a_settings_change(monkeypatch):
    from deadbymapper import app as app_mod
    from deadbymapper.app import App
    from deadbymapper.config.settings import Settings
    from deadbymapper.core.events import GameSettingsObserved
    from deadbymapper.gamelink import game_config

    monkeypatch.setattr(game_config, "read_perception_settings", lambda *a, **k: dict(THIS_PC))
    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    app = App("live", Settings())
    cal = app.snapshot().calibration
    assert cal.source == "seed" and cal.rel_sigma is not None and 0.21 <= cal.rel_sigma <= 0.23
    assert app.localizer.dpc == pytest.approx(0.1058, abs=0.0005)
    assert cal.game_fov == "87" and cal.game_smoothing == "default" and cal.game_frame_cap == "60"
    assert "FOV 95 -> 87" in cal.detail and cal.from_key.startswith("SurvivorMouseSensitivity=50|FieldOfView=95")
    assert app.snapshot().calibrated is False  # a seed steers, but it is not a calibration of this setup
    app.start()
    try:
        # the player sets FOV 95 in the game between trials: the watcher's event moves the turn rate now
        values = {**THIS_PC, "FieldOfView": "95"}
        app.bus.publish(GameSettingsObserved(ts_ns=app.clock.now_ns(), values=values, changed=("FieldOfView",)))
        assert _wait_for(lambda: app.snapshot().calibration.game_fov == "95")
        assert app.localizer.dpc == pytest.approx(0.10892)
        # a change of a key that cannot move the turn rate does not re-apply anything
        before = app.snapshot().calibration
        app.bus.publish(
            GameSettingsObserved(
                ts_ns=app.clock.now_ns(), values={**values, "HudScaleFactor": "90"}, changed=("HudScaleFactor",)
            )
        )
        time.sleep(0.2)
        assert app.snapshot().calibration is before
        # the latest settings are part of a new session's context (a recording stands alone)
        written: list = []

        class _Rec:
            def write(self, e) -> None:
                written.append(e)

        app.learning.write_session_context(_Rec())  # type: ignore[arg-type]
        got = [e for e in written if isinstance(e, GameSettingsObserved)]
        assert got and got[0].values["HudScaleFactor"] == "90"
    finally:
        app.stop()


def test_a_typed_turn_rate_still_wins(monkeypatch):
    from deadbymapper import app as app_mod
    from deadbymapper.app import App
    from deadbymapper.config.settings import Settings
    from deadbymapper.gamelink import game_config

    monkeypatch.setattr(game_config, "read_perception_settings", lambda *a, **k: dict(THIS_PC))
    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    s = Settings()
    s.input.survivor_deg_per_count = 0.05
    app = App("live", s)
    cal = app.snapshot().calibration
    assert cal.source == "settings" and app.localizer.dpc == 0.05 and cal.rel_sigma is None
    assert app.snapshot().calibrated is True


def test_old_and_new_key_trials_are_combined_not_split():
    """Review 8: the round-4 key has four fields; trials filed under the old two-field key and trials
    filed under the new one are the same settings as far as anybody knows and must be pooled."""
    from deadbymapper.learning.learners import mouse_yaw as my

    new_key = tp.settings_key(THIS_PC)
    assert new_key != OLD_KEY_87 and my._pools_into(OLD_KEY_87, new_key)
    assert not my._pools_into(new_key, OLD_KEY_87)  # one way: the old key never collects known regimes
    assert not my._pools_into(OLD_KEY_95, new_key)  # a known difference (FOV) is carried, never pooled

    def item(key: str, v: float, i: int) -> dict:
        return {"kind": "yaw_estimate", "settings": key, "closure_deg_per_count": v, "closure_sigma": 0.001,
                "camera_owner_known": True, "deg_per_count": v, "_session": f"s{i}", "trial": 0}  # fmt: skip

    old = [item(OLD_KEY_87, v, i) for i, v in enumerate((0.104, 0.106))]
    new = [item(new_key, v, 10 + i) for i, v in enumerate((0.105, 0.107))]
    both = my.aggregate_yaw(old + new)["by_settings"]
    alone = my.aggregate_yaw(new)["by_settings"]
    assert set(both) == {OLD_KEY_87, new_key}
    assert both[new_key]["trials"] == 4 and alone[new_key]["trials"] == 2 and both[OLD_KEY_87]["trials"] == 2
    assert both[new_key]["deg_per_count"] == pytest.approx(0.1055, rel=0.01)
    assert both[new_key]["rel_sigma"] <= alone[new_key]["rel_sigma"]
    # another frame cap is a KNOWN difference between two new keys: not pooled
    other = tp.settings_key({**THIS_PC, "FPSLimitMode": "30", "FrameRateLimit": "30.000000"})
    assert other != new_key and not my._pools_into(other, new_key)


def test_the_learned_entry_is_the_tightest_not_merely_the_exact_one():
    new_key = tp.settings_key(THIS_PC)
    by = {new_key: _entry(0.110, 0.09, trials=1), OLD_KEY_87: _entry(0.105, 0.03, trials=3)}
    key, entry = tp.find_learned_entry(by, THIS_PC)
    assert key == OLD_KEY_87 and entry["trials"] == 3
    by[new_key] = _entry(0.106, 0.02, trials=5)
    assert tp.find_learned_entry(by, THIS_PC)[0] == new_key


def test_two_known_regimes_never_meet_through_an_old_key():
    """Review 8b: frame cap 60 (A, two scattered trials) and 120 (B, six tight trials near another value)
    plus one old two-field trial. The old key must not pool both and then be handed out for A."""
    from deadbymapper.learning.learners import mouse_yaw as my

    key_a = tp.settings_key(THIS_PC)
    key_b = tp.settings_key({**THIS_PC, "FPSLimitMode": "120", "FrameRateLimit": "120.000000"})
    assert key_a != key_b

    def item(key: str, v: float, i: int) -> dict:
        return {"kind": "yaw_estimate", "settings": key, "closure_deg_per_count": v, "closure_sigma": 0.001,
                "camera_owner_known": True, "deg_per_count": v, "_session": f"s{i}", "trial": 0}  # fmt: skip

    ev = [item(key_a, 0.103, 0), item(key_a, 0.113, 1), item(OLD_KEY_87, 0.108, 2)]
    ev += [item(key_b, 0.104 + 0.0002 * i, 10 + i) for i in range(6)]
    by = my.aggregate_yaw(ev)["by_settings"]
    assert by[OLD_KEY_87]["trials"] == 1 and by[key_a]["trials"] == 3 and by[key_b]["trials"] == 7
    found = tp.find_learned_entry(by, THIS_PC)
    assert found is not None and found[0] in (key_a, OLD_KEY_87)
    assert 0.106 < found[1]["deg_per_count"] < 0.110  # A's own trials (and the old one), not B's 0.104


def test_this_pcs_pointer_speed_is_recorded_as_evidence_and_scales_nothing(monkeypatch):
    """The laptop turns 22 % more per raw count than the desktop and nobody knows why. The pointer speed
    is written into the session meta of both PCs so the question answers itself - and used by nothing."""
    import sys

    from deadbymapper.app import App
    from deadbymapper.config.settings import Settings
    from deadbymapper.input import os_pointer

    got = os_pointer.read_pointer_settings()
    if sys.platform == "win32":
        assert 1 <= int(got["speed"]) <= 20 and got.get("enhance_precision", "off") in ("on", "off")
    else:
        assert got == {}
    assert os_pointer.SPEED_FACTOR[10] == 1.0 and os_pointer.SPEED_FACTOR[8] == 0.75
    monkeypatch.setattr(os_pointer, "read_pointer_settings", lambda: {"speed": "8", "enhance_precision": "off"})
    monkeypatch.setattr(App, "_build_live", lambda self: None)
    app = App("live", Settings())
    assert app.learning.session_meta()["os_pointer"] == {"speed": "8", "enhance_precision": "off"}
    assert "os_pointer" not in tp.KEY_FIELDS and "speed" not in tp.KEY_FIELDS  # not part of any settings key
    monkeypatch.setattr(os_pointer, "read_pointer_settings", dict)
    assert "os_pointer" not in app.learning.session_meta()
