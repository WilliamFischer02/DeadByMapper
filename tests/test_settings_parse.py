"""ONE parser each for the HUD scale and the field of view (m14/integrity, item 1).

Before, four places parsed ``HudScaleFactor`` / ``FieldOfView`` with four rules: ``HudScaleFactor=0`` gave
perception (live and offline) a HUD scale of 0 - every HUD region of zero area, every reader silent - while
the name mask clamped it to 0.5 (a NARROWER mask than the column at 100 %)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from deadbymapper.gamelink import game_config
from deadbymapper.gamelink.game_config import HUD_SCALES_POSSIBLE, field_of_view, hud_scale

BAD = ("0", "-50", "nan", "inf", "100000", "junk", "", None)


class _StopError(Exception):
    pass


def test_one_parser_each_returns_the_value_or_unknown():
    assert hud_scale({"HudScaleFactor": "100"}) == 1.0
    assert hud_scale({"HudScaleFactor": "85"}) == pytest.approx(0.85)
    assert field_of_view({"FieldOfView": "87"}) == 87.0
    assert hud_scale({}) is None and field_of_view({}) is None
    for raw in BAD:
        assert hud_scale({"HudScaleFactor": raw}) is None, raw
        assert field_of_view({"FieldOfView": raw}) is None, raw
    assert field_of_view({"FieldOfView": "10"}) is None and field_of_view({"FieldOfView": "500"}) is None
    assert HUD_SCALES_POSSIBLE[0] == 0.5 and HUD_SCALES_POSSIBLE[-1] == 1.5


def test_live_perception_never_gets_a_zero_hud_scale_and_says_it_assumes(monkeypatch):
    from deadbymapper import app as app_mod
    from deadbymapper.perception import service

    got = {}

    def fake_service(*_a, **kw):
        got.update(kw)
        raise _StopError

    monkeypatch.setattr(service, "PerceptionService", fake_service)
    app = app_mod.App.__new__(app_mod.App)
    app.capture = SimpleNamespace(mailbox=object())
    app._game_settings = {"HudScaleFactor": "0", "FieldOfView": "0"}
    app.settings = SimpleNamespace(
        capture=SimpleNamespace(perception_fps=10.0), audio=SimpleNamespace(use_visual_heart=True)
    )
    app.bus = app.clock = app.registry = app.keymap = None
    app._gate_models = lambda: []
    with pytest.raises(_StopError):
        app._build_perception()
    assert got["hud_scale"] == 1.0 and got["hfov_deg"] == 95.0
    assert "HUD scale" in got["settings_note"] and "100 %" in got["settings_note"]


def test_the_assumption_is_in_the_perception_health_detail(monkeypatch):
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.perception import service

    monkeypatch.setattr(service, "PerceptionPipeline", lambda *a, **k: object())
    bus = EventBus(synchronous=True)
    svc = service.PerceptionService(
        bus, ManualClock(), mailbox=None, registry=None, ocr_factory=lambda: SimpleNamespace(name="fake"),
        settings_note="HUD scale unusable ('0') - assuming 100 %",
    )  # fmt: skip
    svc._build()
    status, detail = svc._health_base
    assert status == "ok" and "assuming 100 %" in detail


def test_offline_timeline_never_gets_a_zero_hud_scale(monkeypatch):
    import numpy as np

    from deadbymapper.learning.learners import trial_timeline as tt
    from deadbymapper.perception import pipeline

    got = {}

    def fake_pipeline(*_a, **kw):
        got.update(kw)
        raise _StopError

    monkeypatch.setattr(pipeline, "PerceptionPipeline", fake_pipeline)
    monkeypatch.setattr(tt, "manual_labels", lambda *_a: [])
    learner = tt.TrialTimelineLearner()
    learner.ocr_factory = lambda: None
    session = SimpleNamespace(
        id="s1",
        has_video=True,
        read_frame=lambda _i: np.zeros((720, 1280, 3), np.uint8),
        game_settings={"HudScaleFactor": "0", "FieldOfView": "0"},
    )
    with pytest.raises(_StopError):
        learner.extract(session, SimpleNamespace(store=None))
    assert got["hud_scale"] == 1.0 and got["hfov_deg"] == 95.0


def test_place_signatures_never_get_a_zero_field_of_view(monkeypatch):
    from deadbymapper.learning.learners import mouse_yaw
    from deadbymapper.learning.learners import place_signatures as ps
    from deadbymapper.perception import place

    got = {}

    def fake_builder(**kw):
        got.update(kw)
        raise _StopError

    monkeypatch.setattr(place, "SignatureBuilder", fake_builder)
    monkeypatch.setattr(mouse_yaw, "learned_deg_per_count", lambda *_a: None)
    timeline = [
        {"kind": "trial", "start_ns": 0, "end_ns": 100_000_000_000},
        {"kind": "interaction", "what": "generator", "t0_ns": 10_000_000_000, "t1_ns": 20_000_000_000},
    ]
    ctx = SimpleNamespace(evidence_of=lambda _n: timeline, store=None, sidecar_dir="x")
    session = SimpleNamespace(id="s1", has_video=True, game_settings={"FieldOfView": "0"}, events=[])
    with pytest.raises(_StopError):
        ps.PlaceSignaturesLearner().extract(session, ctx)
    assert got["hfov_deg"] == 95.0


def _covers(mask, rect, tol=1e-9):
    x, y, w, h = rect
    return any(
        mx <= x + tol and my <= y + tol and mx + mw >= x + w - tol and my + mh >= y + h - tol for mx, my, mw, mh in mask
    )


@pytest.mark.parametrize("raw", ["0", "-50", "100000", "junk", None])
def test_an_unknown_hud_scale_masks_names_at_every_scale(monkeypatch, raw):
    """Unknown = the widest mask, never narrower than today's (which used ONE clamped scale)."""
    from deadbymapper import app as app_mod
    from deadbymapper.capture.regions import load_regions, privacy_mask_rects

    settings = {} if raw is None else {"HudScaleFactor": raw}
    monkeypatch.setattr(game_config, "read_perception_settings", lambda: settings)
    app = app_mod.App.__new__(app_mod.App)
    assert app_mod.App._mask_hud_scale() is None
    mask = app._stored_video_mask()
    wide = app._stored_video_mask_for()(1280, 800)
    regions = load_regions()
    for s in HUD_SCALES_POSSIBLE:
        for name in app_mod.STORED_VIDEO_MASK:
            r = regions[name].scaled(s)
            assert _covers(mask, (r.x, r.y, r.w, r.h)), (raw, s)
        for rect in privacy_mask_rects(app_mod.STORED_VIDEO_MASK, 1280, 800, s):
            assert _covers(wide, rect), (raw, s)


def test_a_known_hud_scale_keeps_its_own_mask(monkeypatch):
    from deadbymapper import app as app_mod
    from deadbymapper.capture.regions import load_regions

    monkeypatch.setattr(game_config, "read_perception_settings", lambda: {"HudScaleFactor": "100"})
    app = app_mod.App.__new__(app_mod.App)
    r = load_regions()["survivor_names"].scaled(1.0)
    assert app._stored_video_mask() == ((r.x, r.y, r.w, r.h),)


def test_no_module_parses_the_two_keys_by_itself():
    """Review 17: ``mouse_yaw`` still read ``float(gs.get("FieldOfView", "nan"))`` - an implausible FOV went on into
    the focal length of the turn-rate measurement, and a key without a value (None) raised. The one parser
    says None for both (the measurement then uses what it measured)."""
    import re
    from pathlib import Path

    src = Path(game_config.__file__).resolve().parents[1]
    raw = re.compile(r"""float\(\s*[\w.]+\.get\(\s*["'](FieldOfView|HudScaleFactor)["']""")
    users = sorted(str(p.relative_to(src)) for p in src.rglob("*.py") if raw.search(p.read_text(encoding="utf-8")))
    assert users == []
