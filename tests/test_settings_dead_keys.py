"""Settings that nothing read (structure review, m14) are gone; a settings.json written before that still
loads, and every other key in it survives - the file here is made by the test, never the owner's."""

from __future__ import annotations

import json

from deadbymapper.config.settings import Settings, load_settings, save_settings

REMOVED = {
    "input": ("killer_deg_per_count", "keybind_overrides"),
    "capture": ("backend", "hud_scale", "ui_scale"),
    "localization": ("default_terror_radius_m",),
    "ui": ("north_up", "show_trail_s", "show_hypotheses"),
}


def _old_file() -> dict:
    """Everything a current file holds, every value changed from its default where it can be, plus the old keys."""
    data = Settings().model_dump(mode="json")
    data["input"]["survivor_deg_per_count"] = 0.1324
    data["capture"]["capture_fps"] = 24.0
    data["capture"]["analysis_width"] = 1280
    data["localization"]["wall_first"] = True
    data["ui"].update(pane_x=17, pane_y=33, pane_opacity=0.55, palette="custom", map_callouts="zones")
    data["learn"]["keep_media_gb"] = 30.0
    data["record_sessions"] = True
    data["input"].update(killer_deg_per_count=0.2, keybind_overrides={"forward": [87]})
    data["capture"].update(backend="dxgi", hud_scale=0.85, ui_scale=1.1)
    data["localization"]["default_terror_radius_m"] = 24.0
    data["ui"].update(north_up=False, show_trail_s=10.0, show_hypotheses=False)
    return data


def test_the_dead_settings_are_gone():
    dumped = Settings().model_dump()
    for section, keys in REMOVED.items():
        for k in keys:
            assert k not in dumped[section], f"{section}.{k}"


def test_an_old_file_loads_and_keeps_every_other_key(tmp_path):
    old = _old_file()
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(old), encoding="utf-8")

    loaded = load_settings(path)

    assert path.exists() and not (tmp_path / "settings.bad.json").exists()  # not set aside as unreadable
    expected = json.loads(json.dumps(old))
    for section, keys in REMOVED.items():
        for k in keys:
            del expected[section][k]
    assert loaded.model_dump(mode="json") == expected
    save_settings(loaded, path)
    assert json.loads(path.read_text(encoding="utf-8")) == expected  # the next save drops the old keys only
