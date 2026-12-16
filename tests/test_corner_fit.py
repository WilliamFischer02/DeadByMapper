"""tools/corner_fit.py - the offline corner fit, on synthetic trials only (no game data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import corner_fit as cf  # noqa: E402


def _run(poly, rng, **kw):  # type: ignore[no-untyped-def]
    trial, truth = cf.synthetic_trial(poly, rng, **kw)
    return cf.fit(poly, np.array(trial["track"]), trial["presses"]), truth


def test_asymmetric_outline_gives_a_true_track() -> None:
    rng = np.random.default_rng(1)
    for _ in range(8):
        r, truth = _run(cf.L_SHAPE, rng, n_press=4)
        assert r.status == "unique"
        assert cf.track_error(r, truth) < 3.0


def test_one_false_press_is_called_not_a_corner() -> None:
    rng = np.random.default_rng(2)
    r, truth = _run(cf.L_SHAPE, rng, n_press=4, false_press=True)
    assert r.status == "unique"
    assert -1 in r.candidates[0].assignment
    assert cf.track_error(r, truth) < 3.0


def test_square_stays_ambiguous() -> None:
    rng = np.random.default_rng(3)
    r, _ = _run(cf.SQUARE, rng, n_press=4)
    assert r.status == "ambiguous"
    assert r.track is None


def test_never_unique_and_wrong_with_hard_dead_reckoning() -> None:
    rng = np.random.default_rng(4)
    for n_press in (2, 3, 4):
        for _ in range(6):
            r, truth = _run(cf.L_SHAPE, rng, n_press=n_press, heading_jump_deg=15.0, scale_err=0.08)
            if r.status == "unique":
                assert cf.track_error(r, truth) < 4.0


def test_real_outline_runs() -> None:
    poly = json.loads((ROOT / "data" / "maps" / "coldwind_farm" / "thompson_house.json").read_text(encoding="utf-8"))[
        "bounds_polygon_m"
    ]
    rng = np.random.default_rng(5)
    r, truth = _run(poly, rng, n_press=4)
    assert r.status in ("unique", "ambiguous")
    if r.status == "unique":
        assert cf.track_error(r, truth) < 3.0


def test_too_few_presses() -> None:
    r = cf.fit(cf.L_SHAPE, np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]), [0.5])
    assert r.status == "too few presses"


# ---------------------------------------------------------------------- --session, end to end (synthetic folders)
def _session(tmp_path: Path, map_id: str, seed: int, **kw):  # type: ignore[no-untyped-def]
    poly = cf._map_poly(map_id)
    folder = tmp_path / f"{map_id}_{seed}"
    truth = cf.write_synthetic_session(folder, poly, map_id, np.random.default_rng(seed), **kw)
    res = cf.analyse_session(folder, dpc=0.10, knowledge=tmp_path / "no_knowledge")
    return res, truth


def test_session_with_false_press_and_hook_measures_the_errors(tmp_path: Path) -> None:
    """Thompson House, two leg sets split by down / carry / hook (heading turned 120 deg, no counts), a press
    while hooked, a double press per set, one press between corners; integrated with a turn rate 9 % low."""
    res, truth = _session(tmp_path, "thompson_house", 3, corners=(4, 4), false_press=True)
    assert res["verdict"].startswith("unique")
    assert res["presses"]["ignored_downed_carried_hooked"] == 1
    assert res["presses"]["merged"] == 2
    sets = res["leg_sets"]
    assert len(sets) == 2 and all(s["status"] == "unique" for s in sets)
    first = sets[0]["candidates"][0]["assignment"]
    assert first.count(-1) == 1  # the false press
    for s, corners in zip(sets, truth["corners"], strict=True):
        assert [c for c in s["candidates"][0]["assignment"] if c >= 0] == corners
        m = s["measured"]
        assert abs(m["speed_scale"] - truth["speed_true"]) < 0.03
        assert abs(m["turn_rate_deg_per_count"] - truth["dpc_true"]) < 0.005
        assert m["median_corner_error_m"] < 1.5
        assert all(abs(x["scale"] - 1.0) < 0.03 for x in m["outline_scale_per_leg"])
        assert len(s["true_pose_track"]) > 10
    json.dumps(res)  # the JSON beside it


def test_session_on_a_symmetric_map_says_so(tmp_path: Path) -> None:
    res, _ = _session(tmp_path, "badham_preschool", 4, corners=(4,))
    assert "fit equally" in res["verdict"]
    assert "measured" not in res["leg_sets"][0]


def test_session_with_one_corner_is_too_few(tmp_path: Path) -> None:
    res, _ = _session(tmp_path, "thompson_house", 5, corners=(1,), double_press=False)
    assert res["verdict"] == "too few corners"


def test_session_cli_never_writes_into_the_user_folder(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    user = tmp_path / "user"
    monkeypatch.setenv("DBM_USER_DIR", str(user))
    poly = cf._map_poly("thompson_house")
    folder = tmp_path / "s"
    cf.write_synthetic_session(folder, poly, "thompson_house", np.random.default_rng(6), corners=(3,))
    out = user / "x.json"
    assert cf.main(["--session", str(folder), "--dpc", "0.1", "--out", str(out)]) == 2
    assert not out.exists()
    ok = tmp_path / "fit.json"
    assert cf.main(["--session", str(folder), "--dpc", "0.1", "--out", str(ok)]) == 0
    assert json.loads(ok.read_text(encoding="utf-8"))["verdict"]
