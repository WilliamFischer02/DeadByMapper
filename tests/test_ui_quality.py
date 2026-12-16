"""Data quality at all times (ui/quality.py, docs/UI_DESIGN.md "Data quality"): the level follows what the
pane may DRAW (never the raw status), the basis says what it rests on, and nothing claims precision."""

from __future__ import annotations

from types import SimpleNamespace

from deadbymapper.ui.quality import age_words, checkpoints_of, quality_view

S = 1_000_000_000


def _q(status="searching", display="", **kw):
    args = {
        "mode": "match",
        "player": {"status": status, "display": display},
        "map_status": "partial",
        "map_known": True,
        "multi_floor": False,
        "checkpoints": 0,
        "last_checkpoint_ns": 0,
        "now_ns": 100 * S,
    }
    args.update(kw)
    return quality_view(**args)


def test_only_a_locked_dot_is_high():
    assert _q("locked", "dot")["level"] == 3 and _q("locked", "")["level"] == 3
    # the governor refuses the dot: low / none, whatever the localizer believes
    assert _q("locked", "area")["level"] == 1 and _q("locked", "area")["status"] == "rough area"
    assert _q("locked", "none")["level"] == 0
    assert _q("converging", "dot")["level"] == 2
    assert _q("searching", "dot")["level"] == 1 and _q("lost", "dot")["level"] == 1
    assert _q("no_fix", "")["level"] == 0


def test_no_trial_no_map_or_no_layout_is_none():
    assert _q(mode="idle")["level"] == 0 and _q(mode="idle")["basis"] == ""
    assert _q(map_known=False)["level"] == 0 and "map name" in _q(map_known=False)["improve"]
    stub = _q("searching", "", map_status="stub")
    assert stub["level"] == 0 and stub["status"] == "route only" and "map data" in stub["improve"]


def test_the_basis_counts_checkpoints_and_says_their_age_in_coarse_words():
    q = _q(checkpoints=2, last_checkpoint_ns=40 * S, training_stage="Learning", turn_rough=True)
    assert q["basis"] == "2 checkpoints, last 1 min ago · map: learning · turn rate rough"
    assert q["since"] == "1 min ago" and q["checkpoints"] == 2
    assert _q()["basis"].startswith("no checkpoint yet")
    assert age_words(5) == "just now" and age_words(29) == "just now" and age_words(200) == "3 min ago"


def test_what_helps_now_follows_the_situation():
    assert "generator" in _q(checkpoints=0)["improve"]
    assert "another generator" in _q(checkpoints=3, last_checkpoint_ns=90 * S)["improve"]
    assert _q("locked", "dot")["improve"] == ""
    assert "two floors" in _q(multi_floor=True)["improve"]
    assert "keep moving" in _q("lost", "dot", checkpoints=2)["improve"]


def test_checkpoints_are_located_generators_and_gates_only():
    items = [
        SimpleNamespace(kind="generator", located=True, last_ns=10 * S),
        SimpleNamespace(kind="exit_gate", located=True, last_ns=30 * S),
        SimpleNamespace(kind="generator", located=False, last_ns=50 * S),  # a mark before any position
        SimpleNamespace(kind="pallet", located=True, last_ns=60 * S),
        SimpleNamespace(kind="generator", state="stood", located=True, last_ns=70 * S),  # only walked past
    ]
    assert checkpoints_of(items) == (2, 30 * S)
    assert checkpoints_of([]) == (0, 0)


def test_no_number_with_false_precision():
    for st, disp in (("locked", "dot"), ("searching", "area"), ("converging", "")):
        q = _q(st, disp, checkpoints=1, last_checkpoint_ns=99 * S)
        text = " ".join(str(v) for v in q.values())
        assert "%" not in text and " m " not in f" {text} " and "metre" not in text
