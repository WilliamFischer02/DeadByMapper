"""tools/import_spots.py: published spots from the published arrangement + wiki sentences, the check against placed
stops, and that it only ever writes the ``expected`` block."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import import_spots as spots_tool  # noqa: E402
from deadbymapper.world.map_model import MapData, expected_spots  # noqa: E402

GRID = [
    "eeeeeeee",
    "e##MM##e",
    "e##MM##e",
    "emm##LLe",
    "emm##LLe",
    "e##SS##e",
    "e######e",
    "eeeeeeee",
]


def _map(**extra) -> MapData:
    d = {
        "id": "test_realm.grid_map",
        "name": "Grid Map",
        "realm": "Test Realm",
        "status": "partial",
        "width_m": 64.0,
        "height_m": 64.0,
        "bounds_polygon_m": [[0, 0], [64, 0], [64, 64], [0, 64]],
        "tile_grid": {"rows": GRID},
        "exit_gate_hints": [{"id": "layout_gate_1", "pos_m": [64.0, 30.0], "sigma_m": 4.0, "edge": "east"}],
    }
    d.update(extra)
    return MapData.model_validate(d)


def _pub(gens=None, facts=None, fixity=None) -> dict:
    return {
        "maps": {"test_realm.grid_map": {"generators": gens or [], "facts": facts or [], "fixity": fixity or {}}},
        "realms": {},
    }


def test_grid_boxes_and_tile_split():
    boxes, src = spots_tool.layout_boxes(_map())
    kinds = sorted(b.kind for b in boxes)
    assert kinds == ["L", "M", "S", "m"] and src == "tile_grid"
    main = next(b for b in boxes if b.kind == "M")
    assert main.centre == (32.0, 16.0)
    # a 2 x 4 block of maze squares is two 16 m tiles
    assert len(spots_tool.split_tiles([(r, c) for r in (0, 1) for c in range(4)])) == 2
    # an odd piece stays a piece of its own
    assert len(spots_tool.split_tiles([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)])) == 2


def test_structures_fill_kinds_the_grid_lacks():
    m = _map(
        tile_grid={"rows": ["#" * 8] * 8},
        structures=[
            {"id": "mb", "type": "main_building", "polygon_m": [[8, 8], [24, 8], [24, 24], [8, 24]], "fixed": False}
        ],
    )
    boxes, src = spots_tool.layout_boxes(m)
    assert [b.kind for b in boxes] == ["M"] and "structures" in src


def test_build_expected_without_sentences():
    exp = spots_tool.build_expected(_map(), _pub(), "2026-12-15")
    assert exp is not None and exp.verified is False
    kinds = {s.id: s.kind for s in exp.spots}
    assert kinds["gen_main_1"] == "generator" and kinds["main_building_1"] == "main_building"
    assert kinds["killer_shack_1"] == "killer_shack" and kinds["gate_1"] == "exit_gate"
    tile = next(s for s in exp.spots if s.id == "gen_tile_01")
    assert tile.stability == "tile" and tile.sigma_m >= spots_tool.SIGMA_TILE
    assert next(s for s in exp.spots if s.id == "gen_main_1").weight == spots_tool.W_MAIN_UNSTATED


def test_a_wiki_sentence_replaces_the_unstated_main_building_spot():
    gens = [
        {
            "anchor": "main_building",
            "certainty": "always",
            "quote": "The Barn contains a Generator.",
            "mapping": "read",
        },
        {"anchor": "main_building", "certainty": "potential", "quote": "maybe another", "mapping": "read"},
        {"anchor": "unplaced", "certainty": "always", "quote": "The Gallows contains a Generator."},
    ]
    exp = spots_tool.build_expected(_map(), _pub(gens=gens), "2026-12-15")
    ids = [s.id for s in exp.spots if s.kind == "generator"]
    assert "gen_main_1" not in ids  # the sentence is the main-building spot now
    text = [s for s in exp.spots if s.id.startswith("gen_text")]
    assert len(text) == 1  # "potentially" about the same box adds nothing; the unplaced one is no spot
    assert text[0].weight == spots_tool.W_TEXT_ALWAYS and text[0].p_present == 1.0 and text[0].quote


def test_guess_mapping_weighs_less():
    gens = [{"anchor": "main_building", "certainty": "always", "quote": "q", "mapping": "guess"}]
    exp = spots_tool.build_expected(_map(), _pub(gens=gens), "2026-12-15")
    s = next(s for s in exp.spots if s.id.startswith("gen_text"))
    assert s.weight == pytest.approx(spots_tool.W_TEXT_ALWAYS * spots_tool.MAPPING_GUESS, abs=1e-3)


def test_no_geometry_no_block():
    stub = MapData.model_validate({"id": "a.b", "name": "B", "realm": "A", "status": "stub"})
    assert spots_tool.build_expected(stub, _pub(), "x") is None


def test_merge_stops():
    assert len(spots_tool.merge_stops([(0, 0), (1, 1), (2, 0), (20, 20)])) == 2


def test_check_finds_stops_at_the_spots_and_not_random_ones():
    poly = [(0, 0), (100, 0), (100, 100), (0, 100)]
    spots = [(20, 20), (80, 20), (50, 50), (20, 80), (80, 80)]
    near = [(x + 1.0, y - 1.5) for x, y in spots] + [(51, 48)]
    good = spots_tool.check_spots(poly, spots, near, trials=2, draws=800)
    assert good.verdict == "better_than_chance" and good.hit_rate == 1.0 and good.p_value < 0.01
    rng = np.random.default_rng(3)
    rand = [tuple(p) for p in rng.uniform(0, 100, size=(8, 2))]
    bad = spots_tool.check_spots(poly, spots, rand, trials=2, draws=800)
    assert bad.verdict == "no_better_than_chance"
    few = spots_tool.check_spots(poly, spots, near[:2], trials=1)
    assert few.verdict == "too_few_stops" and few.p_value is None


def test_no_better_lowers_generator_weights_only():
    exp = spots_tool.build_expected(_map(), _pub(), "x")
    poly = [(0, 0), (64, 0), (64, 64), (0, 64)]
    bad = spots_tool.check_spots(poly, [(32, 16)], [(5, 60), (60, 60), (5, 40), (60, 40)], trials=1, draws=400)
    out = spots_tool.apply_check(exp, [bad])
    before = {s.id: s.weight for s in exp.spots}
    for s in out.spots:
        if s.kind == "generator":
            assert s.weight == pytest.approx(max(0.01, before[s.id] * spots_tool.NO_BETTER_FACTOR), abs=1e-3)
        else:
            assert s.weight == before[s.id]
    assert out.checks == [bad]


def test_cross_trial_control():
    poly = [(0, 0), (100, 0), (100, 100), (0, 100)]
    same = [(20, 20), (80, 20), (50, 50), (20, 80)]
    rows = [{"generator": same}, {"generator": [(x + 1, y) for x, y in same]}]
    med, cmed, hit, chit, pairs = spots_tool.cross_trial(poly, rows, draws=200)
    assert pairs == 2 and med < 2 and cmed > med and hit == 1.0
    assert spots_tool.cross_trial(poly, rows[:1]) is None


def test_write_touches_only_the_expected_block(tmp_path, monkeypatch):
    realm = tmp_path / "maps" / "test_realm"
    realm.mkdir(parents=True)
    src = _map().model_dump(mode="json", exclude_none=True)
    path = realm / "grid_map.json"
    path.write_text(json.dumps(src, indent=2), encoding="utf-8")
    monkeypatch.setattr(spots_tool, "MAPS_DIR", tmp_path / "maps")
    monkeypatch.setattr(spots_tool, "PUBLISHED", tmp_path / "maps" / "_published_spots.json")
    assert spots_tool.main(["--write"]) == 0
    after = json.loads(path.read_text(encoding="utf-8"))
    exp = after.pop("expected")
    assert after == src  # nothing else changed
    m = MapData.model_validate({**after, "expected": exp})
    assert expected_spots(m, "generator") and m.generators == []
    # idempotent
    first = path.read_text(encoding="utf-8")
    assert spots_tool.main(["--write"]) == 0
    assert path.read_text(encoding="utf-8") == first


def test_committed_expected_blocks_are_honest(registry):
    seen = 0
    for m in registry.all():
        if m.expected is None:
            continue
        seen += 1
        assert m.expected.verified is False
        assert not m.generators or m.id.startswith("test_realm")  # published spots never become candidates
        for s in m.expected.spots:
            assert s.source
            if s.id.startswith("gen_text"):
                assert s.quote and s.source_url
        for c in m.expected.checks:
            if c.verdict == "no_better_than_chance":
                for s in m.expected.spots:
                    if s.kind == "generator":
                        assert s.weight <= spots_tool.W_TEXT_ALWAYS * spots_tool.NO_BETTER_FACTOR + 1e-6
    assert seen == 0 or seen >= 30


def test_published_file_is_public_text_only():
    doc = json.loads(spots_tool.PUBLISHED.read_text(encoding="utf-8"))
    for mid, entry in doc["maps"].items():
        for g in entry["generators"]:
            assert g["anchor"] in ("main_building", "map_centre", "unplaced"), mid
            assert g["quote"] and g["url"].startswith("https://deadbydaylight.wiki.gg/wiki/"), mid
    text = spots_tool.PUBLISHED.read_text(encoding="utf-8").lower()
    assert "datamin" not in text.replace("no datamined data", "")
