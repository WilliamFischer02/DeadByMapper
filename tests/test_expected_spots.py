"""Published (expected) spots: the schema block, the stable loader API, and that they never leak into the
localizer's candidate lists."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from deadbymapper.world.map_model import (
    MapData,
    SpawnRules,
    expected_spots,
    load_expected_spots,
    load_spawn_rules,
)

ROOT = Path(__file__).resolve().parent.parent


def _base(**extra) -> dict:
    d = {
        "id": "test_realm.spot_map",
        "name": "Spot Map",
        "realm": "Test",
        "status": "partial",
        "width_m": 64.0,
        "height_m": 64.0,
        "bounds_polygon_m": [[0, 0], [64, 0], [64, 64], [0, 64]],
    }
    d.update(extra)
    return d


def _spot(i: str, kind: str = "generator", w: float = 0.5, pos=(10.0, 10.0), **kw) -> dict:
    return {"id": i, "kind": kind, "pos_m": list(pos), "sigma_m": 4.0, "weight": w, "source": "test", **kw}


def test_expected_block_roundtrips_and_filters():
    m = MapData.model_validate(
        _base(
            expected={
                "spots": [
                    _spot("g1", w=0.3),
                    _spot("g2", w=0.8, stability="fixed"),
                    _spot("e1", kind="exit_gate", w=0.6, pos=(64.0, 30.0)),
                ],
                "main_building": "fixed",
            }
        )
    )
    assert [s.id for s in expected_spots(m)] == ["g2", "e1", "g1"]  # by weight
    assert [s.id for s in expected_spots(m, "generator")] == ["g2", "g1"]
    assert [s.id for s in expected_spots(m, "generator", min_weight=0.5)] == ["g2"]
    assert [s.id for s in expected_spots(m, stabilities=("fixed",))] == ["g2"]
    assert m.expected is not None and m.expected.verified is False
    again = MapData.model_validate(json.loads(m.model_dump_json()))
    assert again == m


def test_expected_spots_never_feed_the_localizer_lists():
    m = MapData.model_validate(_base(expected={"spots": [_spot("g1")]}))
    assert m.generators == [] and m.exit_gates == []


def test_no_expected_block_means_empty():
    assert expected_spots(MapData.model_validate(_base())) == []


@pytest.mark.parametrize(
    "bad",
    [
        {"spots": [_spot("g1"), _spot("g1")]},  # duplicate id
        {"spots": [_spot("g1", pos=(200.0, 10.0))]},  # outside the bbox
        {"spots": [_spot("g1", floor="upper")]},  # unknown floor
        {"spots": [_spot("g1", w=0.0)]},  # weight must be > 0
        {"spots": [_spot("g1", w=1.5)]},
        {"spots": [], "verified": True},  # published knowledge is never verified
    ],
)
def test_invalid_expected_blocks_are_refused(bad):
    with pytest.raises(ValidationError):
        MapData.model_validate(_base(expected=bad))


def test_load_expected_spots_reads_a_map_file(tmp_path):
    d = tmp_path / "test_realm"
    d.mkdir()
    (d / "spot_map.json").write_text(json.dumps(_base(expected={"spots": [_spot("g1")]})), encoding="utf-8")
    got = load_expected_spots("test_realm.spot_map", root=tmp_path)
    assert [s.id for s in got] == ["g1"]
    assert load_expected_spots("test_realm.nope", root=tmp_path) == []


def test_every_committed_map_loads_through_the_api(registry):
    for m in registry.all():
        spots = expected_spots(m)
        for s in spots:
            assert s.source and 0 < s.weight <= 1
        assert load_expected_spots(m.id) == spots or m.id.startswith("test_realm")


def test_spawn_rules_file_validates():
    rules = load_spawn_rules()
    assert isinstance(rules, SpawnRules)
    gens = rules.get("generators_spawned_1v4")
    assert gens is not None and gens.value == 7 and gens.usable_as == "constraint"
    for r in rules.rules:
        assert r.source_url or r.status != "read"
    assert load_spawn_rules(ROOT / "does_not_exist.json").rules == []


def test_spawn_rules_schema_is_generated():
    on_disk = json.loads((ROOT / "data/schemas/spawn_rules.schema.json").read_text(encoding="utf-8"))
    on_disk.pop("$schema", None)
    assert on_disk == json.loads(json.dumps(SpawnRules.model_json_schema())), (
        "spawn_rules.schema.json is stale - run: uv run python tools/gen_schemas.py"
    )
