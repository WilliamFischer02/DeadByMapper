"""tools/import_callouts.py: tile grid / clock / zones / boxes as numbers, from SYNTHETIC inputs only.

No real image or third-party file is used: the trace entries are written here and the tile raster is drawn
with numpy in the style the tool reads (stroke, wall line, edge ring, flat palette squares)."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from deadbymapper.world.map_model import MapData

ROOT = Path(__file__).resolve().parent.parent


def _load_tool(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.fixture(scope="module")
def ic():
    return _load_tool("import_callouts")


# An asymmetric 4 x 3 tile map (32 x 24 m) with one notch at the bottom right:
#   ####
#   ####
#   ###.
L_ROWS = ["####", "####", "###."]
L_POLY = [[0, 0], [32, 0], [32, 16], [24, 16], [24, 24], [0, 24]]


def _map(**over) -> dict:
    d = {
        "schema_version": 1,
        "id": "test_realm.l_map",
        "name": "L Map",
        "realm": "Test",
        "status": "partial",
        "width_m": 32.0,
        "height_m": 24.0,
        "bounds_polygon_m": copy.deepcopy(L_POLY),
        "overlay": {"image": "test_realm.l_map.callouts.webp", "px_to_m": [0.1, 0, 0, 0, 0.1, 0], "calibrated": False},
        "structures": [
            {"id": "authored_rock", "type": "blocker", "polygon_m": [[1, 1], [3, 1], [3, 3]], "solid": True},
        ],
        "notes": "Stub note. [overlay registration] SOURCED: something.",
    }
    d.update(over)
    MapData.model_validate(d)
    return d


def _trace(rows=L_ROWS, twelve=(0.5, 0.05), m_box=(0.05, 0.05, 0.45, 0.6), s_box=(0.3, 0.7, 0.5, 0.95), extra=()):
    labels = [["12", *twelve], ["3", 0.95, 0.4], ["6", 0.4, 0.95], ["9", 0.05, 0.5], ["MID", 0.5, 0.5], ["M", 0.2, 0.3]]
    return {
        "L Map": {
            "slug": "l-map",
            "source": "fandom",
            "indoor": False,
            "grid": list(rows),
            "labels": labels + [list(e) for e in extra],
            "buildings": [["M", *m_box], ["S", *s_box]],
        }
    }


def _turned(trace: dict, ic, t) -> dict:
    """The same trace drawn turned by ``t`` (grid, labels and boxes move together)."""
    e = copy.deepcopy(trace["L Map"])
    w, h = len(e["grid"][0]), len(e["grid"])
    g = ic.dihedral(np.array([list(r) for r in e["grid"]]), t)
    e["grid"] = ["".join(r) for r in g]
    nw, nh = g.shape[1], g.shape[0]
    for lab in e["labels"]:
        x, y = ic.dihedral_point((lab[1] * w, lab[2] * h), t, w, h)
        lab[1], lab[2] = x / nw, y / nh
    for b in e["buildings"]:
        (x0, y0), (x1, y1) = (
            ic.dihedral_point((b[1] * w, b[2] * h), t, w, h),
            ic.dihedral_point((b[3] * w, b[4] * h), t, w, h),
        )
        b[1:] = [min(x0, x1) / nw, min(y0, y1) / nh, max(x0, x1) / nw, max(y0, y1) / nh]
    return {"L Map": e}


# --------------------------------------------------------------------------- geometry
def test_dihedral_point_follows_the_array_op(ic):
    a = np.arange(12).reshape(3, 4)  # h=3, w=4, not square on purpose
    for t in ic.TRANSFORMS:
        r = ic.dihedral(a, t)
        for j in range(3):
            for i in range(4):
                x, y = ic.dihedral_point((i + 0.5, j + 0.5), t, 4, 3)
                assert r[int(y), int(x)] == a[j, i], t


def test_fit_grid_exact_and_prefers_plain_turns(ic):
    cov = ic.cell_coverage(L_POLY, 4, 3)
    mask = np.array([[c == "#" for c in r] for r in L_ROWS])
    for t in ic.TRANSFORMS:
        fits = ic.usable_fits(ic.fit_grid(ic.dihedral(mask, t), cov))
        assert len(fits) == 1 and fits[0].exact
        assert np.array_equal(ic.dihedral(ic.dihedral(mask, t), fits[0].t), mask)
    sym = np.ones((3, 4), bool)  # a rectangle fits under 4 transforms; mirrors are dropped
    fits = ic.usable_fits(ic.fit_grid(sym, ic.cell_coverage([[0, 0], [32, 0], [32, 24], [0, 24]], 4, 3)))
    assert [f.t for f in fits] == [(0, False), (2, False)]


def test_near_exact_only_for_partly_covered_cells(ic):
    diag = [[0, 0], [32, 0], [32, 12], [20, 24], [0, 24]]  # a diagonal wall cuts the bottom-right cells
    cov = ic.cell_coverage(diag, 4, 3)
    mask = np.array([[c == "#" for c in r] for r in ["####", "####", "####"]])
    fits = ic.usable_fits(ic.fit_grid(mask, cov))
    assert fits and fits[0].near_exact and not fits[0].exact
    wrong = np.array([[c == "#" for c in r] for r in ["####", "#.##", "####"]])  # a fully covered cell missing
    assert ic.usable_fits(ic.fit_grid(wrong, cov)) == []


def test_keypad_zones_numbering_and_empty_zone(ic):
    square = [[0, 0], [96, 0], [96, 96], [0, 96]]
    z = {it["text"]: it["pos_m"] for it in ic.keypad_zones(square, 96, 96)}
    assert z == {
        "7": [16.0, 16.0], "8": [48.0, 16.0], "9": [80.0, 16.0],
        "4": [16.0, 48.0], "5": [48.0, 48.0], "6": [80.0, 48.0],
        "1": [16.0, 80.0], "2": [48.0, 80.0], "3": [80.0, 80.0],
    }  # fmt: skip
    notch = [[0, 0], [96, 0], [96, 64], [64, 64], [64, 96], [0, 96]]  # bottom-right ninth missing
    z2 = {it["text"]: it["pos_m"] for it in ic.keypad_zones(notch, 96, 96)}
    assert "3" not in z2 and len(z2) == 8
    concave = [[0, 0], [30, 0], [30, 4], [4, 4], [4, 26], [30, 26], [30, 30], [0, 30]]  # a C in zone 7
    p = ic.keypad_zones(concave, 90, 90)[0]
    assert p["text"] == "7" and ic.point_in_polygon(concave, tuple(p["pos_m"]))


def test_clip_to_rect_area(ic):
    part = ic.clip_to_rect(L_POLY, 16, 0, 32, 24)
    area, _ = ic.polygon_area_centroid(part)
    assert area == pytest.approx(16 * 24 - 8 * 8)


# --------------------------------------------------------------------------- tile raster
def _raster(kinds: list[str], ppt: int = 20, stroke: int = 4, wall: int = 4) -> np.ndarray:
    """Draw a 'No numbers' style raster (BGRA) for ``kinds`` (tile-grid characters, '.' = outside)."""
    rgb = {v: k for k, v in {(13, 13, 13): "e", (26, 26, 26): "#", (38, 38, 38): "m", (64, 64, 64): "L",
                             (191, 48, 48): "M", (120, 48, 191): "S"}.items()}  # fmt: skip
    ny, nx = len(kinds), len(kinds[0])
    m = stroke + wall
    img = np.zeros((ny * ppt + 2 * m, nx * ppt + 2 * m, 4), np.uint8)
    inside = np.zeros(img.shape[:2], bool)
    for j, row in enumerate(kinds):
        for i, ch in enumerate(row):
            if ch != ".":
                inside[m + j * ppt : m + (j + 1) * ppt, m + i * ppt : m + (i + 1) * ppt] = True
    import cv2

    k_wall = np.ones((2 * wall + 1, 2 * wall + 1), np.uint8)
    k_all = np.ones((2 * m + 1, 2 * m + 1), np.uint8)
    walled = cv2.dilate(inside.astype(np.uint8), k_wall) > 0
    stroked = cv2.dilate(inside.astype(np.uint8), k_all) > 0
    img[stroked] = (0, 0, 0, 255)
    img[walled] = (230, 230, 230, 255)
    for j, row in enumerate(kinds):
        for i, ch in enumerate(row):
            if ch != ".":
                r, g, b = rgb[ch]
                img[m + j * ppt : m + (j + 1) * ppt, m + i * ppt : m + (i + 1) * ppt] = (b, g, r, 255)
    return img


KINDS = ["eeee", "eMMe", "eSm."]  # same shape as L_ROWS


def test_read_tile_raster_roundtrip(ic):
    rows, mixed = ic.read_tile_raster(_raster(KINDS))
    assert rows == KINDS and mixed == []
    assert ic.raster_geometry(_raster(KINDS)) == (8, 20, 4, 3)


def test_read_tile_raster_refuses_wall_plans_and_reads_offgrid_squares(ic):
    img = _raster(KINDS)
    img[8 + 28 : 8 + 30, 8 + 22 : 8 + 58] = (230, 230, 230, 255)  # an interior wall line through the M cells
    with pytest.raises(ic.RefusalError, match="crossed by a line"):
        ic.read_tile_raster(img)
    img = _raster(["eeee", "e##e", "e##."])
    img[40:56, 40:56] = (64, 64, 64, 255)  # a grey square off the 8 m grid, over four cells
    rows, mixed = ic.read_tile_raster(img)
    assert mixed and rows[1][1] == "#"
    with pytest.raises(ic.RefusalError, match="not a 'No numbers' tile raster"):
        ic.read_tile_raster(np.full((50, 60, 4), 255, np.uint8))


# --------------------------------------------------------------------------- whole map
def test_import_on_a_callouts_frame(ic):
    data = _map()
    res = ic.import_map(data, _trace(), _raster(KINDS))
    assert res.oriented and res.fit.t == (0, False) and res.raster_used
    assert res.rows == KINDS
    clock = {it["text"]: it["pos_m"] for it in res.clock}
    assert clock["12"] == [16.0, 1.2] and res.missing_clock and "1" in res.missing_clock
    assert [w["text"] for w in res.words] == ["MID"]  # "M" is drawn as the box's label, not as a word
    kinds = {s["id"]: s for s in res.structures}
    assert set(kinds) == {"callout_main_building", "callout_killer_shack"}
    for s in kinds.values():
        assert s["solid"] is False and s["fixed"] is False and s["label"] in ("M", "S")
    assert {it["text"] for it in res.zones} == {"7", "8", "9", "4", "5", "6", "1", "2", "3"}


def test_turned_trace_on_an_outline_frame_moves_labels_with_the_shape(ic):
    data = _map(overlay={"image": "test_realm.l_map.outline.png", "px_to_m": [0.4, 0, 0, 0, 0.4, 0]})
    turned = _turned(_trace(), ic, (1, False))  # the sheet is drawn a quarter turn away from our frame
    res = ic.import_map(data, turned, None)
    assert res.oriented and res.rows == L_ROWS
    straight = ic.import_map(_map(), _trace(), None)
    assert res.clock == straight.clock and res.structures == straight.structures


def test_a_second_box_the_raster_does_not_show_is_added_but_flagged(ic):
    """Agreement is one-sided (every M / S of the evidence near one of the trace's); a trace box the raster does
    not show is still written, and the notes say it is unconfirmed (Greenville Square's second M)."""
    trace = _trace()
    trace["L Map"]["buildings"].append(["M", 0.75, 0.05, 0.95, 0.2])
    res = ic.import_map(_map(), trace, _raster(KINDS))
    assert res.oriented and sum(s["label"] == "M" for s in res.structures) == 2
    assert any("no counterpart on Hens' tile raster (added, unconfirmed)" in c for c in res.compare)


def test_no_turn_puts_12_at_the_top_of_a_callouts_frame_is_a_disagreement(ic):
    trace = _trace(twelve=(0.05, 0.5))  # "12" at the left edge: neither allowed turn brings it to the top
    res = ic.import_map(_map(), trace, None)
    assert not res.oriented and res.clock == [] and res.structures == []
    assert res.rows == L_ROWS  # the grid does not depend on the labels
    assert any("DISAGREEMENT" in r for r in res.refusals)


def test_grid_and_labels_turned_against_each_other(ic):
    """Seen in the real trace (Garden of Joy, Family Residence): the grid is the wiki shape turned 180 deg while
    the labels follow the sheet. The labels get their own turn - 12 at the top, M / S on the raster's."""
    trace = _turned(_trace(), ic, (2, False))
    e = trace["L Map"]
    e["labels"], e["buildings"] = _trace()["L Map"]["labels"], _trace()["L Map"]["buildings"]  # labels as drawn
    res = ic.import_map(_map(), trace, _raster(KINDS))
    assert res.oriented and res.rows == KINDS
    assert {it["text"]: it["pos_m"] for it in res.clock}["12"] == [16.0, 1.2]
    assert "turned against each other" in res.orient_note and "M / S on Hens' tile raster's" in res.orient_note
    # the same trace whose M / S sit elsewhere than the raster's: refused
    far = copy.deepcopy(trace)
    far["L Map"]["buildings"] = [["M", 0.55, 0.05, 0.95, 0.3], ["S", 0.0, 0.0, 0.1, 0.1]]
    res2 = ic.import_map(_map(), far, _raster(KINDS))
    assert not res2.oriented and any("do not sit on Hens' tile raster's" in r for r in res2.refusals)


def test_symmetric_shape_needs_independent_evidence(ic):
    rect = [[0, 0], [32, 0], [32, 24], [0, 24]]
    outline = {"image": "test_realm.l_map.outline.png", "px_to_m": [0.4, 0, 0, 0, 0.4, 0]}
    data = _map(bounds_polygon_m=rect, overlay=outline)
    trace = _trace(rows=["####"] * 3)
    res = ic.import_map(data, trace, None)
    assert not res.oriented and res.rows == ["####"] * 3 and res.clock == []
    # a wiki-diagram main building / shack where the trace's sit settles it
    lay = [
        {"id": "layout_main_building", "type": "main_building", "polygon_m": [[2, 2], [14, 2], [14, 14], [2, 14]],
         "solid": False, "fixed": False},
        {"id": "layout_killer_shack", "type": "killer_shack", "polygon_m": [[10, 17], [16, 17], [16, 23], [10, 23]],
         "solid": False, "fixed": False},
    ]  # fmt: skip
    data2 = _map(bounds_polygon_m=rect, overlay=outline, structures=data["structures"] + lay)
    res2 = ic.import_map(data2, trace, None)
    assert res2.oriented and res2.fit.t == (0, False)
    assert {s["id"] for s in res2.structures} == set()  # both kinds exist as layout_*: compared, not duplicated
    assert len(res2.compare) == 2 and all("agree" in c for c in res2.compare)


def test_raster_of_another_shape_is_not_used(ic):
    res = ic.import_map(_map(), _trace(), _raster(["eeee", "eMMe", "eSme"]))
    assert not res.raster_used and "DIFFERENT SHAPE" in res.raster_note and res.rows == L_ROWS


def test_apply_import_is_idempotent_and_keeps_authored_work(ic):
    data = _map()
    data["structures"].append(
        {"id": "layout_tile_marker", "type": "landmark", "polygon_m": [[5, 5], [6, 5], [6, 6]], "solid": False}
    )
    res = ic.import_map(data, _trace(), _raster(KINDS))
    src = [{"title": "trace", "url": "https://example.org/final.json", "accessed": "2026-12-14"}]
    once = ic.apply_import(data, res, "2026-12-14", src, "a raster")
    twice = ic.apply_import(once, ic.import_map(once, _trace(), _raster(KINDS)), "2026-12-14", src, "a raster")
    assert once == twice
    m = MapData.model_validate(once)
    assert m.status == "partial" and m.generators == [] and m.exit_gates == [] and m.hatches == []
    ids = [s.id for s in m.structures]
    assert ids[:2] == ["authored_rock", "layout_tile_marker"] and ids.count("callout_main_building") == 1
    assert m.tile_grid is not None and m.tile_grid.verified is False and m.tile_grid.rows == KINDS
    assert m.callouts is not None and m.callouts.verified is False and m.callouts.source
    assert m.notes.startswith("Stub note. [overlay registration]") and m.notes.count("[callout import]") == 1
    assert sum(1 for s in m.sources if s.title == "trace") == 1


class _FakeLayout:
    image = "x.official.png"
    confidence = 0.8
    confidence_label = "high"


def test_notes_paragraph_survives_the_other_tools(ic, monkeypatch):
    rego = _load_tool("register_overlays")
    el = _load_tool("extract_layout")
    monkeypatch.setattr(el, "describe_layout", lambda lay: "a layout.")
    data = _map()
    res = ic.import_map(data, _trace(), None)
    out = ic.apply_import(data, res, "2026-12-14", [], None)
    assert rego.CALLOUT_MARK == ic.NOTES_MARK == el.CALLOUT_MARK
    before, _, rest = out["notes"].partition(ic.NOTES_MARK)
    ours = ic.NOTES_MARK + rest
    # a later paragraph of another tool behind ours is kept when ours is rewritten
    joined = " ".join([before.strip(), ours, "[layout extraction] SOURCED: x."])
    again = ic._notes(joined, res, "2026-12-15")
    assert again.count("[callout import]") == 1 and again.endswith("[layout extraction] SOURCED: x.")
    # extract_layout's own rewrite keeps ours, last
    lay_text = el._notes(out["notes"], _FakeLayout(), "2026-12-15")
    assert lay_text.count("[callout import]") == 1 and lay_text.index("[layout extraction]") < lay_text.index(
        "[callout import]"
    )


def test_never_writes_candidates_or_touches_status(ic, tmp_path, monkeypatch):
    """The CLI on a synthetic maps folder: stub and verified maps are left alone byte for byte."""
    import json

    maps = tmp_path / "maps" / "test_realm"
    maps.mkdir(parents=True)
    partial = _map()
    stub = {"schema_version": 1, "id": "test_realm.stub", "name": "Stub", "realm": "Test", "status": "stub"}
    (maps / "l_map.json").write_text(json.dumps(partial), encoding="utf-8")
    (maps / "stub.json").write_text(json.dumps(stub), encoding="utf-8")
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    (overlays / "dataset.amel_callout_trace.json").write_text(json.dumps(_trace()), encoding="utf-8")
    import cv2

    cv2.imwrite(str(overlays / "test_realm.l_map.tiles.png"), _raster(KINDS))
    man = {
        "sites": {"s": {"name": "S", "home": "https://example.org/", "licence": "MIT"}},
        "maps": {},
        "datasets": {"amel_callout_trace": {"site": "s", "url": "https://example.org/final.json", "title": "trace"}},
    }
    (tmp_path / "sources.json").write_text(json.dumps(man), encoding="utf-8")
    monkeypatch.setattr(ic, "MAPS_DIR", tmp_path / "maps")
    fo = _load_tool("fetch_overlays")
    monkeypatch.setattr(fo, "MANIFEST", tmp_path / "sources.json")
    before_stub = (maps / "stub.json").read_bytes()
    assert ic.main(["--overlays", str(overlays), "--write"]) == 0
    assert (maps / "stub.json").read_bytes() == before_stub
    out = json.loads((maps / "l_map.json").read_text(encoding="utf-8"))
    assert out["status"] == "partial" and out["tile_grid"]["rows"] == KINDS
    assert not out.get("generators") and not out.get("exit_gates") and not out.get("hatches")
    first = (maps / "l_map.json").read_bytes()
    assert ic.main(["--overlays", str(overlays), "--write"]) == 0
    assert (maps / "l_map.json").read_bytes() == first


# --------------------------------------------------------------------------- committed data
def test_committed_callout_data_is_honest(registry):
    for m in registry.all():
        if m.callouts is None and m.tile_grid is None:
            continue
        if m.status == "synthetic":
            continue  # the Test Arena draws its own callouts for the UI scenes: test-only geometry
        assert m.status == "partial", m.id
        assert m.generators == [] and m.exit_gates == [] and m.hatches == [], m.id
        assert m.notes and "[callout import]" in m.notes, m.id
        if m.callouts is not None:
            assert m.callouts.verified is False and m.callouts.source, m.id
            for lab in [*m.callouts.clock, *m.callouts.zones, *m.callouts.words]:
                x, y = lab.pos_m
                assert -2 <= x <= m.width_m + 2 and -2 <= y <= m.height_m + 2, (m.id, lab)
        for s in m.structures:
            if s.id.startswith("callout_"):
                assert s.solid is False and s.fixed is False and s.label, (m.id, s.id)
        if m.tile_grid is not None:
            g = m.tile_grid
            assert g.verified is False and g.source and g.cell_m == 8.0, m.id
            assert len(g.rows[0]) * g.cell_m >= m.width_m and len(g.rows) * g.cell_m >= m.height_m, m.id
            n = sum(c != "." for r in g.rows for c in r)
            assert m.size_tiles_reported is None or abs(n - m.size_tiles_reported) <= 0.05 * m.size_tiles_reported + 2


def test_preview_draws_tile_grid_and_callouts(ic):
    op = _load_tool("overlay_preview")
    data = _map()
    out = ic.apply_import(data, ic.import_map(data, _trace(), _raster(KINDS)), "2026-12-14", [], "a raster")
    m = MapData.model_validate(out)
    with_labels = op.render(m, None, scale=4.0)
    without = op.render(m, None, scale=4.0, callouts=False)
    bare = op.render(MapData.model_validate(_map()), None, scale=4.0)
    assert with_labels.shape == without.shape == bare.shape
    assert not np.array_equal(with_labels, without) and not np.array_equal(without, bare)
