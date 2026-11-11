"""tools/extract_layout.py on layout diagrams DRAWN IN CODE in the wiki diagrams' style (no wiki image
in git), the exit_gate_hints schema field, and the committed layout data's honesty."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from deadbymapper.world.map_model import MapData

ROOT = Path(__file__).resolve().parent.parent
PPM = 4.15  # the diagrams' common drawing scale (688 px images)


def _load_tool(name: str):
    sys.path.insert(0, str(ROOT / "tools"))
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.fixture(scope="module")
def el():
    return _load_tool("extract_layout")


# --------------------------------------------------------------------------- a diagram drawn in code
# BGR colours sampled from the diagrams' style (dark teal floor, teal tiles, brown main building, grey
# shack, green gate bars, grey walls, near-black background)
FLOOR, TEAL, TEAL_EDGE = (35, 34, 27), (57, 58, 30), (120, 120, 88)
BROWN, SHACK_GREY, WALL = (40, 58, 88), (66, 66, 66), (60, 60, 60)
GREEN, WHITE, BG = (27, 76, 37), (245, 245, 245), (12, 12, 12)

L_POLY = [(0, 0), (96, 0), (96, 64), (64, 64), (64, 112), (0, 112)]  # asymmetric: one fit only
L_SCENE = {
    "main_building": [(16, 16, 48, 48)],
    "killer_shack": [(16, 80, 32, 96)],
    "tile": [(64, 16, 80, 32), (80, 16, 96, 32), (32, 64, 48, 80)],  # two adjacent tiles share an edge
    "gates": [((40, 0), (52, 0)), ((0, 90), (0, 102)), ((96, 26), (96, 38))],  # north, west, east
}


def draw_diagram(poly, scene, origin=(110, 90), k: int = 0, flip: bool = False) -> np.ndarray:
    img = np.full((688, 688, 3), BG, np.uint8)
    rng = np.random.default_rng(1)

    def px(p):
        return (int(round(origin[0] + p[0] * PPM)), int(round(origin[1] + p[1] * PPM)))

    pts = np.array([px(p) for p in poly], np.int32)
    cv2.fillPoly(img, [pts], FLOOR)
    cv2.polylines(img, [pts], True, WALL, 7)
    for x0, y0, x1, y1 in scene["tile"]:
        cv2.rectangle(img, px((x0, y0)), px((x1, y1)), TEAL, -1)
        cv2.rectangle(img, px((x0, y0)), px((x1, y1)), TEAL_EDGE, 2)
    for x0, y0, x1, y1 in scene["main_building"]:
        cv2.rectangle(img, px((x0 + 0.5, y0 + 0.5)), px((x1 - 0.5, y1 - 0.5)), BROWN, -1)
        cv2.rectangle(img, px((x0 + 9, y0 + 9)), px((x1 - 9, y1 - 7)), WHITE, -1)  # the house icon
    for x0, y0, x1, y1 in scene["killer_shack"]:
        cv2.rectangle(img, px((x0 + 0.5, y0 + 0.5)), px((x1 - 0.5, y1 - 0.5)), SHACK_GREY, -1)
        cv2.rectangle(img, px((x0 + 4, y0 + 4)), px((x1 - 4, y1 - 5)), WHITE, -1)  # the shack icon
        cv2.rectangle(img, px((x0 + 6, y0 + 7)), px((x0 + 8, y1 - 5)), (20, 20, 20), -1)  # its dark door
    for a, b in scene["gates"]:
        (ax, ay), (bx, by) = px(a), px(b)
        cv2.rectangle(img, (min(ax, bx) - 2 * (ax == bx), min(ay, by) - 2 * (ay == by)),
                      (max(ax, bx) + 2 * (ax == bx), max(ay, by) + 2 * (ay == by)), GREEN, -1)  # fmt: skip
        # the exit icon outside the wall
        n = (
            np.array([0.0, -1.0])
            if a[1] == b[1] == 0
            else np.array([-1.0, 0.0])
            if a[0] == b[0] == 0
            else np.array([1.0, 0.0])
        )
        c = (np.array(a) + np.array(b)) / 2 + 6 * n
        cv2.rectangle(img, px(c - 2), px(c + 2), WHITE, 2)
    # a little texture, like the real diagrams' grunge
    noise = rng.integers(-3, 4, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = np.rot90(img, k)
    if flip:
        img = img[:, ::-1]
    return np.ascontiguousarray(img)


def _bbox(poly):
    a = np.asarray(poly, float)
    return float(a[:, 0].max()), float(a[:, 1].max())


def _rects(lay, kind):
    return sorted((r.x0, r.y0, r.x1, r.y1) for r in lay.rects if r.kind == kind)


# --------------------------------------------------------------------------- extraction
@pytest.mark.parametrize("k,flip", [(0, False), (1, False), (2, True)])
def test_extracts_drawn_diagram_in_any_orientation(el, k, flip):
    img = draw_diagram(L_POLY, L_SCENE, k=k, flip=flip)
    W, H = _bbox(L_POLY)
    lay = el.extract(img, L_POLY, W, H, "t.t", "t.png")
    assert lay.fit.iou > 0.95 and lay.fit.aniso < 0.02
    assert _rects(lay, "main_building") == [(16, 16, 48, 48)]
    assert _rects(lay, "killer_shack") == [(16, 80, 32, 96)]
    assert _rects(lay, "tile") == sorted(L_SCENE["tile"])  # the adjacent pair is split into two cells
    assert lay.grid.snapped and (lay.grid.phase_x, lay.grid.phase_y) == (0, 0)
    gates = {g.edge: g for g in lay.gates}
    assert set(gates) == {"north", "west", "east"}
    assert gates["north"].facing_deg == 0 and abs(gates["north"].pos_m[0] - 46) < 1.0
    assert gates["west"].facing_deg == 270 and abs(gates["west"].pos_m[1] - 96) < 1.0
    assert gates["east"].facing_deg == 90 and abs(gates["east"].pos_m[1] - 32) < 1.0
    assert all(abs(g.length_m - 12) < 1.5 for g in lay.gates)
    assert lay.left_out == [] and lay.confidence >= 0.7


def test_refuses_when_outline_does_not_match(el):
    img = draw_diagram(L_POLY, L_SCENE)
    other = [(0, 0), (128, 0), (128, 64), (0, 64)]
    with pytest.raises(el.RefusalError, match="does not match"):
        el.extract(img, other, 128, 64)


def test_refuses_unusual_style(el):
    img = np.full((688, 688, 3), (12, 12, 12), np.uint8)
    cv2.rectangle(img, (100, 100), (500, 560), (200, 40, 200), -1)  # a purple map: not this style
    with pytest.raises(el.RefusalError):
        el.extract(img, L_POLY, *_bbox(L_POLY))


RECT_POLY = [(0, 0), (128, 0), (128, 96), (0, 96)]
RECT_SCENE = {
    "main_building": [(16, 16, 48, 48)],
    "killer_shack": [(96, 64, 112, 80)],
    "tile": [(64, 16, 80, 32)],
    "gates": [((40, 0), (52, 0))],
}


def test_symmetric_outline_is_refused_without_a_tiebreak(el):
    img = draw_diagram(RECT_POLY, RECT_SCENE)
    with pytest.raises(el.RefusalError, match="ambiguous"):
        el.extract(img, RECT_POLY, 128, 96)


def test_symmetric_outline_settled_by_landmark_boxes(el):
    img = draw_diagram(RECT_POLY, RECT_SCENE)
    R = el.RASTER_PPM
    boxes = np.zeros((int(96 * R), int(128 * R)), bool)
    boxes[int(22 * R) : int(42 * R), int(22 * R) : int(42 * R)] = True  # "M" box inside the main building
    boxes[int(67 * R) : int(77 * R), int(99 * R) : int(109 * R)] = True  # "S" box inside the shack
    lay = el.extract(img, RECT_POLY, 128, 96, landmark_boxes_m=boxes)
    assert _rects(lay, "main_building") == [(16, 16, 48, 48)]
    assert _rects(lay, "killer_shack") == [(96, 64, 112, 80)]
    assert lay.tiebreak and "landmark boxes" in lay.tiebreak
    # boxes that sit on neither option's landmarks settle nothing
    with pytest.raises(el.RefusalError, match="do not settle"):
        el.extract(img, RECT_POLY, 128, 96, landmark_boxes_m=np.zeros_like(boxes))


def test_landmark_outside_outline_refuses(el):
    """A diagram of a slightly different layout version: one more cell of floor, the shack on it."""
    scene = copy.deepcopy(L_SCENE)
    scene["killer_shack"] = [(72, 60, 88, 76)]  # mostly where the outline says "outside"
    drawn = [(0, 0), (96, 0), (96, 80), (64, 80), (64, 112), (0, 112)]  # 16 m more floor at x 64-96
    img = draw_diagram(drawn, scene)
    with pytest.raises(el.RefusalError, match="different layouts"):
        el.extract(img, L_POLY, *_bbox(L_POLY))


def test_gate_on_outline_geometry(el):
    poly = np.array(L_POLY, float)
    g = el.gate_on_outline(np.array([40.0, 0.4]), np.array([52.0, 0.4]), poly)
    assert g is not None and g.edge == "north" and g.facing_deg == 0 and g.pos_m == (46.0, 0.0)
    # the inner corner edge (64,64)-(96,64) faces south (outward = +y)
    g = el.gate_on_outline(np.array([74.0, 64.3]), np.array([86.0, 64.3]), poly)
    assert g is not None and g.edge == "south" and g.facing_deg == 180
    assert el.gate_on_outline(np.array([40.0, 8.0]), np.array([52.0, 8.0]), poly) is None  # inside: no wall
    assert el.gate_on_outline(np.array([90.0, 0.0]), np.array([102.0, 0.0]), poly) is None  # past a corner


# --------------------------------------------------------------------------- JSON update
def _partial_map() -> dict:
    return {
        "schema_version": 1,
        "id": "t_realm.t_map",
        "name": "T Map",
        "realm": "T",
        "status": "partial",
        "width_m": 96.0,
        "height_m": 112.0,
        "bounds_polygon_m": [list(p) for p in L_POLY],
        "structures": [
            {"id": "authored_rock", "type": "blocker", "polygon_m": [[1, 1], [2, 1], [2, 2]], "solid": True}
        ],
        "notes": "Stub note. [overlay registration] SOURCED: x.",
    }


def test_apply_layout_keeps_authored_never_touches_exit_gates(el):
    lay = el.extract(draw_diagram(L_POLY, L_SCENE), L_POLY, 96, 112, "t_realm.t_map", "t.png")
    src = {"title": "T - official layout diagram", "url": "https://example.org/t", "accessed": "2026-11-10"}
    out = el.apply_layout(_partial_map(), lay, src, "2026-11-10")
    m = MapData.model_validate(out)
    assert m.exit_gates == [] and len(m.exit_gate_hints) == 3
    assert m.structures[0].id == "authored_rock"
    for s in m.structures[1:]:
        assert s.id.startswith("layout_") and s.solid is False and s.fixed is False
    assert {s.type for s in m.structures[1:]} == {"main_building", "killer_shack"}
    assert len(m.tile_slots) == 3 and all(t.size_m == (16.0, 16.0) for t in m.tile_slots)
    assert m.status == "partial" and m.verified_patch is None
    assert m.notes and m.notes.startswith("Stub note. [overlay registration]") and "[layout extraction]" in m.notes
    assert "UNVERIFIED" in m.notes and "NOT exit_gates" in m.notes
    assert any(s.url == "https://example.org/t" for s in m.sources)
    again = el.apply_layout(out, lay, src, "2026-11-10")  # idempotent
    assert again == out


def test_register_overlays_keeps_the_layout_paragraph(el):
    ro = _load_tool("register_overlays")
    lay = el.extract(draw_diagram(L_POLY, L_SCENE), L_POLY, 96, 112, "t_realm.t_map", "t.png")
    data = el.apply_layout(_partial_map(), lay, None, "2026-11-10")
    reg = ro.Registration("t_realm.t_map", 168.0, np.array(L_POLY, float), 96.0, 112.0, 20.0, "t.outline.png",
                          "outline", (0.4, 0, 0, 0, 0.4, 0), (240, 280), None, None, "")  # fmt: skip
    out = ro.apply_registration(data, reg, "attr", "2026-11-10", [])
    assert out["notes"].count("[layout extraction]") == 1 and out["notes"].count("[overlay registration]") == 1
    assert out["notes"].index("[overlay registration]") < out["notes"].index("[layout extraction]")


def test_preview_draws_layout(el):
    op = _load_tool("overlay_preview")
    img = draw_diagram(L_POLY, L_SCENE)
    lay = el.extract(img, L_POLY, 96, 112)
    m = MapData.model_validate(el.apply_layout(_partial_map(), lay, None, "2026-11-10"))
    canvas = op.render(m, None, background=(img, tuple(lay.fit.px_to_m[:2].reshape(-1))))
    assert canvas.shape[0] > 600 and canvas.std() > 5


# --------------------------------------------------------------------------- schema field
def test_exit_gate_hints_validation():
    base = _partial_map()
    hint = {"id": "layout_gate_1", "pos_m": [46.0, 0.0], "facing_deg": 0.0, "edge": "north", "sigma_m": 4.0}
    MapData.model_validate({**base, "exit_gate_hints": [hint]})
    with pytest.raises(ValidationError, match="duplicate"):
        MapData.model_validate({**base, "exit_gate_hints": [hint, hint]})
    with pytest.raises(ValidationError, match="unknown floor"):
        MapData.model_validate({**base, "exit_gate_hints": [{**hint, "floor": "upper"}]})
    with pytest.raises(ValidationError, match="outside the map bbox"):
        MapData.model_validate({**base, "exit_gate_hints": [{**hint, "pos_m": [300.0, 0.0]}]})
    assert MapData.model_validate(base).exit_gate_hints == []


# --------------------------------------------------------------------------- committed data
def test_committed_layouts_are_honest(registry):
    """Layout data from the diagrams: never exit_gates, never verified, unfixed and walkable, explained."""
    with_layout = [m for m in registry.all() if any(s.id.startswith("layout_") for s in m.structures)]
    for m in registry.all():
        assert not any(c.id.startswith("layout_") for c in m.exit_gates), f"{m.id}: a diagram bar became a candidate"
        hints = {tuple(h.pos_m) for h in m.exit_gate_hints}
        assert not hints & {tuple(c.pos_m) for c in m.exit_gates}, f"{m.id}: hint copied into exit_gates"
    for m in with_layout:
        assert m.status == "partial" and m.verified_patch is None, m.id
        assert m.exit_gates == [] and m.generators == [], m.id
        for s in m.structures:
            if s.id.startswith("layout_"):
                assert s.solid is False and s.fixed is False, (m.id, s.id)
        for t in m.tile_slots:
            assert t.id.startswith("layout_") and t.size_m == (16.0, 16.0), (m.id, t.id)
        for h in m.exit_gate_hints:
            assert h.id.startswith("layout_") and h.edge in ("north", "south", "east", "west"), (m.id, h.id)
        assert m.notes and "[layout extraction]" in m.notes and "UNVERIFIED" in m.notes, m.id
        assert any("official layout diagram" in s.title for s in m.sources), m.id
        # every layout rectangle lies inside the playable outline
        assert m.bounds_polygon_m is not None
        poly = np.asarray(m.bounds_polygon_m, np.float32).reshape(-1, 1, 2)
        for t in m.tile_slots:
            cx, cy = t.origin_m[0] + t.size_m[0] / 2, t.origin_m[1] + t.size_m[1] / 2
            assert cv2.pointPolygonTest(poly, (cx, cy), False) > 0, (m.id, t.id)


def test_no_diagram_image_in_git():
    """The diagrams are third-party images: nothing of them may be committed."""
    tracked = (ROOT / "data").rglob("*")
    bad = [p for p in tracked if p.is_file() and ("official" in p.name and p.suffix.lower() in (".png", ".webp"))]
    assert bad == []
    for p in (ROOT / "data" / "maps").rglob("*.json"):
        text = p.read_text(encoding="utf-8")
        assert "base64" not in text and "data:image" not in text, p
    assert json.loads((ROOT / "data" / "schemas" / "map.schema.json").read_text(encoding="utf-8"))
