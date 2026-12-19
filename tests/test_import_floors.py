"""tools/import_floors.py on per-floor drawings made in code (no third-party image)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import import_floors as F  # noqa: E402, N812

BG = (0x69, 0x69, 0x69)
FLOOR = (0xB8, 0xB8, 0xB8)
MAP_ID = "test_realm.two_floor"


def _canvas(w: int = 300, h: int = 300) -> np.ndarray:
    return np.full((h, w, 3), BG, np.uint8)


def _hatch(img: np.ndarray, x0: int, y0: int, w: int, h: int) -> None:
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (0, 0, 0), 1)
    for x in range(x0, x0 + w, 4):
        img[y0 : y0 + h, x : x + 2] = 0


def _green(img: np.ndarray, x0: int, y0: int, w: int = 12, h: int = 12) -> None:
    for y in range(y0, y0 + h, 3):
        img[y : y + 2, x0 : x0 + w] = (0x37, 0x9D, 0x0E)


def _square_floor(img: np.ndarray, x0: int, y0: int, side: int) -> None:
    cv2.rectangle(img, (x0, y0), (x0 + side - 1, y0 + side - 1), FLOOR, -1)
    cv2.rectangle(img, (x0, y0), (x0 + side - 1, y0 + side - 1), (0, 0, 0), 2)


def _same_canvas_pair(folder: Path) -> None:
    lo = _canvas()
    _square_floor(lo, 50, 50, 200)
    _hatch(lo, 60, 60, 26, 40)
    lo[49:52, 140:160] = (0x00, 0xF2, 0xFF)  # exit gate on the top wall
    up = _canvas()
    _square_floor(up, 50, 50, 200)
    cv2.rectangle(up, (110, 110), (189, 189), BG, -1)  # courtyard: not part of the upper floor
    cv2.rectangle(up, (110, 110), (189, 189), (0, 0, 0), 2)
    _hatch(up, 60, 60, 26, 40)
    up[215:225, 215:225] = (0x13, 0x0B, 0xDC)  # a hole
    cv2.imwrite(str(folder / f"{MAP_ID}.outline_lower.png"), lo)
    cv2.imwrite(str(folder / f"{MAP_ID}.outline_upper.png"), up)


def _spec(upper_tiles: float, registration: str = "same_canvas") -> F.MapSpec:
    return F.MapSpec(
        floors=(
            F.FloorSrc("ground", "outline_lower", 64.0, "Lower"),
            F.FloorSrc("upper", "outline_upper", upper_tiles, "Upper"),
        ),
        scale="area_of_lowest",
        registration=registration,  # type: ignore[arg-type]
        area_tol=0.05,
    )


def test_same_canvas_floors_share_one_frame(tmp_path):
    _same_canvas_pair(tmp_path)
    # 200 px drawn = 199 px on the wall centre line; 64 sqT -> 8 x 8 tiles; the courtyard is 80 / 199 * 64 m wide
    hole_tiles = (80 / 199 * 8) ** 2
    imp = F.build(MAP_ID, _spec(64.0 - hole_tiles), tmp_path)
    g, u = imp.floors
    assert F.polygon_area(g.poly_m) == pytest.approx(64 * 64, rel=0.02)
    assert imp.width_m == pytest.approx(64.0, abs=0.6) and imp.height_m == pytest.approx(64.0, abs=0.6)
    assert len(u.holes_m) == 1 and F.polygon_area(u.holes_m[0]) == pytest.approx(hole_tiles * 64, rel=0.08)
    stairs = [c for c in imp.connectors if c["kind"] == "stairs"]
    drops = [c for c in imp.connectors if c["kind"] == "drop"]
    assert len(stairs) == 1 and stairs[0]["lower"]["pos_m"] == stairs[0]["upper"]["pos_m"]
    assert len(drops) == 1 and drops[0]["direction"] == "down"
    assert drops[0]["lower"]["pos_m"] == drops[0]["upper"]["pos_m"]
    assert len(imp.gate_hints) == 1
    gate = imp.gate_hints[0]
    assert gate["floor"] == "ground" and gate["facing_deg"] == 0.0 and gate["edge"] == "north"
    assert all(c["id"].startswith(F.PREFIX) for c in imp.connectors)


def test_refuses_when_an_area_disagrees_with_the_published_one(tmp_path):
    _same_canvas_pair(tmp_path)
    with pytest.raises(ValueError, match="area"):
        F.build(MAP_ID, _spec(30.0), tmp_path)


def test_refuses_floors_that_are_not_on_the_same_canvas(tmp_path):
    _same_canvas_pair(tmp_path)
    up = _canvas()
    _square_floor(up, 70, 50, 200)
    cv2.imwrite(str(tmp_path / f"{MAP_ID}.outline_upper.png"), up)
    with pytest.raises(ValueError, match="outer wall"):
        F.build(MAP_ID, _spec(64.0), tmp_path)


def test_overlap_registration_finds_the_shift_and_checks_it_by_stairs(tmp_path):
    lo = _canvas(360, 360)
    cv2.rectangle(lo, (100, 100), (259, 259), FLOOR, -1)
    cv2.rectangle(lo, (100, 100), (259, 259), (0, 0, 0), 2)
    cv2.rectangle(lo, (80, 220), (101, 240), FLOOR, -1)  # an annex makes the shape unambiguous
    cv2.rectangle(lo, (80, 220), (101, 240), (0, 0, 0), 2)
    up = _canvas(360, 360)
    cv2.rectangle(up, (90, 90), (249, 249), FLOOR, -1)
    cv2.rectangle(up, (90, 90), (249, 249), (0, 0, 0), 2)
    cv2.rectangle(up, (250, 130), (279, 160), FLOOR, -1)  # a wing only upstairs
    cv2.rectangle(up, (249, 130), (279, 160), (0, 0, 0), 2)
    for x, y in ((120, 120), (200, 130), (150, 210)):
        _green(lo, x, y)
        _green(up, x - 10, y - 10)
    cv2.imwrite(str(tmp_path / f"{MAP_ID}.outline_lower.png"), lo)
    cv2.imwrite(str(tmp_path / f"{MAP_ID}.outline_upper.png"), up)
    lo_tiles = (159 * 159 + 21 * 20) / 400.0
    up_tiles = (159 * 159 + 30 * 30) / 400.0
    spec = F.MapSpec(
        floors=(
            F.FloorSrc("ground", "outline_lower", lo_tiles, "L"),
            F.FloorSrc("upper", "outline_upper", up_tiles, "U"),
        ),
        scale="area_of_lowest",
        registration="overlap",
        area_tol=0.05,
    )
    imp = F.build(MAP_ID, spec, tmp_path)
    assert any("shifted (+10, +10)" in c for c in imp.checks)
    assert sum(c["kind"] == "stairs" for c in imp.connectors) == 3
    # the footprint holds both the annex (ground only) and the wing (upper only)
    g, u = imp.floors
    assert imp.width_m > float(np.ptp(g.poly_m[:, 0])) and imp.width_m > float(np.ptp(u.poly_m[:, 0]))


def _map_dict() -> dict:
    return {
        "schema_version": 1,
        "id": MAP_ID,
        "name": "Two Floor",
        "realm": "Test",
        "status": "stub",
        "kind": "indoor",
        "floors": [{"id": "ground", "name": "Ground"}, {"id": "upper", "name": "Upper"}],
        "exit_gate_hints": [
            {"id": "authored_gate", "pos_m": [1.0, 0.0], "floor": "ground", "sigma_m": 2.0},
        ],
        "connectors": [],
        "sources": [],
    }


def test_apply_keeps_authored_entries_is_idempotent_and_never_touches_verified(tmp_path):
    _same_canvas_pair(tmp_path)
    hole_tiles = (80 / 199 * 8) ** 2
    spec = _spec(64.0 - hole_tiles)
    imp = F.build(MAP_ID, spec, tmp_path)
    once = F.apply_import(_map_dict(), imp, spec, [{"title": "t", "url": "u"}], "wiki", "2026-12-14")
    twice = F.apply_import(once, imp, spec, [{"title": "t", "url": "u"}], "wiki", "2026-12-14")
    assert once == twice
    assert once["status"] == "partial" and once["bounds_polygon_m"]
    assert once["exit_gate_hints"][0]["id"] == "authored_gate"
    assert all(f["verified"] is False for f in once["floors"])
    assert once["notes"].count(F.NOTES_MARK) == 1
    with pytest.raises(ValueError, match="never touched"):
        F.apply_import({**once, "status": "verified"}, imp, spec, [], "wiki", "2026-12-14")


def test_outward_heading_names_the_wall():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert F.outward_heading(sq, np.array([5.0, 0.0])) == (0.0, "north")
    assert F.outward_heading(sq, np.array([10.0, 5.0])) == (90.0, "east")
    assert F.outward_heading(sq[::-1], np.array([5.0, 10.0])) == (180.0, "south")
    assert F.outward_heading(sq, np.array([0.0, 5.0])) == (270.0, "west")


# ------------------------------------------------------------------ m22: scale from Hens' raster, closed parts, legends
BLUE = (0x98, 0x78, 0x5A)  # an RPD-like floor colour (BGR)
CLOSED = (0x59, 0x51, 0xF0)  # an RPD-like "closed on this map" red (BGR)
L_SHAPE = [(0, 0), (12, 0), (12, 6), (6, 6), (6, 10), (0, 10)]  # tiles


def _wiki_l(img: np.ndarray, x0: int, y0: int, px_per_tile: float, colour=BLUE) -> None:
    pts = np.array([[x0 + x * px_per_tile, y0 + y * px_per_tile] for x, y in L_SHAPE], np.int32)
    cv2.fillPoly(img, [pts], colour)
    cv2.polylines(img, [pts], True, (0, 0, 0), 2)


def _hens_l(path: Path, frame: int = 20) -> None:
    """A Hens-style 'no numbers' raster of the L: 100 px per 8 m tile, black + light wall lines outside the floor."""
    inset = 2 * frame
    w, h = 12 * 100 + 2 * inset, 10 * 100 + 2 * inset
    img = np.zeros((h, w, 4), np.uint8)
    pts = np.array([[inset + x * 100, inset + y * 100] for x, y in L_SHAPE], np.int32)
    sil = np.zeros((h, w), np.uint8)
    cv2.fillPoly(sil, [pts], 1)
    sil = cv2.dilate(sil, np.ones((2 * inset + 1, 2 * inset + 1), np.uint8))
    img[sil > 0] = (0, 0, 0, 255)
    light = cv2.dilate(cv2.fillPoly(np.zeros((h, w), np.uint8), [pts], 1), np.ones((2 * frame + 1,) * 2, np.uint8))
    img[light > 0] = (0xE6, 0xE6, 0xE6, 255)
    floor = cv2.fillPoly(np.zeros((h, w), np.uint8), [pts], 1)
    img[floor > 0] = (0x11, 0x11, 0x11, 255)
    cv2.imwrite(str(path), img)


def _rpd_like(folder: Path, map_id: str = MAP_ID, px_per_tile: float = 16.0) -> None:
    lo = _canvas(320, 260)
    _wiki_l(lo, 40, 40, px_per_tile)
    cv2.rectangle(lo, (40 + 12 * 16 + 2, 40), (40 + 12 * 16 + 40, 120), CLOSED, -1)  # a closed wing: never floor
    _hatch(lo, 60, 60, 28, 14)
    _hatch(lo, 120, 90, 28, 14)
    lo[39:42, 80:110] = (0x00, 0xF2, 0xFF)  # an exit-gate bar on the north wall
    lo[200:216, 250:266] = (0x00, 0xF2, 0xFF)  # a legend swatch (square): not a gate
    up = _canvas(320, 260)
    cv2.rectangle(up, (40, 40), (40 + 8 * 16, 40 + 6 * 16), BLUE, -1)
    cv2.rectangle(up, (40, 40), (40 + 8 * 16, 40 + 6 * 16), (0, 0, 0), 2)
    _hatch(up, 60, 60, 28, 14)
    _hatch(up, 120, 90, 28, 14)
    cv2.imwrite(str(folder / f"{map_id}.outline_lower.png"), lo)
    cv2.imwrite(str(folder / f"{map_id}.outline_upper.png"), up)
    _hens_l(folder / f"{map_id}.tiles.webp")


def _rpd_spec(**over) -> F.MapSpec:
    kw = dict(
        floors=(
            F.FloorSrc("ground", "outline_lower", None, "Lower", colours=(BLUE,)),
            F.FloorSrc("upper", "outline_upper", None, "Upper", colours=(BLUE,)),
        ),
        scale="hens_raster",
        registration="same_canvas_stairs",
        area_tol=0.05,
        green_stairs=False,
        red_drops=False,
        min_stair_px=(12, 25),
        hatch_open=3,
        stair_pad_m=1.0,
    )
    kw.update(over)
    return F.MapSpec(**kw)


def test_hens_raster_gives_the_scale_and_closed_parts_and_swatches_are_left_out(tmp_path):
    _rpd_like(tmp_path)
    imp = F.build(MAP_ID, _rpd_spec(), tmp_path)
    # 16 px per tile on the drawing, the raster at 100 px per 8 m tile: 0.5 m per drawing px
    assert imp.m_per_px == pytest.approx(0.5, rel=0.02)
    g, u = imp.floors
    assert imp.width_m == pytest.approx(96.0, abs=2.0) and imp.height_m == pytest.approx(
        80.0, abs=2.0
    )  # no closed wing
    assert F.polygon_area(g.poly_m) == pytest.approx((12 * 6 + 6 * 4) * 64, rel=0.04)
    assert g.tiles_published is None and u.tiles_published is None
    assert sum(c["kind"] == "stairs" for c in imp.connectors) == 2
    assert len(imp.gate_hints) == 1 and imp.gate_hints[0]["edge"] == "north"
    assert imp.hens is not None and imp.hens.iou > 0.95 and imp.hens.k == 0
    assert any("raster fit" in c for c in imp.checks)


def test_hens_raster_with_another_stroke_width_is_refused(tmp_path):
    _rpd_like(tmp_path)
    _hens_l(tmp_path / f"{MAP_ID}.tiles.webp", frame=15)  # Trickster's Delusion is drawn like this
    with pytest.raises(ValueError, match="outer frame"):
        F.build(MAP_ID, _rpd_spec(), tmp_path)


def test_hens_raster_of_another_shape_is_refused(tmp_path):
    _rpd_like(tmp_path)
    sq = np.zeros((1080, 1080, 4), np.uint8)
    sq[:, :] = (0, 0, 0, 255)
    sq[20:1060, 20:1060] = (0xE6, 0xE6, 0xE6, 255)
    sq[40:1040, 40:1040] = (0x11, 0x11, 0x11, 255)
    cv2.imwrite(str(tmp_path / f"{MAP_ID}.tiles.webp"), sq)
    with pytest.raises(ValueError, match="fit not accepted"):
        F.build(MAP_ID, _rpd_spec(hens_min_iou=0.9), tmp_path)


def test_one_canvas_needs_two_staircases_at_the_same_pixels(tmp_path):
    _rpd_like(tmp_path)
    up = _canvas(320, 260)
    cv2.rectangle(up, (40, 40), (40 + 8 * 16, 40 + 6 * 16), BLUE, -1)
    _hatch(up, 60, 60, 28, 14)  # only one of the two
    cv2.imwrite(str(tmp_path / f"{MAP_ID}.outline_upper.png"), up)
    with pytest.raises(ValueError, match="two are needed"):
        F.build(MAP_ID, _rpd_spec(), tmp_path)


def test_a_legend_box_over_the_floor_is_floor_not_a_hole(tmp_path):
    _rpd_like(tmp_path)
    lo = cv2.imread(str(tmp_path / f"{MAP_ID}.outline_lower.png"))
    cv2.rectangle(lo, (80, 150), (110, 180), BG, -1)  # a legend box drawn over the floor
    cv2.imwrite(str(tmp_path / f"{MAP_ID}.outline_lower.png"), lo)
    holed = F.build(MAP_ID, _rpd_spec(), tmp_path)
    assert len(holed.floors[0].holes_m) == 1
    filled = _rpd_spec(
        floors=(
            F.FloorSrc("ground", "outline_lower", None, "Lower", colours=(BLUE,), fill_px=((80, 150, 31, 31),)),
            F.FloorSrc("upper", "outline_upper", None, "Upper", colours=(BLUE,)),
        )
    )
    assert F.build(MAP_ID, filled, tmp_path).floors[0].holes_m == []


def test_canvas_of_borrows_the_scale_only_from_the_same_building(tmp_path, monkeypatch):
    _rpd_like(tmp_path, "a.wing")
    _rpd_like(tmp_path, "a.full")
    monkeypatch.setitem(F.SPECS, "a.wing", _rpd_spec())
    full = _rpd_spec(scale="canvas_of", canvas_of=("a.wing",))
    with pytest.raises(ValueError, match="not known"):
        F.build("a.full", full, tmp_path, {})
    wing = F.build("a.wing", F.SPECS["a.wing"], tmp_path)
    imp = F.build("a.full", full, tmp_path, {"a.wing": wing.m_per_px})
    assert imp.m_per_px == pytest.approx(wing.m_per_px)
    other = _canvas(320, 260)
    _wiki_l(other, 40, 40, 16.0)
    _hatch(other, 60, 150, 28, 14)  # the stairs elsewhere: another building, or another canvas
    _hatch(other, 150, 60, 28, 14)
    cv2.imwrite(str(tmp_path / "a.full.outline_lower.png"), other)
    with pytest.raises(ValueError, match="same pixels"):
        F.build("a.full", full, tmp_path, {"a.wing": wing.m_per_px})


def test_one_drawing_of_two_floors(tmp_path):
    img = _canvas(320, 260)
    _wiki_l(img, 40, 40, 16.0, colour=FLOOR)
    green = (0x33, 0x7B, 0x14)
    cv2.rectangle(img, (50, 50), (110, 100), green, -1)  # the upper floor, drawn over the ground floor
    _hatch(img, 60, 60, 20, 26)
    cv2.imwrite(str(tmp_path / f"{MAP_ID}.outline.png"), img)
    _hens_l(tmp_path / f"{MAP_ID}.tiles.webp")
    spec = F.MapSpec(
        floors=(
            F.FloorSrc("ground", "outline", None, "Both"),
            F.FloorSrc("upper", "outline", None, "Upper (green)", colours=(green,)),
        ),
        scale="hens_raster",
        registration="one_drawing",
        area_tol=0.05,
        green_stairs=False,
    )
    imp = F.build(MAP_ID, spec, tmp_path)
    g, u = imp.floors
    assert F.polygon_area(u.poly_m) < 0.25 * F.polygon_area(g.poly_m)
    st = [c for c in imp.connectors if c["kind"] == "stairs"]
    assert len(st) == 1 and st[0]["lower"]["pos_m"] == st[0]["upper"]["pos_m"] and "not told apart" in st[0]["note"]


def test_apply_without_published_areas_keeps_the_map_size_and_says_where_the_scale_comes_from(tmp_path):
    _rpd_like(tmp_path)
    spec = _rpd_spec()
    imp = F.build(MAP_ID, spec, tmp_path)
    d = {**_map_dict(), "size_tiles_reported": 138.0}
    out = F.apply_import(d, imp, spec, [], "wiki", "2026-12-19")
    assert out["size_tiles_reported"] == 138.0  # not replaced by a sum of unknowns
    assert all(f["size_tiles_reported"] is None for f in out["floors"])
    assert "SCALE UNVERIFIED" in out["notes"] and "Hens" in out["notes"]
    assert "no area published" in out["floors"][0]["source"]
