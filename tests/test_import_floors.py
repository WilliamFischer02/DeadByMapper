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
