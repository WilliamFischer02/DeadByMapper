"""3-D map scaffold (ui/map3d, lane m12/map3d): the cut-away rule, the stair hysteresis, honest inputs, the
projection, the model library - and that none of it is reachable from the shipped UI."""

from __future__ import annotations

import itertools
import math
import re
from pathlib import Path

import pytest

from deadbymapper.ui.map3d import mesh
from deadbymapper.ui.map3d.project import PAINT, Camera, project_scene
from deadbymapper.ui.map3d.scene import (
    STAIR_BAND,
    PlacedPart,
    PlayerLevel,
    Scene,
    SceneObject,
    ViewLevel,
    build_scene,
    cut_away,
    stair_upper_shown,
    view_level,
)
from deadbymapper.ui.theme import OKABE_ITO
from deadbymapper.world.map_registry import MapRegistry

SRC = Path(__file__).resolve().parent.parent / "src" / "deadbymapper"


@pytest.fixture(scope="module")
def reg() -> MapRegistry:
    return MapRegistry.load()


@pytest.fixture(scope="module")
def midwich(reg):
    return reg.get("silent_hill.midwich_elementary_school")


@pytest.fixture(scope="module")
def arena(reg):
    return reg.get("test_realm.test_arena")


@pytest.fixture(scope="module")
def thompson(reg):
    return reg.get("coldwind_farm.thompson_house")


def _by_owner(scene: Scene, owner: str) -> list[PlacedPart]:
    return [p for p in scene.parts if p.owner == owner]


# ------------------------------------------------------------------------------------- the halfway switch
def test_upper_floor_switches_at_the_halfway_point_with_hysteresis():
    assert stair_upper_shown(0.0, False) is False
    assert stair_upper_shown(1.0, False) is True
    assert stair_upper_shown(0.5 + STAIR_BAND, False) is True
    assert stair_upper_shown(0.5 - STAIR_BAND, True) is False
    # inside the band it keeps what it was - from either side
    for p in (0.45, 0.5, 0.55):
        assert stair_upper_shown(p, False) is False
        assert stair_upper_shown(p, True) is True


def test_a_landing_at_the_halfway_point_never_flickers():
    """Standing on a landing around 0.5 (jitter +-0.06) after coming up past 0.6: one switch, not twenty."""
    prev = view_level(PlayerLevel(0))
    tops = []
    seq = [0.1, 0.3, 0.62, 0.5, 0.46, 0.54, 0.44, 0.56, 0.47, 0.53, 0.45]
    for p in seq:
        prev = view_level(PlayerLevel(0, stair_progress=p), prev, 2)
        tops.append(prev.top)
    assert tops == [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    switches = sum(1 for a, b in itertools.pairwise(tops) if a != b)
    assert switches == 1


def test_going_down_hides_the_upper_floor_below_the_halfway_point():
    prev = view_level(PlayerLevel(1))
    assert prev.top == 1
    tops = []
    for p in (0.95, 0.7, 0.5, 0.45, 0.41, 0.2):
        prev = view_level(PlayerLevel(0, stair_progress=p), prev, 2)
        tops.append(prev.top)
    assert tops == [1, 1, 1, 1, 0, 0]


def test_no_history_on_a_flight_uses_the_plain_halfway_rule():
    assert view_level(PlayerLevel(0, stair_progress=0.51), None, 2).top == 1
    assert view_level(PlayerLevel(0, stair_progress=0.49), None, 2).top == 0
    assert view_level(PlayerLevel(0, stair_progress=0.51), None, 2).on_stairs


def test_an_unknown_floor_is_its_own_state_never_a_guess():
    assert view_level(PlayerLevel(None), None, 2).top is None
    # a single-level map has one floor: that is not a guess
    assert view_level(PlayerLevel(None), None, 1).top == 0


# ------------------------------------------------------------------------------------- the cut-away rule
@pytest.mark.parametrize(
    ("kind", "level", "top", "inside", "want"),
    [
        # outside a building nothing of it is cut; roofs show
        ("roof", 2, 0, False, "shown"),
        ("wall_high", 1, 0, False, "shown"),
        ("slab", 1, 0, False, "shown"),
        # inside: the roof goes, everything above goes, the storey on view is cut open to its low band
        ("roof", 2, 1, True, "hidden"),
        ("slab", 1, 0, True, "hidden"),
        ("wall_low", 1, 0, True, "hidden"),
        ("wall_high", 0, 0, True, "hidden"),
        ("wall_low", 0, 0, True, "shown"),
        ("wall_high", 0, 1, True, "shown"),
        ("slab", 0, 1, True, "shown"),
        ("stair", 0, 0, True, "shown"),
        ("stair", 1, 0, True, "hidden"),
        # a thing upstairs stays as a ghost: information, not clutter
        ("prop", 1, 0, True, "ghost"),
        ("prop", 0, 0, True, "shown"),
        # floor unknown: floors are ghosts, walls and roof go, nothing is cut by level
        ("slab", 1, None, True, "ghost"),
        ("slab", 0, None, True, "ghost"),
        ("wall_low", 0, None, True, "hidden"),
        ("roof", 2, None, True, "hidden"),
        ("prop", 1, None, True, "shown"),
        ("stair", 0, None, True, "shown"),
    ],
)
def test_cut_away_rule(kind, level, top, inside, want):
    assert cut_away(kind, level, top, inside) == want


def test_roofs_outdoors_can_be_switched_off():
    assert cut_away("roof", 1, 0, False, roofs_outdoors=False) == "hidden"


# ------------------------------------------------------------------------------------- the scene builder
def test_midwich_ground_floor_hides_everything_above(midwich):
    sc = build_scene(midwich, PlayerLevel(0))
    assert sc.view.top == 0
    upper = _by_owner(sc, "floor:upper")
    assert upper and all(p.vis == "hidden" for p in upper)
    ground = {p.part.kind: p.vis for p in _by_owner(sc, "floor:ground")}
    assert ground == {"slab": "shown", "wall_low": "shown", "wall_high": "hidden"}


def test_midwich_stairs_show_the_upper_floor_past_halfway(midwich):
    below = build_scene(midwich, PlayerLevel(0, stair_progress=0.45))
    above = build_scene(midwich, PlayerLevel(0, stair_progress=0.62), prev=below.view)
    back = build_scene(midwich, PlayerLevel(0, stair_progress=0.47), prev=above.view)
    slab = lambda s: next(p for p in _by_owner(s, "floor:upper") if p.part.kind == "slab")  # noqa: E731
    assert slab(below).vis == "hidden"
    assert slab(above).vis == "shown"
    assert slab(back).vis == "shown"  # inside the band: no flicker back
    upper = build_scene(midwich, PlayerLevel(1))
    assert slab(upper).vis == "shown"
    assert next(p for p in _by_owner(upper, "floor:upper") if p.part.kind == "wall_high").vis == "hidden"


def test_midwich_floor_unknown_draws_every_floor_as_a_ghost(midwich):
    sc = build_scene(midwich, PlayerLevel(None))
    assert sc.view.top is None and not sc.floor_known
    for fid in ("ground", "upper"):
        parts = {p.part.kind: p.vis for p in _by_owner(sc, f"floor:{fid}")}
        assert parts["slab"] == "ghost"
        assert parts["wall_low"] == "hidden" and parts["wall_high"] == "hidden"
    # no floor is preferred: both slabs look the same
    assert len({p.vis for p in sc.parts if p.owner.startswith("floor:") and p.part.kind == "slab"}) == 1


def test_an_object_without_a_floor_on_a_multi_floor_map_is_a_plumb_line(midwich):
    objs = [
        SceneObject("g", "generator", (20.0, 20.0), floor=None),
        SceneObject("u", "generator", (40.0, 20.0), floor="upper"),
    ]
    sc = build_scene(midwich, PlayerLevel(0), objects=objs)
    g = _by_owner(sc, "object:g")
    assert [p.model_kind for p in g] == ["plumb"]
    assert all(f.is_line for p in g for f in p.part.faces)
    zs = [pt[2] for p in g for f in p.part.faces for pt in f.pts]
    assert min(zs) <= sc.level_z[0] and max(zs) >= sc.level_z[-1]  # through every floor, on none
    u = _by_owner(sc, "object:u")
    assert u and all(p.vis == "ghost" and p.level == 1 for p in u)  # upstairs while the player is below


def test_unverified_floors_and_connectors_are_reference(midwich):
    sc = build_scene(midwich, PlayerLevel(1))
    assert all(p.honesty == "reference" for p in sc.parts if p.owner.startswith(("floor:", "connector:", "hint:")))
    # Midwich's two stairs have both ends at one spot: no direction is drawn (a shaft, not a flight)
    kinds = {p.model_kind for p in sc.parts if p.owner.startswith("connector:")}
    assert kinds == {"stair_well"}


def test_layout_diagram_structures_are_reference_and_the_outline_is_solid(thompson):
    sc = build_scene(thompson, PlayerLevel(None))  # one floor: the level is not unknown
    assert sc.view.top == 0
    structs = [p for p in sc.parts if p.owner.startswith("structure:")]
    assert structs and all(p.honesty == "reference" for p in structs)
    assert all(p.honesty == "solid" for p in _by_owner(sc, "floor:ground"))
    # outdoors: roofs on, nothing cut
    assert all(p.vis == "shown" for p in structs)


def test_inside_a_two_storey_house_the_roof_and_upper_storey_are_cut(arena):
    two = {"main": 2}
    outside = build_scene(arena, PlayerLevel(0, pos_m=(40.0, 60.0)), levels_override=two)
    ground = build_scene(arena, PlayerLevel(0, pos_m=(40.0, 46.0)), levels_override=two)
    upstairs = build_scene(arena, PlayerLevel(1, pos_m=(40.0, 46.0)), levels_override=two)

    def vis(s, name):
        return next(p.vis for p in _by_owner(s, "structure:main") if p.part.name == name)

    assert all(p.vis == "shown" for p in _by_owner(outside, "structure:main"))
    assert vis(ground, "roof") == "hidden"
    assert vis(ground, "floor1") == "hidden" and vis(ground, "walls1_low") == "hidden"
    assert vis(ground, "walls0_high") == "hidden" and vis(ground, "walls0_low") == "shown"
    assert vis(ground, "stairs0") == "shown"
    assert vis(upstairs, "roof") == "hidden"
    assert vis(upstairs, "floor1") == "shown" and vis(upstairs, "walls1_high") == "hidden"
    assert vis(upstairs, "walls0_high") == "shown"
    # the shack the player is not in keeps its roof
    assert all(p.vis == "shown" for p in _by_owner(ground, "structure:shack"))


def test_a_position_that_is_only_an_area_makes_no_building_the_players(arena):
    sc = build_scene(arena, PlayerLevel(0, pos_m=None), levels_override={"main": 2})
    assert all(p.vis == "shown" for p in _by_owner(sc, "structure:main"))


def test_candidates_are_reference_and_perceived_objects_solid(arena):
    sc = build_scene(arena, PlayerLevel(0), objects=[SceneObject("g1", "generator", (12.0, 10.0))])
    cands = [p for p in sc.parts if p.owner.startswith("candidate:")]
    assert cands and all(p.honesty == "reference" for p in cands)
    assert all(p.honesty == "solid" for p in _by_owner(sc, "object:g1"))


# ------------------------------------------------------------------------------------- projection
def _box_scene(x=10.0, y=10.0) -> Scene:
    part = mesh.Part("b", "prop", 0, tuple(mesh.box(x, y, 0.0, 2.0, 2.0, 2.0)), "struct")
    return Scene(
        "t", 20.0, 20.0, (PlacedPart("b", "box", part, 0, "shown", "solid"),), ViewLevel(0), (0.0,), PlayerLevel(0)
    )


def test_oblique_shows_top_south_and_west_faces_of_a_box():
    pr = project_scene(_box_scene(), Camera(), 200, 200, OKABE_ITO)
    assert pr.counts["faces"] == 3 and pr.counts["culled"] == 3


def test_axonometric_from_the_south_sees_top_and_south_only():
    pr = project_scene(_box_scene(), Camera(mode="axonometric"), 200, 200, OKABE_ITO)
    assert pr.counts["faces"] == 2


def test_oblique_keeps_the_floor_plan_undistorted():
    """Ground points land where a north-up 2-D map puts them: one uniform scale, no shear."""
    line = mesh.Part("l", "prop", 0, (mesh.line((0.0, 0.0, 0.0), (20.0, 10.0, 0.0)),), "line")
    sc = Scene(
        "t", 20.0, 10.0, (PlacedPart("l", "l", line, 0, "shown", "solid"),), ViewLevel(0), (0.0,), PlayerLevel(0)
    )
    pr = project_scene(sc, Camera(), 400, 300, OKABE_ITO)
    x0, y0, x1, y1 = pr.faces[0]["p"]
    assert (x1 - x0) / 20.0 == pytest.approx((y1 - y0) / 10.0, rel=1e-3)
    assert (x1 - x0) / 20.0 == pytest.approx(pr.scale, rel=1e-3)


def test_painter_order_lower_levels_first_and_floors_under_props(midwich):
    objs = [SceneObject("g", "generator", (32.0, 32.0), floor="ground")]
    sc = build_scene(midwich, PlayerLevel(1), objects=objs)
    pr = project_scene(sc, Camera(), 360, 340, OKABE_ITO)
    from deadbymapper.ui.map3d.project import SHADE_DARK, SHADE_LIT, SHADE_TOP, shade

    gen_fills = {shade(OKABE_ITO["gen"], k) for k in (SHADE_TOP, SHADE_LIT, SHADE_DARK)}
    gen = [i for i, f in enumerate(pr.faces) if f["fill"] in gen_fills]
    slab_upper = [i for i, f in enumerate(pr.faces) if f["fill"] == OKABE_ITO["m3dSlabRef"]]
    assert gen and len(slab_upper) >= 2
    assert max(gen) < slab_upper[-1]  # the ground-floor generator is drawn before (under) the upper floor


def test_fisheye_stays_inside_the_view(thompson):
    sc = build_scene(thompson, PlayerLevel(0))
    for k in (0.0, 0.12, 0.3):
        pr = project_scene(sc, Camera(fisheye=k), 360, 340, OKABE_ITO)
        xs = [c for f in pr.faces for c in f["p"][0::2]]
        ys = [c for f in pr.faces for c in f["p"][1::2]]
        assert min(xs) >= 9.5 and max(xs) <= 350.5 and min(ys) >= 9.5 and max(ys) <= 330.5, k


def test_heading_up_turns_the_map():
    a = project_scene(_box_scene(5.0, 10.0), Camera(), 200, 200, OKABE_ITO)
    b = project_scene(_box_scene(5.0, 10.0), Camera(azimuth_deg=90.0), 200, 200, OKABE_ITO)
    assert a.faces[0]["p"] != b.faces[0]["p"]


def test_paint_tokens_exist_and_draw_list_colours_are_tokens_or_their_shades():
    for fill, edge in PAINT.values():
        assert edge in OKABE_ITO and (fill is None or fill in OKABE_ITO)
    for tok in ("m3dSlabRef", "refStroke", "m3dGhost"):
        assert tok in OKABE_ITO


# ------------------------------------------------------------------------------------- models
def test_model_library_builds_small_low_poly_models():
    total = 0
    for name, factory in mesh.MODEL_LIBRARY.items():
        m = factory()
        n = m.face_count()
        total += n
        assert 1 <= n <= 160, (name, n)
        for p in m.parts:
            for f in p.faces:
                assert len(f.pts) >= 2
                assert math.isclose(math.hypot(*f.normal), 1.0, abs_tol=1e-6), (name, p.name)
    assert total < 600


def test_house_has_removable_roof_and_floors_and_an_inside_flight():
    h = mesh.house(16, 12, 2)
    kinds = [(p.kind, p.level) for p in h.parts]
    assert ("roof", 2) in kinds and ("slab", 0) in kinds and ("slab", 1) in kinds
    assert ("stair", 0) in kinds
    upper_slab = next(p for p in h.parts if p.kind == "slab" and p.level == 1)
    assert upper_slab.faces[0].holes, "the upper floor has a stair hole"


def test_stair_treads_face_up_and_a_basement_flight_goes_down():
    up = mesh.stair_flight(6.0, 2.0, 3.6, steps=9).parts[0]
    treads = [f for f in up.faces if len(f.pts) == 4 and len({round(p[2], 6) for p in f.pts}) == 1 and f.pts[0][2] > 0]
    assert len(treads) == 9 and all(f.normal[2] > 0.99 for f in treads)
    down = mesh.basement_stairs()
    assert min(pt[2] for p in down.parts for f in p.faces for pt in f.pts) < -3.0


def test_pallet_up_and_dropped_differ_in_shape():
    up, down = mesh.pallet(False), mesh.pallet(True)

    def extent(m):
        pts = [pt for p in m.parts for f in p.faces for pt in f.pts]
        return max(p[2] for p in pts), max(p[1] for p in pts) - min(p[1] for p in pts)

    (hu, du), (hd, dd) = extent(up), extent(down)
    assert hu > 1.2 and hd < 0.6  # standing vs lying
    assert dd > du


def test_transform_scales_points_not_normals():
    m = mesh.transform(mesh.generator(), 10.0, 5.0, 0.0, 90.0, 2.0)
    f = m.parts[0].faces[0]
    assert math.isclose(math.hypot(*f.normal), 1.0, abs_tol=1e-9)
    zs = [pt[2] for p in m.parts for g in p.faces for pt in g.pts]
    assert max(zs) == pytest.approx(2 * 1.9)


# ------------------------------------------------------------------------------------- off and unreachable
def test_scaffold_is_pure_python_without_qt():
    for name in ("mesh.py", "scene.py", "project.py", "__init__.py"):
        text = (SRC / "ui" / "map3d" / name).read_text(encoding="utf-8")
        assert "PySide6" not in text and "QtQuick" not in text, name


def test_the_app_reaches_the_3d_map_only_through_live():
    """Since m14/ui the 3-D map is switched on (``ui.map_view``); the app imports ``ui.map3d.live`` from the bridge
    only, and the prototype view ``Map3DView`` is still used by nothing but the prototype."""
    qml = SRC / "ui" / "qml"
    users = [
        f.name
        for f in qml.rglob("*.qml")
        if f.name != "Map3DView.qml" and re.search(r"\bMap3DView\b", f.read_text(encoding="utf-8"))
    ]
    assert users == [], f"Map3DView is instantiated by {users}"
    uses_map3d = re.compile(r"ui\.map3d|from \.+map3d\b|import map3d")  # also from a sub-package (ui/views)
    importers = sorted(
        str(f.relative_to(SRC)).replace("\\", "/")
        for f in SRC.rglob("*.py")
        if "map3d" not in f.parts and uses_map3d.search(f.read_text(encoding="utf-8"))
    )
    # the bridge's 3-D helpers (which spots and finds become models) live in ui/views/map3d_layers.py since m14
    assert importers == ["ui/bridge.py", "ui/qa_scenes.py", "ui/views/map3d_layers.py"], importers
    for f in SRC.rglob("*.py"):
        if "map3d" in f.parts:
            continue
        for mod in re.findall(r"map3d\.(\w+)", f.read_text(encoding="utf-8")):
            assert mod in ("live", "scene"), (f.name, mod)


@pytest.mark.gui
def test_prototype_renders_offscreen_without_qml_warnings(tmp_path, monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from deadbymapper.ui.map3d import proto

    assert proto.main(["--out", str(tmp_path)]) == 0
    pngs = sorted(p.name for p in tmp_path.glob("*.png"))
    assert "midwich_unknown.png" in pngs and "arena_inside_ground.png" in pngs and len(pngs) >= 12
