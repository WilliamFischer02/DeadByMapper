"""'What is this?' on the Routes page (learning/sights.py): the player's word on a few kept pictures of a trial - main
building, shack, neither, can't tell. Storage (strict read before write, change, take back, rejected trials, a locked
file, a thinned picture), the choice of pictures (near a drawn box / spread / random), and what the answers tell."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from deadbymapper.learning import digest as dg
from deadbymapper.learning import rejected, sights
from deadbymapper.learning.labels import write_manual_labels
from deadbymapper.learning.learners import trial_pictures as tp
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.world.map_registry import MapRegistry
from test_ui_routes_playback import ARENA, SID, START_NS, _track_item

S = 1_000_000_000


# ---------------------------------------------------------------------------------------- fixtures
def write_pictures(
    store: KnowledgeStore,
    session: str,
    trial: int = 0,
    *,
    every_s: float = 1.0,
    until_s: float = 58.0,
    map_id: str = ARENA,
    start_ns: int = START_NS,
    skip: tuple[float, float] = (40.0, 46.0),
) -> list[str]:
    """A kept-picture zip as ``trial_pictures`` writes it, with DRAWN pictures (no game picture anywhere): one a second,
    none while carried (40-45 s)."""
    import cv2

    names = []
    path = store.evidence_dir(tp.NAME, session) / f"trial_{trial:02d}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for k, t in enumerate(np.arange(1.0, until_s, every_s)):
            if skip[0] <= t < skip[1]:
                continue
            img = np.zeros((36, 64, 3), np.uint8)
            img[:] = (20 + 3 * k % 200, 60, 90)
            cv2.rectangle(img, (10 + k % 30, 8), (30 + k % 30, 30), (200, 200, 200), 1)
            ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, 70])
            assert ok
            name = f"{round(t * 1000):08d}.webp"
            z.writestr(name, buf.tobytes())
            names.append(name)
    item = {"kind": "pictures", "trial": trial, "map_id": map_id, "start_ns": start_ns, "hfov": 90.0, "n": len(names),
            "bytes": path.stat().st_size, "file": path.name}  # fmt: skip
    store.write_evidence(tp.NAME, session, 1, [item])
    return names


def place(store: KnowledgeStore, session: str, x0: float, y0: float, psi: float, *, guess: bool = False) -> None:
    """The player's saved placement (the review label ``place_trial`` writes), without re-learning the map."""
    item: dict[str, Any] = {"kind": "alignment", "trial": 0, "x0": x0, "y0": y0, "psi_deg": psi, "dpc": 0.1}
    if guess:
        item["origin"] = "proposal"
    write_manual_labels(store, session, [item], owner="review")


@pytest.fixture
def store(tmp_path):
    s = KnowledgeStore(tmp_path / "knowledge")
    s.write_evidence("trial_tracks", SID, 3, [_track_item()])
    return s


@pytest.fixture(scope="module")
def registry():
    return MapRegistry.load()


# ---------------------------------------------------------------------------------------- storage
def test_an_answer_is_stored_changed_and_taken_back(store):
    sights.set_answer(store, SID, 0, "00005000.webp", t_ns=START_NS + 5 * S, what="shack", picked="random",
                      map_id=ARENA, now=10.0)  # fmt: skip
    sights.set_answer(store, SID, 0, "00009000.webp", t_ns=START_NS + 9 * S, what="neither", picked="spread", now=11.0)
    doc = sights.read_doc(store, SID)
    assert doc["version"] == 1 and [e["picture"] for e in doc["trials"]["0"]] == ["00005000.webp", "00009000.webp"]
    assert doc["trials"]["0"][0] == {"picture": "00005000.webp", "t_ns": START_NS + 5 * S, "what": "shack",
                                     "picked": "random", "map_id": ARENA, "answered_unix": 10.0}  # fmt: skip
    # changed: the newest counts, one entry per picture
    sights.set_answer(store, SID, 0, "00005000.webp", t_ns=START_NS + 5 * S, what="main_building", picked="random",
                      map_id=ARENA, now=12.0)  # fmt: skip
    got = sights.trial_answers(store, SID, 0)
    assert got["00005000.webp"]["what"] == "main_building" and len(sights.read_doc(store, SID)["trials"]["0"]) == 2
    # taken back
    assert sights.take_back(store, SID, 0, "00005000.webp") is True
    assert sights.take_back(store, SID, 0, "00005000.webp") is False
    assert list(sights.trial_answers(store, SID, 0)) == ["00009000.webp"]
    assert sights.take_back(store, SID, 0, "00009000.webp") and sights.read_doc(store, SID)["trials"] == {}
    with pytest.raises(ValueError):
        sights.set_answer(store, SID, 0, "x.webp", t_ns=0, what="tree", picked="random")
    with pytest.raises(ValueError):
        sights.set_answer(store, SID, 0, "x.webp", t_ns=0, what="shack", picked="by_hand")


def test_older_files_with_two_answers_for_one_picture_count_the_newest(store):
    from deadbymapper.learning.store import write_json

    write_json(sights.sights_path(store, SID), {"version": 1, "trials": {"0": [
        {"picture": "a.webp", "t_ns": 5, "what": "shack", "picked": "random", "answered_unix": 20.0},
        {"picture": "a.webp", "t_ns": 5, "what": "neither", "picked": "random", "answered_unix": 10.0},
        {"picture": "b.webp", "t_ns": 6, "what": "a tree", "picked": "random", "answered_unix": 10.0},
        "junk",
    ]}})  # fmt: skip
    assert {k: v["what"] for k, v in sights.trial_answers(store, SID, 0).items()} == {"a.webp": "shack"}


def test_a_locked_file_raises_and_costs_no_other_answer(store, monkeypatch):
    from deadbymapper.learning import store as st

    sights.set_answer(store, SID, 0, "00005000.webp", t_ns=START_NS + 5 * S, what="shack", picked="random")
    monkeypatch.setattr(st, "_RETRY_S", 0.0)
    read = Path.read_text

    def locked(self: Path, *a: Any, **kw: Any) -> str:
        if self.name.endswith(sights.SUFFIX):
            raise PermissionError("in use")
        return read(self, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", locked)
        with pytest.raises(PermissionError):
            sights.set_answer(store, SID, 0, "00009000.webp", t_ns=START_NS + 9 * S, what="neither", picked="random")
        with pytest.raises(PermissionError):
            sights.take_back(store, SID, 0, "00005000.webp")
        assert sights.read_doc(store, SID)["trials"] == {}  # a plain reader just sees nothing for now ...
    assert list(sights.trial_answers(store, SID, 0)) == ["00005000.webp"]  # ... and nothing was written back


def test_a_rejected_trial_is_left_out_of_what_is_read_and_the_totals(store):
    sights.set_answer(store, SID, 0, "00005000.webp", t_ns=START_NS + 5 * S, what="main_building", picked="near_box",
                      map_id=ARENA)  # fmt: skip
    sights.set_answer(store, "2026-12-02_120000", 0, "00001000.webp", t_ns=7, what="shack", picked="random",
                      map_id="other.map")  # fmt: skip
    sights.set_answer(store, "2026-12-02_120000", 0, "00002000.webp", t_ns=8, what="unsure", picked="random",
                      map_id="other.map")  # fmt: skip
    assert sights.totals(store) == {"answers": 3, "buildings": 2, "maps": 2}
    line = sights.totals_line(sights.totals(store))
    assert line == "You confirmed 2 pictures of a main building or shack, on 2 maps."
    rejected.set_rejected(store, SID, 0, True)
    assert [(a["session"], a["picture"]) for a in sights.answers(store)] == [
        ("2026-12-02_120000", "00001000.webp"), ("2026-12-02_120000", "00002000.webp")]  # fmt: skip
    assert len(sights.answers(store, rejected=True)) == 3
    assert sights.totals(store) == {"answers": 2, "buildings": 1, "maps": 1}
    assert sights.totals_line({"answers": 0, "buildings": 0, "maps": 0}).startswith("None yet")
    assert sights.totals_line({"answers": 2, "buildings": 0, "maps": 0}).startswith("No main building")
    one = sights.totals_line({"answers": 1, "buildings": 1, "maps": 1})
    assert one.endswith("1 picture of a main building or shack, on 1 map.")


def test_other_readers_of_the_labels_folder_skip_the_answers(store):
    from deadbymapper.learning.labels import manual_labels
    from deadbymapper.localization.layout_learning import alignment_labels

    sights.set_answer(store, SID, 0, "00005000.webp", t_ns=START_NS + 5 * S, what="shack", picked="random")
    assert manual_labels(store, SID) == [] and alignment_labels(store, SID) == {}


def test_an_answer_outlives_its_thinned_picture_and_building_sets_are_thinned_last(store, tmp_path, monkeypatch):
    monkeypatch.setattr(dg, "MIN_PICTURE_SETS", 2)
    root, size = tmp_path / "rec", 100_000
    root.mkdir()
    for n, sid in enumerate(("s1", "s2", "s3", "s4")):
        (store.evidence_dir(tp.NAME, sid) / "trial_00.zip").write_bytes(b"x" * size)
        item = {"kind": "pictures", "trial": 0, "map_id": "m.a", "n": 9, "bytes": size, "file": "trial_00.zip"}
        store.write_evidence(tp.NAME, sid, 1, [item])
        store.write_evidence("trial_timeline", sid, 1, [{"kind": "trial", "index": 0, "start_ns": n, "end_ns": n + 9}])
    sights.set_answer(store, "s1", 0, "00004000.webp", t_ns=4, what="main_building", picked="near_box", map_id="m.a")
    sights.set_answer(store, "s2", 0, "00004000.webp", t_ns=4, what="neither", picked="random", map_id="m.a")
    limit = (dg.kept_bytes(store, root) - 1.5 * size) / 1e9  # two sets must go; the map keeps MIN_PICTURE_SETS
    dropped = dg.thin_pictures(store, limit, root)
    assert dropped == ["s2/trial_00.zip", "s3/trial_00.zip"]  # oldest first, but the building set (s1) last
    assert sights.kept_pictures(store, "s2", 0) is None  # no pictures to ask about any more ...
    assert sights.trial_answers(store, "s2", 0)["00004000.webp"]["what"] == "neither"  # ... the answer stays
    assert len(sights.answers(store)) == 2 and sights.building_trials(store) == {("s1", 0)}


# ---------------------------------------------------------------------------------------- which pictures
def _arrays(n: int = 50) -> dict[str, Any]:
    t = [1.0 + i for i in range(n)]
    xy = [(float(i % 7) * 5.0, float(i // 7) * 5.0) for i in range(n)]
    piece = [0 if i < 30 else -1 if i < 33 else 1 for i in range(n)]
    turn = [100.0 if i % 3 == 0 else 5.0 for i in range(n)]
    return {"t": t, "xy": xy, "piece": piece, "turn": turn}


def test_the_choice_is_deterministic_never_more_than_eight_and_has_its_three_kinds():
    a = _arrays()
    near = [None] * 50
    near[4], near[5], near[6], near[25] = (3.0, 0, 4), (1.0, 0, 5), (2.0, 0, 6), (0.0, 0, 25)
    near[22], near[40] = (0.5, 1, 22), (5.0, 1, 40)  # box 1: its best is 4 s from box 0's best
    got = sights.choose(a["t"], near=near, xy=a["xy"], piece=a["piece"], turn=a["turn"], seed=7)
    assert got == sights.choose(a["t"], near=near, xy=a["xy"], piece=a["piece"], turn=a["turn"], seed=7)
    assert got != sights.choose(a["t"], near=near, xy=a["xy"], piece=a["piece"], turn=a["turn"], seed=8)
    assert len(got) == sights.MAX_PER_TRIAL and len({i for i, _ in got}) == len(got)
    kinds = [how for _i, how in got]
    assert kinds.count("near_box") == 3 and kinds.count("random") >= sights.RANDOM_MIN and "spread" in kinds
    near_i = [i for i, how in got if how == "near_box"]
    # best of each box in turn, NEAR_GAP_S apart: 25 (box 0), 40 (box 1: 22 is 3 s from 25), then box 0's next (5)
    assert near_i == [25, 40, 5]
    spread = [i for i, how in got if how == "spread"]
    assert {a["piece"][i] for i in spread} == {0, 1} and all(a["piece"][i] >= 0 for i in spread)
    assert all(a["turn"][i] <= sights.SLOW_DEG_S for i in spread)  # a slow camera first


def test_without_a_placed_route_the_choice_is_spread_and_random_and_a_short_trial_gives_what_it_has():
    a = _arrays()
    got = sights.choose(a["t"], xy=a["xy"], piece=a["piece"], turn=a["turn"], seed=1)
    kinds = [how for _i, how in got]
    assert len(got) == 8 and "near_box" not in kinds and kinds.count("random") == 2 and kinds.count("spread") == 6
    # without a route at all: spread in time
    got = sights.choose(a["t"], seed=1)
    assert [how for _i, how in got].count("spread") == 6
    assert len(sights.choose([1.0, 2.0, 3.0], seed=1)) == 3
    assert sights.choose([], seed=1) == []


def test_a_trial_without_kept_pictures_offers_nothing(store, registry):
    assert sights.pick(store, registry, SID, 0) == []
    names = write_pictures(store, SID)
    assert len(sights.pick(store, registry, SID, 0)) == 8
    doc = store.evidence_doc(tp.NAME, SID)
    store.write_evidence(tp.NAME, SID, 1, [{**doc["items"][0], "file": "", "n": 0, "why": "thinned"}])
    assert sights.pick(store, registry, SID, 0) == [] and names


def test_near_box_pictures_look_at_a_drawn_box_from_close_by(store, registry):
    names = write_pictures(store, SID)
    unplaced = sights.pick(store, registry, SID, 0)
    assert [r["picked"] for r in unplaced].count("near_box") == 0
    # placed by the player: the route starts south of the arena's main building and walks up through it
    place(store, SID, 42.0, 90.0, 0.0)
    track = sights.placed_track(store, SID, 0)
    assert track is not None
    boxes = sights.map_boxes(registry.get(ARENA))
    assert [k for k, _p in boxes] == ["main_building", "shack"]
    rows = sights.pick(store, registry, SID, 0)
    near = [r for r in rows if r["picked"] == "near_box"]
    assert 1 <= len(near) <= sights.NEAR_MAX and len(rows) == 8
    for r in near:
        x, y, heading = track.at(r["t"])
        assert any(sights.box_score(p, x, y, heading, 45.0) is not None for _k, p in boxes), r
    assert all(r["what"] == "" and r["picture"] in names for r in rows)
    assert [r["t"] for r in rows] == sorted(r["t"] for r in rows)
    # the program's own guess, saved as it was, gives no place: no near-box pictures
    place(store, SID, 42.0, 90.0, 0.0, guess=True)
    assert sights.placed_track(store, SID, 0) is None
    assert "near_box" not in [r["picked"] for r in sights.pick(store, registry, SID, 0)]


def test_a_map_without_a_drawn_box_gets_no_near_box_pictures(store, registry):
    write_pictures(store, SID, map_id="no_such.map")
    place(store, SID, 42.0, 90.0, 0.0)
    rows = sights.pick(store, registry, SID, 0)
    assert len(rows) == 8 and "near_box" not in [r["picked"] for r in rows]


def test_an_answered_picture_is_never_asked_again_and_the_list_holds_still(store, registry):
    write_pictures(store, SID)
    place(store, SID, 42.0, 90.0, 0.0)
    first = sights.pick(store, registry, SID, 0)
    one = first[2]
    sights.set_answer(store, SID, 0, one["picture"], t_ns=one["t_ns"], what="neither", picked=one["picked"])
    again = sights.pick(store, registry, SID, 0)
    assert [r["picture"] for r in again] == [r["picture"] for r in first]  # the same eight, while answers come in
    assert [r["what"] for r in again].count("neither") == 1 and again[2]["what"] == "neither"
    # an answer from another day (another list) still counts against the eight, and is shown to be changed
    other = "00057000.webp"
    assert other not in {r["picture"] for r in first}
    sights.set_answer(store, SID, 0, other, t_ns=START_NS + 57 * S, what="shack", picked="random")
    rows = sights.pick(store, registry, SID, 0)
    assert len(rows) == 8 and {r["picture"] for r in rows if r["what"]} == {one["picture"], other}
    asked = [r for r in rows if not r["what"]]
    assert len(asked) == 6 and not {r["picture"] for r in asked} & {one["picture"], other}


# ---------------------------------------------------------------------------------------- what they tell
def test_the_summary_counts_per_map_and_places_answers_only_on_routes_the_player_placed(store, registry):
    names = write_pictures(store, SID)
    for k, what in enumerate(("main_building", "main_building", "neither", "unsure")):
        name = names[2 + 3 * k]
        t_ns = START_NS + int(name.split(".")[0]) * 1_000_000
        sights.set_answer(store, SID, 0, name, t_ns=t_ns, what=what, picked="spread", map_id=ARENA)
    got = sights.summary(store, registry)
    assert got[ARENA]["counts"] == {"main_building": 2, "shack": 0, "neither": 1, "unsure": 1}
    assert got[ARENA]["placed"] == [] and got[ARENA]["unplaced"] == 4  # not placed: no place
    place(store, SID, 42.0, 90.0, 0.0)
    got = sights.summary(store, registry)[ARENA]
    track = sights.placed_track(store, SID, 0)
    assert got["unplaced"] == 0 and len(got["placed"]) == 4
    for p in got["placed"]:
        x, y, heading = track.at((p["t_ns"] - START_NS) / 1e9)
        assert (p["x"], p["y"]) == (round(x, 2), round(y, 2)) and p["heading"] == round(heading, 1)
        assert 0.0 <= p["x"] <= 96.0 and p["what"] in sights.WHATS
    place(store, SID, 42.0, 90.0, 0.0, guess=True)  # a guess gives no place
    assert sights.summary(store, registry)[ARENA]["unplaced"] == 4
    rejected.set_rejected(store, SID, 0, True)
    assert sights.summary(store, registry) == {}


def test_the_heading_is_unknown_while_the_camera_is_not_the_players(store):
    place(store, SID, 42.0, 90.0, 0.0)
    track = sights.placed_track(store, SID, 0)
    assert track is not None
    assert track.at(42.0)[2] is None  # carried 40-45 s
    h0, h1 = track.at(10.0)[2], track.at(35.0)[2]
    assert h0 is not None and h1 is not None and abs(((h1 - h0) % 360.0) - 90.0) < 15.0  # the 90 degree turn at 30 s
