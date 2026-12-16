"""Map titles read in fragments (tall grass), realm fragments, and maps the registry does not list (m14)."""

from __future__ import annotations

import json

from deadbymapper.capture.regions import load_regions
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import MapCandidate, MapIdentified, MapSource, MatchState, MatchStateChanged, Role
from deadbymapper.perception.map_identifier import MapIdentifier
from deadbymapper.perception.map_title import (
    MapTitleReader,
    realm_fragment,
    title_consensus,
    unlisted_id_of,
)
from deadbymapper.perception.screen_text import TextSpotter
from test_perception_live import MARK_TITLE, MarkerOcr, intro_frame

PIT = "macmillan_estate.suffocation_pit"
YARD = "autohaven_wreckers.wreckers_yard"
S = 1_000_000_000


def test_consensus_strong_needs_two_good_reads_and_no_rival():
    assert title_consensus([(PIT, 88.9), (PIT, 90.3)]) == (PIT, 0.903, "strong")
    assert title_consensus([(PIT, 88.9)]) is None
    assert title_consensus([(PIT, 98.0)])[2] == "strong"
    assert title_consensus([(PIT, 90.0), (PIT, 90.0), (YARD, 90.0), (YARD, 91.0)]) is None  # two maps: no decision


def test_consensus_weak_from_many_fragments_of_one_map():
    """2026-12-15_202354 (Suffocation Pit over grass): reads 89, 75, 80, 90, 75, 80, 61 named the map first;
    only one stray read named another. Live it was never identified (one read >= 0.85 per frame pair)."""
    tops = [(PIT, 88.9), (PIT, 75.0), (PIT, 56.0), (PIT, 80.0), (PIT, 75.0), (PIT, 80.0), ("x.coal_tower", 50.0)]
    assert title_consensus(tops) == (PIT, round((88.9 + 75 + 80 + 75 + 80) / 5 / 100, 4), "weak")
    assert title_consensus(tops[:3]) is None  # three fragments are not enough
    rival = [*tops, (YARD, 72.0), (YARD, 71.0)]
    assert title_consensus(rival) is None  # another map tops two reads: no weak decision


def test_a_realm_line_read_as_the_title_names_no_map(registry):
    """The Gas Heaven trap: realm words fade in first, and "WRECKERS" alone scores 76 for Wreckers' Yard,
    "AUTOHAVEN" 63 for Gas Heaven. No whole map name in the registry is a realm fragment."""
    for line, mid in (("WRECKERS", YARD), ("AUTOHAVEN", "autohaven_wreckers.gas_heaven")):
        m = {x.map_id: x.score for x in registry.match_title(line)}
        assert mid in m and realm_fragment(registry, mid, line, m[mid])
    assert not realm_fragment(registry, YARD, "WRECKERS YAR", 96.0)
    assert not [m.id for m in registry.all() if realm_fragment(registry, m.id, m.name, 100.0)]
    rd = MapTitleReader(load_regions()["intro_map_title"], TextSpotter(MarkerOcr({MARK_TITLE: ["WRECKERS"]})), registry)
    assert rd.update(intro_frame(), 1) == []


def test_the_identifier_decides_on_a_weak_consensus_only_without_a_rival(registry):
    bus = EventBus(synchronous=True)
    mi = MapIdentifier(registry, ManualClock())
    mi.attach(bus)
    got: list = []
    bus.subscribe(MapIdentified, got.append)
    bus.publish(MatchStateChanged(ts_ns=1, state=MatchState.LOADING, role=Role.UNKNOWN))
    for k, c in enumerate((0.80, 0.75, 0.72)):
        bus.publish(MapCandidate(ts_ns=10 + k, map_id=PIT, confidence=c, source=MapSource.OCR_INTRO))
    assert not got
    bus.publish(MapCandidate(ts_ns=20, map_id=PIT, confidence=0.78, source=MapSource.OCR_INTRO))
    assert [e.map_id for e in got] == [PIT] and got[0].confidence < 0.85


def test_an_unlisted_title_gets_a_stable_hash_id_and_the_text_is_not_kept(registry):
    title = "HOLLOWMERE SOUNDING STATION"  # no such map in the registry
    assert not registry.match_title(title)
    rd = MapTitleReader(
        load_regions()["intro_map_title"], TextSpotter(MarkerOcr({MARK_TITLE: [title, "SOME NEW REALM"]})), registry
    )
    for k in range(2):
        assert rd.update(intro_frame(k), k * S) == []
    assert rd.unlisted_id() is None  # two reads are not three
    rd.update(intro_frame(2), 2 * S)
    uid = rd.unlisted_id()
    assert uid == unlisted_id_of("hollowmere sounding station") and uid.startswith("unlisted-")
    assert "hollow" not in uid
    assert all(r.title == "" for r in rd.reads)  # what was read is never put on a read record
    rd.reset()
    assert rd.unlisted_id() is None and not rd.title_seen


def test_grass_fragments_of_a_known_map_are_not_an_unlisted_map(registry):
    lines = iter(["SUKFOCAT", "FF CA PIT", "SUF O AI1ON", "EH8MACM L", "IT EYACY"])

    class Frag(MarkerOcr):
        def read(self, image_bgr):
            got = super().read(image_bgr)
            if got:
                from deadbymapper.perception.ocr import OcrResult

                return [OcrResult(next(lines), 1.0), OcrResult("THE MACMILLAN ESTATE", 1.0)]
            return got

    rd = MapTitleReader(load_regions()["intro_map_title"], TextSpotter(Frag()), registry)
    for k in range(5):
        rd.update(intro_frame(k), k * S)
    assert rd.title_seen and rd.unlisted_id() is None


def _script(title_lines):
    from test_perception_live import MARK_REPAIR, hud_frame, loading_frame, menu_frame, tally_frame

    frames, t = [], 0.0
    for fn, secs in (
        (menu_frame, 2.0),
        (loading_frame, 2.0),
        *(((intro_frame, 2.0),) if title_lines else ()),
        (hud_frame, 2.0),
        (lambda: hud_frame(label=MARK_REPAIR), 3.0),
        (lambda: tally_frame(result=True), 3.0),
        (menu_frame, 2.0),
    ):
        for _ in range(int(secs / 0.1)):
            frames.append((int(t * S), fn()))
            t += 0.1
    return frames


def test_the_timeline_says_why_a_trial_has_no_map(registry):
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from deadbymapper.perception.timeline import run_frames

    def trial(lines):
        ocr = MarkerOcr({**MarkerOcr().texts, MARK_TITLE: lines or ["x"]})
        run = run_frames(iter(_script(lines)), PerceptionPipeline(registry, ocr), min_trial_s=0.0)
        return next(i for i in run.items if i["kind"] == "trial")

    t = trial(None)  # the app started late: no intro on screen
    assert t["map_id"] is None and t["map_why"] == "title not seen"
    t = trial(["HOLLOWMERE SOUNDING STATION", "SOME NEW REALM"])
    assert t["map_id"] is None and t["map_why"] == "unlisted"
    assert t["map_unlisted"] == unlisted_id_of("hollowmere sounding station")
    assert "HOLLOWMERE" not in json.dumps(t).upper()
    t = trial(["AZAROV'S RESTING PLACE", "AUTOHAVEN WRECKERS"])
    assert t["map_id"] == "autohaven_wreckers.azarovs_resting_place" and "map_why" not in t


def test_reads_with_a_close_runner_up_count_for_no_map(registry):
    """The three RPD maps: a title cut off at the box edge matches the plain map AND the East Wing on every read.
    Without the guard the weak rule would pick the plain map on a trial in the East Wing (2026-12-14_195606)."""
    rpd, east = "raccoon_city.raccoon_city_police_station", "raccoon_city.raccoon_city_police_station_east_wing"
    bus = EventBus(synchronous=True)
    mi = MapIdentifier(registry, ManualClock())
    mi.attach(bus)
    got: list = []
    bus.subscribe(MapIdentified, got.append)
    bus.publish(MatchStateChanged(ts_ns=1, state=MatchState.LOADING, role=Role.UNKNOWN))
    for k in range(8):
        bus.publish(MapCandidate(ts_ns=10 + k, map_id=rpd, confidence=0.80, source=MapSource.OCR_INTRO))
        bus.publish(MapCandidate(ts_ns=10 + k, map_id=east, confidence=0.78, source=MapSource.OCR_INTRO))
    assert not got


def test_a_title_cut_off_by_the_box_is_read_again_through_a_wider_box(registry):
    """2026-12-14_195606: the box ended inside "EAST WING"; the cut title matched three RPD maps (no decision)."""
    from deadbymapper.perception.ocr import OcrResult

    east = "raccoon_city.raccoon_city_police_station_east_wing"

    class Cut(MarkerOcr):
        def __init__(self):
            super().__init__()
            self.widths = []

        def read(self, image_bgr):
            if not super().read(image_bgr):
                return []
            self.widths.append(image_bgr.shape[1])
            line = (
                "RACCOON CITY POLICE STATION EAST WING"
                if image_bgr.shape[1] > 560
                else "RACCOON CITY POLICE STATION EAS"
            )
            return [OcrResult(line, 1.0), OcrResult("RACCOON CITY", 1.0)]

    ocr = Cut()
    rd = MapTitleReader(load_regions()["intro_map_title"], TextSpotter(ocr), registry)
    cands = rd.update(intro_frame(), 1)
    assert cands[0].map_id == east and cands[0].confidence > 0.97
    assert len(ocr.widths) == 2  # one more look, only because a longer map name starts with the cut one

    ocr2 = MarkerOcr()  # Azarov's Resting Place: no longer name begins with it - one look
    calls = []
    orig = ocr2.read
    ocr2.read = lambda img: calls.append(img.shape[1]) or orig(img)
    MapTitleReader(load_regions()["intro_map_title"], TextSpotter(ocr2), registry).update(intro_frame(), 1)
    assert len(calls) == 1


def test_outside_the_intro_of_the_players_own_trial_nothing_becomes_an_unlisted_map(registry):
    """Review 15: a "trial" entered from the scoreboard (SPECTATE) opens the title window too."""
    ocr = MarkerOcr({MARK_TITLE: ["HOLLOWMERE SOUNDING STATION", "SOME NEW REALM"]})
    rd = MapTitleReader(load_regions()["intro_map_title"], TextSpotter(ocr), registry)
    rd.may_be_unlisted = False  # what the pipeline says there
    for k in range(5):
        rd.update(intro_frame(k), k * S)
    assert rd.unlisted_id() is None
