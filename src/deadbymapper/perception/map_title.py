"""Map name from the intro title (and, later, the pause/TAB menu).

Verified on the user's learn recording 2026-11-09_222643: as the intro camera starts, the game prints the
map name in caps bottom-left ("AZAROV'S RESTING PLACE") with the realm under it ("AUTOHAVEN WRECKERS").
Windows OCR reads both lines in ~6-7 ms on the ``intro_map_title`` crop; the title was on screen for
~4.5 s (267.5-272.0 s) and read correctly on 4 of 5 reads (one read "PEACE" for "PLACE", which the fuzzy
matcher still maps to the right map with a lower score).

The realm line is a consistency check: when it is read and clearly names a different realm than the
candidate map's, the candidate is dropped (a wrong map is worse than none).

A title is the WHOLE line (``MapRegistry.match_title``), and what was read is never kept: a candidate
and a ``TitleRead`` carry the map's own name, an unmatched read carries nothing. The corner this reader
looks at is the chat on lobby and tally screens; should a frame there ever be taken for the intro, a
chat line that happens to contain a map name must neither identify a map nor be stored (review 6b).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..capture.regions import Region
from ..core.events import MapCandidate, MapSource
from ..world.map_registry import MapRegistry, normalize_name
from .screen_text import TextSpotter

GOOD_READ = 0.9  # a title read this good ends the search through alternative boxes
REALM_MIN = 70.0  # rapidfuzz score below which a read realm line contradicts the candidate
# Weak consensus (m14, 2026-12-15): over tall grass Windows OCR breaks the title into fragments. Live, Wreckers' Yard
# (2026-12-14_210756: 0.82 0.77 0.73 0.63) and Suffocation Pit (2026-12-15_202354: 0.62 0.62 0.73 0.80 0.64, one
# stray 0.60 Treatment Theatre) never had two reads >= 0.85 and the trials had no map. A map that is the ONLY
# candidate of at least WEAK_READS reads (scoring >= WEAK_MIN, the registry's own floor), while no other map is
# the only candidate of more than one read, is identified. A read with a close runner-up counts for nobody (the
# three RPD maps), and a read that is a piece of the REALM name names nothing (the Gas Heaven trap, below).
# Chosen on those two live misses; on the recorded live reads of the 33 other trials it changes nothing (a no-harm
# check, no further gain measured).
WEAK_READS = 4
WEAK_MIN = 60.0
# An UNLISTED map (a map the registry does not know - a new release): the title is read clearly and the same way
# again and again, and matches nothing. UNLISTED_READS reads of a title-like line (two lines: title + realm, at
# least UNLISTED_LETTERS letters) that match no registry map at all and agree with each other (rapidfuzz ratio
# >= UNLISTED_AGREE) give an id derived from a hash of the line - the text itself is never kept or stored. Grass
# fragments of a known title do not agree with each other and give nothing (2026-12-14_210756).
UNLISTED_READS = 3
TRUNCATED_EXTRA = 0.16  # how much wider the second look is when the title may be cut off by the box
UNLISTED_LETTERS = 6
UNLISTED_AGREE = 90.0
UNLISTED_SALT = "dbm-unlisted-v1|"


@dataclass(frozen=True, slots=True)
class TitleRead:
    ts_ns: int
    title: str  # the matched map's NAME as the registry spells it ("" when nothing matched) - never OCR text
    realm: str  # the matched map's realm when the realm line agreed, else ""
    map_id: str | None
    score: float  # 0..100
    realm_ok: bool | None  # None = no realm line read


def split_title(lines: list[str]) -> tuple[str, str]:
    """(title, realm) from the OCR lines of the title region: the first two non-trivial lines."""
    good = [ln.strip() for ln in lines if sum(c.isalpha() for c in ln) >= 4]
    title = good[0] if good else ""
    realm = good[1] if len(good) > 1 else ""
    return title, realm


def realm_score(registry: MapRegistry, map_id: str, realm_text: str) -> float:
    from rapidfuzz.fuzz import ratio

    realm = registry.get(map_id).realm
    return float(ratio(normalize_name(realm), normalize_name(realm_text)))


def realm_fragment(registry: MapRegistry, map_id: str, title: str, score: float) -> bool:
    """Is the line (a piece of) the map's REALM name rather than the map's own name? "AUTOHAVEN" scored 63 for
    Gas Heaven and "WRECKERS" 76 for Wreckers' Yard: both are realm words and name no map. A line no longer than
    the realm name that lies inside it (partial ratio >= 90), or that is closer to the realm than to the map,
    is a realm fragment. A whole title that contains the realm ("Raccoon City Police Station") is longer."""
    from rapidfuzz.fuzz import partial_ratio, ratio

    realm = normalize_name(registry.get(map_id).realm)
    line = normalize_name(title)
    if not realm or not line:
        return False
    if len(line) <= len(realm) + 1 and float(partial_ratio(line, realm)) >= 90.0:
        return True
    return float(ratio(line, realm)) > score


def title_consensus(
    tops: list[tuple[str | None, float]], *, accept: float = 85.0, reads: int = 2, sure: float = 97.0
) -> tuple[str, float, str] | None:
    """(map id, confidence 0..1, "strong" | "weak") from the TOP match of each title read of one trial, or None.

    strong: ``reads`` reads >= ``accept`` (or one >= ``sure``) and no other map that strong (an ambiguity is no
    decision); weak: see WEAK_READS."""
    from collections import defaultdict

    by: dict[str, list[float]] = defaultdict(list)
    for mid, sc in tops:
        if mid:
            by[mid].append(sc)
    strong = [m for m, v in by.items() if sum(x >= accept for x in v) >= reads or max(v) >= sure]
    if len(strong) == 1:
        return strong[0], round(max(by[strong[0]]) / 100.0, 4), "strong"
    if strong:
        return None
    weak = [m for m, v in by.items() if sum(x >= WEAK_MIN for x in v) >= WEAK_READS]
    others = [len(v) for m, v in by.items() if m not in weak]
    if len(weak) == 1 and max(others, default=0) <= 1:
        good = [x for x in by[weak[0]] if x >= WEAK_MIN]
        return weak[0], round(sum(good) / len(good) / 100.0, 4), "weak"
    return None


def unlisted_id_of(normalised_title: str) -> str:
    """A stable id for an unlisted map: the same title gives the same id on every trial (its routes and
    checkpoints collect under it), and the id does not reveal the text (a salted, truncated hash)."""
    import hashlib

    return "unlisted-" + hashlib.sha256((UNLISTED_SALT + normalised_title).encode("utf-8")).hexdigest()[:10]


class MapTitleReader:
    def __init__(
        self,
        region: Region,
        spotter: TextSpotter,
        registry: MapRegistry,
        *,
        source: MapSource = MapSource.OCR_INTRO,
        hz: float = 4.0,
    ) -> None:
        self.region = region
        # While the HUD layout is still open (another aspect ratio, the first trial there): the title box
        # of each candidate layout, the likeliest first, then the union. Each is read on its own and the
        # best read counts. Through the union alone the title of the owner's first 16:10 trials scored
        # 0.69-0.71 in replay - and the layout is only decided once the HUD is up, AFTER the title.
        self.alt_regions: tuple[Region, ...] = ()
        self.spotter = spotter
        self.registry = registry
        self.source = source
        self.period_ns = int(1e9 / hz)
        self._last_ns = -(10**18)
        self.reads: list[TitleRead] = []
        self._prefix_cache: dict[str, bool] = {}
        self.may_be_unlisted = True  # the pipeline: only the intro of a trial that began on screen (not SPECTATE)
        self.reset()

    def reset(self) -> None:
        self.reads.clear()
        self._unmatched: list[str] = []  # normalised unmatched title lines - in memory, this trial only, never stored
        self.title_seen = False  # a title-like line was on screen this trial (an unreadable one included)

    def _longer_names(self, map_id: str) -> bool:
        """Is another map's name this map's name plus more words (RPD -> RPD East Wing / West Wing)?"""
        if map_id not in self._prefix_cache:
            name = normalize_name(self.registry.get(map_id).name)
            self._prefix_cache[map_id] = any(
                normalize_name(m.name).startswith(name + " ") for m in self.registry.all() if m.id != map_id
            )
        return self._prefix_cache[map_id]

    def unlisted_id(self) -> str | None:
        """The id of an unlisted map when this trial's title read clearly as something the registry lacks."""
        if len(self._unmatched) < UNLISTED_READS:
            return None
        from rapidfuzz.fuzz import ratio

        for anchor in self._unmatched:
            agree = [u for u in self._unmatched if ratio(anchor, u) >= UNLISTED_AGREE]
            if len(agree) >= UNLISTED_READS:
                return unlisted_id_of(max(set(agree), key=agree.count))
        return None

    def update(self, image_bgr: np.ndarray, ts_ns: int) -> list[MapCandidate]:
        if ts_ns - self._last_ns < self.period_ns:
            return []
        self._last_ns = ts_ns
        out: list[MapCandidate] = []
        best: TitleRead | None = None
        any_title = False
        for region in self.alt_regions or (self.region,):
            title, got, read = self._read(image_bgr, ts_ns, region)
            any_title = any_title or bool(title)
            if got and (not out or got[0].confidence > out[0].confidence):
                out, best = got, read
            if got and got[0].confidence >= GOOD_READ:
                break  # as good as a title read gets: the other boxes cannot add anything
        if not any_title:
            return []
        if out and self._longer_names(out[0].map_id):
            # the title may run past the box: "RACCOON CITY POLICE STATION EAST WING" ends at 0.51 of the width,
            # the box at 0.43 (2026-12-14_195606: three RPD maps, no decision). Read once more through a box
            # TRUNCATED_EXTRA wider - only then: a wider box over grass lost two titles out of two (m14 bench).
            base = self.region
            wide = replace(base, w=min(base.w + TRUNCATED_EXTRA, 1.0 - base.x))
            _t, got, read = self._read(image_bgr, ts_ns, wide)
            if got and got[0].confidence > out[0].confidence:
                out, best = got, read
        self.reads.append(best or TitleRead(ts_ns, "", "", None, 0.0, None))
        # the best candidate plus close runners-up (so MapIdentifier can raise MapAmbiguous); far
        # runners-up would only add noise to its votes
        return [c for c in out if out and c.confidence >= out[0].confidence - 0.05]

    def _read(
        self, image_bgr: np.ndarray, ts_ns: int, region: Region
    ) -> tuple[str, list[MapCandidate], TitleRead | None]:
        """One title box: (the title line, the candidates it matches, the best read)."""
        title, realm = split_title(self.spotter.lines(image_bgr, region))
        if not title:
            return "", [], None
        self.title_seen = True
        out: list[MapCandidate] = []
        best: TitleRead | None = None
        matches = self.registry.match_title(title)
        norm = normalize_name(title)
        if (
            self.may_be_unlisted
            and not matches
            and realm
            and sum(c.isalpha() for c in norm) >= UNLISTED_LETTERS
            and len(self._unmatched) < 64
        ):
            self._unmatched.append(norm)
        for m in matches:
            if realm_fragment(self.registry, m.map_id, title, m.score):
                continue  # the realm line (or a piece of it) read as the title: it names no map
            ok: bool | None = None
            if realm:
                ok = realm_score(self.registry, m.map_id, realm) >= REALM_MIN
                if not ok:
                    continue
            out.append(
                MapCandidate(
                    ts_ns=ts_ns,
                    map_id=m.map_id,
                    confidence=round(m.score / 100.0, 4),
                    source=self.source,
                    raw_text=m.matched_alias,
                )
            )
            if best is None:
                best = TitleRead(
                    ts_ns, m.matched_alias, self.registry.get(m.map_id).realm if ok else "", m.map_id, m.score, ok
                )
        return title, out, best
