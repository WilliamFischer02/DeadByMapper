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

from dataclasses import dataclass

import numpy as np

from ..capture.regions import Region
from ..core.events import MapCandidate, MapSource
from ..world.map_registry import MapRegistry, normalize_name
from .screen_text import TextSpotter

GOOD_READ = 0.9  # a title read this good ends the search through alternative boxes
REALM_MIN = 70.0  # rapidfuzz score below which a read realm line contradicts the candidate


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

    def reset(self) -> None:
        self.reads.clear()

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
        out: list[MapCandidate] = []
        best: TitleRead | None = None
        for m in self.registry.match_title(title):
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
