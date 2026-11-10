"""Map name from the intro title (and, later, the pause/TAB menu).

Verified on the user's learn recording 2026-11-09_222643: as the intro camera starts, the game prints the
map name in caps bottom-left ("AZAROV'S RESTING PLACE") with the realm under it ("AUTOHAVEN WRECKERS").
Windows OCR reads both lines in ~6-7 ms on the ``intro_map_title`` crop; the title was on screen for
~4.5 s (267.5-272.0 s) and read correctly on 4 of 5 reads (one read "PEACE" for "PLACE", which the fuzzy
matcher still maps to the right map with a lower score).

The realm line is a consistency check: when it is read and clearly names a different realm than the
candidate map's, the candidate is dropped (a wrong map is worse than none).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..capture.regions import Region
from ..core.events import MapCandidate, MapSource
from ..world.map_registry import MapRegistry, normalize_name
from .screen_text import TextSpotter

REALM_MIN = 70.0  # rapidfuzz score below which a read realm line contradicts the candidate


@dataclass(frozen=True, slots=True)
class TitleRead:
    ts_ns: int
    title: str  # the map-name line (public game text, no player names)
    realm: str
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
        title, realm = split_title(self.spotter.lines(image_bgr, self.region))
        if not title:
            return []
        out: list[MapCandidate] = []
        best: TitleRead | None = None
        for m in self.registry.match_text(title):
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
                    raw_text=title,
                )
            )
            if best is None:
                best = TitleRead(ts_ns, title, realm, m.map_id, m.score, ok)
        self.reads.append(best or TitleRead(ts_ns, title, realm, None, 0.0, None))
        # the best candidate plus close runners-up (so MapIdentifier can raise MapAmbiguous); far
        # runners-up would only add noise to its votes
        return [c for c in out if out and c.confidence >= out[0].confidence - 0.05]
