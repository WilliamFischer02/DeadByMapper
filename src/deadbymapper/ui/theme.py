"""Design tokens (single source of truth, exposed to QML as the ``theme`` context property).

Colour roles use an Okabe-Ito based palette (colour-blind safe) and every marker is ALSO coded
by shape, so meaning never depends on colour alone. QML colours are #AARRGGBB.
Change tokens here, never hard-code colours in QML.
"""

from __future__ import annotations

OKABE_ITO = {
    # surfaces
    "bg": "#0B0E13",
    # Pane glass: this base colour at ``bridge.paneOpacity`` (settings.ui.pane_opacity, live) behind the
    # header/footer, and at ``paneOpacity * paneViewportK`` behind the map, so the game shows through.
    # Flat alpha only - no blur, no acrylic (crisp by rule). Markers and text are never translucent.
    "paneBase": "#0B0E13",
    "paneViewportK": 0.6,
    "surface": "#121821",
    "surface2": "#18202B",
    "surface2Clear": "#0018202B",  # `surface2` at 0 % - list-edge fade inside popups
    "surfaceHover": "#1E2733",
    "surfaceClear": "#00121821",  # `surface` at 0 % - end of the list-edge fade (same hue, no grey band)
    "field": "#0F141B",  # recessed input well (filter box) on surface2
    "hairline": "#1FFFFFFF",
    "hairlineStrong": "#33FFFFFF",
    # text
    "text": "#F2F5F8",
    "textDim": "#A7B0BC",
    "textMute": "#6E7886",
    # map layer (desaturated so semantic markers pop pre-attentively)
    "mapFill": "#131A23",
    "mapFillGlass": "#24131A23",  # `mapFill` at 14 %: tints the playable area on the see-through pane
    "mapStroke": "#2C3846",
    "structFill": "#222C39",
    "structFillGlass": "#B3222C39",  # `structFill` at 70 %: obstacles stay readable over bright scenes
    "structStroke": "#3A4859",
    "tileStroke": "#2A3542",
    "grid": "#09FFFFFF",
    "gridMajor": "#13FFFFFF",
    # map detail (docs/UI_DESIGN.md "Map detail"): drawn from numbers, quieter than every marker
    "lattice": "#1CFFFFFF",  # the 16 m tile lattice under the tiles switch, 11 % (gridMajor is 7.5 %)
    "zoneLine": "#38FFFFFF",  # 3 x 3 zone dividers, 22 %, clipped to the outline
    "refStroke": "#9EA7B0BC",  # reference squares / structures (one published arrangement), `textDim` 62 %
    "mapLabelBack": "#B30B0E13",  # backing of a label on the map, `paneBase` 70 % (as the scale bar)
    "mapLabelBackQuiet": "#8C0B0E13",  # backing of a quiet label (words, reference letters), 55 %
    # a key's confirmation on the map ("Generator noted", ~2 s): `paneBase` at 92 % - text on it reads over any scene
    "toastBack": "#EB0B0E13",
    # AREA display: you are somewhere in here (soft disc, dashed rim) - `player` hue, never a dot
    "regionFill": "#38F2F5F8",  # centre, 22 % (= playerHalo)
    "regionFillEdge": "#1AF2F5F8",  # 70 % of the radius, 10 %
    "regionEdge": "#B3F2F5F8",  # dashed rim, 70 %
    "trail": "#66F2F5F8",
    "route": "#B3F2F5F8",  # post-match route, 70 % (the whole trial, drawn bolder than the live trail)
    "trailRibbon": "#47F2F5F8",  # "around you" in 3-D: the trail as a ribbon on the tilted ground, 28 %
    "aroundGrid": "#0FFFFFFF",  # "around you": the light ground grid that moves under the dot, 6 %
    "aroundGridMajor": "#1AFFFFFF",  # ... every 4th line, 10 %
    # 3-D map (ui/map3d, docs/UI_DESIGN.md "3-D map"): faces are these tokens with RGB scaled per facing
    # (ui/map3d/live.py: top 1.0 / south wall 0.74 / sides and inside 0.52) - no other colour is made up
    "m3dStruct": "#8595A8",  # walls, roofs, stairs, window frames: the roof tone; walls darker by facing
    "m3dEdge": "#1E262F",  # 1 px edge of a solid face: dark, so light faces read as crisp volumes
    "m3dWallTop": "#B4BFCB",  # the outer wall's top edge (the line the eye follows round the map)
    "m3dShadow": "#59000000",  # a building's short ground shadow, black 35 %
    "m3dSlab": "#D918202B",  # an upper floor's surface, `surface2` at 85 %: what lies under it stays under it
    "m3dSlabRef": "#8C18202B",  # a floor whose outline is not verified, 55 % (with a dashed `refStroke` edge)
    "m3dGhost": "#59A7B0BC",  # ghost (a floor of unknown height, a thing upstairs): dashed edge, `textDim` 35 %
    "m3dRefFill": "#738595A8",  # a reference building / shack in 3-D: `m3dStruct` at 45 %, seen through (dashed edge)
    "m3dSeen": "#66F2F5F8",  # walls the depth lane observed on this walk: the `player` hue at 40 % (alpha x confidence)
    "pallet": "#F0E442",  # Okabe-Ito yellow - pallet (a board: standing = up, lying = dropped)
    # semantic markers
    "player": "#F2F5F8",
    "gen": "#E69F00",  # orange   - generator (diamond)
    "genDone": "#009E73",  # green    - completed (diamond + tick)
    "genRegress": "#D55E00",  # vermilion- regressing (diamond + pulse)
    "gate": "#56B4E9",  # sky blue - exit gate (bar on the edge)
    "hatch": "#CC79A7",  # purple   - hatch (ring)
    "danger": "#E5484D",  # terror radius ring
    "minor": "#A7B0BC",  # chests / totems / hooks you found, vault spots: small, quiet outlines (shape-coded)
    # the basement (its stairs are near here, up to ~15 m): an AREA in the `minor` hue, flat (no fade, unlike
    # the player's own "somewhere in here"), dotted rim, a stairs glyph + word in it - never a point
    "basementFill": "#1AA7B0BC",  # `minor` 10 %
    "basementEdge": "#A6A7B0BC",  # dotted rim, `minor` 65 %
    # derived alpha variants (#AARRGGBB) - keep the hue of their base token
    "dangerFill": "#21E5484D",  # killer band fill, 13 %
    "dangerFillChase": "#33E5484D",  # killer band fill in chase, 20 %
    "dangerEdge": "#BFE5484D",  # band outer edge, 75 %
    "dangerInner": "#59E5484D",  # band inner edge, 35 %
    "gateCandidate": "#6156B4E9",  # possible (unconfirmed) gate spot, 38 %
    "playerHalo": "#38F2F5F8",  # uncertainty halo centre, 22 %
    "playerCone": "#73F2F5F8",  # heading cone base, 45 %
    "playerConeStrong": "#C7F2F5F8",  # "around you": the cone of the strongest mark on the pane, 78 %
    "playerClear": "#00F2F5F8",  # gradient end: same hue at 0 % (no grey fringe)
    "badgeVerified": "#2E009E73",
    "badgePartial": "#29F5B83D",
    "badgeSynthetic": "#2956B4E9",
    "badgeStub": "#0FFFFFFF",
    "warnEdge": "#59F5B83D",  # degraded sensor tile border, 35 %
    "downEdge": "#66E5484D",  # failing sensor tile border, 40 %
    "selection": "#6656B4E9",  # text selection in inputs, `gate` at 40 %
    "demoFill": "#2456B4E9",
    "demoStroke": "#7356B4E9",
    "gateEdge": "#B356B4E9",  # pane border once the exit gates are powered, `gate` at 70 %
    "meterTrack": "#40F2F5F8",  # unlit heartbeat-meter segment, 25 % (shows "1 of 3", not just red)
    "rec": "#E5484D",  # learn-mode recording dot (header only, 6 px)
    "focusRing": "#56B4E9",  # keyboard focus outline on dashboard controls
    "pressed": "#D9DEE4",  # primary button while pressed (between `player` and `white`)
    # chrome
    "rail": "#0D1117",
    "brandTile": "#151C26",
    "brandStroke": "#59F2F5F8",
    "onLight": "#0B0E13",  # text / outline drawn on light fills (button label, player dot outline)
    "white": "#FFFFFF",  # hover highlight, completed-gen tick
    # status
    "ok": "#3DD68C",
    "warn": "#F5B83D",
    "down": "#E5484D",
    "off": "#5B6573",
    # metrics
    "radius": 14,
    "radiusSmall": 8,
    "radiusTiny": 6,
    "scrollBar": 4,  # slim scrollbar thickness; the list reserves a gutter of scrollBar + 8
    "paneW": 380,
    "paneH": 452,
    # Layout system of the dashboard (docs/UI_DESIGN.md "Small windows"), logical px. The owner keeps the
    # dashboard on a small side screen: every page works from dashMinW x dashMinH up. Pages decide their
    # columns from THEIR OWN width against bpTwoCol / bpThreeCol and scroll vertically (PageScroll) when
    # the window is shorter than what they need - nothing is cut off or overlaps, no control is out of reach.
    "dashMinW": 480,
    "dashMinH": 400,
    "dashW": 1080,  # first-start size (shrunk to the screen it opens on, ui/dashboard_window.py)
    "dashH": 720,
    "bpRailCompact": 760,  # window narrower than this: the rail drops its captions (icons only)
    "bpShort": 560,  # window shorter than this: compact head (no subtitle, one-line activity), no footer
    "bpTwoCol": 680,  # page at least this wide: two columns
    "bpThreeCol": 820,  # page at least this wide: three columns (Live; the 960 px window still has three)
    "bpWideRoutes": 760,  # Routes page at least this wide: the list beside the work card
    "bpRoutesList": 1300,  # Routes page at least this wide: the trial list stays docked (else one button away)
    "bpRoutesRoomy": 1000,  # window at least this high: the Routes editor keeps the dashboard's subtitle and footer
    "railW": 80,
    "railWCompact": 56,
    "gutter": 28,  # page margin, roomy window
    "gutterCompact": 12,  # page margin, compact window
    "gap": 16,  # between cards
    "gapCompact": 12,
    # type
    "font": "Segoe UI Variable Text",
    "fontDisplay": "Segoe UI Variable Display",
    "fontMono": "Cascadia Mono",
}

THEMES = {"okabe_ito": OKABE_ITO}


def theme(name: str = "okabe_ito") -> dict[str, object]:
    return dict(THEMES.get(name, OKABE_ITO))
