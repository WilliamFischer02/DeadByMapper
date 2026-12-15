# Third-party notices

DeadByMapper ships no third-party code, images or data files. Some NUMBERS in `data/maps/**.json`
(`tile_grid`, `callouts`, `callout_*` structures) were derived from the sources below; each map file
names them in `sources` and in its `notes` paragraph after `[callout import]`.

## ameljavaid/dbd-clock-overlay - `tools/final.json` (MIT)

Source: https://github.com/ameljavaid/dbd-clock-overlay (pinned commit in `data/overlays/sources.json`,
section `datasets`). The file itself is not in this repository: `tools/fetch_overlays.py` downloads it to
the user's private overlays folder and `tools/import_callouts.py` reads it there.

Used for: the 8 m tile grid of each map ('#' / '.'), the positions of the clock labels 1-12 and callout
words, and the boxes of main buildings, shacks and landmarks.

The repository's own note says its clock positions follow Hens' callout maps (next section), which publish
no licence; the owner should know that the MIT grant may not cover what was traced from them.

The tile grids and label positions in `data/maps/` may be a substantial portion of that file, so its
licence notice is reproduced here as found in `LICENSE` at the pinned commit
(`bb1b346e8c0dd57a7025bf613c292a5fc1014dfe`, fetched 2026-12-14):

```
MIT License

Copyright (c) 2026 DBD Clock Overlay contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Hens' callouts (hens333.com/callouts; images by Lethia and diesermerlin) - no licence published

Nothing from these images is in this repository. `tools/import_callouts.py` reads the user's own
downloaded copy of the "no numbers" tile sheets to classify tile-grid cells (main building, shack,
shaded squares) on maps whose shape agrees with the wiki outline. The site publishes no licence or terms:
the images stay in the user's private folder and are never committed or redistributed.

## Dead by Daylight Wiki (deadbydaylight.wiki.gg)

Map outlines, tile areas and dimensions were derived (as numbers) from the wiki's "Map Layout" diagrams -
IMAGES uploaded by wiki contributors; the wiki states CC BY-NC-SA for its content unless noted otherwise,
and the licence of an individual image is on its file page (see `docs/MAP_SPEC.md` and each map's
`sources`). No wiki image is in this repository. Note the NC term: this project is non-commercial.

Multi-floor maps (Midwich Elementary School, The Game; `tools/import_floors.py`): each floor's outline, holes,
stair / drop positions and exit-gate hints were derived as NUMBERS from the wiki's per-floor "Map Layout"
drawings (e.g. `MidwichElementarySchoolOutline_LowerFloor.png`, `TheGameOutline_UpperFloor.png`), and the
per-floor areas from the wiki's `Module:Datatable` (CC BY-NC-SA 3.0). Each map names them in `sources`, in
`floors[].source` and in its `notes` paragraph after `[floor import]`.

## Turn-rate seed (`data/game/turn_rate_seed.json`)

Measured on the project owner's own recordings. Its provenance text quotes one factual sentence from a
comment in `isJeffu/dbd-clock-overlay` (GPL-3.0) as an independent data point; no code was taken.
