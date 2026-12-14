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

The MIT License applies to that file. Its copyright and permission notice must accompany copies of it;
the notice is reproduced in the downloaded repository's `LICENSE` file, which is the authoritative text
(this repository does not copy the data file, and so does not reproduce the notice text from memory).

## Hens' callouts (hens333.com/callouts; images by Lethia and diesermerlin) - no licence published

Nothing from these images is in this repository. `tools/import_callouts.py` reads the user's own
downloaded copy of the "no numbers" tile sheets to classify tile-grid cells (main building, shack,
shaded squares) on maps whose shape agrees with the wiki outline. The site publishes no licence or terms:
the images stay in the user's private folder and are never committed or redistributed.

## Dead by Daylight Wiki (deadbydaylight.wiki.gg) - page text CC BY-NC-SA 3.0

Map outlines, tile areas and dimensions were derived from the wiki's "Map Layout" diagrams
(see `docs/MAP_SPEC.md` and each map's `sources`).

## Turn-rate seed (`data/game/turn_rate_seed.json`)

Measured on the project owner's own recordings. Its provenance text quotes one factual sentence from a
comment in `isJeffu/dbd-clock-overlay` (GPL-3.0) as an independent data point; no code was taken.
