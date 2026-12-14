# Personal reference overlays (never committed)

Community top-down map images (callout maps, tile atlases, wiki outlines) are other people's
work and are derived from Behaviour Interactive's assets. DeadByMapper never bundles or
redistributes them.

What lives here in the repo:

- `README.md` - this file.
- `sources.json` - the manifest: per map, where each reference image comes from (URL, page,
  author/attribution, licence note), plus the `sha256`, `size_px` and `fetched` date written by
  the fetch tool. Entries with `resolve: page_img:<style>` (hens333.com, whose file names carry a
  content hash since Dec 2026) find their URL on the map's page at fetch time. A top-level
  `datasets` section lists third-party DATA files (today: the MIT callout trace `final.json` of
  ameljavaid/dbd-clock-overlay), fetched the same way as `dataset.<name>.json`. It holds URLs and
  numbers, never image or dataset bytes. (`.gitignore` ignores this folder; the manifest is
  tracked explicitly.)

Everything else (the images) lives only on your PC in
`%LOCALAPPDATA%\DeadByMapper\overlays\`, named `<map_id>.<variant><ext>`:

```
uv run python tools/fetch_overlays.py --list        # what the manifest lists, what you have
uv run python tools/fetch_overlays.py               # download what is missing (polite, robots.txt honoured)
uv run python tools/register_overlays.py --report   # derive bounds + overlay affine (dry run)
uv run python tools/register_overlays.py --write    # write them into data/maps/**.json
uv run python tools/import_callouts.py --report     # tile grid + clock / zone callouts from the trace (dry run)
uv run python tools/import_callouts.py --write
uv run python tools/overlay_preview.py --all        # check every registration by eye (qa/screens/overlays/)
```

Nothing already in the folder is renamed or deleted by the tools, and without `--force` nothing
is overwritten; a new variant gets a new file name (`callouts_dark`, `tiles`, `zones*`,
`tiles_iconographic` - see docs/MAP_SPEC.md).

The map JSON references the image by file name only (`overlay.image`) together with the
pixel->metre affine (`overlay.px_to_m`), the attribution (`overlay.source`) and
`overlay.calibrated` (false until an in-game check confirms the registration).

You can also save any image by hand into the folder (for a site that does not allow automated
downloads) and register it in the map editor (M5): two border-wall posts 8 m apart set the
scale, two known landmarks set rotation/offset.

What IS committed: numbers we derive or measure (bounds, dimensions, affine transforms, the 8 m
tile grid as text, callout label positions, coordinates you author), stored in
`data/maps/**.json` with `sources` noting where they came from. No image and no third-party data
file is ever committed.
