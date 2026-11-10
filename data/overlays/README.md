# Personal reference overlays (never committed)

Community top-down map images (callout maps, tile atlases, wiki outlines) are other people's
work and are derived from Behaviour Interactive's assets. DeadByMapper never bundles or
redistributes them.

What lives here in the repo:

- `README.md` - this file.
- `sources.json` - the manifest: per map, where each reference image comes from (URL, page,
  author/attribution, licence note), plus the `sha256`, `size_px` and `fetched` date written by
  the fetch tool. It holds URLs and numbers, never image bytes. (`.gitignore` ignores this
  folder; the manifest is tracked explicitly.)

Everything else (the images) lives only on your PC in
`%LOCALAPPDATA%\DeadByMapper\overlays\`, named `<map_id>.<variant><ext>`:

```
uv run python tools/fetch_overlays.py --list        # what the manifest lists, what you have
uv run python tools/fetch_overlays.py               # download what is missing (polite, robots.txt honoured)
uv run python tools/register_overlays.py --report   # derive bounds + overlay affine (dry run)
uv run python tools/register_overlays.py --write    # write them into data/maps/**.json
uv run python tools/overlay_preview.py --all        # check every registration by eye (qa/screens/overlays/)
```

The map JSON references the image by file name only (`overlay.image`) together with the
pixel->metre affine (`overlay.px_to_m`), the attribution (`overlay.source`) and
`overlay.calibrated` (false until an in-game check confirms the registration).

You can also save any image by hand into the folder (for a site that does not allow automated
downloads) and register it in the map editor (M5): two border-wall posts 8 m apart set the
scale, two known landmarks set rotation/offset.

What IS committed: numbers we derive or measure (bounds, dimensions, affine transforms,
coordinates you author), stored in `data/maps/**.json` with `sources` noting where they came from.
