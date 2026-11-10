"""Download personal-reference map images listed in data/overlays/sources.json.

The images are other people's work (community map outlines / callout maps, some derived from
Behaviour Interactive's art). They are saved ONLY into the user's overlays folder
(``%LOCALAPPDATA%\\DeadByMapper\\overlays\\``) for personal reference and are never committed,
bundled or redistributed (docs/adr/0005, docs/FAIR_PLAY.md "Data, copyright and privacy").

This is the project's ONLY network code path for map data. It runs only when a person invokes it;
the app never imports it.

    uv run python tools/fetch_overlays.py --list                 # what is in the manifest / on disk
    uv run python tools/fetch_overlays.py                        # fetch everything missing
    uv run python tools/fetch_overlays.py --only macmillan_estate.coal_tower
    uv run python tools/fetch_overlays.py --variant callouts     # one kind of image only
    uv run python tools/fetch_overlays.py --force                # re-download existing files
    uv run python tools/fetch_overlays.py --dry-run              # print what would be fetched

Politeness: one request at a time, a generic User-Agent that carries nothing about the user, a
per-site minimum interval (manifest ``sites.<id>.min_interval_s``, never below 1 s) and robots.txt
is honoured. Downloads are untrusted: they are size-capped, sniffed by magic bytes, decoded with
OpenCV to prove they are images, and written atomically. Nothing from the folder is ever executed.

File names: every entry is saved as ``<map_id>.<variant><ext>`` (extension from the sniffed
bytes). The entry marked ``primary`` is the one the map JSON ``overlay.image`` points at
(``tools/register_overlays.py --write`` sets the flag).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MANIFEST = ROOT / "data" / "overlays" / "sources.json"
# Generic on purpose: no app name, no user name, no contact details (privacy rule in CLAUDE.md).
USER_AGENT = "Mozilla/5.0 (compatible; personal-reference-image-fetch/1.0)"
MAX_BYTES = 25 * 1024 * 1024
MIN_INTERVAL_S = 1.0
TIMEOUT_S = 30

MAP_ID_RE = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")
VARIANT_RE = re.compile(r"^[a-z0-9_]+$")
IMAGE_EXTS = (".png", ".jpg", ".webp", ".gif")


# --------------------------------------------------------------------------- manifest (pure)
@dataclass(frozen=True, slots=True)
class Site:
    id: str
    name: str
    home: str
    licence: str
    min_interval_s: float = 1.5
    robots: str | None = None


@dataclass(frozen=True, slots=True)
class Entry:
    map_id: str
    variant: str
    site: str
    url: str
    page_url: str | None = None
    title: str | None = None
    author: str | None = None
    licence: str | None = None
    primary: bool = False
    sha256: str | None = None
    fetched: str | None = None
    size_px: tuple[int, int] | None = None
    note: str | None = None


@dataclass(slots=True)
class Manifest:
    sites: dict[str, Site]
    entries: list[Entry]
    raw: dict = field(default_factory=dict)

    def for_map(self, map_id: str) -> list[Entry]:
        return [e for e in self.entries if e.map_id == map_id]

    def primary(self, map_id: str) -> Entry | None:
        return next((e for e in self.for_map(map_id) if e.primary), None)


class ManifestError(ValueError):
    pass


def parse_manifest(data: dict) -> Manifest:
    """Validate the manifest dict. Raises ManifestError with a human message."""
    if not isinstance(data, dict) or "maps" not in data or "sites" not in data:
        raise ManifestError("manifest needs top-level 'sites' and 'maps'")
    sites: dict[str, Site] = {}
    for sid, s in data["sites"].items():
        try:
            sites[sid] = Site(
                id=sid,
                name=s["name"],
                home=s["home"],
                licence=s["licence"],
                min_interval_s=max(MIN_INTERVAL_S, float(s.get("min_interval_s", 1.5))),
                robots=s.get("robots"),
            )
        except KeyError as exc:
            raise ManifestError(f"site {sid!r} is missing {exc}") from exc
    entries: list[Entry] = []
    for map_id, items in data["maps"].items():
        if not MAP_ID_RE.match(map_id):
            raise ManifestError(f"bad map id {map_id!r}")
        seen: set[str] = set()
        primaries = 0
        for it in items:
            variant = it.get("variant", "")
            if not VARIANT_RE.match(variant):
                raise ManifestError(f"{map_id}: bad variant {variant!r}")
            if variant in seen:
                raise ManifestError(f"{map_id}: duplicate variant {variant!r}")
            seen.add(variant)
            if it.get("site") not in sites:
                raise ManifestError(f"{map_id}/{variant}: unknown site {it.get('site')!r}")
            url = it.get("url", "")
            if urllib.parse.urlsplit(url).scheme != "https":
                raise ManifestError(f"{map_id}/{variant}: url must be https: {url!r}")
            sha = it.get("sha256")
            if sha is not None and not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ManifestError(f"{map_id}/{variant}: bad sha256")
            size = it.get("size_px")
            primaries += bool(it.get("primary", False))
            entries.append(
                Entry(
                    map_id=map_id,
                    variant=variant,
                    site=it["site"],
                    url=url,
                    page_url=it.get("page_url"),
                    title=it.get("title"),
                    author=it.get("author"),
                    licence=it.get("licence"),
                    primary=bool(it.get("primary", False)),
                    sha256=sha,
                    fetched=it.get("fetched"),
                    size_px=(int(size[0]), int(size[1])) if size else None,
                    note=it.get("note"),
                )
            )
        if primaries > 1:
            raise ManifestError(f"{map_id}: more than one primary image")
    return Manifest(sites=sites, entries=entries, raw=data)


def load_manifest(path: Path = MANIFEST) -> Manifest:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManifestError(f"manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest is not valid JSON: {exc}") from exc
    return parse_manifest(data)


# --------------------------------------------------------------------------- file names (pure)
def url_extension(url: str) -> str | None:
    """Image extension from the URL path (query ignored), normalised; None if not an image ext."""
    path = urllib.parse.unquote(urllib.parse.urlsplit(url).path).lower()
    ext = Path(path).suffix
    if ext == ".jpeg":
        ext = ".jpg"
    return ext if ext in IMAGE_EXTS else None


def target_filename(entry: Entry, ext: str) -> str:
    """Local file name inside the overlays folder. Never contains a path separator."""
    if not MAP_ID_RE.match(entry.map_id) or not VARIANT_RE.match(entry.variant):
        raise ManifestError(f"unsafe name parts: {entry.map_id!r} / {entry.variant!r}")
    if ext not in IMAGE_EXTS:
        raise ManifestError(f"not an image extension: {ext!r}")
    return f"{entry.map_id}.{entry.variant}{ext}"


def existing_file(folder: Path, entry: Entry) -> Path | None:
    for ext in IMAGE_EXTS:
        p = folder / target_filename(entry, ext)
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------- image checks (pure)
def sniff_image(data: bytes) -> str | None:
    """Return the extension for PNG/JPEG/WebP/GIF magic bytes, else None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    return None


def decode_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) if OpenCV can decode the bytes as an image, else None."""
    import cv2  # local import: keeps --list fast
    import numpy as np

    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None and data[:6] in (b"GIF87a", b"GIF89a"):
        return _gif_size(data)
    if img is None:
        return None
    return int(img.shape[1]), int(img.shape[0])


def _gif_size(data: bytes) -> tuple[int, int] | None:
    # OpenCV builds without the GIF decoder: read the logical screen size from the header.
    if len(data) < 10:
        return None
    w = int.from_bytes(data[6:8], "little")
    h = int.from_bytes(data[8:10], "little")
    return (w, h) if w > 0 and h > 0 else None


def robots_allows(robots_txt: str, url: str, user_agent: str = USER_AGENT) -> bool:
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(robots_txt.splitlines())
    return rp.can_fetch(user_agent, url)


# --------------------------------------------------------------------------- network (impure)
class Fetcher:
    def __init__(self, sites: dict[str, Site]) -> None:
        self._sites = sites
        self._last: dict[str, float] = {}
        self._robots: dict[str, str | None] = {}

    def _wait(self, host: str, interval: float) -> None:
        last = self._last.get(host)
        if last is not None:
            delay = interval - (time.monotonic() - last)
            if delay > 0:
                time.sleep(delay)
        self._last[host] = time.monotonic()

    def _get(self, url: str, interval: float, limit: int = MAX_BYTES) -> bytes:
        host = urllib.parse.urlsplit(url).netloc
        self._wait(host, interval)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "image/*,*/*;q=0.5"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            data = resp.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"response larger than {limit} bytes")
        return data

    def robots_ok(self, url: str, site: Site) -> bool:
        parts = urllib.parse.urlsplit(url)
        key = f"{parts.scheme}://{parts.netloc}"
        if key not in self._robots:
            try:
                self._robots[key] = self._get(key + "/robots.txt", site.min_interval_s, 512 * 1024).decode(
                    "utf-8", "replace"
                )
            except urllib.error.HTTPError as exc:
                # 4xx = no robots.txt = allowed; 5xx = be conservative.
                self._robots[key] = "" if 400 <= exc.code < 500 else None
            except (urllib.error.URLError, TimeoutError, ValueError):
                self._robots[key] = None
        txt = self._robots[key]
        return txt is not None and robots_allows(txt, url)

    def fetch(self, entry: Entry) -> bytes:
        site = self._sites[entry.site]
        return self._get(entry.url, site.min_interval_s)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def update_manifest_record(raw: dict, entry: Entry, sha: str, size: tuple[int, int], today: str) -> None:
    for it in raw["maps"][entry.map_id]:
        if it["variant"] == entry.variant:
            it["sha256"] = sha
            it["fetched"] = today
            it["size_px"] = [size[0], size[1]]


def save_manifest(path: Path, raw: dict) -> None:
    path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- CLI
def _overlays_dir(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        p.mkdir(parents=True, exist_ok=True)
        return p
    from deadbymapper.config.paths import overlays_dir

    return overlays_dir()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--out", help="target folder (default: the app's overlays folder)")
    ap.add_argument("--only", action="append", default=[], help="map id (repeatable)")
    ap.add_argument("--variant", action="append", default=[], help="variant name (repeatable)")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--list", action="store_true", help="list manifest entries and local state, no network")
    ap.add_argument("--dry-run", action="store_true", help="print what would be fetched, no network")
    ap.add_argument("--no-record", action="store_true", help="do not write sha256/fetched back to the manifest")
    args = ap.parse_args(argv)

    try:
        manifest = load_manifest(Path(args.manifest))
    except ManifestError as exc:
        print(f"ERROR: {exc}")
        return 2
    folder = _overlays_dir(args.out)
    entries = [
        e
        for e in manifest.entries
        if (not args.only or e.map_id in args.only) and (not args.variant or e.variant in args.variant)
    ]
    unknown = set(args.only) - {e.map_id for e in manifest.entries}
    if unknown:
        print(f"ERROR: not in manifest: {', '.join(sorted(unknown))}")
        return 2

    if args.list:
        for e in entries:
            have = existing_file(folder, e)
            mark = "*" if e.primary else " "
            print(f"{mark} {e.map_id:48} {e.variant:12} {e.site:8} {'have ' + have.name if have else 'missing'}")
        print(f"{len(entries)} entries, folder: {folder}")
        return 0

    fetcher = Fetcher(manifest.sites)
    today = dt.date.today().isoformat()
    ok = skipped = failed = 0
    changed_manifest = False
    for e in entries:
        have = existing_file(folder, e)
        if have and not args.force:
            skipped += 1
            continue
        if args.dry_run:
            print(f"would fetch {e.map_id}/{e.variant}: {e.url}")
            continue
        site = manifest.sites[e.site]
        try:
            if not fetcher.robots_ok(e.url, site):
                print(f"SKIP  {e.map_id}/{e.variant}: robots.txt disallows (or is unreachable) for {e.url}")
                failed += 1
                continue
            data = fetcher.fetch(e)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            print(f"FAIL  {e.map_id}/{e.variant}: {exc}")
            failed += 1
            continue
        ext = sniff_image(data)
        size = decode_size(data) if ext else None
        if ext is None or size is None:
            print(f"FAIL  {e.map_id}/{e.variant}: response is not a decodable image ({len(data)} bytes)")
            failed += 1
            continue
        sha = sha256_hex(data)
        if e.sha256 and e.sha256 != sha:
            print(f"NOTE  {e.map_id}/{e.variant}: image changed upstream since {e.fetched} - re-check its registration")
        if have and have.suffix != ext:
            have.unlink()
        path = folder / target_filename(e, ext)
        write_atomic(path, data)
        print(f"OK    {e.map_id}/{e.variant} -> {path.name} ({size[0]}x{size[1]}, {len(data) // 1024} KiB)")
        ok += 1
        if not args.no_record and (e.sha256 != sha or e.size_px != size):
            update_manifest_record(manifest.raw, e, sha, size, today)
            changed_manifest = True
    if changed_manifest:
        save_manifest(Path(args.manifest), manifest.raw)
    print(f"fetched {ok}, already present {skipped}, failed {failed}; folder: {folder}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
