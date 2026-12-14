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
    uv run python tools/fetch_overlays.py --datasets-only        # only the data files (``datasets``)

Hashed file names (``resolve: "page_img:<style>"``): some sites name their images by a content hash
that changes whenever the picture is re-exported (hens333.com: ``/_astro/<slug>.<hash>.webp``). Such
an entry keeps its ``page_url`` and the image URL is RESOLVED from that page at fetch time: the one
``<img data-style="<style>">`` without ``srcset`` whose file is ``<slug>.<8-char hash>.<ext>`` on the
page's own host. ``url`` holds the last URL resolved (written back after a download). A page serves
all styles of one map, so it is fetched once per run.

Datasets (manifest ``datasets``): data files that are not images (e.g. the MIT-licensed callout trace
``final.json``) - saved as ``dataset.<name>.json`` after a JSON parse check, same politeness and cap.

Politeness: one request at a time, a generic User-Agent that carries nothing about the user, a
per-site minimum interval (manifest ``sites.<id>.min_interval_s``, never below 1 s) and robots.txt
is honoured. Downloads are untrusted: they are size-capped, sniffed by magic bytes, decoded with
OpenCV to prove they are images, and written atomically. Nothing from the folder is ever executed.

File names: every entry is saved as ``<map_id>.<variant><ext>`` (extension from the sniffed
bytes); a dataset as ``dataset.<name>.json``. Nothing already in the folder is renamed, and without
``--force`` nothing is overwritten. The entry marked ``primary`` is the one the map JSON ``overlay.image`` points at
(``tools/register_overlays.py --write`` sets the flag).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html.parser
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
RESOLVE_RE = re.compile(r"^page_img:([a-z0-9_-]+)$")
DATASET_RE = re.compile(r"^[a-z0-9_]+$")
MAX_PAGE_BYTES = 2 * 1024 * 1024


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
    resolve: str | None = None  # "page_img:<style>": the image URL is read from page_url at fetch time


@dataclass(frozen=True, slots=True)
class Dataset:
    """A non-image data file (JSON) listed under the manifest's ``datasets``."""

    name: str
    site: str
    url: str
    page_url: str | None = None
    title: str | None = None
    author: str | None = None
    licence: str | None = None
    sha256: str | None = None
    fetched: str | None = None
    note: str | None = None


@dataclass(slots=True)
class Manifest:
    sites: dict[str, Site]
    entries: list[Entry]
    raw: dict = field(default_factory=dict)
    datasets: list[Dataset] = field(default_factory=list)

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
            resolve = it.get("resolve")
            if resolve is not None:
                if not RESOLVE_RE.match(str(resolve)):
                    raise ManifestError(f"{map_id}/{variant}: bad resolve {resolve!r} (expected 'page_img:<style>')")
                if urllib.parse.urlsplit(it.get("page_url") or "").scheme != "https":
                    raise ManifestError(f"{map_id}/{variant}: resolve needs an https page_url")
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
                    resolve=resolve,
                )
            )
        if primaries > 1:
            raise ManifestError(f"{map_id}: more than one primary image")
    datasets: list[Dataset] = []
    for name, it in (data.get("datasets") or {}).items():
        if not DATASET_RE.match(name):
            raise ManifestError(f"bad dataset name {name!r}")
        if it.get("site") not in sites:
            raise ManifestError(f"dataset {name}: unknown site {it.get('site')!r}")
        url = it.get("url", "")
        if urllib.parse.urlsplit(url).scheme != "https":
            raise ManifestError(f"dataset {name}: url must be https: {url!r}")
        sha = it.get("sha256")
        if sha is not None and not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ManifestError(f"dataset {name}: bad sha256")
        datasets.append(
            Dataset(
                name=name,
                site=it["site"],
                url=url,
                page_url=it.get("page_url"),
                title=it.get("title"),
                author=it.get("author"),
                licence=it.get("licence"),
                sha256=sha,
                fetched=it.get("fetched"),
                note=it.get("note"),
            )
        )
    return Manifest(sites=sites, entries=entries, raw=data, datasets=datasets)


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


def dataset_filename(ds: Dataset) -> str:
    if not DATASET_RE.match(ds.name):
        raise ManifestError(f"unsafe dataset name {ds.name!r}")
    return f"dataset.{ds.name}.json"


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


def check_json(data: bytes) -> str | None:
    """None if ``data`` is a UTF-8 JSON object, else a human reason."""
    try:
        obj = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return f"not JSON ({exc.__class__.__name__})"
    return None if isinstance(obj, dict) else "not a JSON object"


# --------------------------------------------------------------------------- page resolver (pure)
class _ImgTags(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            self.tags.append(dict(attrs))


def resolve_page_image(page_html: str, page_url: str, style: str) -> str:
    """Absolute URL of the full-size image of ``style`` on a per-map page (see the module doc).

    The file must be ``<slug>.<8-char hash>.<ext>`` where ``<slug>`` is the page's last path segment,
    on the page's own host, from an ``<img data-style=style>`` WITHOUT ``srcset`` (thumbnails carry a
    srcset and a second suffix). Exactly one such image must exist; anything else raises ValueError,
    so a redesigned page fails loudly instead of fetching the wrong picture."""
    page = urllib.parse.urlsplit(page_url)
    slug = [p for p in page.path.split("/") if p][-1] if page.path.strip("/") else ""
    if not slug or not re.fullmatch(r"[a-z0-9-]+", slug):
        raise ValueError(f"cannot read a map slug from {page_url!r}")
    pat = re.compile(rf"^{re.escape(slug)}\.[A-Za-z0-9_-]{{8}}\.(webp|png|jpe?g|gif)$")
    parser = _ImgTags()
    parser.feed(page_html)
    found: list[str] = []
    for t in parser.tags:
        if t.get("data-style") != style or t.get("srcset") or not t.get("src"):
            continue
        absolute = urllib.parse.urljoin(page_url, str(t["src"]))
        parts = urllib.parse.urlsplit(absolute)
        if parts.scheme != "https" or parts.netloc != page.netloc:
            continue
        if pat.match(urllib.parse.unquote(parts.path.rsplit("/", 1)[-1])) and absolute not in found:
            found.append(absolute)
    if len(found) != 1:
        raise ValueError(f"{len(found)} full-size '{style}' images for {slug!r} on {page_url}")
    return found[0]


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
        self._pages: dict[str, str] = {}

    def _wait(self, host: str, interval: float) -> None:
        last = self._last.get(host)
        if last is not None:
            delay = interval - (time.monotonic() - last)
            if delay > 0:
                time.sleep(delay)
        self._last[host] = time.monotonic()

    def _get(self, url: str, interval: float, limit: int = MAX_BYTES, accept: str = "image/*,*/*;q=0.5") -> bytes:
        host = urllib.parse.urlsplit(url).netloc
        self._wait(host, interval)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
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

    def resolve(self, entry: Entry) -> str:
        """The URL to download for ``entry`` (resolved from its page when ``entry.resolve`` says so)."""
        if not entry.resolve:
            return entry.url
        m = RESOLVE_RE.match(entry.resolve)
        assert m and entry.page_url  # parse_manifest checked both
        site = self._sites[entry.site]
        if entry.page_url not in self._pages:
            if not self.robots_ok(entry.page_url, site):
                raise ValueError(f"robots.txt disallows (or is unreachable) for {entry.page_url}")
            raw = self._get(entry.page_url, site.min_interval_s, MAX_PAGE_BYTES, "text/html,*/*;q=0.5")
            self._pages[entry.page_url] = raw.decode("utf-8", "replace")
        return resolve_page_image(self._pages[entry.page_url], entry.page_url, m.group(1))

    def fetch(self, entry: Entry, url: str | None = None) -> bytes:
        site = self._sites[entry.site]
        return self._get(url or entry.url, site.min_interval_s)

    def fetch_dataset(self, ds: Dataset) -> bytes:
        return self._get(ds.url, self._sites[ds.site].min_interval_s, MAX_BYTES, "application/json,*/*;q=0.5")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def update_manifest_record(
    raw: dict, entry: Entry, sha: str, size: tuple[int, int], today: str, url: str | None = None
) -> None:
    for it in raw["maps"][entry.map_id]:
        if it["variant"] == entry.variant:
            it["sha256"] = sha
            it["fetched"] = today
            it["size_px"] = [size[0], size[1]]
            if url and entry.resolve:
                it["url"] = url  # the last URL resolved from the page


def update_dataset_record(raw: dict, ds: Dataset, sha: str, n_bytes: int, today: str) -> None:
    it = raw["datasets"][ds.name]
    it["sha256"] = sha
    it["fetched"] = today
    it["size_bytes"] = n_bytes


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
    ap.add_argument("--datasets-only", action="store_true", help="only the data files listed under 'datasets'")
    ap.add_argument("--no-datasets", action="store_true", help="skip the data files listed under 'datasets'")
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
    # datasets are not per map: they come along unless a map / variant filter or --no-datasets says otherwise
    datasets = (
        [] if (args.no_datasets or ((args.only or args.variant) and not args.datasets_only)) else manifest.datasets
    )
    if args.datasets_only:
        entries = []
    unknown = set(args.only) - {e.map_id for e in manifest.entries}
    if unknown:
        print(f"ERROR: not in manifest: {', '.join(sorted(unknown))}")
        return 2

    if args.list:
        for e in entries:
            have = existing_file(folder, e)
            mark = "*" if e.primary else " "
            print(f"{mark} {e.map_id:48} {e.variant:18} {e.site:8} {'have ' + have.name if have else 'missing'}")
        for ds in datasets:
            have_ds = (folder / dataset_filename(ds)).exists()
            print(f"  dataset {ds.name:40} {ds.site:8} {'have ' + dataset_filename(ds) if have_ds else 'missing'}")
        print(f"{len(entries)} entries, {len(datasets)} datasets, folder: {folder}")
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
            via = f" (resolved from {e.page_url} at fetch time, last: {e.url})" if e.resolve else f": {e.url}"
            print(f"would fetch {e.map_id}/{e.variant}{via}")
            continue
        site = manifest.sites[e.site]
        try:
            url = fetcher.resolve(e)
            if not fetcher.robots_ok(url, site):
                print(f"SKIP  {e.map_id}/{e.variant}: robots.txt disallows (or is unreachable) for {url}")
                failed += 1
                continue
            data = fetcher.fetch(e, url)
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
        if not args.no_record and (e.sha256 != sha or e.size_px != size or (e.resolve and url != e.url)):
            update_manifest_record(manifest.raw, e, sha, size, today, url)
            changed_manifest = True
    for ds in datasets:
        path = folder / dataset_filename(ds)
        if path.exists() and not args.force:
            skipped += 1
            continue
        if args.dry_run:
            print(f"would fetch dataset {ds.name}: {ds.url}")
            continue
        try:
            if not fetcher.robots_ok(ds.url, manifest.sites[ds.site]):
                print(f"SKIP  dataset {ds.name}: robots.txt disallows (or is unreachable) for {ds.url}")
                failed += 1
                continue
            data = fetcher.fetch_dataset(ds)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            print(f"FAIL  dataset {ds.name}: {exc}")
            failed += 1
            continue
        why = check_json(data)
        if why:
            print(f"FAIL  dataset {ds.name}: {why} ({len(data)} bytes)")
            failed += 1
            continue
        sha = sha256_hex(data)
        if ds.sha256 and ds.sha256 != sha:
            print(
                f"NOTE  dataset {ds.name}: changed upstream since {ds.fetched} - "
                "re-run tools/import_callouts.py --report"
            )
        write_atomic(path, data)
        print(f"OK    dataset {ds.name} -> {path.name} ({len(data) // 1024} KiB)")
        ok += 1
        if not args.no_record and ds.sha256 != sha:
            update_dataset_record(manifest.raw, ds, sha, len(data), today)
            changed_manifest = True
    if changed_manifest:
        save_manifest(Path(args.manifest), manifest.raw)
    print(f"fetched {ok}, already present {skipped}, failed {failed}; folder: {folder}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
