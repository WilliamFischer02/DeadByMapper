"""Personal-reference overlays: manifest, fetch-tool pure parts, registration data. No network here."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from deadbymapper.world.map_model import MapData, Overlay

ROOT = Path(__file__).resolve().parent.parent


def _load_tool(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.fixture(scope="module")
def fo():
    return _load_tool("fetch_overlays")


@pytest.fixture(scope="module")
def manifest_raw() -> dict:
    return json.loads((ROOT / "data/overlays/sources.json").read_text(encoding="utf-8"))


def _minimal(**over) -> dict:
    d = {
        "sites": {"s": {"name": "Site", "home": "https://example.org/", "licence": "personal use"}},
        "maps": {
            "realm.map": [
                {"variant": "outline", "site": "s", "url": "https://example.org/a/Map%20One.PNG?x=1", "primary": True},
                {"variant": "callouts", "site": "s", "url": "https://example.org/b.webp"},
            ]
        },
    }
    d.update(over)
    return d


# --------------------------------------------------------------------------- manifest
def test_committed_manifest_parses(fo, manifest_raw, registry):
    m = fo.parse_manifest(manifest_raw)
    assert len(m.entries) >= 40
    ids = {e.map_id for e in m.entries}
    assert ids <= {x.id for x in registry.all()}, ids - {x.id for x in registry.all()}
    for e in m.entries:
        assert e.url.startswith("https://")
        assert m.sites[e.site].licence
        assert e.author and e.page_url, f"{e.map_id}/{e.variant} needs attribution"


def test_manifest_min_interval_floor(fo):
    d = _minimal()
    d["sites"]["s"]["min_interval_s"] = 0.01
    assert fo.parse_manifest(d).sites["s"].min_interval_s >= 1.0


@pytest.mark.parametrize(
    ("mutate", "msg"),
    [
        (lambda d: d["maps"]["realm.map"][1].update(variant="outline"), "duplicate variant"),
        (lambda d: d["maps"]["realm.map"][1].update(variant="../x"), "bad variant"),
        (lambda d: d["maps"]["realm.map"][1].update(site="nope"), "unknown site"),
        (lambda d: d["maps"]["realm.map"][1].update(url="http://example.org/x.png"), "https"),
        (lambda d: d["maps"]["realm.map"][1].update(primary=True), "more than one primary"),
        (lambda d: d["maps"]["realm.map"][1].update(sha256="xyz"), "sha256"),
        (lambda d: d["maps"].update({"Bad Id": []}), "bad map id"),
        (lambda d: d.pop("sites"), "top-level"),
    ],
)
def test_manifest_rejects_bad_input(fo, mutate, msg):
    d = copy.deepcopy(_minimal())
    mutate(d)
    with pytest.raises(fo.ManifestError, match=msg):
        fo.parse_manifest(d)


def test_manifest_primary_lookup(fo):
    m = fo.parse_manifest(_minimal())
    assert m.primary("realm.map").variant == "outline"
    assert m.primary("other.map") is None


# --------------------------------------------------------------------------- file names
def test_url_extension(fo):
    assert fo.url_extension("https://x.org/a/Map%20One.PNG?x=1") == ".png"
    assert fo.url_extension("https://x.org/a.jpeg") == ".jpg"
    assert fo.url_extension("https://x.org/a.webp") == ".webp"
    assert fo.url_extension("https://x.org/a.exe") is None
    assert fo.url_extension("https://x.org/a") is None


def test_target_filename(fo):
    m = fo.parse_manifest(_minimal())
    prim, other = m.entries
    assert fo.target_filename(prim, ".png") == "realm.map.outline.png"
    assert fo.target_filename(other, ".webp") == "realm.map.callouts.webp"
    with pytest.raises(fo.ManifestError):
        fo.target_filename(other, ".exe")
    bad = fo.Entry(map_id="../evil", variant="x", site="s", url="https://x.org/a.png")
    with pytest.raises(fo.ManifestError):
        fo.target_filename(bad, ".png")


def test_existing_file_finds_any_image_ext(fo, tmp_path):
    m = fo.parse_manifest(_minimal())
    prim = m.entries[0]
    assert fo.existing_file(tmp_path, prim) is None
    (tmp_path / "realm.map.outline.webp").write_bytes(b"x")
    assert fo.existing_file(tmp_path, prim) == tmp_path / "realm.map.outline.webp"


# --------------------------------------------------------------------------- image sniffing
def _png_bytes(w=5, h=3) -> bytes:
    ok, buf = cv2.imencode(".png", np.zeros((h, w, 3), np.uint8))
    assert ok
    return buf.tobytes()


def test_sniff_image(fo):
    assert fo.sniff_image(_png_bytes()) == ".png"
    assert fo.sniff_image(b"\xff\xd8\xff\xe0rest") == ".jpg"
    assert fo.sniff_image(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == ".webp"
    assert fo.sniff_image(b"GIF89a....") == ".gif"
    assert fo.sniff_image(b"<!DOCTYPE html><html>") is None
    assert fo.sniff_image(b"MZ\x90\x00") is None  # an executable is never accepted
    assert fo.sniff_image(b"") is None


def test_decode_size(fo):
    assert fo.decode_size(_png_bytes(7, 4)) == (7, 4)
    assert fo.decode_size(b"\x89PNG\r\n\x1a\n garbage") is None
    gif = b"GIF89a" + (10).to_bytes(2, "little") + (6).to_bytes(2, "little") + b"\x00" * 8
    assert fo.decode_size(gif) in ((10, 6), None)


def test_robots_allows(fo):
    txt = "User-agent: *\nDisallow: /private/\n\nUser-agent: wget\nDisallow: /\n"
    assert fo.robots_allows(txt, "https://x.org/images/a.png")
    assert not fo.robots_allows(txt, "https://x.org/private/a.png")
    assert fo.robots_allows("", "https://x.org/a.png")


def test_update_manifest_record(fo):
    raw = _minimal()
    m = fo.parse_manifest(raw)
    fo.update_manifest_record(raw, m.entries[1], "a" * 64, (10, 20), "2026-11-09")
    it = raw["maps"]["realm.map"][1]
    assert it["sha256"] == "a" * 64 and it["fetched"] == "2026-11-09" and it["size_px"] == [10, 20]
    fo.parse_manifest(raw)  # still valid


def test_user_agent_is_generic(fo):
    ua = fo.USER_AGENT.lower()
    for word in ("deadbymapper", "goob", "fischer", "@", "mailto"):
        assert word not in ua


def test_app_never_does_network_or_imports_fetch_tool():
    """The fetch tool is the only network code path and the app never imports it."""
    pat = re.compile(r"\b(urllib\.request|http\.client|import requests|import socket|fetch_overlays)\b")
    for f in sorted((ROOT / "src").rglob("*.py")):
        assert not pat.search(f.read_text(encoding="utf-8")), f"{f} does network I/O or imports the fetch tool"


# --------------------------------------------------------------------------- schema fields
def test_overlay_new_fields_default_safe():
    o = Overlay(image="x.png", px_to_m=(1, 0, 0, 0, 1, 0))
    assert o.calibrated is False and o.source is None
    o2 = Overlay(image="x.png", px_to_m=(1, 0, 0, 0, 1, 0), calibrated=True, source="Someone")
    assert o2.calibrated and o2.source == "Someone"
    with pytest.raises(ValidationError):
        Overlay(image="x.png", px_to_m=(1, 0, 0, 0, 1, 0), bogus=1)


def test_overlay_maps_are_honest(registry, manifest_raw):
    """Every registered overlay: uncalibrated, attributed, image named after a manifest entry,
    affine maps the image into the map bbox, and partial maps carry no picture-derived candidates."""
    fo_mod = _load_tool("fetch_overlays")
    man = fo_mod.parse_manifest(manifest_raw)
    with_overlay = [m for m in registry.all() if m.overlay is not None and m.status != "synthetic"]
    for m in with_overlay:
        o = m.overlay
        assert o is not None
        assert o.calibrated is False, f"{m.id}: calibrated needs an in-game check"
        assert o.source, f"{m.id}: overlay needs attribution"
        assert "/" not in o.image and "\\" not in o.image
        prim = man.primary(m.id)
        assert prim is not None, f"{m.id}: overlay without a primary manifest entry"
        assert o.image.startswith(m.id + "."), o.image
        assert m.has_geometry and m.status in ("partial", "verified")
        assert m.generators == [] and m.exit_gates == [] and m.hatches == [], m.id
        # image corners of the playable bbox land inside a small tolerance of the map bbox
        a, b, c, d, e, f = o.px_to_m
        assert a > 0 and e > 0 and abs(b) < 1e-9 and abs(d) < 1e-9, f"{m.id}: expected axis-aligned north-up"
        assert 0.85 < a / e < 1.15, f"{m.id}: anisotropic scale {a / e:.3f}"


def test_registered_bounds_match_sourced_area(registry):
    """bounds_polygon_m area equals the wiki's tile area (8x8 m tiles) within 5 % (exact for rectilinear
    maps; the few traced at the nominal drawing scale - diagonal walls, Treatment Theatre - say so in notes)."""
    for m in registry.all():
        if m.status != "partial" or m.bounds_polygon_m is None or m.size_tiles_reported is None:
            continue
        if m.is_multi_floor:
            continue  # bounds = footprint of several floors; per-floor areas: tests/test_map_floors.py
        pts = np.asarray(m.bounds_polygon_m, dtype=float)
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        assert abs(area - m.size_tiles_reported * 64) <= 0.05 * m.size_tiles_reported * 64, (m.id, area)
        if abs(area - m.size_tiles_reported * 64) > 1e-6:
            assert m.notes and "nominal wiki drawing scale" in m.notes, m.id


def test_gen_map_stubs_never_overwrites_authored(tmp_path, monkeypatch):
    stubs = _load_tool("gen_map_stubs")
    maps_dir = tmp_path / "maps"
    monkeypatch.setattr(stubs, "MAPS_DIR", maps_dir)
    monkeypatch.setattr("sys.argv", ["gen_map_stubs.py"])
    assert stubs.main() == 0
    path = maps_dir / "macmillan_estate" / "coal_tower.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(status="partial", width_m=80.0, height_m=112.0, bounds_polygon_m=[[0, 0], [80, 0], [80, 112]])
    MapData.model_validate(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["gen_map_stubs.py", "--force-stubs"])
    assert stubs.main() == 0
    again = json.loads(path.read_text(encoding="utf-8"))
    assert again["status"] == "partial" and again["width_m"] == 80.0
    index = json.loads((maps_dir / "_index.json").read_text(encoding="utf-8"))
    row = next(r for r in index["maps"] if r["id"] == "macmillan_estate.coal_tower")
    assert row["status"] == "partial"


# --------------------------------------------------------------------------- hashed names resolved from the page
_FAKE_PAGE = """<!doctype html><html><body>
<a href="/callouts/other-map/"><img src="/_astro/other-map.AAAAAAAA_x1.webp"
 srcset="/_astro/other-map.AAAAAAAA_x2.webp 160w" data-style="dark"></a>
<img src="/_astro/fake-map.B6Iz_6ck_Zq1.webp" srcset="/_astro/fake-map.B6Iz_6ck_Zq2.webp 160w" data-style="classic">
<img src="/_astro/fake-map.B6Iz_6ck.webp" width="2000" height="2200" alt="Fake Map" data-style="classic">
<img src="/_astro/fake-map.D-xxJFVh.webp" width="1080" height="1480" alt="Fake Map" data-style="dark">
<img src="https://elsewhere.example/_astro/fake-map.CQs7kukC.webp" data-style="empty">
</body></html>"""


def test_resolve_page_image_picks_the_full_size_file(fo):
    page = "https://site.example/callouts/fake-map/"
    assert fo.resolve_page_image(_FAKE_PAGE, page, "classic") == "https://site.example/_astro/fake-map.B6Iz_6ck.webp"
    assert fo.resolve_page_image(_FAKE_PAGE, page, "dark") == "https://site.example/_astro/fake-map.D-xxJFVh.webp"
    # another host, a thumbnail with srcset, a missing style: refused loudly, never guessed
    for style in ("empty", "nope"):
        with pytest.raises(ValueError, match="full-size"):
            fo.resolve_page_image(_FAKE_PAGE, page, style)
    two = _FAKE_PAGE + '<img src="/_astro/fake-map.ZZZZZZZZ.webp" data-style="dark">'
    with pytest.raises(ValueError, match="2 full-size"):
        fo.resolve_page_image(two, page, "dark")
    with pytest.raises(ValueError, match="slug"):
        fo.resolve_page_image(_FAKE_PAGE, "https://site.example/", "dark")


def test_manifest_resolve_and_datasets_validated(fo):
    d = _minimal()
    d["maps"]["realm.map"][1].update(resolve="page_img:dark", page_url="https://example.org/callouts/x/")
    d["datasets"] = {"trace": {"site": "s", "url": "https://example.org/final.json", "licence": "MIT"}}
    m = fo.parse_manifest(d)
    assert m.entries[1].resolve == "page_img:dark" and m.datasets[0].name == "trace"
    assert fo.dataset_filename(m.datasets[0]) == "dataset.trace.json"
    for mutate, msg in (
        (lambda x: x["maps"]["realm.map"][1].update(resolve="script:x"), "bad resolve"),
        (lambda x: x["maps"]["realm.map"][1].update(page_url="http://example.org/p/"), "https page_url"),
        (lambda x: x["datasets"].update({"../x": {"site": "s", "url": "https://e.org/a"}}), "bad dataset"),
        (lambda x: x["datasets"]["trace"].update(url="http://e.org/a"), "https"),
    ):
        bad = copy.deepcopy(d)
        mutate(bad)
        with pytest.raises(fo.ManifestError, match=msg):
            fo.parse_manifest(bad)


def test_check_json(fo):
    assert fo.check_json(b'{"a": 1}') is None
    assert fo.check_json(b"\xef\xbb\xbf{}") is None
    assert fo.check_json(b"[1, 2]") == "not a JSON object"
    assert "not JSON" in fo.check_json(b"<html>")


class _Resp:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self, n: int = -1) -> bytes:
        return self._data if n < 0 else self._data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def test_fetch_resolves_from_page_once_per_run(fo, tmp_path, monkeypatch):
    """End to end with a stub opener: one page request serves two styles; the image written is the
    resolved one, the manifest records the resolved URL; a dataset lands as dataset.<name>.json."""
    page = "https://site.example/callouts/fake-map/"
    png = _png_bytes(12, 8)
    served: list[str] = []

    def opener(req, timeout=0):
        url = req.full_url
        served.append(url)
        assert "personal-reference" in req.get_header("User-agent")
        if url.endswith("/robots.txt"):
            return _Resp(b"User-agent: *\nDisallow: /private/\n")
        if url == page:
            return _Resp(_FAKE_PAGE.encode())
        if url.endswith(".webp"):
            return _Resp(png)
        if url.endswith("final.json"):
            return _Resp(b'{"Fake Map": {"grid": ["##"]}}')
        raise AssertionError(url)

    monkeypatch.setattr(fo.urllib.request, "urlopen", opener)
    monkeypatch.setattr(fo.time, "sleep", lambda s: None)
    raw = {
        "sites": {"s": {"name": "S", "home": "https://site.example/", "licence": "x", "min_interval_s": 5}},
        "maps": {
            "realm.map": [
                {"variant": "callouts", "site": "s", "url": "https://site.example/old/dead.webp", "page_url": page,
                 "resolve": "page_img:classic", "author": "a"},
                {"variant": "callouts_dark", "site": "s", "url": "https://site.example/old/d2.webp", "page_url": page,
                 "resolve": "page_img:dark", "author": "a"},
            ]
        },
        "datasets": {"trace": {"site": "s", "url": "https://site.example/final.json", "licence": "MIT"}},
    }  # fmt: skip
    man = tmp_path / "sources.json"
    man.write_text(json.dumps(raw), encoding="utf-8")
    out = tmp_path / "overlays"
    assert fo.main(["--manifest", str(man), "--out", str(out)]) == 0
    assert served.count(page) == 1
    assert "https://site.example/old/dead.webp" not in served
    assert (out / "realm.map.callouts.png").exists() and (out / "realm.map.callouts_dark.png").exists()
    assert json.loads((out / "dataset.trace.json").read_text(encoding="utf-8"))["Fake Map"]["grid"] == ["##"]
    rec = json.loads(man.read_text(encoding="utf-8"))
    assert rec["maps"]["realm.map"][0]["url"] == "https://site.example/_astro/fake-map.B6Iz_6ck.webp"
    assert rec["maps"]["realm.map"][1]["size_px"] == [12, 8]
    assert len(rec["datasets"]["trace"]["sha256"]) == 64
    # a second run fetches nothing and never overwrites
    served.clear()
    assert fo.main(["--manifest", str(man), "--out", str(out)]) == 0
    assert served == []


def test_committed_hens_entries_resolve_from_their_page(fo, manifest_raw):
    m = fo.parse_manifest(manifest_raw)
    hens = [e for e in m.entries if e.site == "hens333"]
    assert hens and all(
        e.resolve and e.page_url and e.page_url.startswith("https://hens333.com/callouts/") for e in hens
    )
    assert m.sites["hens333"].min_interval_s >= 5.0
    assert {d.name for d in m.datasets} >= {"amel_callout_trace"}
