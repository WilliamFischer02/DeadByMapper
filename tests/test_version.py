"""The version number: one number in three places, a changelog in order, and a build stamp that never raises."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import deadbymapper
from deadbymapper import buildinfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import release  # noqa: E402


def test_the_number_is_the_same_in_the_code_the_project_file_and_the_changelog() -> None:
    entries = release.changelog_entries((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert release.code_version(ROOT) == deadbymapper.__version__
    assert release.problems(deadbymapper.__version__, release.project_version(ROOT), entries) == []
    assert len(entries) >= 25  # the history up to 4.5.3 stays in the file


@pytest.mark.parametrize(
    ("code", "project", "entries", "said"),
    [
        ("4.5", "4.5", [("4.5", "2026-12-19")], "not x.y.z"),
        ("4.5.3", "4.5.2", [("4.5.3", "2026-12-19")], "pyproject.toml says"),
        ("4.5.4", "4.5.4", [("4.5.3", "2026-12-19")], "add an entry"),
        ("4.5.3", "4.5.3", [], "no entry"),
        ("4.5.3", "4.5.3", [("4.5.3", "2026-12-19"), ("4.6.0", "2026-12-18")], "stands above"),
        ("4.5.3", "4.5.3", [("4.5.3", "2026-12-19"), ("4.5.3", "2026-12-19")], "stands above"),
        ("4.10.0", "4.10.0", [("4.10.0", "2026-12-17"), ("4.9.0", "2026-12-18")], "dated before"),
    ],
)
def test_a_number_that_disagrees_is_named(code: str, project: str, entries: list[tuple[str, str]], said: str) -> None:
    found = release.problems(code, project, entries)
    assert any(said in line for line in found), found


def test_ten_comes_after_nine() -> None:
    assert release.problems("4.10.0", "4.10.0", [("4.10.0", "2026-12-19"), ("4.9.2", "2026-12-19")]) == []


def test_a_run_from_the_repository_says_source() -> None:
    assert buildinfo.describe("4.5.3", {}) == "4.5.3 (source)"
    assert buildinfo.label().startswith(deadbymapper.__version__ + " (")


def test_a_build_stamp_is_read_and_a_broken_one_is_no_stamp(tmp_path: Path) -> None:
    good = tmp_path / "build_info.json"
    good.write_text(
        json.dumps({"version": "4.5.3", "commit": "1a2b3c4", "dirty": False, "built": "2026-12-19T03:00:00-07:00"}),
        encoding="utf-8",
    )
    stamp = buildinfo.read_stamp(good)
    assert stamp == {"version": "4.5.3", "commit": "1a2b3c4", "built": "2026-12-19T03:00:00-07:00"}
    assert buildinfo.describe("4.5.3", stamp) == "4.5.3 (build 1a2b3c4, 2026-12-19)"

    good.write_text(json.dumps({"commit": "1a2b3c4", "dirty": True}), encoding="utf-8")
    # uncommitted changes show
    assert buildinfo.describe("4.5.3", buildinfo.read_stamp(good)) == "4.5.3 (build 1a2b3c4+)"

    for text in ("", "{", "[1, 2]", '{"commit": 7}'):
        bad = tmp_path / "bad.json"
        bad.write_text(text, encoding="utf-8")
        assert buildinfo.describe("4.5.3", buildinfo.read_stamp(bad)) == "4.5.3 (source)"
    assert buildinfo.read_stamp(tmp_path / "missing.json") == {}


def test_a_recorded_session_says_which_version_and_build_made_it(tmp_path: Path) -> None:
    from deadbymapper.recording.recorder import SessionRecorder

    rec = SessionRecorder(tmp_path)
    try:
        meta = json.loads((rec.dir / "meta.json").read_text(encoding="utf-8"))
    finally:
        rec.close()
    assert meta["app_version"] == deadbymapper.__version__
    assert meta["app_build"] == buildinfo.commit() == ""  # from the repository: no build
