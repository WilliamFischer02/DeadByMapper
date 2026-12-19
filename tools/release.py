"""Version numbers: do they agree, may this commit be built under the current number, and tag a release.

    uv run python tools/release.py check    # packaging/build.ps1 runs this before PyInstaller
    uv run python tools/release.py tag      # after an install: tag HEAD as v<version> (local, never pushed by this)
    uv run python tools/release.py list     # every number of CHANGELOG.md with its tag

The rule (CHANGELOG.md): x.y.z = overhaul . feature round . fix; every installed exe has its own number and a tag.
"""

from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
ENTRY_RE = re.compile(r"^## (\d+\.\d+\.\d+) - (\d{4}-\d{2}-\d{2})\s*$", re.M)
# What an exe is built from: a change here after a tag needs a new number. Docs, tests and tools do not.
BUILT_FROM = ("src", "data", "packaging", "pyproject.toml")


def code_version(root: Path = ROOT) -> str:
    text = (root / "src" / "deadbymapper" / "__init__.py").read_text(encoding="utf-8")
    found = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    return found.group(1) if found else ""


def project_version(root: Path = ROOT) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    found = re.search(r'^\[project\].*?^version\s*=\s*"([^"]+)"', text, re.M | re.S)
    return found.group(1) if found else ""


def changelog_entries(text: str) -> list[tuple[str, str]]:
    """(version, date) of every entry, in the file's order (newest first)."""
    return [(m.group(1), m.group(2)) for m in ENTRY_RE.finditer(text)]


def key(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in version.split("."))


def problems(code: str, project: str, entries: list[tuple[str, str]]) -> list[str]:
    """Everything wrong with the three places a number is written; empty when they agree."""
    out: list[str] = []
    if not VERSION_RE.match(code):
        out.append(f"__version__ is {code!r}, not x.y.z")
    if project != code:
        out.append(f"pyproject.toml says {project!r}, __version__ says {code!r}")
    if not entries:
        return [*out, "CHANGELOG.md has no entry"]
    if entries[0][0] != code:
        out.append(f"CHANGELOG.md starts with {entries[0][0]}, __version__ is {code!r}: add an entry for it")
    for (newer, newer_date), (older, older_date) in itertools.pairwise(entries):
        if key(newer) <= key(older):
            out.append(f"CHANGELOG.md: {newer} stands above {older}")
        if newer_date < older_date:
            out.append(f"CHANGELOG.md: {newer} ({newer_date}) is dated before {older} ({older_date})")
    return out


def _git(*args: str) -> tuple[int, str]:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
    return done.returncode, done.stdout.strip()


def tag_commit(version: str) -> str:
    rc, out = _git("rev-parse", "--short=7", "--verify", "--quiet", f"refs/tags/v{version}^{{commit}}")
    return out if rc == 0 else ""


def changed_since_tag(version: str) -> list[str]:
    """Files an exe is built from that differ between the tag of ``version`` and the working tree."""
    rc, out = _git("diff", "--name-only", f"v{version}", "--", *BUILT_FROM)
    if rc != 0:
        raise SystemExit(f"git diff against v{version} failed")
    return [line for line in out.splitlines() if line]


def check() -> int:
    code = code_version()
    found = problems(code, project_version(), changelog_entries((ROOT / "CHANGELOG.md").read_text(encoding="utf-8")))
    tagged = tag_commit(code) if not found else ""
    if tagged:
        changed = changed_since_tag(code)
        if changed:
            found.append(
                f"{code} was already released (tag v{code} at {tagged}) and {len(changed)} built file(s) changed "
                f"since, e.g. {changed[0]}: raise __version__ and add a CHANGELOG.md entry"
            )
    for line in found:
        print(f"release check: {line}")
    if not found:
        note = f" (tag v{code} at {tagged}, nothing built from it changed)" if tagged else ""
        print(f"release check: {code} ok{note}")
    return 1 if found else 0


def tag() -> int:
    if check():
        return 1
    code = code_version()
    rc, dirty = _git("status", "--porcelain", "--untracked-files=no")
    if rc != 0 or dirty:
        print("release tag: uncommitted changes - commit first, a tag names a commit")
        return 1
    _, head = _git("rev-parse", "--short=7", "HEAD")
    tagged = tag_commit(code)
    if tagged:
        print(f"release tag: v{code} exists at {tagged}" + ("" if tagged == head else f" (HEAD is {head})"))
        return 0 if tagged == head else 1
    rc, _ = _git("tag", "-a", f"v{code}", "-m", f"DeadByMapper {code}")
    print(f"release tag: v{code} -> {head}" if rc == 0 else "release tag: git tag failed")
    return rc


def listing() -> int:
    for version, date in changelog_entries((ROOT / "CHANGELOG.md").read_text(encoding="utf-8")):
        print(f"{version:8} {date}  {tag_commit(version) or '-'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("check", "tag", "list"))
    args = ap.parse_args(argv)
    return {"check": check, "tag": tag, "list": listing}[args.command]()


if __name__ == "__main__":
    sys.exit(main())
