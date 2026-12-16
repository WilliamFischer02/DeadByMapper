"""The exe leaves out our modules that no shipped path imports (packaging/deadbymapper.spec NOT_SHIPPED).

The proof is an import graph from ``deadbymapper.__main__`` (it serves the app, ``--demo``, ``--replay``,
``--digest-worker`` and ``--recorder``), the launcher's own import and every learner module (the registry
discovers them at run time). It is conservative: every ``import`` anywhere in a reached module counts -
inside functions and under TYPE_CHECKING too. A module left out of the exe that a shipped one imports
would raise in the owner's exe only, never in a test run from source: this test is the only guard.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PKG = "deadbymapper"
SPEC = ROOT / "packaging" / "deadbymapper.spec"


def _modules() -> dict[str, Path]:
    out = {}
    for p in (SRC / PKG).rglob("*.py"):
        parts = list(p.relative_to(SRC).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        out[".".join(parts)] = p
    return out


def _imports(mods: dict[str, Path], cur: str, node: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(node, ast.Import):
        names = [a.name for a in node.names]
    else:
        if node.level:
            base = cur.split(".") if mods[cur].name == "__init__.py" else cur.split(".")[:-1]
            base = base[: len(base) - (node.level - 1)]
            mod = ".".join(base + ([node.module] if node.module else []))
        else:
            mod = node.module or ""
        names = [mod] + [f"{mod}.{a.name}" for a in node.names]
    out = []
    for n in names:
        parts = n.split(".")
        out += [".".join(parts[:i]) for i in range(1, len(parts) + 1) if ".".join(parts[:i]) in mods]
    return out


def shipped_modules() -> set[str]:
    mods = _modules()
    todo = [f"{PKG}.__main__", f"{PKG}.config.paths", PKG]
    todo += [m for m in mods if m.startswith(f"{PKG}.learning.learners.")]
    seen: set[str] = set()
    while todo:
        m = todo.pop()
        if m in seen or m not in mods:
            continue
        seen.add(m)
        for node in ast.walk(ast.parse(mods[m].read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                todo += _imports(mods, m, node)
        parts = m.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]  # a module's packages run first
    return seen


def not_shipped() -> list[str]:
    tree = ast.parse(SPEC.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "NOT_SHIPPED" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise AssertionError("NOT_SHIPPED is gone from the spec")


def test_no_shipped_module_imports_one_the_exe_leaves_out():
    left_out = not_shipped()
    mods = _modules()
    assert left_out and all(m in mods for m in left_out), "a left-out module was renamed or removed"
    assert not set(left_out) & shipped_modules()


def test_the_demo_and_the_background_processes_are_in_the_graph():
    shipped = shipped_modules()
    for m in ("sim.demo", "sim.simulator", "learning.worker", "learning.learners.audio_cues", "ui.bridge"):
        assert f"{PKG}.{m}" in shipped, m


def test_the_graph_sees_every_dynamic_import():
    """The graph follows ``import`` statements only: the learner registry is the one place that imports by
    name (all of learning/learners/ is a root). Another one needs its modules added to the roots."""
    dynamic = re.compile(r"import_module\(|__import__\(|runpy\.|spec_from_file_location")
    users = sorted(
        str(p.relative_to(SRC)).replace("\\", "/")
        for p in (SRC / PKG).rglob("*.py")
        if dynamic.search(p.read_text(encoding="utf-8"))
    )
    assert users == ["deadbymapper/learning/learners/__init__.py"]
