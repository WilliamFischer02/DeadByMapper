"""Install a model file for the app: ``uv run python tools/install_net.py <folder>`` (or ``--list``).

``<folder>`` is named like the model and holds ``card.json`` and the ``.onnx`` file the card names. Nothing is
downloaded: the file is copied into ``<user folder>/models/`` after its licence and SHA-256 were checked."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from deadbymapper.nets import install, installed, nets_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", nargs="?", type=Path)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.folder is not None:
        try:
            card = install(a.folder)
        except (OSError, ValueError) as e:
            print(f"not installed: {e}")
            return 1
        print(f"installed {card.name} {card.version} ({card.licence}) in {nets_dir()}")
    for row in installed():
        state = "ok" if row["ok"] else "NOT USED: " + row["why"]
        print(f"{row['name']:24s} {row['version']:10s} {row['licence']:12s} {row['mb']:8.1f} MB  {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
