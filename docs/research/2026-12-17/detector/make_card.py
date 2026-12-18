# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Folder <out>/object_detector/ with model.onnx + card.json (for tools/install_net.py).

usage: make_card.py <model.onnx> <out_root> <version> <ship: comma list or ''> <thr> <notes>"""

import hashlib
import json
import shutil
import sys
from pathlib import Path


def main() -> int:
    onnx, root, version, ship, thr, notes = sys.argv[1:7]
    folder = Path(root) / "object_detector"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx, folder / "model.onnx")
    sha = hashlib.sha256((folder / "model.onnx").read_bytes()).hexdigest()
    card = {
        "name": "object_detector",
        "version": version,
        "file": "model.onnx",
        "sha256": sha,
        "licence": "Apache-2.0",
        "source": "trained here on 2026-12-17 (lane m20/detector) from RF-DETR Nano COCO weights "
        "(https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth, Apache-2.0, rfdetr 1.13.2) on OWLv2 "
        "(google/owlv2-base-patch16-ensemble, Apache-2.0) teacher boxes of the owner's own kept pictures",
        "inputs": {
            "format": "rfdetr",
            "size": [384, 384],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "classes": ["generator"],
            "ship": [s for s in ship.split(",") if s],
            "threshold": float(thr),
            "picture": "trial_pictures 640 px, BGR, squashed to 384 x 384",
        },
        "notes": notes,
    }
    (folder / "card.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    print(folder, sha[:12], (folder / "model.onnx").stat().st_size / 1e6, "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
