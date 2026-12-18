# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Teacher boxes -> a COCO dataset for RF-DETR, with IGNORE boxes (category "ignore", last id) that the patched loss
reads: the own character, the HUD, and teacher boxes of middling score (neither label nor background).

usage: build_coco.py <teacher.jsonl> <out_dir> <cfg.json>
cfg: {"classes": [...kept...], "hi": {cls: thr}, "lo": {cls: thr}, "splits": {"train": ids.txt, "valid": ids.txt}}"""

import json
import sys
from pathlib import Path

from common import CLASSES, furniture, ignore_rects, index, load

import cv2
import numpy as np


def nms(boxes, iou=0.5):
    boxes = sorted(boxes, key=lambda b: -b[4])
    keep = []
    for b in boxes:
        ok = True
        for k in keep:
            if k[5] != b[5]:
                continue
            ix = max(0, min(b[2], k[2]) - max(b[0], k[0]))
            iy = max(0, min(b[3], k[3]) - max(b[1], k[1]))
            inter = ix * iy
            u = (b[2] - b[0]) * (b[3] - b[1]) + (k[2] - k[0]) * (k[3] - k[1]) - inter
            if u > 0 and inter / u > iou:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


def clean(r, cfg):
    """(labels, ignores) for one picture: labels [x0,y0,x1,y1,cls_new], ignores [x0,y0,x1,y1]."""
    w, h = r["w"], r["h"]
    kept = cfg["classes"]
    labels, ign = [], [list(x) for x in ignore_rects(w, h)]
    for b in nms([b for b in r["boxes"] if CLASSES[b[5]] in kept]):
        x0, y0, x1, y1, s, c = b
        name = CLASSES[c]
        if (x1 - x0) * (y1 - y0) > 0.5 * w * h or furniture(b, w, h):
            continue
        if s >= cfg["hi"][name]:
            labels.append([x0, y0, x1, y1, kept.index(name)])
        elif s >= cfg["lo"][name]:
            ign.append([x0, y0, x1, y1])
    return labels, ign


def main() -> int:
    teacher, out, cfg = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
    rows = {json.loads(line)["id"]: json.loads(line) for line in teacher.read_text().splitlines() if line.strip()}
    meta = {r["id"]: r for r in index()}
    kept = cfg["classes"]
    cats = [{"id": i, "name": c, "supercategory": "object"} for i, c in enumerate(kept)]
    cats.append({"id": len(kept), "name": "ignore", "supercategory": "object"})
    stats = {}
    for split, ids_file in cfg["splits"].items():
        ids = [line.strip() for line in open(ids_file) if line.strip() and line.strip() in rows]
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        n_lab = np.zeros(len(kept), int)
        for k, pid in enumerate(ids):
            r = rows[pid]
            fn = f"{k:06d}.jpg"
            if not (d / fn).exists():
                cv2.imwrite(str(d / fn), load(pid), [cv2.IMWRITE_JPEG_QUALITY, 93])
            images.append(
                {"id": k, "file_name": fn, "width": r["w"], "height": r["h"], "pid": pid, "map": meta[pid]["map"]}
            )
            labels, ign = clean(r, cfg)
            for x0, y0, x1, y1, c in labels:
                anns.append(
                    {
                        "id": len(anns),
                        "image_id": k,
                        "category_id": c,
                        "bbox": [x0, y0, x1 - x0, y1 - y0],
                        "area": (x1 - x0) * (y1 - y0),
                        "iscrowd": 0,
                    }
                )
                n_lab[c] += 1
            for x0, y0, x1, y1 in ign:
                anns.append(
                    {
                        "id": len(anns),
                        "image_id": k,
                        "category_id": len(kept),
                        "bbox": [x0, y0, x1 - x0, y1 - y0],
                        "area": (x1 - x0) * (y1 - y0),
                        "iscrowd": 0,
                    }
                )
        (d / "_annotations.coco.json").write_text(
            json.dumps({"images": images, "annotations": anns, "categories": cats})
        )
        stats[split] = {"images": len(images), **{c: int(n) for c, n in zip(kept, n_lab, strict=True)}}
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
