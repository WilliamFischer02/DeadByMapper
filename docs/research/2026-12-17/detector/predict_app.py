# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Run the INSTALLED model through the app's own code (nets.open_net + object_sightings.preprocess/decode/screen_furniture)
on a list of picture ids; write every detection >= --floor (all classes, unfiltered score) to a jsonl.

Run with the worktree's environment:  DBM_USER_DIR=<scratch user> uv run python predict_app.py <ids.txt> <out.jsonl> [--gpu]"""

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from deadbymapper.learning.learners import object_sightings as osl  # noqa: E402
from deadbymapper.nets import open_net  # noqa: E402

D = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids")
    ap.add_argument("out")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--scramble", action="store_true", help="control: the picture cut into 4x4 tiles, shuffled")
    a = ap.parse_args()
    cv2.setNumThreads(2)
    net = open_net(osl.MODEL, threads=a.threads, gpu=a.gpu)
    if net is None:
        print("no model")
        return 1
    print("provider", net.provider)
    inp = net.card.inputs
    size, mean, std = inp["size"], inp.get("mean", [0.485, 0.456, 0.406]), inp.get("std", [0.229, 0.224, 0.225])
    ncls = len(inp["classes"])
    zips: dict[str, zipfile.ZipFile] = {}
    ids = [line.strip() for line in open(a.ids) if line.strip()]
    t_all, n = 0.0, 0
    with open(a.out, "w") as f:
        for pid in ids:
            sess, file, name = pid.split("/")
            key = f"{sess}/{file}"
            if key not in zips:
                zips[key] = zipfile.ZipFile(D / "data" / "trial_pictures" / sess / file)
            img = cv2.imdecode(np.frombuffer(zips[key].read(name), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            if a.scramble:
                rng = np.random.default_rng(abs(hash(pid)) % (2**32))
                th, tw = h // 4, w // 4
                tiles = [img[r * th : (r + 1) * th, c * tw : (c + 1) * tw].copy() for r in range(4) for c in range(4)]
                order = rng.permutation(16)
                img = img.copy()
                for k, o in enumerate(order):
                    r, c = divmod(k, 4)
                    img[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tiles[o]
            t0 = time.perf_counter()
            boxes, logits = net.run(osl.preprocess(img, size, mean, std))[:2]
            t_all += time.perf_counter() - t0
            n += 1
            found = osl.decode(boxes[0], logits[0][:, :ncls], w, h, [a.floor] * ncls)
            out = [[*(round(v, 1) for v in b), round(s, 3), c, int(osl.screen_furniture(b, w, h))] for c, s, b in found]
            f.write(json.dumps({"id": pid, "w": w, "h": h, "boxes": out}) + "\n")
    print(f"{n} pictures, {1000 * t_all / max(1, n):.1f} ms per picture (model only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
